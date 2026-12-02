"""生成与评价分离：预测循环只取 image，不向模型传 target。"""
import argparse
import json
from pathlib import Path
from .data import read_annotations, image_path
from .interfaces import TransformersDietModel
from .member_a_adapter import caption_sample_id, read_captions
from .schema import parse_output, validate_record


def predict_records(model, records, data_root, include_generation_info=True, *, captions=None):
    results = []
    for row in records:
        prediction_started = False
        try:
            image = image_path(data_root, row['image'])
            model_inputs = {}
            if captions is not None:
                sample_id = caption_sample_id(row)
                if sample_id not in captions:
                    raise ValueError(f'caption missing for sample_id {sample_id}')
                entry = captions[sample_id]
                reference = Path(entry['image_path'])
                caption_image = (reference.resolve() if reference.is_absolute()
                                 else image_path(data_root, entry['image_path']))
                if caption_image != image:
                    raise ValueError(f'caption image_path mismatch for sample_id {sample_id}')
                model_inputs['caption'] = entry['caption']
            prediction_started = True
            text = model.predict(image, **model_inputs)
            result = {'dish_id': row['dish_id'], 'prediction': text}
            if captions is not None:
                result['caption_used'] = bool(model_inputs['caption'].strip())
            result['validated_json'] = None
            try:
                parsed = parse_output(text)
                errors = validate_record(parsed)
                result['schema_errors'] = errors
                if not errors:
                    result['validated_json'] = parsed
            except (ValueError, TypeError) as exc:
                result['parse_error'] = str(exc)
            if include_generation_info:
                result['generation'] = getattr(model, 'last_generation', {}).copy()
                result['trace'] = getattr(model, 'last_trace', None)
            results.append(result)
        except Exception as exc:
            # 不漏掉失败样本；错误进入日志，评价器将 None 计入失败。
            results.append({'dish_id': row['dish_id'], 'prediction': None,
                            'error': f'{type(exc).__name__}: {exc}',
                            'trace': getattr(model, 'last_trace', None) if prediction_started else None})
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--adapter')
    parser.add_argument('--annotations', required=True)
    parser.add_argument('--data-root', default='data')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'xpu'])
    parser.add_argument('--output', required=True)
    parser.add_argument('--limit', type=int, help='仅用于小样本集成测试')
    parser.add_argument('--max-new-tokens', type=int, default=1024)
    parser.add_argument('--captions', help='可选，成员 A 对应划分的 caption JSONL')
    args = parser.parse_args()
    model = TransformersDietModel.from_pretrained(args.model_path, args.adapter, args.device)
    rows = read_annotations(args.annotations)
    if args.limit is not None:
        if args.limit <= 0:
            parser.error('--limit must be positive')
        rows = rows[:args.limit]
    model.max_new_tokens = args.max_new_tokens
    captions = read_captions(args.captions) if args.captions else None
    predictions = predict_records(model, rows, args.data_root, captions=captions)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open('x', encoding='utf-8') as stream:
        for row in predictions:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(f'Saved {len(predictions)} predictions, including failures: {args.output}')


if __name__ == '__main__':
    main()
