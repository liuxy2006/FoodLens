"""CPU 重算草稿页面保留的预测；不恢复权重，不补全截断的报告，不执行模型。"""
import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

from .generation_trace import echo_observation
from .interfaces import PROMPT
from .schema import parse_output, validate_record
from evaluation.diet_metrics import evaluate_predictions


def json_value_after(text, key):
    match = re.search(r'"' + re.escape(key) + r'"\s*:\s*', text)
    if not match:
        raise ValueError(f'missing printed JSON field: {key}')
    # 只解码字段的完整 JSON 值；页面打印截短的 target 不能靠猜测补齐。
    return json.JSONDecoder().raw_decode(text, match.end())[0]


def recover_predictions(text, split):
    marker = re.search(r'发现记录:\s*\$\.' + split + r'\.predictions,\s*数量:\s*(\d+)', text)
    if not marker:
        raise ValueError(f'missing {split} predictions in visible page output')
    section = text[marker.end():]
    next_section = re.search(r'发现记录:|四、两个 Epoch', section)
    if next_section:
        section = section[:next_section.start()]
    matches = list(re.finditer(r'--- Record (\d+) ---', section))
    if len(matches) != int(marker.group(1)):
        raise ValueError(f'{split}: printed record count mismatch; no fabricated missing predictions')
    results = []
    for i, match in enumerate(matches):
        block = section[match.end():matches[i + 1].start() if i + 1 < len(matches) else len(section)]
        result = {key: json_value_after(block, key) for key in ('dish_id', 'prediction', 'generation')}
        result.update(split=split, printed_record_number=int(match.group(1)))
        try:
            result['printed_target'] = json_value_after(block, 'target')
        except ValueError:
            result['printed_target'] = None
        result['target_print_complete'] = result['printed_target'] is not None
        results.append(result)
    if len({r['dish_id'] for r in results}) != len(results):
        raise ValueError('duplicate printed dish IDs')
    return results


def annotation_reference(archive):
    rows, hashes = {}, {}
    with ZipFile(archive) as zipped:
        for split in ('train', 'val'):
            names = [n for n in zipped.namelist() if n.endswith('/' + split + '.jsonl') or n == split + '.jsonl']
            if len(names) != 1:
                raise ValueError(f'expected one {split}.jsonl inside existing annotation ZIP')
            payload = zipped.read(names[0])
            hashes[split] = hashlib.sha256(payload).hexdigest()
            records = [parse_output(line) for line in payload.decode('utf-8-sig').splitlines()]
            if any(r['split'] != split or validate_record(r['target']) for r in records):
                raise ValueError(f'invalid local annotation {split}')
            rows[split] = {r['dish_id']: r for r in records}
    return rows, hashes


def review(training_text, monitor_text, archive):
    reference, hashes = annotation_reference(archive)
    report = {'source': 'visible Kaggle draft output text; not original checkpoint/monitor JSON',
              'annotation_sha256': hashes, 'model_inference_performed': False,
              'prediction_repair_performed': False, 'splits': {}}
    for split in ('train', 'val'):
        predictions = recover_predictions(monitor_text, split)
        targets = []
        for result in predictions:
            row = reference[split][result['dish_id']]
            targets.append(row['target'])
            if result['printed_target'] is not None and result['printed_target'] != row['target']:
                raise ValueError(f'printed target differs from local annotation: {result["dish_id"]}')
            result['echo'] = echo_observation(result['prediction'], PROMPT)
        metrics = evaluate_predictions([r['prediction'] for r in predictions], targets)
        report['splits'][split] = {'metrics': metrics, 'predictions': predictions,
            'echo_flagged': sum(r['echo']['echo_flag'] for r in predictions),
            'token_limit_hits': sum(r['generation']['reached_token_limit'] for r in predictions),
            'input_tokens': sorted({r['generation']['input_tokens'] for r in predictions}),
            'printed_targets_verified': sum(r['target_print_complete'] for r in predictions),
            'provenance_limit': 'MSE/F1 recomputed against local annotation ZIP by ID. Truncated printed targets are not reconstructed. Original run annotation hash is unavailable.'}
    decoder = json.JSONDecoder()
    epoch_logs = []
    for match in re.finditer(r'\{"epoch"\s*:', training_text):
        epoch_logs.append(decoder.raw_decode(training_text, match.start())[0])
    report['epoch_logs'] = epoch_logs
    marker = training_text.find('Training scope audit:')
    if marker >= 0:
        start = training_text.find('{', marker)
        report['training_scope'] = decoder.raw_decode(training_text, start)[0]
    report['limits'] = ['No original input/output token IDs in the old monitor output.',
                        'No saved Adapter available for reload or gradient reproduction.',
                        'Teacher-forced loss decrease does not establish free-generation schema learning.']
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-log', required=True)
    parser.add_argument('--monitor-log', required=True)
    parser.add_argument('--annotations-zip', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = review(Path(args.training_log).read_text(encoding='utf-8'),
                    Path(args.monitor_log).read_text(encoding='utf-8'), args.annotations_zip)
    with Path(args.output).open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps({split: {k: result[k] for k in ('echo_flagged', 'token_limit_hits', 'input_tokens',
                                                  'printed_targets_verified')} |
                     {k: result['metrics'][k] for k in ('samples', 'json_parse_rate', 'schema_valid_rate',
                                                       'valid_predictions', 'mse_valid_only')}
                     for split, result in report['splits'].items()}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
