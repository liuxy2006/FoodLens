"""离线 fresh/adapter 诊断：预检 -> 显式单图 -> 显式微型 LoRA -> 固定 val。"""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

from .checkpoint import file_sha256
from .interfaces import PROMPT, TransformersDietModel
from .generation_trace import eos_ids, prompt_hash
from .data import read_annotations, image_path, load_image
from .schema import NUMERIC_FIELDS, validated_output

GATE_CHECKS = ('supervision_passed', 'loss_decreased', 'lora_updated', 'train_schema_passed',
               'train_ingredients_memorized', 'train_amounts_memorized', 'val_schema_passed',
               'reload_identical', 'distinct_image_pixels')


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


PROCESSOR_FILES = ('tokenizer.json', 'tokenizer_config.json', 'preprocessor_config.json',
                   'processor_config.json', 'special_tokens_map.json', 'chat_template.json')


def preflight(model_path, adapter, root, mode='adapter', stage='preflight'):
    """先查已有资产和依赖，失败时不加载权重、不联网、不安装任何东西。"""
    if mode not in ('fresh', 'adapter') or mode == 'fresh' and adapter:
        raise ValueError('fresh mode must not receive an Adapter; use mode=adapter to load existing weights')
    model_path, root = Path(model_path), Path(root)
    adapter = Path(adapter) if adapter else None
    processor_path = adapter if mode == 'adapter' else model_path
    required = [model_path / 'config.json',
                *(root / f'raw/annotations/{s}.jsonl' for s in ('train', 'val'))]
    if processor_path is not None:
        required.extend(processor_path / name for name in PROCESSOR_FILES[:3])
    if mode == 'adapter' and adapter is not None:
        required.extend(adapter / name for name in ('adapter_config.json', 'adapter_model.safetensors'))
    missing = [str(p) for p in required if not p.is_file()]
    if mode == 'adapter' and adapter is None:
        missing.append('<existing Adapter directory required in adapter mode>')
    if not any(model_path.glob('*.safetensors')) and not any(model_path.glob('pytorch_model*.bin')):
        missing.append(str(model_path / '<existing base model weights>'))
    if not (root / 'images').is_dir():
        missing.append(str(root / 'images'))
    needed = ['torch', 'transformers', 'PIL', 'jsonschema', 'numpy']
    if mode == 'adapter' or stage != 'single':
        needed.append('peft')
    modules = [name for name in needed
               if importlib.util.find_spec(name) is None]
    data_errors = []
    # 预检只读 train/val；不读取 Test 来选模型、提示词或诊断样本。
    for split in ('train', 'val'):
        annotation = root / f'raw/annotations/{split}.jsonl'
        if annotation.is_file():
            try:
                from .data import DietDataset
                dataset = DietDataset(annotation, root, split)
                if any(row.get('schema_version') == 'nutrition5k-student-v2' for row in dataset.records):
                    from .annotation_v2 import verify_prepared_v2, validate_v2_row
                    verify_prepared_v2(root, splits=(split,))
                    for row in dataset.records:
                        errors = validate_v2_row(row, split)
                        if errors:
                            data_errors.append(f'{split}/{row.get("dish_id")}: {errors}')
                for row in dataset.records:
                    if not image_path(root, row['image']).is_file():
                        data_errors.append(f'missing image: {row["image"]}')
            except (ValueError, KeyError, TypeError, OSError) as exc:
                data_errors.append(f'{split}: {exc}')
    assets = [{'role': 'base_model', 'path': str(model_path.resolve()), 'exists': model_path.is_dir()},
              {'role': 'processor', 'path': str(processor_path.resolve()) if processor_path else None,
               'exists': processor_path is not None and processor_path.is_dir()},
              {'role': 'data', 'path': str(root.resolve()), 'exists': root.is_dir()}]
    if mode == 'adapter':
        assets.append({'role': 'adapter', 'path': str(adapter.resolve()) if adapter else None,
                       'exists': adapter is not None and adapter.is_dir()})
    return {'ready': not missing and not modules and not data_errors, 'mode': mode, 'stage': stage,
            'missing_files': missing, 'missing_modules': modules, 'data_errors': data_errors, 'assets': assets,
            'model_path': str(model_path.resolve()), 'adapter': str(adapter.resolve()) if adapter else None,
            'processor_path': str(processor_path.resolve()) if processor_path else None,
            'data_root': str(root.resolve()), 'downloads': False, 'installs': False,
            'training_performed': False, 'model_loaded': False}


def identity(model_path, adapter, root, config):
    processor_path = Path(adapter or model_path)
    weights = sorted({*Path(model_path).glob('*.safetensors'), *Path(model_path).glob('pytorch_model*.bin')})
    return {'prompt_sha256': prompt_hash(PROMPT),
            'annotation_sha256': {s: file_sha256(Path(root) / f'raw/annotations/{s}.jsonl') for s in ('train', 'val')},
            'model_config_sha256': file_sha256(Path(model_path) / 'config.json'),
            'model_weight_sha256': {path.name: file_sha256(path) for path in weights},
            'adapter_sha256': file_sha256(Path(adapter) / 'adapter_model.safetensors') if adapter else None,
            'processor_sha256': {name: file_sha256(processor_path / name) for name in PROCESSOR_FILES
                if (processor_path / name).is_file()},
            'prepared_manifest_sha256': file_sha256(Path(root) / 'MANIFEST.json')
                if (Path(root) / 'MANIFEST.json').is_file() else None,
            'lora_config': {k: config[k] for k in ('lora_r', 'lora_alpha', 'lora_dropout')}}


def load_initial_model(args):
    """fresh single 是基础模型零样本；此处不注入全新 LoRA，更不恢复历史状态。"""
    from .vlm import load_backbone
    model, processor = load_backbone(args.model_path, args.device,
                                     processor_path=args.adapter if args.mode == 'adapter' else None)
    if args.mode == 'adapter':
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
    return model, processor


def build_training_command(args, training):
    """micro 复用 train.py：fresh 不传 init-adapter，两个模式都不用 resume。"""
    command = [sys.executable, '-m', 'task2_diet_record.train', '--config',
               str(Path(__file__).with_name('micro_overfit_config.json').resolve()),
               '--data-root', str(Path(args.data_root).resolve()), '--model-path', str(Path(args.model_path).resolve()),
               '--device', args.device, '--output', str(training),
               '--train-limit', str(args.train_samples), '--val-limit', str(args.val_samples),
               '--generate-train', str(args.train_samples), '--generate-val', str(args.val_samples),
               '--max-steps', str(args.max_steps), '--eval-every', str(args.max_steps), '--verify-update']
    if args.mode == 'adapter':
        command.extend(['--init-adapter', str(Path(args.adapter).resolve())])
    return command


def validate_full_training_gate(path, root, model_path, adapter, config, initial_adapter_sha256=None):
    """换了数据、prompt、基础配置或 Adapter，原验证不能用于本次全量训练。"""
    if not path or not adapter:
        raise ValueError('full training blocked: supply --validation-gate and its verified --init-adapter')
    gate = json.loads(Path(path).read_text(encoding='utf-8'))
    if (gate.get('protocol') != 'foodlens_repair_v1' or not gate.get('full_training_allowed')
            or set(gate.get('checks', {})) != set(GATE_CHECKS)
            or not all(value is True for value in gate['checks'].values())):
        raise ValueError('full training blocked: single/micro-overfit/fixed-val checks did not pass')
    current = identity(model_path, adapter, root, config)
    if initial_adapter_sha256 is not None:
        # 完整恢复全量实验时，其当前权重已更新；核对断点签名中保留的起始 Adapter。
        current['adapter_sha256'] = initial_adapter_sha256
    if gate['identity'] != current:
        raise ValueError('full training blocked: gate model/adapter/data/prompt/LoRA identity mismatch')


def amounts_memorized(predictions, targets):
    """这是小样本记忆诊断门槛，不改变正式 MSE；误差容许 1g/kcal + 5%。"""
    from evaluation.diet_metrics import normalize_name
    def item_weights(record):
        weights = {}
        for item in record['items']:
            name = normalize_name(item['name'])
            weights[name] = weights.get(name, 0.0) + item['weight_g']
        return weights
    for text, target in zip(predictions, targets):
        try:
            prediction = validated_output(text)
        except (ValueError, TypeError):
            return False
        pred_items, true_items = item_weights(prediction), item_weights(target)
        if pred_items.keys() != true_items.keys():
            return False
        pairs = [(prediction[k], target[k]) for k in NUMERIC_FIELDS]
        pairs.extend((pred_items[k], true_items[k]) for k in true_items)
        if not all(math.isclose(a, b, rel_tol=0.05, abs_tol=1.0) for a, b in pairs):
            return False
    return bool(predictions) and len(predictions) == len(targets)


def teacher_loss(model, processor, rows, root, max_length):
    from .vlm import SupervisedCollator
    from .monitoring import validation_loss
    collator = SupervisedCollator(processor, max_length, verify_answers=True)
    def batches():
        for row in rows:
            image = load_image(image_path(root, row['image']))
            try:
                yield collator([{'image': image, 'target_text': row['target_text']}])
            finally:
                image.close()
    model.eval()
    return validation_loss(model, batches(), model.device)


def run_validation(args, output):
    import torch
    from .supervision_audit import audit_training_rows
    from .monitoring import evaluate_split
    config = json.loads(Path(__file__).with_name('micro_overfit_config.json').read_text(encoding='utf-8'))
    root = Path(args.data_root)
    train = read_annotations(root / 'raw/annotations/train.jsonl')[:args.train_samples]
    val = read_annotations(root / 'raw/annotations/val.jsonl')[:args.val_samples]
    if len(train) != args.train_samples or len(val) != args.val_samples:
        raise ValueError('not enough real train/val samples')
    if any(r['split'] != 'train' for r in train) or any(r['split'] != 'val' for r in val):
        raise ValueError('split mismatch; test must never enter this experiment')
    torch.manual_seed(config['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['seed'])
    model, processor = load_initial_model(args)
    model.eval()
    initial_cohort = 'base_zero_shot' if args.mode == 'fresh' else 'provided_adapter'
    write_json(output / 'run.json', {'mode': args.mode, 'stage': args.stage, 'initial_cohort': initial_cohort,
        'micro_initialization': 'fresh_lora' if args.mode == 'fresh' else 'adapter_warm_start',
        'historical_training_resumed': False, 'initial_identity': identity(args.model_path, args.adapter, root, config),
        'config': config, 'config_sha256': prompt_hash(json.dumps(config, sort_keys=True)),
        'chat_template': getattr(processor, 'chat_template', None) or getattr(processor.tokenizer, 'chat_template', None)})
    audit = audit_training_rows(processor, train, root, model.config.image_token_id,
                                eos_ids(model), config['max_length'])
    # 同时证明真实图像张量有差异，而不是只记录同一个 shape。
    from .interfaces import image_prompt_inputs
    pixel_hashes = []
    for row in train:
        image = load_image(image_path(root, row['image']))
        try:
            _, inputs = image_prompt_inputs(processor, image)
            import hashlib
            pixel_hashes.append(hashlib.sha256(inputs['pixel_values'].cpu().numpy().tobytes()).hexdigest())
        finally:
            image.close()
    audit['processed_pixel_sha256'] = pixel_hashes
    write_json(output / 'supervision_audit.json', audit)
    if audit['samples_report']:
        first = audit['samples_report'][0]
        print(json.dumps({k: first.get(k) for k in ('dish_id', 'messages', 'rendered_prompt', 'rendered_full',
              'input_token_ids', 'labels', 'attention_mask', 'decoded_supervision_with_special', 'checks')},
              ensure_ascii=False, indent=2), flush=True)
    if not audit['all_checks_passed']:
        raise RuntimeError('supervision/EOS audit failed; no optimizer steps were run; inspect supervision_audit.json')
    predictor = TransformersDietModel(model, processor, config['max_new_tokens'])
    single = evaluate_split(predictor, train[:1], root, 'train')
    single['cohort'] = initial_cohort
    write_json(output / 'single_before.json', single)
    print('RAW SINGLE OUTPUT:', single['predictions'][0]['prediction'], flush=True)
    before_loss = teacher_loss(model, processor, train, root, config['max_length'])
    write_json(output / 'baseline_loss.json', {'train_teacher_forced_loss': before_loss})
    if args.stage == 'single':
        return single['metrics']['schema_valid_rate'] == 1
    # 释放第一个模型后启动已有训练入口，避免同时驻留两份基础模型。
    del predictor, model, processor
    if args.device == 'cuda':
        torch.cuda.empty_cache()
    training = output / 'micro_overfit'
    command = build_training_command(args, training)
    write_json(output / 'training_command.json', command)
    # subprocess 的日志同时显示到 Notebook 并保存；错误保留退出码和所有已完成阶段。
    with (output / 'training.log').open('x', encoding='utf-8') as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding='utf-8', errors='replace',
                                   cwd=Path(__file__).resolve().parents[1], env=_training_env())
        for line in process.stdout:
            print(line, end='', flush=True)
            log.write(line)
        code = process.wait()
    if code:
        raise RuntimeError(f'micro overfit failed with exit code {code}; see training.log')
    checkpoint = json.loads((training / 'last_checkpoint.json').read_text(encoding='utf-8'))['path']
    trained = TransformersDietModel.from_pretrained(args.model_path, checkpoint, args.device)
    trained.max_new_tokens = config['max_new_tokens']
    after_loss = teacher_loss(trained.model, trained.processor, train, root, config['max_length'])
    report = json.loads((training / 'monitor' / f'step-{args.max_steps:06d}.json').read_text(encoding='utf-8'))
    after = report['train']['predictions']
    reloaded_text = trained.predict(image_path(root, train[0]['image']))
    write_json(output / 'before_after.json', {
        'dish_id': train[0]['dish_id'], 'before': single['predictions'][0], 'after': after[0],
        'after_reload_raw_text': reloaded_text, 'after_reload_trace': trained.last_trace,
        'train_loss_before': before_loss, 'train_loss_after': after_loss,
        'scope': 'same real training image; not a generalization result'})
    steps = [json.loads(line) for line in (training / 'steps.jsonl').read_text(encoding='utf-8').splitlines()]
    checks = {
        'supervision_passed': audit['all_checks_passed'],
        'loss_decreased': math.isfinite(after_loss) and after_loss < before_loss,
        'lora_updated': bool(steps) and all(s['nonzero_gradient'] and s['finite_gradient'] and
            s['updated_parameter_tensors'] > 0 and s['frozen_parameters_have_no_gradient'] for s in steps),
        'train_schema_passed': report['train']['metrics']['schema_valid_rate'] == 1,
        'train_ingredients_memorized': report['train']['metrics']['micro']['f1'] == 1,
        'train_amounts_memorized': amounts_memorized([p['prediction'] for p in after], [r['target'] for r in train]),
        'val_schema_passed': report['val']['metrics']['schema_valid_rate'] == 1,
        'reload_identical': reloaded_text == after[0]['prediction'],
        'distinct_image_pixels': len(set(pixel_hashes)) == len(train)}
    gate = {'protocol': 'foodlens_repair_v1', 'full_training_allowed': all(checks.values()), 'checks': checks,
            'initial_mode': args.mode, 'initial_cohort': initial_cohort,
            'trained_cohort': 'fresh_lora' if args.mode == 'fresh' else 'adapter_warm_start',
            'identity': identity(args.model_path, checkpoint, root, config), 'verified_adapter': checkpoint,
            'fixed_ids': {s: [r['dish_id'] for r in rows] for s, rows in [('train', train), ('val', val)]},
            'train_teacher_loss_before': before_loss, 'train_teacher_loss_after': after_loss,
            'train_metrics': report['train']['metrics'], 'val_metrics': report['val']['metrics'],
            'note': 'small fixed subset only; no claim of full-validation accuracy; no full training launched'}
    write_json(output / 'gate.json', gate)
    print(json.dumps(gate, ensure_ascii=False, indent=2), flush=True)
    return gate['full_training_allowed']


def _training_env():
    import os
    return {**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
            'PYTHONUNBUFFERED': '1', 'PYTHONIOENCODING': 'utf-8'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--mode', choices=('fresh', 'adapter'), default='adapter')
    parser.add_argument('--adapter', help='仅 adapter 模式必需；fresh 模式禁止提供')
    parser.add_argument('--data-root', required=True, help='已经准备好的原数据目录；不解压、不重制数据')
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda', 'xpu'), default='cuda')
    parser.add_argument('--train-samples', type=int, default=4)
    parser.add_argument('--val-samples', type=int, default=4)
    parser.add_argument('--max-steps', type=int, default=40)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--stage', choices=('preflight', 'single', 'micro'), default='preflight',
                        help='默认仅检查已有资产；micro 才会执行小样本 LoRA 更新')
    parser.add_argument('--authorize-model-run', action='store_true', help='显式允许 single/micro；预检不需要')
    args = parser.parse_args()
    if args.mode == 'adapter' and not args.adapter:
        parser.error('adapter mode requires --adapter; without old weights use --mode fresh')
    if args.mode == 'fresh' and args.adapter:
        parser.error('fresh mode forbids --adapter; it cannot masquerade as historical recovery')
    if args.stage != 'preflight' and not args.preflight_only and not args.authorize_model_run:
        parser.error('single/micro require explicit --authorize-model-run; no model was loaded')
    if not 2 <= args.train_samples <= 8 or not 1 <= args.val_samples <= 16 or not 1 <= args.max_steps <= 100:
        parser.error('requires 2..8 train, 1..16 val and 1..100 optimizer steps')
    output = Path(args.output).resolve()
    for asset in (args.model_path, args.adapter, args.data_root):
        if asset and output.is_relative_to(Path(asset).resolve()):
            parser.error('output must be outside original model, adapter and data directories')
    output.mkdir(parents=True, exist_ok=False)
    readiness = preflight(args.model_path, args.adapter, args.data_root, args.mode, args.stage)
    write_json(output / 'preflight.json', readiness)
    if not readiness['ready'] or args.preflight_only or args.stage == 'preflight':
        print(json.dumps(readiness, ensure_ascii=False, indent=2))
        return 0 if readiness['ready'] else 2
    try:
        passed = run_validation(args, output)
    except Exception as exc:
        write_json(output / 'failure.json', {'stage': 'validation', 'error': f'{type(exc).__name__}: {exc}',
                                            'full_training_allowed': False})
        raise
    return 0 if passed else 2


if __name__ == '__main__':
    raise SystemExit(main())
