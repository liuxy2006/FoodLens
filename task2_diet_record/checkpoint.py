
"""不可覆盖的训练断点，完整性校验通过后才允许恢复。"""
import hashlib
import json
import shutil
from pathlib import Path
import random


PROCESSOR_ASSETS = (
    'tokenizer.json',
    'tokenizer_config.json',
    'preprocessor_config.json',
    'processor_config.json',
    'special_tokens_map.json',
    'chat_template.json',
)

REQUIRED_CHECKPOINT_FILES = {
    'training_state.pt',
    'metadata.json',
    'adapter_config.json',
    'adapter_model.safetensors',
    'preprocessor_config.json',
    'tokenizer_config.json',
    'tokenizer.json',
}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_resume_signature(saved, current):
    if saved != current:
        different = [
            key for key in set(saved) | set(current)
            if saved.get(key) != current.get(key)
        ]
        raise ValueError(
            f'resume configuration/data/model mismatch: {sorted(different)}'
        )


def ensure_processor_assets(destination, source):
    """从原始模型快照补齐处理器保存时遗漏的文件。"""
    destination = Path(destination)
    source = Path(source)
    copied = []

    for name in PROCESSOR_ASSETS:
        src = source / name
        dst = destination / name

        if not dst.is_file() and src.is_file():
            shutil.copy2(src, dst)
            copied.append(name)

    return copied


def inspect_checkpoint(path):
    """纯文件检查，无须加载 torch。"""
    path = Path(path).resolve()
    manifest_path = path / 'READY.json'

    if not manifest_path.is_file():
        raise ValueError(f'checkpoint READY.json missing: {path}')

    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    files = manifest.get('files', {})

    for relative, expected in files.items():
        candidate = (path / relative).resolve()

        if not candidate.is_relative_to(path):
            raise ValueError(f'checkpoint path escapes directory: {relative}')

        if not candidate.is_file():
            raise ValueError(f'checkpoint file missing: {relative}')

        if file_sha256(candidate) != expected:
            raise ValueError(f'checkpoint integrity mismatch: {relative}')

    missing = REQUIRED_CHECKPOINT_FILES - set(files)

    if missing:
        raise ValueError(
            f'incomplete checkpoint manifest; missing files: {sorted(missing)}'
        )

    return json.loads((path / 'metadata.json').read_text(encoding='utf-8'))


def save_checkpoint(
    path,
    model,
    processor,
    optimizer,
    metadata,
    processor_source=None
):
    import numpy as np
    import torch

    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)

    # 1. 保存 LoRA 模型
    model.save_pretrained(path, safe_serialization=True)

    # 2. 保存 Processor
    processor.save_pretrained(path)

    # 3. 从原始模型快照补齐缺失的处理器文件
    copied = []
    if processor_source is not None:
        copied = ensure_processor_assets(path, processor_source)

    if copied:
        print('补齐处理器文件:', copied, flush=True)

    # 4. 保存优化器和随机数状态
    np_state = np.random.get_state()

    state = {
        'optimizer': optimizer.state_dict(),
        'torch_rng': torch.get_rng_state(),
        'python_rng': random.getstate(),
        'numpy_rng': [
            np_state[0],
            np_state[1].tolist(),
            *np_state[2:]
        ],
        'cuda_rng': (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else []
        )
    }

    torch.save(state, path / 'training_state.pt')

    # 5. 保存元数据
    (path / 'metadata.json').write_text(
        json.dumps(metadata, indent=2),
        encoding='utf-8'
    )

    # 6. 计算全部文件 SHA256
    files = {
        p.relative_to(path).as_posix(): file_sha256(p)
        for p in path.rglob('*')
        if p.is_file()
    }

    # 7. 写入 READY 前先检查必需文件
    missing = REQUIRED_CHECKPOINT_FILES - set(files)

    if missing:
        raise RuntimeError(
            f'Cannot create complete checkpoint. '
            f'Missing files: {sorted(missing)}'
        )

    # READY 最后写入，避免不完整断点被识别为成功
    ready = {'files': files}

    (path / 'READY.json').write_text(
        json.dumps(ready, indent=2),
        encoding='utf-8'
    )

    # 8. 保存后立即进行完整性复核
    inspect_checkpoint(path)

    print(
        f'Checkpoint verified: {path}',
        flush=True
    )


def restore_training_state(path, optimizer):
    import numpy as np
    import torch

    # 只恢复经完整性核对的断点
    inspect_checkpoint(path)

    state = torch.load(
        Path(path) / 'training_state.pt',
        map_location='cpu',
        weights_only=True
    )

    optimizer.load_state_dict(state['optimizer'])

    random.setstate(state['python_rng'])

    np_state = state['numpy_rng']

    np.random.set_state((
        np_state[0],
        np.asarray(np_state[1], dtype=np.uint32),
        *np_state[2:]
    ))

    torch.set_rng_state(state['torch_rng'])

    if state['cuda_rng'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda_rng'])
