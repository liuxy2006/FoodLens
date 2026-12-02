"""在成员 C 的原图上批量运行成员 A 的离线 caption 推理。"""
import argparse
import hashlib
import json
from pathlib import Path
from runpy import run_path

from .checkpoint import file_sha256
from .data import image_path, load_image, read_annotations


SPLITS = ('train', 'val', 'test')


def verify_sha256(path, checksum, *, windows_text=False):
    parts = Path(checksum).read_text(encoding='utf-8-sig').lstrip().split(maxsplit=1)
    actual = file_sha256(path)
    expected = parts[0].lower() if parts else ''
    if actual == expected:
        return actual
    if windows_text:
        # 上游词表的哈希来自 CRLF 文件，GitHub 上的同一词表是 LF。
        content = Path(path).read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
        if hashlib.sha256(content).hexdigest() == expected:
            return actual
    raise ValueError(f'SHA256 mismatch for {path}: got {actual}')


class MemberAAdapter:
    def __init__(self, source_root, checkpoint, checksum, device='cpu'):
        """从可信的 A 源码目录复用定义，避免与 C checkout 的包名冲突。"""
        root = Path(source_root).resolve()
        config_path = root / 'configs/model_a.yaml'
        if not config_path.is_file():
            raise FileNotFoundError(f'member A config not found: {config_path}')
        self.checkpoint_sha256 = verify_sha256(checkpoint, checksum)
        load_config = run_path(str(root / 'task1_caption/config.py'))['load_config']
        self.config = load_config(config_path)
        text_config = self.config['text']
        vocabulary_path = root / text_config['vocabulary_path']
        verify_sha256(vocabulary_path, vocabulary_path.with_suffix(vocabulary_path.suffix + '.sha256'),
                      windows_text=True)
        vocabulary_class = run_path(str(root / 'data/text.py'))['Vocabulary']
        self.vocabulary = vocabulary_class.load(vocabulary_path)
        if (self.vocabulary.tokenizer.mode != text_config['tokenizer_mode']
                or self.vocabulary.tokenizer.lowercase != text_config['lowercase']):
            raise ValueError('member A vocabulary tokenizer does not match model_a.yaml')

        import torch
        build_transform = run_path(str(root / 'data/transforms.py'))['build_resnet_transform']
        captioner = run_path(str(root / 'task1_caption/model_a.py'))['ResNet50GRUCaptioner']
        model_config = self.config['model']
        model = captioner(
            vocab_size=len(self.vocabulary), pad_id=self.vocabulary.pad_id,
            embedding_dim=model_config['embedding_dim'], hidden_dim=model_config['hidden_dim'],
            dropout=model_config['dropout'], pretrained_encoder=False, encoder_mode='frozen',
        )
        # 原版训练 loader 会读取 optimizer 等对象。这里仅恢复模型张量。
        checkpoint_data = torch.load(checkpoint, map_location='cpu', weights_only=True)
        state_dict = checkpoint_data['model_state']
        model.load_state_dict(state_dict, strict=True)
        self.tensor_shapes = {name: list(value.shape) for name, value in state_dict.items()}
        self.device = device
        self.model = model.to(device).eval()
        self.transform = build_transform(self.config['data']['image_size'], training=False)

    def caption(self, image):
        return self.caption_batch([image])[0][0]

    def caption_batch(self, images):
        """只接收原始图片路径，按输入顺序返回 (caption, token_ids)。"""
        import torch
        tensors = []
        for path in images:
            with load_image(path) as rgb:
                tensors.append(self.transform(rgb))
        batch = torch.stack(tensors).to(self.device)
        with torch.inference_mode():
            sequences = self.model.generate(batch, self.vocabulary.bos_id,
                                            self.vocabulary.eos_id, self.config['text']['max_length'])
        return [(self.vocabulary.decode_text(ids), ids) for ids in sequences]


def caption_sample_id(row):
    return row.get('sample_id') or row['dish_id']


def caption_records(adapter, rows, data_root, batch_size):
    """只把图片路径传给 A，ID 和相对路径保留在传输记录中。"""
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    ids = [caption_sample_id(row) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate annotation sample_id')
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        paths = [image_path(data_root, row['image']) for row in batch]
        for row, (caption, token_ids) in zip(batch, adapter.caption_batch(paths), strict=True):
            yield {'sample_id': caption_sample_id(row), 'task': 'image_caption',
                   'model_name': 'resnet50_gru', 'decode_strategy': 'greedy',
                   'caption': caption, 'token_ids': token_ids, 'image_path': row['image']}


def read_captions(path):
    records = {}
    for row in read_annotations(path):
        sample_id = row['sample_id']
        if not isinstance(sample_id, str) or not sample_id or sample_id in records:
            raise ValueError(f'invalid or duplicate caption sample_id: {sample_id!r}')
        if not isinstance(row['caption'], str) or not isinstance(row['image_path'], str):
            raise ValueError(f'caption and image_path must be strings for {sample_id}')
        records[sample_id] = row
    return records


def generate_split(adapter, data_root, split, output_root, batch_size, limit=None):
    if split not in SPLITS:
        raise ValueError(f'unsupported split: {split}')
    source = Path(data_root) / 'raw/annotations' / f'{split}.jsonl'
    rows = read_annotations(source)[:limit]
    if any(row.get('split') != split for row in rows):
        raise ValueError(f'annotation split mismatch in {source}')
    output = Path(output_root) / f'{split}.jsonl'
    if output.exists():
        raise FileExistsError(output)
    records = list(caption_records(adapter, rows, data_root, batch_size))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--member-a-root', required=True, help='可信的成员 A 源码目录')
    parser.add_argument('--checkpoint', default='outputs/model_a/best.pt')
    parser.add_argument('--sha256', help='成员 A 提供的 best.pt SHA256 文件，默认在权重旁')
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--split', nargs='+', choices=SPLITS, default=SPLITS)
    parser.add_argument('--output-root', default='outputs/member_c/member_a_captions')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--limit', type=int, help='每个划分仅处理前 N 张图片')
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in (args.batch_size, args.limit)):
        parser.error('--limit and --batch-size must be positive')
    adapter = MemberAAdapter(args.member_a_root, args.checkpoint,
                             args.sha256 or args.checkpoint + '.sha256', args.device)
    batch_size = args.batch_size or adapter.config['training']['batch_size']
    print(f'best.pt SHA256 {adapter.checkpoint_sha256}, strict load: {len(adapter.tensor_shapes)} tensors')
    for split in args.split:
        print(generate_split(adapter, args.data_root, split, args.output_root, batch_size, args.limit))


if __name__ == '__main__':
    main()
