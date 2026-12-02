"""固定原版标注来源，复用现有 ZIP 准备和全量静态审计。"""
import argparse
import json
import os
from pathlib import Path
import shutil

from .audit import audit_dataset
from .checkpoint import file_sha256
from .prepare_colab_data import COUNTS, prepare_data

ANNOTATIONS_SHA256 = 'd877e9da81fe0a589220bbf93a218331c678d501611bced476e8cc2a6a743cdf'
V1_SPLIT_SHA256 = {
    'train': '29a3742405361c00f8f8908bec7c5944a762b3e5529e5fd9e84d6bc95265c856',
    'val': 'd0ea314b21c6d97dd3a592f444ac9143024cc91a131facc9343bf42bea086ccc',
    'test': '8e7f3ad1666c344b600fcd8799dc3f61a6cfb466affe9a82ea0e994b25f63b34',
}


def audit_linked_v1(root, report_path, *, progress=None):
    """确认挂载的三个 JSONL 来自原始 v1，再完整解码和审查图片。"""
    root = Path(root)
    for split, expected in V1_SPLIT_SHA256.items():
        path = root / 'raw/annotations' / f'{split}.jsonl'
        if file_sha256(path) != expected:
            raise ValueError(f'original v1 annotation SHA256 mismatch: {path}')
    report = audit_dataset(root, progress=progress)
    report['passed'] = not report['unreferenced_image_files'] and all(
        part['records'] == part['images_loaded'] == part['schema']['valid'] == COUNTS[split]
        and not any(part[key] for key in ('missing_images', 'broken_images', 'duplicate_dish_ids',
                                         'duplicate_image_paths', 'quality_issues'))
        for split, part in report['splits'].items()
    ) and not any(report['cross_split_overlap'].values())
    Path(report_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if not report['passed']:
        raise ValueError(f'v1 audit failed: {report_path}')
    return report


def prepare_v1(annotations, images, output):
    annotations, images, output = (Path(p).resolve() for p in (annotations, images, output))
    if annotations.name != 'annotations.zip' or file_sha256(annotations) != ANNOTATIONS_SHA256:
        raise ValueError('expected the original annotations.zip with the pinned v1 SHA256')
    if images.name != 'images.zip' or not images.is_file():
        raise FileNotFoundError(f'expected the original images.zip: {images}')
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'inputs'
    source.mkdir()
    # Kaggle 的两个 ZIP 可以分开挂载。无法链接时只读复制到新的准备目录。
    for path in (annotations, images):
        link = source / path.name
        try:
            if os.name == 'nt':
                os.link(path, link)
            else:
                link.symlink_to(path)
        except OSError:
            shutil.copyfile(path, link)
    root = output / 'data'
    prepare_data(source, root, output / 'cache')
    report = audit_dataset(root)
    report['annotation_zip_sha256'] = file_sha256(annotations)
    report['passed'] = report['annotation_zip_sha256'] == ANNOTATIONS_SHA256 and all(
        part['records'] == part['images_loaded'] == part['schema']['valid'] == COUNTS[split]
        and not any(part[key] for key in ('missing_images', 'broken_images', 'duplicate_dish_ids',
                                         'duplicate_image_paths', 'quality_issues'))
        for split, part in report['splits'].items()
    ) and not any(report['cross_split_overlap'].values())
    (output / 'v1_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if not report['passed']:
        raise ValueError(f'v1 audit failed: {output / "v1_audit.json"}')
    return root, report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', default='data/raw/annotations.zip')
    parser.add_argument('--images', default='data/images.zip')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root, report = prepare_v1(args.annotations, args.images, args.output)
    print(json.dumps({'data_root': str(root), 'passed': report['passed'],
                      'records': {s: p['records'] for s, p in report['splits'].items()}}, indent=2))
