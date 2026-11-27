"""Kaggle 只读数据挂载准备、旧断点迁移和 CUDA 预检。"""
import argparse
import json
from pathlib import Path, PurePosixPath
import shutil
from .checkpoint import file_sha256
from .data import read_annotations, load_image
from .prepare_colab_data import COUNTS, prepare_data as prepare_zip_data


ARCHIVES = ('annotations.zip', 'images.zip')
STEP25_CHECKPOINT = 'checkpoint-000025'
DATA_MARKER = '.kaggle_foodlens_ready.json'


def mounted_directory(input_root, selected):
    """只读取挂载目录，拒绝绝对路径、相对路径或软链接绕出挂载点。"""
    root = Path(input_root).resolve()
    directory = (root / selected).resolve()
    if not directory.is_relative_to(root):
        raise ValueError(f'输入目录必须在 {root} 内：{directory}')
    if not directory.is_dir():
        raise FileNotFoundError(f'找不到 Kaggle 挂载目录：{directory}；请先在 Add Input 中挂载私有 Dataset')
    return directory


def mounted_dataset_dir(input_root, selected=None):
    """兼容旧入口，自动识别唯一的解压数据或同目录 ZIP 对。"""
    return dataset_layout(input_root, selected)['directory']


def dataset_layout(input_root='/kaggle/input', selected=None):
    """递归识别包装目录；任一组件有歧义就停止，不按名称或数量猜测。"""
    root = mounted_directory(input_root, '.')
    search = mounted_directory(root, selected) if selected else root
    annotations = sorted({p.parent for p in search.rglob('train.jsonl') if p.is_file()
                          and all((p.parent / f'{s}.jsonl').is_file() for s in COUNTS)})
    images = sorted({p.parent for p in search.rglob('train') if p.is_dir()
                     and all((p.parent / s).is_dir() for s in COUNTS)})
    archives = sorted({p.parent for p in search.rglob(ARCHIVES[0]) if p.is_file()
                       and (p.parent / ARCHIVES[1]).is_file()})
    if len(annotations) > 1 or len(images) > 1 or len(archives) > 1 or (archives and (annotations or images)):
        raise ValueError(f'多个候选数据目录，请设置 DATASET_DIR 到唯一数据源；'
                         f'annotations={annotations}, images={images}, ZIP={archives}')
    if annotations and images:
        ann, img = annotations[0], images[0]
        if search == root and (ann == root or img == root or ann.relative_to(root).parts[0] != img.relative_to(root).parts[0]):
            raise ValueError('annotations/images 必须属于同一个 Dataset；请设置 DATASET_DIR')
        directory = next(p for p in (ann, *ann.parents) if img.is_relative_to(p))
        layout = {'kind': 'directory', 'directory': directory, 'annotations': ann, 'images': img}
    elif archives:
        directory = archives[0]
        layout = {'kind': 'zip', 'directory': directory}
    else:
        missing = [name for name in ARCHIVES if not (search / name).is_file()]
        raise FileNotFoundError(f'{search} 未找到唯一完整的 annotations/images 目录或 '
                                f'annotations.zip 和 images.zip；缺少：{", ".join(missing)}；请检查 Add Input')
    paths = ([layout['annotations'], layout['images']] if layout['kind'] == 'directory'
             else [directory / name for name in ARCHIVES])
    if any(not p.resolve().is_relative_to(search) for p in paths):
        raise ValueError(f'数据源不得指向 {search} 之外')
    return layout


def validate_dataset_files(annotations, images, expected_counts):
    """只读核对所有引用、文件数、哈希及完整解码；不修复或重写原始数据。"""
    annotations, images = Path(annotations), Path(images)
    files, splits = {}, {}
    seen_ids, seen_images = set(), set()
    # 不允许数据内部的链接绕出真实源根；仅准备后的两个根目录可以是链接。
    for folder in (annotations, images):
        for path in folder.rglob('*'):
            if path.is_symlink() or not path.resolve().is_relative_to(folder.resolve()):
                raise ValueError(f'unsafe source link/path: {path}')
    for split, expected in expected_counts.items():
        annotation = annotations / f'{split}.jsonl'
        rows = read_annotations(annotation)
        if len(rows) != expected:
            raise ValueError(f'{split}: expected {expected} annotations, found {len(rows)}')
        files[f'raw/annotations/{split}.jsonl'] = {
            'real_path': str(annotation.resolve()), 'bytes': annotation.stat().st_size,
            'sha256': file_sha256(annotation)}
        references = set()
        for row in rows:
            reference = row.get('image')
            if not isinstance(reference, str):
                raise ValueError(f'{split}: missing image reference')
            relative = PurePosixPath(reference)
            if (row.get('split') != split or relative.parts[:2] != ('images', split)
                    or '..' in relative.parts or '\\' in reference or ':' in reference):
                raise ValueError(f'{split}: annotation split/image path mismatch: {reference}')
            path = images.joinpath(*relative.parts[1:]).resolve()
            if not path.is_relative_to((images / split).resolve()):
                raise ValueError(f'unsafe image reference: {reference}')
            if not path.is_file():
                raise FileNotFoundError(f'missing annotated image: {path}')
            if row.get('dish_id') is None or row['dish_id'] in seen_ids or path in seen_images:
                raise ValueError(f'duplicate dish_id or image reference: {row.get("dish_id")}: {reference}')
            seen_ids.add(row['dish_id'])
            seen_images.add(path)
            references.add(path)
        actual = {p.resolve() for p in (images / split).rglob('*') if p.is_file()}
        if actual != references or len(actual) != expected:
            raise ValueError(f'{split}: image file count/reference mismatch: files={len(actual)}, '
                             f'references={len(references)}, unreferenced={sorted(map(str, actual - references))}')
        for path in sorted(actual):
            try:
                load_image(path)  # load() 完整解码，不只读图片头。
            except Exception as exc:
                raise ValueError(f'image cannot be decoded: {path}: {exc}') from exc
            relative = 'images/' + path.relative_to(images.resolve()).as_posix()
            files[relative] = {'real_path': str(path), 'bytes': path.stat().st_size, 'sha256': file_sha256(path)}
        splits[split] = {'annotations': len(rows), 'image_files': len(actual), 'matched_images': len(references),
                         'duplicate_references': 0, 'missing_images': 0, 'decoded_images': len(actual)}
    extra = [str(p) for p in images.rglob('*') if p.is_file() and p.resolve() not in seen_images]
    if extra:
        raise ValueError(f'unreferenced image files outside splits: {extra}')
    return {'splits': splits, 'files': files, 'annotation_files': len(expected_counts),
            'image_files': len(seen_images), 'validated_file_count': len(files), 'validation_passed': True}


def link_or_copy_directory(source, target):
    """优先链接完整目录；系统不支持链接时才复制，并检查剩余空间。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f'refusing to overwrite {target}')
    try:
        target.symlink_to(source, target_is_directory=True)
        return 'symlink'
    except OSError:
        if target.exists() or target.is_symlink():
            raise FileExistsError(f'failed link left an existing target: {target}')
        required = sum(p.stat().st_size for p in source.rglob('*') if p.is_file())
        if shutil.disk_usage(target.parent).free < required:
            raise OSError(f'not enough disk space for controlled copy: {source}')
        shutil.copytree(source, target)
        return 'copy'


def prepare_kaggle_data(input_root='/kaggle/input', selected=None,
                        destination='/kaggle/working/foodlens_data', report_path=None,
                        expected_counts=None, cache_dir=None):
    """统一两种输入；报告包含真实路径和每个文件 SHA256，失败时不覆盖数据。"""
    input_root, root = Path(input_root).resolve(), Path(destination).resolve()
    counts = COUNTS if expected_counts is None else expected_counts
    cache = Path(cache_dir).resolve() if cache_dir else root.parent / 'foodlens_archives'
    report_path = Path(report_path).resolve() if report_path else None
    for path in (root, cache, report_path):
        if path and (path.is_relative_to(input_root) or input_root.is_relative_to(path)):
            raise ValueError('destination/cache/report must be outside the read-only input root')
    if report_path and report_path.is_relative_to(root):
        raise ValueError('report must be outside the prepared data directory')
    report = {'data_root': str(root), 'expected_counts': counts, 'validation_passed': False}
    try:
        layout = dataset_layout(input_root, selected)
        report['source'] = {key: str(value) for key, value in layout.items()}
        report['source_file_count'] = sum(p.is_file() for p in layout['directory'].rglob('*'))
        if layout['kind'] == 'zip':
            report['archives'] = {name: {'real_path': str((layout['directory'] / name).resolve()),
                                        'sha256': file_sha256(layout['directory'] / name),
                                        'bytes': (layout['directory'] / name).stat().st_size} for name in ARCHIVES}
            prepared = prepare_zip_data(layout['directory'], root, cache, counts)
            report.update(reused=prepared['reused'], storage={'annotations': 'extracted', 'images': 'extracted'})
            report.update(validate_dataset_files(root / 'raw/annotations', root / 'images', counts))
        else:
            validated = validate_dataset_files(layout['annotations'], layout['images'], counts)
            marker = root / DATA_MARKER
            if root.exists():
                if not marker.is_file():
                    raise FileExistsError(f'{root} exists without a completed preparation marker; choose a new directory')
                saved = json.loads(marker.read_text(encoding='utf-8'))
                if (saved['source'] != report['source'] or saved['expected_counts'] != counts
                        or saved['files'] != validated['files']):
                    raise ValueError('prepared data does not match source files/counts; no files overwritten')
                storage = saved['storage']
                reused = True
            else:
                root.mkdir(parents=True, exist_ok=False)
                storage = {name: link_or_copy_directory(layout[name], root / relative) for name, relative in
                           (('annotations', 'raw/annotations'), ('images', 'images'))}
                reused = False
            staged = validate_dataset_files(root / 'raw/annotations', root / 'images', counts)
            staged_hashes = {name: info['sha256'] for name, info in staged['files'].items()}
            source_hashes = {name: info['sha256'] for name, info in validated['files'].items()}
            if staged_hashes != source_hashes:
                raise ValueError('prepared file missing/changed; no files overwritten')
            report.update(validated, storage=storage, reused=reused)
            if not reused:
                with marker.open('x', encoding='utf-8') as stream:
                    json.dump(report, stream, ensure_ascii=False, indent=2)
        report['prepared_real_paths'] = {'annotations': str((root / 'raw/annotations').resolve()),
                                         'images': str((root / 'images').resolve())}
        if report_path:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        return report
    except Exception as exc:
        report.update(validation_passed=False, error=f'{type(exc).__name__}: {exc}')
        if report_path:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        raise


def stage25_for_kaggle(input_root, selected, destination):
    """只改临时副本的指针；现有诊断模块继续校验断点、签名和数据。"""
    source = mounted_directory(input_root, selected)
    pointer_file = source / 'last_checkpoint.json'
    if not pointer_file.is_file():
        raise FileNotFoundError(f'旧实验缺少 {pointer_file}；请上传完整 schema_step25 目录')
    pointer = PurePosixPath(json.loads(pointer_file.read_text(encoding='utf-8'))['path'])
    # Colab 保存的是绝对路径，迁移时只允许定位训练代码保存的最终 25 步目录。
    if (pointer.name != STEP25_CHECKPOINT or '..' in pointer.parts
            or (not pointer.is_absolute() and pointer != PurePosixPath(STEP25_CHECKPOINT))):
        raise ValueError(f'旧实验指针必须指向 {STEP25_CHECKPOINT}：{pointer}')
    checkpoint = mounted_directory(source, STEP25_CHECKPOINT)
    destination = Path(destination).resolve()
    if destination.is_relative_to(Path(input_root).resolve()):
        raise ValueError('旧实验临时副本必须位于 Kaggle 挂载目录之外')
    reports = ('run.json', 'steps.jsonl', 'monitor/step-000025.json')
    for relative in reports:
        report = source / relative
        if not report.is_file() or not report.resolve().is_relative_to(source):
            raise FileNotFoundError(f'旧实验缺少有效报告：{report}；请上传完整 schema_step25 目录')
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copytree(checkpoint, destination / STEP25_CHECKPOINT)
    for relative in reports:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, target)
    (destination / pointer_file.name).write_text(json.dumps({'path': STEP25_CHECKPOINT}), encoding='utf-8')
    return destination


def probe_cuda():
    """实际执行与现有推理同精度的 CUDA 运算；不可用时不回退到 CPU。"""
    try:
        import torch

        if not torch.version.cuda or not torch.cuda.is_available():
            raise RuntimeError(f'torch={torch.__version__}, build CUDA={torch.version.cuda}')
        tensor = torch.ones((2, 2), dtype=torch.float32, device='cuda:0')
        if (tensor @ tensor)[0, 0].item() != 2.0:
            raise RuntimeError('CUDA float32 matrix multiplication returned an unexpected result')
        properties = torch.cuda.get_device_properties(0)
        if 'T4' not in properties.name:
            raise RuntimeError(f'expected NVIDIA T4, found {properties.name}')
        return {'torch': torch.__version__, 'cuda': torch.version.cuda, 'available': True,
                'device': 'cuda:0', 'device_count': torch.cuda.device_count(),
                'gpu': properties.name, 'memory_bytes': properties.total_memory,
                'compute_capability': list(torch.cuda.get_device_capability(0)),
                'float32_matmul_ok': True}
    except Exception as exc:
        raise RuntimeError('Kaggle CUDA 预检失败：请选择 GPU T4 或重置 GPU 会话；不会回退到 CPU。'
                           f' 原因：{exc}') from exc


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cuda-report', required=True, type=Path)
    args = parser.parse_args()
    try:
        report = probe_cuda()
    except RuntimeError as exc:
        args.cuda_report.write_text(json.dumps({'error': str(exc)}, ensure_ascii=False, indent=2), encoding='utf-8')
        raise
    args.cuda_report.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report))
