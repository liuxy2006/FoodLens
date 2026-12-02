"""独立的 v2 只读审计和无损准备；Test 仅做静态检查，不拟合任何参数。"""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import stat
from zipfile import ZipFile

from .checkpoint import file_sha256
from .schema import SCHEMA, NUMERIC_FIELDS, parse_output, validate_record

SPLITS = ('train', 'val', 'test')
VERSION = 'nutrition5k-student-v2'
FIELDS = ('schema_version', 'dish_id', 'image', 'split', 'target', 'target_text', 'metadata')
META_FIELDS = ('items_mode', 'item_count', 'items_mass_coverage', 'mass_warning')
FIELD_MAPPING = {key: key for key in (*FIELDS, 'target.items', 'target.items[].name',
                'target.items[].weight_g', *(f'target.{k}' for k in NUMERIC_FIELDS),
                *(f'metadata.{k}' for k in (*META_FIELDS, 'label_source', 'label_revision')))}
UNITS = {key: 'kcal' if key == 'total_calories_kcal' else 'g'
         for key in ('items[].weight_g', *NUMERIC_FIELDS)}


def ignored_member(name):
    path = PurePosixPath(name)
    return name.endswith('/') or '__MACOSX' in path.parts or path.name.startswith('._')


def safe_member(info):
    path = PurePosixPath(info.filename)
    if (path.is_absolute() or '..' in path.parts or '\\' in info.filename or ':' in info.filename
            or stat.S_ISLNK(info.external_attr >> 16)):
        raise ValueError(f'unsafe ZIP member: {info.filename}')


def validate_v2_row(row, split):
    """外层来源契约单独检查；目标仍采用全量比对确认兼容的严格 Schema。"""
    errors = []
    if not isinstance(row, dict) or set(row) != set(FIELDS):
        return ['v2 row must contain exactly schema_version/dish_id/image/split/target/target_text/metadata']
    if row['schema_version'] != VERSION:
        errors.append('not nutrition5k-student-v2; no v1 fallback')
    if split not in SPLITS or row['split'] != split:
        errors.append('split mismatch')
    if not isinstance(row['dish_id'], str) or not row['dish_id'].strip():
        errors.append('invalid dish_id')
    reference = row['image']
    parts = PurePosixPath(reference).parts if isinstance(reference, str) else ()
    if (len(parts) != 3 or parts[:2] != ('images', split) or '..' in parts
            or not isinstance(reference, str) or '\\' in reference or ':' in reference
            or PurePosixPath(reference).stem != row['dish_id']):
        errors.append('unsafe, wrong-split or mismatched image path')
    target_errors = validate_record(row['target'])
    errors.extend(target_errors)
    try:
        if parse_output(row['target_text']) != row['target']:
            errors.append('target_text differs from target')
    except (ValueError, TypeError) as exc:
        errors.append(f'invalid target_text: {exc}')
    meta = row['metadata']
    if not isinstance(meta, dict) or not set(META_FIELDS) <= set(meta) or set(meta) - {*META_FIELDS, 'label_source', 'label_revision'}:
        errors.append('invalid v2 metadata fields')
    else:
        if meta['items_mode'] != 'full_recipe':
            errors.append('unexpected items_mode; inspect new label definition before preparing')
        if type(meta['item_count']) is not int or meta['item_count'] < 0:
            errors.append('item_count must be a nonnegative integer')
        elif not target_errors and meta['item_count'] != len(row['target']['items']):
            errors.append('metadata.item_count differs from target.items length')
        coverage = meta['items_mass_coverage']
        if type(coverage) not in (int, float) or not math.isfinite(coverage) or coverage < 0:
            errors.append('items_mass_coverage must be finite and nonnegative')
        if type(meta['mass_warning']) is not bool:
            errors.append('mass_warning must be boolean')
        if 'label_source' in meta and not isinstance(meta['label_source'], str):
            errors.append('label_source must be a string')
        if 'label_revision' in meta and not isinstance(meta['label_revision'], dict):
            errors.append('label_revision must be an object')
    # 不检查原料和=总量，不重算 coverage/warning；原注释计算规则没有提供。
    return errors


def read_v2_archive(archive):
    """只读真实 split 文件，排除 AppleDouble，不从其他版本补记录。"""
    result = {}
    with ZipFile(archive) as zipped:
        members = [info for info in zipped.infolist() if not ignored_member(info.filename)]
        for info in members:
            safe_member(info)
        for split in SPLITS:
            found = [info for info in members if PurePosixPath(info.filename).name == split + '.jsonl']
            if len(found) != 1:
                raise ValueError(f'expected exactly one real {split}.jsonl, found {len(found)}')
            payload = zipped.read(found[0])
            rows = []
            for line, text in enumerate(payload.decode('utf-8-sig').splitlines(), 1):
                try:
                    rows.append(parse_output(text))
                except (ValueError, TypeError) as exc:
                    raise ValueError(f'{found[0].filename}:{line}: {exc}') from exc
            if not rows:
                raise ValueError(f'empty {split}')
            result[split] = {'member': found[0].filename, 'payload': payload, 'rows': rows,
                             'sha256': hashlib.sha256(payload).hexdigest()}
    return result


def image_members(zipped, references, strict=True):
    """匹配 images/split/file 或 split/file 包装路径，歧义和越界均拒绝。"""
    lookup = defaultdict(list)
    for info in zipped.infolist():
        if ignored_member(info.filename):
            continue
        safe_member(info)
        parts = PurePosixPath(info.filename).parts
        if len(parts) >= 2 and parts[-2] in SPLITS:
            lookup['images/' + '/'.join(parts[-2:])].append(info.filename)
    selected = {}
    for reference in references:
        matches = lookup[reference]
        if len(matches) != 1:
            if strict:
                raise ValueError(f'missing/ambiguous image {reference}: {matches}')
            continue
        selected[reference] = matches[0]
    return selected


def audit_v2(archive, images_archive):
    """全量静态审计；不挑选 Test 样本，不计算用于调参的 Test 标签分布。"""
    from PIL import Image
    data = read_v2_archive(archive)
    report = {'source': str(Path(archive).resolve()), 'source_sha256': file_sha256(archive),
              'images_source': str(Path(images_archive).resolve()), 'images_source_sha256': file_sha256(images_archive),
              'splits': {}, 'field_profiles': {}, 'image_inventory': {},
              'scope': 'static integrity only; test is never fitted, generated or used for tuning'}
    profiles = defaultdict(Counter)
    def walk(value, path='row'):
        profiles[path][type(value).__name__] += 1
        if isinstance(value, dict):
            for key, child in value.items():
                walk(child, path + '.' + key)
        elif isinstance(value, list):
            for child in value:
                walk(child, path + '[]')
    owners = {name: defaultdict(list) for name in ('dish_id', 'image_path', 'file_sha256', 'rgb_pixel_sha256')}
    references = [r.get('image') for part in data.values() for r in part['rows'] if isinstance(r, dict) and isinstance(r.get('image'), str)]
    with ZipFile(images_archive) as zipped:
        try:
            selected = image_members(zipped, references, strict=False)
        except ValueError as exc:
            selected = {}
            report['image_layout_error'] = str(exc)
        for split, part in data.items():
            failures, image_failures, mass, revisions = [], [], [], []
            ids, paths = Counter(), Counter()
            decoded = target_valid = consistent = 0
            for index, row in enumerate(part['rows']):
                walk(row)
                errors = validate_v2_row(row, split)
                if errors:
                    failures.append({'row': index, 'errors': errors})
                if not isinstance(row, dict):
                    continue
                dish, reference = row.get('dish_id'), row.get('image')
                ids[str(dish)] += 1; paths[str(reference)] += 1
                owners['dish_id'][str(dish)].append([split, dish])
                owners['image_path'][str(reference)].append([split, dish])
                if not validate_record(row.get('target')):
                    target_valid += 1
                    t = row['target']
                    difference = sum(item['weight_g'] for item in t['items']) - t['total_weight_g']
                    if abs(difference) > 0.10000001:
                        mass.append({'dish_id': dish, 'difference_g': difference})
                try:
                    consistent += parse_output(row.get('target_text')) == row.get('target')
                except (ValueError, TypeError):
                    pass
                if isinstance(row.get('metadata'), dict) and 'label_revision' in row['metadata']:
                    revisions.append({'dish_id': dish, 'metadata': row['metadata']})
                try:
                    raw = zipped.read(selected[reference])
                    with Image.open(io.BytesIO(raw)) as image:
                        image.load()
                        rgb = image.convert('RGB')
                        pixel_hash = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
                        size = list(rgb.size)
                    byte_hash = hashlib.sha256(raw).hexdigest()
                    report['image_inventory'][reference] = {'member': selected[reference],
                        'sha256': byte_hash, 'rgb_sha256': pixel_hash, 'size': size}
                    owners['file_sha256'][byte_hash].append([split, dish])
                    owners['rgb_pixel_sha256'][pixel_hash].append([split, dish])
                    decoded += 1
                except (OSError, ValueError, KeyError) as exc:
                    image_failures.append({'dish_id': dish, 'image': reference, 'error': str(exc)})
            n = len(part['rows'])
            report['splits'][split] = {'records': n, 'annotation_sha256': part['sha256'],
                'target_schema_valid': target_valid, 'target_schema_valid_rate': target_valid / n,
                'row_valid': n - len(failures), 'row_valid_rate': (n - len(failures)) / n,
                'target_text_consistent': consistent, 'row_failures': failures,
                'duplicate_dish_ids': {k: v for k, v in ids.items() if v > 1},
                'duplicate_image_paths': {k: v for k, v in paths.items() if v > 1},
                'images_decoded': decoded, 'image_failures': image_failures,
                'mass_mismatches_over_0_1_g': mass, 'revision_provenance': revisions,
                'test_static_only': split == 'test'}
    for path, counts in profiles.items():
        parent = path.rsplit('.', 1)[0] if '.' in path and not path.endswith('[]') else None
        total = sum(counts.values())
        report['field_profiles'][path] = {'types': dict(counts), 'present': total,
            'missing_from_present_parents': max(0, sum(profiles[parent].values()) - total) if parent else 0}
    report['cross_split_overlap'] = {key: [pairs for pairs in groups.values() if len({p[0] for p in pairs}) > 1]
                                    for key, groups in owners.items()}
    train_ids = {r['dish_id'] for r in data['train']['rows'] if isinstance(r, dict) and 'dish_id' in r}
    provenance_errors = []
    for s, part in report['splits'].items():
        for revision in part['revision_provenance']:
            meta = revision['metadata']['label_revision']
            if not isinstance(meta, dict) or not isinstance(meta.get('reference_rice_weights_g', {}), dict):
                provenance_errors.append({'dish_id': revision['dish_id'], 'error': 'invalid revision metadata structure'})
                continue
            refs = [meta.get('reference_dish_id'), *meta.get('reference_rice_weights_g', {})]
            if s != 'train' or any(ref not in train_ids for ref in refs):
                provenance_errors.append({'dish_id': revision['dish_id'], 'reference_ids': refs})
    report['revision_reference_errors'] = provenance_errors
    report['passed'] = (all(p['row_valid_rate'] == 1 and not p['image_failures'] and
        not p['duplicate_dish_ids'] and not p['duplicate_image_paths'] for p in report['splits'].values())
        and not any(report['cross_split_overlap'].values()) and not provenance_errors)
    return report


def prepare_v2(archive, images_archive, destination='prepared_v2'):
    """无损复制原始 JSONL 字节和引用图片；绝不补标签或覆盖已有准备结果。"""
    from PIL import Image
    data = read_v2_archive(archive)
    seen = set()
    for split, part in data.items():
        for i, row in enumerate(part['rows']):
            errors = validate_v2_row(row, split)
            if errors:
                raise ValueError(f'{split}:{i}: {errors}')
            if row['dish_id'] in seen:
                raise ValueError(f'duplicate dish_id: {row["dish_id"]}')
            seen.add(row['dish_id'])
    destination = Path(destination).resolve()
    for original in (archive, images_archive):
        if Path(original).resolve().is_relative_to(destination):
            raise ValueError('prepared output must not contain original archive')
    if any((destination / name).exists() for name in ('raw', 'images', 'MANIFEST.json')):
        raise FileExistsError('prepared output exists; preserve it and choose a new prepared_v2 subdirectory')
    source_hashes = {'annotations_v2.zip': file_sha256(archive), 'images.zip': file_sha256(images_archive)}
    refs = [r['image'] for part in data.values() for r in part['rows']]
    with ZipFile(images_archive) as zipped:
        selected = image_members(zipped, refs)
        annotation_dir = destination / 'raw/annotations'
        annotation_dir.mkdir(parents=True)
        manifest = {'format': 'foodlens_prepared_v2_v1', 'source_sha256': source_hashes,
            'annotation_version': VERSION, 'field_mapping': FIELD_MAPPING,
            'unit_mapping': {key: {'source': unit, 'prepared': unit, 'factor': 1, 'offset': 0}
                             for key, unit in UNITS.items()},
            'conversion': 'identity; JSONL byte-for-byte; image bytes unchanged; no labels synthesized',
            'splits': {}, 'files': {}}
        for split, part in data.items():
            relative = f'raw/annotations/{split}.jsonl'
            with (destination / relative).open('xb') as stream:
                stream.write(part['payload'])
            manifest['files'][relative] = file_sha256(destination / relative)
            manifest['splits'][split] = {'member': part['member'], 'records': len(part['rows']),
                'before_sha256': part['sha256'], 'after_sha256': manifest['files'][relative],
                'usage': 'static_only' if split == 'test' else split}
        for reference, member in selected.items():
            target = destination / reference
            target.parent.mkdir(parents=True, exist_ok=True)
            raw = zipped.read(member)
            # 准备阶段也实际解码，损坏图片不能获得完成标记。
            with Image.open(io.BytesIO(raw)) as image:
                image.load()
            with target.open('xb') as stream:
                stream.write(raw)
            manifest['files'][reference] = hashlib.sha256(raw).hexdigest()
    if source_hashes != {'annotations_v2.zip': file_sha256(archive), 'images.zip': file_sha256(images_archive)}:
        raise ValueError('source archive changed during preparation; no completion manifest written')
    # 完成标记最后写；部分写入不能伪装成已准备完成。
    with (destination / 'MANIFEST.json').open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
    return manifest


def verify_prepared_v2(root, splits=('train', 'val'), verify_images=False):
    """运行前核验规范化来源；默认只看 train/val，静态验收可显式检查全部划分。"""
    root = Path(root).resolve()
    manifest = json.loads((root / 'MANIFEST.json').read_text(encoding='utf-8'))
    if manifest.get('format') != 'foodlens_prepared_v2_v1' or manifest.get('annotation_version') != VERSION:
        raise ValueError('invalid prepared_v2 completion manifest')
    for split in splits:
        if split not in SPLITS:
            raise ValueError(f'unknown split: {split}')
        relative = f'raw/annotations/{split}.jsonl'
        part = manifest['splits'][split]
        actual = file_sha256(root / relative)
        if actual != part['before_sha256'] or actual != part['after_sha256'] or actual != manifest['files'][relative]:
            raise ValueError(f'prepared_v2 annotation hash mismatch: {split}')
        if verify_images:
            for name, expected in manifest['files'].items():
                if name.startswith(f'images/{split}/'):
                    image = (root / name).resolve()
                    if not image.is_relative_to(root) or file_sha256(image) != expected:
                        raise ValueError(f'prepared_v2 image hash mismatch: {name}')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'prepare'))
    parser.add_argument('--archive', default='data/raw/annotations_v2.zip')
    parser.add_argument('--images-archive', default='data/images.zip')
    parser.add_argument('--output', help='audit JSON output; use a new filename')
    parser.add_argument('--destination', default='prepared_v2')
    args = parser.parse_args()
    if args.action == 'audit':
        if not args.output:
            parser.error('audit requires --output')
        report = audit_v2(args.archive, args.images_archive)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
        print(json.dumps({'passed': report['passed'], 'splits': {s: {k: p[k] for k in
            ('records', 'target_schema_valid_rate', 'row_valid_rate', 'images_decoded')}
            for s, p in report['splits'].items()}}, ensure_ascii=False, indent=2))
        return 0 if report['passed'] else 2
    result = prepare_v2(args.archive, args.images_archive, args.destination)
    print(json.dumps(result['splits'], ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
