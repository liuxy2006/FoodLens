"""Kaggle 数据准备 CPU 测试：小图片、临时目录，不连接 Kaggle。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from task2_diet_record.checkpoint import file_sha256
from task2_diet_record.data import image_path, load_image
from task2_diet_record.kaggle_setup import (
    DATA_MARKER, dataset_layout, mounted_dataset_dir, prepare_kaggle_data, link_or_copy_directory,
)


class KaggleDataTests(unittest.TestCase):
    def setUp(self):
        Path('outputs').mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir='outputs')
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.input = self.base / 'kaggle/input'
        self.input.mkdir(parents=True)
        self.source = self.input / 'foodlens-dataset'
        self.destination = self.base / 'kaggle/working/foodlens_data'
        self.report = self.destination.parent / 'run/data_preparation.json'
        self.counts = dict.fromkeys(('train', 'val', 'test'), 1)

    def fixture(self, source=None, ann_prefix='annotations', img_prefix='images'):
        source = source or self.source
        ann, img = source / ann_prefix, source / img_prefix
        ann.mkdir(parents=True)
        for split in self.counts:
            (img / split).mkdir(parents=True)
            Image.new('RGB', (3, 3), 'red').save(img / split / 'food.png')
            row = {'dish_id': split, 'split': split, 'image': f'images/{split}/food.png',
                   'target': {'original': True}, 'target_text': 'preserve exactly'}
            (ann / f'{split}.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
        return ann, img

    def prepare(self):
        return prepare_kaggle_data(self.input, destination=self.destination, report_path=self.report, expected_counts=self.counts)

    def hashes(self, root):
        return {p.relative_to(root).as_posix(): file_sha256(p) for p in root.rglob('*') if p.is_file()}

    def test_unpacked_dataset_default_structure_and_read_only_source(self):
        self.fixture()
        before = self.hashes(self.source)
        self.assertEqual(mounted_dataset_dir(self.input), self.source)
        report = self.prepare()
        self.assertTrue(report['validation_passed'])
        self.assertEqual(report['source_file_count'], 6)
        self.assertEqual(report['validated_file_count'], 6)
        self.assertEqual(report['image_files'], 3)
        self.assertEqual(report['source']['annotations'], str(self.source / 'annotations'))
        self.assertEqual(json.loads(self.report.read_text(encoding='utf-8')), report)
        for split in self.counts:
            self.assertEqual(report['splits'][split]['decoded_images'], 1)
            self.assertEqual((self.destination / f'raw/annotations/{split}.jsonl').read_bytes(),
                             (self.source / f'annotations/{split}.jsonl').read_bytes())
            path = image_path(self.destination, f'images/{split}/food.png')
            self.assertEqual(load_image(path).size, (3, 3))
            self.assertEqual(report['files'][f'images/{split}/food.png']['sha256'], file_sha256(path))
        self.assertEqual(before, self.hashes(self.source))
        self.assertTrue((self.destination / DATA_MARKER).is_file())

    def test_one_and_many_wrapper_directories(self):
        ann, img = self.fixture(ann_prefix='export/v2/raw/annotations', img_prefix='export/v2/photos/images')
        layout = dataset_layout(self.input)
        self.assertEqual(layout['annotations'], ann)
        self.assertEqual(layout['images'], img)
        self.assertEqual(mounted_dataset_dir(self.input, 'foodlens-dataset'), self.source / 'export/v2')
        self.assertTrue(self.prepare()['validation_passed'])

    def test_zip_compatibility_with_nested_archive_contents(self):
        ann, img = self.fixture()
        zipped = self.input / 'zip-version'
        zipped.mkdir()
        for name, folder, prefix in (('annotations', ann, 'export/raw/annotations'), ('images', img, 'export/photos/images')):
            with ZipFile(zipped / f'{name}.zip', 'w') as archive:
                for path in folder.rglob('*'):
                    if path.is_file():
                        archive.write(path, prefix + '/' + path.relative_to(folder).as_posix())
        # 两个数据版本共存时必须明确选择。
        before = self.hashes(self.input)
        with self.assertRaisesRegex(ValueError, 'DATASET_DIR'):
            self.prepare()
        report = prepare_kaggle_data(self.input, zipped, self.destination, self.report, self.counts)
        self.assertTrue(report['validation_passed'])
        self.assertEqual(report['source']['kind'], 'zip')
        self.assertEqual(report['archives']['images.zip']['sha256'], file_sha256(zipped / 'images.zip'))
        self.assertEqual(report['splits']['test']['decoded_images'], 1)
        self.assertEqual(before, self.hashes(self.input))

    def test_ambiguous_annotation_or_image_roots_fail_before_preparing(self):
        ann, img = self.fixture()
        second_ann = self.source / 'duplicate/annotations'
        second_ann.mkdir(parents=True)
        for split in self.counts:
            (second_ann / f'{split}.jsonl').write_bytes((ann / f'{split}.jsonl').read_bytes())
        with self.assertRaisesRegex(ValueError, '多个候选'):
            self.prepare()
        self.assertFalse(self.destination.exists())
        # 通过显式选定原始 annotation 目录仍不能与别的 images 猜测组合。
        with self.assertRaises(FileNotFoundError):
            dataset_layout(self.input, ann)

    def test_multiple_image_roots_fail(self):
        self.fixture()
        for split in self.counts:
            (self.source / 'other/images' / split).mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, '多个候选'):
            self.prepare()

    def test_annotations_and_images_from_different_datasets_are_not_paired(self):
        self.fixture()
        # 模拟两个彼此独立的 Dataset，只提供各自一个组件。
        separate = self.input / 'other-dataset'
        separate.mkdir()
        (self.source / 'images').rename(separate / 'images')
        with self.assertRaisesRegex(ValueError, '同一个 Dataset'):
            self.prepare()

    def test_counts_missing_duplicate_and_mismatched_references(self):
        ann, img = self.fixture()
        annotation = ann / 'train.jsonl'
        original = json.loads(annotation.read_text(encoding='utf-8'))
        cases = [({**original, 'image': 'images/train/missing.png'}, FileNotFoundError, 'missing annotated'),
                 ({**original, 'image': 'images/val/food.png'}, ValueError, 'mismatch'),
                 ({**original, 'image': 'images/train/../val/food.png'}, ValueError, 'mismatch'),
                 ({**original, 'dish_id': 'val'}, ValueError, 'duplicate')]
        for row, exception, message in cases:
            annotation.write_text(json.dumps(row) + '\n', encoding='utf-8')
            with self.subTest(row=row), self.assertRaisesRegex(exception, message):
                self.prepare()
            self.assertFalse(json.loads(self.report.read_text(encoding='utf-8'))['validation_passed'])
            self.assertFalse(self.destination.exists())
        annotation.write_text(json.dumps(original) + '\n', encoding='utf-8')
        self.counts['train'] = 2338
        with self.assertRaisesRegex(ValueError, 'expected 2338'):
            self.prepare()

    def test_duplicate_image_reference_detected_even_with_distinct_ids(self):
        ann, _ = self.fixture()
        annotation = ann / 'train.jsonl'
        row = json.loads(annotation.read_text(encoding='utf-8'))
        annotation.write_text(json.dumps(row) + '\n' + json.dumps({**row, 'dish_id': 'second'}) + '\n', encoding='utf-8')
        self.counts['train'] = 2
        with self.assertRaisesRegex(ValueError, 'duplicate.*image reference'):
            self.prepare()

    def test_unreferenced_image_files_stop(self):
        _, img = self.fixture()
        Image.new('RGB', (2, 2)).save(img / 'train/extra.png')
        with self.assertRaisesRegex(ValueError, 'file count/reference mismatch'):
            self.prepare()

    def test_corrupt_images_stop_and_report_real_path(self):
        _, img = self.fixture()
        (img / 'test/food.png').write_bytes(b'not a decodable image')
        with self.assertRaisesRegex(ValueError, 'cannot be decoded'):
            self.prepare()
        report = json.loads(self.report.read_text(encoding='utf-8'))
        self.assertFalse(report['validation_passed'])
        self.assertIn(str(img / 'test/food.png'), report['error'])

    def test_reuse_still_validates_source_and_never_overwrites(self):
        _, img = self.fixture()
        self.prepare()
        with patch('task2_diet_record.kaggle_setup.link_or_copy_directory', side_effect=AssertionError('must reuse')):
            self.assertTrue(self.prepare()['reused'])
        Image.new('RGB', (4, 4)).save(img / 'train/food.png')
        with self.assertRaisesRegex(ValueError, 'does not match source'):
            self.prepare()

    def test_link_failure_uses_verified_controlled_copy(self):
        self.fixture()
        before = self.hashes(self.source)
        with patch.object(Path, 'symlink_to', side_effect=OSError('unprivileged Windows fixture')):
            report = self.prepare()
        self.assertEqual(report['storage'], {'annotations': 'copy', 'images': 'copy'})
        self.assertEqual(before, self.hashes(self.source))
        Image.new('RGB', (2, 2), 'blue').save(self.destination / 'images/val/food.png')
        with self.assertRaisesRegex(ValueError, 'missing/changed'):
            self.prepare()

    def test_link_creation_is_preferred_without_copying(self):
        _, img = self.fixture()
        with patch.object(Path, 'symlink_to') as link, patch('task2_diet_record.kaggle_setup.shutil.copytree') as copy:
            self.assertEqual(link_or_copy_directory(img, self.destination / 'images'), 'symlink')
        link.assert_called_once_with(img, target_is_directory=True)
        copy.assert_not_called()

    def test_mounted_image_boundary_with_simulated_root_symlink(self):
        _, img = self.fixture()
        resolve = Path.resolve
        def mounted_resolve(path, *args, **kwargs):
            if path.is_relative_to(self.destination / 'images'):
                return resolve(img / path.relative_to(self.destination / 'images'), *args, **kwargs)
            return resolve(path, *args, **kwargs)
        with patch.object(Path, 'resolve', mounted_resolve), patch.object(Path, 'is_symlink', return_value=True):
            path = image_path(self.destination, 'images/train/food.png')
            self.assertEqual(path, img / 'train/food.png')
            self.assertEqual(load_image(path).size, (3, 3))
            with self.assertRaises(ValueError):
                image_path(self.destination, 'images/../../outside')

    def test_symlink_preferred_and_image_loader_enforces_boundary(self):
        _, img = self.fixture()
        # Windows 未授予创建符号链接权限时跳过实际链接分支，另有复制替身测试。
        link = self.base / 'link-capability-probe'
        try:
            link.symlink_to(img, target_is_directory=True)
        except OSError:
            self.skipTest('OS does not permit directory symlinks')
        with patch('task2_diet_record.kaggle_setup.shutil.copytree', side_effect=AssertionError('should link')):
            report = self.prepare()
        self.assertEqual(report['storage']['images'], 'symlink')
        self.assertEqual(image_path(self.destination, 'images/train/food.png'), img / 'train/food.png')
        for path in ('images/../../outside', '../outside', '/absolute', 'C:/outside', 'images\\train\\food.png'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                image_path(self.destination, path)
        outside = self.base / 'outside'
        outside.mkdir()
        (img / 'train/escape').symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'outside data root'):
            image_path(self.destination, 'images/train/escape/picture.png')

    def test_input_output_overlap_and_existing_partial_directory_are_rejected(self):
        self.fixture()
        for kwargs in ({'destination': self.source / 'prepared'}, {'report_path': self.source / 'report.json'},
                       {'cache_dir': self.source / 'cache'}, {'destination': self.input.parent}):
            options = {'destination': self.destination, 'report_path': self.report, 'expected_counts': self.counts, **kwargs}
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, 'outside'):
                prepare_kaggle_data(self.input, **options)
        self.destination.mkdir(parents=True)
        with self.assertRaisesRegex(FileExistsError, 'without a completed'):
            self.prepare()


if __name__ == '__main__':
    unittest.main()
