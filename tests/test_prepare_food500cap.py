import io
import json

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from data.prepare_food500cap import prepare_dataset


def _image_bytes(color):
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), color=color).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_prepare_parquet_dataset_and_remove_test_duplicate(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "prepared"
    source.mkdir()
    duplicate = _image_bytes("red")
    train_rows = [
        {"image": {"bytes": duplicate, "path": "a1.jpg"}, "cat": "A", "caption": "red food"},
        {"image": {"bytes": _image_bytes("blue"), "path": "a2.jpg"}, "cat": "A", "caption": "blue food"},
        {"image": {"bytes": _image_bytes("green"), "path": "a3.jpg"}, "cat": "A", "caption": "green food"},
        {"image": {"bytes": _image_bytes("white"), "path": "b1.jpg"}, "cat": "B", "caption": "white food"},
    ]
    test_rows = [
        {"image": {"bytes": duplicate, "path": "test-a.jpg"}, "cat": "A", "caption": "test food"}
    ]
    pq.write_table(pa.Table.from_pylist(train_rows), source / "train-00000-of-00001.parquet")
    pq.write_table(pa.Table.from_pylist(test_rows), source / "test-00000-of-00001.parquet")

    report = prepare_dataset(source, output, validation_fraction=0.34, seed=7)
    assert report["excluded_train_test_duplicate_rows"] == 1
    assert report["prepared_test_rows"] == 1
    assert report["prepared_train_rows"] + report["prepared_val_rows"] == 3
    assert (output / "images" / "test" / "test-a.jpg").is_file()
    for split in ("train", "val", "test"):
        manifest = output / "annotations" / f"{split}.jsonl"
        assert manifest.is_file()
        for line in manifest.read_text(encoding="utf-8").splitlines():
            assert json.loads(line)["caption"]
