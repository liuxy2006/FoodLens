"""Prepare the actual Food-500 Cap Parquet shards for FoodLens training.

The downloaded dataset stores images inside Hugging Face-style Parquet files and
contains official train/test splits only. This program extracts the images,
creates a deterministic category-stratified validation split from the training
set, and excludes exact train images that also occur in the official test set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable

import pyarrow.parquet as pq


@dataclass(frozen=True)
class SourceRecord:
    shard: Path
    row_index: int
    image_path: str
    category: str
    caption: str
    image_sha1: str

    @property
    def key(self) -> tuple[str, int]:
        return self.shard.name, self.row_index


def normalize_category(category: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", category.casefold()).strip("_")


def _shards(source_dir: Path, split: str) -> list[Path]:
    shards = sorted(source_dir.glob(f"{split}-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no {split}-*.parquet files found in {source_dir}")
    return shards


def scan_shards(source_dir: str | Path, split: str) -> list[SourceRecord]:
    source_dir = Path(source_dir)
    records: list[SourceRecord] = []
    for shard in _shards(source_dir, split):
        row_index = 0
        parquet_file = pq.ParquetFile(shard)
        required = {"image", "cat", "caption"}
        if not required.issubset(parquet_file.schema_arrow.names):
            raise ValueError(f"{shard.name} must contain image, cat, and caption columns")
        for batch in parquet_file.iter_batches(
            batch_size=256, columns=["image", "cat", "caption"]
        ):
            for row in batch.to_pylist():
                image_value = row["image"] or {}
                image_bytes = image_value.get("bytes")
                image_path = image_value.get("path")
                if not image_bytes or not image_path:
                    raise ValueError(f"missing image bytes/path in {shard.name} row {row_index}")
                caption = str(row.get("caption") or "").strip()
                if not caption:
                    raise ValueError(f"empty caption in {shard.name} row {row_index}")
                records.append(
                    SourceRecord(
                        shard=shard,
                        row_index=row_index,
                        image_path=str(image_path),
                        category=str(row.get("cat") or "unknown"),
                        caption=caption,
                        image_sha1=hashlib.sha1(image_bytes).hexdigest(),
                    )
                )
                row_index += 1
    return records


def create_assignments(
    train_records: list[SourceRecord],
    test_records: list[SourceRecord],
    validation_fraction: float,
    seed: int,
    exclude_test_duplicates: bool = True,
) -> tuple[dict[tuple[str, int], str], dict]:
    if not 0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between 0 and 0.5")
    assignments = {record.key: "test" for record in test_records}
    test_hashes = {record.image_sha1 for record in test_records}
    excluded = [
        record
        for record in train_records
        if exclude_test_duplicates and record.image_sha1 in test_hashes
    ]
    eligible = [record for record in train_records if record not in excluded]

    # Exact duplicate images are assigned as a group so they cannot cross train/val.
    hash_groups: dict[str, list[SourceRecord]] = defaultdict(list)
    for record in eligible:
        hash_groups[record.image_sha1].append(record)
    category_groups: dict[str, list[list[SourceRecord]]] = defaultdict(list)
    for group in hash_groups.values():
        category_groups[normalize_category(group[0].category)].append(group)

    rng = random.Random(seed)
    validation_hashes: set[str] = set()
    for category in sorted(category_groups):
        groups = sorted(category_groups[category], key=lambda group: group[0].image_path)
        rng.shuffle(groups)
        category_size = sum(len(group) for group in groups)
        target = max(1, round(category_size * validation_fraction)) if len(groups) > 1 else 0
        selected = 0
        for group in groups:
            if selected >= target or len(validation_hashes) + 1 >= len(hash_groups):
                break
            validation_hashes.add(group[0].image_sha1)
            selected += len(group)

    for record in eligible:
        assignments[record.key] = "val" if record.image_sha1 in validation_hashes else "train"

    counts = Counter(assignments.values())
    report = {
        "raw_train_rows": len(train_records),
        "raw_test_rows": len(test_records),
        "prepared_train_rows": counts["train"],
        "prepared_val_rows": counts["val"],
        "prepared_test_rows": counts["test"],
        "excluded_train_test_duplicate_rows": len(excluded),
        "train_test_duplicate_hashes": len(
            {record.image_sha1 for record in train_records} & test_hashes
        ),
        "raw_train_categories": len({record.category for record in train_records}),
        "normalized_train_categories": len(
            {normalize_category(record.category) for record in train_records}
        ),
        "normalized_test_categories": len(
            {normalize_category(record.category) for record in test_records}
        ),
        "validation_fraction": validation_fraction,
        "seed": seed,
        "excluded_train_test_duplicates": exclude_test_duplicates,
    }
    return assignments, report


def _safe_relative_image_path(source_path: str, image_sha1: str) -> Path:
    value = PurePosixPath(source_path.replace("\\", "/"))
    if value.is_absolute() or ".." in value.parts or not value.name:
        return Path(f"{image_sha1[:16]}.jpg")
    return Path(*value.parts)


def _extract_split(
    shards: Iterable[Path],
    assignments: dict[tuple[str, int], str],
    output_dir: Path,
) -> dict[str, list[dict]]:
    manifests: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for shard in shards:
        row_index = 0
        parquet_file = pq.ParquetFile(shard)
        for batch in parquet_file.iter_batches(
            batch_size=128, columns=["image", "cat", "caption"]
        ):
            for row in batch.to_pylist():
                split = assignments.get((shard.name, row_index))
                row_index += 1
                if split is None:
                    continue
                image_value = row["image"]
                image_bytes = image_value["bytes"]
                image_sha1 = hashlib.sha1(image_bytes).hexdigest()
                relative = _safe_relative_image_path(image_value["path"], image_sha1)
                destination = output_dir / "images" / split / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(image_bytes)
                manifests[split].append(
                    {
                        "sample_id": f"{split}:{relative.as_posix()}",
                        "image": f"{split}/{relative.as_posix()}",
                        "caption": str(row["caption"]).strip(),
                        "category": str(row["cat"]),
                        "category_normalized": normalize_category(str(row["cat"])),
                        "source_shard": shard.name,
                        "image_sha1": image_sha1,
                    }
                )
    return manifests


def _write_manifests(manifests: dict[str, list[dict]], output_dir: Path) -> None:
    annotations_dir = output_dir / "annotations"
    annotations_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in manifests.items():
        with (annotations_dir / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_dataset(
    source_dir: str | Path,
    output_dir: str | Path,
    validation_fraction: float = 0.1,
    seed: int = 2026,
    exclude_test_duplicates: bool = True,
    dry_run: bool = False,
) -> dict:
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    train_records = scan_shards(source_dir, "train")
    test_records = scan_shards(source_dir, "test")
    assignments, report = create_assignments(
        train_records,
        test_records,
        validation_fraction,
        seed,
        exclude_test_duplicates=exclude_test_duplicates,
    )
    if dry_run:
        return report
    manifests = _extract_split(
        [*_shards(source_dir, "train"), *_shards(source_dir, "test")],
        assignments,
        output_dir,
    )
    _write_manifests(manifests, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "preparation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="directory containing Parquet shards")
    parser.add_argument("--output", required=True, help="prepared dataset directory")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--keep-test-duplicates",
        action="store_true",
        help="do not remove exact test-image duplicates from the training source",
    )
    parser.add_argument("--dry-run", action="store_true", help="scan only; write no files")
    args = parser.parse_args()
    report = prepare_dataset(
        args.source,
        args.output,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        exclude_test_duplicates=not args.keep_test_duplicates,
        dry_run=args.dry_run,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
