"""Audit Food-500 Cap annotations and image files before training."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from .caption_dataset import read_caption_records


def audit_records(records, verify_images: bool = True) -> dict[str, Any]:
    id_counts = Counter(record.sample_id for record in records)
    missing: list[str] = []
    damaged: list[str] = []
    empty_caption_ids: list[str] = []
    caption_count = 0
    for record in records:
        caption_count += len(record.captions)
        if not record.captions or all(not caption for caption in record.captions):
            empty_caption_ids.append(record.sample_id)
        if not record.image_path.is_file():
            missing.append(str(record.image_path))
            continue
        if verify_images:
            try:
                with Image.open(record.image_path) as image:
                    image.verify()
            except (OSError, ValueError, UnidentifiedImageError):
                damaged.append(str(record.image_path))
    duplicate_ids = sorted(key for key, count in id_counts.items() if count > 1)
    return {
        "num_records": len(records),
        "num_captions": caption_count,
        "num_unique_samples": len(id_counts),
        "missing_images": missing,
        "damaged_images": damaged,
        "empty_caption_sample_ids": sorted(set(empty_caption_ids)),
        "duplicate_sample_ids": duplicate_ids,
        "is_valid": not (missing or damaged or empty_caption_ids or duplicate_ids),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--split")
    parser.add_argument("--image-field")
    parser.add_argument("--caption-field")
    parser.add_argument("--id-field")
    parser.add_argument("--output", default="outputs/data_audit.json")
    parser.add_argument("--skip-image-verification", action="store_true")
    args = parser.parse_args()
    records = read_caption_records(
        args.annotations,
        args.image_root,
        split=args.split,
        image_field=args.image_field,
        caption_field=args.caption_field,
        id_field=args.id_field,
    )
    report = audit_records(records, verify_images=not args.skip_image_verification)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
