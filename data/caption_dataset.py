"""Food image-caption datasets and dynamic batch collation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .text import Vocabulary


@dataclass(frozen=True)
class CaptionRecord:
    sample_id: str
    image_path: Path
    captions: tuple[str | tuple[str, ...], ...]
    split: str | None = None


def _first_present(row: Mapping[str, Any], keys: Iterable[str | None]) -> Any:
    for key in keys:
        if key and key in row and row[key] is not None:
            return row[key]
    return None


def _caption_value_to_list(value: Any) -> list[str | tuple[str, ...]]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return [str(value)]
    captions: list[str | tuple[str, ...]] = []
    for item in value:
        if isinstance(item, str):
            captions.append(item)
        elif isinstance(item, Mapping):
            raw = _first_present(item, ("raw", "caption", "text", "description"))
            tokens = item.get("tokens")
            if raw is not None:
                captions.append(str(raw))
            elif isinstance(tokens, (list, tuple)):
                captions.append(tuple(str(token) for token in tokens))
        elif isinstance(item, (list, tuple)):
            captions.append(tuple(str(token) for token in item))
        elif item is not None:
            captions.append(str(item))
    return captions


def _load_rows(annotation_path: Path) -> list[dict[str, Any]]:
    if annotation_path.suffix.lower() == ".jsonl":
        rows = []
        with annotation_path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"line {line_number} is not a JSON object")
                rows.append(value)
        return rows
    payload = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
    if isinstance(payload, list):
        return [dict(row) for row in payload]
    if isinstance(payload, dict) and isinstance(payload.get("images"), list):
        return [dict(row) for row in payload["images"]]
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        return [dict(row) for row in payload["data"]]
    raise ValueError("annotation JSON must be a list or contain an 'images'/'data' list")


def read_caption_records(
    annotation_path: str | Path,
    image_root: str | Path,
    split: str | None = None,
    image_field: str | None = None,
    caption_field: str | None = None,
    id_field: str | None = None,
) -> list[CaptionRecord]:
    """Read common FoodLens and Karpathy-style JSON/JSONL layouts."""
    annotation_path = Path(annotation_path)
    image_root = Path(image_root)
    records: list[CaptionRecord] = []
    for index, row in enumerate(_load_rows(annotation_path)):
        row_split = _first_present(row, ("split", "subset"))
        if split and row_split and str(row_split) != split:
            continue
        image_value = _first_present(
            row,
            (image_field, "image", "image_path", "file_name", "filename", "path"),
        )
        if image_value is None:
            raise ValueError(f"record {index} has no image field")
        image_path = Path(str(image_value))
        if not image_path.is_absolute():
            direct = image_root / image_path
            split_path = image_root / str(split or row_split or "") / image_path
            image_path = direct if direct.exists() or not split_path.exists() else split_path
        caption_value = _first_present(
            row,
            (caption_field, "captions", "references", "descriptions", "caption", "sentences"),
        )
        captions = tuple(_caption_value_to_list(caption_value))
        sample_value = _first_present(row, (id_field, "sample_id", "image_id", "id", "dish_id"))
        sample_id = str(sample_value) if sample_value is not None else image_path.stem
        records.append(
            CaptionRecord(
                sample_id=sample_id,
                image_path=image_path,
                captions=captions,
                split=str(row_split) if row_split is not None else split,
            )
        )
    return records


class ImageCaptionDataset(Dataset):
    """Shared dictionary interface for both FoodLens caption models."""

    def __init__(
        self,
        records: list[CaptionRecord],
        vocabulary: Vocabulary,
        transform: Any = None,
        max_length: int = 32,
        training: bool = True,
    ) -> None:
        self.records = records
        self.vocabulary = vocabulary
        self.transform = transform
        self.max_length = max_length
        self.training = training
        self.examples: list[tuple[CaptionRecord, str | tuple[str, ...] | None]] = []
        for record in records:
            if training:
                self.examples.extend((record, caption) for caption in record.captions)
            else:
                self.examples.append((record, record.captions[0] if record.captions else None))
        if training and not self.examples:
            raise ValueError("training dataset contains no non-empty captions")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record, caption = self.examples[index]
        with Image.open(record.image_path) as image_file:
            image = image_file.convert("RGB")
            if self.transform is not None:
                image = self.transform(image)
        if not isinstance(image, torch.Tensor):
            raise TypeError("image transform must return a torch.Tensor")
        encoded = self.vocabulary.encode(caption or (), max_length=self.max_length)
        return {
            "sample_id": record.sample_id,
            "image_path": str(record.image_path),
            "image": image,
            "caption": torch.tensor(encoded, dtype=torch.long),
            "length": len(encoded),
            "references": list(record.captions),
        }


def collate_caption_batch(batch: list[dict[str, Any]], pad_id: int) -> dict[str, Any]:
    captions = pad_sequence(
        [item["caption"] for item in batch],
        batch_first=True,
        padding_value=pad_id,
    )
    return {
        "sample_ids": [item["sample_id"] for item in batch],
        "image_paths": [item["image_path"] for item in batch],
        "images": torch.stack([item["image"] for item in batch]),
        "captions": captions,
        "lengths": torch.tensor([item["length"] for item in batch], dtype=torch.long),
        "attention_mask": captions.ne(pad_id),
        "references": [item["references"] for item in batch],
    }


def build_caption_dataloader(
    dataset: ImageCaptionDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        collate_fn=partial(collate_caption_batch, pad_id=dataset.vocabulary.pad_id),
    )
