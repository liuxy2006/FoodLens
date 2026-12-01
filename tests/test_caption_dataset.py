import json

import torch
from PIL import Image
from torchvision import transforms

from data.caption_dataset import ImageCaptionDataset, build_caption_dataloader, read_caption_records
from data.text import Vocabulary


def test_jsonl_dataset_and_dynamic_padding(tmp_path):
    image_root = tmp_path / "images"
    image_root.mkdir()
    for name in ("a.png", "b.png"):
        Image.new("RGB", (16, 16), color="white").save(image_root / name)
    rows = [
        {"sample_id": "a", "image": "a.png", "captions": ["rice", "white rice"]},
        {"sample_id": "b", "image": "b.png", "caption": "chicken with rice"},
    ]
    annotations = tmp_path / "train.jsonl"
    annotations.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    records = read_caption_records(annotations, image_root, split="train")
    vocab = Vocabulary.build(
        [caption for record in records for caption in record.captions], min_frequency=1
    )
    dataset = ImageCaptionDataset(
        records, vocab, transforms.ToTensor(), max_length=10, training=True
    )
    loader = build_caption_dataloader(dataset, batch_size=1, shuffle=False)
    batches = list(loader)
    assert len(batches) == 3
    batch = next(iter(build_caption_dataloader(dataset, batch_size=3, shuffle=False)))
    assert batch["images"].shape == (3, 3, 16, 16)
    assert batch["captions"].shape[0] == 3
    assert torch.equal(batch["attention_mask"], batch["captions"].ne(vocab.pad_id))
    assert batch["sample_ids"] == ["a", "a", "b"]
