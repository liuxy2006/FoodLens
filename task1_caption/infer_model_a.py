"""Run greedy single-image or batch inference with model A."""

from __future__ import annotations

import argparse
import json

from PIL import Image

from data.caption_dataset import ImageCaptionDataset, build_caption_dataloader, read_caption_records
from data.text import Vocabulary
from data.transforms import build_resnet_transform
from task1_caption.config import config_base_dir, load_config, resolve_path
from task1_caption.engine import generate_prediction_records, load_checkpoint, resolve_device, write_jsonl
from task1_caption.model_a import ResNet50GRUCaptioner


def _load_model(config, vocabulary, checkpoint, device):
    model_config = config["model"]
    model = ResNet50GRUCaptioner(
        vocab_size=len(vocabulary),
        pad_id=vocabulary.pad_id,
        embedding_dim=model_config.get("embedding_dim", 256),
        hidden_dim=model_config.get("hidden_dim", 512),
        dropout=model_config.get("dropout", 0.5),
        pretrained_encoder=False,
        encoder_mode="frozen",
    ).to(device)
    load_checkpoint(checkpoint, model, map_location=device)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/model_a.yaml")
    parser.add_argument("--checkpoint", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="single image path")
    group.add_argument("--annotations", help="batch JSON/JSONL annotation path")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", default="outputs/model_a/predictions.jsonl")
    parser.add_argument("--include-references", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    base = config_base_dir(config)
    device = resolve_device(config["training"].get("device", "auto"))
    vocabulary = Vocabulary.load(resolve_path(config["text"]["vocabulary_path"], base))
    model = _load_model(config, vocabulary, resolve_path(args.checkpoint, base), device)
    max_length = config["text"].get("max_length", 32)
    transform = build_resnet_transform(config["data"].get("image_size", 224), training=False)

    if args.image:
        image_path = resolve_path(args.image)
        with Image.open(image_path) as image_file:
            image = transform(image_file.convert("RGB")).unsqueeze(0).to(device)
        sequence = model.generate(image, vocabulary.bos_id, vocabulary.eos_id, max_length)[0]
        record = {
            "sample_id": image_path.stem,
            "task": "image_caption",
            "model_name": "resnet50_gru",
            "decode_strategy": "greedy",
            "caption": vocabulary.decode_text(sequence),
            "token_ids": sequence,
            "image_path": str(image_path),
        }
        print(json.dumps(record, ensure_ascii=False, indent=2))
        write_jsonl([record], resolve_path(args.output, base))
        return

    data = config["data"]
    records = read_caption_records(
        resolve_path(args.annotations, base),
        resolve_path(data["image_root"], base),
        split=args.split,
        image_field=data.get("image_field"),
        caption_field=data.get("caption_field"),
        id_field=data.get("id_field"),
    )
    dataset = ImageCaptionDataset(records, vocabulary, transform, max_length=max_length, training=False)
    loader = build_caption_dataloader(
        dataset,
        batch_size=config["training"].get("batch_size", 32),
        shuffle=False,
        num_workers=config["training"].get("num_workers", 0),
        pin_memory=device.type == "cuda",
    )
    predictions = generate_prediction_records(
        model,
        loader,
        vocabulary,
        device,
        max_length,
        include_references=args.include_references,
    )
    output = resolve_path(args.output, base)
    write_jsonl(predictions, output)
    print(f"Wrote {len(predictions)} predictions to {output}")


if __name__ == "__main__":
    main()
