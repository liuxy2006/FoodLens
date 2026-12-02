import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoImageProcessor, ViTConfig, ViTModel

from data.caption_dataset import (
    ImageCaptionDataset,
    build_caption_dataloader,
    read_caption_records,
)
from data.text import Vocabulary
from task1_caption.config import resolve_path
from task1_caption.engine import resolve_device, write_jsonl
from task1_caption.model_b import ViTCaptionModel
from task1_caption.train_model_b import ViTTransform


def load_model(checkpoint_path, device):
    checkpoint_path = Path(checkpoint_path).resolve()
    payload = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    directory = checkpoint_path.parent
    vocabulary = Vocabulary.load(directory / "vocab.json")

    vocabulary_hash = hashlib.sha256(
        json.dumps(
            vocabulary.to_dict(),
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()

    if vocabulary_hash != payload["vocabulary_hash"]:
        raise ValueError("词表与检查点不一致")

    max_length = payload["config"]["text"]["max_length"]

    encoder = ViTModel(
        ViTConfig(**payload["encoder_config"]),
        add_pooling_layer=False,
    )
    model = ViTCaptionModel(
        encoder,
        len(vocabulary),
        vocabulary.pad_id,
        max_length,
    )
    model.load_state_dict(payload["model_state"], strict=True)
    model.to(device).eval()

    processor = AutoImageProcessor.from_pretrained(
        str(directory / "image_processor"),
        backend="pil",
    )

    return model, vocabulary, ViTTransform(processor), payload


def generate(model, images, vocabulary, max_length, args):
    return model.generate(
        images,
        bos_id=vocabulary.bos_id,
        eos_id=vocabulary.eos_id,
        max_length=max_length,
        strategy=args.strategy,
        beam_size=args.beam_size,
        length_penalty=args.length_penalty,
    )


def prediction_record(
    sample_id, image_path, sequence, vocabulary, strategy
):
    return {
        "sample_id": sample_id,
        "task": "image_caption",
        "model_name": "vit_transformer",
        "decode_strategy": strategy,
        "caption": vocabulary.decode_text(sequence),
        "token_ids": sequence,
        "image_path": str(image_path),
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image")
    source.add_argument("--annotations")

    parser.add_argument("--image-root")
    parser.add_argument("--sample-id")
    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="val",
    )
    parser.add_argument(
        "--strategy",
        choices=["greedy", "beam"],
        default="greedy",
    )
    parser.add_argument("--beam-size", type=int, default=3)
    parser.add_argument("--length-penalty", type=float, default=0.7)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--include-references", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("batch-size 必须为正数")

    if args.limit is not None and args.limit < 1:
        parser.error("limit 必须为正数")

    if args.beam_size < 1 or args.length_penalty < 0:
        parser.error("Beam 宽度须为正数，长度惩罚须非负")

    if args.annotations and args.sample_id:
        parser.error("批量推理使用标注原始 sample_id")

    if args.image and args.include_references:
        parser.error("附带参考描述时请使用 annotations")

    device = resolve_device(args.device)
    model, vocabulary, transform, payload = load_model(
        args.checkpoint,
        device,
    )
    max_length = payload["config"]["text"]["max_length"]
    predictions = []

    if args.image:
        image_path = resolve_path(args.image)

        with Image.open(image_path) as image:
            pixels = transform(
                image.convert("RGB")
            ).unsqueeze(0).to(device)

        sequence = generate(
            model,
            pixels,
            vocabulary,
            max_length,
            args,
        )[0]

        record = prediction_record(
            args.sample_id or image_path.stem,
            image_path,
            sequence,
            vocabulary,
            args.strategy,
        )
        predictions.append(record)
        print(json.dumps(record, ensure_ascii=False, indent=2))

    else:
        image_root = resolve_path(
            args.image_root
            or payload["config"]["data"]["image_root"]
        )

        records = read_caption_records(
            resolve_path(args.annotations),
            image_root,
            split=args.split,
        )

        if not records:
            raise ValueError("指定的数据划分中没有样本")

        sample_ids = [record.sample_id for record in records]

        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError("标注中存在重复 sample_id")

        if args.limit is not None:
            records = records[:args.limit]

        dataset = ImageCaptionDataset(
            records,
            vocabulary,
            transform,
            max_length=max_length,
            training=False,
        )
        loader = build_caption_dataloader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=device.type == "cuda",
        )

        for batch in loader:
            images = batch["images"].to(device)

            sequences = generate(
                model,
                images,
                vocabulary,
                max_length,
                args,
            )

            for sample_id, image_path, sequence, references in zip(
                batch["sample_ids"],
                batch["image_paths"],
                sequences,
                batch["references"],
            ):
                record = prediction_record(
                    sample_id,
                    image_path,
                    sequence,
                    vocabulary,
                    args.strategy,
                )

                if args.include_references:
                    record["references"] = references

                predictions.append(record)

            print(
                f"已生成 {len(predictions)}/{len(dataset)}",
                flush=True,
            )

        if len(predictions) != len(records):
            raise RuntimeError("预测数量与输入样本数量不一致")

    output = resolve_path(args.output)
    protected = [resolve_path(args.checkpoint)]

    if args.annotations:
        protected.append(resolve_path(args.annotations))

    if output in protected:
        raise ValueError("输出路径不能与权重或标注路径相同")

    write_jsonl(predictions, output)

    metadata = {
        "checkpoint": str(resolve_path(args.checkpoint)),
        "checkpoint_epoch": payload["epoch"],
        "vocabulary_hash": payload["vocabulary_hash"],
        "model_name": "vit_transformer",
        "strategy": args.strategy,
        "beam_size": args.beam_size,
        "length_penalty": args.length_penalty,
        "max_length": max_length,
        "device": str(device),
        "sample_count": len(predictions),
        "limit": args.limit,
    }

    output.with_suffix(".meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"已保存 {len(predictions)} 条预测到 {output}")


if __name__ == "__main__":
    main()