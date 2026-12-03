"""使用模型 A 已有权重进行 Beam Search 推理。"""

from __future__ import annotations

import argparse
import json

import torch
from tqdm import tqdm

from data.caption_dataset import (
    ImageCaptionDataset,
    build_caption_dataloader,
    read_caption_records,
)
from data.text import Vocabulary
from data.transforms import build_resnet_transform
from task1_caption.config import config_base_dir, load_config, resolve_path
from task1_caption.engine import resolve_device, write_jsonl
from task1_caption.infer_model_a import _load_model


def beam_score(sequence, log_probability, length_penalty):
    # 长度不计 BOS；如果生成了 EOS，则计入 EOS。
    length = max(len(sequence) - 1, 1)
    return log_probability / (length ** length_penalty)


@torch.no_grad()
def beam_decode_one(
    model,
    initial_hidden,
    bos_id,
    eos_id,
    max_length,
    beam_size,
    length_penalty,
):
    # 每个候选保存：词元序列、累计对数概率、GRU 隐状态。
    beams = [([bos_id], 0.0, initial_hidden)]

    for _ in range(max_length - 1):
        candidates = []

        for sequence, log_probability, hidden in beams:
            if sequence[-1] == eos_id:
                candidates.append((sequence, log_probability, hidden))
                continue

            current_token = torch.tensor(
                [sequence[-1]],
                dtype=torch.long,
                device=initial_hidden.device,
            )
            logits, next_hidden = model.decode_step(current_token, hidden)

            # PAD 和 BOS 不应出现在新生成的正文中。
            logits = logits.clone()
            logits[:, model.pad_id] = -torch.inf
            logits[:, bos_id] = -torch.inf

            log_probs = torch.log_softmax(logits, dim=-1)[0]
            candidate_count = min(beam_size, model.vocab_size - 2)
            values, indices = log_probs.topk(candidate_count)

            for value, token_id in zip(values.tolist(), indices.tolist()):
                candidates.append(
                    (
                        sequence + [token_id],
                        log_probability + value,
                        next_hidden,
                    )
                )

        candidates.sort(
            key=lambda item: beam_score(
                item[0], item[1], length_penalty
            ),
            reverse=True,
        )
        beams = candidates[:beam_size]

        if all(sequence[-1] == eos_id for sequence, _, _ in beams):
            break

    best = max(
        beams,
        key=lambda item: beam_score(item[0], item[1], length_penalty),
    )
    return best[0]


@torch.no_grad()
def generate_predictions(
    model,
    loader,
    vocabulary,
    device,
    max_length,
    beam_size,
    length_penalty,
    include_references,
):
    model.eval()
    predictions = []

    for batch in tqdm(loader, desc="模型 A Beam 推理"):
        images = batch["images"].to(device, non_blocking=True)
        initial_hidden = model.encode_images(images)

        for index in range(images.size(0)):
            sequence = beam_decode_one(
                model=model,
                initial_hidden=initial_hidden[:, index:index + 1].contiguous(),
                bos_id=vocabulary.bos_id,
                eos_id=vocabulary.eos_id,
                max_length=max_length,
                beam_size=beam_size,
                length_penalty=length_penalty,
            )

            record = {
                "sample_id": batch["sample_ids"][index],
                "task": "image_caption",
                "model_name": "resnet50_gru",
                "decode_strategy": "beam",
                "caption": vocabulary.decode_text(sequence),
                "token_ids": sequence,
                "image_path": str(batch["image_paths"][index]),
            }

            if include_references:
                record["references"] = batch["references"][index]

            predictions.append(record)

    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/model_a.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--beam-size", type=int, default=3)
    parser.add_argument("--length-penalty", type=float, default=0.7)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--include-references", action="store_true")
    args = parser.parse_args()

    if args.batch_size < 1 or args.beam_size < 1:
        parser.error("batch-size 和 beam-size 必须大于 0")
    if args.limit is not None and args.limit < 1:
        parser.error("limit 必须大于 0")
    if not 0 <= args.length_penalty <= 2:
        parser.error("length-penalty 必须在 0～2 之间")

    config = load_config(args.config)
    base = config_base_dir(config)
    device = resolve_device(args.device)

    vocabulary = Vocabulary.load(
        resolve_path(config["text"]["vocabulary_path"], base)
    )
    checkpoint = resolve_path(args.checkpoint, base)
    model = _load_model(config, vocabulary, checkpoint, device)

    max_length = int(config["text"].get("max_length", 48))
    if max_length < 2:
        raise ValueError("max_length 必须至少为 2")

    data = config["data"]
    annotations = resolve_path(args.annotations, base)
    image_root = resolve_path(data["image_root"], base)

    records = read_caption_records(
        annotations,
        image_root,
        split=args.split,
        image_field=data.get("image_field"),
        caption_field=data.get("caption_field"),
        id_field=data.get("id_field"),
    )

    if args.limit is not None:
        records = records[:args.limit]
    if not records:
        raise ValueError("没有读取到样本，请检查标注文件")

    transform = build_resnet_transform(
        data.get("image_size", 224),
        training=False,
    )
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

    print(f"device={device}, samples={len(records)}, beam_size={args.beam_size}")

    predictions = generate_predictions(
        model=model,
        loader=loader,
        vocabulary=vocabulary,
        device=device,
        max_length=max_length,
        beam_size=args.beam_size,
        length_penalty=args.length_penalty,
        include_references=args.include_references,
    )

    sample_ids = [record["sample_id"] for record in predictions]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("预测中存在重复 sample_id，已停止保存")

    output = resolve_path(args.output, base)
    write_jsonl(predictions, output)

    metadata = {
        "checkpoint": str(checkpoint),
        "annotations": str(annotations),
        "sample_count": len(predictions),
        "decode_strategy": "beam",
        "beam_size": args.beam_size,
        "length_penalty": args.length_penalty,
        "max_length": max_length,
        "device": str(device),
        "limit": args.limit,
        "masked_token_ids": [vocabulary.pad_id, vocabulary.bos_id],
    }
    output.with_suffix(".meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"已保存 {len(predictions)} 条预测到 {output}")


if __name__ == "__main__":
    main()