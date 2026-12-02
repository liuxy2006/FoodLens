import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoImageProcessor, ViTConfig, ViTModel

from data.caption_dataset import (
    ImageCaptionDataset,
    build_caption_dataloader,
    read_caption_records,
)
from data.text import Vocabulary
from task1_caption.config import (
    config_base_dir,
    load_config,
    resolve_path,
)
from task1_caption.engine import (
    evaluate_loss,
    resolve_device,
    seed_everything,
    train_one_epoch,
    write_history,
)
from task1_caption.model_b import ViTCaptionModel


class ViTTransform:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, image):
        result = self.processor(images=image, return_tensors="pt")
        return result["pixel_values"][0]


def save_checkpoint(path, payload):
    # 先写临时文件，写完后再替换正式文件。
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/model_b.yaml")
    parser.add_argument("--resume")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke and args.resume:
        parser.error("--smoke 和 --resume 不能同时使用")

    config = load_config(args.config)
    base = config_base_dir(config)
    settings = config["training"]
    clean_config = {
        key: value
        for key, value in config.items()
        if not key.startswith("_")
    }

    seed_everything(settings["seed"])
    device = resolve_device(settings["device"])

    vocabulary = Vocabulary.load(
        resolve_path(config["text"]["vocabulary_path"], base)
    )
    # 对解析后的词表计算哈希，避免 Windows/Linux 换行差异。
    vocabulary_hash = hashlib.sha256(
        json.dumps(
            vocabulary.to_dict(),
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()

    max_length = config["text"]["max_length"]
    output_dir = resolve_path(settings["output_dir"], base)

    if args.smoke:
        output_dir = output_dir / "smoke"

    if (output_dir / "last.pt").exists() and not args.resume:
        raise FileExistsError(
            "输出目录已有 last.pt，请使用 --resume，"
            "或在配置中设置新的 output_dir"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    records = {}

    for split in ("train", "val"):
        records[split] = read_caption_records(
            resolve_path(
                config["data"][f"{split}_annotations"], base
            ),
            resolve_path(config["data"]["image_root"], base),
            split=split,
        )

        sample_ids = [
            record.sample_id for record in records[split]
        ]
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError(f"{split} 中存在重复 sample_id")

    if args.smoke:
        records = {
            split: rows[:32]
            for split, rows in records.items()
        }
    else:
        counts = (len(records["train"]), len(records["val"]))
        if counts != (17775, 1976):
            raise ValueError(
                f"训练/验证样本数量应为 17775/1976，实际为 {counts}"
            )

    if any(not rows for rows in records.values()):
        raise ValueError("训练集或验证集为空")

    payload = None

    if args.resume:
        resume_path = resolve_path(args.resume, base)
        payload = torch.load(
            resume_path,
            map_location="cpu",
            weights_only=False,
        )

        if payload["vocabulary_hash"] != vocabulary_hash:
            raise ValueError("当前词表与检查点词表不一致")

        if payload["config"] != clean_config:
            raise ValueError("续训配置与保存时的配置不一致")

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
        model.load_state_dict(payload["model_state"])

        processor = AutoImageProcessor.from_pretrained(
            str(resume_path.parent / "image_processor"),
            backend="pil",
        )
    else:
        encoder_name = config["model"]["encoder_name"]

        processor = AutoImageProcessor.from_pretrained(
            encoder_name,
            backend="pil",
        )
        model = ViTCaptionModel.from_pretrained(
            vocab_size=len(vocabulary),
            pad_id=vocabulary.pad_id,
            max_length=max_length,
            model_name=encoder_name,
        )

    processor.save_pretrained(output_dir / "image_processor")
    vocabulary.save(output_dir / "vocab.json")

    loaders = {}

    for split, rows in records.items():
        dataset = ImageCaptionDataset(
            rows,
            vocabulary,
            ViTTransform(processor),
            max_length=max_length,
            training=split == "train",
        )
        loaders[split] = build_caption_dataloader(
            dataset,
            batch_size=2 if args.smoke else settings["batch_size"],
            shuffle=split == "train",
            num_workers=settings["num_workers"],
            pin_memory=device.type == "cuda",
        )

    model.to(device)

    optimizer = torch.optim.AdamW(
        model.decoder.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        factor=0.5,
        patience=2,
    )

    history = []
    best_loss = float("inf")
    stale_epochs = 0
    start_epoch = 0

    if payload is not None:
        optimizer.load_state_dict(payload["optimizer_state"])
        scheduler.load_state_dict(payload["scheduler_state"])

        history = payload["history"]
        best_loss = payload["best_loss"]
        stale_epochs = payload["stale_epochs"]
        start_epoch = payload["epoch"] + 1

        random.setstate(payload["python_rng"])
        np.random.set_state(payload["numpy_rng"])
        torch.set_rng_state(payload["torch_rng"])

        if device.type == "cuda" and payload["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(payload["cuda_rng"])

    (output_dir / "resolved_config.json").write_text(
        json.dumps(clean_config, indent=2),
        encoding="utf-8",
    )

    print(
        f"device={device}, vocab={len(vocabulary)}, "
        f"train={len(records['train'])}, val={len(records['val'])}",
        flush=True,
    )

    epochs = 1 if args.smoke else settings["epochs"]

    for epoch in range(start_epoch, epochs):
        if stale_epochs >= settings["early_stopping_patience"]:
            break

        start = time.perf_counter()

        train_loss = train_one_epoch(
            model,
            loaders["train"],
            optimizer,
            device,
            settings["grad_clip"],
        )
        val_loss = evaluate_loss(model, loaders["val"], device)

        if not np.isfinite(val_loss):
            raise FloatingPointError("验证损失出现非有限数值")

        scheduler.step(val_loss)
        improved = val_loss < best_loss

        if improved:
            best_loss = val_loss
            stale_epochs = 0
        else:
            stale_epochs += 1

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "elapsed_seconds": time.perf_counter() - start,
        }
        history.append(row)
        write_history(history, output_dir)

        checkpoint = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "encoder_config": model.encoder.config.to_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_loss": best_loss,
            "stale_epochs": stale_epochs,
            "history": history,
            "config": clean_config,
            "vocabulary_hash": vocabulary_hash,
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": (
                torch.cuda.get_rng_state_all()
                if device.type == "cuda"
                else None
            ),
        }

        save_checkpoint(output_dir / "last.pt", checkpoint)

        if improved:
            save_checkpoint(output_dir / "best.pt", checkpoint)

        print(json.dumps(row), flush=True)

    print(f"训练结束，结果保存在 {output_dir}", flush=True)


if __name__ == "__main__":
    main()