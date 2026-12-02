"""Training, validation, checkpointing, and prediction utilities for model A."""

from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from data.text import Vocabulary
from .model_a import ResNet50GRUCaptioner


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def train_one_epoch(
    model: ResNet50GRUCaptioner,
    dataloader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 5.0,
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0
    for batch in tqdm(dataloader, desc="train", leave=False):
        images = batch["images"].to(device, non_blocking=True)
        captions = batch["captions"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(images, captions)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss: {loss.item()}")
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size
    return total_loss / max(total_examples, 1)


@torch.no_grad()
def evaluate_loss(model, dataloader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    for batch in tqdm(dataloader, desc="validate", leave=False):
        images = batch["images"].to(device, non_blocking=True)
        captions = batch["captions"].to(device, non_blocking=True)
        loss = model.loss(images, captions)
        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size
    return total_loss / max(total_examples, 1)


def save_checkpoint(
    path: str | Path,
    model: ResNet50GRUCaptioner,
    optimizer: torch.optim.Optimizer | None,
    scheduler: Any | None,
    epoch: int,
    best_validation_loss: float,
    config: dict[str, Any],
    history: list[dict[str, Any]],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict() if optimizer else None,
            "scheduler_state": scheduler.state_dict() if scheduler else None,
            "best_validation_loss": best_validation_loss,
            "config": config,
            "history": history,
            "encoder_mode": model.encoder.mode,
        },
        path,
    )


def load_checkpoint(
    path: str | Path,
    model: ResNet50GRUCaptioner,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    try:
        payload = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=map_location)
    model.load_state_dict(payload["model_state"])
    model.set_encoder_mode(payload.get("encoder_mode", "frozen"))
    if optimizer is not None and payload.get("optimizer_state") is not None:
        optimizer.load_state_dict(payload["optimizer_state"])
    if scheduler is not None and payload.get("scheduler_state") is not None:
        scheduler.load_state_dict(payload["scheduler_state"])
    return payload


def write_history(history: list[dict[str, Any]], output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if history:
        with (output_dir / "history.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
    try:
        import matplotlib.pyplot as plt

        epochs = [row["epoch"] for row in history]
        plt.figure(figsize=(7, 4))
        plt.plot(epochs, [row["train_loss"] for row in history], label="train")
        plt.plot(epochs, [row["validation_loss"] for row in history], label="validation")
        plt.xlabel("Epoch")
        plt.ylabel("Cross-entropy loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "loss_curve.png", dpi=160)
        plt.close()
    except ImportError:
        pass


@torch.no_grad()
def generate_prediction_records(
    model: ResNet50GRUCaptioner,
    dataloader,
    vocabulary: Vocabulary,
    device: torch.device,
    max_length: int,
    include_references: bool = False,
) -> list[dict[str, Any]]:
    model.eval()
    records: list[dict[str, Any]] = []
    for batch in tqdm(dataloader, desc="generate", leave=False):
        images = batch["images"].to(device, non_blocking=True)
        sequences = model.generate(images, vocabulary.bos_id, vocabulary.eos_id, max_length)
        for index, sequence in enumerate(sequences):
            record: dict[str, Any] = {
                "sample_id": batch["sample_ids"][index],
                "task": "image_caption",
                "model_name": "resnet50_gru",
                "decode_strategy": "greedy",
                "caption": vocabulary.decode_text(sequence),
                "token_ids": sequence,
                "image_path": batch["image_paths"][index],
            }
            if include_references:
                record["references"] = batch["references"][index]
            records.append(record)
    return records


def write_jsonl(records: list[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def timed_epoch(function, *args, **kwargs) -> tuple[float, float]:
    start = time.perf_counter()
    value = function(*args, **kwargs)
    return value, time.perf_counter() - start
