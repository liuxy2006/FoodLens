"""Train the ResNet-50 global representation + GRU caption model."""

from __future__ import annotations

import argparse
import json

import torch

from data.caption_dataset import ImageCaptionDataset, build_caption_dataloader, read_caption_records
from data.text import TextTokenizer, Vocabulary
from data.transforms import build_resnet_transform
from task1_caption.config import config_base_dir, load_config, resolve_path
from task1_caption.engine import (
    evaluate_loss,
    generate_prediction_records,
    load_checkpoint,
    resolve_device,
    save_checkpoint,
    seed_everything,
    timed_epoch,
    train_one_epoch,
    write_history,
    write_jsonl,
)
from task1_caption.model_a import ResNet50GRUCaptioner


def _records(config, split: str):
    data = config["data"]
    base = config_base_dir(config)
    return read_caption_records(
        resolve_path(data[f"{split}_annotations"], base),
        resolve_path(data["image_root"], base),
        split=split,
        image_field=data.get("image_field"),
        caption_field=data.get("caption_field"),
        id_field=data.get("id_field"),
    )


def _build_vocabulary(config, records) -> Vocabulary:
    text = config["text"]
    tokenizer = TextTokenizer(
        mode=text.get("tokenizer_mode", "auto"),
        lowercase=text.get("lowercase", True),
    )
    captions = (caption for record in records for caption in record.captions)
    return Vocabulary.build(
        captions,
        tokenizer=tokenizer,
        min_frequency=text.get("min_frequency", 2),
        max_size=text.get("max_vocab_size"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/model_a.yaml")
    parser.add_argument("--resume", help="checkpoint path; overrides training.resume")
    args = parser.parse_args()

    config = load_config(args.config)
    base = config_base_dir(config)
    training = config["training"]
    seed_everything(training.get("seed", 2026), training.get("deterministic", True))
    device = resolve_device(training.get("device", "auto"))
    output_dir = resolve_path(training.get("output_dir", "outputs/model_a"), base)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_records = _records(config, "train")
    validation_records = _records(config, "val")
    vocabulary_path = resolve_path(
        config["text"].get("vocabulary_path", "outputs/model_a/vocab.json"), base
    )
    if vocabulary_path.exists():
        vocabulary = Vocabulary.load(vocabulary_path)
    else:
        vocabulary = _build_vocabulary(config, train_records)
        vocabulary.save(vocabulary_path)

    image_size = config["data"].get("image_size", 224)
    max_length = config["text"].get("max_length", 32)
    train_dataset = ImageCaptionDataset(
        train_records,
        vocabulary,
        build_resnet_transform(image_size, training=True),
        max_length=max_length,
        training=True,
    )
    validation_dataset = ImageCaptionDataset(
        validation_records,
        vocabulary,
        build_resnet_transform(image_size, training=False),
        max_length=max_length,
        training=False,
    )
    loader_options = {
        "batch_size": training.get("batch_size", 32),
        "num_workers": training.get("num_workers", 0),
        "pin_memory": device.type == "cuda",
    }
    train_loader = build_caption_dataloader(train_dataset, shuffle=True, **loader_options)
    validation_loader = build_caption_dataloader(validation_dataset, shuffle=False, **loader_options)

    model_config = config["model"]
    model = ResNet50GRUCaptioner(
        vocab_size=len(vocabulary),
        pad_id=vocabulary.pad_id,
        embedding_dim=model_config.get("embedding_dim", 256),
        hidden_dim=model_config.get("hidden_dim", 512),
        dropout=model_config.get("dropout", 0.5),
        pretrained_encoder=model_config.get("pretrained_encoder", True),
        encoder_mode="frozen",
    ).to(device)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": model.encoder.parameters(),
                "lr": training.get("encoder_learning_rate", 1e-5),
            },
            {
                "params": [
                    parameter
                    for name, parameter in model.named_parameters()
                    if not name.startswith("encoder.")
                ],
                "lr": training.get("decoder_learning_rate", 5e-4),
            },
        ],
        weight_decay=training.get("weight_decay", 1e-4),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=training.get("scheduler_factor", 0.5),
        patience=training.get("scheduler_patience", 2),
    )

    start_epoch = 0
    best_validation_loss = float("inf")
    history: list[dict] = []
    resume_value = args.resume or training.get("resume")
    if resume_value:
        payload = load_checkpoint(
            resolve_path(resume_value, base),
            model,
            optimizer,
            scheduler,
            map_location=device,
        )
        start_epoch = int(payload["epoch"]) + 1
        best_validation_loss = float(payload.get("best_validation_loss", best_validation_loss))
        history = list(payload.get("history", []))

    unfreeze_epoch = training.get("unfreeze_layer4_epoch")
    epochs = training.get("epochs", 10)
    patience = training.get("early_stopping_patience", 5)
    stale_epochs = 0
    serializable_config = {key: value for key, value in config.items() if not key.startswith("_")}
    (output_dir / "resolved_config.json").write_text(
        json.dumps(serializable_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    for epoch in range(start_epoch, epochs):
        model.set_encoder_mode(
            "layer4" if unfreeze_epoch is not None and epoch >= int(unfreeze_epoch) else "frozen"
        )
        train_loss, elapsed = timed_epoch(
            train_one_epoch,
            model,
            train_loader,
            optimizer,
            device,
            training.get("grad_clip", 5.0),
        )
        validation_loss = evaluate_loss(model, validation_loader, device)
        scheduler.step(validation_loss)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "decoder_learning_rate": optimizer.param_groups[1]["lr"],
            "encoder_learning_rate": optimizer.param_groups[0]["lr"],
            "elapsed_seconds": elapsed,
            "encoder_mode": model.encoder.mode,
        }
        history.append(row)
        write_history(history, output_dir)
        improved = validation_loss < best_validation_loss
        if improved:
            best_validation_loss = validation_loss
            stale_epochs = 0
        else:
            stale_epochs += 1
        save_checkpoint(
            output_dir / "last.pt",
            model,
            optimizer,
            scheduler,
            epoch,
            best_validation_loss,
            serializable_config,
            history,
        )
        if improved:
            save_checkpoint(
                output_dir / "best.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                best_validation_loss,
                serializable_config,
                history,
            )
        print(json.dumps(row, ensure_ascii=False))
        if patience > 0 and stale_epochs >= patience:
            print(f"Early stopping after {stale_epochs} epochs without improvement.")
            break

    best_path = output_dir / "best.pt"
    if best_path.exists():
        load_checkpoint(best_path, model, map_location=device)
    predictions = generate_prediction_records(
        model,
        validation_loader,
        vocabulary,
        device,
        max_length=max_length,
        include_references=False,
    )
    write_jsonl(predictions, output_dir / "validation_predictions.jsonl")


if __name__ == "__main__":
    main()
