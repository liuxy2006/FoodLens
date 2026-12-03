"""在 Kaggle 对固定 v1 六图做离线 Prompt A/B/C。"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
from uuid import uuid4

from evaluation.diet_metrics import evaluate_predictions
from scripts.member_c_prompt_assets import (MODEL_SHA256, find_and_validate_images, find_annotation_set,
                                          find_model_assets)
from task2_diet_record.checkpoint import file_sha256
from task2_diet_record.data import load_image
from task2_diet_record.generation_trace import echo_observation, eos_ids, prompt_hash
from task2_diet_record.interfaces import PROMPT, TransformersDietModel, image_prompt_inputs
from task2_diet_record.schema import parse_output, validate_record, validated_output
from task2_diet_record.vlm import load_backbone
from task2_diet_record.v1_data import ANNOTATIONS_SHA256, V1_SPLIT_SHA256


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs/member_c_prompt_abc_v1.json"
V1 = "nutrition5k-student-v1"


def rgb_sha256(image):
    return sha256(f"{image.width}x{image.height}:RGB:".encode() + image.tobytes()).hexdigest()


def tensor_summary(tensor):
    import torch

    value = tensor.detach().contiguous().cpu()
    stats = value.float()
    return {"shape": list(value.shape), "dtype": str(value.dtype), "device": str(tensor.device),
            "sha256": sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest(),
            "min": stats.min().item(), "max": stats.max().item(), "mean": stats.mean().item(),
            "std": stats.std(unbiased=False).item()}


class ProcessorInputTrace:
    """委托给原 Processor，记录 predict 实际收到的张量。"""

    def __init__(self, processor, image_token_id):
        self.processor = processor
        self.image_token_id = image_token_id
        self.inputs = {}
        self.image_tokens = 0

    def __getattr__(self, name):
        return getattr(self.processor, name)

    def __call__(self, *args, **kwargs):
        inputs = self.processor(*args, **kwargs)
        self.inputs = {key: tensor_summary(value) for key, value in inputs.items()}
        if "pixel_values" not in inputs:
            raise ValueError("Processor did not return pixel_values")
        self.image_tokens = int((inputs["input_ids"] == self.image_token_id).sum().item())
        if not self.image_tokens:
            raise ValueError("Processor did not return image placeholder tokens")
        return inputs


def load_experiment():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    ground_truth = config["ground_truth"]
    expected = {split: V1_SPLIT_SHA256[split] for split in ("train", "val")}
    if (ground_truth["schema_version"] != V1 or ground_truth["archive_sha256"] != ANNOTATIONS_SHA256
            or ground_truth["split_sha256"] != expected):
        raise ValueError("experiment must use the confirmed v1 ground truth")
    prompts = config["prompts"]
    if set(prompts) != {"A", "B", "C"} or prompts["A"]["text"] != PROMPT:
        raise ValueError("experiment requires A (production Prompt), B and C")
    for arm, details in prompts.items():
        text = details["text"]
        if details["sha256"] != prompt_hash(text) or details["characters"] != len(text):
            raise ValueError(f"Prompt {arm} text does not match its configured fingerprint")
    if (set(config["cohort"]) != set(expected)
            or tuple(len(config["cohort"][split]) for split in expected) != (4, 2)):
        raise ValueError("experiment requires the fixed four train and two val slots")
    # 解码参数由现有推理接口固定，预算在构造器显式传入。
    if config["generation"] != {"do_sample": False, "num_beams": 1, "use_cache": True,
                                "max_new_tokens": 1024, "eos": "loaded_base_generation_config"}:
        raise ValueError("configured decoding differs from the fixed experiment settings")
    return config


def select_samples(rows_by_split, images, config):
    """只从预检通过的 train/val 中构建六个实验样本。"""
    samples = []
    for split, ids in config["cohort"].items():
        rows = [row for row in rows_by_split[split] if row["dish_id"] in ids]
        if sorted(row["dish_id"] for row in rows) != sorted(ids):
            raise ValueError(f"{split}: fixed cohort has missing or duplicate IDs")
        lookup = {row["dish_id"]: row for row in rows}
        for dish_id in ids:
            row = lookup[dish_id]
            if (row["split"] != split or row["schema_version"] != V1
                    or validated_output(row["target_text"]) != row["target"]):
                raise ValueError(f"{dish_id}: invalid v1 row")
            path = images[dish_id]
            digest = file_sha256(path)
            if digest != config["fixed_image_sha256"][dish_id]:
                raise ValueError(f"{dish_id}: image does not match the confirmed source SHA256")
            with load_image(path) as image:
                pixels = rgb_sha256(image)
            samples.append({"split": split, "dish_id": dish_id, "image_path": str(path),
                            "image_sha256": digest, "rgb_sha256": pixels,
                            "target": row["target"]})
    if len({sample["rgb_sha256"] for sample in samples}) != len(samples):
        raise ValueError("fixed cohort contains duplicate RGB images")
    return samples


def measure_prompt_tokens(processor, samples, prompts):
    """记录实际 Processor 输入长度，含聊天模板和图像 token。"""
    lengths = {}
    for sample in samples:
        with load_image(sample["image_path"]) as image:
            lengths[sample["dish_id"]] = {}
            for arm, details in prompts.items():
                _, inputs = image_prompt_inputs(processor, image, details["text"])
                lengths[sample["dish_id"]][arm] = int(inputs["attention_mask"][0].sum().item())
    return lengths


def preflight(model_root, processor_override, data_root, config):
    errors = []
    versions = {}
    for package in ("torch", "transformers", "Pillow", "jsonschema", "safetensors", "numpy"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
            errors.append(f"missing runtime dependency: {package}")
    model_path, processor_path, model_assets = find_model_assets(model_root, processor_override)
    errors.extend(model_assets["errors"])
    processor_files = sorted(path for path in processor_path.glob("*")
                             if path.is_file() and path.suffix in (".json", ".model", ".txt", ".jinja")
                             ) if processor_path else []
    gpus = []
    if versions["torch"]:
        try:
            import torch
            for index in range(torch.cuda.device_count()):
                free, total = torch.cuda.mem_get_info(index)
                gpus.append({"index": index, "name": torch.cuda.get_device_name(index),
                             "free_bytes": free, "total_bytes": total})
        except (ImportError, OSError, RuntimeError) as exc:
            errors.append(f"unable to inspect CUDA: {exc}")
    if not gpus:
        errors.append("CUDA GPU unavailable")
    rows, annotation_assets = find_annotation_set(data_root)
    images, image_assets = find_and_validate_images(data_root, rows if not annotation_assets["errors"] else {})
    errors.extend(annotation_assets["errors"])
    errors.extend(image_assets["errors"])
    samples = []
    if images and not image_assets["errors"]:
        try:
            samples = select_samples(rows, images, config)
        except (ImportError, OSError, ValueError) as exc:
            errors.append(f"fixed six-image check: {exc}")
    token_lengths = None
    if samples and processor_path and versions["torch"] and versions["transformers"]:
        try:
            from transformers import AutoProcessor
            processor = AutoProcessor.from_pretrained(str(processor_path), local_files_only=True)
            processor.tokenizer.padding_side = "right"
            token_lengths = measure_prompt_tokens(processor, samples, config["prompts"])
        except Exception as exc:
            errors.append(f"local Processor/token-length check: {type(exc).__name__}: {exc}")
    inventory = {
        "status": "BLOCKED" if errors else "PREFLIGHT_READY", "errors": errors,
        "versions": versions, "gpus": gpus,
        "source_root": str(CONFIG_PATH.parents[1]),
        "model_path": str(model_path) if model_path else None,
        "processor_path": str(processor_path) if processor_path else None,
        "data_root": str(data_root), "weights": [str(model_path / "model.safetensors")] if model_path else [],
        "processor_files": [str(path) for path in processor_files],
        "model_assets": model_assets, "annotation_assets": annotation_assets, "image_assets": image_assets,
        "expected_base_revision": config["base_model"]["expected_revision"],
        "ground_truth": config["ground_truth"],
        "experiment_config_sha256": file_sha256(CONFIG_PATH),
        "prompt_fingerprints": {arm: {"sha256": p["sha256"], "characters": p["characters"]}
                                for arm, p in config["prompts"].items()},
        "processor_token_lengths": {"status": "MEASURED" if token_lengths is not None else "BLOCKED",
                                    "definition": "active Processor input tokens including image and chat template",
                                    "by_dish_id": token_lengths},
        "samples": [{key: value for key, value in row.items() if key != "target"} for row in samples],
    }
    return inventory, samples


def observe(predictor, processor_trace, sample, arm):
    """通过现有 predict 生成，并读取该次 Processor 和生成记录。"""
    record = {"arm": arm, **{key: value for key, value in sample.items() if key != "target"},
              "raw_text": None, "new_token_ids": None, "json_parsed": None, "schema_valid": None}
    processor_trace.inputs = {}
    processor_trace.image_tokens = 0
    try:
        raw = predictor.predict(sample["image_path"])
        record["raw_text"] = raw
        record["echo"] = echo_observation(raw, predictor.prompt)
        record["echo_against_original_prompt"] = echo_observation(raw, PROMPT)
        record.update(json_parsed=False, schema_valid=False, schema_errors=[])
        try:
            parsed = parse_output(raw)
        except (ValueError, TypeError) as exc:
            record["parse_error"] = str(exc)
        else:
            errors = validate_record(parsed)
            record.update(json_parsed=True, schema_valid=not errors, schema_errors=errors)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        record["runtime_error"] = f"{type(exc).__name__}: {exc}"
    record["processor_inputs"] = processor_trace.inputs
    record["image_tokens"] = processor_trace.image_tokens
    record["trace"] = predictor.last_trace
    record["generation"] = predictor.last_generation
    if predictor.last_trace:
        record["new_token_ids"] = predictor.last_trace["new_token_ids"]
    return record


def paired_inputs_match(a, b):
    def vision(record):
        return {key: value for key, value in record["processor_inputs"].items()
                if key.startswith(("pixel", "image"))}
    return (vision(a) == vision(b) and a["image_tokens"] == b["image_tokens"]
            and a["trace"]["effective_eos_ids"] == b["trace"]["effective_eos_ids"]
            and a["trace"]["generation_overrides"] == b["trace"]["generation_overrides"])


def summarize(records, targets):
    scores = evaluate_predictions([row["raw_text"] for row in records], targets)
    return {"samples": scores["samples"], "parse_rate": scores["json_parse_rate"],
            "schema_valid_rate": scores["schema_valid_rate"], "echo_rate": (
                sum(row["echo"]["echo_flag"] for row in records) / len(records)),
            "echo_against_original_rate": (
                sum(row["echo_against_original_prompt"]["echo_flag"] for row in records) / len(records)),
            "ingredient_micro_f1_all": scores["micro"]["f1"], "ingredient_counts": scores["counts"],
            "ingredient_micro_valid_only": scores["valid_only"]["micro"],
            "nutrition_mse_valid_only": scores["mse_valid_only"],
            "mse_numeric_overflow_fields": scores.get("mse_numeric_overflow", {}).get("valid_only"),
            "valid_predictions": scores["valid_predictions"], "invalid_predictions": scores["invalid_predictions"],
            "failures_by_stage": scores["failure_counts_by_stage"]}


def write_json(path, report):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def run(model_path, processor_path, samples, inventory, config, output):
    assets = {model_path / "config.json", *(Path(path) for path in inventory["weights"]),
              *(Path(path) for path in inventory["processor_files"])}
    assets.update(path for path in model_path.glob("*.json") if path.is_file())
    fingerprints = {str(path): file_sha256(path) for path in sorted(assets)}
    if fingerprints[str(model_path / "model.safetensors")] != MODEL_SHA256:
        raise ValueError("model.safetensors SHA256 changed after preflight")
    model, processor = load_backbone(str(model_path), device="cuda", allow_download=False,
                                    processor_path=str(processor_path))
    stop_ids = eos_ids(model)
    if not stop_ids:
        raise ValueError("loaded model has no effective EOS configuration")
    budget = config["generation"]["max_new_tokens"]
    processor_trace = ProcessorInputTrace(processor, model.config.image_token_id)
    predictors = {arm: TransformersDietModel(model, processor_trace, max_new_tokens=budget, prompt=p["text"])
                  for arm, p in config["prompts"].items()}
    write_json(output / "run_config.json", {
        "assets_sha256": fingerprints,
        "base_revision_hint": config["base_model"]["expected_revision"], "local_files_only": True,
        "ground_truth": config["ground_truth"], "experiment_config_sha256": inventory["experiment_config_sha256"],
        "device": str(model.device),
        "dtype": str(model.dtype), "model_class": type(model).__name__,
        "processor_class": type(processor).__name__, "generation_config": model.generation_config.to_dict(),
        "effective_eos_ids": stop_ids, "max_new_tokens": budget,
        "prompts": config["prompts"],
    })
    results = {arm: [] for arm in predictors}
    pairs = []
    with (output / "samples.jsonl").open("x", encoding="utf-8") as stream:
        for sample in samples:
            pair = {}
            path = sample["image_path"]
            if file_sha256(path) != sample["image_sha256"]:
                raise ValueError(f"image changed after preflight: {path}")
            for arm, predictor in predictors.items():
                record = observe(predictor, processor_trace, sample, arm)
                record["ground_truth_version"] = V1
                results[arm].append(record)
                pair[arm] = record
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
            acquisition_ok = all("runtime_error" not in row for row in pair.values())
            matches = None
            lengths = None
            if acquisition_ok:
                matches = {f"A/{arm}": paired_inputs_match(pair["A"], pair[arm]) for arm in ("B", "C")}
                lengths = {arm: record["trace"]["input_tokens"] for arm, record in pair.items()}
            measured = inventory["processor_token_lengths"]["by_dish_id"][sample["dish_id"]]
            pairs.append({"dish_id": sample["dish_id"], "split": sample["split"], "acquisition_ok": acquisition_ok,
                          "matches_by_arm": matches, "processor_token_lengths": lengths,
                          "matches_preflight_token_lengths": lengths == measured,
                          "matched_visual_inputs_and_generation_settings": all(matches.values()) if matches else None})
    write_json(output / "pairs.json", pairs)
    if not all(pair["matched_visual_inputs_and_generation_settings"] and pair["matches_preflight_token_lengths"]
               for pair in pairs):
        raise ValueError("runtime error or unmatched visual inputs/EOS/settings/token lengths; see samples.jsonl and pairs.json")
    metrics = {}
    for arm, records in results.items():
        metrics[arm] = {}
        for scope in ("all", *config["cohort"]):
            indices = [i for i, row in enumerate(records) if scope == "all" or row["split"] == scope]
            metrics[arm][scope] = summarize([records[i] for i in indices], [samples[i]["target"] for i in indices])
    write_json(output / "summary.json", {
        "ground_truth_for_f1_and_mse": config["ground_truth"],
        "parse_and_schema_reference": "raw output and shared task2 schema; independent of ground-truth labels",
        "arms": metrics,
        "paired_outcomes": [{"dish_id": s["dish_id"], "split": s["split"],
                             "same_generated_ids_as_a": {arm: r["new_token_ids"] == a["new_token_ids"]
                                                         for arm, r in (("B", b), ("C", c))},
                             **{key: {arm: r[key] for arm, r in zip(("A", "B", "C"), (a, b, c))}
                                for key in ("json_parsed", "schema_valid")},
                             "echo": {arm: r["echo"]["echo_flag"]
                                      for arm, r in zip(("A", "B", "C"), (a, b, c))}}
                            for s, a, b, c in zip(samples, results["A"], results["B"], results["C"])],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="模型挂载根目录，递归定位固定权重")
    parser.add_argument("--processor", type=Path, help="可选独立 Processor 搜索根目录")
    parser.add_argument("--data", required=True, type=Path, help="FoodLens 数据挂载根目录")
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--run", action="store_true", help="显式执行 6×3 次零样本推理")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    output = args.output_root / f"{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    model_root = args.model.resolve()
    processor_root = args.processor.resolve() if args.processor else None
    try:
        config = load_experiment()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        inventory = {"status": "BLOCKED", "errors": [f"experiment config: {exc}"]}
        samples = []
    else:
        inventory, samples = preflight(model_root, processor_root, args.data.resolve(), config)
    write_json(output / "preflight.json", inventory)
    status = {"status": inventory["status"], "output": str(output), "errors": inventory["errors"]}
    if args.run and not inventory["errors"]:
        try:
            run(Path(inventory["model_path"]), Path(inventory["processor_path"]),
                samples, inventory, config, output)
        except Exception as exc:
            status.update(status="FAILED", errors=[f"{type(exc).__name__}: {exc}"])
        else:
            status["status"] = "COMPLETE"
    write_json(output / "status.json", status)
    print(json.dumps(status, ensure_ascii=False))
    return 2 if status["status"] in ("BLOCKED", "FAILED") else 0


if __name__ == "__main__":
    raise SystemExit(main())
