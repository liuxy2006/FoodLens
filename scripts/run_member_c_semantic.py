"""独立的 v1 六图离线语义审计和 C/C2 两图对照，无训练。"""
import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from importlib.metadata import version
import json
import os
from pathlib import Path
from uuid import uuid4

from scripts import run_member_c_prompt_ab as ab
from scripts.member_c_prompt_assets import find_and_validate_images, find_annotation_set, find_model_assets
from scripts.run_member_c_constrained import aggregate
from task2_diet_record.checkpoint import file_sha256
from task2_diet_record.constrained_json import ConstrainedGenerate, XGrammarBackend, check_matcher, schema_grammar
from task2_diet_record.generation_trace import prompt_hash
from task2_diet_record.semantic_validator import build_v1_profile, inspect_prediction


C2_PATH = ab.CONFIG_PATH.with_name("member_c_prompt_c2.txt")
PILOT = ("dish_1559149688", "dish_1561567053")


def json_record(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, default=str)


def write_report(path, report):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False, default=str) + "\n")


def semantic_summary(audits):
    checked = [row for row in audits if row["status"] == "CHECKED"]
    return {"checked": len(checked), "consistent": sum(row["mass"]["consistent"] for row in checked),
            "mean_absolute_gap_g": (sum(row["mass"]["absolute_gap_g"] for row in checked) / len(checked)
                                    if checked else None),
            "severity_counts": dict(Counter(row["severity"] for row in checked)),
            "issue_counts": dict(Counter(issue["code"] for row in checked for issue in row["issues"]))}


def audit_baseline(samples_path, profile, config):
    rows = []
    splits = {dish_id: split for split, ids in config["cohort"].items() for dish_id in ids}
    remaining = set(splits)
    for line in samples_path.read_bytes().splitlines():
        record = json.loads(line)
        if record["arm"] != "C_constrained":
            continue
        dish_id = record["dish_id"]
        if (dish_id not in remaining or record["split"] != splits[dish_id]
                or record["ground_truth_version"] != config["ground_truth"]["schema_version"]
                or record["image_sha256"] != config["fixed_image_sha256"][dish_id]
                or record["trace"]["prompt_sha256"] != config["prompts"]["C"]["sha256"]):
            raise ValueError(f"invalid or repeated baseline fingerprint: {dish_id}")
        remaining.remove(dish_id)
        rows.append({"dish_id": dish_id, "raw_prediction_sha256": prompt_hash(record["raw_text"]),
                     **inspect_prediction(record["raw_text"], profile)})
    if remaining:
        raise ValueError(f"incomplete six-image baseline: {sorted(remaining)}")
    return {"source": str(samples_path), "source_sha256": file_sha256(samples_path),
            "train_sha256": profile["train_sha256"], "train_rows": profile["rows"],
            "train_vocabulary_size": len(profile["ingredients"]), "train_plate_weight": profile["plate"],
            "train_item_weight": profile["item"], "summary": semantic_summary(rows), "rows": rows}


def assess_pilot(arms, pairs):
    if len(pairs) != 2 or not all(pair["matched_inputs_and_decode"] for pair in pairs):
        return "PILOT_NOT_COMPARABLE"
    if any(arm["official"].get("raw_schema_valid_rate") != 1 or arm["semantic"]["checked"] != 2
           for arm in arms.values()):
        return "HOLD_TWO_IMAGE_GATE"
    a, b = (arms[arm]["official"] for arm in ("C", "C2"))
    sa, sb = (arms[arm]["semantic"] for arm in ("C", "C2"))
    clear = (b["ingredient_counts"]["fp"] < a["ingredient_counts"]["fp"]
             and b["ingredient_counts"]["fn"] <= a["ingredient_counts"]["fn"]
             and b["ingredient_micro_f1_all"] >= a["ingredient_micro_f1_all"]
             and sb["consistent"] >= sa["consistent"]
             and sb["mean_absolute_gap_g"] < sa["mean_absolute_gap_g"]
             and b["nutrition_mse_valid_only"]["total_weight_g"] <= a["nutrition_mse_valid_only"]["total_weight_g"])
    return "REVIEW_SIX_IMAGE_EXPANSION" if clear else "HOLD_NO_CLEAR_IMPROVEMENT"


def pilot_assets(data_root, model_root, config):
    rows, annotation_assets = find_annotation_set(data_root)
    model_path, processor_path, model_assets = find_model_assets(model_root)
    errors = annotation_assets["errors"] + model_assets["errors"]
    pilot_config = {**config, "cohort": {"train": [PILOT[0]], "val": [PILOT[1]]}}
    selected = {split: [row for row in rows.get(split, []) if row["dish_id"] in ids]
                for split, ids in pilot_config["cohort"].items()}
    images, image_assets = find_and_validate_images(data_root, selected if not annotation_assets["errors"] else {})
    errors.extend(image_assets["errors"])
    samples = []
    if not annotation_assets["errors"] and not image_assets["errors"]:
        samples = ab.select_samples(selected, images, pilot_config)
    profile = None
    if not annotation_assets["errors"]:
        profile = build_v1_profile(annotation_assets["selected"]["splits"]["train"]["path"])
    versions = {}
    try:
        import torch
        from xgrammar import Grammar
        versions = {package: version(package) for package in ("torch", "transformers", "xgrammar")}
        if not torch.cuda.is_available():
            errors.append("CUDA unavailable")
        Grammar.from_ebnf(schema_grammar())
    except Exception as exc:
        errors.append(f"runtime preflight: {type(exc).__name__}: {exc}")
    return {"errors": errors, "versions": versions, "model_assets": model_assets,
            "annotation_assets": annotation_assets, "image_assets": image_assets,
            "model": str(model_path) if model_path else None,
            "processor": str(processor_path) if processor_path else None}, samples, profile


def run_pilot(output, inventory, samples, profile, prompts, config):
    model_path, processor_path = Path(inventory["model"]), Path(inventory["processor"])
    files = {model_path / "model.safetensors", *(model_path.glob("*.json")), *(processor_path.glob("*"))}
    hashes = {str(path): file_sha256(path) for path in sorted(files)
              if path.is_file() and (path.name == "model.safetensors"
                                     or path.suffix in (".json", ".txt", ".model", ".jinja"))}
    if hashes[str(model_path / "model.safetensors")] != ab.MODEL_SHA256:
        raise ValueError("base model hash mismatch")
    model, processor = ab.load_backbone(str(model_path), device="cuda", allow_download=False,
                                       processor_path=str(processor_path))
    backend = XGrammarBackend(model, processor.tokenizer)
    check_matcher(backend)
    wrapper = ConstrainedGenerate(model, backend)
    trace = ab.ProcessorInputTrace(processor, model.config.image_token_id)
    predictors = {arm: ab.TransformersDietModel(wrapper, trace, prompt=text,
                                               max_new_tokens=config["generation"]["max_new_tokens"])
                  for arm, text in prompts.items()}
    write_report(output / "runtime.json", {
        "model_class": type(model).__name__, "processor_class": type(processor).__name__, "adapter": None,
        "asset_sha256": hashes, "versions": inventory["versions"], "generation": config["generation"],
        "eos_ids": backend.stop_ids, "grammar": backend.grammar, "pilot_dish_ids": PILOT,
        "prompt": {arm: {"text": text, "sha256": prompt_hash(text)} for arm, text in prompts.items()},
        "profile_train_sha256": profile["train_sha256"],
    })
    results = {arm: [] for arm in prompts}
    audits = {arm: [] for arm in prompts}
    pairs = []
    with (output / "samples.jsonl").open("x", encoding="utf-8") as raw_stream:
        for sample in samples:
            if file_sha256(sample["image_path"]) != sample["image_sha256"]:
                raise ValueError(f"image changed after preflight: {sample['dish_id']}")
            pair = {}
            for arm, predictor in predictors.items():
                wrapper.last_mask_audit = None
                row = ab.observe(predictor, trace, sample, arm)
                mask = wrapper.last_mask_audit or {}
                suffix = row.get("new_token_ids") or []
                row["logits_mask_audit"] = wrapper.last_mask_audit
                row["grammar_eos_valid"] = (mask.get("calls") == len(suffix) and mask.get("eos_only_calls") == 1
                                             and backend.validate_tokens(suffix))
                raw_stream.write(json_record(row) + "\n")
                raw_stream.flush()
                results[arm].append(row)
                audits[arm].append({"dish_id": row["dish_id"], **inspect_prediction(row["raw_text"], profile)})
                pair[arm] = row
            matched = all(not row.get("runtime_error") and row["grammar_eos_valid"]
                          and row["trace"]["prompt_sha256"] == prompt_hash(prompts[arm])
                          for arm, row in pair.items())
            pairs.append({"dish_id": sample["dish_id"], "matched_inputs_and_decode":
                          matched and ab.paired_inputs_match(pair["C"], pair["C2"])})
    arms = {arm: {"official": aggregate(records, [sample["target"] for sample in samples]),
                  "semantic": semantic_summary(audits[arm])} for arm, records in results.items()}
    result = assess_pilot(arms, pairs)
    write_report(output / "semantic.json", audits)
    write_report(output / "summary.json", {"arms": arms, "pairs": pairs, "decision": result,
                                          "formal_training_recommended": False})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--audit-samples", type=Path, help="离线复核现有六图 samples.jsonl")
    parser.add_argument("--train-source", type=Path, default=Path("data/raw/annotations.zip"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--run", action="store_true", help="显式运行两图 C/C2 零样本对照")
    args = parser.parse_args()
    if not args.audit_samples and (not args.model or not args.data):
        parser.error("provide --audit-samples or both --model and --data")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    output = args.output_root / f"{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    status = {"status": "BLOCKED", "output": str(output), "errors": []}
    try:
        config = ab.load_experiment()
        if args.audit_samples:
            audit = audit_baseline(args.audit_samples, build_v1_profile(args.train_source), config)
            write_report(output / "baseline_semantic.json", audit)
            status["status"] = "AUDIT_COMPLETE"
        else:
            prompts = {"C": config["prompts"]["C"]["text"], "C2": C2_PATH.read_text(encoding="utf-8").strip()}
            inventory, samples, profile = pilot_assets(args.data, args.model, config)
            write_report(output / "preflight.json", inventory)
            status["errors"] = inventory["errors"]
            if not inventory["errors"]:
                status["status"] = "PREFLIGHT_READY"
                if args.run:
                    status["status"] = "FAILED"
                    status["status"] = run_pilot(output, inventory, samples, profile, prompts, config)
    except Exception as exc:
        status["errors"].append(f"{type(exc).__name__}: {exc}")
    write_report(output / "status.json", status)
    print(json_record(status))
    return 2 if status["status"] in ("BLOCKED", "FAILED", "PILOT_NOT_COMPARABLE") else 0


if __name__ == "__main__":
    raise SystemExit(main())
