"""独立的 v1 六图离线语义审计和 C/C2 两图对照，无训练。"""
import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from functools import partial
from importlib.metadata import version
from itertools import groupby
import json
import os
from pathlib import Path
from uuid import uuid4

from scripts import run_member_c_prompt_ab as ab
from scripts.member_c_bounded_completion import BOUNDED, completion_plan, read_completion_archive
from scripts.member_c_prompt_assets import find_and_validate_images, find_annotation_set, find_model_assets
from scripts.run_member_c_constrained import aggregate
from task2_diet_record.checkpoint import file_sha256
from task2_diet_record.constrained_json import ConstrainedGenerate, XGrammarBackend, check_matcher, schema_grammar
from task2_diet_record.generation_trace import prompt_hash
from task2_diet_record.numeric_bounds import (ObservedBoundedMask, bounded_grammar, check_boundaries, numeric_literals,
                                             train_numeric_bounds)
from task2_diet_record.semantic_validator import build_v1_profile, inspect_prediction, inspect_with_bounds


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


def load_saved_c2_run(directory, config, include_records=False):
    expected = {(arm, dish): split for arm in ("C", "C2") for dish, split in zip(PILOT, ("train", "val"))}
    prompt_hashes = {"C": config["prompts"]["C"]["sha256"],
                     "C2": prompt_hash(C2_PATH.read_text(encoding="utf-8").strip())}
    files = {name: directory / name for name in ("samples.jsonl", "summary.json", "semantic.json", "runtime.json")}
    rows, source_rows = [], []
    for line in files["samples.jsonl"].read_bytes().splitlines():
        row = json.loads(line)
        arm, dish = row["arm"], row["dish_id"]
        split = expected.pop((arm, dish), None)
        if (split is None or split != row["split"] or row["image_sha256"] != config["fixed_image_sha256"][dish]
                or row["trace"]["prompt_sha256"] != prompt_hashes[arm]):
            raise ValueError(f"unexpected, repeated or mismatched saved row: {arm}/{dish}")
        source_rows.append(row)
        offset, runs = 0, []
        for token, group in groupby(row["new_token_ids"]):
            length = sum(1 for _ in group)
            if length >= 4:
                runs.append({"token_id": token, "start_index": offset, "length": length})
            offset += length
        rows.append({"arm": arm, "split": split, "dish_id": dish, "raw_text": row["raw_text"],
                     "new_token_ids": row["new_token_ids"], "mask": row.get("logits_mask_audit"),
                     "repeated_token_runs": runs,
                     "numeric_literals": numeric_literals(row["raw_text"]) if row["schema_valid"] else []})
    if expected:
        raise ValueError(f"saved two-image pilot is incomplete: {sorted(expected)}")
    report = {"files_sha256": {name: file_sha256(path) for name, path in files.items()},
              "summary": json.loads(files["summary.json"].read_text(encoding="utf-8")),
              "runtime": json.loads(files["runtime.json"].read_text(encoding="utf-8")),
              "semantic": json.loads(files["semantic.json"].read_text(encoding="utf-8")), "samples": rows}
    if include_records:
        report["source_records"] = source_rows
    return report


def validate_reused_runtime(saved, hashes, versions, config, backend):
    runtime = saved["runtime"]

    def by_filename(table):
        names = {}
        for path, digest in table.items():
            name = Path(path).name
            if name in names and names[name] != digest:
                raise ValueError(f"ambiguous model/Processor fingerprint: {name}")
            names[name] = digest
        return names

    if (runtime["adapter"] is not None or runtime["generation"] != config["generation"]
            or runtime["grammar"] != backend.grammar or runtime["eos_ids"] != backend.stop_ids
            or runtime["versions"] != versions
            or by_filename(runtime["asset_sha256"]) != by_filename(hashes)):
        raise ValueError("saved C/C2 runtime does not match the current base model, Processor, grammar and decode settings")


def pilot_assets(data_root, model_root, config, complete_six=False):
    rows, annotation_assets = find_annotation_set(data_root)
    model_path, processor_path, model_assets = find_model_assets(model_root)
    errors = annotation_assets["errors"] + model_assets["errors"]
    pilot_config = config if complete_six else {**config, "cohort": {"train": [PILOT[0]], "val": [PILOT[1]]}}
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


def six_image_summary(samples, results, audits, pairs, plan):
    """保留按图的缺失状态和分母，评分函数继续使用原始预测。"""
    targets = {sample["dish_id"]: sample["target"] for sample in samples}
    split_ids = {split: [sample["dish_id"] for sample in samples if sample["split"] == split]
                 for split in ("train", "val")}
    per_image = {dish_id: {"split": split, "arms": {}} for split, ids in split_ids.items() for dish_id in ids}
    for arm, rows in results.items():
        found = {row["dish_id"]: (row, audit) for row, audit in zip(rows, audits[arm], strict=True)}
        for dish_id in targets:
            if dish_id not in found:
                per_image[dish_id]["arms"][arm] = {"status": "unavailable", "reason": "no archived prediction"}
                continue
            row, audit = found[dish_id]
            per_image[dish_id]["arms"][arm] = {
                "status": "runtime_error" if row.get("runtime_error") else "recorded",
                "generation_origin": row["generation_origin"], "json_parsed": row["json_parsed"],
                "schema_valid": row["schema_valid"], "ended_with_eos": row["generation"].get("ended_with_eos"),
                "grammar_eos_valid": row["grammar_eos_valid"], "numeric_fields": row["numeric_fields"],
                "numeric_bound_mask_hits": (len((row["logits_mask_audit"] or {}).get("boundary_hits", []))
                                            if arm == BOUNDED else None),
                "official": aggregate([row], [targets[dish_id]]), "semantic": audit,
            }
    groups = {}
    for scope, ids in (("overall", list(targets)), *split_ids.items()):
        groups[scope] = {}
        for arm, rows in results.items():
            positions = [i for i, row in enumerate(rows) if row["dish_id"] in ids]
            selected = [rows[i] for i in positions]
            missing = [dish_id for dish_id in ids if not any(row["dish_id"] == dish_id for row in selected)]
            diagnostics = semantic_summary([audits[arm][i] for i in positions])
            measured = aggregate(selected, [targets[row["dish_id"]] for row in selected])
            groups[scope][arm] = {"coverage": {"available": len(selected), "expected": len(ids), "missing": missing},
                                  "official": measured if not missing else None,
                                  "available_subset_official": measured if missing and selected else None,
                                  "semantic": diagnostics,
                                  "semantic_issue_count": sum(diagnostics["issue_counts"].values()),
                                  "numeric_bound_mask_hits": (sum(len((row["logits_mask_audit"] or {}).get(
                                      "boundary_hits", [])) for row in selected) if arm == BOUNDED else None)}
    accepted = all(row.get("schema_valid") and row["grammar_eos_valid"]
                   and all(number["in_range"] for number in row["numeric_fields"])
                   for row in results[BOUNDED])
    generated = {(arm, row["dish_id"]) for arm, rows in results.items() for row in rows
                 if row["generation_origin"] == "new_generation"}
    completed = len(results[BOUNDED]) == 6 and generated == set(plan) and accepted and all(
        pair["matched_inputs_and_decode"] for pair in pairs)
    return {"decision": "BOUNDED_SIX_RECORDED" if completed else "HOLD_BOUNDED_SIX",
            "planned_generation": [{"arm": arm, "dish_id": dish_id} for arm, dish_id in plan],
            "new_generation_count": len(generated),
            "overall": groups["overall"], "by_split": {split: groups[split] for split in split_ids},
            "per_image": per_image, "pairs": pairs, "formal_training_recommended": False,
            "pooled_scope": "diagnostic only; train and val are reported separately"}


def run_pilot(output, inventory, samples, profile, prompts, config, numeric_bounds=None, reuse_path=None,
              completion=None):
    model_path, processor_path = Path(inventory["model"]), Path(inventory["processor"])
    files = {model_path / "model.safetensors", *(model_path.glob("*.json")), *(processor_path.glob("*"))}
    hashes = {str(path): file_sha256(path) for path in sorted(files)
              if path.is_file() and (path.name == "model.safetensors"
                                     or path.suffix in (".json", ".txt", ".model", ".jinja"))}
    if hashes[str(model_path / "model.safetensors")] != ab.MODEL_SHA256:
        raise ValueError("base model hash mismatch")
    saved = load_saved_c2_run(reuse_path, config, include_records=True) if reuse_path and not completion else None
    model, processor = ab.load_backbone(str(model_path), device="cuda", allow_download=False,
                                       processor_path=str(processor_path))
    backend = XGrammarBackend(model, processor.tokenizer)
    check_matcher(backend)
    reused = {}
    if saved:
        validate_reused_runtime(saved, hashes, inventory["versions"], config, backend)
        reused = {(row["arm"], row["dish_id"]): row for row in saved["source_records"]}
    plan = []
    if completion:
        for archive in completion.values():
            runtime = archive["runtime"]
            archive = {**archive, "runtime": {**runtime, "versions":
                      {key: runtime["versions"][key] for key in inventory["versions"]}}}
            validate_reused_runtime(archive, hashes, inventory["versions"], config, backend)
        reused, plan = completion_plan(config["cohort"], completion, PILOT)
    wrappers = {arm: ConstrainedGenerate(model, backend) for arm in prompts}
    backends = dict.fromkeys(prompts, backend)
    caps = numeric_bounds["inclusive_max"] if numeric_bounds else None
    if caps is not None:
        bounded = XGrammarBackend(model, processor.tokenizer, grammar=bounded_grammar(caps))
        check_matcher(bounded)
        check_boundaries(bounded, caps)
        backends["C2-Bounded"] = bounded
        wrappers["C2-Bounded"] = ConstrainedGenerate(
            model, bounded, mask_factory=partial(ObservedBoundedMask, reference_backend=backend))
    trace = ab.ProcessorInputTrace(processor, model.config.image_token_id)
    if completion:
        for (arm, dish_id), row in reused.items():
            mask = row["logits_mask_audit"]
            suffix = row["new_token_ids"]
            if (mask["calls"] != len(suffix) or mask["eos_only_calls"] != 1
                    or not backends[arm].validate_tokens(suffix)):
                raise ValueError(f"saved grammar or EOS evidence differs: {arm}/{dish_id}")
    predictors = {arm: ab.TransformersDietModel(wrappers[arm], trace, prompt=text,
                                               max_new_tokens=config["generation"]["max_new_tokens"])
                  for arm, text in prompts.items() if not (saved or completion) or arm == BOUNDED}
    write_report(output / "runtime.json", {
        "model_class": type(model).__name__, "processor_class": type(processor).__name__, "adapter": None,
        "asset_sha256": hashes, "versions": inventory["versions"], "generation": config["generation"],
        "eos_ids": backend.stop_ids, "grammar": backend.grammar, "pilot_dish_ids": PILOT,
        "prompt": {arm: {"text": text, "sha256": prompt_hash(text)} for arm, text in prompts.items()},
        "profile_train_sha256": profile["train_sha256"],
        "numeric_bounds": numeric_bounds,
        "bounded_grammar": backends["C2-Bounded"].grammar if caps is not None else None,
        "retry_policy": "none; each arm generates one unmodified attempt per image",
        "reused_baseline": ({"directory": str(reuse_path), "files_sha256": saved["files_sha256"]}
                            if saved else None),
        "completion_archives": ({key: archive["receipt"] for key, archive in completion.items()}
                                if completion else None),
    })
    results = {arm: [] for arm in prompts}
    audits = {arm: [] for arm in prompts}
    pairs = []
    with (output / "samples.jsonl").open("x", encoding="utf-8") as raw_stream:
        for sample in samples:
            if file_sha256(sample["image_path"]) != sample["image_sha256"]:
                raise ValueError(f"image changed after preflight: {sample['dish_id']}")
            pair = {}
            for arm in prompts:
                key = (arm, sample["dish_id"])
                if key in reused:
                    row = {**reused[key], "generation_origin": "reused_kaggle_export"}
                    mask = row["logits_mask_audit"] or {}
                elif completion and key not in plan:
                    continue
                else:
                    wrapper = wrappers[arm]
                    wrapper.last_mask_audit = None
                    row = ab.observe(predictors[arm], trace, sample, arm)
                    row.update(logits_mask_audit=wrapper.last_mask_audit, generation_origin="new_generation")
                    mask = wrapper.last_mask_audit or {}
                suffix = row.get("new_token_ids") or []
                row["grammar_eos_valid"] = (mask.get("calls") == len(suffix) and mask.get("eos_only_calls") == 1
                                             and backends[arm].validate_tokens(suffix))
                if caps is not None:
                    row.update(attempt=1, retry_reason=None)
                if completion:
                    row["numeric_fields"] = []
                    if row["schema_valid"]:
                        for number in numeric_literals(row["raw_text"]):
                            value = Decimal(number["literal"])
                            limit = caps[number["path"][-1]]
                            row["numeric_fields"].append({**number, "inclusive_max": limit,
                                                          "in_range": 0 <= value <= limit,
                                                          "at_upper_bound": value == limit})
                raw_stream.write(json_record(row) + "\n")
                raw_stream.flush()
                results[arm].append(row)
                diagnostic = (inspect_with_bounds(row["raw_text"], profile, caps) if caps is not None
                              else inspect_prediction(row["raw_text"], profile))
                audits[arm].append({"dish_id": row["dish_id"], **diagnostic})
                pair[arm] = row
            matched = all(not row.get("runtime_error") and row["grammar_eos_valid"]
                          and row["trace"]["prompt_sha256"] == prompt_hash(prompts[arm])
                          for arm, row in pair.items())
            if matched and caps is not None and "C2" in pair:
                matched = pair["C2"]["trace"]["input_token_ids"] == pair["C2-Bounded"]["trace"]["input_token_ids"]
            pairs.append({"dish_id": sample["dish_id"], "matched_inputs_and_decode":
                          matched and all(ab.paired_inputs_match(next(iter(pair.values())), row)
                                          for row in pair.values())})
            if completion:
                pairs[-1]["compared_arms"] = list(pair)
                if len(pair) == 1:
                    # 无归档基线可配对时，单臂的原始身份、文法和终止检查仍然有效。
                    pairs[-1]["comparison_coverage"] = "bounded_only"
    if completion:
        report = six_image_summary(samples, results, audits, pairs, plan)
        write_report(output / "semantic.json", audits)
        write_report(output / "summary.json", report)
        return report["decision"]
    arms = {arm: {"official": aggregate(records, [sample["target"] for sample in samples]),
                  "semantic": semantic_summary(audits[arm])} for arm, records in results.items()}
    result = assess_pilot(arms, pairs)
    split_results = {}
    if caps is not None:
        for split in ("train", "val"):
            indices = [index for index, sample in enumerate(samples) if sample["split"] == split]
            split_results[split] = {}
            for arm, records in results.items():
                subset = [records[index] for index in indices]
                diagnostic = semantic_summary([audits[arm][index] for index in indices])
                mask_hits = [hit for row in subset for hit in (row["logits_mask_audit"] or {}).get("boundary_hits", [])]
                split_results[split][arm] = {
                    "official": aggregate(subset, [samples[index]["target"] for index in indices]),
                    "semantic": diagnostic, "semantic_issue_count": sum(diagnostic["issue_counts"].values()),
                    "numeric_bound_mask_hits": len(mask_hits) if arm == "C2-Bounded" else None,
                    "raw_values_above_bound": diagnostic["issue_counts"].get("above_experiment_bound", 0),
                }
        bounded_ready = all(pair["matched_inputs_and_decode"] for pair in pairs) and (
            arms["C2-Bounded"]["official"].get("raw_schema_valid_rate") == 1
            and not any(row["issues"] and any(issue["code"] == "above_experiment_bound"
                                              for issue in row["issues"]) for row in audits["C2-Bounded"]))
        result = "BOUNDED_PILOT_RECORDED" if bounded_ready else "HOLD_BOUNDED_PILOT"
    write_report(output / "semantic.json", audits)
    write_report(output / "summary.json", {"arms": arms, "by_split": split_results, "pairs": pairs, "decision": result,
                                          "pooled_scope": "diagnostic across train and val, not validation performance",
                                          "formal_training_recommended": False})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    offline = parser.add_mutually_exclusive_group()
    offline.add_argument("--audit-samples", type=Path, help="离线复核现有六图 samples.jsonl")
    offline.add_argument("--inspect-c2-run", type=Path, help="离线检查真实 C/C2 两图产物目录")
    parser.add_argument("--train-source", type=Path, default=Path("data/raw/annotations.zip"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--run", action="store_true", help="显式运行两图 C/C2 零样本对照")
    parser.add_argument("--bounded", action="store_true", help="加入使用原 C2 提示的有界数字对照")
    parser.add_argument("--reuse-c2-run", type=Path, help="复用完整真实 C/C2 记录，只生成 C2-Bounded")
    parser.add_argument("--complete-bounded-six", type=Path, metavar="BOUNDED_PILOT_DIR",
                        help="复用两条有界结果，只生成固定六图中的剩余四条")
    parser.add_argument("--reuse-c-six-run", type=Path, help="可选旧版六图 C 运行目录")
    args = parser.parse_args()
    if args.complete_bounded_six and (not args.reuse_c2_run or args.audit_samples or args.inspect_c2_run):
        parser.error("--complete-bounded-six requires --reuse-c2-run in generation mode")
    if args.reuse_c_six_run and not args.complete_bounded_six:
        parser.error("--reuse-c-six-run requires --complete-bounded-six")
    bounded_mode = args.bounded or bool(args.complete_bounded_six)
    if args.reuse_c2_run and (not bounded_mode or args.audit_samples or args.inspect_c2_run):
        parser.error("--reuse-c2-run requires bounded generation mode")
    if not (args.audit_samples or args.inspect_c2_run) and (not args.model or not args.data):
        parser.error("provide --audit-samples, --inspect-c2-run, or both --model and --data")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    output = args.output_root / f"{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    status = {"status": "BLOCKED", "output": str(output), "errors": []}
    try:
        config = ab.load_experiment()
        if args.inspect_c2_run:
            write_report(output / "saved_c2_numeric_audit.json", load_saved_c2_run(args.inspect_c2_run, config))
            status["status"] = "AUDIT_COMPLETE"
        elif args.audit_samples:
            if args.bounded:
                raise ValueError("--bounded applies to the pilot, not the existing six-image audit")
            audit = audit_baseline(args.audit_samples, build_v1_profile(args.train_source), config)
            write_report(output / "baseline_semantic.json", audit)
            status["status"] = "AUDIT_COMPLETE"
        else:
            prompts = {"C": config["prompts"]["C"]["text"], "C2": C2_PATH.read_text(encoding="utf-8").strip()}
            inventory, samples, profile = pilot_assets(args.data, args.model, config, bool(args.complete_bounded_six))
            numeric_bounds = None
            completion = None
            if bounded_mode and profile is not None:
                train = inventory["annotation_assets"]["selected"]["splits"]["train"]["path"]
                numeric_bounds = train_numeric_bounds(train)
                prompts["C2-Bounded"] = prompts["C2"]
                if not inventory["errors"]:
                    from xgrammar import Grammar
                    Grammar.from_ebnf(bounded_grammar(numeric_bounds["inclusive_max"]))
                write_report(output / "numeric_bounds.json", numeric_bounds)
                if args.complete_bounded_six:
                    sources = {"pilot": args.reuse_c2_run, "bounded": args.complete_bounded_six}
                    if args.reuse_c_six_run:
                        sources["c_six"] = args.reuse_c_six_run
                    try:
                        completion = {kind: read_completion_archive(path, kind, config, prompts, PILOT, numeric_bounds)
                                      for kind, path in sources.items()}
                        _, plan = completion_plan(config["cohort"], completion, PILOT)
                        inventory["completion_plan"] = [{"arm": arm, "dish_id": dish} for arm, dish in plan]
                        inventory["completion_archives"] = {kind: archive["receipt"]
                                                            for kind, archive in completion.items()}
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        inventory["errors"].append(f"completion archives: {exc}")
            write_report(output / "preflight.json", inventory)
            status["errors"] = inventory["errors"]
            if not inventory["errors"]:
                status["status"] = "PREFLIGHT_READY"
                if args.run:
                    status["status"] = "FAILED"
                    status["status"] = run_pilot(output, inventory, samples, profile, prompts, config,
                                                 numeric_bounds, args.reuse_c2_run, completion)
    except Exception as exc:
        status["errors"].append(f"{type(exc).__name__}: {exc}")
    write_report(output / "status.json", status)
    print(json_record(status))
    return 2 if status["status"] in ("BLOCKED", "FAILED", "PILOT_NOT_COMPARABLE", "HOLD_BOUNDED_SIX") else 0


if __name__ == "__main__":
    raise SystemExit(main())
