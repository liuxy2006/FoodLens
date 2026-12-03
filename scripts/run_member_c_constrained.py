"""固定 Prompt C 的零样本 JSON 约束对照，无训练。"""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
from uuid import uuid4

from scripts import run_member_c_prompt_ab as ab
from scripts.audit_member_c_schema import audit_saved_run, classify
from task2_diet_record.checkpoint import file_sha256
from task2_diet_record.constrained_json import ConstrainedGenerate, XGrammarBackend, check_matcher, schema_grammar
from task2_diet_record.schema import SCHEMA, parse_output
from task2_diet_record.schema_repair import repair_output


def aggregate(records, targets):
    if not records or any(row.get("runtime_error") for row in records):
        return {"status": "INCOMPLETE", "samples": len(records),
                "runtime_errors": sum(bool(row.get("runtime_error")) for row in records)}
    result = ab.summarize(records, targets)
    result["raw_schema_valid_rate"] = result.pop("schema_valid_rate")
    result["token_limit_rate"] = sum(bool(row["generation"]["reached_token_limit"]) for row in records) / len(records)
    result["token_limit_without_eos_rate"] = sum(
        bool(row["generation"]["reached_token_limit"] and not row["generation"]["ended_with_eos"])
        for row in records) / len(records)
    result["eos_rate"] = sum(bool(row["generation"]["ended_with_eos"]) for row in records) / len(records)
    return result


def passes_gate(records, matched_pairs, expected_count):
    return (len(records) == len(matched_pairs) == expected_count and all(matched_pairs)
            and all(row.get("json_parsed") and row.get("schema_valid") and row.get("grammar_eos_valid")
                    and row.get("generation", {}).get("ended_with_eos") for row in records))


def stage_one(records, matched_pairs):
    return passes_gate(records, matched_pairs, 6)


def pilot_first(samples, config):
    """先跑固定队列的首张 train 与首张 val，随后保持其余样本顺序。"""
    ids = [config["cohort"][split][0] for split in ("train", "val")]
    lookup = {sample["dish_id"]: sample for sample in samples}
    return [lookup[dish_id] for dish_id in ids] + [sample for sample in samples if sample["dish_id"] not in ids]


def json_line(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


def run_experiment(output, inventory, samples, config, enable_repair):
    weights = Path(inventory["weights"][0])
    assets = {weights, *(weights.parent.glob("*.json")), *(Path(p) for p in inventory["processor_files"])}
    fingerprints = {str(path): file_sha256(path) for path in sorted(assets) if path.is_file()}
    if fingerprints[str(weights)] != ab.MODEL_SHA256:
        raise ValueError("base weights changed after preflight")
    model, processor = ab.load_backbone(inventory["model_path"], device="cuda", allow_download=False,
                                       processor_path=inventory["processor_path"])
    backend = XGrammarBackend(model, processor.tokenizer)
    check_matcher(backend)
    constrained = ConstrainedGenerate(model, backend)
    samples = pilot_first(samples, config)
    ab.write_json(output / "runtime.json", {
        "checks": "actual model generate signature and tokenizer positive/negative probes passed",
        "model_class": type(model).__name__, "processor_class": type(processor).__name__,
        "versions": inventory["versions"], "model_assets_sha256": fingerprints,
        "prompt": config["prompts"]["C"], "ground_truth": config["ground_truth"],
        "strict_schema": SCHEMA, "generation_grammar": backend.grammar,
        "generation_settings": config["generation"], "effective_eos_ids": backend.stop_ids,
        "plain_model_generation_config": model.generation_config.to_dict(),
        "constrained_model_generation_config": constrained.generation_config.to_dict(),
        "constrained_stop_overrides_previous_values": constrained.termination_overrides,
        "on_complete_object": "allow only model EOS tokens",
        "vocab_size": backend.vocab_size,
        "pilot_dish_ids": [sample["dish_id"] for sample in samples[:2]],
    })
    trace = ab.ProcessorInputTrace(processor, model.config.image_token_id)
    prompt = config["prompts"]["C"]["text"]
    predictors = {arm: ab.TransformersDietModel(candidate, trace, prompt=prompt,
                                               max_new_tokens=config["generation"]["max_new_tokens"])
                  for arm, candidate in (("C_constrained", constrained), ("C_plain", model))}
    results = {arm: [] for arm in predictors}
    matched_pairs = []
    pilot_passed = False
    with (output / "samples.jsonl").open("x", encoding="utf-8") as stream:
        for sample in samples:
            if file_sha256(sample["image_path"]) != sample["image_sha256"]:
                raise ValueError(f"image changed after preflight: {sample['dish_id']}")
            pair = {}
            for arm, predictor in predictors.items():
                constrained.last_mask_audit = None
                row = ab.observe(predictor, trace, sample, arm)
                row["ground_truth_version"] = config["ground_truth"]["schema_version"]
                if arm == "C_constrained":
                    row["logits_mask_audit"] = constrained.last_mask_audit
                # 先落盘原始生成，任何后续诊断异常都不能使结果丢失。
                json_line(stream, row)
                row["failure_audit"] = classify(row, prompt)
                if arm == "C_constrained":
                    suffix = row.get("new_token_ids") or []
                    audit = row["logits_mask_audit"] or {}
                    row["grammar_eos_valid"] = (audit.get("calls") == len(suffix)
                                                  and audit.get("eos_only_calls") == 1
                                                  and backend.validate_tokens(suffix))
                results[arm].append(row)
                pair[arm] = row
            a, b = pair["C_plain"], pair["C_constrained"]
            matched_pairs.append(
                not any(row.get("runtime_error") for row in pair.values())
                and ab.paired_inputs_match(a, b)
                and a["trace"]["input_token_ids"] == b["trace"]["input_token_ids"]
                and a["trace"]["input_tokens"] == inventory["processor_token_lengths"]["by_dish_id"][sample["dish_id"]]["C"])
            if len(matched_pairs) == 2:
                pilot_passed = passes_gate(results["C_constrained"], matched_pairs, 2)
                ab.write_json(output / "pilot_summary.json", {
                    "passed": pilot_passed,
                    "pairs": [{"dish_id": row["dish_id"], "same_inputs": match,
                               "json_parsed": row.get("json_parsed"), "raw_schema_valid": row.get("schema_valid"),
                               "ended_with_eos": row.get("generation", {}).get("ended_with_eos"),
                               "grammar_eos_valid": row["grammar_eos_valid"],
                               "logits_mask_audit": row["logits_mask_audit"]}
                              for row, match in zip(results["C_constrained"], matched_pairs)],
                })
                if not pilot_passed:
                    break
    targets = [sample["target"] for sample in samples]
    passed = stage_one(results["C_constrained"], matched_pairs)
    valid_records = [row for row in results["C_constrained"] if row["schema_valid"]]
    distinct_sets = {
        tuple(sorted({item["name"].casefold().strip() for item in parse_output(row["raw_text"])["items"]}))
        for row in valid_records
    }
    summary = {"ground_truth": config["ground_truth"], "stage_one_passed": passed,
               "pilot": {"passed": pilot_passed, "dish_ids": [sample["dish_id"] for sample in samples[:2]],
                         "expanded": len(matched_pairs) > 2},
               "stage_two": {"distinct_constrained_valid_ingredient_sets": len(distinct_sets),
                             "distinct_constrained_valid_token_sequences": len(
                                 {tuple(row["new_token_ids"]) for row in valid_records}),
                             "constrained_valid_records": len(valid_records),
                             "semantic_judgment": "not inferred from grammar or distinct output alone"},
               "pairs": [{"dish_id": sample["dish_id"], "matched_generation_inputs": matches,
                          "constrained_grammar_eos_valid": row["grammar_eos_valid"]}
                         for sample, matches, row in zip(samples, matched_pairs, results["C_constrained"])],
               "raw": {arm: aggregate(records, targets[:len(records)]) for arm, records in results.items()}}
    ab.write_json(output / "failure_audit.json", {arm: [
        {"dish_id": row["dish_id"], **row["failure_audit"]} for row in records]
        for arm, records in results.items()})
    ab.write_json(output / "summary.json", summary)
    if enable_repair:
        repaired = {}
        with (output / "repairs.jsonl").open("x", encoding="utf-8") as stream:
            for arm, records in results.items():
                adjusted = []
                for row in records:
                    result = repair_output(row["raw_text"])
                    json_line(stream, {"arm": arm, "dish_id": row["dish_id"], **result})
                    adjusted.append({**row, "raw_text": result["repaired_text"] or row["raw_text"]})
                metrics = aggregate(adjusted, targets[:len(adjusted)])
                if "raw_schema_valid_rate" in metrics:
                    metrics["schema_valid_rate_after_optional_repair"] = metrics.pop("raw_schema_valid_rate")
                repaired[arm] = metrics
        ab.write_json(output / "repair_summary.json", {"metrics": repaired, "ground_truth": config["ground_truth"],
                     "echo_and_stop_rates": "original generation metadata; repair does not change generation"})
    return "COMPLETE" if passed else "STAGE_ONE_FAILED" if pilot_passed else "TWO_IMAGE_GATE_FAILED"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--historical-samples", type=Path)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--repair", action="store_true")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    output = args.output_root / f"{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    status = {"status": "BLOCKED", "output": str(output), "errors": []}
    try:
        config = ab.load_experiment()
        if args.historical_samples:
            try:
                historical = audit_saved_run(args.historical_samples, config)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                historical = {"status": "BLOCKED", "error": str(exc), "source": str(args.historical_samples)}
        else:
            historical = {"status": "BLOCKED", "reason": "historical samples.jsonl not supplied"}
        ab.write_json(output / "historical_audit.json", historical)
        inventory, samples = ab.preflight(args.model.resolve(), None, args.data.resolve(), config)
        try:
            inventory["versions"]["xgrammar"] = version("xgrammar")
            # 编译文法语法的检查不需要加载模型。
            from xgrammar import Grammar
            Grammar.from_ebnf(schema_grammar())
        except Exception as exc:
            inventory["errors"].append(f"local XGrammar preflight: {type(exc).__name__}: {exc}")
            inventory["status"] = "BLOCKED"
        ab.write_json(output / "preflight.json", inventory)
        status.update(status=inventory["status"], errors=inventory["errors"],
                      historical_audit_status=historical["status"])
        if args.run and not inventory["errors"]:
            status["status"] = "FAILED"
            status["status"] = run_experiment(output, inventory, samples, config, args.repair)
    except Exception as exc:
        status["errors"].append(f"{type(exc).__name__}: {exc}")
    ab.write_json(output / "status.json", status)
    print(json.dumps(status, ensure_ascii=False))
    return 0 if status["status"] in ("PREFLIGHT_READY", "COMPLETE") else 2


if __name__ == "__main__":
    raise SystemExit(main())
