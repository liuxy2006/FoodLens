"""离线逐条归类已保存的 Kaggle samples.jsonl，不修改原文件。"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from task2_diet_record.generation_trace import echo_observation
from task2_diet_record.schema import SCHEMA, parse_output, validate_record
from task2_diet_record.schema_repair import ITEM_ALIASES, TOP_ALIASES
from scripts.run_member_c_prompt_ab import load_experiment, write_json


def repeated_span(tokens):
    if not tokens:
        return None
    for width in range(8, min(len(tokens) // 3, 64) + 1):
        for start in range(len(tokens) - 3 * width + 1):
            if tokens[start:start + width] * 3 == tokens[start:start + 3 * width]:
                return {"start_token": start, "period_tokens": width, "repetitions_at_least": 3}
    return None


def classify(record, prompt):
    from jsonschema import Draft202012Validator

    tags = set()
    raw = record.get("raw_text")
    generation = record.get("generation") or {}
    if generation.get("reached_token_limit") and generation.get("ended_with_eos") is False:
        tags.add("token_limit_without_eos")
    tokens = record.get("new_token_ids")
    repeated = repeated_span(tokens)
    echo = echo_observation(raw, prompt) if isinstance(raw, str) else None
    if repeated or (echo and echo["echo_flag"]):
        tags.add("repetition_or_irrelevant_content")
    try:
        parsed = parse_output(raw)
    except (ValueError, TypeError) as exc:
        if isinstance(raw, str):
            tags.add("non_json_under_project_parser")
            try:
                text = raw.lstrip()
                _, end = json.JSONDecoder().raw_decode(text)
                if text[end:].strip():
                    tags.add("repetition_or_irrelevant_content")
            except ValueError:
                pass
        else:
            tags.add("raw_output_unavailable")
        return {"failure_tags": sorted(tags), "json_parsed": False, "schema_valid": False,
                "parse_error": str(exc), "echo": echo, "repeated_span": repeated}

    if not isinstance(parsed, dict):
        tags.add("root_type")
    for error in Draft202012Validator(SCHEMA).iter_errors(parsed):
        path = list(error.path)
        if error.validator == "required":
            tags.add("missing_required")
        elif error.validator == "additionalProperties":
            tags.add("extra_field")
            required = set(error.schema.get("required", [])) - set(error.instance)
            aliases = ({**TOP_ALIASES, "ingredients": ("items", False), "calories": ("total_calories_kcal", False)}
                       if not path else {**ITEM_ALIASES, "ingredient": ("name", False)})
            if any(name in error.instance and destination in required
                   for name, (destination, _) in aliases.items()):
                tags.add("field_name")
        elif error.validator in ("type", "minimum"):
            if error.schema.get("type") == "number":
                tags.add("numeric_type" if error.validator == "type" else "numeric_out_of_range")
            if path and (isinstance(error.instance, (dict, list)) or path[0] == "items"
                         and error.schema.get("type") in ("array", "object")):
                tags.add("nested_structure")
    errors = validate_record(parsed)
    if any("non-finite number" in error for error in errors):
        tags.add("numeric_out_of_range")
    return {"failure_tags": sorted(tags), "json_parsed": True, "schema_valid": not errors,
            "schema_errors": errors, "echo": echo, "repeated_span": repeated}


def audit_saved_run(path, config):
    payload = path.read_bytes()
    expected = {(arm, split, dish_id) for arm in config["prompts"]
                for split, ids in config["cohort"].items() for dish_id in ids}
    seen = set()
    rows = []
    for line in payload.splitlines():
        record = json.loads(line)
        key = (record["arm"], record["split"], record["dish_id"])
        if key not in expected or key in seen:
            raise ValueError(f"unexpected or duplicate historical row: {key}")
        seen.add(key)
        prompt = config["prompts"][record["arm"]]
        recorded_hash = (record.get("trace") or {}).get("prompt_sha256")
        if (recorded_hash != prompt["sha256"] or record.get("ground_truth_version") !=
                config["ground_truth"]["schema_version"] or record.get("image_sha256") !=
                config["fixed_image_sha256"][record["dish_id"]]):
            raise ValueError(f"historical Prompt, image or v1 fingerprint differs: {key}")
        rows.append({"arm": key[0], "split": key[1], "dish_id": key[2],
                     "raw_text": record.get("raw_text"), "new_token_ids": record.get("new_token_ids"),
                     "generation": record.get("generation"), **classify(record, prompt["text"])})
    preflight_path = path.parent / "preflight.json"
    runtime_versions = None
    if preflight_path.is_file():
        runtime_versions = json.loads(preflight_path.read_text(encoding="utf-8")).get("versions")
    arm_rows = {arm: [row for row in rows if row["arm"] == arm] for arm in config["prompts"]}
    return {"status": "COMPLETE" if seen == expected and all(isinstance(r["raw_text"], str) for r in rows) else "INCOMPLETE",
            "source": str(path), "source_sha256": sha256(payload).hexdigest(),
            "historical_runtime_versions": runtime_versions, "missing_rows": sorted(expected - seen), "rows": rows,
            "counts_by_arm": {arm: {"rows": len(group), "json_parsed": sum(row["json_parsed"] for row in group),
                                    "schema_valid": sum(row["schema_valid"] for row in group),
                                    "failure_tags": dict(Counter(tag for row in group for tag in row["failure_tags"]))}
                              for arm, group in arm_rows.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = audit_saved_run(args.samples, load_experiment())
    write_json(args.output, report)
    print(report["status"])
    return 0 if report["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
