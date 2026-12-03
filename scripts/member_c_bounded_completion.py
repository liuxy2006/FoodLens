"""只读加载六图续跑的归档，确保每个生成槽位有明确来源。"""
import json

from task2_diet_record.checkpoint import file_sha256
from task2_diet_record.generation_trace import prompt_hash
from task2_diet_record.numeric_bounds import bounded_grammar
from task2_diet_record.schema import validated_output


BOUNDED = "C2-Bounded"


def read_completion_archive(directory, kind, config, prompts, pilot, numeric_bounds):
    """核对已保存结果；不调用模型，也不把缺失记录变成生成任务。"""
    paths = {name: directory / name for name in ("samples.jsonl", "runtime.json", "summary.json")}
    runtime = json.loads(paths["runtime.json"].read_text(encoding="utf-8"))
    summary = json.loads(paths["summary.json"].read_text(encoding="utf-8"))
    split_by_id = {dish_id: split for split, ids in config["cohort"].items() for dish_id in ids}
    expected_arms, expected_ids = {
        "pilot": (("C", "C2"), pilot),
        "bounded": ((BOUNDED,), pilot),
        "c_six": (("C",), split_by_id),
    }[kind]
    expected = {(arm, dish_id) for arm in expected_arms for dish_id in expected_ids}
    if kind == "c_six":
        if runtime["ground_truth"] != config["ground_truth"] or not summary.get("stage_one_passed"):
            raise ValueError("saved C six-image run did not pass the original v1 gate")
        # 早期 C 归档使用不同字段名，并记录额外的依赖版本。
        runtime = {**runtime, "adapter": None, "generation": runtime["generation_settings"],
                   "asset_sha256": runtime["model_assets_sha256"], "eos_ids": runtime["effective_eos_ids"],
                   "grammar": runtime["generation_grammar"]}
    elif runtime["profile_train_sha256"] != config["ground_truth"]["split_sha256"]["train"]:
        raise ValueError(f"saved {kind} v1 train fingerprint differs")
    if kind == "bounded":
        bounds = runtime["numeric_bounds"]
        if (summary["decision"] != "BOUNDED_PILOT_RECORDED"
                or bounds["train_sha256"] != numeric_bounds["train_sha256"]
                or bounds["inclusive_max"] != numeric_bounds["inclusive_max"]
                or runtime["bounded_grammar"] != bounded_grammar(numeric_bounds["inclusive_max"])):
            raise ValueError("saved bounded pilot, caps or grammar did not match")
        path = directory / "numeric_bounds.json"
        recorded = json.loads(path.read_text(encoding="utf-8"))
        if any(recorded[key] != bounds[key] for key in ("train_sha256", "inclusive_max")):
            raise ValueError("saved numeric_bounds.json differs from runtime metadata")
        paths[path.name] = path

    pairs = {row["dish_id"]: row for row in summary["pairs"]}
    if len(pairs) != len(summary["pairs"]) or pairs.keys() != set(expected_ids):
        raise ValueError(f"saved {kind} pair IDs differ from the expected cohort")
    for dish_id in expected_ids:
        field = "matched_generation_inputs" if kind == "c_six" else "matched_inputs_and_decode"
        if not pairs.get(dish_id, {}).get(field):
            raise ValueError(f"saved {kind} paired input evidence is missing: {dish_id}")
    records = {}
    for line in paths["samples.jsonl"].read_bytes().splitlines():
        row = json.loads(line)
        if kind == "c_six":
            if row["arm"] != "C_constrained":
                continue
            row["arm"] = "C"
        elif kind == "bounded" and row["arm"] != BOUNDED:
            continue
        arm, dish_id = row["arm"], row["dish_id"]
        key = (arm, dish_id)
        if (key not in expected or key in records or row["split"] != split_by_id[dish_id]
                or row["image_sha256"] != config["fixed_image_sha256"][dish_id]
                or row["trace"]["prompt_sha256"] != prompt_hash(prompts[arm])
                or not row["json_parsed"] or not row["schema_valid"]
                or not row["generation"]["ended_with_eos"]):
            raise ValueError(f"unexpected or invalid saved {kind} record: {key}")
        if kind == "bounded" and (row["generation_origin"] != "new_generation" or not row["grammar_eos_valid"]):
            raise ValueError(f"saved bounded row lacks original generation evidence: {key}")
        validated_output(row["raw_text"])
        records[key] = row
    if records.keys() != expected:
        raise ValueError(f"saved {kind} rows missing: {sorted(expected - records.keys())}")
    return {"runtime": runtime, "records": records,
            "receipt": {"directory": str(directory),
                        "files_sha256": {name: file_sha256(path) for name, path in paths.items()}}}


def completion_plan(cohort, archives, pilot):
    """生成计划只列出四个未运行的有界槽位。"""
    reused = dict(archives["pilot"]["records"])
    reused.update(archives["bounded"]["records"])
    if "c_six" in archives:
        for key, row in archives["c_six"]["records"].items():
            if key in reused:
                first = reused[key]
                if first["raw_text"] != row["raw_text"] or first["new_token_ids"] != row["new_token_ids"]:
                    raise ValueError(f"C archives disagree for {key[1]}")
            else:
                reused[key] = row
    ids = [dish_id for split in ("train", "val") for dish_id in cohort[split]]
    if (len(ids) != 6 or len(set(ids)) != 6
            or {dish for arm, dish in reused if arm == BOUNDED} != set(pilot)):
        raise ValueError("completion requires the fixed six images and exactly the two saved bounded records")
    return reused, [(BOUNDED, dish_id) for dish_id in ids if dish_id not in pilot]
