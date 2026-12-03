"""语义诊断：只观察结构合法的原始预测，不改写预测或评分。"""
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from math import ceil
import json
from pathlib import Path
from zipfile import ZipFile

from evaluation.diet_metrics import normalize_name
from .schema import validated_output
from .v1_data import ANNOTATIONS_SHA256, V1_SPLIT_SHA256


def distribution(values):
    return {"count": len(values), "p99_g": sorted(values)[ceil(len(values) * .99) - 1]}


def build_v1_profile(source):
    """从原始 ZIP 或逐字节相同的 train.jsonl 构建词表和重量分位数。"""
    source = Path(source)
    if source.suffix == ".zip":
        if sha256(source.read_bytes()).hexdigest() != ANNOTATIONS_SHA256:
            raise ValueError("expected original v1 annotation ZIP")
        with ZipFile(source) as archive:
            raw = archive.read("annotations/train.jsonl")
    else:
        raw = source.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != V1_SPLIT_SHA256["train"]:
        raise ValueError("semantic profile requires unchanged original v1 train.jsonl")
    totals, all_items = [], []
    by_name = defaultdict(list)
    for line in raw.splitlines():
        record = json.loads(line, parse_float=Decimal, parse_int=Decimal)["target"]
        totals.append(record["total_weight_g"])
        for item in record["items"]:
            weight = item["weight_g"]
            by_name[normalize_name(item["name"])].append(weight)
            all_items.append(weight)
    return {"train_sha256": digest, "rows": len(totals),
            "plate": distribution(totals), "item": distribution(all_items),
            "ingredients": {key: distribution(values) for key, values in sorted(by_name.items())}}


def inspect_prediction(raw_text, profile):
    """返回异常和建议，重复项也按原样参与重量相加。"""
    try:
        validated_output(raw_text)
    except (TypeError, ValueError) as exc:
        return {"status": "INVALID_SCHEMA", "severity": None, "issues": [], "suggestions": [],
                "schema_error": str(exc)}
    record = json.loads(raw_text, parse_float=Decimal, parse_int=Decimal)
    issues = []
    suggestions = []

    def issue(code, severity, path, evidence, advice):
        issues.append({"code": code, "severity": severity, "path": path, "evidence": evidence})
        if advice not in suggestions:
            suggestions.append(advice)

    def check_weight(weight, population, path, reference):
        p99 = population["p99_g"]
        if weight > p99:
            issue("weight_above_train_p99", "high" if weight > p99 * Decimal("1.5") else "warning", path,
                  {"weight_g": weight, "p99_g": p99, "n": population["count"], "reference": reference},
                  "Review the portion estimate against the image and the cited train distribution.")

    names = Counter(normalize_name(item["name"]) for item in record["items"])
    for name, count in names.items():
        if count > 1:
            issue("duplicate_ingredient", "warning", ["items"], {"name": name, "count": count},
                  "Review whether repeated entries refer to the same observed ingredient.")
        if name not in profile["ingredients"]:
            issue("out_of_train_vocabulary", "warning", ["items"], {"name": name},
                  "Check visual evidence and possible name variants; keep original names for official scoring.")
    for i, item in enumerate(record["items"]):
        name = normalize_name(item["name"])
        observed = profile["ingredients"].get(name)
        enough = observed is not None and observed["count"] >= 20
        check_weight(item["weight_g"], observed if enough else profile["item"],
                     ["items", i, "weight_g"], name if enough else "all train items")

    total = record["total_weight_g"]
    check_weight(total, profile["plate"], ["total_weight_g"], "all train plates")
    sum_items = sum((item["weight_g"] for item in record["items"]), Decimal(0))
    tolerance = max(Decimal(2), total * Decimal(".05"))
    delta = sum_items - total
    if abs(delta) > tolerance:
        issue("plate_item_mass_mismatch", "high" if abs(delta) > max(10, total * Decimal(".25")) else "warning",
              ["total_weight_g"], {"item_sum_g": sum_items, "plate_g": total, "delta_g": delta,
                                  "tolerance_g": tolerance},
              "Review item portions and plate weight together. Do not substitute the item sum blindly.")

    macro = sum(record[key] for key in ("protein_g", "fat_g", "carbohydrate_g"))
    calories = record["total_calories_kcal"]
    if macro > total + max(1, total * Decimal(".02")):
        issue("macro_mass_exceeds_plate", "high", [], {"macro_sum_g": macro, "plate_g": total},
              "Review the macro estimates and the plate weight for a physical mass contradiction.")
    if calories > max(5, total * Decimal("9.45")):
        issue("unusually_high_energy_density", "warning", ["total_calories_kcal"],
              {"calories_kcal": calories, "plate_g": total, "heuristic_kcal_per_g": Decimal("9.45")},
              "Check the calorie estimate and its kcal unit; density is an advisory food heuristic.")
    severity = "high" if any(row["severity"] == "high" for row in issues) else "warning" if issues else "none"
    return {"status": "CHECKED", "severity": severity, "issues": issues, "suggestions": suggestions,
            "mass": {"item_sum_g": sum_items, "plate_g": total, "signed_gap_g": delta,
                     "absolute_gap_g": abs(delta), "tolerance_g": tolerance,
                     "consistent": abs(delta) <= tolerance}}


def inspect_with_bounds(raw_text, profile, caps):
    """为对照增加可能近义重复和实验上限告警，沿用现有质量检查。"""
    report = inspect_prediction(raw_text, profile)
    if report["status"] != "CHECKED":
        return report
    record = json.loads(raw_text, parse_float=Decimal, parse_int=Decimal)
    preparation = {"scrambled", "boiled", "fried", "poached", "steamed", "roasted",
                   "sliced", "diced", "chopped", "raw", "cooked", "baked"}
    variants = defaultdict(set)
    for item in record["items"]:
        name = normalize_name(item["name"])
        words = name.split()
        while len(words) > 1 and words[0] in preparation:
            words.pop(0)
        base = " ".join(words)
        variants["egg" if base == "eggs" else base].add(name)
    for names in variants.values():
        if len(names) > 1:
            report["issues"].append({"code": "possible_near_duplicate", "severity": "warning",
                                     "path": ["items"], "evidence": {"distinct_names": sorted(names)}})
            advice = "Review near-duplicate entries in the image; retain the generated names and both weights."
            if advice not in report["suggestions"]:
                report["suggestions"].append(advice)

    fields = [([key], record[key]) for key in caps if key != "weight_g"]
    fields += [(["items", i, "weight_g"], item["weight_g"]) for i, item in enumerate(record["items"])]
    for path, quantity in fields:
        cap = caps[path[-1]]
        if quantity > cap:
            report["issues"].append({"code": "above_experiment_bound", "severity": "high", "path": path,
                                     "evidence": {"value": quantity, "inclusive_max": cap}})
            advice = "Audit the unusually large generated amount; no clipping or replacement was applied."
            if advice not in report["suggestions"]:
                report["suggestions"].append(advice)
    if report["issues"]:
        report["severity"] = "high" if any(issue["severity"] == "high" for issue in report["issues"]) else "warning"
    return report
