"""可选离线修复。保留原始文本，逐项记录明确的语义转换。"""
from decimal import Decimal, InvalidOperation
import json
import math
import re

from .schema import NUMERIC_FIELDS, parse_output, validate_record


TOP_ALIASES = {
    "total_weight_grams": ("total_weight_g", True),
    "total_weight": ("total_weight_g", False),
    "total_calories": ("total_calories_kcal", False),
    "protein_grams": ("protein_g", True), "protein": ("protein_g", False),
    "fat_grams": ("fat_g", True), "fat": ("fat_g", False),
    "carbohydrate_grams": ("carbohydrate_g", True), "carbohydrate": ("carbohydrate_g", False),
}
ITEM_ALIASES = {"ingredient_name": ("name", True), "weight_grams": ("weight_g", True),
                "weight": ("weight_g", False)}
GRAM_UNITS = {"g": 1, "gram": 1, "grams": 1, "kg": 1000, "mg": Decimal("0.001")}
KCAL_UNITS = {"kcal": 1, "kilocalorie": 1, "kilocalories": 1}
QUANTITY = re.compile(r"\s*([0-9]+(?:\.[0-9]+)?)\s*([a-z]+)\s*", re.IGNORECASE | re.ASCII)


def numeric_with_unit(value, field):
    if not isinstance(value, str):
        return None
    match = QUANTITY.fullmatch(value)
    if not match:
        return None
    factors = KCAL_UNITS if field.endswith("_kcal") else GRAM_UNITS
    factor = factors.get(match[2].lower())
    if factor is None:
        return None
    try:
        amount = float(Decimal(match[1]) * factor)
    except (InvalidOperation, OverflowError):
        return None
    if not math.isfinite(amount) or (amount == 0 and Decimal(match[1]) != 0):
        return None
    return amount


def repair_output(raw):
    report = {"raw_text": raw, "repaired_text": None, "valid_after": False,
              "changes": [], "skipped": [], "schema_errors_after": []}
    try:
        value = parse_output(raw)
    except (ValueError, TypeError) as exc:
        report["parse_error"] = str(exc)
        return report

    def convert_fields(record, path, aliases, numeric_fields):
        present = {}
        for key in record:
            if key in aliases:
                present.setdefault(aliases[key][0], []).append(key)
        for destination, sources in present.items():
            if destination in record or len(sources) != 1:
                report["skipped"].append({"path": path, "sources": sources, "reason": "alias collision"})
                continue
            source = sources[0]
            original = record[source]
            amount = numeric_with_unit(original, destination) if destination in numeric_fields else None
            if not aliases[source][1] and amount is None:
                report["skipped"].append({"path": path + [source], "reason": "unit is not explicit"})
                continue
            record[destination] = record.pop(source)
            report["changes"].append({"op": "rename", "from": path + [source], "to": path + [destination]})
        for field in numeric_fields:
            if field in record and (amount := numeric_with_unit(record[field], field)) is not None:
                report["changes"].append({"op": "convert_unit_string", "path": path + [field],
                                          "before": record[field], "after": amount})
                record[field] = amount

    if isinstance(value, dict):
        convert_fields(value, [], TOP_ALIASES, NUMERIC_FIELDS)
        if isinstance(value.get("items"), list):
            for index, item in enumerate(value["items"]):
                if isinstance(item, dict):
                    convert_fields(item, ["items", index], ITEM_ALIASES, ("weight_g",))
    errors = validate_record(value)
    report["schema_errors_after"] = errors
    report["valid_after"] = not errors
    # 解析成无穷大的原文等仍由原始记录保留，避免写出非法 JSON。
    if report["changes"]:
        try:
            report["repaired_text"] = json.dumps(value, ensure_ascii=False, allow_nan=False)
        except ValueError:
            pass
    else:
        report["repaired_text"] = raw
    return report
