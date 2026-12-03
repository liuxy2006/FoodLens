"""固定 v1 train 导出的可审计实验边界和有界数字文法。"""
from decimal import Decimal, ROUND_CEILING
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile

from .constrained_json import JsonLogitsMask, schema_grammar
from .schema import NUMERIC_FIELDS, validated_output
from .v1_data import ANNOTATIONS_SHA256, V1_SPLIT_SHA256


BOUND_FIELDS = ("weight_g", *NUMERIC_FIELDS)
QUANTILES = {"p50": Decimal(".5"), "p95": Decimal(".95"), "p99": Decimal(".99"), "p99_9": Decimal(".999")}


def train_numeric_bounds(source):
    """最近秩分位数；上限为 train 最大值的 125% 向上取整。"""
    path = Path(source)
    if path.suffix == ".zip":
        if sha256(path.read_bytes()).hexdigest() != ANNOTATIONS_SHA256:
            raise ValueError("expected original v1 annotation ZIP")
        with ZipFile(path) as archive:
            payload = archive.read("annotations/train.jsonl")
    else:
        payload = path.read_bytes()
    digest = sha256(payload).hexdigest()
    if digest != V1_SPLIT_SHA256["train"]:
        raise ValueError("numeric bounds require unchanged v1 train labels")
    values = {field: [] for field in BOUND_FIELDS}
    for line in payload.splitlines():
        target = json.loads(line, parse_float=Decimal, parse_int=Decimal)["target"]
        values["weight_g"].extend(item["weight_g"] for item in target["items"])
        for field in NUMERIC_FIELDS:
            values[field].append(target[field])
    stats = {}
    caps = {}
    for field, series in values.items():
        series.sort()
        quantiles = {name: series[int((p * len(series)).to_integral_value(rounding=ROUND_CEILING)) - 1]
                     for name, p in QUANTILES.items()}
        quantum = 500 if field in ("weight_g", "total_weight_g", "total_calories_kcal") else 50
        cap = (series[-1] * Decimal("1.25") / quantum).to_integral_value(rounding=ROUND_CEILING) * quantum
        stats[field] = {"n": len(series), **quantiles, "max": series[-1]}
        caps[field] = int(cap)
    return {"train_sha256": digest, "statistics": stats, "inclusive_max": caps}


def integer_ranges_below(limit):
    """用位数和固定前缀描述 0 <= integer < limit，不枚举所有整数。"""
    if type(limit) is not int or limit < 1:
        raise ValueError("numeric cap must be a positive integer")
    digits = str(limit)
    yield ("0", None, 0)
    for length in range(1, len(digits)):
        yield ("", (1, 9), length - 1)
    for index, digit in enumerate(digits):
        first = 1 if index == 0 else 0
        if int(digit) > first:
            yield (digits[:index], (first, int(digit) - 1), len(digits) - index - 1)


def bounded_number_rule(limit):
    branches = []
    for prefix, span, trailing in integer_ranges_below(limit):
        parts = [json.dumps(prefix)] if prefix else []
        if span is not None:
            parts.append(f"[{span[0]}-{span[1]}]" if span[0] != span[1] else f"[{span[0]}]")
        if trailing:
            parts.append(f"[0-9]{{{trailing}}}")
        branches.append(" ".join(parts))
    return f'({" | ".join(branches)}) ("." [0-9]{{1,12}})? | "{limit}" ("." [0]{{1,12}})?'


def bounded_grammar(caps):
    if set(caps) != set(BOUND_FIELDS):
        raise ValueError("expected numeric bounds for all six generation fields")
    refs = {field: f"bounded_{field}" for field in BOUND_FIELDS}
    return "\n".join([schema_grammar(numeric_rules=refs),
                      *(f"{refs[field]} ::= {bounded_number_rule(caps[field])}" for field in BOUND_FIELDS)])


def numeric_literals(raw_text):
    """在浮点重序列化之前区分指数写法和直接生成的重复数字。"""
    validated_output(raw_text)
    record = json.loads(raw_text, parse_int=str, parse_float=str)
    entries = [([field], record[field]) for field in NUMERIC_FIELDS]
    entries += [(["items", i, "weight_g"], item["weight_g"]) for i, item in enumerate(record["items"])]
    return [{"path": path, "literal": literal, "scientific_notation": "e" in literal.lower(),
             "longest_repeated_digit_run": max((len(match[0]) for match in re.finditer(r"([0-9])\1*", literal)),
                                               default=0)}
            for path, literal in entries]


def check_boundaries(backend, caps):
    """实机编译后验证上下文中的等号、最小越界小数和异常长整数。"""
    for field in BOUND_FIELDS:
        # 用字符串占位后直接生成指定的十进制词素，避免 Python 转成指数。
        keys = {key: 0 for key in NUMERIC_FIELDS}
        plate = {"items": [{"name": "rice", "weight_g": 0}], **keys}
        owner = plate["items"][0] if field == "weight_g" else plate
        owner[field] = "@value@"
        example = json.dumps(plate, separators=(",", ":"))
        cap = caps[field]
        for raw, expected in ((str(cap), True), (f"{cap}.0", True), (f"{cap}.000000000001", False),
                              (str(cap + 1), False), ("100000000000000000.0", False), ("1e17", False)):
            matcher = backend.matcher()
            accepted = matcher.accept_string(example.replace('"@value@"', raw)) and matcher.is_completed()
            if accepted != expected:
                raise ValueError(f"bounded runtime matcher failed {field} probe for literal {raw}")


class ObservedBoundedMask(JsonLogitsMask):
    """同一生成前缀上，比较旧文法的 greedy 首选与有界文法。"""

    def __init__(self, backend, input_width, reference_backend):
        super().__init__(backend, input_width)
        self.reference = JsonLogitsMask(reference_backend, input_width)
        self.boundary_hits = []

    def __call__(self, input_ids, scores):
        import torch

        reference = self.reference(input_ids, scores.clone())
        result = super().__call__(input_ids, scores)
        preferred = int(reference[0].argmax().item())
        if not torch.isfinite(result[0, preferred]).item():
            self.boundary_hits.append({"new_token_index": self.consumed, "blocked_reference_token_id": preferred,
                                       "selected_bounded_token_id": int(result[0].argmax().item())})
        return result
