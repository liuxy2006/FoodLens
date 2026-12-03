"""FoodLens Schema 的保守生成文法，接入 Hugging Face logits processor。"""
from copy import deepcopy
from inspect import signature
import json

from .generation_trace import eos_ids
from .schema import SCHEMA, validated_output


def schema_grammar(schema=SCHEMA, *, numeric_rules=None):
    """字段来自正式 Schema。规范化键序、空白与数字表示只作用于生成。"""
    numeric = {"type": "number", "minimum": 0}
    name_schema = {"type": "string", "minLength": 1, "pattern": r"\S"}
    properties = schema["properties"]
    items = properties["items"]
    item = items["items"]
    root_keys = schema["required"]
    item_keys = item["required"]
    if (schema.get("type") != "object" or schema.get("additionalProperties") is not False
            or len(set(root_keys)) != len(root_keys) or set(root_keys) != set(properties)
            or set(root_keys) != {"items", "total_weight_g", "total_calories_kcal",
                                  "protein_g", "fat_g", "carbohydrate_g"}
            or any(properties[key] != numeric for key in root_keys if key != "items")
            or items != {"type": "array", "items": item}
            or item.get("type") != "object" or item.get("additionalProperties") is not False
            or len(item_keys) != 2 or set(item_keys) != {"name", "weight_g"}
            or item["properties"] != {"name": name_schema, "weight_g": numeric}
            or set(schema) != {"$schema", "type", "additionalProperties", "required", "properties"}
            or set(item) != {"type", "additionalProperties", "required", "properties"}):
        raise ValueError("FoodLens Schema has changed; review the constrained grammar before running")

    def object_rule(keys, rules):
        fields = [f'{json.dumps(json.dumps(key))} ws ":" ws {rules.get(key, "number")}' for key in keys]
        return '"{" ws ' + ' ws "," ws '.join(fields) + ' ws "}"'

    # Python 的 \S 排除这些空白。C0 控制字符已被 JSON 字符规则排除。
    blanks = r"\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000"
    excluded = r'\u0000-\u001f"\\'
    numeric_rules = numeric_rules or {}
    root = object_rule(root_keys, {"items": "items", **{key: numeric_rules[key] for key in root_keys
                                                      if key in numeric_rules}})
    item_rule = object_rule(item_keys, {"name": "name", **({"weight_g": numeric_rules["weight_g"]}
                                                        if "weight_g" in numeric_rules else {})})
    escaped = " | ".join(json.dumps(token) for token in ('\\"', '\\\\'))
    quote = json.dumps('"')
    return "\n".join((
        f"root ::= ws {root}",
        'items ::= "[" ws (item (ws "," ws item){0,23})? ws "]"',
        f"item ::= {item_rule}",
        f"name ::= {quote} [{blanks}]{{0,16}} nonblank character{{0,95}} {quote}",
        f"nonblank ::= [^{excluded}{blanks}] | escaped",
        f"character ::= [^{excluded}] | escaped",
        f"escaped ::= {escaped}",
        'number ::= ("0" | [1-9] [0-9]{0,17}) ("." [0-9]{1,12})?',
        'ws ::= " "?',
    ))


def check_matcher(backend):
    """真实 tokenizer 的编码必须能被文法消费，且仅完整对象允许 EOS。"""
    def encode(value):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    item = {"name": 'white "rice" 和米', "weight_g": 1.5}
    plate = {key: [item] if key == "items" else 0 for key in SCHEMA["required"]}
    valid_texts = (encode(plate), encode({**plate, "items": []}))
    for text in valid_texts:
        validated_output(text)
        matcher = backend.matcher()
        for token in backend.tokenizer.encode(text, add_special_tokens=False):
            if not matcher.accept_token(token):
                raise ValueError(f"tokenizer/grammar rejected positive fixture token {token}")
        if not matcher.is_completed() or not matcher.accept_token(backend.stop_ids[0]):
            raise ValueError("grammar did not allow EOS after a complete object")
    invalid = ["[]", "Here is the JSON: " + valid_texts[0], valid_texts[0] + " explanation",
               valid_texts[0].replace('"total_weight_g"', '"total_weight"'),
               "{}", encode({**plate, "extra": 0}), encode({**plate, "items": {}}),
               encode({k: v for k, v in plate.items() if k != "protein_g"}),
               encode({**plate, "fat_g": True}), encode({**plate, "fat_g": -1}),
               encode({**plate, "fat_g": 1e300})]
    invalid.extend(encode({**plate, "items": [{**item, **change}]}) for change in (
        {"name": " \u00a0"}, {"name": ""}, {"weight_g": "1 g"}, {"weight_g": -1}, {"extra": 0}))
    for text in invalid:
        matcher = backend.matcher()
        if matcher.accept_string(text) and matcher.is_completed():
            raise ValueError(f"grammar accepted a negative fixture: {text}")
    if backend.matcher().accept_token(backend.stop_ids[0]):
        raise ValueError("grammar permits premature EOS")


class XGrammarBackend:
    def __init__(self, model, tokenizer, *, grammar=None):
        import xgrammar

        self.library = xgrammar
        self.tokenizer = tokenizer
        self.stop_ids = eos_ids(model)
        if not self.stop_ids or "logits_processor" not in signature(model.generate).parameters:
            raise ValueError("model does not expose the required generate(logits_processor=…) or effective EOS")
        self.vocab_size = model.get_output_embeddings().weight.shape[0]
        self.special_ids = sorted(set(tokenizer.all_special_ids) - set(self.stop_ids))
        if any(not 0 <= token < self.vocab_size for token in self.stop_ids):
            raise ValueError("generation EOS is outside the logits vocabulary")
        tokenizer_info = xgrammar.TokenizerInfo.from_huggingface(
            tokenizer, vocab_size=self.vocab_size, stop_token_ids=self.stop_ids)
        self.grammar = schema_grammar() if grammar is None else grammar
        self.compiled = xgrammar.GrammarCompiler(tokenizer_info).compile_grammar(self.grammar)

    def matcher(self):
        return self.library.GrammarMatcher(self.compiled, override_stop_tokens=self.stop_ids)

    def validate_tokens(self, suffix):
        matcher = self.matcher()
        # 满预算的完整 JSON 也仍需要实际 EOS 才通过终止检查。
        return bool(suffix and suffix[-1] in self.stop_ids
                    and not any(token in self.stop_ids for token in suffix[:-1])
                    and all(matcher.accept_token(token) for token in suffix)
                    and matcher.is_terminated())


class JsonLogitsMask:
    def __init__(self, backend, input_width):
        self.backend = backend
        self.input_width = input_width
        self.matcher = backend.matcher()
        self.consumed = 0
        self.calls = 0
        self.eos_only_calls = 0
        self.bitmask = backend.library.allocate_token_bitmask(1, backend.vocab_size)

    def __call__(self, input_ids, scores):
        import torch

        if input_ids.shape[0] != 1 or scores.shape != (1, self.backend.vocab_size):
            raise ValueError("FoodLens grammar requires batch size 1 and the actual output vocabulary")
        self.calls += 1
        for token in input_ids[0, self.input_width + self.consumed:].tolist():
            if not self.matcher.accept_token(token):
                raise ValueError(f"generation emitted a token rejected by the grammar: {token}")
            self.consumed += 1
        if self.matcher.is_completed():
            self.eos_only_calls += 1
            eos_scores = scores[:, self.backend.stop_ids].clone()
            scores.fill_(-torch.inf)
            scores[:, self.backend.stop_ids] = eos_scores
        else:
            self.matcher.fill_next_token_bitmask(self.bitmask)
            self.backend.library.apply_token_bitmask_inplace(scores, self.bitmask.to(scores.device))
            blocked = [token for token in self.backend.special_ids if 0 <= token < scores.shape[1]]
            scores[:, blocked + self.backend.stop_ids] = -torch.inf
        if not torch.isfinite(scores).any().item():
            raise ValueError("no finite legal next-token score under the JSON grammar")
        return scores


class ConstrainedGenerate:
    """只注入 generate 参数。Processor、模型权重和解码路径仍由现有接口负责。"""

    def __init__(self, model, backend, *, mask_factory=JsonLogitsMask):
        self.model = model
        self.backend = backend
        self.mask_factory = mask_factory
        self.last_mask_audit = None
        self.generation_config = deepcopy(model.generation_config)
        self.termination_overrides = {}
        for field in ("forced_eos_token_id", "stop_strings"):
            if getattr(self.generation_config, field, None) is not None:
                self.termination_overrides[field] = getattr(self.generation_config, field)
                setattr(self.generation_config, field, None)

    def __getattr__(self, name):
        return getattr(self.model, name)

    def generate(self, **inputs):
        from transformers import LogitsProcessorList

        processor = self.mask_factory(self.backend, inputs["input_ids"].shape[1])
        try:
            return self.model.generate(**inputs, generation_config=self.generation_config,
                                       logits_processor=LogitsProcessorList([processor]))
        finally:
            self.last_mask_audit = {"calls": processor.calls, "eos_only_calls": processor.eos_only_calls}
            if hasattr(processor, "boundary_hits"):
                self.last_mask_audit["boundary_hits"] = processor.boundary_hits
