from importlib.util import find_spec
import json
from pathlib import Path
import re
from types import SimpleNamespace
import unittest

from scripts.run_member_c_prompt_ab import load_experiment
from scripts.run_member_c_semantic import validate_reused_runtime
from task2_diet_record.constrained_json import schema_grammar
from task2_diet_record.numeric_bounds import (bounded_grammar, bounded_number_rule, check_boundaries, numeric_literals,
                                             train_numeric_bounds)
from task2_diet_record.schema import SCHEMA
from task2_diet_record.semantic_validator import inspect_with_bounds


CAPS = {"weight_g": 4000, "total_weight_g": 4000, "total_calories_kcal": 5000,
        "protein_g": 200, "fat_g": 150, "carbohydrate_g": 1100}


class NumericBoundTests(unittest.TestCase):
    def test_emitted_ebnf_numeric_rule_exhaustively_checked_with_regex(self):
        for cap in sorted(set(CAPS.values())) + [1, 103, 1099]:
            # 这些数字规则只包含终结符、字符类、分组和量词，可直接检验同一词法语言。
            pattern = re.sub(r'"[^"]*"', lambda m: re.escape(json.loads(m[0])), bounded_number_rule(cap))
            regex = re.compile(pattern.replace(" ", ""))
            for number in range(cap + 2):
                self.assertEqual(bool(regex.fullmatch(str(number))), number <= cap, (cap, number))
                self.assertEqual(bool(regex.fullmatch(f"{number}.1")), number < cap, (cap, number))
            self.assertTrue(regex.fullmatch(f"{cap}.000000000000"))
            for bad in (f"{cap}.000000000001", "100000000000000000.0", "1e17", "-1", "00", "1."):
                self.assertFalse(regex.fullmatch(bad), (cap, bad))

    @unittest.skipUnless(Path("data/raw/annotations.zip").is_file(), "v1 labels are local assets")
    def test_frozen_train_bounds_preserve_all_train_maxima(self):
        report = train_numeric_bounds("data/raw/annotations.zip")
        self.assertEqual(report["inclusive_max"], CAPS)
        self.assertEqual(report["statistics"]["total_weight_g"]["p99_9"], 901)
        self.assertEqual(report["statistics"]["weight_g"]["max"], 2991)
        for field, cap in CAPS.items():
            self.assertGreater(cap, report["statistics"][field]["max"])
        self.assertNotIn("maximum", SCHEMA["properties"]["total_weight_g"])
        grammar = bounded_grammar(CAPS)
        self.assertIn("bounded_total_weight_g ::= ", grammar)
        self.assertIn('"\\"total_weight_g\\"" ws ":" ws bounded_total_weight_g', grammar)
        self.assertNotIn("bounded_total_weight_g", schema_grammar())

    def test_literal_analysis_and_semantic_near_duplicates_do_not_rewrite(self):
        raw = ('{"items":[{"name":"eggs","weight_g":100},{"name":"scrambled eggs","weight_g":1e2}],'
               '"total_weight_g":100000000000000000.0,"total_calories_kcal":0,'
               '"protein_g":0,"fat_g":0,"carbohydrate_g":0}')
        literals = numeric_literals(raw)
        self.assertEqual(literals[0]["longest_repeated_digit_run"], 17)
        self.assertFalse(literals[0]["scientific_notation"])
        self.assertTrue(literals[-1]["scientific_notation"])
        profile = {"plate": {"p99_g": 697, "count": 2338}, "item": {"p99_g": 217, "count": 8368},
                   "ingredients": {}}
        result = inspect_with_bounds(raw, profile, CAPS)
        codes = {issue["code"] for issue in result["issues"]}
        self.assertTrue({"possible_near_duplicate", "above_experiment_bound", "plate_item_mass_mismatch"} <= codes)
        self.assertEqual(result["mass"]["item_sum_g"], 200)
        self.assertNotIn("prediction", result)

    def test_reused_runtime_requires_same_weights_processor_and_grammar(self):
        config = load_experiment()
        backend = SimpleNamespace(grammar=schema_grammar(), stop_ids=[49279])
        versions = {"xgrammar": "0.2.9"}
        saved = {"runtime": {"adapter": None, "generation": config["generation"], "grammar": backend.grammar,
                             "eos_ids": backend.stop_ids, "versions": versions,
                             "asset_sha256": {"/old/model.safetensors": "abc", "/old/tokenizer.json": "def"}}}
        validate_reused_runtime(saved, {"/new/model.safetensors": "abc", "/new/tokenizer.json": "def"},
                                versions, config, backend)
        with self.assertRaisesRegex(ValueError, "does not match"):
            validate_reused_runtime(saved, {"/new/model.safetensors": "abc", "/new/tokenizer.json": "different"},
                                    versions, config, backend)

    @unittest.skipUnless(find_spec("torch") and find_spec("xgrammar"), "real XGrammar/PyTorch unavailable")
    def test_real_xgrammar_enforces_all_field_caps(self):
        import xgrammar as xgr
        eos = 128
        vocab = [bytes([index]) for index in range(128)] + [b"<eos>"]
        info = xgr.TokenizerInfo(vocab, vocab_type=xgr.VocabType.RAW, stop_token_ids=[eos])
        compiled = xgr.GrammarCompiler(info).compile_grammar(bounded_grammar(CAPS))
        backend = SimpleNamespace(matcher=lambda: xgr.GrammarMatcher(compiled, override_stop_tokens=[eos]))
        check_boundaries(backend, CAPS)


if __name__ == "__main__":
    unittest.main()
