from copy import deepcopy
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from scripts.audit_member_c_schema import audit_saved_run, classify
from scripts.run_member_c_prompt_ab import load_experiment
from scripts.run_member_c_constrained import passes_gate, pilot_first, stage_one
from task2_diet_record.constrained_json import schema_grammar
from task2_diet_record.schema import SCHEMA, parse_output
from task2_diet_record.schema_repair import repair_output


def example(**overrides):
    return {"items": [{"name": "rice", "weight_g": 12.5}],
            "total_weight_g": 12.5, "total_calories_kcal": 20,
            "protein_g": 1, "fat_g": 0, "carbohydrate_g": 4, **overrides}


class SchemaRepairTests(unittest.TestCase):
    def test_explicit_unit_and_alias_preserve_original(self):
        expected = example()
        record = example(items=[{"ingredient_name": "rice", "weight": "12.5 g"}],
                         total_weight_g="0.0125 kg", fat_g="0 mg")
        record["total_calories"] = "20 kcal"
        del record["total_calories_kcal"]
        raw = json.dumps(record)
        result = repair_output(raw)
        self.assertEqual(result["raw_text"], raw)
        self.assertTrue(result["valid_after"])
        self.assertEqual(parse_output(result["repaired_text"]), expected)
        self.assertEqual([c["op"] for c in result["changes"]].count("rename"), 3)
        self.assertEqual([c["op"] for c in result["changes"]].count("convert_unit_string"), 4)

    def test_unknown_missing_collision_and_ambiguous_units_are_retained(self):
        record = example(total_calories_kcal="200 cal", extra="keep me")
        del record["protein_g"]
        record["items"][0].update(weight="5 g", note="keep")
        record["protein"] = 2
        raw = json.dumps(record)
        result = repair_output(raw)
        self.assertFalse(result["valid_after"])
        self.assertEqual(parse_output(result["repaired_text"]), record)
        self.assertEqual(len(result["skipped"]), 2)
        fence = chr(96) * 3
        self.assertFalse(repair_output(f"{fence}json\n{{}}\n{fence}")["valid_after"])

    def test_wrong_root_type_and_missing_fields_are_not_reshaped(self):
        for raw in ("[]", "{}", '{"items":{"name":"rice","weight_g":"1g"}}'):
            with self.subTest(raw=raw):
                result = repair_output(raw)
                self.assertEqual(result["repaired_text"], raw)
                self.assertFalse(result["valid_after"])


class FailureTests(unittest.TestCase):
    def test_historical_file_gate_rejects_missing_rows_and_wrong_fingerprint(self):
        config = load_experiment()
        split = "train"
        dish_id = config["cohort"][split][0]
        row = {"arm": "C", "split": split, "dish_id": dish_id, "raw_text": "[]",
               "ground_truth_version": config["ground_truth"]["schema_version"],
               "image_sha256": config["fixed_image_sha256"][dish_id],
               "trace": {"prompt_sha256": config["prompts"]["C"]["sha256"]}}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "samples.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            report = audit_saved_run(path, config)
            self.assertEqual(report["status"], "INCOMPLETE")
            self.assertEqual(len(report["missing_rows"]), 17)
            self.assertEqual(report["counts_by_arm"]["C"]["failure_tags"], {"root_type": 1})
            row["image_sha256"] = "wrong"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fingerprint differs"):
                audit_saved_run(path, config)

    def test_failure_tags_report_structure_types_budget_and_echo_independently(self):
        record = example(total_weight_g={"g": 5}, items=[{"name": "rice", "weight": "1 g"}])
        del record["fat_g"]
        record["fat"] = "0 g"
        row = {"raw_text": json.dumps(record),
               "generation": {"reached_token_limit": True, "ended_with_eos": False}}
        result = classify(row, "example")
        self.assertTrue(result["json_parsed"])
        self.assertFalse(result["schema_valid"])
        self.assertEqual(set(result["failure_tags"]),
                         {"field_name", "missing_required", "extra_field", "numeric_type",
                          "nested_structure", "token_limit_without_eos"})
        self.assertEqual(classify({"raw_text": "[]"}, "")["failure_tags"], ["root_type"])
        trailing = classify({"raw_text": json.dumps(example()) + "\nExplanation"}, "")
        self.assertIn("repetition_or_irrelevant_content", trailing["failure_tags"])
        self.assertFalse(trailing["json_parsed"])

    def test_stage_one_requires_six_raw_strict_results_and_verified_eos(self):
        valid = {"json_parsed": True, "schema_valid": True, "grammar_eos_valid": True,
                 "generation": {"ended_with_eos": True}}
        self.assertTrue(stage_one([valid] * 6, [True] * 6))
        self.assertFalse(stage_one([valid] * 5, [True] * 5))
        self.assertFalse(stage_one([valid] * 6, [True] * 5 + [False]))
        self.assertFalse(stage_one([valid] * 5 + [{**valid, "schema_valid": False}], [True] * 6))
        self.assertFalse(stage_one([valid] * 5 + [{**valid, "grammar_eos_valid": False}], [True] * 6))

    def test_two_image_pilot_includes_both_splits_and_uses_raw_results(self):
        config = load_experiment()
        train = list(config["cohort"]["train"])
        val = list(config["cohort"]["val"])
        ordered = pilot_first([{"dish_id": key} for key in train + val], config)
        self.assertEqual([sample["dish_id"] for sample in ordered], [train[0], val[0], *train[1:], val[1]])
        valid = {"json_parsed": True, "schema_valid": True, "grammar_eos_valid": True,
                 "generation": {"ended_with_eos": True}}
        self.assertTrue(passes_gate([valid, valid], [True, True], 2))
        self.assertFalse(passes_gate([valid], [True], 2))
        self.assertFalse(passes_gate([valid, valid], [True, False], 2))
        self.assertFalse(passes_gate([valid, {**valid, "schema_valid": False, "valid_after": True}], [True, True], 2))


class GrammarTests(unittest.TestCase):
    def test_shared_schema_controls_the_literal_fields(self):
        grammar = schema_grammar()
        for key in (*SCHEMA["required"], "name", "weight_g"):
            self.assertIn(json.dumps(json.dumps(key)), grammar)
        changed = deepcopy(SCHEMA)
        changed["properties"]["protein_g"].pop("minimum")
        with self.assertRaisesRegex(ValueError, "Schema has changed"):
            schema_grammar(changed)

    @unittest.skipUnless(find_spec("torch") and find_spec("xgrammar"), "actual XGrammar/torch unavailable")
    def test_real_xgrammar_blocks_early_eos_and_non_json_continuations(self):
        import torch
        import xgrammar as xgr
        from task2_diet_record.constrained_json import JsonLogitsMask

        vocab = [bytes([index]) for index in range(128)] + [b"<eos>"]
        eos = 128
        info = xgr.TokenizerInfo(vocab, vocab_type=xgr.VocabType.RAW, stop_token_ids=[eos])
        compiled = xgr.GrammarCompiler(info).compile_grammar(schema_grammar())
        backend = SimpleNamespace(library=xgr, vocab_size=len(vocab), stop_ids=[eos], special_ids=[],
                                  matcher=lambda: xgr.GrammarMatcher(compiled, override_stop_tokens=[eos]))
        logits_mask = JsonLogitsMask(backend, 1)
        initial = logits_mask(torch.tensor([[99]]), torch.zeros(1, len(vocab)))
        self.assertTrue(torch.isfinite(initial[0, ord("{")]).item())
        self.assertFalse(torch.isfinite(initial[0, eos]).item())
        self.assertFalse(torch.isfinite(initial[0, ord("[")]).item())
        suffix = list(json.dumps(example(), separators=(",", ":")).encode())
        for index, next_token in enumerate(suffix):
            allowed = logits_mask(torch.tensor([[99, *suffix[:index]]]), torch.zeros(1, len(vocab)))
            self.assertTrue(torch.isfinite(allowed[0, next_token]).item())
        terminal = logits_mask(torch.tensor([[99, *suffix]]), torch.zeros(1, len(vocab)))
        self.assertEqual(torch.isfinite(terminal[0]).nonzero().flatten().tolist(), [eos])


if __name__ == "__main__":
    unittest.main()
