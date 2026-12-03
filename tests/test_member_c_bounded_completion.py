import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import run_member_c_semantic as semantic
from scripts.member_c_bounded_completion import BOUNDED, completion_plan, read_completion_archive
from task2_diet_record.constrained_json import schema_grammar
from task2_diet_record.generation_trace import prompt_hash
from task2_diet_record.numeric_bounds import bounded_grammar
from task2_diet_record.schema import NUMERIC_FIELDS


class BoundedCompletionTests(unittest.TestCase):
    def setUp(self):
        self.config = semantic.ab.load_experiment()
        self.prompts = {"C": self.config["prompts"]["C"]["text"], "C2": "fixture C2", BOUNDED: "fixture C2"}
        self.caps = {"weight_g": 4000, "total_weight_g": 4000, "total_calories_kcal": 5000,
                     "protein_g": 200, "fat_g": 150, "carbohydrate_g": 1100}
        self.bounds = {"train_sha256": self.config["ground_truth"]["split_sha256"]["train"],
                       "inclusive_max": self.caps}
        self.gold = {"items": [{"name": "eggs", "weight_g": 10}], **dict.fromkeys(NUMERIC_FIELDS, 10)}
        self.samples = [{"split": split, "dish_id": dish, "target": self.gold,
                         "image_path": f"image-{dish}.png", "image_sha256": self.config["fixed_image_sha256"][dish]}
                        for split, ids in self.config["cohort"].items() for dish in ids]
        self.by_id = {sample["dish_id"]: sample for sample in self.samples}
        self.versions = {"torch": "test", "transformers": "test", "xgrammar": "test"}
        self.profile = {"train_sha256": self.bounds["train_sha256"],
                        "plate": {"p99_g": 697, "count": 2338}, "item": {"p99_g": 217, "count": 8368},
                        "ingredients": {"eggs": {"p99_g": 181, "count": 23}}}

    def fixture_row(self, arm, dish):
        sample = self.by_id[dish]
        return {"arm": arm, "dish_id": dish, "split": sample["split"], "image_sha256": sample["image_sha256"],
                "raw_text": json.dumps(self.gold), "json_parsed": True, "schema_valid": True,
                "new_token_ids": [17, 49279], "generation_origin": "new_generation",
                "grammar_eos_valid": True, "logits_mask_audit": {"calls": 2, "eos_only_calls": 1},
                "generation": {"ended_with_eos": True, "reached_token_limit": False},
                "echo": {"echo_flag": False}, "echo_against_original_prompt": {"echo_flag": False},
                "processor_inputs": {"pixel_values": {"sha256": dish}}, "image_tokens": 832,
                "trace": {"prompt_sha256": prompt_hash(self.prompts[arm]), "effective_eos_ids": [49279],
                          "generation_overrides": self.config["generation"],
                          "input_token_ids": [1 if arm == "C" else 2]}}

    def write_bounded_archive(self, path, mismatch=False):
        rows = [self.fixture_row(BOUNDED, dish) for dish in semantic.PILOT]
        runtime = {"profile_train_sha256": self.bounds["train_sha256"], "numeric_bounds": self.bounds,
                   "bounded_grammar": "different grammar" if mismatch else bounded_grammar(self.caps)}
        summary = {"decision": "BOUNDED_PILOT_RECORDED",
                   "pairs": [{"dish_id": dish, "matched_inputs_and_decode": True} for dish in semantic.PILOT]}
        for name, payload in (("runtime.json", runtime), ("summary.json", summary), ("numeric_bounds.json", self.bounds)):
            (path / name).write_text(json.dumps(payload), encoding="utf-8")
        (path / "samples.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

    def test_archive_requires_original_bounded_grammar_before_inference(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self.write_bounded_archive(directory)
            archive = read_completion_archive(directory, "bounded", self.config, self.prompts,
                                              semantic.PILOT, self.bounds)
            self.assertEqual(set(archive["records"]), {(BOUNDED, dish) for dish in semantic.PILOT})
            self.write_bounded_archive(directory, mismatch=True)
            with self.assertRaisesRegex(ValueError, "caps or grammar"):
                read_completion_archive(directory, "bounded", self.config, self.prompts, semantic.PILOT, self.bounds)

    def test_completion_calls_generate_adapter_only_for_four_and_reports_partial_coverage(self):
        """用 CPU 测试替身检查调度和报告，不作为真实 Kaggle 推理。"""
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            weights = directory / "model.safetensors"
            weights.write_bytes(b"fixture")
            runtime = {"versions": self.versions, "adapter": None, "generation": self.config["generation"],
                       "grammar": schema_grammar(), "eos_ids": [49279],
                       "asset_sha256": {str(weights): semantic.ab.MODEL_SHA256}}
            archives = {
                "pilot": {"runtime": runtime, "receipt": {}, "records": {
                    (arm, dish): self.fixture_row(arm, dish) for arm in ("C", "C2") for dish in semantic.PILOT}},
                "bounded": {"runtime": runtime, "receipt": {}, "records": {
                    (BOUNDED, dish): self.fixture_row(BOUNDED, dish) for dish in semantic.PILOT}},
            }
            model = SimpleNamespace(config=SimpleNamespace(image_token_id=7))
            processor = SimpleNamespace(tokenizer=object())
            calls = []

            def backend_factory(_, tokenizer, grammar=None):
                return SimpleNamespace(grammar=grammar or schema_grammar(), stop_ids=[49279],
                                       validate_tokens=lambda tokens: tokens == [17, 49279])

            def observe(predictor, trace, sample, arm):
                calls.append((arm, sample["dish_id"]))
                predictor.model.last_mask_audit = {"calls": 2, "eos_only_calls": 1, "boundary_hits": []}
                return self.fixture_row(arm, sample["dish_id"])

            with (patch.object(semantic.ab, "load_backbone", return_value=(model, processor)),
                  patch.object(semantic, "XGrammarBackend", side_effect=backend_factory),
                  patch.object(semantic, "ConstrainedGenerate", side_effect=lambda *a, **k: SimpleNamespace()),
                  patch.object(semantic, "check_matcher"), patch.object(semantic, "check_boundaries"),
                  patch.object(semantic.ab, "observe", side_effect=observe),
                  patch.object(semantic, "file_sha256", side_effect=lambda path: semantic.ab.MODEL_SHA256
                               if Path(path).name == weights.name else self.by_id[Path(path).stem[6:]]["image_sha256"])):
                result = semantic.run_pilot(directory, {"model": tmp, "processor": tmp, "versions": self.versions},
                                            self.samples, self.profile, self.prompts, self.config,
                                            self.bounds, completion=archives)
            self.assertEqual(result, "BOUNDED_SIX_RECORDED")
            self.assertEqual(calls, [(BOUNDED, row["dish_id"]) for row in self.samples
                                     if row["dish_id"] not in semantic.PILOT])
            self.assertEqual(len(calls), 4)
            summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["new_generation_count"], 4)
            self.assertEqual(summary["overall"][BOUNDED]["official"]["samples"], 6)
            self.assertIsNone(summary["overall"]["C2"]["official"])
            self.assertEqual(summary["overall"]["C2"]["available_subset_official"]["samples"], 2)
            self.assertEqual(summary["by_split"]["val"][BOUNDED]["official"]["samples"], 2)
            self.assertEqual(summary["per_image"]["dish_1561567053"]["arms"][BOUNDED]["generation_origin"],
                             "reused_kaggle_export")


if __name__ == "__main__":
    unittest.main()
