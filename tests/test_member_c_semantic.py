from decimal import Decimal
import json
from pathlib import Path
import unittest

from scripts.run_member_c_semantic import assess_pilot
from task2_diet_record.semantic_validator import build_v1_profile, inspect_prediction


def make_prediction():
    return {"items": [{"name": "eggs", "weight_g": 1000}, {"name": " EGGS ", "weight_g": 1000},
                      {"name": "unknown ingredient", "weight_g": 1000}],
            "total_weight_g": 200, "total_calories_kcal": 1900, "protein_g": 100,
            "fat_g": 100, "carbohydrate_g": 50}


class SemanticTests(unittest.TestCase):
    def test_checks_are_read_only_and_aggregate_duplicates_for_diagnosis(self):
        profile = {"plate": {"p99_g": 697, "count": 2338},
                   "item": {"p99_g": 217, "count": 8368},
                   "ingredients": {"eggs": {"p99_g": 181, "count": 23}}}
        record = make_prediction()
        raw = json.dumps(record)
        result = inspect_prediction(raw, profile)
        codes = {entry["code"] for entry in result["issues"]}
        self.assertEqual(codes, {"duplicate_ingredient", "out_of_train_vocabulary",
                                "weight_above_train_p99", "plate_item_mass_mismatch",
                                "macro_mass_exceeds_plate", "unusually_high_energy_density"})
        self.assertEqual(result["severity"], "high")
        self.assertEqual(result["mass"]["item_sum_g"], Decimal("3000"))
        self.assertEqual(json.loads(raw), record)
        self.assertNotIn("prediction", result)

    def test_invalid_schema_is_not_scored_as_semantic_success(self):
        result = inspect_prediction('{"items":[]}', {})
        self.assertEqual(result["status"], "INVALID_SCHEMA")
        self.assertIsNone(result["severity"])

    @unittest.skipUnless(Path("data/raw/annotations.zip").is_file(), "v1 annotations are local assets")
    def test_real_profile_is_pinned_to_v1_train(self):
        profile = build_v1_profile("data/raw/annotations.zip")
        self.assertEqual(profile["rows"], 2338)
        self.assertEqual(profile["plate"]["p99_g"], 697)
        self.assertEqual(profile["item"]["p99_g"], 217)
        self.assertEqual(len(profile["ingredients"]), 151)

    def test_expansion_gate_requires_comparable_improvement(self):
        def arm(fp, fn, gap):
            return {"official": {"raw_schema_valid_rate": 1, "ingredient_counts": {"fp": fp, "fn": fn},
                                 "ingredient_micro_f1_all": .4, "nutrition_mse_valid_only": {"total_weight_g": 100}},
                    "semantic": {"checked": 2, "consistent": 0, "mean_absolute_gap_g": gap}}

        baseline = arm(6, 0, 100)
        pairs = [{"matched_inputs_and_decode": True}] * 2
        self.assertEqual(assess_pilot({"C": baseline, "C2": arm(2, 0, 20)}, pairs), "REVIEW_SIX_IMAGE_EXPANSION")
        self.assertEqual(assess_pilot({"C": baseline, "C2": arm(6, 0, 20)}, pairs), "HOLD_NO_CLEAR_IMPROVEMENT")
        self.assertEqual(assess_pilot({"C": baseline, "C2": arm(2, 1, 20)}, pairs), "HOLD_NO_CLEAR_IMPROVEMENT")
        self.assertEqual(assess_pilot({"C": baseline, "C2": arm(2, 0, 20)}, pairs[:1]), "PILOT_NOT_COMPARABLE")


if __name__ == "__main__":
    unittest.main()
