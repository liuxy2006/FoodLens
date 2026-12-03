from contextlib import nullcontext, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts import member_c_prompt_assets as assets
from scripts import run_member_c_prompt_ab as experiment
from task2_diet_record.interfaces import TransformersDietModel
from task2_diet_record.schema import NUMERIC_FIELDS


class PromptAssetDiscoveryTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.dataset = self.root / "foodlens-dataset" / "foodlens-dataset"
        self.annotation_dir = self.dataset / "annotations" / "annotations"
        self.image_dir = self.dataset / "images" / "wrapper" / "images"
        self.annotation_dir.mkdir(parents=True)
        self.rows = {}
        self.hashes = {}
        for split in ("train", "val", "test"):
            row = {"dish_id": f"dish_{split}", "split": split, "image": f"images/{split}/dish_{split}.png"}
            self.rows[split] = [row]
            payload = (json.dumps(row) + "\n").encode()
            (self.annotation_dir / f"{split}.jsonl").write_bytes(payload)
            self.hashes[split] = hashlib.sha256(payload).hexdigest()
            path = self.image_dir / split / f"dish_{split}.png"
            path.parent.mkdir(parents=True)
            with Image.new("RGB", (2, 2)) as image:
                image.save(path)

    def discover_labels(self):
        with patch.object(assets, "V1_SPLIT_SHA256", self.hashes), patch.object(
            assets, "COUNTS", dict.fromkeys(self.hashes, 1)
        ):
            return assets.find_annotation_set(self.root)

    def test_nested_labels_and_images_with_partial_decoy(self):
        decoy = self.dataset / "decoy" / "images" / "train"
        decoy.mkdir(parents=True)
        (decoy / "dish_train.png").write_bytes(b"not the intended image")
        rows, labels = self.discover_labels()
        paths, images = assets.find_and_validate_images(self.root, rows)
        self.assertFalse(labels["errors"])
        self.assertEqual(labels["selected"]["directory"], str(self.annotation_dir.resolve()))
        self.assertFalse(images["errors"])
        self.assertEqual(images["decoded"], 3)
        self.assertEqual(paths["dish_val"], self.image_dir.resolve() / "val" / "dish_val.png")
        self.assertIn(str(decoy.parent.resolve()), [c["directory"] for c in images["candidates"]])

    def test_test_split_hash_is_required_and_candidate_is_reported(self):
        test_path = self.annotation_dir / "test.jsonl"
        test_path.write_bytes(b"modified")
        rows, labels = self.discover_labels()
        self.assertFalse(rows)
        self.assertTrue(labels["errors"])
        candidate = labels["candidates"][0]["splits"]["test"]
        self.assertEqual(candidate["path"], str(test_path))
        self.assertIn("SHA256 mismatch", candidate["error"])

    def test_corrupt_image_is_reported_with_its_path(self):
        path = self.image_dir / "test" / "dish_test.png"
        path.write_bytes(b"corrupt")
        _, report = assets.find_and_validate_images(self.root, self.rows)
        self.assertTrue(report["errors"])
        self.assertEqual(report["decoded"], 2)
        self.assertEqual(report["decode_failures"][0]["path"], str(path.resolve()))

    def test_ambiguous_complete_image_roots_list_both_paths(self):
        other = self.dataset / "duplicate" / "images"
        for split in self.rows:
            copy = other / split / f"dish_{split}.png"
            copy.parent.mkdir(parents=True)
            copy.write_bytes((self.image_dir / split / copy.name).read_bytes())
        paths, report = assets.find_and_validate_images(self.root, self.rows)
        self.assertFalse(paths)
        self.assertIn("found 2 valid candidates", report["errors"][0])
        self.assertEqual({c["directory"] for c in report["candidates"] if c["failed"] == 0},
                         {str(other.resolve()), str(self.image_dir.resolve())})

    def test_correct_model_hash_and_processor_selected_among_decoys(self):
        model_root = self.root / "models" / "publisher"
        for name, payload in (("valid", b"expected"), ("decoy", b"wrong")):
            snapshot = model_root / name / "transformers" / "1"
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text('{"model_type":"idefics3"}', encoding="utf-8")
            (snapshot / "model.safetensors").write_bytes(payload)
            for filename in assets.PROCESSOR_REQUIRED:
                (snapshot / filename).write_text("{}", encoding="utf-8")
        with patch.object(assets, "MODEL_SHA256", hashlib.sha256(b"expected").hexdigest()):
            model, processor, report = assets.find_model_assets(model_root)
        self.assertFalse(report["errors"])
        self.assertEqual(model, (model_root / "valid" / "transformers" / "1").resolve())
        self.assertEqual(processor, model)
        self.assertEqual(len(report["weight_candidates"]), 2)
        self.assertTrue(any("weight SHA256 mismatch" in c["errors"] for c in report["weight_candidates"]))


class PromptExperimentTests(unittest.TestCase):
    def test_config_and_default_notebook_cells(self):
        config = experiment.load_experiment()
        self.assertEqual(config["ground_truth"]["schema_version"], "nutrition5k-student-v1")
        self.assertEqual(set(config["prompts"]), {"A", "B", "C"})
        path = experiment.CONFIG_PATH.parents[1] / "kaggle/member_c_prompt_ab.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cells = [compile("".join(cell["source"]), str(path), "exec")
                 for cell in notebook["cells"] if cell["cell_type"] == "code"]
        namespace = {}
        exec(cells[0], namespace)
        calls = []

        def preflight_only(run=False):
            calls.append(run)
            return None

        namespace["launch_abc"] = preflight_only
        with redirect_stdout(io.StringIO()):
            for cell in cells[1:]:
                exec(cell, namespace)
        self.assertEqual(calls, [False])
        self.assertIs(namespace["RUN_ABC"], False)

    def test_head_evaluator_empty_valid_set_preserves_metric_semantics(self):
        target = {"items": [{"name": "bacon", "weight_g": 2.0}], **dict.fromkeys(NUMERIC_FIELDS, 2.0)}
        invalid = {"raw_text": "invalid", "echo": {"echo_flag": False},
                   "echo_against_original_prompt": {"echo_flag": False}}
        report = experiment.summarize([invalid], [target])
        self.assertEqual(report["parse_rate"], 0)
        self.assertEqual(report["schema_valid_rate"], 0)
        self.assertEqual(report["ingredient_counts"]["fn"], 1)
        self.assertEqual(report["nutrition_mse_valid_only"], dict.fromkeys(NUMERIC_FIELDS))

    def test_predict_adapter_preserves_batch_and_generated_suffix_contract(self):
        """仅测试 CPU 接口边界。替身模型的 token 不计入实验结果。"""
        class Batch(dict):
            def to(self, device):
                return self

        class Processor:
            tokenizer = SimpleNamespace(all_special_ids=[9], convert_ids_to_tokens=lambda token: "<eos>",
                                        decode=lambda ids, **kwargs: str(ids))

            def apply_chat_template(self, messages, add_generation_prompt):
                self.render_call = (messages, add_generation_prompt)
                return "rendered fixture"

            def __call__(self, **kwargs):
                self.batch = Batch(input_ids=np.array([[1, 2, 3]]), attention_mask=np.ones((1, 3)),
                                   pixel_values=np.zeros((1, 1, 3, 2, 2)))
                return self.batch

            def batch_decode(self, suffix, **kwargs):
                self.decode_call = (suffix.tolist(), kwargs)
                return ["fixture only"]

        class Model:
            device = "cpu"
            config = SimpleNamespace(image_token_id=2, eos_token_id=9)
            generation_config = SimpleNamespace(eos_token_id=9)

            def eval(self):
                pass

            def generate(self, **kwargs):
                self.generate_call = kwargs
                return np.array([[1, 2, 3, 4, 9]])

        model, processor = Model(), Processor()
        traced = experiment.ProcessorInputTrace(processor, model.config.image_token_id)
        predictor = TransformersDietModel(model, traced, prompt="test Prompt B")
        sample = {"image_path": "fixture.png"}
        with Image.new("RGB", (2, 2)) as image, patch(
            "task2_diet_record.interfaces.load_image", return_value=image
        ), patch.dict(sys.modules, {"torch": SimpleNamespace(no_grad=nullcontext)}), patch.object(
            experiment, "tensor_summary", side_effect=lambda value: {"shape": list(value.shape)}
        ):
            result = experiment.observe(predictor, traced, sample, "B")
        self.assertNotIn("runtime_error", result)
        self.assertIs(model.generate_call["input_ids"], processor.batch["input_ids"])
        self.assertIs(model.generate_call["pixel_values"], processor.batch["pixel_values"])
        self.assertEqual(processor.render_call[0][0]["content"][1]["text"], "test Prompt B")
        self.assertTrue(processor.render_call[1])
        self.assertEqual(processor.decode_call, ([[4, 9]], {"skip_special_tokens": True}))
        self.assertEqual(result["new_token_ids"], [4, 9])
        self.assertTrue(result["generation"]["ended_with_eos"])
        self.assertEqual(result["image_tokens"], 1)
        self.assertEqual(result["processor_inputs"]["pixel_values"]["shape"], [1, 1, 3, 2, 2])


if __name__ == "__main__":
    unittest.main()
