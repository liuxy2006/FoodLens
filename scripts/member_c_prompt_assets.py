"""从 Kaggle 只读挂载中定位并核验成员 C 实验资产。"""
import json
from pathlib import PurePosixPath

from task2_diet_record.checkpoint import file_sha256
from task2_diet_record.data import image_path, load_image, read_annotations
from task2_diet_record.prepare_colab_data import COUNTS
from task2_diet_record.v1_data import V1_SPLIT_SHA256


MODEL_SHA256 = "74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e"
PROCESSOR_REQUIRED = {"preprocessor_config.json", "tokenizer.json"}


def find_model_assets(root, processor_override=None):
    report = {"search_root": str(root), "expected_weight_sha256": MODEL_SHA256,
              "weight_candidates": [], "processor_candidates": [], "errors": []}
    model_path = processor_path = None
    if not root.is_dir():
        report["errors"].append(f"model search root does not exist: {root}")

    accepted = set()
    for path in sorted(root.rglob("model.safetensors")):
        if not path.is_file():
            continue
        candidate = {"path": str(path), "errors": []}
        try:
            candidate["sha256"] = file_sha256(path)
            if candidate["sha256"] != MODEL_SHA256:
                candidate["errors"].append("weight SHA256 mismatch")
            config = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
            if config.get("model_type") != "idefics3":
                candidate["errors"].append("config.json model_type is not idefics3")
        except (OSError, ValueError, AttributeError) as exc:
            candidate["errors"].append(str(exc))
        if not candidate["errors"]:
            accepted.add(path.parent.resolve())
        report["weight_candidates"].append(candidate)
    if len(accepted) == 1:
        model_path = next(iter(accepted))
    else:
        report["errors"].append(
            f"expected one model.safetensors with pinned SHA256 and Idefics3 config under {root}; "
            f"found {len(accepted)} valid candidates")

    processor_root = processor_override or root
    report["processor_search_root"] = str(processor_root)
    candidates = {path.parent.resolve() for name in PROCESSOR_REQUIRED
                  for path in processor_root.rglob(name) if path.is_file()}
    if model_path and processor_override is None:
        candidates.add(model_path)
    complete = set()
    for directory in sorted(candidates):
        missing = sorted(name for name in PROCESSOR_REQUIRED if not (directory / name).is_file())
        report["processor_candidates"].append({"path": str(directory), "missing": missing})
        if not missing:
            complete.add(directory)
    if model_path in complete and processor_override is None:
        processor_path = model_path
    elif len(complete) == 1:
        processor_path = next(iter(complete))
    else:
        report["errors"].append(
            f"expected one Processor beside the verified model or under {processor_root}; "
            f"found {len(complete)} complete candidates")
    return model_path, processor_path, report


def find_annotation_set(root):
    report = {"search_root": str(root), "candidates": [], "errors": [], "selected": None}
    dirs = {path.parent for split in COUNTS for path in root.rglob(f"{split}.jsonl") if path.is_file()}
    accepted = {}
    for directory in sorted(dirs):
        splits = {}
        for split, expected in V1_SPLIT_SHA256.items():
            path = directory / f"{split}.jsonl"
            entry = {"path": str(path), "expected_sha256": expected}
            try:
                entry["sha256"] = file_sha256(path)
                if entry["sha256"] != expected:
                    entry["error"] = "original v1 SHA256 mismatch"
            except OSError as exc:
                entry["error"] = str(exc)
            splits[split] = entry
        report["candidates"].append({"directory": str(directory), "splits": splits})
        if all("error" not in entry for entry in splits.values()):
            accepted[directory.resolve()] = splits
    if len(accepted) != 1:
        report["errors"].append(
            f"expected one directory with all three original v1 JSONL files under {root}; "
            f"found {len(accepted)} valid candidates")
        return {}, report

    directory, splits = next(iter(accepted.items()))
    report["selected"] = {"directory": str(directory), "splits": splits}
    rows = {}
    for split, expected in COUNTS.items():
        entry = splits[split]
        try:
            records = read_annotations(entry["path"])
            entry["rows"] = len(records)
            if len(records) != expected or any(r.get("split") != split for r in records):
                raise ValueError(f"expected {expected} records from {split}")
            rows[split] = records
        except (OSError, ValueError) as exc:
            entry["error"] = str(exc)
            report["errors"].append(f"{entry['path']}: {exc}")
    return rows, report


def find_and_validate_images(root, rows):
    """将标注的逻辑 images 前缀绑定到实际目录，逐条解析并解码。"""
    report = {"search_root": str(root), "candidates": [], "errors": [], "selected": None}
    candidates = {path.resolve() for path in root.rglob("images") if path.is_dir()}
    if not rows:
        report["candidates"] = [{"directory": str(path), "status": "unchecked: v1 labels unavailable"}
                                for path in sorted(candidates)]
        return {}, report
    references = {}
    for records in rows.values():
        for row in records:
            parts = PurePosixPath(row["image"]).parts
            if len(parts) < 3 or parts[0] != "images":
                report["errors"].append(f"{row['dish_id']}: unsupported image reference {row['image']!r}")
                continue
            references[row["dish_id"]] = "/".join(parts[1:])
    # 用标注中真实的子目录名反推根，兼容 images/images 和其他外层包装。
    first_dirs = {reference.split("/", 1)[0] for reference in references.values()}
    candidates.update(path.parent.resolve() for name in first_dirs
                      for path in root.rglob(name) if path.is_dir())
    if report["errors"]:
        report["candidates"] = [{"directory": str(path), "status": "unchecked: invalid image references"}
                                for path in sorted(candidates)]
        return {}, report

    complete = {}
    for directory in sorted(candidates):
        resolved = {}
        failures = []
        for dish_id, reference in references.items():
            try:
                path = image_path(directory, reference)
                if not path.is_file():
                    raise FileNotFoundError(path)
            except (OSError, ValueError) as exc:
                failures.append({"dish_id": dish_id, "reference": reference, "error": str(exc)})
            else:
                resolved[dish_id] = path
        report["candidates"].append({"directory": str(directory), "resolved": len(resolved),
                                     "failed": len(failures), "failure_examples": failures[:3]})
        if not failures and resolved:
            complete[directory] = resolved
    if len(complete) != 1:
        report["errors"].append(
            f"expected one directory resolving all {len(references)} v1 image references under {root}; "
            f"found {len(complete)} valid candidates")
        return {}, report

    directory, resolved = next(iter(complete.items()))
    report["selected"] = str(directory)
    failures = []
    for dish_id, path in resolved.items():
        try:
            with load_image(path):
                pass
        except (ImportError, OSError, ValueError) as exc:
            failures.append({"dish_id": dish_id, "path": str(path), "error": str(exc)})
    report["decoded"] = len(resolved) - len(failures)
    report["decode_failures"] = failures
    if failures:
        report["errors"].append(f"{len(failures)} image files could not be decoded in {directory}")
    return resolved, report
