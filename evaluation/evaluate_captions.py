"""按 sample_id 对齐图像描述，计算统一传统指标。"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.tokenizer import ptbtokenizer
from pycocoevalcap.meteor import meteor


def read_records(path):
    records = {}

    with Path(path).open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue

            row = json.loads(line)
            sample_id = row.get("sample_id")

            if not isinstance(sample_id, str) or not sample_id:
                raise ValueError(
                    f"{path} 第 {line_number} 行缺少有效 sample_id"
                )

            if sample_id in records:
                raise ValueError(f"sample_id 重复：{sample_id}")

            records[sample_id] = row

    if not records:
        raise ValueError(f"文件为空：{path}")

    return records


def clean_text(text):
    if not isinstance(text, str):
        raise ValueError("生成描述和参考描述必须是字符串")

    if "|||" in text:
        raise ValueError("描述包含 METEOR 协议分隔符 |||")

    return " ".join(text.split())


def tokenize(texts):
    """调用 COCO 使用的 Stanford PTB 分词器。"""
    jar = (
        Path(ptbtokenizer.__file__).parent
        / "stanford-corenlp-3.4.1.jar"
    )

    command = [
        "java",
        "-Dfile.encoding=UTF-8",
        "-cp",
        str(jar),
        "edu.stanford.nlp.process.PTBTokenizer",
        "-preserveLines",
        "-lowerCase",
    ]

    result = subprocess.run(
        command,
        input="\n".join(texts) + "\n",
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=120,
    )

    if result.returncode:
        raise RuntimeError(f"PTB 分词失败：{result.stderr}")

    lines = result.stdout.split("\n")

    if lines[-1] == "":
        lines.pop()

    if len(lines) != len(texts):
        raise RuntimeError("PTB 分词前后文本条数不一致")

    punctuation = set(ptbtokenizer.PUNCTUATIONS)

    return [
        " ".join(
            word
            for word in line.split()
            if word not in punctuation
        )
        for line in lines
    ]


def compute_meteor(references, predictions):
    """调用官方 METEOR JAR，并单独收集 Java 错误信息。"""
    source_dir = Path(meteor.__file__).parent
    runtime_dir = source_dir

    # METEOR 在部分 Windows 环境中无法正确解析中文安装路径。
    if not str(source_dir).isascii():
        runtime_dir = Path(tempfile.gettempdir()) / "foodlens_meteor_1_2"

        if not str(runtime_dir).isascii():
            raise RuntimeError("METEOR 临时目录需要使用纯英文路径")

        shutil.copytree(source_dir, runtime_dir, dirs_exist_ok=True)

    jar = runtime_dir / "meteor-1.5.jar"

    command = [
        "java",
        "-Xmx2G",
        "-Dfile.encoding=UTF-8",
        "-jar",
        str(jar),
        "-",
        "-",
        "-stdio",
        "-l",
        "en",
        "-norm",
    ]

    with tempfile.TemporaryFile(mode="w+b") as errors:
        process = subprocess.Popen(
            command,
            cwd=str(jar.parent),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )

        def read_line():
            line = process.stdout.readline()

            if not line:
                errors.seek(0)
                message = errors.read().decode(
                    "utf-8", errors="replace"
                )
                raise RuntimeError(f"METEOR 提前退出：{message}")

            return line.strip()

        try:
            statistics = []

            for sample_id in references:
                parts = [
                    "SCORE",
                    *references[sample_id],
                    predictions[sample_id][0],
                ]
                process.stdin.write(" ||| ".join(parts) + "\n")
                process.stdin.flush()
                statistics.append(read_line())

            process.stdin.write(
                "EVAL ||| " + " ||| ".join(statistics) + "\n"
            )
            process.stdin.flush()

            scores = [
                float(read_line()) for _ in references
            ]
            overall_score = float(read_line())

            return overall_score, scores

        finally:
            process.kill()
            process.communicate()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--references", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    if shutil.which("java") is None:
        raise RuntimeError("找不到 Java，请先检查 java -version")

    reference_rows = read_records(args.references)
    prediction_rows = read_records(args.predictions)

    missing = sorted(
        reference_rows.keys() - prediction_rows.keys()
    )
    extra = sorted(
        prediction_rows.keys() - reference_rows.keys()
    )

    if missing or extra:
        raise ValueError(
            "预测与标注的 sample_id 不一致。"
            f"缺失示例：{missing[:5]}，多余示例：{extra[:5]}"
        )

    sample_ids = sorted(reference_rows)
    references = {}
    predictions = {}

    for sample_id in sample_ids:
        row = reference_rows[sample_id]
        values = row.get(
            "references",
            row.get("captions", row.get("caption")),
        )

        if isinstance(values, str):
            values = [values]

        if not isinstance(values, list) or not values:
            raise ValueError(f"缺少参考描述：{sample_id}")

        references[sample_id] = [
            clean_text(value) for value in values
        ]

        if any(not value for value in references[sample_id]):
            raise ValueError(f"参考描述为空：{sample_id}")

        predictions[sample_id] = [
            clean_text(prediction_rows[sample_id]["caption"])
        ]

    models = {
        row.get("model_name")
        for row in prediction_rows.values()
    }
    strategies = {
        row.get("decode_strategy")
        for row in prediction_rows.values()
    }

    if len(models) != 1 or len(strategies) != 1:
        raise ValueError(
            "同一次评测只能包含一种模型和一种解码策略"
        )

    print(
        f"已对齐 {len(sample_ids)} 条样本，开始 PTB 分词。",
        flush=True,
    )

    flat_text = []

    for sample_id in sample_ids:
        flat_text.extend(references[sample_id])
        flat_text.extend(predictions[sample_id])

    tokenized = iter(tokenize(flat_text))
    gts = {}
    res = {}

    for sample_id in sample_ids:
        gts[sample_id] = [
            next(tokenized)
            for _ in references[sample_id]
        ]
        res[sample_id] = [next(tokenized)]

    metrics = {}
    per_sample = {
        sample_id: {} for sample_id in sample_ids
    }

    print("计算 BLEU-1～4……", flush=True)
    bleu, bleu_samples = Bleu(4).compute_score(gts, res)

    for index in range(4):
        name = f"BLEU-{index + 1}"
        metrics[name] = float(bleu[index])

        for sample_id, value in zip(
            sample_ids, bleu_samples[index]
        ):
            per_sample[sample_id][name] = float(value)

    scorers = (
        ("ROUGE-L", Rouge()),
        ("CIDEr-D", Cider(n=4, sigma=6.0)),
    )

    for name, scorer in scorers:
        print(f"计算 {name}……", flush=True)
        score, scores = scorer.compute_score(gts, res)
        metrics[name] = float(score)

        for sample_id, value in zip(sample_ids, scores):
            per_sample[sample_id][name] = float(value)

    print("计算 METEOR……", flush=True)
    score, scores = compute_meteor(gts, res)
    metrics["METEOR"] = score

    for sample_id, value in zip(sample_ids, scores):
        per_sample[sample_id]["METEOR"] = value

    if not all(
        math.isfinite(value) for value in metrics.values()
    ):
        raise ValueError("总体指标出现非有限数值")

    summary = {
        "sample_count": len(sample_ids),
        "model_name": next(iter(models)),
        "decode_strategy": next(iter(strategies)),
        "tokenizer": (
            "COCO Stanford PTB lowercase and punctuation removal"
        ),
        "pycocoevalcap_version": importlib.metadata.version(
            "pycocoevalcap"
        ),
        "cider_implementation": (
            "pycocoevalcap Cider with clipping, "
            "sigma=6, native x10 scale"
        ),
        "document_frequency_source": (
            "all reference samples in this evaluation file"
        ),
        "references_sha256": hashlib.sha256(
            Path(args.references).read_bytes()
        ).hexdigest(),
        "predictions_sha256": hashlib.sha256(
            Path(args.predictions).read_bytes()
        ).hexdigest(),
        "metrics": metrics,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "metrics.json").write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    with (output_dir / "per_sample_scores.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for sample_id in sample_ids:
            result = {
                "sample_id": sample_id,
                "caption": predictions[sample_id][0],
                "references": references[sample_id],
                "scores": per_sample[sample_id],
            }
            handle.write(
                json.dumps(
                    result,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )

    print(
        json.dumps(summary, ensure_ascii=False, indent=2),
        flush=True,
    )
    print(f"结果已保存到 {output_dir.resolve()}")


if __name__ == "__main__":
    main()