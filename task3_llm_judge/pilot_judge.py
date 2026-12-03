"""中期试评：5 张验证集图片，A/B 的 greedy 描述，共 10 条。"""

import base64
import getpass
import hashlib
import io
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image, ImageOps


PROJECT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(r"D:\FoodLensData\prepared")
OUTPUT = PROJECT / "outputs/llm_judge/pilot_val_glm41v_v2"
MODEL = "glm-4.1v-thinking-flash"
ENDPOINT = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
SEED = 2026
SAMPLE_COUNT = 5

DIMENSIONS = (
    "semantic_correctness",
    "coverage",
    "hallucination",
    "fluency",
)

RUBRIC = Path(__file__).with_name("rubric_v2.txt").read_text(encoding="utf-8-sig")


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def index_rows(rows, label):
    result = {}
    for row in rows:
        sid = row["sample_id"]
        if sid in result:
            raise ValueError(f"{label} 出现重复编号：{sid}")
        result[sid] = row
    return result


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def append_jsonl(path, value):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")


def get_references(row):
    value = row.get("references", row.get("captions", row.get("caption")))
    if isinstance(value, str):
        value = [value]
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(x, str) or not x.strip() for x in value)
    ):
        raise ValueError(f"参考描述格式异常：{row['sample_id']}")
    return value


def encode_image(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((1024, 1024))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def validate_scores(scores):
    if not isinstance(scores, dict) or set(scores) != set(DIMENSIONS):
        raise ValueError("评分必须恰好包含四个指定维度")
    for dimension in DIMENSIONS:
        item = scores[dimension]
        if not isinstance(item, dict) or set(item) != {"score", "reason"}:
            raise ValueError(f"{dimension} 缺少 score/reason 或有额外字段")
        if type(item["score"]) is not int or not 1 <= item["score"] <= 5:
            raise ValueError(f"{dimension} 的分数不是 1～5 整数")
        if not isinstance(item["reason"], str) or not item["reason"].strip():
            raise ValueError(f"{dimension} 缺少有效理由")
    return scores


def parse_scores(content):
    if not isinstance(content, str) or not content.strip():
        raise ValueError("评审返回空正文")
    text = content.strip()
    if text.startswith("```") and text.endswith("```"):
        text = "\n".join(text.splitlines()[1:-1]).strip()
    return validate_scores(json.loads(text))


def call_api(key, payload):
    request = Request(
        ENDPOINT,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urlopen(request, timeout=180) as response:
        return json.loads(response.read().decode("utf-8"))


def main():
    sources = {
        "references": DATA_ROOT / "annotations/val.jsonl",
        "model_a": PROJECT / "outputs/model_a/validation_predictions.jsonl",
        "model_b": PROJECT / "outputs/model_b/validation_predictions_greedy.jsonl",
    }
    for path in sources.values():
        if not path.is_file():
            raise FileNotFoundError(f"找不到文件：{path}")

    refs = index_rows(read_jsonl(sources["references"]), "参考描述")
    predictions = {
        name: index_rows(read_jsonl(sources[name]), name)
        for name in ("model_a", "model_b")
    }

    if len(refs) != 1976:
        raise ValueError("验证集应包含 1976 个唯一编号")
    for name, rows in predictions.items():
        if set(rows) != set(refs):
            raise ValueError(f"{name} 的样本编号与验证集不一致")
        for row in rows.values():
            if row.get("decode_strategy") != "greedy":
                raise ValueError(f"{name} 包含非 greedy 结果")
            if not isinstance(row.get("caption"), str):
                raise ValueError(f"{name} 存在无效描述")

    rng = random.Random(SEED)
    sample_ids = rng.sample(sorted(refs), SAMPLE_COUNT)
    tasks = []

    for sid in sample_ids:
        image_path = DATA_ROOT / "images" / refs[sid]["image"]
        if not image_path.is_file():
            raise FileNotFoundError(f"找不到图片：{image_path}")
        for name in ("model_a", "model_b"):
            row = predictions[name][sid]
            tasks.append({
                "sample_id": sid,
                "source": name,
                "model_name": row["model_name"],
                "decode_strategy": "greedy",
                "caption": row["caption"],
                "references": get_references(refs[sid]),
                "image_path": str(image_path),
            })
    rng.shuffle(tasks)

    manifest = {
        "stage": "validation_pilot",
        "judge_model": MODEL,
        "endpoint": ENDPOINT,
        "seed": SEED,
        "sample_ids": sample_ids,
        "request_order": [
            [t["sample_id"], t["source"]] for t in tasks
        ],
        "source_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in sources.items()
        },
        "rubric_sha256": hashlib.sha256(RUBRIC.encode("utf-8")).hexdigest(),
        "max_tokens": 8192,
        "thinking": "model_default",
        "image_processing": "EXIF transpose; RGB; max side 1024; JPEG quality 90",
        "score_direction": "all dimensions: higher is better",
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous != manifest:
            raise ValueError(
                "已有结果的模型、提示词或输入文件发生变化。"
                "请先保留旧目录，并为新实验修改 OUTPUT 目录名称。"
            )
    else:
        save_json(manifest_path, manifest)

    (OUTPUT / "rubric.txt").write_text(RUBRIC, encoding="utf-8")
    score_path = OUTPUT / "scores.jsonl"
    results = read_jsonl(score_path) if score_path.exists() else []
    completed = set()
    expected = {(t["sample_id"], t["source"]) for t in tasks}

    for row in results:
        validate_scores(row["scores"])
        key = (row["sample_id"], row["source"])
        if key not in expected or key in completed:
            raise ValueError("已有评分文件包含重复或非本次试评的记录")
        if row["judge_model"] != MODEL:
            raise ValueError("已有评分的评审模型不一致")
        completed.add(key)

    print(f"共 {len(tasks)} 条，已完成 {len(completed)} 条。")
    print(f"结果保存位置：{OUTPUT}", flush=True)

    def write_summary():
        summary = {
            "stage": "validation_pilot",
            "judge_model": MODEL,
            "expected_count": len(tasks),
            "valid_count": len(results),
            "pending_count": len(tasks) - len(results),
            "models": {},
        }
        for name in ("model_a", "model_b"):
            rows = [r for r in results if r["source"] == name]
            summary["models"][name] = {
                "valid_count": len(rows),
                "mean_scores": {
                    dim: (
                        sum(r["scores"][dim]["score"] for r in rows) / len(rows)
                        if rows else None
                    )
                    for dim in DIMENSIONS
                },
            }
        save_json(OUTPUT / "summary.json", summary)
        return summary

    api_key = ""
    if len(completed) < len(tasks):
        api_key = os.environ.get("ZHIPU_API_KEY", "").strip()
        if not api_key:
            api_key = getpass.getpass(
                "请粘贴智谱 API Key（输入不显示），然后按回车："
            ).strip()
        if not api_key:
            raise ValueError("没有输入 API Key")

    try:
        for position, task in enumerate(tasks, start=1):
            key = (task["sample_id"], task["source"])
            if key in completed:
                continue

            print(
                f"[{position}/{len(tasks)}] "
                f"{task['sample_id']} / {task['source']}",
                flush=True,
            )

            # 送给评审的数据中不包含生成模型名称和解码策略。
            text = RUBRIC + "\n待评数据：\n" + json.dumps({
                "references": task["references"],
                "candidate_caption": task["caption"],
            }, ensure_ascii=False)

            payload = {
                "model": MODEL,
                "messages": [{
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": encode_image(Path(task["image_path"]))
                            },
                        },
                        {"type": "text", "text": text},
                    ],
                }],
                "max_tokens": 8192,
                "stream": False,
            }

            succeeded = False
            for attempt in range(1, 4):
                try:
                    response = call_api(api_key, payload)
                    append_jsonl(OUTPUT / "raw_responses.jsonl", {
                        "sample_id": task["sample_id"],
                        "source": task["source"],
                        "attempt": attempt,
                        "response": response,
                    })
                    choice = response["choices"][0]
                    if choice.get("finish_reason") == "length":
                        raise ValueError("回复达到长度上限，不作为有效评分")
                    scores = parse_scores(choice["message"].get("content"))
                    record = {
                        **task,
                        "judge_model": MODEL,
                        "returned_model": response.get("model"),
                        "request_id": response.get("id"),
                        "scores": scores,
                        "usage": response.get("usage"),
                        "timestamp": datetime.now().isoformat(),
                    }
                    append_jsonl(score_path, record)
                    results.append(record)
                    completed.add(key)
                    write_summary()
                    print("  评分及 JSON 校验通过", flush=True)
                    succeeded = True
                    break

                except HTTPError as error:
                    detail = error.read().decode("utf-8", errors="replace")
                    message = f"HTTP {error.code}: {detail}"
                    retryable = error.code in (429, 500, 502, 503, 504)
                except (URLError, TimeoutError, OSError) as error:
                    message = str(error)
                    retryable = True
                except (ValueError, KeyError, IndexError, TypeError) as error:
                    message = f"输出解析失败：{error}"
                    retryable = True

                message = message.replace(api_key, "[密钥已隐藏]")
                append_jsonl(OUTPUT / "errors.jsonl", {
                    "sample_id": task["sample_id"],
                    "source": task["source"],
                    "attempt": attempt,
                    "error": message,
                })
                print(" ", message, flush=True)

                if not retryable or attempt == 3:
                    break
                delay = 30 * attempt
                print(f"  等待 {delay} 秒后重试……", flush=True)
                time.sleep(delay)

            if not succeeded:
                print(
                    "\n此条仍未成功，暂停整批。已有评分已保存，"
                    "再次运行同一命令可继续未完成的条目。",
                    flush=True,
                )
                break
            time.sleep(3)

    except KeyboardInterrupt:
        print("\n已停止，已完成的评分保留。")
    finally:
        summary = write_summary()
        print("\n当前汇总：")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"\n结果目录：{OUTPUT}")
        print("这次是小批量流程验证，不用于判断模型总体优劣。")


if __name__ == "__main__":
    main()