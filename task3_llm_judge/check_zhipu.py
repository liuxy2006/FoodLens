"""测试 GLM-4.1V-Thinking-Flash 的图片输入接口。"""

import base64
import getpass
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


MODEL = "glm-4.1v-thinking-flash"


def main():
    image_path = Path(
        r"D:\FoodLensData\prepared\images\val\AEbleflaesk_0006.jpg"
    )
    if not image_path.is_file():
        raise FileNotFoundError(f"找不到图片：{image_path}")

    api_key = os.environ.get("ZHIPU_API_KEY", "").strip()
    if not api_key:
        api_key = getpass.getpass(
            "请粘贴智谱 API Key（输入不显示），然后按回车："
        ).strip()
    if not api_key:
        raise ValueError("没有输入 API Key")

    image_base64 = base64.b64encode(
        image_path.read_bytes()
    ).decode("ascii")

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": image_base64},
                    },
                    {
                        "type": "text",
                        "text": (
                            "请用两三句中文描述图片中能直接看到的食物、"
                            "颜色和摆放情况。不能确定的食材请说明不确定，"
                            "不要推测重量、热量或营养数值。"
                        ),
                    },
                ],
            }
        ],
        "max_tokens": 8192,
        "stream": False,
    }

    request = Request(
        "https://open.bigmodel.cn/api/paas/v4/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    print(f"当前模型：{MODEL}")
    print("正在发送一张验证集图片，请等待……", flush=True)

    try:
        with urlopen(request, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        print(f"接口返回错误：HTTP {error.code}")
        print(detail.replace(api_key, "[密钥已隐藏]"))
        return
    except (URLError, TimeoutError, OSError) as error:
        print(f"网络连接失败或请求超时：{error}")
        return
    except (ValueError, UnicodeError):
        print("接口返回内容不是有效的 JSON。")
        return

    output = (
        Path(__file__).resolve().parents[1]
        / "outputs"
        / "llm_judge"
        / "check_zhipu_41v_response.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    choices = result.get("choices", [])
    if not choices:
        print("接口没有返回有效的 choices：")
        print(
            json.dumps(result, ensure_ascii=False, indent=2)
            .replace(api_key, "[密钥已隐藏]")
        )
        print(f"原始回复已保存到：{output}")
        return

    choice = choices[0]
    content = choice.get("message", {}).get("content")

    if not content:
        print("接口返回了空正文，结束原因：", choice.get("finish_reason"))
        print(f"原始回复已保存到：{output}")
        return

    print("\n模型回复：")
    print(content)

    if choice.get("finish_reason") == "length":
        print("\n回复达到长度上限，可能不完整。")
    else:
        print("\n图片接口调用成功。")

    print(f"回复已保存到：{output}")


if __name__ == "__main__":
    main()