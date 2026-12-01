"""D1 冒烟测试：确认两家的 Key 可用、拿到真实模型名、跑通流式与向量化。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import OpenAI

from src import config

CANDIDATES = ["deepseek-chat", "deepseek-flash", "deepseek-reasoner"]


def mask(key: str) -> str:
    return f"{key[:6]}...{key[-4:]}" if len(key) > 12 else "（未设置）"


def main() -> int:
    print("== 1. 配置检查 ==")
    print("DeepSeek Key   :", mask(config.DEEPSEEK_API_KEY))
    print("SiliconFlow Key:", mask(config.SILICONFLOW_API_KEY))
    if not config.DEEPSEEK_API_KEY or not config.SILICONFLOW_API_KEY:
        print("\n请先在 D:\\rag-doc-qa\\.env 里填入两个 Key，再运行本脚本。")
        return 1

    ds = OpenAI(api_key=config.DEEPSEEK_API_KEY, base_url=config.DEEPSEEK_BASE_URL)
    sf = OpenAI(api_key=config.SILICONFLOW_API_KEY, base_url=config.SILICONFLOW_BASE_URL)

    print("\n== 2. DeepSeek 模型探测 ==")
    model_ids: list[str] = []
    try:
        model_ids = [m.id for m in ds.models.list().data]
        print("接口返回的模型：", ", ".join(model_ids) if model_ids else "（空）")
    except Exception as e:
        print("获取模型列表失败：", e)

    candidates = []
    if config.DEEPSEEK_MODEL:
        candidates.append(config.DEEPSEEK_MODEL)
    candidates += [m for m in model_ids if m not in candidates]
    candidates += [m for m in CANDIDATES if m not in candidates]

    working = None
    for model in candidates:
        try:
            ds.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "回复“ok”"}],
                max_tokens=10,
                temperature=0,
            )
            working = model
            print(f"可用对话模型：{model}")
            break
        except Exception as e:
            print(f"模型 {model} 不可用：{str(e)[:120]}")

    if not working:
        print("\n没有找到可用对话模型，请把报错发给我。")
        return 1

    print(f"\n== 3. DeepSeek 流式测试（{working}）==")
    try:
        stream = ds.chat.completions.create(
            model=working,
            messages=[{"role": "user", "content": "用一句话介绍你自己"}],
            stream=True,
            max_tokens=100,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                print(chunk.choices[0].delta.content, end="", flush=True)
        print()
    except Exception as e:
        print("流式调用失败：", e)
        return 1

    print("\n== 4. 硅基流动向量化测试 ==")
    try:
        r = sf.embeddings.create(model=config.EMBED_MODEL, input=["这是一次向量化测试。"])
        vec = r.data[0].embedding
        print(f"模型：{config.EMBED_MODEL}，维度：{len(vec)}，前 3 维：{[round(x, 4) for x in vec[:3]]}")
    except Exception as e:
        print("向量化失败：", e)
        return 1

    print(f"\n全部通过。请把以下模型名写入 .env：\nDEEPSEEK_MODEL={working}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
