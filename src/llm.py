"""DeepSeek 对话封装：流式生成与一次性补全。"""

from collections.abc import Generator

from openai import OpenAI

from src import config

_client = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        if not config.DEEPSEEK_API_KEY:
            raise RuntimeError("未配置 DEEPSEEK_API_KEY，请检查 .env 或应用 Secrets。")
        _client = OpenAI(api_key=config.DEEPSEEK_API_KEY, base_url=config.DEEPSEEK_BASE_URL)
    return _client


def _check_model() -> str:
    if not config.DEEPSEEK_MODEL:
        raise RuntimeError("未配置 DEEPSEEK_MODEL，请先运行 scripts/smoke_test.py 确认模型名。")
    return config.DEEPSEEK_MODEL


def chat_stream(
    messages: list[dict],
    temperature: float = config.TEMPERATURE,
    max_tokens: int = config.MAX_TOKENS,
) -> Generator[str, None, None]:
    stream = get_client().chat.completions.create(
        model=_check_model(),
        messages=messages,
        stream=True,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def complete(
    messages: list[dict],
    temperature: float = 0.0,
    max_tokens: int = 200,
) -> str:
    resp = get_client().chat.completions.create(
        model=_check_model(),
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return (resp.choices[0].message.content or "").strip()
