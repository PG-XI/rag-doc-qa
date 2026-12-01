"""调用硅基流动的 bge-m3 把文本转成归一化向量。"""

import time

import numpy as np
from openai import OpenAI

from src import config

_client = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        if not config.SILICONFLOW_API_KEY:
            raise RuntimeError("未配置 SILICONFLOW_API_KEY，请检查 .env 或应用 Secrets。")
        _client = OpenAI(
            api_key=config.SILICONFLOW_API_KEY,
            base_url=config.SILICONFLOW_BASE_URL,
        )
    return _client


def embed_texts(texts: list[str], batch_size: int = 32, max_retries: int = 5) -> np.ndarray:
    """返回形状为 (N, D) 的 float32 数组，每行已做 L2 归一化。"""
    if not texts:
        raise ValueError("没有需要向量化的文本。")

    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        for attempt in range(max_retries):
            try:
                resp = get_client().embeddings.create(model=config.EMBED_MODEL, input=batch)
                vectors.extend(item.embedding for item in sorted(resp.data, key=lambda d: d.index))
                break
            except Exception as e:
                if attempt == max_retries - 1:
                    raise
                wait = 2 ** attempt
                print(f"向量化失败，{wait} 秒后重试（{str(e)[:100]}）")
                time.sleep(wait)

    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms
