"""基于 numpy 的余弦相似度向量索引：建库、保存、加载、检索。"""

import json
from pathlib import Path

import numpy as np


class VectorIndex:
    def __init__(self, vectors: np.ndarray, chunks: list[dict]):
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.chunks = chunks
        if len(self.vectors) != len(self.chunks):
            raise ValueError("向量数量与文档块数量不一致。")

    @classmethod
    def build(cls, chunks: list[dict], embed_fn) -> "VectorIndex":
        vectors = embed_fn([c["text"] for c in chunks])
        return cls(vectors, chunks)

    def search(self, query_vec, k: int = 5, threshold: float | None = None) -> list[dict]:
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(q))
        if norm == 0:
            return []
        scores = self.vectors @ (q / norm)
        order = np.argsort(-scores)[:k]
        results = []
        for idx in order:
            score = float(scores[int(idx)])
            if threshold is not None and score < threshold:
                continue
            row = dict(self.chunks[int(idx)])
            row["score"] = round(score, 4)
            results.append(row)
        return results

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / "vectors.npz", vectors=self.vectors)
        (directory / "chunks.json").write_text(
            json.dumps(self.chunks, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: str | Path) -> "VectorIndex":
        directory = Path(directory)
        vectors_path = directory / "vectors.npz"
        chunks_path = directory / "chunks.json"
        if not vectors_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(f"索引不完整：{directory}")
        vectors = np.load(vectors_path)["vectors"]
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        return cls(vectors, chunks)
