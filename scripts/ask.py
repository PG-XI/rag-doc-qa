"""命令行问答：python scripts/ask.py "问题" [--k 5] [--threshold 0.4]"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config
from src.rag import answer_stream
from src.store import VectorIndex


def main() -> int:
    parser = argparse.ArgumentParser(description="命令行 RAG 问答")
    parser.add_argument("question")
    parser.add_argument("--index", default=str(ROOT / "data" / "index" / "demo"))
    parser.add_argument("--k", type=int, default=config.TOP_K)
    parser.add_argument("--threshold", type=float, default=config.SCORE_THRESHOLD)
    args = parser.parse_args()

    index = VectorIndex.load(args.index)
    result = answer_stream(args.question, index, k=args.k, threshold=args.threshold)

    print(f"问题：{args.question}")
    if result["rewritten"] != args.question:
        print(f"检索用问题：{result['rewritten']}")
    print("\n回答：")
    for token in result["stream"]:
        print(token, end="", flush=True)
    print()

    if result["refused"]:
        print("\n（未检索到足够相关的资料，已拒答）")
    for i, hit in enumerate(result["citations"], start=1):
        print(f"[{i}] {hit['file']} 第 {hit['page']} 页（相似度 {hit['score']:.4f}）")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
