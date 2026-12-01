"""检索测试：python scripts/search.py "问题" [--k 5] [--threshold 0.4]"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.embedder import embed_texts
from src.store import VectorIndex


def main() -> int:
    parser = argparse.ArgumentParser(description="向量检索测试")
    parser.add_argument("question")
    parser.add_argument("--index", default=str(ROOT / "data" / "index" / "demo"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    index = VectorIndex.load(args.index)
    query_vec = embed_texts([args.question])[0]
    results = index.search(query_vec, k=args.k, threshold=args.threshold)

    print(f"问题：{args.question}")
    print(f"命中 {len(results)} 块（索引共 {len(index.chunks)} 块）")
    for i, hit in enumerate(results, start=1):
        print(f"\n[{i}] score={hit['score']:.4f}  {hit['file']} 第 {hit['page']} 页")
        print(hit["text"][:200].replace("\n", " "))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
