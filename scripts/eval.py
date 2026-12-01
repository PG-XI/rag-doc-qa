"""20 题评测：检索命中率@5、拒答准确率、回答率与延迟。

用法：
  python scripts/eval.py --no-llm   # 只测检索，不花 token
  python scripts/eval.py            # 检索 + 端到端生成
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config
from src.embedder import embed_texts
from src.rag import REFUSAL_TEXT, answer_stream
from src.store import VectorIndex


def retrieval_hit(hits: list[dict], item: dict) -> bool:
    same_doc = [h for h in hits if h["file"] == item["doc"]]
    if not same_doc:
        return False
    text = "".join(h["text"] for h in same_doc)
    return all(keyword in text for keyword in item["keywords"])


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(p / 100 * (len(ordered) - 1))))
    return ordered[idx]


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG 评测")
    parser.add_argument("--index", default=str(ROOT / "data" / "index" / "demo"))
    parser.add_argument("--questions", default=str(ROOT / "data" / "eval" / "questions.json"))
    parser.add_argument("--k", type=int, default=config.TOP_K)
    parser.add_argument("--threshold", type=float, default=config.SCORE_THRESHOLD)
    parser.add_argument("--no-llm", action="store_true", help="只测检索，不调用生成模型")
    args = parser.parse_args()

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    index = VectorIndex.load(args.index)
    query_vectors = embed_texts([q["question"] for q in questions])

    rows = []
    for item, vec in zip(questions, query_vectors):
        hits = index.search(vec, k=args.k, threshold=None)
        row = {
            "id": item["id"],
            "question": item["question"],
            "answerable": item["answerable"],
            "top1_file": hits[0]["file"] if hits else "",
            "top1_score": hits[0]["score"] if hits else 0.0,
            "hit@5": retrieval_hit(hits, item) if item["answerable"] else None,
        }

        if not args.no_llm:
            start = time.perf_counter()
            result = answer_stream(
                item["question"], index, history=[], k=args.k, threshold=args.threshold
            )
            ttft = None
            parts = []
            for token in result["stream"]:
                if ttft is None:
                    ttft = time.perf_counter() - start
                parts.append(token)
            total = time.perf_counter() - start
            answer = "".join(parts)
            refused = result["refused"] or REFUSAL_TEXT in answer
            row.update(
                refused=refused,
                ttft=round(ttft or 0.0, 2),
                total=round(total, 2),
                answer=answer[:300],
            )

        rows.append(row)
        if item["answerable"]:
            flag = "命中" if row["hit@5"] else "未命中"
            extra = ""
            if not args.no_llm:
                extra = f"，{'拒答' if row['refused'] else '已回答'}"
            print(f"[{item['id']:>2}] {flag}（top1 {row['top1_score']:.3f}）{extra}  {item['question']}")
        else:
            extra = ""
            if not args.no_llm:
                extra = f"，{'正确拒答' if row['refused'] else '未拒答'}"
            print(f"[{item['id']:>2}] 超范围题{extra}  {item['question']}")

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    hit_count = sum(1 for r in answerable if r["hit@5"])
    report = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "documents": sorted({h["file"] for h in index.chunks}),
        "chunks": len(index.chunks),
        "k": args.k,
        "threshold": args.threshold,
        "hit@5": f"{hit_count}/{len(answerable)}",
        "hit@5_rate": round(hit_count / len(answerable), 4),
    }

    print("\n===== 评测结果 =====")
    print(f"知识库：{report['documents']}，共 {report['chunks']} 块")
    print(f"检索命中率@5：{report['hit@5']}（{report['hit@5_rate']:.1%}）")

    if not args.no_llm:
        refused_ok = sum(1 for r in unanswerable if r["refused"])
        answered_ok = sum(1 for r in answerable if not r["refused"])
        totals = [r["total"] for r in rows]
        report.update(
            refusal_accuracy=f"{refused_ok}/{len(unanswerable)}",
            answer_rate=f"{answered_ok}/{len(answerable)}",
            latency_p50=round(percentile(totals, 50), 2),
            latency_p95=round(percentile(totals, 95), 2),
        )
        print(f"超范围拒答准确率：{report['refusal_accuracy']}")
        print(f"可答问题回答率：{report['answer_rate']}")
        print(f"端到端延迟 P50：{report['latency_p50']} s，P95：{report['latency_p95']} s")

    out_dir = ROOT / "data" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps({"summary": report, "details": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n详细结果已保存：{out_dir / 'report.json'}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
