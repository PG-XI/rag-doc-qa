"""批量建索引：python scripts/build_index.py"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config
from src.chunker import chunk_pages
from src.embedder import embed_texts
from src.loader import SUPPORTED_SUFFIXES, load_pages
from src.store import VectorIndex


def main() -> int:
    parser = argparse.ArgumentParser(description="从文档目录构建向量索引")
    parser.add_argument("--dir", default=str(ROOT / "data" / "docs"), help="文档目录")
    parser.add_argument("--out", default=str(ROOT / "data" / "index" / "demo"), help="索引输出目录")
    parser.add_argument("--size", type=int, default=config.CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP)
    args = parser.parse_args()

    docs_dir = Path(args.dir)
    files = sorted(
        p for p in docs_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )
    if not files:
        print(f"{docs_dir} 下没有可用的文档。")
        return 1

    pages: list[dict] = []
    for path in files:
        try:
            pages += load_pages(path.name, path.read_bytes())
            print(f"已解析：{path.name}")
        except ValueError as e:
            print(f"跳过：{e}")
    if not pages:
        print("所有文档都解析失败，未生成索引。")
        return 1

    chunks = chunk_pages(pages, size=args.size, overlap=args.overlap)
    print(f"共 {len(files)} 个文档、{len(pages)} 页、{len(chunks)} 个块，开始向量化……")
    index = VectorIndex.build(chunks, embed_texts)
    index.save(args.out)
    print(f"索引已保存到 {args.out}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
