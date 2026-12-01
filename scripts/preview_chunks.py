"""预览解析与切块效果：python scripts/preview_chunks.py data/docs/某个文件.pdf"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.chunker import chunk_pages
from src.loader import load_pages


def main() -> int:
    if len(sys.argv) < 2:
        print("用法：python scripts/preview_chunks.py <文件路径> [块大小] [重叠]")
        return 1
    path = Path(sys.argv[1])
    if not path.exists():
        print("文件不存在：", path)
        return 1
    size = int(sys.argv[2]) if len(sys.argv) > 2 else config.CHUNK_SIZE
    overlap = int(sys.argv[3]) if len(sys.argv) > 3 else config.CHUNK_OVERLAP

    pages = load_pages(path.name, path.read_bytes())
    chunks = chunk_pages(pages, size=size, overlap=overlap)
    print(f"文件：{path.name}")
    print(f"页数：{len(pages)}，块数：{len(chunks)}，块大小：{size}，重叠：{overlap}")

    for i, chunk in enumerate(chunks[:3], start=1):
        print(f"\n--- 第 {i} 块（{chunk['file']} 第 {chunk['page']} 页，{len(chunk['text'])} 字）---")
        print(chunk["text"][:300])
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
