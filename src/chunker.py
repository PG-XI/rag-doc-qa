"""把页文字切成有重叠的小块，块里保留文件名与页码。"""

MIN_CHUNK_CHARS = 20


def chunk_pages(
    pages: list[dict],
    size: int = 500,
    overlap: int = 80,
) -> list[dict]:
    """按字符数切块。size 为每块目标长度，overlap 为相邻块的重叠字数。"""
    if size <= 0:
        raise ValueError("块大小必须大于 0。")
    if overlap < 0 or overlap >= size:
        raise ValueError("重叠必须大于等于 0 且小于块大小。")

    step = size - overlap
    chunks = []
    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            end = min(len(text), start + size)
            piece = text[start:end].strip()
            if len(piece) >= MIN_CHUNK_CHARS:
                chunks.append({"text": piece, "file": page["file"], "page": page["page"]})
            if end >= len(text):
                break
            start += step
    return chunks
