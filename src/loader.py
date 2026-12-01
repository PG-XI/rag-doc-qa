"""把上传的文件解析成带来源信息的文字页：{text, file, page}。"""

import re
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

from src import config

SUPPORTED_SUFFIXES = {".pdf", ".md", ".markdown", ".txt"}


def clean_text(text: str) -> str:
    text = text.replace("　", " ").replace("\xa0", " ")
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(line for line in lines if line)
    return re.sub(r"[ \t]+", " ", text)


def load_pages(filename: str, data: bytes) -> list[dict]:
    """返回 [{text, file, page}]。file 保留原文件名，page 从 1 开始。"""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"不支持的文件类型 {suffix}，请上传 PDF / MD / TXT 文件。")
    if suffix == ".pdf":
        return _load_pdf(filename, data)
    text = clean_text(data.decode("utf-8", errors="replace"))
    if not text:
        raise ValueError(f"{filename} 没有读到任何文字。")
    return [{"text": text, "file": filename, "page": 1}]


def _load_pdf(filename: str, data: bytes) -> list[dict]:
    try:
        reader = PdfReader(BytesIO(data))
    except Exception as e:
        raise ValueError(f"{filename} 不是有效的 PDF：{e}") from e

    if len(reader.pages) > config.MAX_PDF_PAGES:
        raise ValueError(
            f"{filename} 有 {len(reader.pages)} 页，超过上限 {config.MAX_PDF_PAGES} 页。"
        )

    pages = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if text:
            pages.append({"text": text, "file": filename, "page": page_no})
    if not pages:
        raise ValueError(f"{filename} 没有提取到文字，可能是扫描版 PDF（暂不支持 OCR）。")
    return pages
