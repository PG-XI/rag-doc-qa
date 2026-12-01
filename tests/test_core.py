"""不依赖网络的单元测试：切块、索引、加载、Prompt 组装。"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.chunker import chunk_pages
from src.loader import load_pages
from src.rag import format_context
from src.store import VectorIndex


class ChunkerTest(unittest.TestCase):
    def test_chunk_lengths_and_overlap(self):
        pages = [{"text": "字" * 1000, "file": "a.md", "page": 3}]
        chunks = chunk_pages(pages, size=500, overlap=80)
        self.assertEqual(len(chunks), 3)
        self.assertEqual([len(c["text"]) for c in chunks], [500, 500, 160])
        self.assertEqual(chunks[0]["text"][-80:], chunks[1]["text"][:80])
        self.assertTrue(all(c["file"] == "a.md" and c["page"] == 3 for c in chunks))

    def test_tiny_page_is_dropped(self):
        pages = [{"text": "太短", "file": "a.txt", "page": 1}]
        self.assertEqual(chunk_pages(pages), [])

    def test_invalid_params(self):
        with self.assertRaises(ValueError):
            chunk_pages([], size=0)
        with self.assertRaises(ValueError):
            chunk_pages([], size=100, overlap=100)


class LoaderTest(unittest.TestCase):
    def test_markdown(self):
        pages = load_pages("说明.md", "你好，世界。".encode("utf-8"))
        self.assertEqual(pages, [{"text": "你好，世界。", "file": "说明.md", "page": 1}])

    def test_unsupported_suffix(self):
        with self.assertRaises(ValueError):
            load_pages("a.docx", b"xxx")


class StoreTest(unittest.TestCase):
    def setUp(self):
        vectors = np.array([[1.0, 0.0], [0.0, 1.0], [0.8, 0.6]], dtype=np.float32)
        self.chunks = [
            {"text": "苹果", "file": "a.md", "page": 1},
            {"text": "香蕉", "file": "b.md", "page": 2},
            {"text": "苹果派", "file": "c.md", "page": 3},
        ]
        self.index = VectorIndex(vectors, self.chunks)

    def test_search_order(self):
        hits = self.index.search(np.array([1.0, 0.0]), k=2)
        self.assertEqual([h["text"] for h in hits], ["苹果", "苹果派"])
        self.assertGreater(hits[0]["score"], hits[1]["score"])

    def test_search_threshold(self):
        self.assertEqual(self.index.search(np.array([0.0, 1.0]), k=3, threshold=0.9)[0]["text"], "香蕉")
        self.assertEqual(len(self.index.search(np.array([0.0, 1.0]), k=3, threshold=0.99)), 1)

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.index.save(tmp)
            loaded = VectorIndex.load(tmp)
            self.assertEqual(loaded.chunks, self.chunks)
            np.testing.assert_allclose(loaded.vectors, self.index.vectors)

    def test_mismatched_lengths_rejected(self):
        with self.assertRaises(ValueError):
            VectorIndex(np.zeros((2, 3)), [self.chunks[0]])


class PromptTest(unittest.TestCase):
    def test_context_numbering(self):
        hits = [
            {"text": "第一段", "file": "a.pdf", "page": 1, "score": 0.9},
            {"text": "第二段", "file": "a.pdf", "page": 2, "score": 0.8},
        ]
        ctx = format_context(hits)
        self.assertIn("[1] 来源：a.pdf 第 1 页", ctx)
        self.assertIn("[2] 来源：a.pdf 第 2 页", ctx)
        self.assertIn("第二段", ctx)


if __name__ == "__main__":
    unittest.main()
