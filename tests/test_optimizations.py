from pathlib import Path
import tempfile
import unittest

try:
    import pymupdf as fitz
except ImportError:
    import fitz  # type: ignore[no-redef]

from pdf_toc_cloud.core.models import TocEntry
from pdf_toc_cloud.processing.llm_client import image_to_data_url
from pdf_toc_cloud.processing.toc_apply import apply_toc, parse_toc_markdown
from pdf_toc_cloud.processing.toc_recognition import (
    apply_toc_patches,
    pre_normalize_entries,
)


class Stage2PatchAndNormalizationTests(unittest.TestCase):
    def test_pre_normalize_merges_wraps_and_aligns_groups(self):
        groups = [
            (
                7,
                8,
                [
                    TocEntry(1, "第1单元 牛顿革命", None),
                    TocEntry(1, "第1章 物理学", 1),
                    TocEntry(2, "1.1 能量", 2),
                    TocEntry(3, "1.1.1 伽利略关于落体运动的想法与", None),
                    TocEntry(4, "亚里士多德的想法有何不同？", 34),
                ],
            ),
            (
                9,
                10,
                [
                    TocEntry(1, "第2章 运动的描述", 40),
                    TocEntry(1, "2.1 平均速率", 41),
                    TocEntry(2, "2.1.1 定义", 42),
                    TocEntry(1, "小结", 45),
                    TocEntry(1, "第 5 章", 135),
                    TocEntry(2, "自然资源地理", 135),
                ],
            ),
        ]
        normalized = pre_normalize_entries(groups)
        self.assertEqual(
            normalized,
            [
                TocEntry(1, "第1单元 牛顿革命", None),
                TocEntry(2, "第1章 物理学", 1),
                TocEntry(3, "1.1 能量", 2),
                TocEntry(4, "1.1.1 伽利略关于落体运动的想法与亚里士多德的想法有何不同？", 34),
                TocEntry(2, "第2章 运动的描述", 40),
                TocEntry(3, "2.1 平均速率", 41),
                TocEntry(4, "2.1.1 定义", 42),
                TocEntry(3, "小结", 45),
                TocEntry(2, "第 5 章 自然资源地理", 135),
            ],
        )

    def test_apply_toc_patches_handles_move_delete_update_merge_and_relevel(self):
        entries = [
            TocEntry(1, "噪声书名", 1),
            TocEntry(1, "第12章 环境", 433),
            TocEntry(2, "12.5 动植物", 453),
            TocEntry(1, "第13章 区域", 473),
            TocEntry(2, "13.1 性质", 473),
            TocEntry(2, "12.6 固体废物", 459),
            TocEntry(3, "城市垃圾", 459),
            TocEntry(2, "13.2 结", None),
            TocEntry(3, "构", 476),
        ]
        patches = [
            {"op": "delete", "ids": [1]},
            {"op": "move", "from": 6, "to": 7, "after": 3},
            {"op": "merge_prev", "id": 9},
            {"op": "update", "id": 2, "title": "第12章 人类对环境的影响"},
        ]
        patched = apply_toc_patches(entries, patches)
        self.assertEqual(
            patched,
            [
                TocEntry(1, "第12章 人类对环境的影响", 433),
                TocEntry(2, "12.5 动植物", 453),
                TocEntry(2, "12.6 固体废物", 459),
                TocEntry(3, "城市垃圾", 459),
                TocEntry(1, "第13章 区域", 473),
                TocEntry(2, "13.1 性质", 473),
                TocEntry(2, "13.2 结构", 476),
            ],
        )

    def test_pipe_separator_parses_in_toc_apply(self):
        with tempfile.TemporaryDirectory() as tmp:
            md = Path(tmp) / "toc.md"
            md.write_text(
                "第1篇 总论\n  第1章 绪论 | 1\n    1.1 背景 | 2\n",
                encoding="utf-8",
            )
            items = parse_toc_markdown(md)
        self.assertEqual(items, [(1, "第1篇 总论", 1), (2, "第1章 绪论", 1), (3, "1.1 背景", 2)])

    def test_preface_before_chapter1_clamped_to_front_matter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "book.pdf"
            out = root / "book_out.pdf"
            with fitz.open() as doc:
                for _ in range(60):
                    doc.new_page(width=200, height=300)
                doc.save(src)
            toc_items = [
                (1, "前言", 20),
                (1, "第1章 绪论", 3),
                (2, "1.1 概念", 4),
            ]
            apply_toc(src, toc_items, out, offset=23, page_map_path=None)
            with fitz.open(out) as doc:
                written = doc.get_toc()
        self.assertEqual(written, [[1, "前言", 20], [1, "第1章 绪论", 26], [2, "1.1 概念", 27]])

    def test_image_to_data_url_uses_jpeg_when_smaller(self):
        with tempfile.TemporaryDirectory() as tmp:
            png_path = Path(tmp) / "sample.png"
            with fitz.open() as doc:
                page = doc.new_page(width=400, height=600)
                for i in range(25):
                    page.draw_rect(
                        fitz.Rect(10, 10 + i * 20, 380, 25 + i * 20),
                        color=(0.1 * (i % 9), 0.2, 0.7),
                        fill=(0.2, 0.1 * (i % 8), 0.5),
                    )
                page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False).save(png_path)
            url = image_to_data_url(png_path)
        self.assertTrue(url.startswith("data:image/jpeg;base64,") or url.startswith("data:image/png;base64,"))


if __name__ == "__main__":
    unittest.main()
