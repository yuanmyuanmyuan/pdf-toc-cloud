import sys
import unittest
from pathlib import Path

from pdf_toc_cloud.frontend.reporting import _safe_dir_name, book_work_dir, output_pdf_path


class PathSafetyTests(unittest.TestCase):
    def test_trailing_space_in_pdf_stem_is_stripped_for_work_dir(self) -> None:
        out_root = Path("F:/test_out")
        work_dir = book_work_dir(out_root, "心理学与生活（第19版） (理查德·格里格) .pdf")
        self.assertFalse(work_dir.name.endswith(" "))
        self.assertEqual(work_dir.name, "心理学与生活（第19版） (理查德·格里格)")
        self.assertEqual(output_pdf_path(out_root, "sub/demo.pdf"), out_root / "demo.pdf")

    def test_trailing_dots_and_spaces_stripped(self) -> None:
        self.assertEqual(_safe_dir_name("book title . "), "book title")
        self.assertEqual(_safe_dir_name("   ...  "), "untitled")

    def test_cli_import_does_not_load_tkinter(self) -> None:
        import pdf_toc_cloud.frontend.cli  # noqa: F401

        self.assertNotIn("tkinter", sys.modules)


if __name__ == "__main__":
    unittest.main()
