import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from pdf_toc_cloud.processing import page_tree as tree
from pdf_toc_cloud.processing import pipeline
from pdf_toc_cloud.frontend import cli


def packet(rows):
    return json.dumps({"items": rows}, ensure_ascii=False)


class PageTreeTests(unittest.TestCase):
    def test_modes(self):
        parser = cli.build_parser()
        self.assertIsNone(parser.parse_args([]).mode)
        self.assertEqual(parser.parse_args(["--mode", "simple"]).mode, "simple")
        self.assertEqual(parser.parse_args(["--mode", "complex"]).mode, "complex")
        self.assertEqual(parser.parse_args(["--mode", "auto"]).mode, "auto")

    def test_chain_beyond_four(self):
        pages = [
            [[1,"Part #","Part I",None],[2,"Chapter #","Chapter 1",1],[3,"#.#","1.1",2]],
            [[1,"CHAPTER＃","Chapter 2",3],[2,"#.#","2.1",4],[3,"#.#.#","2.1.1",5]],
            [[1,"#.#.#","2.1.2",6],[2,"(#)","(a)",7],[3,"#、","一、",8]],
        ]
        rows, _ = tree.align([tree.parse_page(packet(p), i) for i,p in enumerate(pages,1)])
        self.assertEqual([r.level for r in rows], [1,2,3,2,3,4,4,5,6])

    def test_cycle_does_not_affect_independent_tree(self):
        raw = [[1,"A#","A1",1],[2,"B#","B1",2],[1,"B#","B2",3],[2,"A#","A2",4],
               [1,"第#篇","第一篇",5],[2,"第#章","第一章",5],[1,"第#章","第二章",6]]
        rows, audit = tree.align([tree.parse_page(packet(raw),1)])
        self.assertEqual([r.level for r in rows], [1,2,1,2,1,2,2])
        self.assertEqual([a["fallback"] for a in audit], [True]*4+[False]*3)

    def test_protocol_and_range_isolation(self):
        llm = Mock(side_effect=['{}',packet([[1,"Part #","Part I",None],[2,"Chapter #","Chapter 1",1]]),
                                packet([[1,"Chapter #","Chapter 1",1]])])
        items, meta = tree.recognize_pages([(2,None),(90,None)], [[2,2],[90,90]], llm, 1, None)
        self.assertEqual([i[0] for i in items], [1,2,1])
        self.assertEqual(meta["toc_phys_pages"], [2,2,90])
        self.assertIsNone(meta["alignment"][0]["printed"])

    def check_pdf(self, pages, expected):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "source.pdf"
            with pipeline.fitz.open() as doc:
                for _ in range(12):
                    doc.new_page(width=240, height=320)
                doc.save(src)
            spec = pipeline.BookSpec(str(src), 12, "PASS")
            pm = {"spans": [[[3, 12], [1, 10]]], "toc_candidates": [[1, 2]], "gaps": []}

            def vision(label, prompt, paths):
                return packet(pages[int(paths[0].stem.split("_")[-1]) - 1])

            with (
                patch.object(pipeline, "build_cloud_page_map", return_value=pm),
                patch.object(pipeline, "locate_toc_pages_across_gaps", return_value=([1, 2], [[1, 2]])),
            ):
                pipeline.run_pipeline(
                    spec,
                    out_pdf=root / "out.pdf",
                    work_dir=root / "work",
                    call_llm=vision,
                    pipeline_mode="complex",
                    max_workers=2,
                )
            with pipeline.fitz.open(root / "out.pdf") as doc:
                self.assertEqual(doc.get_toc(), expected)
            return json.loads((root / "work" / "toc_result.json").read_text(encoding="utf8"))

    def test_unnumbered_continuation(self):
        result = self.check_pdf([[[1,None,"经典力学",1],[2,None,"运动学",2]],
                                 [[1,None,"动力学",3],[2,None,"牛顿定律",4]]],
                                [[1,"经典力学",3],[2,"运动学",4],[1,"动力学",5],[2,"牛顿定律",6]])
        self.assertTrue(all(x["fallback"] for x in result["alignment"]))

    def test_mixed_book(self):
        result = self.check_pdf([[[1,"第#篇","第一篇",None],[2,"第#章","第一章",1]],
                                 [[1,"第#章","第二章",4],[2,None,"无编号  标题",5]]],
                                [[1,"第一篇",3],[2,"第一章",3],[2,"第二章",6],[3,"无编号  标题",7]])
        self.assertEqual([x["fallback"] for x in result["alignment"]],[False,False,False,True])
        self.assertIsNone(result["alignment"][0]["printed"])

    def test_empty_and_null_pages_discarded(self):
        self.assertEqual(tree.parse_page('{"items": null}', 1), [])
        self.assertEqual(tree.parse_page('{"items": []}', 1), [])
        self.assertEqual(tree.parse_page("null", 1), [])
        self.assertEqual(tree.parse_page("[]", 1), [])
        rows = tree.parse_page('{"items": [null, [], [1, "第#章", "第一章", 1]]}', 2)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].title, "第一章")

        llm = Mock(side_effect=['{"items": null}', packet([[1, "第#章", "第一章", 1]]), "null"])
        items, meta = tree.recognize_pages([(1, None), (2, None), (3, None)], [[1, 3]], llm, 1, None)
        self.assertEqual(items, [(1, "第一章", 1)])
        self.assertEqual(meta["empty_pages"], [1, 3])

    def test_malformed_non_toc_page_does_not_abort_valid_pages(self):
        bad_index = json.dumps({"items": [[1, None, "谱分解定理", 46, 47, 82]]}, ensure_ascii=False)
        llm = Mock(side_effect=[packet([[1, "第#章", "第一章", 1]]), bad_index, bad_index, bad_index])
        items, meta = tree.recognize_pages([(1, None), (325, None)], [[1, 1], [325, 325]], llm, 1, None)
        self.assertEqual(items, [(1, "第一章", 1)])
        self.assertEqual(meta["failed_pages"], [325])
        self.assertEqual(meta["empty_pages"], [325])

    def test_raw_prefix_normalization_and_cross_page_alignment(self):
        cases = {
            "第五章": "第#章",
            "第十二章": "第#章",
            "§ 1": "§#",
            "§6": "§#",
            "5.1": "#.#",
            "12.3": "#.#",
            "Part IV": "part#",
            "Part I": "part#",
            "Appendix A": "appendix#",
            "Appendix B": "appendix#",
            "附录A": "附录#",
            "(1)": "(#)",
            "（二）": "(#)",
            "(a)": "(#)",
            "A1": "a#",
            "A#": "a#",
            "前言": None,
            "符号表": None,
        }
        for raw, expected in cases.items():
            self.assertEqual(tree.normalize_pattern(raw), expected, raw)

        pages = [
            [
                [1, "第六章", "第六章 无界算子", 60],
                [2, "§ 5", "§ 5 自伴算子的扰动", 120],
                [3, "4.2", "4.2 判定准则", 108],
            ],
            [
                [1, "5.1", "5.1 稠定算子的扰动", 121],
                [1, "§6", "§6 收敛性", 141],
                [2, "6.1", "6.1 预解算子", 141],
            ],
        ]
        rows, _ = tree.align([tree.parse_page(packet(p), i) for i, p in enumerate(pages, 1)])
        self.assertEqual([r.level for r in rows], [1, 2, 3, 3, 2, 3])

    def test_unnumbered_child_inherits_promoted_parent_shift(self):
        pages = [
            [
                [1, "第六章", "第六章 无界算子", 60],
                [2, "§ 5", "§ 5 扰动", 120],
                [3, "5.1", "5.1 稠定算子", 121],
            ],
            [
                [1, "5.2", "5.2 自伴算子", 125],
                [2, None, "Bochner定理", 126],
                [2, None, "遍历定理", 128],
            ],
        ]
        rows, _ = tree.align([tree.parse_page(packet(p), i) for i, p in enumerate(pages, 1)])
        # On page 2, 5.2 is promoted from local 1 -> global 3, so its unnumbered children become 4 (not 2!)
        self.assertEqual([r.level for r in rows], [1, 2, 3, 3, 4, 4])

    def test_cycle_does_not_block_downstream_child_template(self):
        # A# and B# form a cycle, while #.#.# is a legitimate child below B#; #.#.# must still resolve cleanly.
        raw = [
            [1, "A1", "A1", 1],
            [2, "B1", "B1", 2],
            [1, "B2", "B2", 3],
            [2, "A2", "A2", 4],
            [3, "1.1.1", "1.1.1 子节", 5],
        ]
        rows, audit = tree.align([tree.parse_page(packet(raw), 1)])
        self.assertEqual(rows[-1].level, 3)
        self.assertFalse(audit[-1]["fallback"])
