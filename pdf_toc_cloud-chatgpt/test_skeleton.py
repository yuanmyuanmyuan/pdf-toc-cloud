import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
locator = importlib.import_module(ROOT.name + ".processing.cloud_locator")
models = importlib.import_module(ROOT.name + ".core.models")
pipeline = importlib.import_module(ROOT.name + ".processing.pipeline")


triage = importlib.import_module(ROOT.name + ".entry.triage")


class SkeletonTests(unittest.TestCase):
    def build(self, n, read, **options):
        seen = set()
        def probe(path, pages, *args, **kwargs):
            self.assertFalse(seen.intersection(pages))
            seen.update(pages)
            return {p: read(p) for p in pages}
        with patch.object(locator, "_probe_pages_batch", probe):
            pm = locator.build_cloud_page_map(Path("mock"), n, ROOT, None, **options)
        self.assertTrue({1, n} <= seen)
        self.assertNotIn("offset", pm)
        return pm

    def test_edges_and_continued_numbering(self):
        pm = self.build(500, lambda p: p + 400 if 15 <= p <= 491 else None)
        self.assertEqual(pm["spans"], [[[15, 491], [415, 891]]])
        self.assertEqual(pm["physical_gaps"], [[1, 14], [492, 500]])
        self.assertEqual(pm["toc_candidates"], [[1, 14]])
        self.assertLess(pm["observed_count"], 500)

    def test_missing_and_insert(self):
        def read(p):
            if p <= 40:
                return p
            if p <= 110:
                return p + 2
            if p <= 113:
                return None
            return p - 1
        pm = self.build(200, read)
        self.assertEqual(pm["spans"], [[[1,40],[1,40]], [[41,110],[43,112]], [[114,200],[113,199]]])
        self.assertEqual(pm["physical_gaps"], [[111,113]])
        self.assertIsNone(models.resolve_printed_page(pm, 41))
        self.assertEqual(models.resolve_printed_page(pm, 113), 114)
        mapped = models.map_toc_items_to_physical(models.extract_spans_from_page_map(pm),
            [(1,"A",40), (1,"B",41), (1,"C",43)])
        self.assertEqual([item[2] for item in mapped], [40,0,41])

    def test_unnumbered_gap_and_reset(self):
        pm = self.build(100, lambda p: p if p < 40 else None if p <= 45 else p - 45)
        self.assertEqual(pm["physical_gaps"], [[40,45]])
        self.assertEqual(pm["spans"], [[[1,39],[1,39]], [[46,100],[1,55]]])

    def test_no_global_extrapolation(self):
        pm = self.build(20, lambda p: 5 if p == 2 else None)
        self.assertEqual(pm["spans"], [])
        self.assertEqual(pm["physical_gaps"], [[1,20]])
        self.assertIsNone(models.resolve_printed_page(pm, 5))
        with self.assertRaises(ValueError):
            models.PageSpan(1,10,1,9)

    def test_linear_spans_merge_without_subdivision_and_page1_jump_converges_fast(self):
        # 445-page book with front gap 1..11 and linear body 12..445 (offset=11)
        pm = self.build(445, lambda p: p - 11 if p >= 12 else None)
        self.assertEqual(pm["spans"], [[[12, 445], [1, 434]]])
        self.assertEqual(pm["physical_gaps"], [[1, 11]])
        self.assertEqual(pm["toc_candidates"], [[1, 11]])
        # Linear body merges immediately + theoretical page-1 jump nails 11|12 in <= 2 rounds (< 20 probes)
        self.assertLessEqual(pm["observed_count"], 20)

    def test_single_missing_folio_dense_mode(self):
        pm = self.build(100, lambda p: None if p == 22 else p, max_step=1)
        self.assertEqual(pm["observed_count"], 100)
        self.assertEqual(pm["physical_gaps"], [[22,22]])

    def test_band_selection_and_full_width(self):
        self.assertEqual(locator._nearby_bands(5, {1:"A", 7:"E"}), "AE")
        with locator.fitz.open() as doc:
            page = doc.new_page(width=400, height=600)
            for x,y in [(10,10), (390,590)]:
                page.draw_circle((x,y), 6, fill=(0,0,0))
            full = locator._anchor_tile(page, "", False)
            self.assertEqual(full.size, (1152,1728))
            both = locator._anchor_tile(page, "AE", False)
            self.assertLess(both.height, full.height/2)
            self.assertEqual(both.getpixel((29,29)), (0,0,0))
            self.assertEqual(both.getpixel((1123,both.height-29)), (0,0,0))

    def test_anchor_upload_preserves_jpeg(self):
        import base64
        client = importlib.import_module(ROOT.name + ".processing.llm_client")
        with tempfile.TemporaryDirectory(dir=ROOT) as td:
            path = Path(td)/"anchor_r0_0_b01.jpg"
            locator.Image.new("RGB", (2578,1728), "white").save(path)
            with patch.object(client, "_post_chat_request") as post:
                post.return_value.status_code = 200
                post.return_value.json.return_value = {"choices":[{"message":{"content":"ok"}}]}
                client.chat_with_images("https://example.invalid","test","test","read",[path])
                content = post.call_args.args[2]["messages"][0]["content"]
                encoded = content[1]["image_url"]["url"].split(",")[1]
                self.assertEqual(base64.b64decode(encoded), path.read_bytes())

    def test_numbered_toc_no_physical_gap(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as td:
            root = Path(td)
            pdf = root / "reset.pdf"
            with locator.fitz.open() as doc:
                for i in range(12):
                    doc.new_page(width=300, height=400).insert_text((30,60), str(i+1 if i<3 else i-2))
                doc.save(pdf)

            def llm(label, prompt, images):
                if "标尺" in prompt:
                    self.assertIn("是否目录", prompt)
                    groups = [[[1,"E",True],[3,"E",True]], [[3,"E",False],[6,"E",False]], [[9,"E",False]]]
                    return json.dumps({"pages":groups[int(images[0].stem[-2:])-1]})
                if '"pages"' in prompt:
                    self.assertNotIn("是否目录", prompt)
                    # Refinement probes physical pages 4 and 5 in one round via page-1 jump.
                    return '{"pages":[1,2]}'
                if '"toc"' in prompt:
                    return '{"toc":[true,true]}'
                return '{"items":[[1,"Chapter #","Chapter 1",1]]}' if images[0].stem == "page_00001" else '{"items":[]}'

            spec = triage.run_triage(pdf, root, call_llm=llm, force=True)
            self.assertEqual(spec.status, "PASS", spec.reason)
            pm = spec.page_map_data
            self.assertEqual(pm["physical_gaps"], [])
            self.assertEqual(pm["spans"], [[[1,3],[1,3]], [[4,12],[1,9]]])
            self.assertEqual(pm["tagged_spans"], [[1,3]])
            self.assertEqual(pm["toc_candidates"], [[1,3]])
            pipeline.run_pipeline(spec, out_pdf=root/"out.pdf", work_dir=root/"work",
                                  call_llm=llm, call_content_llm=llm, toc_mode="pages")
            with locator.fitz.open(root/"out.pdf") as doc:
                self.assertEqual(doc.get_toc(), [[1,"Chapter 1",4]])

    def test_tagged_and_gap_union_preserves_other_pages(self):
        self.assertEqual(locator.merge_ranges([(1,2),(7,8),[3,6],[11,13]]), [[1,8],[11,13]])
        spans = pipeline._bookmark_spans([models.PageSpan(4,326,1,323)], [[10,12]])
        self.assertEqual([s.to_pair() for s in spans], [[[4,9],[1,6]],[[13,326],[10,323]]])

    def test_numbered_toc_missed_by_round0_is_rechecked(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as td:
            root = Path(td)
            pdf = root / "toc_missed_r0.pdf"
            with locator.fitz.open() as doc:
                for i in range(1, 81):
                    doc.new_page(width=300, height=400).insert_text((30, 60), f"P{i}")
                doc.save(pdf)

            def read_page(p: int):
                if p == 1:
                    return (None, None, False)
                if 2 <= p <= 5:
                    return (p - 1, "E", True)
                return (p - 5, "E", False)

            orig_probe = locator._probe_pages_batch

            def spy_probe(pdf_path, pages, out_dir, call_llm, **kwargs):
                learn = kwargs.get("learn", False)
                toc_marks = kwargs["toc_marks"]
                locations = kwargs["locations"]
                out = {}
                for p in pages:
                    printed, band, is_toc = read_page(p)
                    out[p] = printed
                    if learn:
                        if is_toc:
                            toc_marks.add(p)
                        if printed is not None and band:
                            locations[p] = band
                return out

            def llm(label, prompt, images):
                if '"toc"' in prompt:
                    # Sampled points for [1, 5] with step=2 are [1, 3, 5] -> 3 tiles: [False, True, True]
                    return '{"toc":[false,true,true]}'
                return '{"items":[[1,"Chapter #","Chapter 1",1]]}' if images[0].stem == "page_00002" else '{"items":[]}'

            with patch.object(locator, "_probe_pages_batch", spy_probe):
                spec = triage.run_triage(pdf, root, call_llm=llm, force=True)
            self.assertEqual(spec.status, "PASS", spec.reason)
            pm = spec.page_map_data
            self.assertEqual(pm["spans"], [[[2, 5], [1, 4]], [[6, 80], [1, 75]]])
            self.assertEqual(pm["tagged_spans"], [[2, 5]])
            self.assertEqual(pm["toc_candidates"], [[1, 5]])
            pipeline.run_pipeline(
                spec,
                out_pdf=root / "out.pdf",
                work_dir=root / "work",
                call_llm=llm,
                call_content_llm=llm,
                toc_mode="pages",
            )
            with locator.fitz.open(root / "out.pdf") as doc:
                self.assertEqual(doc.get_toc(), [[1, "Chapter 1", 6]])

    def test_tail_index_false_positive_does_not_tag_body_span(self):
        def read_page(p: int):
            if p <= 3:
                return (p, "E", True)
            if p >= 324:
                return (p - 3, "E", True)  # simulated false-positive back-of-book index
            return (p - 3, "E", False)

        def spy_probe(pdf_path, pages, out_dir, call_llm, **kwargs):
            learn = kwargs.get("learn", False)
            toc_marks = kwargs["toc_marks"]
            locations = kwargs["locations"]
            out = {}
            for p in pages:
                printed, band, is_toc = read_page(p)
                out[p] = printed
                if learn:
                    if is_toc:
                        toc_marks.add(p)
                    if printed is not None and band:
                        locations[p] = band
            return out

        with patch.object(locator, "_probe_pages_batch", spy_probe):
            pm = locator.build_cloud_page_map(Path("mock"), 326, ROOT, None)
        self.assertEqual(pm["spans"], [[[1, 3], [1, 3]], [[4, 326], [1, 323]]])
        self.assertEqual(pm["tagged_spans"], [[1, 3]])
        self.assertEqual(pm["toc_candidates"], [[1, 3]])

    def test_interpolated_toc_bracketing_catches_boundary_page(self):
        pts = locator._sample_gap_points(1, 21)
        self.assertLess(len(pts), 21)
        self.assertEqual(pts[0], 1)
        self.assertEqual(pts[-1], 21)
        with tempfile.TemporaryDirectory(dir=ROOT) as td:
            root = Path(td)
            pdf = root / "alge.pdf"
            with locator.fitz.open() as doc:
                for _ in range(21):
                    doc.new_page(width=300, height=400)
                doc.save(pdf)

            def llm(label, prompt, images):
                idx = int(images[0].stem.split("_")[-1]) - 1
                chunk = pts[idx * 4 : idx * 4 + 4]
                return json.dumps({"toc": [9 <= p <= 11 for p in chunk]})

            pages, ranges = locator.locate_toc_pages_across_gaps(pdf, [(1, 21)], root, llm)
            self.assertTrue({9, 10, 11}.issubset(set(pages)))
            self.assertNotIn(7, pages)
            self.assertNotIn(13, pages)
            self.assertEqual(len(ranges), 1)
            # Confirming only non-empty TOC pages [[9, 11]] keeps body page 12 intact
            body_spans = pipeline._bookmark_spans([models.PageSpan(12, 445, 1, 434)], [[9, 11]])
            self.assertEqual([s.to_pair() for s in body_spans], [[[12, 445], [1, 434]]])

    def test_last_backmatter_span_not_tagged_as_toc(self):
        def read_page(p: int):
            if p <= 11:
                return (None, None, 9 <= p <= 11)
            if 12 <= p <= 428:
                return (p - 11, "E", False)
            if 430 <= p <= 442:
                return (p - 429, "E", True)  # back-of-book index span mis-flagged as TOC
            return (None, None, False)

        def spy_probe(pdf_path, pages, out_dir, call_llm, **kwargs):
            learn = kwargs.get("learn", False)
            toc_marks = kwargs["toc_marks"]
            locations = kwargs["locations"]
            out = {}
            for p in pages:
                printed, band, is_toc = read_page(p)
                out[p] = printed
                if learn:
                    if is_toc:
                        toc_marks.add(p)
                    if printed is not None and band:
                        locations[p] = band
            return out

        with patch.object(locator, "_probe_pages_batch", spy_probe):
            pm = locator.build_cloud_page_map(Path("mock"), 445, ROOT, None)
        self.assertEqual(pm["tagged_spans"], [])
        self.assertNotIn([430, 442], pm["toc_candidates"])
        self.assertNotIn([429, 442], pm["toc_candidates"])

    def test_single_ocr_outlier_bridged_and_same_offset_gap_rescued(self):
        # Simulated Algebraic Number Theory front body: even pages co-linear (offset=11), odd pages OCR outliers
        obs = {12: 1, 13: 6, 14: 3, 15: 10, 16: 5, 17: 8, 18: 7, 19: None, 20: 9, 21: 17, 22: 11, 23: 12}
        spans = locator._assemble_spans_from_observations(obs, 100)
        # Page 19 (None) between 18->7 and 20->9 bridges cleanly into one continuous span [12, 23] -> [1, 12]
        self.assertEqual([s.to_pair() for s in spans], [[[12, 23], [1, 12]]])
        mapped = models.map_toc_items_to_physical(
            spans, [(1, "Ch1", 1), (2, "Sec1", 7), (2, "Sec2", 8), (2, "Sec3", 9)], total_pages=100
        )
        self.assertEqual([m[2] for m in mapped], [12, 18, 19, 20])

    def test_leading_unnumbered_chapter1_and_unnumbered_pdf_fast_fail(self):
        # Body span starts at printed page 2 (physical 12); Chapter 1 on printed page 1 maps to physical 11
        spans = [models.PageSpan(12, 23, 2, 13)]
        mapped = models.map_toc_items_to_physical(
            spans, [(1, "Ch1", 1), (1, "Ch2", 5)], total_pages=100, toc_phys_pages=[4, 4]
        )
        self.assertEqual([m[2] for m in mapped], [11, 15])

        # Unnumbered PDF (0 valid printed pages in round 0) fails fast in 1 round
        with self.assertRaises(RuntimeError):
            self.build(500, lambda _p: None)

    def test_lnds_prefers_staying_in_same_span_over_empty_intermediate_span(self):
        # Reproduces The Intersection of History: span 1 ([12,23]->[2,13]) has no direct TOC anchor,
        # so Sasaki (printed 7) must stay in span 0 (phys 7) instead of switching to span 1 (phys 17).
        spans = [
            models.PageSpan(6, 10, 6, 10),
            models.PageSpan(12, 23, 2, 13),
            models.PageSpan(25, 265, 16, 256),
        ]
        items = [
            (1, "Preface", 7),
            (2, "Sasaki", 7),
            (1, "Ch1", 1),
            (2, "Author1", 1),
            (1, "Ch2", 15),
            (1, "Ch3", 25),
        ]
        mapped = models.map_toc_items_to_physical(spans, items, total_pages=271, toc_phys_pages=[5] * 6)
        self.assertEqual([m[2] for m in mapped], [7, 7, 11, 11, 24, 34])

    def test_anchor_toc_recheck_image_not_downscaled_and_concurrency_configurable(self):
        import base64
        client = importlib.import_module(ROOT.name + ".processing.llm_client")
        client.configure_concurrency(6)
        self.assertEqual(client._GLOBAL_CONCURRENCY_LIMIT, 6)
        client.configure_concurrency(32)
        with tempfile.TemporaryDirectory(dir=ROOT) as td:
            path = Path(td) / "anchor_toc_0_b01.jpg"
            locator.Image.new("RGB", (2578, 1728), "white").save(path)
            with patch.object(client, "_post_chat_request") as post:
                post.return_value.status_code = 200
                post.return_value.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
                client.chat_with_images("https://example.invalid", "test", "test", "read", [path])
                content = post.call_args.args[2]["messages"][0]["content"]
                encoded = content[1]["image_url"]["url"].split(",")[1]
                self.assertEqual(base64.b64decode(encoded), path.read_bytes())

    def test_single_page_toc_recovered_by_infill_fallback(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as td:
            root = Path(td)
            pdf = root / "one_page_toc.pdf"
            with locator.fitz.open() as doc:
                for _ in range(10):
                    doc.new_page(width=300, height=400)
                doc.save(pdf)

            # True TOC is ONLY physical page 6 (skipped by step=2 probes [1,3,5,7,9,10])
            r1_pts = locator._sample_gap_points(1, 10)
            infill_pts = [p for p in range(1, 11) if p not in r1_pts]

            def llm(label, prompt, images):
                idx = int(images[0].stem.split("_")[-1]) - 1
                pts = r1_pts if "加密兜底" not in label else infill_pts
                chunk = pts[idx * 4 : idx * 4 + 4]
                return json.dumps({"toc": [p == 6 for p in chunk]})

            pages, ranges = locator.locate_toc_pages_across_gaps(pdf, [(1, 10)], root, llm)
            self.assertEqual(pages, [6])
            self.assertEqual(ranges, [[6, 6]])

    def test_pdf_pipeline(self):
        self.assertTrue(Path(locator.__file__).is_relative_to(ROOT))
        with tempfile.TemporaryDirectory(dir=ROOT) as td:
            root = Path(td)
            pdf = root / "in.pdf"
            with locator.fitz.open() as doc:
                for i in range(1, 13):
                    doc.new_page(width=300,height=400).insert_text((30,60), str(i))
                doc.save(pdf)
            def llm(label, prompt, images):
                if '"pages"' in prompt:
                    self.assertNotIn("P =", prompt)
                    self.assertNotIn("物理页", prompt)
                    if "标尺" in prompt:
                        groups = [[[None,None,True],[3,"E",False]], [[6,"E",False],[9,"E",False]], [[12,"E",False]]]
                        return json.dumps({"pages":groups[int(images[0].stem[-2:])-1]})
                    return '{"pages":[null]}'
                if '"toc"' in prompt:
                    return '{"toc":[true,true]}'
                return '{"items":[[1,"A",3],[1,"B",10]]}'
            spec = triage.run_triage(pdf, root, call_llm=llm, force=True)
            self.assertEqual(spec.status, "PASS", spec.reason)
            self.assertEqual(spec.page_map_data["physical_gaps"], [[1,2]])
            self.assertEqual(spec.page_map_data["toc_marks"], [1])
            self.assertEqual(spec.page_map_data["toc_candidates"], [[1,2]])
            self.assertEqual(spec.page_map_data["anchor_bands"], {"3":"E","6":"E","9":"E","12":"E"})
            with locator.Image.open(root/"anchor_r1_0_b01.jpg") as crop:
                self.assertEqual(crop.width, 1152)
                self.assertAlmostEqual(crop.height, 1536*.23 + 40, delta=1)
            spec = models.BookSpec.from_dict(spec.to_dict())
            pipeline.run_pipeline(spec, out_pdf=root/"out.pdf", work_dir=root/"work",
                                  call_llm=llm, call_content_llm=llm, s2_mode="off", max_workers=1)
            with locator.fitz.open(root/"out.pdf") as doc:
                self.assertEqual(doc.get_toc(), [[1,"A",3],[1,"B",10]])
