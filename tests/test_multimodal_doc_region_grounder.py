"""Unit tests for multimodal-doc-region-grounder."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from multimodal_doc_region_grounder import (
    BBox,
    DocRegion,
    GroundingError,
    GroundingPolicy,
    PageLayout,
    ground_document_regions,
    reconstruct_reading_order,
)
from multimodal_doc_region_grounder.cli import main


class TestMultimodalDocRegionGrounder(unittest.TestCase):
    def test_two_column_reading_order_reads_left_column_before_right(self):
        page = PageLayout(1, 1000, 1000, (
            DocRegion("title", "heading", BBox(0.05, 0.02, 0.95, 0.08), "Banner"),
            DocRegion("r1", "paragraph", BBox(0.55, 0.15, 0.95, 0.30), "Right top"),
            DocRegion("l1", "paragraph", BBox(0.05, 0.15, 0.45, 0.30), "Left top"),
            DocRegion("l2", "paragraph", BBox(0.05, 0.35, 0.45, 0.50), "Left bottom"),
        ))
        order = [r.region_id for r in reconstruct_reading_order(page)]
        self.assertEqual(order, ["title", "l1", "l2", "r1"])

    def test_links_caption_and_prioritizes_matching_chart_crop(self):
        page = PageLayout(2, 1000, 1000, (
            DocRegion("h", "heading", BBox(0.05, 0.05, 0.90, 0.10), "Latency Study"),
            DocRegion("ch", "chart", BBox(0.05, 0.12, 0.48, 0.40), "P99 graph", visual_tokens=400),
            DocRegion("cap", "caption", BBox(0.05, 0.42, 0.48, 0.48), "Figure 2: Redis cache P99 latency", visual_tokens=50),
            DocRegion("tbl", "table", BBox(0.52, 0.12, 0.95, 0.45), "Unrelated disk metrics", visual_tokens=400),
        ))
        report = ground_document_regions([page], "Redis P99 latency chart", GroundingPolicy(visual_token_budget=450))
        self.assertEqual(report.selected_crop_ids, ("ch",))
        ch_anchor = [a for a in report.anchors if a.region_id == "ch"][0]
        self.assertIn("Figure 2: Redis cache P99 latency", ch_anchor.linked_caption)
        self.assertTrue(ch_anchor.citation_uri.startswith("doc://page/2#bbox="))

    def test_drops_chrome_headers_and_footers(self):
        page = PageLayout(1, 100, 100, (
            DocRegion("hdr", "header", BBox(0, 0, 100, 5), "Header"),
            DocRegion("body", "paragraph", BBox(5, 10, 95, 80), "Actual content"),
            DocRegion("ftr", "footer", BBox(0, 92, 100, 100), "Footer"),
        ))
        report = ground_document_regions([page], "content")
        ids = {a.region_id for a in report.anchors}
        self.assertEqual(ids, {"body"})

    def test_normalizes_pixel_coordinates_in_citation_uri(self):
        page = PageLayout(1, 1000, 2000, (
            DocRegion("c", "chart", BBox(100, 400, 900, 1000), "Metrics chart", visual_tokens=100),
        ))
        report = ground_document_regions([page], "Metrics", GroundingPolicy(visual_token_budget=200))
        self.assertIn("bbox=0.1000,0.2000,0.9000,0.5000", report.anchors[0].citation_uri)

    def test_invalid_bbox_and_empty_inputs_raise(self):
        with self.assertRaises(GroundingError):
            BBox(0.8, 0.2, 0.4, 0.5)
        with self.assertRaises(GroundingError):
            ground_document_regions([], "query")
        with self.assertRaises(GroundingError):
            ground_document_regions([PageLayout(1, 100, 100, ())], "   ")

    def test_cli_demo_and_input(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["selected_crop_ids"], ["p1-ch1"])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "pages.json"
            p.write_text(json.dumps([
                {
                    "page_num": 1,
                    "width": 1000,
                    "height": 1000,
                    "regions": [
                        {"region_id": "t1", "kind": "table", "bbox": [0.1, 0.1, 0.9, 0.5], "text": "Cost table", "visual_tokens": 200}
                    ],
                }
            ]), encoding="utf-8")
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = main(["--input", str(p), "--query", "Cost table", "--json"])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(buf2.getvalue())["selected_crop_ids"], ["t1"])


if __name__ == "__main__":
    unittest.main()
