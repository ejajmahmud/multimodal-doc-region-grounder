"""CLI entrypoint for multimodal-doc-region-grounder."""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .core import BBox, DocRegion, GroundingError, GroundingPolicy, PageLayout, ground_document_regions


def _demo_pages() -> List[PageLayout]:
    return [
        PageLayout(
            page_num=1,
            width=1000.0,
            height=1200.0,
            regions=(
                DocRegion("p1-hdr", "header", BBox(0.05, 0.01, 0.95, 0.04), "ACME Annual Report", visual_tokens=40),
                DocRegion("p1-h1", "heading", BBox(0.05, 0.06, 0.95, 0.12), "1. Cloud Revenue Growth", visual_tokens=80),
                DocRegion("p1-p1", "paragraph", BBox(0.05, 0.14, 0.46, 0.40), "Enterprise ARR expanded 28% YoY.", visual_tokens=180),
                DocRegion("p1-ch1", "chart", BBox(0.50, 0.14, 0.95, 0.48), "Bar chart regional cloud ARR", visual_tokens=420),
                DocRegion("p1-cap1", "caption", BBox(0.50, 0.50, 0.95, 0.55), "Figure 1: APAC cloud ARR surged 34%", visual_tokens=70),
                DocRegion("p1-tbl1", "table", BBox(0.05, 0.58, 0.95, 0.88), "Legacy SKU depreciation schedule", visual_tokens=460),
                DocRegion("p1-ftr", "footer", BBox(0.05, 0.94, 0.95, 0.98), "Page 1", visual_tokens=40),
            ),
        )
    ]


def _load_pages(path: Path) -> List[PageLayout]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise GroundingError("Input JSON must be a list of page layout objects")
    pages: List[PageLayout] = []
    for p in raw:
        regs = tuple(
            DocRegion(
                region_id=str(r["region_id"]),
                kind=str(r["kind"]),
                bbox=BBox(*[float(v) for v in r["bbox"]]),
                text=str(r.get("text", "")),
                confidence=float(r.get("confidence", 0.95)),
                visual_tokens=int(r.get("visual_tokens", 250)),
            )
            for r in p.get("regions", [])
        )
        pages.append(
            PageLayout(
                page_num=int(p["page_num"]),
                width=float(p.get("width", 1000.0)),
                height=float(p.get("height", 1200.0)),
                regions=regs,
            )
        )
    return pages


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="multimodal-doc-region-grounder",
        description="Ground PDF/slide bounding-box regions to text anchors and budgeted visual crops.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in slide/PDF grounding demo")
    parser.add_argument("--input", type=Path, help="Path to JSON page layout list")
    parser.add_argument("--query", default="APAC cloud ARR chart", help="Grounding query")
    parser.add_argument("--budget", type=int, default=500, help="Visual token budget (default: 500)")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report")
    args = parser.parse_args(argv)

    if not args.demo and not args.input:
        parser.print_help(sys.stderr)
        return 2

    try:
        pages = _demo_pages() if args.demo else _load_pages(args.input)
        report = ground_document_regions(pages, query=args.query, policy=GroundingPolicy(visual_token_budget=args.budget))
    except (OSError, KeyError, TypeError, ValueError, GroundingError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        payload = {
            "query": report.query,
            "budgeted_visual_tokens": report.budgeted_visual_tokens,
            "total_visual_tokens_raw": report.total_visual_tokens_raw,
            "visual_savings_ratio": report.visual_savings_ratio,
            "selected_crop_ids": list(report.selected_crop_ids),
            "text_anchor_ids": list(report.text_anchor_ids),
            "anchors": [
                {
                    "region_id": a.region_id,
                    "mode": a.mode,
                    "citation_uri": a.citation_uri,
                    "linked_caption": a.linked_caption,
                    "relevance_score": a.relevance_score,
                }
                for a in report.anchors
            ],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(f"Visual Tokens: {report.budgeted_visual_tokens}/{report.total_visual_tokens_raw} (savings {report.visual_savings_ratio:.1%})")
        for a in report.anchors:
            print(f"- [{a.mode}] {a.region_id} {a.citation_uri} (rel={a.relevance_score})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
