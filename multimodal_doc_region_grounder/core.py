"""2D XY-cut reading order, caption-figure spatial linking, and visual-token crop prioritization."""
import math
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Set, Tuple


class GroundingError(ValueError):
    """Raised when page layouts, bounding boxes, or grounding policies are invalid."""


@dataclass(frozen=True)
class BBox:
    """Normalized or pixel bounding box (x0, y0, x1, y1)."""

    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise GroundingError(f"Invalid bounding box coordinates: {(self.x0, self.y0, self.x1, self.y1)}")

    def area(self) -> float:
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)

    def center(self) -> Tuple[float, float]:
        return ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)

    def normalized(self, width: float, height: float) -> "BBox":
        if self.x1 <= 1.05 and self.y1 <= 1.05 and self.x0 >= 0.0 and self.y0 >= 0.0:
            return BBox(
                round(min(1.0, self.x0), 4),
                round(min(1.0, self.y0), 4),
                round(min(1.0, self.x1), 4),
                round(min(1.0, self.y1), 4),
            )
        return BBox(
            round(self.x0 / width, 4),
            round(self.y0 / height, 4),
            round(self.x1 / width, 4),
            round(self.y1 / height, 4),
        )


@dataclass(frozen=True)
class DocRegion:
    """Detected PDF/slide layout region with bounding box and extracted text/OCR."""

    region_id: str
    kind: str
    bbox: BBox
    text: str = ""
    confidence: float = 0.95
    visual_tokens: int = 250


@dataclass(frozen=True)
class PageLayout:
    """Single PDF page or presentation slide containing layout regions."""

    page_num: int
    width: float
    height: float
    regions: Tuple[DocRegion, ...]

    def __post_init__(self) -> None:
        if self.page_num < 1 or self.width <= 0 or self.height <= 0:
            raise GroundingError("Invalid page_num or page dimensions")
        object.__setattr__(self, "regions", tuple(self.regions))


@dataclass(frozen=True)
class GroundingPolicy:
    """Budget and scoring policy for visual crop vs text anchor selection."""

    visual_token_budget: int = 1200
    text_token_budget: int = 2000
    max_caption_distance: float = 0.22
    drop_chrome_regions: bool = True


@dataclass(frozen=True)
class GroundedAnchor:
    """Verifiable citation anchor linking a layout region to its coordinate URI and rendering mode."""

    region_id: str
    page_num: int
    kind: str
    reading_order: int
    citation_uri: str
    section_heading: str
    linked_caption: str
    relevance_score: float
    mode: str
    visual_tokens: int
    text_snippet: str


@dataclass(frozen=True)
class GroundingReport:
    """Grounded multimodal context plan with crop/text allocation and savings."""

    query: str
    total_pages: int
    total_visual_tokens_raw: int
    budgeted_visual_tokens: int
    visual_savings_ratio: float
    selected_crop_ids: Tuple[str, ...]
    text_anchor_ids: Tuple[str, ...]
    anchors: Tuple[GroundedAnchor, ...]


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_KIND_WEIGHT = {
    "chart": 1.35,
    "table": 1.35,
    "figure": 1.25,
    "heading": 1.05,
    "caption": 1.00,
    "paragraph": 0.95,
    "header": 0.15,
    "footer": 0.10,
}


def _tokens(text: str) -> Set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1}


def _bbox_distance(a: BBox, b: BBox) -> float:
    dx = max(0.0, max(a.x0 - b.x1, b.x0 - a.x1))
    dy = max(0.0, max(a.y0 - b.y1, b.y0 - a.y1))
    return math.hypot(dx, dy)


def reconstruct_reading_order(page: PageLayout) -> List[DocRegion]:
    """Order regions in natural human reading order using normalized 2-column XY-cut splitting."""
    if not page.regions:
        return []
    norm_pairs = [(r, r.bbox.normalized(page.width, page.height)) for r in page.regions]

    left_col = [(r, b) for r, b in norm_pairs if b.x1 <= 0.52]
    right_col = [(r, b) for r, b in norm_pairs if b.x0 >= 0.48]
    if left_col and right_col:
        spanning_top = [(r, b) for r, b in norm_pairs if b.x0 < 0.48 and b.x1 > 0.52 and b.y0 < min(lb.y0 for _, lb in left_col + right_col)]
        spanning_bot = [(r, b) for r, b in norm_pairs if (r, b) not in spanning_top and (r, b) not in left_col and (r, b) not in right_col]
        ordered = (
            sorted(spanning_top, key=lambda p: (p[1].y0, p[1].x0))
            + sorted(left_col, key=lambda p: (p[1].y0, p[1].x0))
            + sorted(right_col, key=lambda p: (p[1].y0, p[1].x0))
            + sorted(spanning_bot, key=lambda p: (p[1].y0, p[1].x0))
        )
        return [r for r, _ in ordered]

    return [r for r, _ in sorted(norm_pairs, key=lambda p: (round(p[1].y0, 2), p[1].x0))]


def ground_document_regions(
    pages: Sequence[PageLayout],
    query: str,
    policy: Optional[GroundingPolicy] = None,
) -> GroundingReport:
    """Reconstruct reading order, link captions, and prioritize visual crops within token budgets."""
    if not pages:
        raise GroundingError("pages must be non-empty")
    if not query or not query.strip():
        raise GroundingError("query must be non-empty")
    cfg = policy or GroundingPolicy()
    if cfg.visual_token_budget < 0 or cfg.text_token_budget <= 0:
        raise GroundingError("Invalid visual or text token budget")

    q_toks = _tokens(query)
    raw_visual_total = sum(r.visual_tokens for p in pages for r in p.regions)

    candidates: List[Tuple[PageLayout, DocRegion, BBox, int, str, str, float]] = []
    for page in sorted(pages, key=lambda p: p.page_num):
        ordered = reconstruct_reading_order(page)
        norm_map = {r.region_id: r.bbox.normalized(page.width, page.height) for r in ordered}
        captions = [r for r in ordered if r.kind == "caption"]

        current_heading = ""
        for idx, reg in enumerate(ordered, start=1):
            if cfg.drop_chrome_regions and reg.kind in ("header", "footer"):
                continue
            if reg.kind == "heading" and reg.text.strip():
                current_heading = reg.text.strip()

            nb = norm_map[reg.region_id]
            linked_cap = ""
            if reg.kind in ("chart", "table", "figure") and captions:
                best_cap: Optional[DocRegion] = None
                best_dist = cfg.max_caption_distance
                for cap in captions:
                    d = _bbox_distance(nb, norm_map[cap.region_id])
                    if d <= best_dist:
                        best_dist = d
                        best_cap = cap
                if best_cap is not None:
                    linked_cap = best_cap.text.strip()

            combined_text = " ".join(part for part in (reg.text, linked_cap, current_heading) if part)
            r_toks = _tokens(combined_text)
            overlap = len(q_toks & r_toks) / float(max(1, len(q_toks)))
            kind_mult = _KIND_WEIGHT.get(reg.kind, 1.0)
            score = round((0.15 + overlap) * kind_mult * reg.confidence, 4)
            candidates.append((page, reg, nb, idx, current_heading, linked_cap, score))

    ranked = sorted(candidates, key=lambda c: (-c[6], c[0].page_num, c[3]))
    used_vis = 0
    used_txt = 0
    anchor_list: List[GroundedAnchor] = []

    for page, reg, nb, order_idx, heading, caption, score in ranked:
        is_visual_rich = reg.kind in ("chart", "table", "figure")
        if is_visual_rich and used_vis + reg.visual_tokens <= cfg.visual_token_budget:
            mode = "image_crop"
            used_vis += reg.visual_tokens
        else:
            txt_toks = max(1, math.ceil(len(reg.text) / 4.0)) if reg.text else 8
            if used_txt + txt_toks > cfg.text_token_budget:
                continue
            mode = "text_anchor"
            used_txt += txt_toks

        uri = f"doc://page/{page.page_num}#bbox={nb.x0:.4f},{nb.y0:.4f},{nb.x1:.4f},{nb.y1:.4f}"
        anchor_list.append(
            GroundedAnchor(
                region_id=reg.region_id,
                page_num=page.page_num,
                kind=reg.kind,
                reading_order=order_idx,
                citation_uri=uri,
                section_heading=heading,
                linked_caption=caption,
                relevance_score=score,
                mode=mode,
                visual_tokens=reg.visual_tokens if mode == "image_crop" else 0,
                text_snippet=reg.text[:160],
            )
        )

    anchor_list.sort(key=lambda a: (a.page_num, a.reading_order))
    savings = 0.0
    if raw_visual_total > 0:
        savings = round(max(0.0, 1.0 - (used_vis / float(raw_visual_total))), 4)

    return GroundingReport(
        query=query,
        total_pages=len(pages),
        total_visual_tokens_raw=raw_visual_total,
        budgeted_visual_tokens=used_vis,
        visual_savings_ratio=savings,
        selected_crop_ids=tuple(a.region_id for a in anchor_list if a.mode == "image_crop"),
        text_anchor_ids=tuple(a.region_id for a in anchor_list if a.mode == "text_anchor"),
        anchors=tuple(anchor_list),
    )
