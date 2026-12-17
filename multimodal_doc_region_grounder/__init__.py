"""Multimodal Doc Region Grounder: 2D layout grounding, caption linking, and crop budgeting."""
from .core import (
    BBox,
    DocRegion,
    GroundedAnchor,
    GroundingError,
    GroundingPolicy,
    GroundingReport,
    PageLayout,
    ground_document_regions,
    reconstruct_reading_order,
)

__version__ = "0.1.0"
__all__ = [
    "BBox",
    "DocRegion",
    "GroundedAnchor",
    "GroundingError",
    "GroundingPolicy",
    "GroundingReport",
    "PageLayout",
    "ground_document_regions",
    "reconstruct_reading_order",
]
