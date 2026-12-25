"""T6 educational implementations, isolated from the real-time T1-T5 pipeline."""

from .inverse_warping import warp_bilinear
from .template_matching import best_match, ncc_map, ncc_score
from .homography import (
    dlt_homography,
    is_degenerate_sample,
    normalize_points,
    project_points,
    reprojection_errors,
    ransac_homography,
    symmetric_transfer_errors,
)

__all__ = [
    "dlt_homography",
    "is_degenerate_sample",
    "normalize_points",
    "project_points",
    "reprojection_errors",
    "ransac_homography",
    "symmetric_transfer_errors",
    "warp_bilinear",
    "best_match",
    "ncc_map",
    "ncc_score",
]

from .morphology import erode, dilate, opening, closing
from .connected_components import connected_components, component_mask

__all__ += ["erode", "dilate", "opening", "closing", "connected_components", "component_mask"]
