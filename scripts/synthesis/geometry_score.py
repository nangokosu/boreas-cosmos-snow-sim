"""Geometry scores between a source frame and a candidate (real later frame or synthetic twin): edge F1 + depth Spearman."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.stats import spearmanr
from skimage.color import rgb2gray
from skimage.feature import canny
from skimage.transform import resize

# Image diagonal is sqrt(width^2 + height^2); the tolerance is a fraction of it (config value).
EMPTY_EDGE_MAP_F1 = 1.0  # two edge-free images agree perfectly; one empty vs one non-empty scores 0 below


def resize_to_width(image, width):
    """Resize an HxW(xC) array to `width` pixels wide keeping aspect; returns float in [0,1] if input was uint8."""
    height = int(round(image.shape[0] * width / image.shape[1]))
    return resize(image, (height, width) + image.shape[2:], anti_aliasing=True)


def edge_f1(source_gray, candidate_gray, sigma, tolerance_px):
    """Boundary F1 between Canny edge maps with a distance tolerance.

    Precision = fraction of candidate edge pixels with a source edge within tolerance_px (distance transform of
    the source edge map); recall = the same with roles swapped; F1 = 2PR/(P+R).
    """
    source_edges = canny(source_gray, sigma=sigma)
    candidate_edges = canny(candidate_gray, sigma=sigma)
    if not source_edges.any() and not candidate_edges.any():
        return EMPTY_EDGE_MAP_F1
    if not source_edges.any() or not candidate_edges.any():
        return 0.0
    # distance_transform_edt gives, per pixel, the distance to the nearest zero pixel; edges must be the zeros.
    distance_to_source_edge = distance_transform_edt(~source_edges)
    distance_to_candidate_edge = distance_transform_edt(~candidate_edges)
    precision = float((distance_to_source_edge[candidate_edges] <= tolerance_px).mean())
    recall = float((distance_to_candidate_edge[source_edges] <= tolerance_px).mean())
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def depth_spearman(source_depth, candidate_depth):
    """Spearman rank correlation of two relative-depth maps (ignores unknown scale/shift). Full map, no subsampling."""
    return float(spearmanr(source_depth.ravel(), candidate_depth.ravel()).statistic)


def score_pair(source_rgb, candidate_rgb, config, depth_estimator):
    """Score a candidate against its source. `config` is the viability.yaml `geometry_score` block.

    The candidate is resized to the source's resized size; if the candidate has a different aspect (e.g. a
    1280x720 synthetic output) the caller must crop the source to that aspect first, otherwise this stretches it.
    `depth_estimator(rgb_uint8) -> 2D float map` is injected.
    """
    source_small = resize_to_width(source_rgb, config["image_width"])
    height, width = source_small.shape[:2]
    candidate_small = resize(candidate_rgb, (height, width), anti_aliasing=True)
    diagonal_px = float(np.hypot(height, width))
    tolerance_px = config["edge_tolerance_diagonal_fraction"] * diagonal_px
    edge_score = edge_f1(rgb2gray(source_small), rgb2gray(candidate_small), config["canny_sigma"], tolerance_px)
    to_uint8 = lambda image: (np.clip(image, 0, 1) * 255).round().astype(np.uint8)
    depth_score = depth_spearman(depth_estimator(to_uint8(source_small)), depth_estimator(to_uint8(candidate_small)))
    return {"edge_f1": edge_score, "depth_spearman": depth_score}
