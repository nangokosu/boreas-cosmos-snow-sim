"""Acceptance tests for the hood-artifact scores: a static drawing over a moving road, and a layout-destroying stripe."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hood_artifact_scan import motion_score, structure_score  # noqa: E402

FRAME_COUNT, FRAME_HEIGHT, FRAME_WIDTH = 12, 40, 48
BAND = (10, 30)
NOISE_SEED = 0


def _moving_frames(seed: int) -> np.ndarray:
    """Frames whose band pixels change from frame to frame (a moving road)."""
    return np.random.default_rng(seed).uniform(0, 255, (FRAME_COUNT, FRAME_HEIGHT, FRAME_WIDTH))


def test_static_synthetic_band_scores_far_below_a_synthetic_that_moves_like_the_source():
    source = _moving_frames(NOISE_SEED)
    static = np.repeat(source[:1], FRAME_COUNT, axis=0)
    moving_alike = source * 0.9
    assert motion_score(source, static, BAND) < 0.1 * motion_score(source, moving_alike, BAND)


def test_structure_score_is_one_for_identical_and_lower_for_a_flat_stripe_band():
    source = _moving_frames(NOISE_SEED)[0]
    stripe = source.copy()
    stripe[BAND[0]:BAND[1]] = np.linspace(0, 255, BAND[1] - BAND[0])[:, None]  # rows constant across columns
    assert np.isclose(structure_score(source, source, BAND), 1.0)
    assert structure_score(source, stripe, BAND) < 0.5
