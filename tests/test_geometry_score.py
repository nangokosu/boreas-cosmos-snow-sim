"""Smoke test for the geometry scorer (throwaway)."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("skimage")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "synthesis"))
from geometry_score import edge_f1  # noqa: E402

SHIFT_PX = 20
TOLERANCE_PX = 3.0
SIGMA = 1.0


def test_identical_is_one_and_shifted_is_lower():
    """Identical images score 1.0; a copy shifted by 20 px (> tolerance) scores lower."""
    image = np.zeros((120, 160))
    image[30:80, 40:70] = 1.0
    image[50:100, 100:130] = 0.6
    shifted = np.roll(image, SHIFT_PX, axis=1)
    assert edge_f1(image, image, SIGMA, TOLERANCE_PX) == 1.0
    assert edge_f1(image, shifted, SIGMA, TOLERANCE_PX) < 1.0
