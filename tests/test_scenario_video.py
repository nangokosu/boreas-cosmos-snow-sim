"""Smoke test of the scenario video's heading-up projection."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "sim"))

from scenario_video import to_view  # noqa: E402


def test_to_view_puts_forward_up_and_left_left():
    # car at (5, 5) heading -x, as in the snow scene: its left is -y
    pixels = to_view([[5.0, 5.0], [-5.0, 5.0], [5.0, 3.0]], np.array([5.0, 5.0]), np.array([-1.0, 0.0]), 10.0,
                     (300.0, 400.0))
    np.testing.assert_allclose(pixels, [[300, 400], [300, 300], [280, 400]], atol=1e-9)
