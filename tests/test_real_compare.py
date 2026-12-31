"""Tests for scripts/synthesis/real_compare.py match_frames."""
import importlib.util
import math
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "synthesis" / "real_compare.py"


def test_match_frames_nearest_same_direction_only():
    spec = importlib.util.spec_from_file_location("real_compare", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Query at the origin heading east. Candidates: opposite direction 0.5 m away, same direction 3 m and 2 m away
    # (the 2 m one must win), same direction 9 m away (too far for the 5 m limit).
    candidate_positions = [[0.5, 0.0], [3.0, 0.0], [0.0, 2.0], [9.0, 0.0]]
    candidate_headings = [math.pi, 0.0, 0.1, 0.0]
    indices, distances_m, _ = module.match_frames([[0.0, 0.0]], [0.0], candidate_positions, candidate_headings, 5.0, 30.0)
    assert indices == [2] and distances_m == [2.0]
    no_indices, _, _ = module.match_frames([[100.0, 0.0]], [0.0], candidate_positions, candidate_headings, 5.0, 30.0)
    assert no_indices == [module.NO_MATCH_INDEX]
