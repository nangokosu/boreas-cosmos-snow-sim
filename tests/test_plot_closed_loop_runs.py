"""Smoke test: the README table rebuilt from the published runs CSV."""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import plot_closed_loop_runs  # noqa: E402


def test_readme_table_from_the_published_runs():
    """Every cell, as published in the README."""
    cells = plot_closed_loop_runs.load_cells(plot_closed_loop_runs.RUNS_CSV)
    lines = plot_closed_loop_runs.readme_lines(cells)
    assert lines[0] == ("| Model | Progress, clip 1 | Progress, clip 2 | Route completed †, clip 1 "
                        "| Route completed †, clip 2 | Distance to path, clip 1 | Distance to path, clip 2 |")
    assert lines[2:] == [
        "| No-snow | 97 % ± 4 % | 100 % ± 0 % | 100 % ± 0 % | 100 % ± 0 % | 4.1 m ± 0.5 m | 4.2 m ± 0.1 m |",
        "| sim2real | 61 % ± 9 % | 100 % ± 1 % | 96 % ± 9 % | 100 % ± 0 % | 3.5 m ± 0.3 m | 3.1 m ± 1.1 m |",
        "| sim2real + real snow | 31 % ± 5 % | 100 % ± 0 % | 74 % ± 13 % | 100 % ± 0 % | 4.0 m ± <0.1 m "
        "| 4.1 m ± 0.1 m |",
    ]


def test_route_completed_counts_come_from_its_own_flags():
    """Route completed counts departed / collided runs, not the runs AlpaSim's scores call early or cut short."""
    cells = plot_closed_loop_runs.load_cells(plot_closed_loop_runs.RUNS_CSV)
    spread = plot_closed_loop_runs.spreads_of(cells)[(1, "snow/sim-adj-real10/s1000")]
    assert (spread["route_completed"]["early_departure"], spread["route_completed"]["ended_by_contact"]) == (8, 0)
    assert (spread["progress"]["early_departure"], spread["progress"]["ended_by_contact"]) == (10, 0)
