"""Smoke test: the README table rebuilt from the published runs CSV."""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import plot_closed_loop_runs  # noqa: E402


def test_readme_table_from_the_published_runs():
    """Every cell, as published in the README."""
    cells = plot_closed_loop_runs.load_cells(plot_closed_loop_runs.RUNS_CSV)
    assert plot_closed_loop_runs.readme_lines(cells)[2:] == [
        "| No-snow | 97 % ± 4 % | 100 % ± 0 % | 4.1 m ± 0.5 m | 4.2 m ± 0.1 m |",
        "| sim2real | 61 % ± 9 % | 100 % ± 1 % | 3.5 m ± 0.3 m | 3.1 m ± 1.1 m |",
        "| sim2real + real snow | 31 % ± 5 % | 100 % ± 0 % | 4.0 m ± <0.1 m | 4.1 m ± 0.1 m |",
    ]
