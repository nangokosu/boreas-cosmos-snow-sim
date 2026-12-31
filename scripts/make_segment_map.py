"""Draw docs/media/segment_map.png: how the reference route is split into train, buffer and held-out road.

Reads data/processed/segments.json only. The route is out-and-back, so each direction is drawn shifted to the
right of its travel direction; without the shift the held-out stretch would hide the train segment under it.
"""

import argparse
import json
from itertools import groupby
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from boreas_cosmos_diffusion.segments import LABEL_BUFFER, LABEL_HELDOUT, LABEL_TRAIN, assign_segments  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SEGMENTS_JSON = REPO_ROOT / "data" / "processed" / "segments.json"
OUTPUT_PNG = REPO_ROOT / "docs" / "media" / "segment_map.png"

SIDE_SHIFT_M = 18.0  # the two directions end up twice this apart: clearly wider than the thickest line at 800 px
RESAMPLE_STEP_M = 5.0  # even spacing, so the many repeated poses at stops cannot make the heading jump
SMOOTHING_WINDOW_M = 60.0  # several times the shift, so offset lines do not loop inside turns
SCALE_BAR_M = 500
ARROW_ARC_FRACTIONS = (0.11, 0.20, 0.36, 0.62, 0.77, 0.94)  # spread over both directions
ARROW_LENGTH_M = 60.0
FIGURE_INCHES = (8.0, 9.6)  # portrait like the route
FIGURE_DPI = 200
MARGIN_M = 120.0
TEXT_COLOUR = "#0b0b0b"
# Width and dash differ as well as colour, so the classes read without colour.
STYLES = {
    LABEL_TRAIN: ("Train segment", dict(color="#2a78d6", linewidth=2.2, linestyle="-", zorder=2)),
    LABEL_BUFFER: ("Buffer (not used)", dict(color="#6b6a66", linewidth=2.2, linestyle=(0, (1.2, 1.0)), zorder=3)),
    LABEL_HELDOUT: ("Held-out segment (test only)", dict(color="#eb6834", linewidth=5.5, linestyle="-", zorder=1)),
}


def smooth(values: np.ndarray) -> np.ndarray:
    """Moving average over SMOOTHING_WINDOW_M along each column, ends held constant."""
    window = int(SMOOTHING_WINDOW_M / RESAMPLE_STEP_M) | 1  # odd, so the average stays centred
    padded = np.pad(values, ((window // 2, window // 2), (0, 0)), mode="edge")
    kernel = np.full(window, 1.0 / window)
    return np.column_stack([np.convolve(column, kernel, mode="valid") for column in padded.T])


def shifted_route(segments_json: dict):
    """(evenly spaced arc, route shifted right of travel, unit travel directions)."""
    arc_m = np.asarray(segments_json["reference_arc_m"])
    xy_m = np.asarray(segments_json["reference_xy_local_m"])
    even_arc_m = np.arange(0.0, arc_m[-1], RESAMPLE_STEP_M)
    even_xy_m = smooth(np.column_stack([np.interp(even_arc_m, arc_m, column) for column in xy_m.T]))
    tangents = smooth(np.gradient(even_xy_m, axis=0))
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    right_normals = np.column_stack([tangents[:, 1], -tangents[:, 0]])
    return even_arc_m, even_xy_m + SIDE_SHIFT_M * right_normals, tangents


def draw(segments_json: dict, output_path: Path) -> None:
    """Write the map PNG."""
    arc_m, xy_m, tangents = shifted_route(segments_json)
    heldout_start_m, heldout_end_m = segments_json["heldout_segment_arc_m"]
    no_limit = np.inf  # reference points are on the route by definition, so nothing is off-segment
    labels = assign_segments(arc_m, np.zeros_like(arc_m), np.zeros_like(arc_m), segments_json["heldout_segment_arc_m"],
                             segments_json["segment_buffer_m"], segments_json["loop_length_m"], no_limit, no_limit)
    length_notes = {
        LABEL_TRAIN: f"{sum(end - start for start, end in segments_json['train_segment_intervals_m']) / 1000:.1f} km",
        LABEL_BUFFER: f"{segments_json['segment_buffer_m']:.0f} m at each end",
        LABEL_HELDOUT: f"{heldout_end_m - heldout_start_m:.0f} m",
    }

    figure, axis = plt.subplots(figsize=FIGURE_INCHES)
    figure.patch.set_facecolor("white")
    labelled = set()
    first_index = 0
    for label, run in groupby(labels):
        end_index = first_index + len(list(run))
        points = xy_m[first_index:end_index + 1]  # one shared point, so neighbouring runs touch
        name, style = STYLES[label]
        legend_text = None if label in labelled else f"{name}, {length_notes[label]}"
        axis.plot(points[:, 0], points[:, 1], label=legend_text, solid_capstyle="butt", **style)
        labelled.add(label)
        first_index = end_index

    for fraction in ARROW_ARC_FRACTIONS:
        index = int(fraction * (len(arc_m) - 1))
        # Arrow sits outside its own lane (further right), so it never covers the other direction.
        right = np.array([tangents[index, 1], -tangents[index, 0]])
        tail = xy_m[index] + 2 * SIDE_SHIFT_M * right
        axis.annotate("", xy=tail + ARROW_LENGTH_M * tangents[index], xytext=tail - ARROW_LENGTH_M * tangents[index],
                      arrowprops=dict(arrowstyle="-|>", color=TEXT_COLOUR, linewidth=1.3, mutation_scale=14))

    axis.plot(*xy_m[0], marker="o", markersize=10, color=TEXT_COLOUR, linestyle="none", zorder=4)
    axis.annotate("Start", xy_m[0], xytext=(0, -22), textcoords="offset points", ha="center", fontsize=12, color=TEXT_COLOUR)

    lower, upper = xy_m.min(axis=0) - MARGIN_M, xy_m.max(axis=0) + MARGIN_M
    axis.set_xlim(lower[0], upper[0])
    axis.set_ylim(lower[1], upper[1])
    axis.set_aspect("equal")
    axis.axis("off")
    axis.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=12, handlelength=3)
    axis.text(0.0, -0.01, "The two driving directions are drawn apart for visibility.\nArrows show the direction of travel.",
              transform=axis.transAxes, va="top", fontsize=11, color=TEXT_COLOUR)
    # Scale bar in the empty lower left, north arrow in the upper right.
    bar_x, bar_y = lower[0], lower[1] + MARGIN_M
    axis.plot([bar_x, bar_x + SCALE_BAR_M], [bar_y, bar_y], color=TEXT_COLOUR, linewidth=2.5)
    axis.text(bar_x + SCALE_BAR_M / 2, bar_y + MARGIN_M / 3, f"{SCALE_BAR_M} m", ha="center", fontsize=11)
    axis.annotate("N", xy=(0.95, 0.99), xytext=(0.95, 0.91), xycoords="axes fraction", ha="center", fontsize=13,
                  arrowprops=dict(arrowstyle="-|>", color=TEXT_COLOUR))
    figure.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(figure)


def main(argv=None) -> None:
    """CLI: redraw the map from segments.json."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--segments-json", type=Path, default=SEGMENTS_JSON)
    parser.add_argument("--output", type=Path, default=OUTPUT_PNG)
    arguments = parser.parse_args(argv)
    draw(json.loads(arguments.segments_json.read_text()), arguments.output)
    print(arguments.output)


if __name__ == "__main__":
    main()
