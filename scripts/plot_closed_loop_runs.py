"""Draw docs/media/closed_loop_runs.png and print the tables of docs/CLOSED_LOOP_RUNS.md.

Reads only results/closed_loop/normal_drive_runs.csv and configs/. A dot is one run; the mark beside each column of
dots is the mean with its margin of error. Statistics and rounding come from scripts/sim/repeat_summary.py.
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "sim"))
import repeat_summary as summary  # noqa: E402  (needs the path above)

RUNS_CSV = REPO_ROOT / "results" / "closed_loop" / "normal_drive_runs.csv"
OUTPUT_PNG = REPO_ROOT / "docs" / "media" / "closed_loop_runs.png"
CONFIG_DIR = REPO_ROOT / "configs"
WORKED_CELL = (1, "snow/sim-adj/s1000", "progress")  # clip, model, score: the example calculation of the page
RUN_DECIMALS = {"progress": 1, "route_completed": 1, "dist_to_gt_trajectory": 2}  # one more than the README, so single runs can be told apart

# the colours of the same models in the videos (scripts/make_readme_media.py), in MODEL_NAMES order
MODEL_COLOURS = ("#338CED", "#E76624", "#00A888")
TEXT_COLOUR, MUTED_COLOUR, GRID_COLOUR = "#0b0b0b", "#55544f", "#e4e3df"
FIGURE_INCHES = (9.0, 10.4)  # 900 px wide on GitHub, saved at twice that
FIGURE_DPI = 200
DOT_OFFSETS = (-0.27, 0.09)  # leftmost and rightmost dot around a model's position, in model spacings
MEAN_OFFSET = 0.23  # the mean and its bar sit right of the dots
X_LIMITS = (-0.45, 3.0)  # room on the right for the limit's label
LIMIT_LABEL_X = 2.45
HEADROOM = 1.12  # y range above the largest dot or bar
PERCENT_TICK = 20  # y tick spacing of the % scores


def settings() -> tuple:
    """(ci_level, departure limit in m, clip start_us in clip order, runs per cell) from configs/."""
    read = {name: yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text())
            for name in ("eval", "closed_loop", "repeat_runs")}
    return (read["eval"]["ci_level"], read["closed_loop"]["route_metrics"]["departure_limit_m"],
            read["repeat_runs"]["clips"], read["repeat_runs"]["runs_per_clip"])


def load_cells(runs_csv: Path) -> dict:
    """{(clip number, run_key): rows in run order}; raises unless every cell is complete and valid."""
    _, _, clips, runs_per_clip = settings()
    with runs_csv.open(newline="") as csv_file:
        rows = [row for row in csv.DictReader(csv_file) if row["run_key"] in summary.MODEL_NAMES]
    cells = {(clip_number, run_key): [] for clip_number in range(1, len(clips) + 1) for run_key in summary.MODEL_NAMES}
    for row in sorted(rows, key=lambda run: int(run["repeat"])):
        reason = summary.not_valid_reason(row, row)
        if reason:
            raise ValueError(f"{row['run_id']}: {reason}")
        cells[(clips.index(int(row["start_us"])) + 1, row["run_key"])].append(row)
    for key, cell_rows in cells.items():
        if [int(row["repeat"]) for row in cell_rows] != list(range(runs_per_clip)):
            raise ValueError(f"{runs_csv}: cell {key} does not hold runs 0 to {runs_per_clip - 1} once each")
    return cells


def spreads_of(cells: dict) -> dict:
    """{(clip number, run_key): spread per results column}."""
    ci_level, departure_m, _, _ = settings()
    return {key: summary.cell_statistics(rows, departure_m, ci_level) for key, rows in cells.items()}


def readme_lines(cells: dict) -> list:
    """The README's closed-loop table with margins of error."""
    _, _, clips, runs_per_clip = settings()
    keyed = {(clip_number, None, run_key, None): spread
             for (clip_number, run_key), spread in spreads_of(cells).items()}
    return summary.readme_table(len(clips), runs_per_clip, keyed)


def detail_lines(cells: dict) -> list:
    """One row per clip, model and score: mean and margin of error, median, range and how runs ended."""
    _, departure_m, _, runs_per_clip = settings()
    lines = []
    for (clip_number, run_key), spread in spreads_of(cells).items():
        for column, (name, *_) in summary.METRICS.items():
            cell = spread[column]
            value_range = " to ".join(summary.readme_value(cell[key], column) for key in ("min", "max"))
            lines.append((str(clip_number), summary.MODEL_NAMES[run_key], name,
                          summary.readme_cell(cell["mean"], cell["moe"], cell["n_valid"], runs_per_clip, column),
                          summary.readme_value(cell["median"], column), value_range,
                          f"{cell['early_departure']} of {cell['n_valid']}",
                          f"{cell['ended_by_contact']} of {cell['n_valid']}"))
    return summary.markdown_table(("Clip", "Model", "Score", "Mean ± margin of error", "Median", "Min to max",
                                   f"Reached {departure_m:g} m early", "Ended by a contact"), lines)


def run_text(row: dict) -> str:
    """"progress, route completed, distance" of one run, marked as AlpaSim ended it: left early or contact."""
    ci_level, departure_m, _, _ = settings()
    spread = summary.cell_statistics([row], departure_m, ci_level)
    values = []
    for column, (_, unit, _, _) in summary.METRICS.items():
        values.append(f"{spread[column]['mean']:.{RUN_DECIMALS[column]}f} {unit}")
    marks = [mark for key, mark in (("early_departure", "left early"), ("ended_by_contact", "contact"))
             if spread["progress"][key]]
    return ", ".join(values) + (f" (**{', '.join(marks)}**)" if marks else "")


def run_lines(cells: dict, clip_number: int) -> list:
    """Every run of one clip: one row per seed, one column per model."""
    columns = [cells[(clip_number, run_key)] for run_key in summary.MODEL_NAMES]
    lines = [(row_of_models[0]["repeat"], row_of_models[0]["session_seed"], *map(run_text, row_of_models))
             for row_of_models in zip(*columns)]
    return summary.markdown_table(("Run", "Seed", *summary.MODEL_NAMES.values()), lines)


def worked_example(cells: dict) -> str:
    """The numbers of one cell's margin of error."""
    ci_level, _, _, _ = settings()
    clip_number, run_key, column = WORKED_CELL
    cell = spreads_of(cells)[(clip_number, run_key)][column]
    name, unit, _, _ = summary.METRICS[column]
    quantile = summary.t_value(cell["n_valid"], ci_level)
    return (f"{summary.MODEL_NAMES[run_key]}, clip {clip_number}, {name.lower()}: mean = {cell['mean']:.3f} {unit}, "
            f"SD = {cell['sd']:.3f} {unit}, n = {cell['n_valid']}, t = {quantile:.3f}, "
            f"MOE = t × SD / √n = {cell['moe']:.3f} {unit}")


def draw(cells: dict, output_path: Path) -> None:
    """Write the figure: scores in rows, clips in columns, one column of dots per model."""
    ci_level, departure_m, clips, runs_per_clip = settings()
    spreads = spreads_of(cells)
    figure, axes = plt.subplots(len(summary.METRICS), len(clips), figsize=FIGURE_INCHES, sharex=True, sharey="row",
                                layout="constrained")
    figure.patch.set_facecolor("white")
    dot_offsets = np.linspace(*DOT_OFFSETS, runs_per_clip)  # by run number, so equal values stay apart
    for row_index, (column, (name, unit, factor, _)) in enumerate(summary.METRICS.items()):
        highest = max(max(spread[column]["max"], spread[column]["mean"] + spread[column]["moe"])
                      for spread in spreads.values())
        for clip_index in range(len(clips)):
            axis = axes[row_index, clip_index]
            for model_index, (run_key, colour) in enumerate(zip(summary.MODEL_NAMES, MODEL_COLOURS)):
                values = [factor * float(row[column]) for row in cells[(clip_index + 1, run_key)]]
                axis.scatter(model_index + dot_offsets, values, s=30, color=colour, edgecolors="white",
                             linewidths=0.6, zorder=3, clip_on=False)
                cell = spreads[(clip_index + 1, run_key)][column]
                axis.errorbar(model_index + MEAN_OFFSET, cell["mean"], yerr=cell["moe"], color=TEXT_COLOUR,
                              marker="D", markersize=4.5, linewidth=1.5, capsize=4, capthick=1.5, zorder=4)
            axis.set_ylim(0, highest * HEADROOM)
            axis.set_xlim(*X_LIMITS)
            axis.grid(axis="y", color=GRID_COLOUR, linewidth=0.8)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
            axis.spines[["left", "bottom"]].set_color(MUTED_COLOUR)
            axis.tick_params(colors=MUTED_COLOUR, labelcolor=TEXT_COLOUR, labelsize=10)
            if unit == "%":
                limit = factor * summary.FULL_ROUTE
                label = "finish\nline" if column == "route_completed" else "full\nroute"
                axis.set_yticks(range(0, round(limit) + 1, PERCENT_TICK))
                axis.axhline(limit, color=MUTED_COLOUR, linewidth=0.9, linestyle=":", zorder=1)
            else:
                axis.axhline(departure_m, color=TEXT_COLOUR, linewidth=1.1, linestyle=(0, (5, 3)), zorder=2)
                limit, label = departure_m, f"{departure_m:g} m\nlimit"
            axis.text(LIMIT_LABEL_X, limit, label, va="center", ha="left", fontsize=9, color=TEXT_COLOUR,
                      bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=5)
        axes[row_index, 0].set_ylabel(f"{name} ({unit})\n{summary.SCORE_SOURCES[column]}", fontsize=11,
                                      color=TEXT_COLOUR)
    for clip_index, axis in enumerate(axes[0]):
        axis.set_title(f"Clip {clip_index + 1}", fontsize=13, color=TEXT_COLOUR)
    for axis in axes[-1]:
        axis.set_xticks(range(len(summary.MODEL_NAMES)),
                        [model_name.replace(" + ", "\n+ ") for model_name in summary.MODEL_NAMES.values()])
    figure.suptitle(f"Normal drive, {runs_per_clip} runs per model and clip\n"
                    f"Coloured dot: one run. Black diamond and bar: mean ± {100 * ci_level:g} % margin of error.",
                    fontsize=11, color=TEXT_COLOUR)
    figure.savefig(output_path, dpi=FIGURE_DPI, facecolor="white")
    plt.close(figure)


def main(argv=None) -> None:
    """CLI: redraw the figure and print the page's tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-csv", type=Path, default=RUNS_CSV)
    parser.add_argument("--output", type=Path, default=OUTPUT_PNG)
    arguments = parser.parse_args(argv)
    cells = load_cells(arguments.runs_csv)
    draw(cells, arguments.output)
    blocks = [("README table", readme_lines(cells)), ("Detail table", detail_lines(cells))]
    blocks += [(f"All runs, clip {clip_number}", run_lines(cells, clip_number))
               for clip_number in range(1, len(settings()[2]) + 1)]
    blocks.append(("Worked example", [worked_example(cells)]))
    for title, lines in blocks:
        print(f"=== {title}", *lines, "", sep="\n")


if __name__ == "__main__":
    main()
