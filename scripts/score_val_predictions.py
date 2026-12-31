"""Compare val predictions of several models: one row per label plus constant velocity, path error with pace ratio.

python scripts/score_val_predictions.py --predictions LABEL=NPZ [LABEL=NPZ ...] --output-csv PATH [--banner TEXT]
Every label after the first also gets its paired path-error and ADE differences to the first (label minus first).
NPZ files come from predict_val; val only, nothing here reads test data. CIs resample whole episodes (configs/eval.yaml).
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import yaml

from boreas_cosmos_diffusion import metrics
from boreas_cosmos_diffusion.predict import two_second_subset
from boreas_cosmos_diffusion.prediction_sets import load_prediction_sets, parse_label_paths
from boreas_cosmos_diffusion.report import pace_text

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_LABEL = "constant_velocity"
PLANAR_AXES = 2  # forward, left
ID_COLUMNS = ("label", "run_key", "adapter_sha256", "checkpoint_step", "num_frames", "num_episodes")
CI_COLUMNS = ("path_error_ci_low", "path_error_ci_high", "pace_ratio_ci_low", "pace_ratio_ci_high",
              "ADE_ci_low", "ADE_ci_high")
DIFFERENCE_SUFFIX = "_diff_to_first"  # this label minus the first; negative = closer to the human
DIFFERENCE_QUANTITIES = ("path_error", "ADE")
DIFFERENCE_NAME = f"{DIFFERENCE_QUANTITIES[0]}{DIFFERENCE_SUFFIX}"
DIFFERENCE_COLUMNS = tuple(f"{quantity}{DIFFERENCE_SUFFIX}{bound}" for quantity in DIFFERENCE_QUANTITIES
                           for bound in ("", "_ci_low", "_ci_high"))
# Printed table: the CSV keeps the full hashes and every column.
PRINTED_COLUMNS = ("label", "run_key", "checkpoint_step", "num_frames", "num_path_frames", "path_error", "pace_ratio",
                   *CI_COLUMNS, *DIFFERENCE_COLUMNS, "ADE", "ADE_lateral", "ADE_longitudinal")


def parse_predictions(pairs):
    """parse_label_paths, with the baseline's label reserved."""
    paths = parse_label_paths(pairs)
    if BASELINE_LABEL in paths:
        raise ValueError(f"label {BASELINE_LABEL!r} is reserved for the baseline row")
    return paths


def score(prediction_sets, config, data_prep):
    """One row dict per label plus constant velocity."""
    first = next(iter(prediction_sets.values()))
    targets, episode_index = first["targets"][..., :PLANAR_AXES], first["episode_index"]
    baseline = metrics.constant_velocity(first["speed_mps"], 1.0 / data_prep["trajectory_step_s"], targets.shape[1])
    models = {label: (arrays["predictions"][..., :PLANAR_AXES],
                      {key: str(arrays[key]) for key in ("run_key", "adapter_sha256", "checkpoint_step")})
              for label, arrays in prediction_sets.items()}
    models[BASELINE_LABEL] = (baseline, {"run_key": BASELINE_LABEL, "adapter_sha256": "", "checkpoint_step": ""})
    rows, cells = [], {"path_error": {}, "plan_progress": {}, "human_progress": {}, "ADE": {}}
    for label, (prediction, identity) in models.items():
        primary, target_primary = two_second_subset(prediction), two_second_subset(targets)
        frame_errors = metrics.path_frame_errors(primary, targets, target_primary, config["path_min_length_m"],
                                                 config["path_min_chord_m"])
        has_path = np.isfinite(frame_errors["human_progress"])
        for name, values in frame_errors.items():
            cells[name][label] = (episode_index[has_path], values[has_path])
        # ADE needs no path direction, so it counts every frame
        cells["ADE"][label] = (episode_index, metrics.step_errors(primary, target_primary).mean(axis=1))
        rows.append({"label": label, **identity, "num_frames": len(targets),
                     "num_episodes": len(np.unique(episode_index)),
                     **metrics.waypoint_metrics(primary, target_primary, prediction, targets, data_prep["target_hz"])})
    # One seed and one episode set for every quantity and label, so the resamples are shared.
    draws = {name: metrics.bootstrap_cell_means(by_label, config["bootstrap_resamples"], config["bootstrap_seed"])
             for name, by_label in cells.items()}
    first_row = rows[0]
    for row in rows:
        label = row["label"]
        with np.errstate(divide="ignore", invalid="ignore"):
            resampled = {"path_error": draws["path_error"][label], "ADE": draws["ADE"][label],
                         "pace_ratio": draws["plan_progress"][label] / draws["human_progress"][label]}
        for name, values in resampled.items():
            summary = metrics.summarize_formula({name: values}, {name: row[name]}, lambda by_name: by_name[name],
                                                ci_level=config["ci_level"])
            row[f"{name}_ci_low"], row[f"{name}_ci_high"] = summary["ci_low"], summary["ci_high"]
        if row is first_row:
            row.update(dict.fromkeys(DIFFERENCE_COLUMNS, ""))
            continue
        # same frames and same resamples for every label, so the per-draw difference is paired
        for quantity in DIFFERENCE_QUANTITIES:
            difference = metrics.summarize_formula(
                draws[quantity], {entry["label"]: entry[quantity] for entry in rows},
                lambda by_label: by_label[label] - by_label[first_row["label"]], ci_level=config["ci_level"])
            column = f"{quantity}{DIFFERENCE_SUFFIX}"
            row.update({column: difference["value"], f"{column}_ci_low": difference["ci_low"],
                        f"{column}_ci_high": difference["ci_high"]})
    return rows


def markdown_table(rows, min_credible):
    """The printed table: path_error and pace_ratio adjacent, too-slow models marked."""
    def cell_text(row, column):
        value = row[column]
        if column == "pace_ratio":
            return pace_text(value, min_credible)
        return f"{value:.3f}" if isinstance(value, float) else str(value)

    lines = ["| " + " | ".join(PRINTED_COLUMNS) + " |", "|" + "---|" * len(PRINTED_COLUMNS)]
    lines += ["| " + " | ".join(cell_text(row, column) for column in PRINTED_COLUMNS) + " |" for row in rows]
    return "\n".join(lines)


def main():
    """CLI: write the CSV and print the markdown table."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", nargs="+", required=True, metavar="LABEL=NPZ")
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--banner", default="")
    args = parser.parse_args()
    config = metrics.load_eval_config(REPO_ROOT / "configs/eval.yaml")
    data_prep = yaml.safe_load((REPO_ROOT / "configs/data_prep.yaml").read_text())["preprocess"]
    rows = score(load_prediction_sets(parse_predictions(args.predictions)), config, data_prep)
    columns = [*ID_COLUMNS, *(name for name in rows[0] if name not in (*ID_COLUMNS, *CI_COLUMNS, *DIFFERENCE_COLUMNS, "label")),
               *CI_COLUMNS, *DIFFERENCE_COLUMNS, "banner"]
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(dict.fromkeys(columns)))
        writer.writeheader()
        writer.writerows({**row, "banner": args.banner} for row in rows)
    if args.banner:
        print(args.banner)
    print(markdown_table(rows, config["pace_ratio_min_credible"]))


if __name__ == "__main__":
    main()
