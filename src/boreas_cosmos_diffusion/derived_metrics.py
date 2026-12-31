"""Derived study formulas with paired episode-bootstrap CIs -> ``outputs/derived_metrics.csv``.

Input: ``outputs/metrics.csv`` (which models and test cells exist) and ``outputs/eval_frames/<slug>__<selection>.npz``
(per-frame primary-horizon errors and path progress, written by eval.py). A cell is (run_key, selection, test_segment, test_run).
Cells with the same episode set share bootstrap draws (``metrics.bootstrap_cell_means``), so every formula that
combines them is bootstrapped jointly (paired). Reads test results only; run it after eval.py.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from boreas_cosmos_diffusion import metrics, runs

DERIVED_COLUMNS = ["metric", "error_axis", "setting", "test_segment", "test_weather", "variant", "value", "ci_low",
                   "ci_high", "defined", "num_seeds"]
PATH_AXIS = "path"  # headline axis
ERROR_COLUMN_BY_AXIS = {PATH_AXIS: "error_path", "total": "error_l2", "lateral": "error_lateral",
                        "longitudinal": "error_longitudinal"}
PATH_FRAME_COLUMNS = ("error_path", "plan_progress", "human_progress")  # NaN on frames without a path
NUM_SEEDS = 1  # one training seed per model; stated next to every comparison in the report
# Checkpoint-selection names the formulas compare (the roles of experiments come from configs/eval.yaml).
REAL_SELECTION, SIM_SELECTION = "val_real", "val_sim"
SNOW_WEATHER, CLEAR_WEATHER = "snow", "clear"
HELDOUT_SEGMENT, TRAIN_SEGMENT = "test_heldout_segment", "test_train_segment"


def _load_cells(metrics_table, frames_dir, axis_column):
    """Return name -> (episode ids, errors) for every policy cell; name = (run_key, selection, segment, run).

    Raises ValueError if a cell mixes recordings or if models disagree on the episode set of one (segment, run):
    the paired bootstrap silently degrades to independent draws otherwise.
    """
    cells = {}
    for (run_key, selection), model_rows in metrics_table.groupby(["run_key", "selection"]):
        with np.load(Path(frames_dir) / f"{run_key.replace('/', '_')}__{selection}.npz") as frames:
            for segment, test_run in model_rows[["test_segment", "test_run"]].drop_duplicates().itertuples(index=False):
                keep = (frames["test_segment"] == segment) & (frames["test_run"] == test_run)
                if axis_column in PATH_FRAME_COLUMNS:  # a standing human gives no path: frame not counted
                    keep &= np.isfinite(frames["human_progress"])
                cells[(run_key, selection, segment, test_run)] = (frames["episode_index"][keep], frames[axis_column][keep])
            # shortcut: no drive-clustered bootstrap; add it when a cell pools 2+ snow test recordings.
            # One test recording per cell: an episode must not appear under two recordings of one model and segment.
            for segment in model_rows["test_segment"].unique():
                in_segment = frames["test_segment"] == segment
                pairs = set(zip(frames["episode_index"][in_segment].tolist(), frames["test_run"][in_segment].tolist()))
                if len(pairs) != len({episode for episode, _ in pairs}):
                    raise ValueError(f"{run_key}/{selection}/{segment}: an episode appears in 2+ recordings")
    episode_sets = {}
    for (run_key, selection, segment, test_run), (episode_ids, _) in cells.items():
        episode_set = frozenset(np.unique(episode_ids).tolist())
        if episode_sets.setdefault((segment, test_run), episode_set) != episode_set:
            raise ValueError(f"{run_key}/{selection}: episode set differs from other models on {segment}/{test_run}; "
                             "paired bootstrap needs identical episode sets")
    return cells


def _pace_rows(metrics_table, frames_dir, cell_weather, model_info, config):
    """One ``pace_ratio`` row per policy cell (ratio of the resampled sums) and {cell name: pace ratio}."""
    plan_cells, human_cells = (_load_cells(metrics_table, frames_dir, column)
                               for column in ("plan_progress", "human_progress"))
    # Same cells in the same order and seed as the path-error cells, so these are the same episode resamples.
    plan_draws, human_draws = (metrics.bootstrap_cell_means(cells, config["bootstrap_resamples"], config["bootstrap_seed"])
                               for cells in (plan_cells, human_cells))
    paces, rows = {}, []
    for name, (_, plan_progress) in plan_cells.items():
        run_key, selection, segment, test_run = name
        paces[name] = metrics.pace_ratio(plan_progress, human_cells[name][1])
        with np.errstate(divide="ignore", invalid="ignore"):
            summary = metrics.summarize_formula({name: plan_draws[name] / human_draws[name]}, paces,
                                                lambda values: values[name], ci_level=config["ci_level"])
        rows.append({"metric": "pace_ratio", "error_axis": PATH_AXIS, "setting": model_info[run_key][2],
                     "test_segment": segment, "test_weather": cell_weather[(segment, test_run)],
                     "variant": f"{model_info[run_key][0]}/{selection}/{test_run}", "num_seeds": NUM_SEEDS, **summary})
    return rows, paces


def _derived_rows_for_axis(axis, cells, cell_weather, model_info, roles, config, paces):
    """All formula rows for one error axis. ``model_info``: run_key -> (experiment, dose percent or None, setting)."""
    draws = metrics.bootstrap_cell_means(cells, config["bootstrap_resamples"], config["bootstrap_seed"])
    points = {name: np.float64(values.mean() if len(values) else np.nan) for name, (_, values) in cells.items()}
    rows = []

    def emit(metric, segment, variant, formula, run_key, weather=SNOW_WEATHER, value_override=None,
             defined=None, null_ci=False):
        """Summarize ``formula`` over draws and append one output row; ``run_key`` supplies the setting."""
        summary = metrics.summarize_formula(draws, points, formula, ci_level=config["ci_level"])
        if value_override is not None:
            summary["value"] = value_override
        if defined is not None:
            summary["defined"] = defined
        if null_ci:
            summary["ci_low"] = summary["ci_high"] = float("nan")
        rows.append({"metric": metric, "error_axis": axis, "setting": model_info[run_key][2], "test_segment": segment,
                     "test_weather": weather, "variant": variant, "num_seeds": NUM_SEEDS, **summary})

    def label(model, test_run):
        return f"{model_info[model[0]][0]}/{model[1]}/{test_run}"

    models = sorted({(run_key, selection) for run_key, selection, _, _ in cells})
    clear_run_by_segment = {}
    for _, _, segment, test_run in cells:
        if cell_weather[(segment, test_run)] == CLEAR_WEATHER:
            clear_run_by_segment.setdefault(segment, set()).add(test_run)
    snow_cells = sorted({(segment, test_run) for (segment, test_run), weather in cell_weather.items()
                         if weather == SNOW_WEATHER})
    baseline = next((model for model in models if model_info[model[0]][0] == roles["baseline"]), None)

    def cell(model, segment, test_run):
        return (model[0], model[1], segment, test_run)

    for segment, snow_run in snow_cells:
        if baseline is None:
            continue
        base_snow = cell(baseline, segment, snow_run)
        # snow_gain needs only the two snow cells, so it does not depend on the clear-recording count.
        for model in models:
            snow_key = cell(model, segment, snow_run)
            if model != baseline and snow_key in cells and base_snow in cells:
                emit("snow_gain", segment, label(model, snow_run),
                     lambda values, m=snow_key: values[base_snow] - values[m], model[0])
        clear_runs = clear_run_by_segment.get(segment, set())
        if len(clear_runs) != 1:
            warnings.warn(f"{segment}: {len(clear_runs)} clear recordings (need exactly 1); skipping gap, "
                          "snow_specific_gain and clear_regression for this segment")
            continue
        clear_run = next(iter(clear_runs))
        base_clear = cell(baseline, segment, clear_run)
        for model in models:
            snow_key, clear_key = cell(model, segment, snow_run), cell(model, segment, clear_run)
            if snow_key not in cells:
                continue
            if clear_key in cells:  # a model tested on snow only has no gap of its own
                emit("gap", segment, label(model, snow_run),
                     lambda values, a=snow_key, b=clear_key: metrics.gap(values[a], values[b]), model[0])
            if model == baseline or base_snow not in cells or base_clear not in cells:
                continue
            if clear_key not in cells:
                continue
            emit("snow_specific_gain", segment, label(model, snow_run),
                 lambda values, m=snow_key, c=clear_key: metrics.snow_specific_gain(
                     values[m], values[base_snow], values[c], values[base_clear]), model[0])
            emit("clear_regression", segment, label(model, clear_run),
                 lambda values, c=clear_key: metrics.clear_regression(values[c], values[base_clear]), model[0],
                 weather=CLEAR_WEATHER)
    # Segment penalty: same model, a snow recording tested on both segments (held-out minus train).
    for model in models:
        for snow_run in sorted({run for _, run in snow_cells}):
            heldout_key, train_key = cell(model, HELDOUT_SEGMENT, snow_run), cell(model, TRAIN_SEGMENT, snow_run)
            if heldout_key in cells and train_key in cells:
                emit("segment_penalty", HELDOUT_SEGMENT, label(model, snow_run),
                     lambda values, h=heldout_key, t=train_key: metrics.segment_penalty(values[h], values[t]), model[0])
    models_by_role = {(model_info[run_key][0], selection): (run_key, selection) for run_key, selection in models}
    for segment, snow_run in snow_cells:
        def snow_key_of(experiment, selection):
            model = models_by_role.get((experiment, selection))
            return cell(model, segment, snow_run) if model else None
        headline, unadjusted = roles["headline"], roles["unadjusted"]
        # sim vs sim-adj: ADE_sim - ADE_sim-adj on the same selection (positive = behaviour augmentation helps).
        for selection in (REAL_SELECTION, SIM_SELECTION):
            sim_key, adj_key = snow_key_of(unadjusted, selection), snow_key_of(headline, selection)
            if sim_key in cells and adj_key in cells:
                emit("sim_vs_sim_adj", segment, f"{selection}/{snow_run}",
                     lambda values, s=sim_key, a=adj_key: values[s] - values[a], adj_key[0])
        # simval vs realval pick of one run: ADE(val_sim pick) - ADE(val_real pick).
        for experiment in (headline, unadjusted):
            sim_pick, real_pick = snow_key_of(experiment, SIM_SELECTION), snow_key_of(experiment, REAL_SELECTION)
            if sim_pick in cells and real_pick in cells:
                emit("simval_vs_realval", segment, f"{experiment}/{snow_run}",
                     lambda values, s=sim_pick, r=real_pick: values[s] - values[r], sim_pick[0])
        # Dose response: gain = ADE_headline - ADE_dose, first dose whose gain CI lower bound > 0.
        reference = runs.dose_reference_selection({pick for experiment, pick in models_by_role if experiment == headline})
        reference_key = snow_key_of(headline, reference)
        dose_models = sorted((model_info[model[0]][1], model) for model in models
                             if model_info[model[0]][1] is not None and model[1] == REAL_SELECTION
                             and cell(model, segment, snow_run) in cells)
        if reference_key in cells and dose_models:
            ci_lows = []
            for dose, dose_model in dose_models:
                dose_key = cell(dose_model, segment, snow_run)
                emit("dose_gain", segment, label(dose_model, snow_run),
                     lambda values, r=reference_key, d=dose_key: values[r] - values[d], dose_model[0])
                # a dose that barely moves is not an improvement, whatever its path error
                too_slow = axis == PATH_AXIS and paces[dose_key] < config["pace_ratio_min_credible"]
                ci_lows.append(float("-inf") if too_slow else rows[-1]["ci_low"])
            first_dose = metrics.first_significant_dose([dose for dose, _ in dose_models], ci_lows)
            emit("first_significant_dose", segment, f"{headline}/{reference}/{snow_run}",
                 lambda values, r=reference_key: values[r], reference_key[0],
                 value_override=float("nan") if first_dose is None else float(first_dose),
                 defined=first_dose is not None, null_ci=True)
    return rows


def compute_derived_metrics(metrics_csv, frames_dir, config):
    """Build the derived table (columns ``DERIVED_COLUMNS``) from metrics.csv and the per-frame npz files."""
    metrics_table = pd.read_csv(metrics_csv)
    metrics_table = metrics_table[metrics_table["model"] == "policy"]
    cell_weather = {(row.test_segment, row.test_run): row.test_weather
                    for row in metrics_table.itertuples(index=False)}
    # Experiment, dose (None for non-dose runs) and setting per run, read from metrics.csv columns (not run_key text).
    model_info = {row.run_key: (row.experiment, None if pd.isna(row.real_dose_percent) else int(row.real_dose_percent),
                                row.setting) for row in metrics_table.itertuples(index=False)}
    roles = config["comparison_experiments"]
    rows, paces = _pace_rows(metrics_table, frames_dir, cell_weather, model_info, config)
    for axis, axis_column in ERROR_COLUMN_BY_AXIS.items():
        cells = _load_cells(metrics_table, frames_dir, axis_column)
        rows += _derived_rows_for_axis(axis, cells, cell_weather, model_info, roles, config, paces)
    return pd.DataFrame(rows, columns=DERIVED_COLUMNS)


def main():
    """CLI: write ``derived_metrics_csv`` from ``metrics_csv`` and ``eval_frames_dir`` (all from configs/eval.yaml)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=metrics.EVAL_CONFIG_PATH)
    config_path = parser.parse_args().config
    config = metrics.load_eval_config(config_path)
    table = compute_derived_metrics(config["metrics_csv"], config["eval_frames_dir"], config)
    Path(config["derived_metrics_csv"]).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(config["derived_metrics_csv"], index=False)


if __name__ == "__main__":
    main()
