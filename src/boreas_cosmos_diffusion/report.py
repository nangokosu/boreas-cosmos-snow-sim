"""Results report: ``outputs/metrics.csv`` + ``outputs/derived_metrics.csv`` -> ``outputs/report/results.md`` + PNG figures.

Computes no new statistics beyond ratios of existing columns (ADE / ADE_cv).
Headline and verdict use path error, always with the pace ratio beside it. Reads test results only; run after
eval.py and derived_metrics.py. Experiment roles come from ``configs/eval.yaml`` ``comparison_experiments``.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from boreas_cosmos_diffusion import derived_metrics, metrics, runs  # noqa: E402

CELL_COLUMNS = ["test_segment", "test_run"]
AXES_PATH_FIRST = ["path", "total", "lateral", "longitudinal"]  # path error is the headline axis
HEADLINE_AXIS = derived_metrics.PATH_AXIS
TOO_SLOW_TEXT = "TOO SLOW TO CREDIT"
MICROSECONDS_PER_MINUTE = 60e6
EXPERIMENTS_YAML = Path(__file__).resolve().parents[2] / "configs" / "experiments.yaml"
DEFAULT_REPORT_DIR = "outputs/report"  # shortcut: no eval.yaml key yet; add one when the folder has to be configurable
SINGLE_DOSE_LINE = "Only one dose was tested, so there is no dose curve."
NOT_TESTED_LINE = "Not in the test matrix (configs/eval.yaml test_models, test_drives)."
HELDOUT_NOTE = "`test_heldout_segment` is mostly the train segment's streets driven the opposite way: a direction/viewpoint test, not an unseen place."
ONE_SEED_NOTE = "One training seed per model: training-seed variance is not measured."
DOSE_MULTIPLICITY_NOTE = ("Each dose is tested at 95 % in sequence with no multiplicity correction, on one seed and one snow "
                          "recording, so the false-positive rate of the first-significant-dose pick is not controlled.")
# Fixed caveats; write_report adds the ones that depend on what was tested.
CAVEATS = [
    "`test_heldout_segment` is mostly the train segment's streets driven in the opposite direction (out-and-back "
    "route): it tests direction/viewpoint transfer, not an unseen place. This applies to every `test_heldout_segment` number.",
    "No real-only arm: the dose arms show real data on top of synthetic only; dose is confounded with sampling share.",
    "All results are open-loop and camera-only.",
]
HELDOUT_ONLY_CAVEAT = (
    "The {runs} held-out-segment row {use}; {dose_runs} trained on the train segment "
    "of the same recording, the same day (`snow_train`). The snow_ind prompts in use were written without seeing this "
    "recording.")
BARE_ROAD_DRIVE = "2021-02-02-14-07"  # snow beside its road, none on it
DRIVE_CHANGE_NOTE = ("The snow test drive was changed after the open-loop scores of 2021-02-02-14-07 were seen, "
                     "because its road is bare.")
SAME_DAY_LINE = "Same-day: the real-dose arms trained on the train segment of the snow test recording."
RULE_FIXED_NOTE = ("The rule for the held-out segment alone was fixed after those scores were seen and before any score on "
                   "this drive existed.")
NO_FAMILIAR_ROAD_LINE = "Not computed: no snow drive is tested on both segments."
NO_HELDOUT_ONLY_CAVEAT = "2021-01-26-11-22 is not tested: no snow recording has a held-out-segment row only."


def test_matrix_complete(metrics_rows, expected_runs):
    """True iff every expected (run_key, selection, drive) has a policy row in every segment the table has for that drive.

    A drive's segments are the union over policy and constant-velocity rows, so a cell missing for one model is caught;
    a drive with no cell at all fails. Raises ValueError on empty ``expected_runs`` (it would pass vacuously).
    """
    if not expected_runs:
        raise ValueError("expected_runs is empty: nothing to check the matrix against")
    cells = set(map(tuple, metrics_rows[CELL_COLUMNS].values))
    policy_rows = metrics_rows[metrics_rows["model"] == "policy"]
    present = set(map(tuple, policy_rows[["run_key", "selection", *CELL_COLUMNS]].values))
    for run_key, selection, drive in expected_runs:
        drive_cells = [cell for cell in cells if cell[1] == drive]
        if not drive_cells or any((run_key, selection, *cell) not in present for cell in drive_cells):
            return False
    return True


def expected_runs_from_experiments(experiments_yaml):
    """(run_key, selection, drive) triples under test, from eval.yaml and splits.yaml beside experiments.yaml."""
    eval_config = yaml.safe_load(Path(experiments_yaml).with_name("eval.yaml").read_text())
    splits_config = yaml.safe_load(Path(experiments_yaml).with_name("splits.yaml").read_text())
    # raises for a test_models pair that experiments.yaml does not have
    runs.limit_to_test_models(runs.expand_runs(runs.load_experiments_config(experiments_yaml)), eval_config["test_models"])
    drive_models = runs.test_drive_models(eval_config.get("test_drives"), eval_config["test_models"],
                                          splits_config["drives"]["test"])
    return [(*pair, drive) for drive, pairs in drive_models.items() for pair in pairs]


def _markdown_table(table):
    """Render a DataFrame of strings as a markdown table."""
    if table.empty:
        return "(no rows)"
    header = "| " + " | ".join(table.columns) + " |\n|" + "---|" * len(table.columns) + "\n"
    return header + "".join("| " + " | ".join(map(str, row)) + " |\n" for row in table.itertuples(index=False))


def _format_interval(row):
    """``value [ci_low, ci_high]`` or ``undefined`` (a first_significant_dose row with no qualifying dose)."""
    if not row.defined:
        return "undefined (no dose qualifies; see the dose gain rows)"
    if pd.isna(row.ci_low):
        return f"{row.value:.3f}"
    return f"{row.value:.3f} [{row.ci_low:.3f}, {row.ci_high:.3f}]"


def pace_text(pace, min_credible):
    """Pace ratio cell, marked when the plan is too slow to be credited with anything."""
    return f"{pace:.3f}" + (f" {TOO_SLOW_TEXT}" if pace < min_credible else "")


def _variant_paces(row, metrics_table, min_credible):
    """Pace of every model a path-axis derived row compares (a variant may leave experiment or selection open).

    A segment penalty compares one model across both segments, so it shows both; first_significant_dose shows none
    (its variant names the reference arm, not the dose in ``value``).
    """
    if row.metric == "first_significant_dose":
        return ""
    parts = row.variant.split("/")
    both_segments = row.metric == "segment_penalty"
    segments = ([derived_metrics.TRAIN_SEGMENT, derived_metrics.HELDOUT_SEGMENT] if both_segments
                else [row.test_segment])
    matching = metrics_table[(metrics_table["model"] == "policy") & metrics_table["test_segment"].isin(segments)
                             & (metrics_table["test_run"] == parts[-1])]
    for part in parts[:-1]:
        column = "experiment" if part in set(matching["experiment"]) else "selection"
        matching = matching[matching[column] == part]
    if len(matching) == 1:
        return pace_text(matching["pace_ratio"].iloc[0], min_credible)
    return ", ".join(f"{model.test_segment if both_segments else f'{model.experiment}/{model.selection}'} "
                     f"{pace_text(model.pace_ratio, min_credible)}"
                     for model in matching.itertuples(index=False))


def _split_variant(variant):
    """``sim-adj/val_real/snow-1`` -> (experiment, selection, test_run); every label ends with the test recording.

    Labels with two parts (``val_real/snow-1``, ``sim-adj/snow-1``) have no experiment or selection respectively.
    """
    parts = variant.split("/")
    return parts[0], "/".join(parts[1:-1]), parts[-1]


def _derived_table(derived, metric, tags_by_run, metrics_table, min_credible):
    """Rows of one metric as a formatted table (path first) with each recording's tags, plus the standing notes."""
    selected = derived[derived["metric"] == metric].copy()
    selected["axis_order"] = selected["error_axis"].map(AXES_PATH_FIRST.index)
    selected = selected.sort_values(["axis_order", "test_segment", "variant"])
    table = pd.DataFrame({"error axis": selected["error_axis"], "test segment": selected["test_segment"],
                          "variant (experiment/selection/test run)": selected["variant"],
                          "tags": [tags_by_run.get(variant.rsplit("/", 1)[-1], "?") for variant in selected["variant"]],
                          "value [95% CI]": [_format_interval(row) for row in selected.itertuples(index=False)],
                          "pace ratio (path rows)": [
                              _variant_paces(row, metrics_table, min_credible) if row.error_axis == HEADLINE_AXIS else ""
                              for row in selected.itertuples(index=False)]})
    text = _markdown_table(table)
    if table.empty:
        return text
    if (table["test segment"] == derived_metrics.HELDOUT_SEGMENT).any():
        text += f"\n_{HELDOUT_NOTE}_\n"
    return text + f"\n_{ONE_SEED_NOTE}_\n"


def _snow_gain_cells(derived, headline, selection):
    """(test_segment, test_run) -> row of the headline arm's path-error ``snow_gain`` for one checkpoint pick."""
    rows = derived[(derived["metric"] == "snow_gain") & (derived["error_axis"] == HEADLINE_AXIS)]
    cells = {}
    for row in rows.itertuples(index=False):
        experiment, row_selection, test_run = _split_variant(row.variant)
        if experiment == headline and row_selection == selection:
            cells[(row.test_segment, test_run)] = row
    return cells


def _comparison_word(row):
    """CI above 0 -> beats, CI below 0 -> worse than, CI including 0 -> inconclusive vs the baseline."""
    if row.ci_low > 0:
        return "beats baseline"
    return "worse than baseline" if row.ci_high < 0 else "inconclusive vs baseline"


def _verdict_for_pick(cells, label, judged_runs, separate_runs, needed, slow_cells, flag):
    """One verdict line (plus the held-out-only lines) for the cells of a single checkpoint pick.

    ``judged_runs`` are judged on the ``needed`` segments; ``flag`` is appended to the verdict line.

    A cell in ``slow_cells`` (headline pace below the credible minimum) never counts as beating the baseline.
    """
    separate = "".join(f"\n\n{run} (held-out segment only, separate row, outside the verdict, {label}): "
                       + (f"path-error snow gain {_format_interval(cells[(derived_metrics.HELDOUT_SEGMENT, run)])}"
                          + (f" {TOO_SLOW_TEXT}" if (derived_metrics.HELDOUT_SEGMENT, run) in slow_cells else "")
                          if (derived_metrics.HELDOUT_SEGMENT, run) in cells else "no snow_gain row")
                       + f". {HELDOUT_NOTE} Same-day with `snow_train`."
                       for run in separate_runs)
    separate = flag + separate
    if not judged_runs or any((segment, run) not in cells for run in judged_runs for segment in needed):
        return f"Verdict ({label}): cannot be evaluated (a path-error snow_gain row for the headline arm is missing)." + separate
    if not all(math.isfinite(cells[(segment, run)].ci_low) for run in judged_runs for segment in needed):
        return f"Verdict ({label}): cannot be evaluated (a path-error snow_gain CI for the headline arm is not finite)." + separate
    beats = {(segment, run): bool(cells[(segment, run)].ci_low > 0) and (segment, run) not in slow_cells
             for run in judged_runs for segment in needed}
    detail = ", ".join(f"{run} {segment}: "
                       + (TOO_SLOW_TEXT if (segment, run) in slow_cells else _comparison_word(cells[(segment, run)]))
                       for (segment, run) in sorted(beats))
    return f"Verdict ({label}): {'NOT FALSIFIED' if all(beats.values()) else 'FALSIFIED'} ({detail}; snow path error)." + separate


def _tested_selections(config, experiment):
    """Checkpoint picks of one experiment that are in the test matrix."""
    return {selection for run_key, selection in config["test_models"] if run_key.split("/")[1] == experiment}


def _snow_runs(metrics_table):
    """(snow recordings tested on both segments, snow recordings tested on the held-out segment only)."""
    snow = metrics_table[(metrics_table["model"] == "policy") & (metrics_table["test_weather"] == derived_metrics.SNOW_WEATHER)]
    segments_by_run = snow.groupby("test_run")["test_segment"].agg(set)
    needed = {derived_metrics.TRAIN_SEGMENT, derived_metrics.HELDOUT_SEGMENT}
    return (sorted(run for run, segments in segments_by_run.items() if needed <= segments),
            sorted(run for run, segments in segments_by_run.items() if segments == {derived_metrics.HELDOUT_SEGMENT}))


def falsification_verdict(derived, metrics_table, config):
    """Apply the falsification rule to path-error ``snow_gain`` rows (baseline_snow - headline_snow), once per pick.

    The headline arm has two picks from one run; one verdict is printed per pick in the matrix, val_sim (strictly zero
    real snow) first, then val_real. "Beats" on a cell = CI lower bound above 0. A verdict covers snow recordings tested
    on both segments: FALSIFIED if the headline fails to beat the baseline on any such cell (including gaining on
    test_train_segment but not on test_heldout_segment). A snow recording tested on the held-out segment only (the
    separate row) is reported on its own line per pick, outside the verdict. When every snow recording is held-out only,
    the verdict is judged on that segment alone and always flagged not conclusive.
    """
    headline = config["comparison_experiments"]["headline"]
    snow = metrics_table[(metrics_table["model"] == "policy") & (metrics_table["test_weather"] == derived_metrics.SNOW_WEATHER)]
    judged_runs, separate_runs = _snow_runs(metrics_table)
    needed, flag = [derived_metrics.TRAIN_SEGMENT, derived_metrics.HELDOUT_SEGMENT], ""
    if not judged_runs and separate_runs:
        judged_runs, separate_runs, needed = separate_runs, [], [derived_metrics.HELDOUT_SEGMENT]
        judged = snow[(snow["experiment"] == headline) & snow["test_run"].isin(judged_runs)]
        # both picks of the headline are scored on the same episodes, one row per recording
        episodes = int(judged.drop_duplicates("test_run")["num_episodes"].sum())
        flag = f" Flag: not conclusive, true only for these pieces ({episodes} episodes)."
    picks = [(derived_metrics.SIM_SELECTION, f"{derived_metrics.SIM_SELECTION} pick, zero real snow"),
             (derived_metrics.REAL_SELECTION, f"{derived_metrics.REAL_SELECTION} pick")]
    picks = [pick for pick in picks if pick[0] in _tested_selections(config, headline)]
    slow = snow[(snow["experiment"] == headline) & (snow["pace_ratio"] < config["pace_ratio_min_credible"])]
    return "\n\n".join(_verdict_for_pick(
        _snow_gain_cells(derived, headline, selection), label, judged_runs, separate_runs, needed,
        set(map(tuple, slow[slow["selection"] == selection][CELL_COLUMNS].values)), flag) for selection, label in picks)


def dose_minutes(metrics_table, splits_json, episodes_csv):
    """Real-snow minutes per dose %: sum of (last - first timestamp) over the real train episodes of each dose run."""
    splits = json.loads(Path(splits_json).read_text())
    episodes = pd.read_csv(episodes_csv).set_index("episode_index")
    minutes = {}
    dose_runs = metrics_table.dropna(subset=["real_dose_percent"]).groupby("real_dose_percent")["run_key"].first()
    for dose, run_key in dose_runs.items():
        if run_key not in splits:
            raise ValueError(f"{run_key} (dose {dose}) is missing from {splits_json}")
        real = episodes.loc[episodes.index.intersection(splits[run_key]["train"])]
        real = real[real["source"] == "real"]
        minutes[int(dose)] = float((real["last_timestamp_us"] - real["first_timestamp_us"]).sum() / MICROSECONDS_PER_MINUTE)
    return minutes


def dose_response_figure(derived, metrics_table, minutes_by_dose, output_dir, min_credible):
    """Plot path-error dose_gain (headline - dose) vs real fraction and vs real minutes; return the PNG path or None."""
    gains = derived[(derived["metric"] == "dose_gain") & (derived["error_axis"] == HEADLINE_AXIS)].copy()
    if gains.empty:
        return None
    # Dose % of each variant's experiment comes from metrics.csv, not from experiment-name text: experiments are set only in the config.
    dose_by_experiment = metrics_table.dropna(subset=["real_dose_percent"]).groupby("experiment")["real_dose_percent"].first()
    gains["test_run"] = [_split_variant(variant)[2] for variant in gains["variant"]]
    gains["dose"] = [int(dose_by_experiment[_split_variant(variant)[0]]) for variant in gains["variant"]]
    policy = metrics_table[metrics_table["model"] == "policy"]
    slow = policy[policy["pace_ratio"] < min_credible]
    slow_keys = set(zip(slow["experiment"], slow["selection"], slow["test_segment"], slow["test_run"]))
    gains["too_slow"] = [(*_split_variant(row.variant)[:2], row.test_segment, row.test_run) in slow_keys
                         for row in gains.itertuples(index=False)]
    missing_doses = set(gains["dose"]) - set(minutes_by_dose)
    if minutes_by_dose and missing_doses:
        raise ValueError(f"no real-minutes for doses {sorted(missing_doses)}")
    panels = [("real fraction of snow_train (%)", lambda dose: dose)]
    if minutes_by_dose:
        panels.append(("real snow minutes", lambda dose: minutes_by_dose[dose]))
    figure, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4), squeeze=False)
    for axis, (label, to_x) in zip(axes[0], panels):
        for (segment, test_run), group in gains.groupby(["test_segment", "test_run"]):
            group = group.sort_values("dose")
            axis.errorbar([to_x(dose) for dose in group["dose"]], group["value"],
                          # float rounding can give a zero-width CI a tiny negative arm
                          yerr=[(group["value"] - group["ci_low"]).clip(lower=0),
                                (group["ci_high"] - group["value"]).clip(lower=0)],
                          marker="o", capsize=3, label=f"{segment} {test_run}")
        for row in gains[gains["too_slow"]].itertuples(index=False):
            axis.annotate(TOO_SLOW_TEXT, (to_x(row.dose), row.value), fontsize=7)
        axis.axhline(0, color="grey", linewidth=1)
        axis.set_xlabel(label)
        axis.set_ylabel("path error gain over headline (m)")
        axis.legend(frameon=False)
    figure.tight_layout()
    path = Path(output_dir) / "dose_response.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def _cell_table(metrics_table, min_credible):
    """Per model and cell, then constant velocity (the reference a snow model must also beat): path error with pace
    ratio, ADE (total, lateral, longitudinal) and ADE / ADE_cv."""
    constant = metrics_table[metrics_table["model"] == "constant_velocity"].set_index(CELL_COLUMNS)["ADE"]
    order = ["test_segment", "test_run", "run_key", "selection"]
    policy = pd.concat([metrics_table[metrics_table["model"] == model].sort_values(order)
                        for model in ("policy", "constant_velocity")])
    return pd.DataFrame({
        "run_key / selection": [f"{run_key} / {selection}" if model == "policy" else f"{run_key} (reference)"
                                for run_key, selection, model in zip(policy["run_key"], policy["selection"], policy["model"])],
        "test segment": policy["test_segment"], "test run": policy["test_run"],
        "weather": policy["test_weather"], "tags": policy["tags"],
        "path_error": policy["path_error"].map("{:.3f}".format),
        "pace_ratio": [pace_text(pace, min_credible) for pace in policy["pace_ratio"]],
        "path frames": policy["num_path_frames"].map("{:.0f}".format),
        "ADE": policy["ADE"].map("{:.3f}".format), "lateral": policy["ADE_lateral"].map("{:.3f}".format),
        "longitudinal": policy["ADE_longitudinal"].map("{:.3f}".format),
        "ADE / ADE_cv": [f"{ade / constant[(segment, run)]:.3f}" if (segment, run) in constant.index else "n/a"
                         for ade, segment, run in zip(policy["ADE"], policy["test_segment"], policy["test_run"])]})


def write_report(metrics_csv, derived_csv, config, output_dir, expected_runs, splits_json=None, episodes_csv=None):
    """Write ``results.md`` (+ figures) into ``output_dir`` and return the results.md path."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_table, derived = pd.read_csv(metrics_csv), pd.read_csv(derived_csv)
    roles = config["comparison_experiments"]
    minutes = dose_minutes(metrics_table, splits_json, episodes_csv) if splits_json and episodes_csv else {}
    min_credible = config["pace_ratio_min_credible"]
    policy_table = metrics_table[metrics_table["model"] == "policy"]
    doses = set(policy_table["real_dose_percent"].dropna())
    single_dose = len(doses) == 1  # one dose is not a curve
    figure_path = None if single_dose else dose_response_figure(derived, metrics_table, minutes, output_dir, min_credible)
    tags_by_run = metrics_table.groupby("test_run")["tags"].first().to_dict()
    complete = test_matrix_complete(metrics_table, expected_runs)
    both_runs, heldout_only_runs = _snow_runs(metrics_table)
    heldout_only = bool(heldout_only_runs) and not both_runs

    sections = ["# Results", f"Test matrix complete: {complete}. {ONE_SEED_NOTE}",
                f"Baseline = `{roles['baseline']}`, headline = `{roles['headline']}`, unadjusted = `{roles['unadjusted']}` "
                "(configs/eval.yaml). Every snow row carries its recording's tags (snowing is not snow on ground).",
                "## Falsification rule (pre-committed)",
                *([f"{DRIVE_CHANGE_NOTE} {RULE_FIXED_NOTE}"] if heldout_only else []),
                falsification_verdict(derived, metrics_table, config)]
    headline_picks, unadjusted_picks = (_tested_selections(config, roles[role]) for role in ("headline", "unadjusted"))
    both_picks = {derived_metrics.SIM_SELECTION, derived_metrics.REAL_SELECTION}
    in_matrix = {"sim_vs_sim_adj": bool(headline_picks & unadjusted_picks),
                 "simval_vs_realval": both_picks <= headline_picks or both_picks <= unadjusted_picks}
    clear_drives = set(metrics_table[metrics_table["test_weather"] == derived_metrics.CLEAR_WEATHER]["test_run"])
    # both need a model's own clear cell, so only a non-baseline model listed on a clear drive can have them
    forgetting_tested = any(run_key.split("/")[1] != roles["baseline"] and drive in clear_drives
                            for run_key, _, drive in expected_runs)
    in_matrix.update(clear_regression=forgetting_tested, snow_specific_gain=forgetting_tested)
    dose_run_keys = sorted(set(policy_table.dropna(subset=["real_dose_percent"])["run_key"]))
    same_day = HELDOUT_ONLY_CAVEAT.format(runs=", ".join(heldout_only_runs),
                                          use="is the only snow test and the basis of the verdict" if heldout_only
                                          else "is reported separately, never pooled",
                                          dose_runs=", ".join(dose_run_keys) or "the real-dose arms")
    dose_experiments = set(policy_table.dropna(subset=["real_dose_percent"])["experiment"])
    reference = runs.dose_reference_selection(set(policy_table[policy_table["experiment"] == roles["headline"]]["selection"]))
    dose_note = [runs.dose_reference_note(doses, reference)] if doses and reference else []

    def table_of(metric):
        """Derived table of one metric with this report's tags and paces."""
        if metric == "segment_penalty" and not both_runs:
            return NO_FAMILIAR_ROAD_LINE
        if not in_matrix.get(metric, True):
            return NOT_TESTED_LINE
        compared = metrics_table
        if metric == "sim_vs_sim_adj":  # its variant names no experiment: show only the two arms it compares
            compared = compared[compared["experiment"].isin([roles["headline"], roles["unadjusted"]])]
        experiments = {_split_variant(variant)[0] for variant in derived[derived["metric"] == metric]["variant"]}
        line = f"{SAME_DAY_LINE}\n\n" if heldout_only and experiments & dose_experiments else ""
        return line + _derived_table(derived, metric, tags_by_run, compared, min_credible)

    curve_sections = [SINGLE_DOSE_LINE] if single_dose else [
        table_of("first_significant_dose"), f"_{DOSE_MULTIPLICITY_NOTE}_",
        f"![dose response]({figure_path.name})" if figure_path else "No dose arms in the matrix."]

    snow_runs = set(policy_table[policy_table["test_weather"] == derived_metrics.SNOW_WEATHER]["test_run"])
    caveats = CAVEATS + [
        same_day if heldout_only_runs else NO_HELDOUT_ONLY_CAVEAT,
        f"Thin real snow: `snow_train` = 1 recording, `snow_val` = 1, snow test = {len(snow_runs)}"
        + (f"; the {'train-segment ' if heldout_only_runs else ''}snow test has no snow-on-road recording "
           f"({BARE_ROAD_DRIVE} has snow beside the road and none on it)." if BARE_ROAD_DRIVE in snow_runs else "."),
        "Stage 2 has no clear replay: forgetting is "
        + ("measured, not prevented." if forgetting_tested else "neither measured on test nor prevented."),
    ]

    sections += ["## Snow gain (falsification basis)", table_of("snow_gain"),
                 "## Path error, pace ratio and ADE per test cell",
                 *([SAME_DAY_LINE] if heldout_only and dose_experiments else []),
                 _markdown_table(_cell_table(metrics_table, min_credible)),
                 "## Forgetting and snow-specific gain",
                 "Clear regression (clear-cell ADE minus baseline):", table_of("clear_regression"),
                 "Snow-specific gain:", table_of("snow_specific_gain"),
                 "## Segment penalty", table_of("segment_penalty"),
                 "## sim vs sim-adj", table_of("sim_vs_sim_adj"),
                 "## simval vs realval (val_sim pick minus val_real pick)", table_of("simval_vs_realval"),
                 "## Dose response", *dose_note, table_of("dose_gain"),
                 *curve_sections,
                 "## Embedding probe", "No data yet.",
                 "## Caveats", "\n".join(f"- {caveat}" for caveat in caveats)]
    results_path = output_dir / "results.md"
    results_path.write_text("\n\n".join(sections) + "\n")
    return results_path


def main():
    """CLI: CSV paths default from configs/eval.yaml; report dir and the real-minutes inputs are arguments."""
    config = metrics.load_eval_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-csv", default=config["metrics_csv"])
    parser.add_argument("--derived-csv", default=config["derived_metrics_csv"])
    parser.add_argument("--output-dir", default=DEFAULT_REPORT_DIR)
    parser.add_argument("--splits-json", help="outputs/splits.json (for the real-minutes axis)")
    parser.add_argument("--episodes-csv", help="data/processed/episodes.csv (for the real-minutes axis)")
    args = parser.parse_args()
    print(write_report(args.metrics_csv, args.derived_csv, config, args.output_dir,
                       expected_runs_from_experiments(EXPERIMENTS_YAML), args.splits_json, args.episodes_csv))


if __name__ == "__main__":
    main()
