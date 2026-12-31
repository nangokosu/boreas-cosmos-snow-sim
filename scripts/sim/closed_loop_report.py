"""Closed-loop tables from one campaign's results.csv, in write-up order, and the falsification verdict.

usage: closed_loop_report.py --results N/<campaign>/results/results.csv --output-dir DIR

Writes table.csv and report.md. One table cell is (condition, own-row drive, segment, row, model, pick). Repeats are
averaged per clip first; pace_ratio is the ratio of the summed distances. "difference" is the model minus the baseline
on the clips both have (route_completed, or hit_planted_car in a planted scene), with a paired percentile interval that
resamples drives when the cell holds two or more and clips when it holds one. One resampling unit: no interval.
pace_ci_low/high is the interval of pace_ratio over the same resamples. campaign.json beside the results says whether
the campaign finished: if not, the report lists the runs not done and gives no verdict.
A refused verdict-row run of the baseline or of a pick also means no verdict for that pick. Drives and segments with
fewer clips than wanted are listed and do not block it. Comparisons on so few clips that equal models could show the
same one-sided result by luck more often than 1 - ci_level are flagged not conclusive; no number changes.
The settings in --config-dir must be the campaign's own: test mode refuses others, a rehearsal warns.
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(SCRIPT_DIR), str(SCRIPT_DIR.parents[1] / "src")]

import score_rollouts  # noqa: E402  (needs the paths above)
from boreas_cosmos_diffusion.metrics import bootstrap_cell_means, summarize_formula  # noqa: E402
from boreas_cosmos_diffusion.runs import (dose_reference_note, dose_reference_selection, expand_runs,  # noqa: E402
                                          load_experiments_config)

PRIMARY, PLANTED = "route_completed", "hit_planted_car"
DONE_STATUSES = ("ok", "skipped", "left_out")  # a run with any other status, or none, is still to be done
# columns shown as the mean over clips that have a value (True/False count as 1/0: a share of clips)
MEAN_COLUMNS = (PRIMARY, "departed", "mean_sideways_m", "collided", "needless_stop_s", PLANTED, "impact_speed_mps",
                "progress", "progress_rel", "dist_to_gt_trajectory")
CELL_COLUMNS = ("condition", "own_row", "segment", "row", "run_key", "selection")
TABLE_COLUMNS = ("label",) + CELL_COLUMNS + ("n_clips",) + MEAN_COLUMNS + (
    "pace_ratio", "pace_ci_low", "pace_ci_high", "pace_undefined", "difference_of", "difference", "ci_low", "ci_high", "n_paired", "n_unpaired")
DOSE_COLUMNS = CELL_COLUMNS + ("difference_of", "difference", "ci_low", "ci_high", "n_paired", "n_unpaired")
MINIMUM_RESAMPLING_UNITS = 2  # with one unit every resample is the same and the interval has no width
# the same sentence as in report.py, which is not imported here: venv_ncore may lack matplotlib and pandas
DRIVE_CHANGE_NOTE = ("The snow test drive was changed after the open-loop scores of 2021-02-02-14-07 were seen, "
                     "because its road is bare.")
SAME_DAY_LINE = "Same-day: the real-dose arms trained on the train segment of the snow test recording."


def as_number(text: str):
    """A results.csv value as float (True/False as 1/0), or None when empty."""
    return None if text in ("", None) else float({"True": 1, "False": 0}.get(text, text))


def clip_values(rows: list) -> dict:
    """{clip: {column: mean over its repeats, "recording": ...}} of one cell's rows."""
    by_clip = defaultdict(list)
    for row in rows:
        by_clip[row["clip"]].append(row)
    clips = {}
    for clip, repeats in by_clip.items():
        values = {"recording": repeats[0]["recording"]}
        for column in MEAN_COLUMNS + ("pace_car_m", "pace_human_m"):
            numbers = [number for row in repeats if (number := as_number(row[column])) is not None]
            values[column] = float(np.mean(numbers)) if numbers else None
        clips[clip] = values
    return clips


def resampling_ids(values: dict, clips: list) -> np.ndarray:
    """The unit of each clip as an int: its drive when the clips span two or more drives, else the clip itself."""
    drives = [values[clip]["recording"] for clip in clips]
    units = drives if len(set(drives)) >= MINIMUM_RESAMPLING_UNITS else clips
    return np.unique(units, return_inverse=True)[1]


def paired_difference(model: dict, baseline: dict, column: str, eval_config: dict) -> dict:
    """model minus baseline on the clips both have, with its bootstrap interval (blank with one resampling unit)."""
    clips = sorted(clip for clip in model.keys() & baseline.keys()
                   if model[clip][column] is not None and baseline[clip][column] is not None)
    result = {"difference_of": column, "n_paired": len(clips), "n_unpaired": len(model.keys() ^ baseline.keys()),
              "difference": "", "ci_low": "", "ci_high": ""}
    if not clips:
        return result
    unit_ids = resampling_ids(model, clips)
    cells = {name: (unit_ids, np.array([values[clip][column] for clip in clips]))
             for name, values in (("model", model), ("baseline", baseline))}

    def difference(values):
        return values["model"] - values["baseline"]

    points = {name: values.mean() for name, (_, values) in cells.items()}
    result["difference"] = float(difference(points))
    if len(set(unit_ids)) >= MINIMUM_RESAMPLING_UNITS:
        draws = bootstrap_cell_means(cells, eval_config["bootstrap_resamples"], eval_config["bootstrap_seed"])
        summary = summarize_formula(draws, points, difference, ci_level=eval_config["ci_level"])
        result.update(ci_low=summary["ci_low"], ci_high=summary["ci_high"])
    return result


def pace_interval(paced: dict, eval_config: dict) -> dict:
    """Percentile interval of the pace ratio over resampled sums; {} with one resampling unit."""
    clips = sorted(paced)
    unit_ids = resampling_ids(paced, clips) if clips else np.array([])
    if len(set(unit_ids)) < MINIMUM_RESAMPLING_UNITS:
        return {}
    cells = {name: (unit_ids, np.array([paced[clip][name] for clip in clips]))
             for name in ("pace_car_m", "pace_human_m")}

    def ratio(values):  # both cells hold the same clips, so the ratio of their means is the ratio of their sums
        return values["pace_car_m"] / values["pace_human_m"]

    draws = bootstrap_cell_means(cells, eval_config["bootstrap_resamples"], eval_config["bootstrap_seed"])
    points = {name: values.mean() for name, (_, values) in cells.items()}
    summary = summarize_formula(draws, points, ratio, ci_level=eval_config["ci_level"])
    return {"pace_ci_low": summary["ci_low"], "pace_ci_high": summary["ci_high"]}


def cell_entry(clips: dict, eval_config: dict) -> dict:
    """The metric columns of one cell."""
    entry = {"n_clips": len(clips)}
    for column in MEAN_COLUMNS:
        numbers = [values[column] for values in clips.values() if values[column] is not None]
        entry[column] = float(np.mean(numbers)) if numbers else ""
    paced = {clip: values for clip, values in clips.items() if values["pace_human_m"]}
    entry["pace_undefined"] = len(clips) - len(paced)
    entry["pace_ratio"] = (sum(values["pace_car_m"] for values in paced.values()) /
                           sum(values["pace_human_m"] for values in paced.values())) if paced else ""
    entry.update(pace_interval(paced, eval_config))
    return entry


def few_clips_flag(clip_count: int, ci_level: float) -> str:
    """The warning when equal models could favour one side on every clip more often than 1 - ci_level, else ""."""
    one_model_sweep = 0.5 ** clip_count  # each clip is a fair coin between equal models
    either_model_sweep = 2 * one_model_sweep
    if not clip_count or either_model_sweep <= 1 - ci_level:
        return ""
    return (f"{clip_count} clips: NOT CONCLUSIVE, true only on these {clip_count} clips (between equal models a given "
            f"one wins every clip with probability {one_model_sweep:.1%}, either one with {either_model_sweep:.1%})")


def verdict_lines(cells: dict, refused: list, config: dict, eval_config: dict) -> list:
    """One line per headline pick: the pre-committed falsification rule, the tested segments of the snow drives pooled.

    refused: results rows validate_rollouts refused; one among a pick's verdict runs, or the baseline's, blocks it.
    """
    pooled = defaultdict(list)
    for (condition, own_row, _, row, run_key, selection), rows in cells.items():
        if condition == "snow" and own_row == "False" and row == config["closed_loop_eval"]["verdict_row"]:
            pooled[(run_key, selection)] += rows
    by_experiment = defaultdict(dict)  # experiment -> {selection: rows}
    for (run_key, selection), rows in pooled.items():
        by_experiment[run_key.split("/")[1]][selection] = rows
    names = eval_config["comparison_experiments"]
    blocking = [(row["run_key"].split("/")[1], row) for row in refused
                if (row["condition"], row["own_row"], row["row"]) ==
                ("snow", "False", config["closed_loop_eval"]["verdict_row"])]
    for experiment, row in blocking:  # a pick with every run refused still gets its line
        by_experiment[experiment].setdefault(row["selection"], [])
    baseline = clip_values(next(iter(by_experiment.get(names["baseline"], {}).values()), []))
    lines = []
    for selection, model_rows in sorted(by_experiment.get(names["headline"], {}).items()):
        head = f"- {names['headline']} vs {names['baseline']} on {PRIMARY} ({selection} pick): "
        refused_runs = [f"{row['run_id']}: {row['validity']}" for experiment, row in blocking
                        if experiment == names["baseline"]
                        or (experiment, row["selection"]) == (names["headline"], selection)]
        if refused_runs:
            lines.append(head + f"no verdict, {len(refused_runs)} refused run(s): {'; '.join(refused_runs)}")
            continue
        result = paired_difference(clip_values(model_rows), baseline, PRIMARY, eval_config)
        flag = few_clips_flag(result["n_paired"], eval_config["ci_level"])
        suffix = f"; {flag}" if flag else ""
        if result["ci_low"] == "":
            lines.append(head + f"NOT DECIDABLE, {result['n_paired']} paired clip(s): fewer than two units{suffix}")
        else:
            verdict = "IMPROVES" if result["ci_low"] > 0 else "does not improve (the falsification rule holds)"
            lines.append(head + f"{verdict}; difference {result['difference']:.3f}, {eval_config['ci_level']:.0%} CI "
                         f"[{result['ci_low']:.3f}, {result['ci_high']:.3f}], {result['n_paired']} paired clips, "
                         f"{result['n_unpaired']} unpaired{suffix}")
    return lines or ["- no verdict: the snow rows with cars are missing"]


def shown(value) -> str:
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def dose_percents(config_dir: Path) -> dict:
    """{run_key: real dose %} of the dose arms in experiments.yaml."""
    specs = expand_runs(load_experiments_config(config_dir / "experiments.yaml", config_dir / "synthetic.yaml",
                                                config_dir / "trajectory.yaml"))
    return {spec.run_key: spec.real_dose_percent for spec in specs if spec.real_dose_percent is not None}


def dose_difference_lines(cells: dict, table: list, config_dir: Path, headline: str, eval_config: dict) -> list:
    """Paired difference of each dose arm minus the headline, one line per snow table row. Not a verdict."""
    dose_by_run = dose_percents(config_dir)
    # (condition, own_row, segment, row, selection) -> rows of the headline
    headline_cells = {key[:4] + key[5:]: group for key, group in cells.items() if key[4].split("/")[1] == headline}
    reference = dose_reference_selection({key[-1] for key in headline_cells})
    arms = [entry for entry in table if entry["condition"] == "snow" and entry["run_key"] in dose_by_run]
    if not arms or reference is None:
        return ["- no dose arm and headline pair in these results"]
    lines = [dose_reference_note({dose_by_run[entry["run_key"]] for entry in arms}, reference), "",
             "| " + " | ".join(DOSE_COLUMNS) + " |", "|" + "---|" * len(DOSE_COLUMNS)]
    for entry in arms:
        key = tuple(entry[column] for column in CELL_COLUMNS)
        column = PLANTED if entry[PLANTED] != "" else PRIMARY
        difference = paired_difference(clip_values(cells[key]),
                                       clip_values(headline_cells.get(key[:4] + (reference,), [])), column, eval_config)
        lines.append("| " + " | ".join(shown({**entry, **difference}[name]) for name in DOSE_COLUMNS) + " |")
    return lines


def config_warnings(record: dict, mode: str, config_dir: Path) -> list:
    """Report lines for settings that are not the campaign's; ValueError instead unless it is a rehearsal."""
    differing = [name for name in ("closed_loop.yaml", "eval.yaml")
                 if record.get("sha256", {}).get(name) != hashlib.sha256((config_dir / name).read_bytes()).hexdigest()]
    if not differing:
        return []
    message = f"{', '.join(differing)} in {config_dir} differ from the campaign's record, or it has none"
    if mode != "rehearsal":
        raise ValueError(message)
    return [f"**WARNING: {message}.**", ""]


def build_report(results_path: Path, config_dir: Path) -> tuple:
    """(table rows, report text) of one campaign."""
    config = yaml.safe_load((config_dir / "closed_loop.yaml").read_text())
    eval_config = yaml.safe_load((config_dir / "eval.yaml").read_text())
    with results_path.open(newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    record_path = results_path.parent / "campaign.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {}
    stray_count = 0
    if record.get("run_ids"):  # a resume that dropped a clip leaves that clip's rows in results.csv
        campaign_run_ids = set(record["run_ids"])
        stray_count = sum(row["run_id"] not in campaign_run_ids for row in rows)
        rows = [row for row in rows if row["run_id"] in campaign_run_ids]
    stray_lines = [f"Rows of results.csv that are not runs of this campaign, not counted: {stray_count}",
                   ""] if stray_count else []
    mode = record.get("mode") or (rows[0]["mode"] if rows else "")
    label = score_rollouts.LABEL if mode == "rehearsal" else ""
    warnings = config_warnings(record, mode, config_dir)
    short = [f"{drive} {segment}: {counts['picked']} of {counts['wanted']} clips"
             for drive, segments in record.get("picks", {}).items() for segment, counts in segments.items()
             if counts["picked"] < counts["wanted"]]
    picked_lines = [f"- {drive} {segment}: {counts['picked']} of {counts['wanted']} clips" +
                    "".join(f"; rejected at {entry['target_m']:.0f} m: {entry['reason']}" +
                            ("" if entry["replaced_by_us"] is None else f" (replaced by {entry['replaced_by_us']})")
                            for entry in counts["rejected"])
                    for drive, segments in record.get("picks", {}).items() for segment, counts in segments.items()]
    finished = record.get("finished", False)  # no record: nothing says the campaign ran to its end
    done = {row["run_id"] for row in rows if row["status"] in DONE_STATUSES}
    pending = [run_id for run_id in record.get("run_ids", []) if run_id not in done]
    build_failed = [f"build failed: {clip}: {reason}" for clip, reason in record.get("build_failed", {}).items()]
    cells = defaultdict(list)
    for row in rows:
        if row["status"] == "ok" and row["validity"] == score_rollouts.ACCEPTED:
            cells[tuple(row[column] for column in CELL_COLUMNS)].append(row)

    row_order = [row["name"] for row in config["closed_loop_eval"]["rows"]]
    baseline_name = eval_config["comparison_experiments"]["baseline"]
    baselines = {key[:4]: clip_values(group) for key, group in cells.items() if key[4].split("/")[1] == baseline_name}
    table = []
    for key in sorted(cells, key=lambda key: (row_order.index(key[3]), key[1], key[0], key[2], key[4], key[5])):
        clips = clip_values(cells[key])
        entry = {"label": label, **dict(zip(CELL_COLUMNS, key)), **cell_entry(clips, eval_config)}
        if key[4].split("/")[1] != baseline_name:
            column = PLANTED if entry[PLANTED] != "" else PRIMARY
            entry.update(paired_difference(clips, baselines.get(key[:4], {}), column, eval_config))
        table.append(entry)

    def listed(title: str, chosen: list) -> list:
        return [f"## {title}: {len(chosen)}", *(f"- {row['run_id']}: {row['reason'] or row['validity']}"
                                               for row in chosen), ""]

    def listed_if_any(title: str, chosen: list) -> list:
        """A section about failures, or nothing when there is none."""
        return listed(title, chosen) if chosen else []

    unfinished = [] if finished else [f"**NOT FINISHED: {len(pending)} run(s) not done, listed below. No verdict.**", ""]
    missed = [row for row in rows if row["run_key"] == score_rollouts.REPLAY_RUN_KEY
              and as_number(row[PLANTED]) == 0]
    refused = [row for row in rows if row["validity"].startswith("REFUSED")]
    snow_rows = [row for key, group in cells.items() if key[:2] == ("snow", "False") for row in group]
    flag = few_clips_flag(len({row["clip"] for row in snow_rows}), eval_config["ci_level"])
    flag_lines = [f"**{flag}.**", ""] if flag else []
    # held-out segment only = the changed test drive; its train segment was real-snow training data
    heldout_only = mode == "test" and {row["segment"] for row in rows if (row["condition"], row["own_row"]) ==
                                       ("snow", "False")} == {"heldout_segment"}
    change_lines = [f"**{DRIVE_CHANGE_NOTE}**", ""] if heldout_only else []
    same_day_lines = [SAME_DAY_LINE, ""] if heldout_only else []
    dose_by_run = dose_percents(config_dir)
    lines = [f"# Closed-loop results{f' ({label})' if label else ''}", "", *unfinished, *warnings, *stray_lines, *change_lines,
             f"Snow clips in these numbers: {len({row['clip'] for row in snow_rows})}", "", *flag_lines,
             "## Clips picked per drive and segment", *picked_lines, "",
             *([] if finished else [f"## Runs not done: {len(pending)}", *(f"- {run_id}" for run_id in pending), ""]),
             *([f"## Scene builds that failed: {len(build_failed)}", *(f"- {line}" for line in build_failed), ""]
               if build_failed else []),
             f"## Recorded drive misses the planted car (nothing excluded): {len(missed)}",
             *(f"- {row['run_id']}" for row in missed), "",
             *listed_if_any("Failed runs (not in any table)", [row for row in rows if row["status"] == "failed"]),
             *listed_if_any("Refused by validate_rollouts (not in any table)", refused),
             *listed("Left out: the recorded drive with cars collides", [r for r in rows if r["status"] == "left_out"]),
             *listed("Skipped hazards", [row for row in rows if row["status"] == "skipped"]),
             f"## Falsification rule{f' ({label})' if label else ''}",
             *(verdict_lines(cells, refused, config, eval_config) if finished
               else ["- no verdict: the campaign is not finished"]),
             *(f"- note, fewer clips than wanted: {line}" for line in short),
             "", "## Dose arm minus headline", *flag_lines, *same_day_lines,
             *dose_difference_lines(cells, table, config_dir, eval_config["comparison_experiments"]["headline"],
                                    eval_config),
             ""]
    for row_name in row_order:
        group = [entry for entry in table if entry["row"] == row_name]
        if not group:
            continue
        columns = [column for column in TABLE_COLUMNS if column not in ("label", "row")]
        lines += [f"## {row_name}{f' ({label})' if label else ''}",
                  *(f"NOT in these numbers, {line}" for line in build_failed),
                  *(same_day_lines if any(entry["run_key"] in dose_by_run for entry in group) else []), "| " + " | ".join(columns) + " |",
                  "|" + "---|" * len(columns),
                  *("| " + " | ".join(shown(entry.get(column, "")) for column in columns) + " |" for entry in group), ""]
    return table, "\n".join(lines) + "\n"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--config-dir", type=Path, default=SCRIPT_DIR.parents[1] / "configs")
    arguments = parser.parse_args(argv)
    try:
        table, text = build_report(arguments.results, arguments.config_dir)
    except ValueError as error:
        raise SystemExit(f"refused: {error}") from error
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    with (arguments.output_dir / "table.csv").open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=TABLE_COLUMNS, restval="")
        writer.writeheader()
        writer.writerows(table)
    (arguments.output_dir / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
