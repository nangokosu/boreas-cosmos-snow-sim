"""Tables of the repeated normal closed-loop drive: the README's table with margins of error, and the detail.

usage: repeat_summary.py --root N

Reads N/repeat_runs/results/results.csv and writes summary.csv and summary.md beside results/;
needs no GPU. One cell is one clip and one model; clips are never pooled. The margin of error is the half width of the
Student t interval of the mean over the runs, at ci_level of configs/eval.yaml.
"""

import argparse
import csv
import io
import json
import math
import statistics
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(SCRIPT_DIR), str(SCRIPT_DIR.parents[1] / "src")]

from scipy import stats  # noqa: E402

import closed_loop_eval as evaluation  # noqa: E402  (needs the paths above)
import repeat_runs  # noqa: E402
import score_rollouts  # noqa: E402
from closed_loop_report import as_number, shown  # noqa: E402
from boreas_cosmos_diffusion.metrics import load_eval_config  # noqa: E402

ACCEPTED = "ACCEPTED"
PERCENT = 100.0
FULL_ROUTE = 1.0  # AlpaSim's progress is a share of the recorded path
MIN_RUNS_FOR_SPREAD = 2  # one run has no standard deviation and no margin of error
CONTACT_COLUMNS = ("front_contact_cars", "side_contact_cars", "rear_contact_cars")
# results column -> (name in the README, unit, factor from the stored value, decimals the README shows)
METRICS = {"progress": ("Progress", "%", PERCENT, 0), "route_completed": ("Route completed †", "%", PERCENT, 0),
           "dist_to_gt_trajectory": ("Distance to path", "m", 1.0, 1)}
# whose score each column is; † in a name marks ours
SCORE_SOURCES = {"progress": "AlpaSim's score", "route_completed": "my own score",
                 "dist_to_gt_trajectory": "AlpaSim's score"}
# the README's model names, in its row order
MODEL_NAMES = {"shared/stage1/s1000": "No-snow", "snow/sim-adj/s1000": "sim2real",
               "snow/sim-adj-real10/s1000": "sim2real + real snow"}
SPREAD_KEYS = ("mean", "moe", "sd", "median", "min", "max")
SUMMARY_COLUMNS = ("label", "clip", "start_us", "run_key", "selection", "metric", "unit", "n_valid", "n_expected",
                   "early_departure", "ended_by_contact", *SPREAD_KEYS)


def not_valid_reason(job: dict, row: dict | None) -> str:
    """Why an expected run does not count, or "" when it does."""
    if not row:
        return "missing (not run)"
    if row["status"] != "ok":
        return f"{row['status']}: {row.get('reason', '')}"
    if job["run_key"] == score_rollouts.REPLAY_RUN_KEY:
        return ""
    if row.get("validity") != ACCEPTED:
        return str(row.get("validity"))
    blank = [column for column in METRICS if as_number(row.get(column)) is None]
    return f"no value for {', '.join(blank)}" if blank else ""


def t_value(count: int, ci_level: float) -> float:
    """Two-sided Student t quantile for the mean of count runs."""
    return float(stats.t.ppf((1.0 + ci_level) / 2.0, count - 1))


def cell_statistics(rows: list, departure_m: float, ci_level: float) -> dict:
    """{results column: spread of one clip x model cell} from the rows of its valid runs."""
    early = sum(as_number(row["dist_to_gt_trajectory"]) >= departure_m and as_number(row["progress"]) < FULL_ROUTE
                for row in rows)
    # scoring stops at any contact; a run that reached departure_m first is an early departure instead
    by_contact = sum(sum(as_number(row.get(column)) or 0 for column in CONTACT_COLUMNS) > 0
                     and as_number(row["progress"]) < FULL_ROUTE
                     and as_number(row["dist_to_gt_trajectory"]) < departure_m
                     for row in rows)
    spreads = {}
    for column, (_, _, factor, _) in METRICS.items():
        values = [factor * as_number(row[column]) for row in rows]
        spread = dict.fromkeys(SPREAD_KEYS, "")
        if values:
            spread.update(mean=statistics.fmean(values), median=statistics.median(values), min=min(values),
                          max=max(values))
        if len(values) >= MIN_RUNS_FOR_SPREAD:
            deviation = statistics.stdev(values)  # exactly 0 for identical runs
            spread.update(sd=deviation, moe=t_value(len(values), ci_level) * deviation / math.sqrt(len(values)))
        ended_early, ended_by_hit = early, by_contact  # as AlpaSim's scores end a run
        if column == "route_completed":  # our score ends a run by its own rules (closed_loop_metrics.route_metrics)
            ended_early = sum(row["departed"] == "True" for row in rows)
            ended_by_hit = sum(row["collided"] == "True" for row in rows)
        spreads[column] = {**spread, "early_departure": ended_early, "ended_by_contact": ended_by_hit,
                           "n_valid": len(values)}
    return spreads


def readme_value(value: float, column: str) -> str:
    """A number with the README's rounding and unit."""
    _, unit, _, decimals = METRICS[column]
    return f"{value:.{decimals}f} {unit}"


def readme_cell(mean, moe, valid: int, expected: int, column: str) -> str:
    """"mean ± margin of error", with n when it is not the expected one."""
    _, unit, _, decimals = METRICS[column]
    text = "-" if mean == "" else readme_value(mean, column)
    if moe != "":
        smallest = 10.0 ** -decimals
        hidden = moe != 0 and round(moe, decimals) == 0
        text += f" ± <{smallest:.{decimals}f} {unit}" if hidden else f" ± {readme_value(moe, column)}"
    return text if valid == expected else f"{text} (n={valid})"


def markdown_table(header: tuple, lines: list) -> list:
    """The lines of one markdown table."""
    return [f"| {' | '.join(cells)} |" for cells in [header, ("---",) * len(header), *lines]]


def collect_cells(campaign: repeat_runs.RepeatCampaign) -> tuple:
    """({(clip number, start_us, run_key, selection): valid rows}, lines of the runs that do not count)."""
    cells, not_valid = {}, []
    for clip_number, clip in enumerate(campaign.clips(), start=1):
        for job in campaign.clip_jobs(clip):
            row = campaign.results.get(job["run_id"])
            reason = not_valid_reason(job, row)
            if reason:
                not_valid.append(f"- {job['run_id']}: {reason}")
            if job["run_key"] != score_rollouts.REPLAY_RUN_KEY:
                cell = cells.setdefault((clip_number, clip["start_us"], job["run_key"], job["selection"]), [])
                if not reason:
                    cell.append(row)
    return cells, not_valid


def unfinished_warnings(campaign: repeat_runs.RepeatCampaign, cells: dict) -> list:
    """Why the tables are not final yet, in words; empty for a finished, jointly checked campaign."""
    path = campaign.dir / "campaign.json"
    record = json.loads(path.read_text()) if path.is_file() else {}
    warnings = [] if record.get("finished") else ["NOT FINISHED: the campaign has not finished, numbers can change."]
    checked = {run_id for run_ids in record.get("checked_together", {}).values() for run_id in run_ids}
    unchecked = sorted({clip_number for (clip_number, *_), rows in cells.items()
                        if any(row["run_id"] not in checked for row in rows)})
    # until the joint check has run, a row carries only the verdict it got alone
    warnings += [f"NOT FINAL: clip {clip_number} not jointly checked, its runs were accepted one by one only."
                 for clip_number in unchecked]
    return warnings


def readme_table(clip_count: int, expected: int, spreads: dict) -> list:
    """The README's closed-loop table, each cell with its margin of error."""
    clip_numbers = range(1, clip_count + 1)
    by_model_and_clip = {(run_key, clip_number): spread
                         for (clip_number, _, run_key, _), spread in spreads.items()}
    header = ("Model", *[f"{name}, clip {clip_number}" for name, *_ in METRICS.values()
                         for clip_number in clip_numbers])
    lines = []
    for run_key, model_name in MODEL_NAMES.items():
        cells = [(column, by_model_and_clip[(run_key, clip_number)][column])
                 for column in METRICS for clip_number in clip_numbers]
        lines.append((model_name, *[readme_cell(cell["mean"], cell["moe"], cell["n_valid"], expected, column)
                                    for column, cell in cells]))
    return markdown_table(header, lines)


def seed_zero_table(campaign: repeat_runs.RepeatCampaign) -> list:
    """Each seed-0 run beside the published value, rounded as the README shows them."""
    clip_numbers = {clip["start_us"]: number for number, clip in enumerate(campaign.clips(), start=1)}
    header = ("Model", "clip", *[f"{name}, {source}" for name, *_ in METRICS.values()
                                 for source in ("published", "seed 0")])
    lines = []
    for job in campaign.policy_jobs():
        if job["repeat"] != 0:
            continue
        ours, theirs = campaign.results.get(job["run_id"], {}), campaign.published[job["run_id"]]
        values = []
        for column, (_, _, factor, _) in METRICS.items():
            for row in (theirs, ours):
                number = as_number(row.get(column))
                values.append("-" if number is None else readme_value(factor * number, column))
        lines.append((MODEL_NAMES[job["run_key"]], str(clip_numbers[job["start_us"]]), *values))
    return markdown_table(header, lines)


def summarise(campaign: repeat_runs.RepeatCampaign) -> tuple:
    """(rows of summary.csv, text of summary.md) from the campaign's results."""
    ci_level = load_eval_config(campaign.code_dir / "configs" / "eval.yaml")["ci_level"]
    departure_m = campaign.closed_loop["route_metrics"]["departure_limit_m"]
    expected = campaign.settings["runs_per_clip"]
    cells, not_valid = collect_cells(campaign)
    spreads = {key: cell_statistics(rows, departure_m, ci_level) for key, rows in cells.items()}

    warnings = unfinished_warnings(campaign, cells)
    label = "; ".join(warning.split(":")[0] for warning in warnings) or "final"
    banner = [line for warning in warnings for line in (f"**{warning}**", "")]
    table, bullets, detail_lines = [], [], []
    for (clip_number, start_us, run_key, selection), spread in spreads.items():
        means = []
        for column, (name, unit, _, _) in METRICS.items():
            entry = {"label": label, "clip": str(clip_number), "start_us": start_us, "run_key": run_key,
                     "selection": selection, "metric": column, "unit": unit, "n_expected": expected, **spread[column]}
            table.append(entry)
            shown_values = {key: shown(entry[key]) or "-" for key in SPREAD_KEYS}
            cell = readme_cell(entry["mean"], entry["moe"], entry["n_valid"], expected, column)
            means.append(f"{name.lower()} {cell}")
            detail_lines.append((str(clip_number), MODEL_NAMES[run_key], f"{name} ({unit})",
                                 f"{entry['n_valid']}/{expected}", str(entry["early_departure"]),
                                 str(entry["ended_by_contact"]),
                                 *[shown_values[key] for key in SPREAD_KEYS]))
        contacts = spread["progress"]["ended_by_contact"]
        contact_clause = (f"; a contact with another car ended the scoring in {contacts} of "
                          f"{spread['progress']['n_valid']} valid runs") if contacts else ""
        bullets.append(f"- Clip {clip_number}, {MODEL_NAMES[run_key]}: {'; '.join(means)}; reached {departure_m} m "
                       f"before the full route in {spread['progress']['early_departure']} of "
                       f"{spread['progress']['n_valid']} valid runs{contact_clause}.")

    state, seed_lines = campaign.seed_zero_check()
    valid_count = sum(len(rows) for rows in cells.values())
    level = f"{PERCENT * ci_level:g} %"
    text = ["# Repeated closed-loop runs of the normal drive", "", "## TL;DR",
            *[f"- **{warning}**" for warning in warnings],
            f"- Seed 0 against the published runs: {state}.",
            *[f"  - {line}" for line in seed_lines],
            f"- Valid runs: {valid_count} of {len(cells) * expected}.", *bullets,
            "", "## README table with margins of error", "", *banner,
            *readme_table(len(campaign.clips()), expected, spreads), "",
            f"Mean ± {level} margin of error over {expected} runs with different random seeds.",
            "", f"## Seed 0 against the published runs: {state}", "", *seed_zero_table(campaign),
            "", "## Spread per clip and model", "", *banner,
            *markdown_table(("clip", "model", "metric", "valid", f"early {departure_m} m", "ended by contact",
                             "mean", f"MOE {level}",
                             "SD", "median", "min", "max"), detail_lines),
            "", "## Runs that do not count", "", *(not_valid or ["none"]),
            "", "## How to read this", "",
            "1. The margins of error cover only the policy's sampling noise on these 2 clips, not other roads, days or "
            "training seeds. This is not conclusive about which model is better. Clips are not pooled.",
            f"2. Distance to path is cut off near {departure_m} m because scoring stops there, so its spread is "
            "squeezed. Read the count of early departures beside it.",
            f"3. More than {departure_m} m with 100 % progress means the car drove on past the end of the recorded "
            "path; it is not an error on the route.",
            "4. Results can be two-peaked. The mean and its margin of error (a t interval, which assumes a roughly "
            "normal spread) then describe no real run, so read the median and the range too.",
            "5. A mean plus its margin of error above 100 % progress or route completed comes from the symmetric "
            "notation only; no run can pass 100 %.",
            "6. AlpaSim's scoring also stops at the first contact with another car, being hit from behind included; the other "
            "cars replay their recorded paths and do not react. Such a run gets less than 100 % progress without having "
            "been slow.",
            "7. Route completed † is my own score (the other two are AlpaSim's): the share of a shorter route covered "
            f"before the car got more than {departure_m} m from the path or had an at-fault (front or side) collision. "
            "Being hit from behind does not count and nothing after the finish line counts; that line is where the "
            "human was halfway through the time after the model takes over. In its rows, the early and contact counts are runs that left the path or caused a crash before the finish line.", ""]
    return table, "\n".join(text)


def main(argv=None) -> None:
    """Write summary.csv and summary.md of one campaign from its results.csv."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, type=Path, help="the folder that holds repeat_runs/")
    root = parser.parse_args(argv).root.resolve()
    code_dir = repeat_runs.CODE_DIR
    campaign = repeat_runs.RepeatCampaign(root, code_dir, None, repeat_runs.tested_picks(code_dir))
    if not campaign.results_path.is_file():
        raise SystemExit(f"{campaign.results_path} is missing")
    campaign.results = evaluation.read_results(campaign.results_path)
    table, text = summarise(campaign)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=SUMMARY_COLUMNS)
    writer.writeheader()
    writer.writerows(table)
    evaluation.write_atomically(campaign.dir / "summary.csv", buffer.getvalue())
    evaluation.write_atomically(campaign.dir / "summary.md", text)
    print(text)


if __name__ == "__main__":
    main()
