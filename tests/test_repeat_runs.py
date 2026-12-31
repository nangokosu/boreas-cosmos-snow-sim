"""Job list of repeat_runs.py and a hand-computed cell of repeat_summary.py; no simulation is run."""

import json
import math
import statistics
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "sim"))
import repeat_runs  # noqa: E402
import repeat_summary  # noqa: E402
import score_rollouts  # noqa: E402

SEEDS = list(range(0, 2000, 200))


def make_campaign(root: Path) -> repeat_runs.RepeatCampaign:
    """A campaign over the real configs with no adapter on disk."""
    return repeat_runs.RepeatCampaign(root, REPO, None, repeat_runs.tested_picks(REPO))


def test_jobs_are_the_normal_drive_with_ten_shared_seeds(tmp_path):
    """2 replays and 60 policy runs of the normal row, the same 10 seeds in every cell."""
    campaign = make_campaign(tmp_path)
    jobs = [job for clip in campaign.clips() for job in campaign.clip_jobs(clip)]
    replays = [job for job in jobs if job["run_key"] == score_rollouts.REPLAY_RUN_KEY]
    policies = [job for job in jobs if job["run_key"] != score_rollouts.REPLAY_RUN_KEY]

    assert (len(replays), len(policies)) == (2, 60)
    assert {(job["row"], job["scene"], job["grip"]) for job in jobs} == {("normal", "with_cars", None)}
    cells = {}
    for job in policies:
        cells.setdefault((job["start_us"], job["run_key"]), []).append(job["session_seed"])
    assert len(cells) == 6 and all(seeds == SEEDS for seeds in cells.values())
    assert len({job["run_id"] for job in jobs}) == len(jobs)


def test_summary_of_a_hand_computed_cell(tmp_path):
    """Spread, early-departure and contact counts, failed run and seed-0 check of one cell with known values."""
    campaign = make_campaign(tmp_path)
    jobs = campaign.clip_jobs(campaign.clips()[0])
    model = next(job["run_key"] for job in jobs if job["run_key"] != score_rollouts.REPLAY_RUN_KEY)
    cell_jobs = [job for job in jobs if job["run_key"] == model]
    # r0 is above 4 m after the full route (not counted), r1 is above 4 m before it (counted), r9 fails
    progress = [1.0, 0.3] + [0.5] * 7
    distance_m = [4.3, 4.02] + [1.0] * 7
    # route completed counts come from its own flags: r2 and r3 departed, r4 collided
    results = {job["run_id"]: {"run_id": job["run_id"], "status": "ok", "validity": "ACCEPTED", "reason": "",
                               "progress": str(share), "dist_to_gt_trajectory": str(metres),
                               "route_completed": str(share), "departed": str(run_index in (2, 3)),
                               "collided": str(run_index == 4)}
               for run_index, (job, share, metres) in enumerate(zip(cell_jobs, progress, distance_m))}
    # contacts: r0 finished the route and r1 reached 4 m first (neither counted); r2 was cut short by one (counted)
    for job, column in zip(cell_jobs, ("front_contact_cars", "side_contact_cars", "rear_contact_cars")):
        results[job["run_id"]][column] = "1"
    results[cell_jobs[-1]["run_id"]] = {"status": "failed", "reason": "simulation failed: boom", "validity": ""}
    seed_zero = cell_jobs[0]["run_id"]
    campaign.published = {run_id: {"progress": "1.0", "route_completed": "1.0", "dist_to_gt_trajectory": "4.3"}
                          for run_id in campaign.published}
    campaign.results = results

    table, markdown = repeat_summary.summarise(campaign)
    by_metric = {entry["metric"]: entry for entry in table
                 if entry["clip"] == "1" and entry["run_key"] == model}

    progress_percent = [100 * share for share in progress]
    for metric, values, counts in (("progress", progress_percent, (1, 1)),
                                   ("route_completed", progress_percent, (2, 1)),
                                   ("dist_to_gt_trajectory", distance_m, (1, 1))):
        entry = by_metric[metric]
        assert (entry["n_valid"], entry["n_expected"]) == (9, 10)
        assert (entry["early_departure"], entry["ended_by_contact"]) == counts
        assert entry["mean"] == pytest.approx(sum(values) / 9)
        assert entry["sd"] == pytest.approx(statistics.stdev(values))
        assert (entry["median"], entry["min"], entry["max"]) == pytest.approx(
            (sorted(values)[4], min(values), max(values)))
        # t table: t(0.975, 8 degrees of freedom) = 2.306004
        assert entry["moe"] == pytest.approx(2.306004 * statistics.stdev(values) / math.sqrt(9), rel=1e-6)
    # progress 53.33 %, MOE 14.38; distance 1.702 m, MOE 1.072: README layout and rounding, n shown because 9 of 10
    first_row = next(line for line in markdown.splitlines() if line.startswith("| No-snow |"))
    assert first_row == ("| No-snow | 53 % ± 14 % (n=9) | - (n=0) | 53 % ± 14 % (n=9) | - (n=0) "
                         "| 1.7 m ± 1.1 m (n=9) | - (n=0) |")
    assert "| Progress, clip 2 | Route completed †, clip 1 | Route completed †, clip 2 | Distance to path" in markdown
    assert "a contact with another car ended the scoring in 1 of 9 valid runs." in markdown
    assert markdown.count("a contact with another car ended") == 1  # no clause for cells without one
    assert repeat_summary.readme_cell(60.0, 0.2, 10, 10, "progress") == "60 % ± <1 %"
    assert repeat_summary.readme_cell(4.0, 0.0, 10, 10, "dist_to_gt_trajectory") == "4.0 m ± 0.0 m"
    assert f"{cell_jobs[-1]['run_id']}: failed: simulation failed: boom" in markdown
    assert "NOT CHECKED YET" in markdown  # the other five seed-0 runs are missing
    campaign.require_seed_zero_reproduced()

    # no campaign.json: unfinished, said first in the TL;DR and directly above the README table
    lines = markdown.splitlines()
    assert lines[lines.index("## TL;DR") + 1].startswith("- **NOT FINISHED")
    assert lines[lines.index("## README table with margins of error") + 2].startswith("**NOT FINISHED")
    assert any(line.startswith("Mean ±") for line in lines)

    checked = [job["run_id"] for job in cell_jobs[:-1]]
    campaign.dir.mkdir()
    record_path = campaign.dir / "campaign.json"
    record_path.write_text(json.dumps({"finished": True, "checked_together": {}}))
    assert "clip 1 not jointly checked" in repeat_summary.summarise(campaign)[1]
    record_path.write_text(json.dumps({"finished": True, "checked_together": {"clip_1": checked}}))
    final = repeat_summary.summarise(campaign)[1]
    assert "NOT FINISHED" not in final and "not jointly checked" not in final
    assert {entry["label"] for entry in repeat_summary.summarise(campaign)[0]} == {"final"}

    results[seed_zero]["progress"] = "0.99"
    assert "NOT REPRODUCED" in repeat_summary.summarise(campaign)[1]
    with pytest.raises(SystemExit, match=seed_zero):
        campaign.require_seed_zero_reproduced()
