"""Repeat the normal closed-loop drive with several seeds per model and clip.

usage: repeat_runs.py --root N [--dry-run]

Reuses the scenes built by the closed-loop test (N/closed_loop_test/builds, never rebuilt) and
writes only N/repeat_runs/. The same command resumes; a campaign started from other code, settings or adapters is
refused. The tables are made afterwards by repeat_summary.py, which this script never imports.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(SCRIPT_DIR), str(SCRIPT_DIR.parents[1] / "src")]

import yaml  # noqa: E402

import closed_loop_eval as evaluation  # noqa: E402  (needs the paths above)
import score_rollouts  # noqa: E402
from closed_loop_report import as_number  # noqa: E402

CODE_DIR = SCRIPT_DIR.parents[1]
MODE = "repeat_runs"  # also the folder under the root
CONFIG_FILE = "configs/repeat_runs.yaml"
# a resume is refused when these change; the summary script and the tests stay editable while a campaign runs
HASHED_FILES = (CONFIG_FILE, "scripts/sim/repeat_runs.py")
UNHASHED_FILES = ("scripts/sim/repeat_summary.py", "tests/test_repeat_runs.py")
IDENTITY_KEYS = ("mode", "git_sha", "diff_sha256", "new_files_sha256", "sha256", "adapters")
# the simulator is deterministic for a seed (two reruns of the no-snow model were bit-identical), so this only
# absorbs the text formatting of the values
REPRODUCTION_TOLERANCE = 1e-6
REPRODUCED, NOT_REPRODUCED, NOT_CHECKED = "REPRODUCED", "NOT REPRODUCED", "NOT CHECKED YET"
COMPARED_COLUMNS = ("progress", "dist_to_gt_trajectory")  # the published numbers a seed-0 run must give again


def tested_picks(code_dir: Path) -> dict:
    """{(run_key, selection): None} of the tested models: enough to list runs, with no adapter on disk."""
    return dict.fromkeys(tuple(pick) for pick in evaluation.load_config(code_dir, "eval.yaml")["test_models"])


class RepeatCampaign(evaluation.Campaign):
    """The closed-loop test's runs, cut to one scenario, with more repeats and in a folder of their own."""

    def __init__(self, root: Path, code_dir: Path, tools, adapters: dict):
        """The test campaign's settings, cut to the configured row and repeats, with its own folder."""
        # the base class knows only its own two modes, so it is built as "test" and then renamed
        super().__init__("test", root, code_dir, tools, adapters)
        self.config = yaml.safe_load((code_dir / CONFIG_FILE).read_text())
        self.mode, self.dir = MODE, root / MODE
        self.results_path = self.dir / "results" / "results.csv"
        rows = [row for row in self.settings["rows"] if row["name"] == self.config["row"]]
        self.settings = {**self.settings, "rows": rows, "runs_per_clip": self.config["runs_per_clip"]}
        self.published = evaluation.read_results(code_dir / self.config["published_results"])
        self.results = {}

    def clips(self) -> list:
        """The configured clips, named as the closed-loop test names them so the run_ids match."""
        recording = self.config["recording"]
        return [{"recording": recording, "start_us": start_us, "segment": self.config["segment"],
                 "condition": self.config["condition"], "own_row": False, "clip": f"test_{recording}_{start_us}"}
                for start_us in self.config["clips"]]

    def build(self, clip: dict) -> Path:
        """The scenes the closed-loop test built for this clip; never built here."""
        build = self.root / evaluation.CAMPAIGN_FOLDERS["test"] / "builds" / clip["clip"]
        scene_dir = build / "scenes" / evaluation.WITH_CARS_SCENE
        if not scene_dir.is_dir():
            raise SystemExit(f"stopped: {scene_dir} is missing; this script never builds a scene")
        return build

    def policy_jobs(self) -> list:
        """Every policy run of every clip, replays left out."""
        return [job for clip in self.clips() for job in self.clip_jobs(clip)
                if job["run_key"] != score_rollouts.REPLAY_RUN_KEY]

    def seed_zero_check(self) -> tuple:
        """(state, lines): every repeat-0 run against the published run with the same run_id."""
        mismatches, missing = [], []
        for job in self.policy_jobs():
            if job["repeat"] != 0:
                continue
            run_id = job["run_id"]
            row = self.results.get(run_id)
            if not row or row["status"] != "ok":
                missing.append(run_id)
                continue
            for column in COMPARED_COLUMNS:
                ours, theirs = as_number(row.get(column)), as_number(self.published[run_id][column])
                if ours is None or abs(ours - theirs) > REPRODUCTION_TOLERANCE:
                    mismatches.append(f"{run_id}: {column} {row.get(column)!r}, published {theirs!r}")
        if mismatches:
            return NOT_REPRODUCED, mismatches
        return (NOT_CHECKED, missing) if missing else (REPRODUCED, [])

    def require_seed_zero_reproduced(self) -> None:
        """SystemExit when a finished repeat-0 run differs from the published one."""
        state, lines = self.seed_zero_check()
        if state == NOT_REPRODUCED:
            raise SystemExit(f"stopped: seed 0 {state}: {'; '.join(lines)}")

    def run_job(self, job: dict, scene_dir: Path, hazard: dict) -> None:
        """One run, then the seed-0 check before any further run."""
        super().run_job(job, scene_dir, hazard)
        self.require_seed_zero_reproduced()


def identity_record(code_dir: Path, adapters: dict) -> dict:
    """What must be unchanged for a campaign to be resumed."""
    head = evaluation.git_output(code_dir, "rev-parse", "HEAD")
    diff = evaluation.git_output(code_dir, "diff", "HEAD", "--", ".",
                                 *[f":(exclude){name}" for name in UNHASHED_FILES])
    if head is None or diff is None:
        raise ValueError(f"{code_dir} is not a git checkout with a commit")
    return {"mode": MODE, "git_sha": head.decode().strip(), "diff_sha256": hashlib.sha256(diff).hexdigest(),
            "new_files_sha256": {name: evaluation.sha256_of(code_dir / name) for name in HASHED_FILES},
            "sha256": {name: evaluation.sha256_of(code_dir / "configs" / name)
                       for name in evaluation.FROZEN_CONFIGS},
            "adapters": {f"{run_key} {selection}": digest
                         for (run_key, selection), (_, digest) in adapters.items()}}


def run_repeats(campaign: RepeatCampaign, record: dict) -> None:
    """Run or resume the campaign; the caller holds its lock. A refusal moves and deletes nothing."""
    record_path = campaign.dir / "campaign.json"
    earlier = json.loads(record_path.read_text()) if record_path.exists() else None
    if earlier is None and evaluation.read_results(campaign.results_path):
        raise ValueError(f"{campaign.results_path} has results but {record_path} is missing")
    if earlier and earlier["finished"]:
        print("the campaign is finished; nothing to run")
        return
    differs = [key for key in IDENTITY_KEYS if earlier and earlier[key] != record[key]]
    if differs:
        raise ValueError(f"{campaign.dir} was started with another {', '.join(differs)}")
    clips = campaign.clips()
    record.update(clips=clips, picks={}, build_failed={}, finished=False,
                  run_ids=[job["run_id"] for clip in clips for job in campaign.clip_jobs(clip)],
                  checked_together=earlier["checked_together"] if earlier else {})
    campaign.open(record, videos=False)
    campaign.save_record()
    campaign.require_seed_zero_reproduced()  # a mismatch already on disk would otherwise be resumed past
    for clip in clips:
        campaign.run_clip(clip)
    record["finished"] = not campaign.unchecked_groups and all(
        campaign.results.get(run_id, {}).get("status") in evaluation.DONE_STATUSES for run_id in record["run_ids"])
    campaign.save_record()
    campaign.log("campaign finished" if record["finished"] else "campaign NOT finished: run the same command again")


def main(argv=None) -> None:
    """Command line: run or resume the campaign, or list its runs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, type=Path, help="the BOREAS_CL_ROOT folder")
    parser.add_argument("--dry-run", action="store_true", help="list every run; starts and writes nothing")
    arguments = parser.parse_args(argv)
    root = arguments.root.resolve()
    try:
        evaluation.require_frozen_settings(CODE_DIR)
        closed_loop = evaluation.load_config(CODE_DIR, "closed_loop.yaml")
        adapters = evaluation.selected_adapters(CODE_DIR, root / "models", "test", closed_loop)
        campaign = RepeatCampaign(root, CODE_DIR, evaluation.HostTools(root), adapters)
        if arguments.dry_run:
            measured = evaluation.mean_seconds(root)
            measured.pop("build", None)  # scenes are reused, so no build time belongs in the estimate
            evaluation.print_plan([(clip, campaign.clip_jobs(clip)) for clip in campaign.clips()], measured)
            print("the builds are the closed-loop test's existing scenes and are not run")
            return
        record = identity_record(CODE_DIR, adapters)
        lock = evaluation.lock_campaign(campaign.dir)
        try:
            evaluation.stop_on_signals()
            run_repeats(campaign, record)
        finally:
            os.close(lock)
    except ValueError as error:
        raise SystemExit(f"refused: {error}") from error


if __name__ == "__main__":
    main()
