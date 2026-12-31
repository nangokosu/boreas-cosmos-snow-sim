"""Run the whole closed-loop evaluation on this GPU machine: build each clip, drive every scene, score.

usage: closed_loop_eval.py --mode rehearsal --root N --recording VAL_DRIVE --start-us T [--dry-run] [--rerun] [--videos]
       closed_loop_eval.py --mode test --root N [--dry-run] [--rerun] [--videos]

N (--root, the BOREAS_CL_ROOT folder) holds the environments, models and results. The code is the git checkout this
file is in. The two modes differ only in their conditions. rehearsal: validation drives only, no frozen settings,
output N/rehearsal/. test: the drives with closed_loop true in eval.yaml test_drives, clips from pick_clips, needs
configs/frozen_settings.json (sha256 of closed_loop.yaml and eval.yaml; --dry-run works without) and a checkout without
uncommitted changes to tracked files, output N/closed_loop_test/. Do not edit, pull or commit in the checkout while a
campaign is unfinished: another commit needs --rerun.
The same command resumes an unfinished campaign (a failed build is retried); results are in N/<campaign>/results/.
A new commit that only adds clip_rule.unbuildable_clips still resumes.
A campaign that is not resumed starts from empty folders: results, runs and built scenes move to superseded/.
One campaign process per folder (lock file); a failed build exits non-zero at the end.
Runs under venv_ncore; simulation and scoring are subprocesses with their own environments.
"""

import argparse
import contextlib
import csv
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_DIR = SCRIPT_DIR.parents[1]
sys.path[:0] = [str(SCRIPT_DIR), str(CODE_DIR / "src")]

import boreas_to_ncore  # noqa: E402  (needs the paths above)
import score_rollouts  # noqa: E402
from closed_loop_report import DONE_STATUSES  # noqa: E402
from boreas_cosmos_diffusion.eval import require_distinct_adapters, require_selected  # noqa: E402
from boreas_cosmos_diffusion.prediction_sets import adapter_sha256  # noqa: E402
from boreas_cosmos_diffusion.runs import (expand_runs, limit_to_test_models, load_experiments_config,  # noqa: E402
                                          test_drive_models)

CAMPAIGN_FOLDERS = {"rehearsal": "rehearsal", "test": "closed_loop_test"}
FROZEN_FILE = "configs/frozen_settings.json"
FROZEN_CONFIGS = ("closed_loop.yaml", "eval.yaml")
CODE_PATHS = ("src", "scripts", "configs", "data/sequence_weather.csv")
SEGMENTS_JSON = "data/processed/segments.json"
VALIDATION_ROLES = ("clear_val", "snow_val")
TEST_ROLE = "test"
CLEAR = "clear"
WITH_CARS_SCENE, NO_CARS_SCENE = "with_cars", "no_cars"
MAX_FAILED_BUILDS_IN_A_ROW = 2
LOCK_FILE = "lock"
MAX_FAILED_SCENES_IN_A_ROW = 2
MICROSECONDS_PER_SECOND = 1_000_000
SECONDS_PER_MINUTE = 60
KILL_GRACE_S = 5  # from SIGTERM to SIGKILL, for a timed-out process group to let go of the GPU by itself
KILL_POLL_S = 0.1  # how often the group is checked during KILL_GRACE_S; small beside it
MOVE_MARKER = "superseding"  # holds the target folder of an unfinished supersede()
# what one run, or one joint check, can fail with: recorded, and the campaign goes on
RUN_ERRORS = (RuntimeError, OSError, KeyError, ValueError, IndexError, TypeError)
ALPASIM_COLUMNS = ("progress", "progress_rel", "dist_to_gt_trajectory")
SCORE_COLUMNS = tuple(column for column in score_rollouts.COLUMNS if column not in ("label", "run_name"))
RESULT_COLUMNS = ("run_id", "mode", "label", "recording", "start_us", "clip", "condition", "segment", "own_row", "row",
                  "scene", "repeat", "session_seed", "status", "reason", "seconds") + SCORE_COLUMNS + ALPASIM_COLUMNS


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_config(code_dir: Path, name: str) -> dict:
    return yaml.safe_load((code_dir / "configs" / name).read_text())


def require_frozen_settings(code_dir: Path) -> None:
    """Test mode only: the settings are the frozen ones."""
    frozen_path = code_dir / FROZEN_FILE
    if not frozen_path.is_file():
        raise ValueError(f"the settings are not frozen: {frozen_path} is missing")
    frozen = json.loads(frozen_path.read_text())
    for name in FROZEN_CONFIGS:
        if frozen.get(name) != sha256_of(code_dir / "configs" / name):
            raise ValueError(f"configs/{name} differs from the frozen sha256 in {FROZEN_FILE}")


def git_output(code_dir: Path, *arguments: str) -> bytes | None:
    """What a git command prints in code_dir, or None when it fails."""
    done = subprocess.run(["git", "-C", str(code_dir), *arguments], capture_output=True)
    return done.stdout if done.returncode == 0 else None


def code_sha(code_dir: Path, mode: str) -> str:
    """The commit this checkout is at. Test mode refuses anything else; a rehearsal records "unrecorded" instead."""
    top = git_output(code_dir, "rev-parse", "--show-toplevel", "HEAD")
    words = top.decode().splitlines() if top is not None else []
    if len(words) != 2 or Path(words[0]).resolve() != code_dir.resolve():
        problem = f"{code_dir} is not a git checkout with a commit"
    # tracked changes anywhere; untracked files only where a stray one could run or change the settings
    elif (git_output(code_dir, "status", "--porcelain", "--untracked-files=no") != b""
          or git_output(code_dir, "status", "--porcelain", "--untracked-files=all", "--", *CODE_PATHS) != b""):
        problem = f"{code_dir} has uncommitted changes (tracked files, or new files under {', '.join(CODE_PATHS)})"
    else:
        return words[1]
    if mode == "test":
        raise ValueError(problem)
    return "unrecorded"


def only_unbuildable_clips_added(earlier: dict, record: dict, code_dir: Path) -> bool:
    """True when the records differ in code SHA and closed_loop.yaml only, and that file in clip_rule.unbuildable_clips
    only: the finished runs then stand under unchanged settings."""
    if {key for key in record if earlier[key] != record[key]} != {"git_sha", "sha256"}:
        return False
    earlier_bytes = git_output(code_dir, "show", f"{earlier['git_sha']}:configs/closed_loop.yaml")
    if (earlier["sha256"]["eval.yaml"] != record["sha256"]["eval.yaml"] or earlier_bytes is None
            or hashlib.sha256(earlier_bytes).hexdigest() != earlier["sha256"]["closed_loop.yaml"]):
        return False
    settings = [yaml.safe_load(earlier_bytes), load_config(code_dir, "closed_loop.yaml")]
    for loaded in settings:
        loaded["clip_rule"].pop("unbuildable_clips", None)
    return settings[0] == settings[1]


def selected_adapters(code_dir: Path, models_dir: Path, mode: str, closed_loop: dict) -> dict:
    """{(run_key, selection): (checkpoint folder, adapter sha256)} of the matrix, after the selection refusals."""
    specs = expand_runs(load_experiments_config(code_dir / "configs" / "experiments.yaml",
                                                code_dir / "configs" / "synthetic.yaml",
                                                code_dir / "configs" / "trajectory.yaml"))
    test_models = (closed_loop["closed_loop_eval"]["rehearsal_models"] if mode == "rehearsal"
                   else load_config(code_dir, "eval.yaml")["test_models"])
    specs = limit_to_test_models(specs, test_models)
    require_selected(specs, models_dir)
    adapters = {}
    for spec in specs:
        selected = json.loads((models_dir / spec.run_key / "selected.json").read_text())
        for selection in spec.selections:
            checkpoint = models_dir / spec.run_key / f"checkpoint-{selected[selection]['checkpoint_step']}"
            adapters[(spec.run_key, selection)] = (checkpoint, adapter_sha256(checkpoint))
    # a metrics path that does not exist: only these selections are compared with each other
    require_distinct_adapters(specs, SimpleNamespace(run_dir=lambda run_key: models_dir / run_key),
                              models_dir / "no_metrics.csv")
    return adapters


def drives_to_run(code_dir: Path, mode: str, recording, start_us) -> list:
    """(recording, condition, own_row) of the campaign; rehearsal refuses anything but a validation drive.

    own_row: the drive also has another role AND another closed-loop test drive of its condition has none (the report
    leaves a side row out of the verdict, so it needs a main row beside it).
    """
    splits = load_config(code_dir, "splits.yaml")
    with (code_dir / "data" / "sequence_weather.csv").open(newline="") as csv_file:
        weather = {row["sequence"]: row["weather"] for row in csv.DictReader(csv_file)}
    if mode == "rehearsal":
        validation = [drive for role in VALIDATION_ROLES for drive in splits["drives"][role]]
        if recording not in validation or start_us is None:
            raise ValueError(f"rehearsal runs validation drives only (--recording one of {validation}, --start-us), "
                             f"not {recording}")
        return [(recording, weather[recording], False)]
    if recording is not None or start_us is not None:
        raise ValueError("test mode takes its drives and clips from the configs, not from the command line")
    eval_config = load_config(code_dir, "eval.yaml")
    test_drives = eval_config.get("test_drives")
    test_drive_models(test_drives, eval_config["test_models"], splits["drives"][TEST_ROLE])  # refuses a bad entry
    other_roles = {drive for role, drives in splits["drives"].items() if role != TEST_ROLE for drive in drives}
    closed = [drive for drive, entry in test_drives.items() if entry["closed_loop"]]
    main_conditions = {weather[drive] for drive in closed if drive not in other_roles}
    return [(drive, weather[drive], drive in other_roles and weather[drive] in main_conditions) for drive in closed]


def read_results(path: Path) -> dict:
    """{run_id: row} of results.csv (empty when the file is missing)."""
    if not path.exists():
        return {}
    with path.open(newline="") as csv_file:
        return {row["run_id"]: row for row in csv.DictReader(csv_file)}


def write_atomically(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, newline="")
    os.replace(temporary, path)


def write_results(path: Path, rows: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=RESULT_COLUMNS, restval="", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows.values())
    os.replace(temporary, path)


def lock_campaign(campaign_dir: Path) -> int:
    """Hold the campaign folder's lock and return its file descriptor; ValueError if another holds it.

    The descriptor is inherited by the simulation, so the lock stays while an orphaned one of a killed parent runs.
    """
    campaign_dir.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(campaign_dir / LOCK_FILE, os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(descriptor)
        raise ValueError(f"{campaign_dir} is locked: another campaign, or a simulation it left behind, is still running")
    os.set_inheritable(descriptor, True)
    return descriptor


def supersede(campaign_dir: Path) -> None:
    """Move an earlier campaign's results, runs and built scenes aside (never delete) and log it. Raw files stay.

    A move cut short leaves MOVE_MARKER, and the next call finishes it into the same folder. The built scenes move
    first and campaign.json last, so no start sees old builds without the record that says whose they are.
    """
    marker = campaign_dir / MOVE_MARKER
    if marker.exists():
        target = Path(marker.read_text())
    else:
        target = campaign_dir / "superseded" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        log_path = campaign_dir / "rerun_log.json"
        entries = json.loads(log_path.read_text()) if log_path.exists() else []
        write_atomically(log_path, json.dumps(entries + [{"utc": target.name, "moved_to": str(target)}], indent=2))
        write_atomically(marker, str(target))
    target.mkdir(parents=True, exist_ok=True)
    for name in ("builds", "runs", "runs_aside", "policies", "logs", "scoring", "results", "campaign.json"):
        if (campaign_dir / name).exists():
            (campaign_dir / name).rename(target / name)
    marker.unlink()


def pick_summary(picked: list, rejected: list, clips_per_segment: dict) -> dict:
    """{segment: picked and wanted counts, rejected candidates} of one drive; a segment without clips stays in."""
    segments = dict.fromkeys(entry["segment"] for entry in picked + rejected)
    return {segment: {"picked": sum(clip["segment"] == segment for clip in picked),
                      "wanted": clips_per_segment[segment],
                      "rejected": [entry for entry in rejected if entry["segment"] == segment]}
            for segment in segments}


class Campaign:
    """One campaign folder: its record, its results and the runs still missing from them."""

    def __init__(self, mode, root, code_dir, tools, adapters):
        """Settings only: nothing is read from or written to the campaign folder before open()."""
        self.mode, self.root, self.code_dir, self.tools, self.adapters = mode, root, code_dir, tools, adapters
        self.dir = root / CAMPAIGN_FOLDERS[mode]
        self.closed_loop = load_config(code_dir, "closed_loop.yaml")
        self.settings = self.closed_loop["closed_loop_eval"]
        self.eval_seed = load_config(code_dir, "eval.yaml")["eval_seed"]
        self.ego_height_m = load_config(code_dir, "data_prep.yaml")["visual_check"]["ego_origin_height_above_road_m"]
        self.handover_s = self.closed_loop["clip_rule"]["handover_s"]
        clip_s = self.closed_loop["ncore"]["clip_duration_s"]
        self.queries_per_run = round(clip_s / self.settings["control_step_s"])
        self.results_path = self.dir / "results" / "results.csv"

    def open(self, record: dict, videos: bool) -> None:
        """Create the folders and read the results so far."""
        self.record, self.videos = record, videos
        for name in ("results", "runs", "runs_aside", "policies", "logs", "scoring"):
            (self.dir / name).mkdir(parents=True, exist_ok=True)
        self.results = read_results(self.results_path)
        write_results(self.results_path, self.results)  # the report needs the file even if every build fails
        self.failed_scenes = []  # (clip, scene) of the failures since the last success
        self.failed_builds_in_a_row = 0
        self.unchecked_groups = []  # joint checks that failed in this start

    def log(self, message: str) -> None:
        print(message, flush=True)
        with (self.dir / "results" / "log.txt").open("a") as log_file:
            log_file.write(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {message}\n")

    def save_record(self) -> None:
        text = json.dumps(self.record, indent=2)
        write_atomically(self.dir / "campaign.json", text)
        write_atomically(self.dir / "results" / "campaign.json", text)

    def clip_jobs(self, clip: dict) -> list:
        """Every run of one clip: the recorded drive in each scene, then each row and model in write-up order."""
        rows = [row for row in self.settings["rows"] if clip["condition"] != CLEAR or row.get("clear")]
        replays, policies = {}, []
        for row in rows:
            replays.setdefault(row["scene"], {**clip, "run_id": f"{clip['clip']}__replay_{row['scene']}",
                                              "row": row["name"], "scene": row["scene"], "grip": None,
                                              "run_key": score_rollouts.REPLAY_RUN_KEY, "selection": "",
                                              "repeat": 0, "session_seed": ""})
            allowed = {tuple(pick) for pick in row.get("models", self.adapters)}
            for run_key, selection in [pick for pick in self.adapters if pick in allowed]:
                for repeat in range(self.settings["runs_per_clip"]):
                    policies.append({
                        **clip, "run_key": run_key, "selection": selection, "repeat": repeat,
                        "run_id": f"{clip['clip']}__{row['name']}__{run_key.replace('/', '-')}__{selection}__r{repeat}",
                        "row": row["name"], "scene": row["scene"], "grip": row.get("road_grip"),
                        "session_seed": self.eval_seed + repeat * self.queries_per_run})
        # the with-cars replay first: it decides whether the clip's with-cars rows count
        ordered = sorted(replays.values(), key=lambda job: job["scene"] != WITH_CARS_SCENE)
        return ordered + policies

    def save_row(self, job: dict, status: str, reason: str = "", columns: dict = None, seconds="") -> None:
        row = {**job, **(columns or {}), "mode": self.mode, "status": status, "reason": reason, "seconds": seconds,
               "label": score_rollouts.LABEL if self.mode == "rehearsal" else "TEST",
               "run_key": job["run_key"], "selection": job["selection"]}
        self.results[job["run_id"]] = row
        write_results(self.results_path, self.results)

    def overrides(self, job: dict, hazard: dict) -> tuple:
        """(wizard overrides of one run, road grip or None): a replay needs them as much as a policy run."""
        grip = self.closed_loop["hazards"]["road_grip"][job["grip"]] if job["grip"] else hazard.get("road_grip")
        overrides = []
        if job["scene"] != NO_CARS_SCENE:
            shown = self.closed_loop["collision"]["min_traffic_duration_us"]
            overrides.append(f"runtime.simulation_config.min_traffic_duration_us={shown}")
        if grip is not None:
            overrides.append(f"+controller.road_grip={grip}")
        return overrides

    def policy_yaml(self, job: dict) -> Path:
        """The driver settings of one run. rig_from_ego has no yaw: the converted scenes' rig already carries it."""
        rig_from_ego = [[float(row == column) for column in range(4)] for row in range(4)]
        rig_from_ego[2][3] = self.ego_height_m
        checkpoint, _ = self.adapters[(job["run_key"], job["selection"])]
        path = self.dir / "policies" / f"{job['run_id']}.yaml"
        path.write_text(yaml.safe_dump({"checkpoint_dir": str(checkpoint), "run_key": job["run_key"],
                                        "selection": job["selection"], "rig_from_ego": rig_from_ego,
                                        "session_seed": job["session_seed"]}))
        return path

    def check_driver(self, job: dict, run_dir: Path) -> None:
        """RuntimeError unless the driver loaded this run's adapter and seed, from this code copy."""
        adapter = json.loads((run_dir / "driver_out" / "adapter.json").read_text())
        expected = self.adapters[(job["run_key"], job["selection"])][1]
        if adapter["adapter_sha256"] != expected:
            raise RuntimeError(f"the driver loaded adapter {adapter['adapter_sha256']}, expected {expected}")
        if adapter["session_seed"] != job["session_seed"]:
            raise RuntimeError(f"the driver used seed {adapter['session_seed']}, expected {job['session_seed']}")
        if not Path(adapter["driver_dir"]).resolve().is_relative_to(self.code_dir.resolve()):
            raise RuntimeError(f"the driver ran from {adapter['driver_dir']}, outside {self.code_dir}")

    def score(self, run_dirs: list, name: str) -> dict:
        """{run folder name: score columns} of the runs scored together."""
        rows = self.tools.score(run_dirs, self.dir / "scoring" / f"{name}.csv", self.handover_s)
        return {row["run_name"]: {key: value for key, value in row.items() if key in SCORE_COLUMNS} for row in rows}

    def check_before_step(self) -> None:
        """Before each build and run: the machine is free and, in test mode, the checkout, settings and segments.json
        are unchanged (every step reads them from disk). SystemExit, so the campaign stops, not records a failed run."""
        self.tools.check_host()
        if self.mode != "test":
            return
        try:
            require_frozen_settings(self.code_dir)
            if code_sha(self.code_dir, self.mode) != self.record["git_sha"]:
                raise ValueError(f"{self.code_dir} is at another commit than this campaign started from")
            if sha256_of(self.code_dir / SEGMENTS_JSON) != self.record["segments_sha256"]:  # git-ignored
                raise ValueError(f"{SEGMENTS_JSON} changed since this campaign started; it decides the clip picks")
        except ValueError as error:
            raise SystemExit(f"stopped: {error}") from error

    def run_job(self, job: dict, scene_dir: Path, hazard: dict) -> None:
        """Simulate and score one run; its row is written only when both worked."""
        self.check_before_step()  # first: a stop here must leave the folders as they are
        failed_before = self.results.get(job["run_id"], {}).get("status") == "failed"
        run_dir = self.dir / "runs" / job["run_id"]
        if run_dir.exists():  # half finished: kept, never reused
            aside = self.dir / "runs_aside"
            run_dir.rename(aside / f"{job['run_id']}_{sum(1 for _ in aside.iterdir())}")
        is_replay = job["run_key"] == score_rollouts.REPLAY_RUN_KEY
        script = self.code_dir / "scripts" / "sim" / "host" / ("replay_sim.sh" if is_replay else "policy_sim.sh")
        # the sim scripts put a run under <root>/runs/<name>
        command = ["bash", str(script), str(scene_dir),
                   f"../{self.dir.name}/runs/{job['run_id']}",
                   *([] if is_replay else [str(self.policy_yaml(job))]), *self.overrides(job, hazard)]
        self.log(f"running: {job['run_id']}")
        start_s = time.monotonic()
        try:
            code = self.tools.simulate(command, self.dir / "logs" / f"{job['run_id']}.log",
                                       {"BOREAS_CL_ROOT": str(self.root)})
            exit_path = run_dir / "logs" / "exit.txt"
            exit_words = exit_path.read_text().split() if exit_path.exists() else []
            if code != 0 or exit_words[:2] != ["SIM_EXIT", "0"]:
                raise RuntimeError(f"simulation failed: exit code {code}, {' '.join(exit_words) or 'no exit.txt'}")
            if not is_replay:
                self.check_driver(job, run_dir)
            columns = self.score([run_dir], job["run_id"])[job["run_id"]]
            columns.update(alpasim_metrics(run_dir))
        except RUN_ERRORS as error:
            self.save_row(job, "failed", str(error))
            self.log(f"FAILED {job['run_id']}: {error}")
            if failed_before:  # a retry that fails again must not block the runs after it on every resume
                return
            self.failed_scenes.append((job["clip"], job["scene"]))
            if len(set(self.failed_scenes)) >= MAX_FAILED_SCENES_IN_A_ROW:
                raise SystemExit(f"two failures in a row on different scenes, last: {job['run_id']}: {error}")
            return
        self.failed_scenes = []
        self.save_row(job, "ok", columns=columns, seconds=round(time.monotonic() - start_s, 1))
        if self.videos and not is_replay:
            for video in run_dir.glob("aggregate/videos/all/*.mp4"):
                (self.dir / "results" / "videos").mkdir(exist_ok=True)
                shutil.copy(video, self.dir / "results" / "videos" / f"{job['run_id']}.mp4")

    def replay_collisions(self, clip: str) -> int | None:
        """At-fault cars of the clip's recorded drive among the cars, or None while that replay has no score."""
        row = self.results.get(f"{clip}__replay_{WITH_CARS_SCENE}")
        if not row or row["status"] != "ok":
            return None
        return int(row["front_contact_cars"]) + int(row["side_contact_cars"])

    def run_clip(self, clip: dict) -> None:
        jobs = self.clip_jobs(clip)
        missing = [job for job in jobs if self.results.get(job["run_id"], {}).get("status") not in DONE_STATUSES]
        if missing:
            build = self.build(clip)
            if build is None:
                return
        for job in missing:
            scene_dir = build / "scenes" / job["scene"]
            hazard_path = scene_dir / "hazard.json"
            hazard = json.loads(hazard_path.read_text()) if hazard_path.exists() else {}
            if "skipped" in hazard:
                self.save_row(job, "skipped", hazard["skipped"])
                continue
            with_cars_row = job["scene"] != NO_CARS_SCENE
            is_gate = job["scene"] == WITH_CARS_SCENE and job["run_key"] == score_rollouts.REPLAY_RUN_KEY
            if with_cars_row and not is_gate and any(other["scene"] == WITH_CARS_SCENE for other in jobs):
                collisions = self.replay_collisions(clip["clip"])
                if collisions is None:
                    self.log(f"not run, the recorded drive with cars has no score yet: {job['run_id']}")
                    continue
                if collisions:
                    self.save_row(job, "left_out", f"the recorded drive has {collisions} at-fault collision(s)")
                    continue
            self.run_job(job, scene_dir, hazard)
        self.check_together(jobs)

    def build(self, clip: dict) -> Path | None:
        """The clip's built scenes, or None after recording why they could not be built."""
        self.check_before_step()
        try:
            build = self.tools.build_scene(clip["recording"], clip["start_us"], clip["clip"], self.root,
                                           self.caller(), self.dir)
        except StopSignal:
            raise
        except (Exception, SystemExit) as error:  # a failed step exits; KeyboardInterrupt still stops everything
            self.record["build_failed"][clip["clip"]] = str(error)
            self.save_record()
            self.log(f"BUILD FAILED {clip['clip']}: {error}")
            self.check_before_step()  # a busy GPU, a full disk or an edited checkout is not this clip's fault: stop
            self.failed_builds_in_a_row += 1
            if self.failed_builds_in_a_row >= MAX_FAILED_BUILDS_IN_A_ROW:
                raise SystemExit(f"two builds failed in a row, last: {clip['clip']}: {error}") from error
            return None
        self.failed_builds_in_a_row = 0
        if self.record["build_failed"].pop(clip["clip"], None) is not None:
            self.save_record()
        return build

    def check_together(self, jobs: list) -> None:
        """Score the policy runs of each scene together: the checks that compare models need them side by side."""
        groups = defaultdict(list)
        for job in jobs:
            row = self.results.get(job["run_id"], {})
            if job["run_key"] != score_rollouts.REPLAY_RUN_KEY and row.get("status") == "ok":
                grip = f"__grip_{job['grip']}" if job["grip"] else ""
                groups[f"{job['clip']}__{job['scene']}{grip}"].append(job["run_id"])
        for name, run_ids in groups.items():
            if len(run_ids) < 2 or self.record["checked_together"].get(name) == run_ids:
                continue
            try:
                scores = self.score([self.dir / "runs" / run_id for run_id in run_ids], name)
                for run_id in run_ids:
                    self.results[run_id].update(scores[run_id])
                self.record["checked_together"][name] = run_ids
            except RUN_ERRORS as error:
                for run_id in run_ids:
                    self.results[run_id]["validity"] = f"REFUSED: joint check failed: {error}"
                self.unchecked_groups.append(name)
                self.log(f"JOINT CHECK FAILED {name}: {error}")
            write_results(self.results_path, self.results)
            self.save_record()

    def caller(self):
        """The name that lets the builder read a test drive; only test mode has it."""
        return boreas_to_ncore.CLOSED_LOOP_EVAL_CALLER if self.mode == "test" else None


def alpasim_metrics(run_dir: Path) -> dict:
    """AlpaSim's own progress and distance of one run, or {} when it wrote none."""
    path = run_dir / "aggregate" / "results-summary.json"
    if not path.exists():
        return {}
    summary = json.loads(path.read_text())["metrics_results"][0]
    return {name: summary[name] for name in ALPASIM_COLUMNS if name in summary}


def mean_seconds(root: Path) -> dict:
    """Measured wall time of one build, replay and policy run, from the campaigns already under root."""
    seconds = defaultdict(list)
    for folder in CAMPAIGN_FOLDERS.values():
        rows = read_results(root / folder / "results" / "results.csv").values()
        for row in rows:
            if row["status"] == "ok" and row["seconds"]:
                kind = "replay" if row["run_key"] == score_rollouts.REPLAY_RUN_KEY else "policy run"
                seconds[kind].append(float(row["seconds"]))
        for clip in {row["clip"] for row in rows if row["status"] == "ok"}:  # only builds that were completed
            timings_path = root / folder / "builds" / clip / "timings.csv"
            if timings_path.exists():
                with timings_path.open(newline="") as csv_file:
                    steps = [float(step["seconds"]) for step in csv.DictReader(csv_file) if step["status"] == "done"]
                if steps:
                    seconds["build"].append(sum(steps))
    return {kind: sum(values) / len(values) for kind, values in seconds.items()}


def print_plan(campaign_jobs: list, measured: dict) -> None:
    """--dry-run: every run and the total time from measured times."""
    counts = defaultdict(int)
    for clip, jobs in campaign_jobs:
        counts["build"] += 1
        print(f"build {clip['clip']}")
        for job in jobs:
            counts["replay" if job["run_key"] == score_rollouts.REPLAY_RUN_KEY else "policy run"] += 1
            print(f"  {job['run_id']}")
    total_s = 0.0
    for kind, count in counts.items():
        if kind in measured:
            total_s += count * measured[kind]
            print(f"{kind}: {count} x {measured[kind]:.0f} s measured")
        else:
            print(f"{kind}: {count} x not measured")
    unmeasured = [kind for kind in counts if kind not in measured]
    print(f"total of the measured parts: {total_s / 3600:.1f} h" +
          (f"; NOT included: {', '.join(unmeasured)}" if unmeasured else ""))


def run_campaign(mode: str, root: Path, code_dir: Path, tools, recording=None, start_us=None, dry_run=False,
                 rerun=False, videos=False) -> Path:
    """Run (or resume) one campaign and return its folder. Every refusal comes before anything is fetched.

    Args:
        tools: fetch_poses, pick_clips, build_scene, simulate, score and check_host (HostTools for real runs).

    Raises:
        ValueError: a refusal; nothing was fetched, simulated or moved.
    """
    root, code_dir = Path(root).resolve(), Path(code_dir).resolve()
    if mode == "test":
        try:
            require_frozen_settings(code_dir)
        except ValueError as error:
            if not dry_run:  # a dry run reads poses only and shows what frozen settings would start
                raise
            print(f"NOT FROZEN: this plan cannot be started ({error})")
    sha = code_sha(code_dir, mode)
    closed_loop = load_config(code_dir, "closed_loop.yaml")
    adapters = selected_adapters(code_dir, root / "models", mode, closed_loop)
    drives = drives_to_run(code_dir, mode, recording, start_us)
    record = {"mode": mode, "git_sha": sha, "request": [recording, start_us],
              "sha256": {name: sha256_of(code_dir / "configs" / name) for name in FROZEN_CONFIGS},
              "segments_sha256": sha256_of(code_dir / SEGMENTS_JSON),
              "adapters": {f"{run_key} {selection}": digest
                           for (run_key, selection), (_, digest) in adapters.items()}}

    campaign_dir = root / CAMPAIGN_FOLDERS[mode]
    lock = None if dry_run else lock_campaign(campaign_dir)
    try:
        run_locked(campaign_dir, record, adapters, drives, mode, root, code_dir, tools, start_us, dry_run, rerun, videos)
    finally:
        if lock is not None:
            os.close(lock)
    return campaign_dir


def run_locked(campaign_dir, record, adapters, drives, mode, root, code_dir, tools, start_us, dry_run, rerun, videos):
    """run_campaign after its refusals that need no campaign folder."""
    if (campaign_dir / MOVE_MARKER).exists() and not dry_run:
        supersede(campaign_dir)
    record_path = campaign_dir / "campaign.json"
    earlier = json.loads(record_path.read_text()) if record_path.exists() else None
    earlier_rows = read_results(campaign_dir / "results" / "results.csv")
    differs = sorted(key for key in record if earlier and earlier[key] != record[key])
    resume = bool(earlier) and not earlier["finished"] and (
        not differs or only_unbuildable_clips_added(earlier, record, code_dir))
    refusal = None
    if not resume:
        known = sorted({row["run_key"] for row in earlier_rows.values()} & {run_key for run_key, _ in adapters})
        if known and not rerun:
            why = f"its {', '.join(differs)} differ" if differs else "it is finished"
            refusal = f"{campaign_dir} already has results of {known} and {why}; --rerun moves them aside"
            if not dry_run:
                raise ValueError(refusal)
        if (earlier or earlier_rows) and not dry_run:  # its built scenes may come from other code or settings
            supersede(campaign_dir)

    clips, picks, shortfalls = [], {}, []
    caller = boreas_to_ncore.CLOSED_LOOP_EVAL_CALLER if mode == "test" else None
    clips_per_segment = load_config(code_dir, "closed_loop.yaml")["clip_rule"]["clips_per_segment"]
    for drive, condition, own_row in drives:
        if mode == "test":
            boreas_root = tools.fetch_poses(drive, root, caller, campaign_dir)
            picked, rejected = tools.pick_clips(drive, boreas_root, caller)
            picks[drive] = pick_summary(picked, rejected, clips_per_segment)
            shortfalls += [f"{drive} {segment}: {counts['picked']} of {counts['wanted']} clips"
                           for segment, counts in picks[drive].items() if counts["picked"] < counts["wanted"]]
        else:
            picked = [{"segment": "train_segment", "start_us": start_us}]  # build_scene checks the clip's segment
        clips += [{"recording": drive, "start_us": int(clip["start_us"]), "segment": clip["segment"],
                   "condition": condition, "own_row": own_row, "clip": f"{mode}_{drive}_{int(clip['start_us'])}"}
                  for clip in picked]

    campaign = Campaign(mode, root, code_dir, tools, adapters)
    if dry_run:
        print_plan([(clip, campaign.clip_jobs(clip)) for clip in clips], mean_seconds(root))
        print("\n".join(f"fewer clips than wanted: {line}" for line in shortfalls))
        for clip in clips:
            print(f"clip {clip['recording']} {clip['segment']} start {clip['start_us']}")
        for drive, segments in picks.items():
            for segment, counts in segments.items():
                for entry in counts["rejected"]:
                    print(f"rejected {drive} {segment} start {entry['start_us']}: {entry['reason']}; "
                          f"replaced by {entry['replaced_by_us']}")
        if resume:
            run_ids = [job["run_id"] for clip in clips for job in campaign.clip_jobs(clip)]
            done = sum(earlier_rows.get(run_id, {}).get("status") in DONE_STATUSES for run_id in run_ids)
            print(f"would resume: {done} of {len(run_ids)} runs done already")
        elif refusal:
            print(f"needs --rerun: {refusal}")
        else:
            print("would move the earlier campaign aside and start anew" if earlier or earlier_rows
                  else "would start a new campaign")
        return

    record["checked_together"] = earlier["checked_together"] if resume else {}
    # a clip no longer picked would keep the campaign unfinished for ever
    record["build_failed"] = {name: error for name, error in earlier.get("build_failed", {}).items()
                              if name in {clip["clip"] for clip in clips}} if resume else {}
    if resume:  # which code ran the kept rows
        shas = earlier.get("earlier_git_shas", [])
        if earlier["git_sha"] != record["git_sha"]:
            shas = shas + [earlier["git_sha"]]
        if shas:
            record["earlier_git_shas"] = shas
    campaign.open(record, videos)
    for line in shortfalls:
        campaign.log(f"fewer clips than wanted: {line}")
    record.update(finished=False, clips=clips, picks=picks,
                  run_ids=[job["run_id"] for clip in clips for job in campaign.clip_jobs(clip)])
    campaign.save_record()
    for clip in clips:
        campaign.run_clip(clip)
    record["finished"] = not campaign.unchecked_groups and all(
        campaign.results.get(run_id, {}).get("status") in DONE_STATUSES for run_id in record["run_ids"])
    campaign.save_record()
    campaign.log("campaign finished" if record["finished"] else "campaign NOT finished: run the same command again")
    if record["build_failed"]:
        raise SystemExit(f"campaign NOT finished, build failed for {', '.join(record['build_failed'])}; "
                         f"run the same command again (results: {campaign_dir / 'results'})")


class HostTools:
    """The real builder, simulator and scorer."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        closed_loop = load_config(CODE_DIR, "closed_loop.yaml")
        self.min_free_gib = closed_loop["scene_building"]["min_free_gib"]
        self.idle_wait_s = closed_loop["closed_loop_eval"]["gpu_idle_wait_s"]
        self.run_timeout_s = closed_loop["closed_loop_eval"]["run_timeout_min"] * SECONDS_PER_MINUTE

    def fetch_poses(self, recording, root, caller, work_dir):
        import build_scene

        return build_scene.fetch_poses(recording, root, caller=caller, work_dir=work_dir)

    def pick_clips(self, recording, boreas_root, caller):
        import pick_clips

        configs = pick_clips.load_configs(CODE_DIR / "configs")
        return pick_clips.pick_for_recording(recording, boreas_root, configs, CODE_DIR / SEGMENTS_JSON,
                                             caller=caller)

    def build_scene(self, recording, start_us, name, root, caller, work_dir):
        import build_scene

        return build_scene.build_scene(recording, start_us, name, root, caller=caller, work_dir=work_dir)

    def check_host(self):
        """Stop cleanly on a full disk or a busy GPU (build_scene's guard), after our last process has had time to exit."""
        import build_scene

        try:
            build_scene.require_free_gpu_and_disk(self.root, self.min_free_gib, self.idle_wait_s)
        except RuntimeError as error:
            raise SystemExit(f"stopped: {error}") from error

    def run_limited(self, command, **popen_options) -> subprocess.CompletedProcess:
        """subprocess.run in its own process group, which is killed whole on a timeout or an interrupt.

        Raises:
            RuntimeError: the command was still running after run_timeout_s.
        """
        process = subprocess.Popen(command, start_new_session=True, **popen_options)
        try:
            stdout, stderr = process.communicate(timeout=self.run_timeout_s)
        except BaseException as error:  # also Ctrl-C: the terminal's signal does not reach the new group
            try:
                with contextlib.suppress(ProcessLookupError, PermissionError):  # raised once the group is gone
                    os.killpg(process.pid, signal.SIGTERM)
                    deadline_s = time.monotonic() + KILL_GRACE_S
                    while time.monotonic() < deadline_s:
                        process.poll()  # reaps an exited leader, whose zombie would keep the group alive
                        os.killpg(process.pid, 0)
                        time.sleep(KILL_POLL_S)
            finally:  # even on a second Ctrl-C: sim_run.sh's trap waits for services that may ignore SIGTERM
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(process.pid, signal.SIGKILL)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=KILL_GRACE_S)
            if isinstance(error, subprocess.TimeoutExpired):
                raise RuntimeError(f"timed out after {self.run_timeout_s} s") from error
            raise
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)

    def simulate(self, command, log_path, environment):
        with log_path.open("w") as log_file:
            # close_fds=False: the simulation inherits the campaign lock, the only inheritable descriptor
            return self.run_limited(command, env={**os.environ, **environment}, stdin=subprocess.DEVNULL,
                                    close_fds=False, stdout=log_file, stderr=subprocess.STDOUT).returncode

    def score(self, run_dirs, output_csv, replay_policy_start_s):
        output_csv.unlink(missing_ok=True)
        # exit code 1 is both "refused" and "crashed": only a CSV tells them apart, written whole or not at all
        completed = self.run_limited(
            ["bash", "-c", '. "$1" && shift && exec "$BOREAS_CL_ROOT/venv_alpasim/bin/python" "$@"', "score",
             str(SCRIPT_DIR / "host" / "env_alpasim.sh"), str(SCRIPT_DIR / "score_rollouts.py"),
             *map(str, run_dirs), "--output-csv", str(output_csv),
             "--replay-policy-start-s", str(replay_policy_start_s)],
            env={**os.environ, "BOREAS_CL_ROOT": str(self.root)}, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True)
        if not output_csv.exists():
            raise RuntimeError(f"scoring failed: {completed.stderr.strip().splitlines()[-1:]}")
        with output_csv.open(newline="") as csv_file:
            return list(csv.DictReader(csv_file))


class StopSignal(SystemExit):
    """SIGTERM or SIGHUP: unlike a failed build step's SystemExit, it stops the campaign."""


def stop_on_signals() -> None:
    """Make SIGTERM and SIGHUP raise StopSignal, so that run_limited kills the running simulation's group.

    An ignored signal stays ignored (nohup). SIGKILL cannot be caught: the simulation then keeps the campaign lock
    until it ends.
    """
    caught = [number for number in (signal.SIGTERM, signal.SIGHUP) if signal.getsignal(number) != signal.SIG_IGN]

    def stop(signal_number, frame):
        for number in caught:  # a second signal must not cut the group kill short
            signal.signal(number, signal.SIG_IGN)
        raise StopSignal(128 + signal_number)  # 128 + number: the shell's exit code for a signal

    for number in caught:
        signal.signal(number, stop)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", required=True, choices=sorted(CAMPAIGN_FOLDERS))
    parser.add_argument("--root", required=True, type=Path, help="the BOREAS_CL_ROOT folder")
    parser.add_argument("--recording", help="rehearsal: a validation drive")
    parser.add_argument("--start-us", type=int, help="rehearsal: the clip's first timestamp")
    parser.add_argument("--dry-run", action="store_true", help="list every run; fetches poses only")
    parser.add_argument("--rerun", action="store_true", help="move earlier results aside (logged) and run again")
    parser.add_argument("--videos", action="store_true", help="copy the policy runs' videos into the results folder")
    arguments = parser.parse_args(argv)
    if not arguments.dry_run:
        stop_on_signals()
    try:
        folder = run_campaign(arguments.mode, arguments.root, CODE_DIR, HostTools(arguments.root), arguments.recording,
                              arguments.start_us, arguments.dry_run, arguments.rerun, arguments.videos)
    except ValueError as error:
        raise SystemExit(f"refused: {error}") from error
    print(f"results: {folder / 'results'}")


if __name__ == "__main__":
    main()
