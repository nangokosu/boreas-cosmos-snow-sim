"""Closed-loop campaign: the test-mode refusals, known runs reaching their table cell, and resume.

Made-up runs in tmp_path with faked host tools; no real data is read.
"""

import csv
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "sim"))
import closed_loop_eval
import closed_loop_report
from boreas_cosmos_diffusion import report

CLEAR_TEST, SNOW_TEST, OWN_ROW_TEST = "2021-09-02-11-42", "2021-02-02-14-07", "2021-01-26-11-22"
SNOW_VAL = "2020-12-01-13-26"
EXPECTED_SCENARIO_ROWS, EXPECTED_MODELS = 6, 3  # clip counts come from the config
STAGE1, SIM_ADJ = ("shared/stage1/s1000", "val_clear"), ("snow/sim-adj/s1000", "val_real")
PICKS = {"shared/stage1/s1000": {"val_clear": 1},
         "snow/sim-adj/s1000": {"val_sim": 2, "val_real": 3},
         "snow/sim/s1000": {"val_sim": 4, "val_real": 5},
         "snow/sim-adj-real5/s1000": {"val_real": 6},
         "snow/sim-adj-real10/s1000": {"val_real": 7}}


@pytest.fixture
def real_step_check():
    """Asked for by a test that needs check_before_step with its settings and git checks."""


@pytest.fixture(autouse=True)
def host_only_step_check(request, monkeypatch):
    """Skip the git subprocesses before every simulated step, except where real_step_check is asked for."""
    if "real_step_check" not in request.fixturenames:
        monkeypatch.setattr(closed_loop_eval.Campaign, "check_before_step", lambda self: self.tools.check_host())


def git(code: Path, *arguments: str) -> str:
    command = ["git", "-C", str(code), "-c", "user.name=test", "-c", "user.email=test@invalid",
               "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *arguments]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


def commit(code: Path) -> str:
    """Commit the tracked part of the checkout if it changed, and return HEAD. segments.json stays untracked."""
    git(code, "add", "-A", "--", "configs", "data/sequence_weather.csv")
    if git(code, "status", "--porcelain", "--untracked-files=no"):
        git(code, "commit", "-qm", "code")
    return git(code, "rev-parse", "HEAD")


def make_world(tmp_path: Path) -> tuple:
    """(root folder, code checkout) with frozen settings, one commit and one adapter per selection."""
    root, code = tmp_path / "host", tmp_path / "code"
    shutil.copytree(REPO / "configs", code / "configs")
    (code / "data" / "processed").mkdir(parents=True)
    shutil.copy(REPO / "data" / "sequence_weather.csv", code / "data")
    (code / "data" / "processed" / "segments.json").write_text("{}")
    eval_config = yaml.safe_load((code / "configs" / "eval.yaml").read_text())
    eval_config["test_models"] = [[run_key, selection] for run_key, picks in PICKS.items() for selection in picks]
    # fixture: all three snow-study test drives in closed loop, so the clear and own-row logic stays checked
    eval_config["test_drives"] = {drive: {"closed_loop": True} for drive in (CLEAR_TEST, SNOW_TEST, OWN_ROW_TEST)}
    (code / "configs" / "eval.yaml").write_text(yaml.safe_dump(eval_config, sort_keys=False))
    freeze(code)
    git(code, "init", "-q")
    commit(code)
    for run_key, picks in PICKS.items():
        run_dir = root / "models" / run_key
        for selection, step in picks.items():
            adapter = run_dir / f"checkpoint-{step}" / "adapter"
            adapter.mkdir(parents=True)
            (adapter / "adapter.safetensors").write_bytes(f"{run_key} {step}".encode())
        (run_dir / "selected.json").write_text(json.dumps(
            {selection: {"checkpoint_step": step} for selection, step in picks.items()}))
    return root, code


def freeze(code: Path) -> None:
    """The frozen-settings file: the sha256 of the two settings files."""
    (code / "configs" / "frozen_settings.json").write_text(json.dumps(
        {name: hashlib.sha256((code / "configs" / name).read_bytes()).hexdigest()
         for name in ("closed_loop.yaml", "eval.yaml")}))


class FakeHost:
    """Stands in for the simulator, scorer and builder. outcome(job) overrides score columns of one run."""

    def __init__(self, root: Path, code: Path, outcome=lambda job: {}, interrupt_at=None, fail=lambda job: False,
                 starts=(100,)):
        self.root, self.code, self.outcome, self.interrupt_at, self.fail = root, code, outcome, interrupt_at, fail
        self.starts, self.simulated, self.fetched = starts, [], []
        self.seed_error = 0  # added to the seed the fake driver reports
        self.jobs, self.replay_starts = [], set()
        self.build_fail, self.busy = lambda start_us: False, False
        self.stray_driver = self.broken_summary = self.wrong_adapter = lambda job: False
        self.rejected = []  # pick_clips' rejected candidates, the same for every drive
        self.broken_joint_score = False  # the scorer crashes when it gets more than one run

    def fetch_poses(self, recording, root, caller, work_dir):
        self.fetched.append((recording, caller))
        return work_dir / "boreas_raw"

    def pick_clips(self, recording, boreas_root, caller):
        return [{"segment": "train_segment", "start_us": start_us} for start_us in self.starts], self.rejected

    def build_scene(self, recording, start_us, name, root, caller, work_dir):
        build = work_dir / "builds" / name
        rows = yaml.safe_load((self.code / "configs" / "closed_loop.yaml").read_text())["closed_loop_eval"]["rows"]
        for scene in dict.fromkeys(row["scene"] for row in rows):
            folder = build / "scenes" / scene
            folder.mkdir(parents=True, exist_ok=True)
            if scene.startswith(("stopped", "braking")):
                (folder / "hazard.json").write_text(json.dumps(
                    {"hazard": scene, "level": 2, "road_grip": 0.35 if "slippery" in scene else None,
                     "planted_track_id": "car"}))
        if self.build_fail(start_us):
            raise SystemExit("step convert failed: made up")
        return build

    def check_host(self):
        if self.busy:
            raise SystemExit("stopped: the GPU is in use")

    def simulate(self, command, log_path, environment):
        script, scene_dir, run_name = Path(command[1]).name, Path(command[2]), command[3]
        run_dir = (self.root / "runs" / run_name).resolve()
        (run_dir / "logs").mkdir(parents=True)
        job = {"run_id": run_dir.name, "scene": scene_dir.name, "clip": scene_dir.parents[1].name,
               "run_key": "recorded_drive", "selection": "", "adapter_sha256": "", "overrides": command[4:]}
        if script == "policy_sim.sh":
            policy = yaml.safe_load(Path(command[4]).read_text())
            checkpoint = Path(policy["checkpoint_dir"])
            digest = hashlib.sha256((checkpoint / "adapter" / "adapter.safetensors").read_bytes()).hexdigest()
            job.update(run_key=policy["run_key"], selection=policy["selection"], adapter_sha256=digest,
                       overrides=command[5:], session_seed=policy["session_seed"])
            (run_dir / "driver_out").mkdir()
            (run_dir / "driver_out" / "adapter.json").write_text(json.dumps(
                {"adapter_sha256": "another" if self.wrong_adapter(job) else digest, "session_seed": policy["session_seed"] + self.seed_error,
                 "driver_dir": str((self.root if self.stray_driver(job) else self.code) / "scripts" / "sim" /
                                   "boreas_edge_driver")}))
        if len(self.simulated) == self.interrupt_at:
            self.interrupt_at = None
            raise KeyboardInterrupt
        if self.fail(job):
            return 1
        self.simulated.append(job["run_id"])
        (run_dir / "logs" / "exit.txt").write_text("SIM_EXIT 0 peak_gpu_mib 1\n")
        (run_dir / "job.json").write_text(json.dumps(job))
        self.jobs.append(job)
        if self.broken_summary(job):
            (run_dir / "aggregate").mkdir()
            (run_dir / "aggregate" / "results-summary.json").write_text("{")
        return 0

    def score(self, run_dirs, output_csv, replay_policy_start_s):
        self.replay_starts.add(replay_policy_start_s)
        if self.broken_joint_score and len(run_dirs) > 1:
            raise RuntimeError("scoring failed: made up")
        rows = []
        for run_dir in run_dirs:
            job = json.loads((run_dir / "job.json").read_text())
            rows.append({"run_name": run_dir.name, "run_key": job["run_key"], "selection": job["selection"],
                         "adapter_sha256": job["adapter_sha256"], "route_completed": 0.5, "departed": False,
                         "mean_sideways_m": 1.0, "pace_ratio": 1.0, "pace_car_m": 10.0, "pace_human_m": 10.0,
                         "collided": False, "front_contact_cars": 0, "side_contact_cars": 0, "needless_stop_s": 0.0,
                         "validity": "not a policy run" if job["run_key"] == "recorded_drive" else "ACCEPTED",
                         **self.outcome(job)})
        return rows


def run(root, code, host, mode="test", **options):
    if (code / ".git").exists():  # most tests edit settings: run them as a committed checkout
        commit(code)
    return closed_loop_eval.run_campaign(mode, root, code, host, **options)


def results(campaign: Path) -> list:
    with (campaign / "results" / "results.csv").open(newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def test_refuses_without_frozen_settings_or_selection(tmp_path):
    def refused(change, message, mode="test", dry_runs=(True, False), **options):
        root, code = make_world(tmp_path / message.replace(" ", "_"))
        change(root, code)
        host = FakeHost(root, code)
        for dry_run in dry_runs:
            with pytest.raises(ValueError, match=message):
                run(root, code, host, mode=mode, dry_run=dry_run, **options)
        assert not host.fetched and not host.simulated

    def frozen(code):
        return code / "configs" / "frozen_settings.json"

    def edit_eval_config(root, code):
        (code / "configs" / "eval.yaml").write_text((code / "configs" / "eval.yaml").read_text() + "\n# edited\n")

    def copy_adapter(root, code):
        shutil.copy(root / "models/snow/sim/s1000/checkpoint-4/adapter/adapter.safetensors",
                    root / "models/snow/sim-adj/s1000/checkpoint-2/adapter/adapter.safetensors")

    def drop_one_selection(root, code):
        (root / "models/snow/sim/s1000/selected.json").write_text(json.dumps({"val_sim": {"checkpoint_step": 4}}))

    refused(lambda root, code: frozen(code).unlink(), "not frozen", dry_runs=(False,))
    refused(edit_eval_config, "differs from the frozen", dry_runs=(False,))
    refused(lambda root, code: (root / "models/snow/sim/s1000/selected.json").unlink(), "no selection")
    refused(drop_one_selection, "lacks the selection val_real")
    refused(copy_adapter, "same adapter")
    refused(lambda root, code: shutil.rmtree(code / ".git"), "not a git checkout")

    def list_a_validation_drive(root, code):
        eval_path = code / "configs" / "eval.yaml"
        eval_config = yaml.safe_load(eval_path.read_text())
        eval_config["test_drives"][SNOW_VAL] = {"closed_loop": True}
        eval_path.write_text(yaml.safe_dump(eval_config))
        freeze(code)

    refused(list_a_validation_drive, "not in drives.test")
    refused(lambda root, code: None, "validation drives only", mode="rehearsal", recording=SNOW_TEST, start_us=100)
    refused(lambda root, code: None, "takes its drives and clips", recording=SNOW_TEST)
    refused(lambda root, code: None, "not from the command line", start_us=100)

    root, code = make_world(tmp_path / "earlier")
    first = run(root, code, FakeHost(root, code))
    host = FakeHost(root, code)
    with pytest.raises(ValueError, match="already has results"):
        run(root, code, host)
    assert not host.simulated
    run(root, code, host, rerun=True)
    assert host.simulated and list((first / "superseded").glob("*/results/results.csv"))
    assert json.loads((first / "rerun_log.json").read_text())
    assert list((first / "superseded").glob("*/builds/*"))

    # a kill in the middle of moving an earlier campaign aside: the old builds are gone first, and the next start
    # finishes the move into the same folder
    root, code = make_world(tmp_path / "half_moved")
    campaign = run(root, code, FakeHost(root, code))
    real_rename, moves = Path.rename, []

    def killed_rename(path, target):
        moves.append(path)
        if len(moves) == 3:
            raise KeyboardInterrupt
        return real_rename(path, target)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Path, "rename", killed_rename)
        with pytest.raises(KeyboardInterrupt):
            run(root, code, FakeHost(root, code), rerun=True)
    assert not (campaign / "builds").exists()
    run(root, code, FakeHost(root, code))
    (moved,) = (campaign / "superseded").iterdir()
    assert all((moved / name).exists() for name in ("builds", "runs", "results", "campaign.json"))


def test_known_runs_reach_the_right_table_cell(tmp_path, capsys):
    root, code = make_world(tmp_path)

    def outcome(job):
        # the recorded drive collides in the second snow clip: its with-cars rows must be left out
        if job["run_key"] == "recorded_drive" and job["scene"].startswith("stopped_car_"):
            return {"hit_planted_car": job["scene"] != "stopped_car_4"}
        if job["run_key"] == "recorded_drive":
            bad = job["scene"] == "with_cars" and SNOW_TEST in job["clip"] and job["clip"].endswith("_200")
            return {"front_contact_cars": int(bad)}
        better = job["run_key"] == SIM_ADJ[0] and job["selection"] == SIM_ADJ[1]
        first_clip = job["clip"].endswith("_100")
        return {"route_completed": (0.9 if first_clip else 0.7) if better else (0.4 if first_clip else 0.3),
                "pace_car_m": 9.0 if first_clip else 1.0, "pace_human_m": 10.0 if first_clip else 30.0}

    config_path = code / "configs" / "closed_loop.yaml"
    config_path.write_text(config_path.read_text().replace("runs_per_clip: 1", "runs_per_clip: 2"))
    freeze(code)
    host = FakeHost(root, code, outcome, starts=(100, 200, 300))
    campaign = run(root, code, host)
    rows = results(campaign)

    config = yaml.safe_load(config_path.read_text())
    grips = config["hazards"]["road_grip"]
    expected_grips = {"slippery_snow": grips["snow"], "stopped_car_slippery_2": 0.35}
    shown_all = f"runtime.simulation_config.min_traffic_duration_us={config['collision']['min_traffic_duration_us']}"
    sent = {job["run_id"]: job for job in host.jobs}
    seeds = {}  # (clip, row) -> {model: its seeds}
    for row in rows:
        if row["run_id"] not in sent:
            continue
        overrides = sent[row["run_id"]]["overrides"]
        assert (shown_all in overrides) == (row["scene"] != "no_cars"), row["run_id"]
        grip = [word for word in overrides if word.startswith("+controller.road_grip=")]
        expected_grip = expected_grips.get(row["row"])
        assert grip == ([] if expected_grip is None else [f"+controller.road_grip={expected_grip}"]), row["run_id"]
        if row["run_key"] != "recorded_drive":
            model = (row["run_key"], row["selection"])
            seeds.setdefault((row["clip"], row["row"]), {}).setdefault(model, []).append(
                sent[row["run_id"]]["session_seed"])
    queries = round(config["ncore"]["clip_duration_s"] / config["closed_loop_eval"]["control_step_s"])
    for by_model in seeds.values():
        (first_seed, second_seed), *others = by_model.values()
        assert all(pair == [first_seed, second_seed] for pair in others) and second_seed - first_seed >= queries
    assert host.replay_starts == {config["clip_rule"]["handover_s"]}
    left_out = {row["run_id"] for row in rows if row["status"] == "left_out"}
    assert left_out and all(SNOW_TEST in run_id and "_200__" in run_id and "without_cars" not in run_id
                            for run_id in left_out)
    assert {row["row"] for row in rows if CLEAR_TEST in row["run_id"]} == {"normal", "without_cars"}
    assert not any("2021-04-29" in row["run_id"] for row in rows)

    table, text = closed_loop_report.build_report(campaign / "results" / "results.csv", code / "configs")

    def cell(run_key, selection, row="normal", condition="snow", own_row="False"):
        (found,) = [entry for entry in table if (entry["run_key"], entry["selection"], entry["row"],
                                                 entry["condition"], entry["own_row"]) ==
                    (run_key, selection, row, condition, own_row)]
        return found

    better = cell(*SIM_ADJ)
    # clips _100 (0.9) and _300 (0.7); clip _200 is left out. Pace is the ratio of the sums: 10/40, not the mean
    assert better["n_clips"] == 2 and better["route_completed"] == pytest.approx(0.8)
    assert better["pace_ratio"] == pytest.approx((9.0 + 1.0) / (10.0 + 30.0))
    assert better["difference"] == pytest.approx(0.45) and better["n_paired"] == 2
    assert cell(*SIM_ADJ, row="without_cars")["n_clips"] == 3
    assert cell(*SIM_ADJ, own_row="True")["n_clips"] == 3
    assert "route_completed (val_real pick): IMPROVES" in text
    assert "route_completed (val_sim pick): does not improve" in text
    assert "FUNCTIONAL CHECK" not in text
    # two paired resampling units with clip ratios 0.9 and 1/30: the interval of the ratio of sums spans them
    assert (better["pace_ci_low"], better["pace_ci_high"]) == pytest.approx((1.0 / 30.0, 0.9))
    missed = text.split("## Recorded drive misses the planted car")[1].split("##")[0]
    assert "__replay_stopped_car_4" in missed and "__replay_stopped_car_slippery_2" not in missed

    # one snow clip is one resampling unit: no interval, so no verdict
    root, code = make_world(tmp_path / "single")
    campaign = run(root, code, FakeHost(root, code, outcome))
    text = closed_loop_report.build_report(campaign / "results" / "results.csv", code / "configs")[1]
    assert "route_completed (val_real pick): NOT DECIDABLE" in text

    # fewer clips than wanted: counted per drive and segment, a segment with none included, and the verdict stands
    root, code = make_world(tmp_path / "short")
    host = FakeHost(root, code, outcome, starts=(100, 300))
    missing = {"segment": "heldout_segment", "target_m": 1.0, "start_us": None, "reason": "no frame in this segment",
               "replaced_by_us": None}
    host.rejected = [missing]
    wanted = config["clip_rule"]["clips_per_segment"]
    empty_line = f"{SNOW_TEST} heldout_segment: 0 of {wanted['heldout_segment']} clips"
    run(root, code, host, dry_run=True)
    assert empty_line in capsys.readouterr().out
    campaign = run(root, code, host)
    picks = json.loads((campaign / "campaign.json").read_text())["picks"][SNOW_TEST]
    assert picks["heldout_segment"] == {"picked": 0, "wanted": wanted["heldout_segment"], "rejected": [missing]}
    assert (picks["train_segment"]["picked"], picks["train_segment"]["wanted"]) == (2, wanted["train_segment"])
    assert empty_line in (campaign / "results" / "log.txt").read_text()
    text = closed_loop_report.build_report(campaign / "results" / "results.csv", code / "configs")[1]
    assert empty_line in text.split("## Falsification rule")[0]
    verdict = text.split("## Falsification rule")[1].split("\n## ")[0]
    assert empty_line in verdict and "(val_real pick): IMPROVES" in verdict

    # the report reads the campaign's own settings only
    (code / "configs" / "eval.yaml").write_text((code / "configs" / "eval.yaml").read_text() + "\n# edited\n")
    with pytest.raises(ValueError, match="eval.yaml"):
        closed_loop_report.build_report(campaign / "results" / "results.csv", code / "configs")
    (campaign / "results" / "campaign.json").unlink()
    with pytest.raises(ValueError, match="eval.yaml"):
        closed_loop_report.build_report(campaign / "results" / "results.csv", code / "configs")

    # a refused run of a compared model: no verdict for the picks it belongs to, and the line names it
    def refused(model, clips):
        def refusing_outcome(job):
            columns = outcome(job)
            if (job["run_key"], job["selection"]) == model and job["clip"].endswith(clips) and \
                    SNOW_TEST in job["clip"] and "__normal__" in job["run_id"]:
                columns["validity"] = "REFUSED: made up"
            return columns

        root, code = make_world(tmp_path / f"refused_{model[1]}")
        campaign = run(root, code, FakeHost(root, code, refusing_outcome, starts=(100, 300)))
        text = closed_loop_report.build_report(campaign / "results" / "results.csv", code / "configs")[1]
        return {line.split("(")[1].split(" pick")[0]: line for line in text.splitlines() if " pick): " in line}

    lines = refused(SIM_ADJ, ("_100", "_300"))  # every run of one headline pick
    assert "no verdict" in lines["val_real"] and "made up" in lines["val_real"]
    assert f"test_{SNOW_TEST}_100__normal__snow-sim-adj" in lines["val_real"]
    assert "no verdict" not in lines["val_sim"]
    lines = refused(STAGE1, ("_100",))  # one run of the baseline blocks every pick
    assert all("no verdict" in line and "made up" in line for line in lines.values()) and len(lines) == 2


def test_resume_neither_repeats_nor_skips_a_run(tmp_path):
    root, code = make_world(tmp_path)
    complete = FakeHost(root, code)
    run(root, code, complete, mode="rehearsal", recording=SNOW_VAL, start_us=100)
    expected = sorted(complete.simulated)

    root, code = make_world(tmp_path / "interrupted")
    host = FakeHost(root, code, interrupt_at=7)
    options = {"mode": "rehearsal", "recording": SNOW_VAL, "start_us": 100}
    with pytest.raises(KeyboardInterrupt):
        run(root, code, host, **options)
    campaign = run(root, code, host, **options)
    assert sorted(host.simulated) == expected
    assert len(list((campaign / "runs_aside").iterdir())) == 1
    assert all(row["status"] == "ok" and row["label"] == "FUNCTIONAL CHECK, NOT A RESULT" for row in results(campaign))
    text = closed_loop_report.build_report(campaign / "results" / "results.csv", code / "configs")[1]
    assert "FUNCTIONAL CHECK, NOT A RESULT" in text and "WARNING" not in text
    (code / "configs" / "eval.yaml").write_text((code / "configs" / "eval.yaml").read_text() + "\n# edited\n")
    text = closed_loop_report.build_report(campaign / "results" / "results.csv", code / "configs")[1]
    assert "WARNING" in text and "eval.yaml" in text

    # two runs that always fail stop the first start only: the resume retries them and goes on to the rest
    root, code = make_world(tmp_path / "stuck")
    host = FakeHost(root, code, fail=lambda job: job["run_key"] == "recorded_drive" and
                    job["scene"] in ("stopped_car_4", "braking_car_4"))
    with pytest.raises(SystemExit, match="two failures in a row"):
        run(root, code, host, **options)
    campaign = run(root, code, host, **options)
    assert sorted(row["status"] for row in results(campaign) if row["status"] != "ok") == ["failed", "failed"]
    assert len(host.simulated) == len(expected) - 2

    # a crash of the joint check does not stop the campaign: unfinished, its runs refused, checked again on resume
    root, code = make_world(tmp_path / "joint")
    host = FakeHost(root, code)
    host.broken_joint_score = True
    campaign = run(root, code, host, **options)
    assert sorted(host.simulated) == expected
    assert not json.loads((campaign / "campaign.json").read_text())["finished"]
    assert any(row["validity"].startswith("REFUSED: joint check") for row in results(campaign))
    host.broken_joint_score = False
    run(root, code, host, **options)
    assert json.loads((campaign / "campaign.json").read_text())["finished"]
    assert sorted(host.simulated) == expected
    assert not any(row["validity"].startswith("REFUSED") for row in results(campaign))

    # a failed run does not stop the campaign and is retried; two failures in a row on two scenes stop it
    root, code = make_world(tmp_path / "failing")
    host = FakeHost(root, code, fail=lambda job: job["run_key"] == STAGE1[0] and job["scene"] == "no_cars")
    campaign = run(root, code, host, **options)
    assert [row["status"] for row in results(campaign) if row["status"] != "ok"] == ["failed"]
    host.fail = lambda job: False
    run(root, code, host, **options)
    assert all(row["status"] == "ok" for row in results(campaign))

    # a driver that ran with another seed is a failed run; an unfinished campaign with other settings is not resumed
    root, code = make_world(tmp_path / "driver")
    host = FakeHost(root, code)
    host.seed_error = 1
    with pytest.raises(SystemExit):
        run(root, code, host, **options)
    (code / "configs" / "eval.yaml").write_text((code / "configs" / "eval.yaml").read_text() + "\n# edited\n")
    with pytest.raises(ValueError, match="already has results"):
        run(root, code, host, **options)

    # a driver with another adapter or from another code copy, or a malformed AlpaSim summary, fails that run only
    for name, hook, reason in (("stray", "stray_driver", "outside"), ("summary", "broken_summary", "Expecting"),
                               ("adapter", "wrong_adapter", "loaded adapter another")):
        root, code = make_world(tmp_path / name)
        host = FakeHost(root, code)
        setattr(host, hook, lambda job: job["run_key"] == STAGE1[0] and job["scene"] == "no_cars")
        rows = results(run(root, code, host, **options))
        (failed,) = [row for row in rows if row["status"] != "ok"]
        assert failed["status"] == "failed" and reason in failed["reason"] and len(rows) == len(host.simulated)

    root, code = make_world(tmp_path / "stopping")
    with pytest.raises(SystemExit, match="two failures in a row"):
        run(root, code, FakeHost(root, code, fail=lambda job: job["run_key"] != "recorded_drive"), **options)


def test_a_failed_build_a_second_start_and_a_busy_host(tmp_path, real_step_check):
    options = {"mode": "test"}
    root, code = make_world(tmp_path)
    host = FakeHost(root, code, starts=(100, 200))
    with pytest.raises(SystemExit, match="two builds failed in a row"):
        host.build_fail = lambda start_us: True
        run(root, code, host, **options)
    campaign = root / "closed_loop_test"
    assert not host.simulated

    # a changed setting makes the unfinished campaign new: its built scenes move aside, although it has no result
    (code / "configs" / "eval.yaml").write_text((code / "configs" / "eval.yaml").read_text() + "\n# edited\n")
    freeze(code)
    host.build_fail = lambda start_us: start_us == 100 and not host.simulated
    with pytest.raises(SystemExit, match="build failed"):
        run(root, code, host, **options)
    assert list((campaign / "superseded").glob("*/builds/*"))
    failed_clip = f"test_{CLEAR_TEST}_100"
    assert host.simulated and not any(failed_clip in run_id for run_id in host.simulated)
    text = closed_loop_report.build_report(campaign / "results" / "results.csv", code / "configs")[1]
    assert "NOT FINISHED" in text.split("\n")[2] and f"{failed_clip}__replay_with_cars" in text
    assert "IMPROVES" not in text and "does not improve" not in text and "no verdict" in text
    assert "## Scene builds that failed: 1" in text
    sections = [section for section in text.split("\n## ") if section.split("\n")[0] in ("normal", "without_cars")]
    assert sections and all(f"build failed: {failed_clip}: step convert failed" in section for section in sections)

    host.build_fail = lambda start_us: False  # the same command retries the clip
    run(root, code, host, **options)
    text = closed_loop_report.build_report(campaign / "results" / "results.csv", code / "configs")[1]
    assert "NOT FINISHED" not in text and "build failed:" not in text
    # a section about failures appears only when there is one
    assert not any(title in text for title in ("## Scene builds that failed", "## Failed runs", "## Refused by"))
    assert any(failed_clip in run_id for run_id in host.simulated)

    # a busy machine stops the campaign before a half-finished run folder is moved aside
    root, code = make_world(tmp_path / "busy")
    host = FakeHost(root, code, interrupt_at=1)
    with pytest.raises(KeyboardInterrupt):
        run(root, code, host, **options)
    host.busy = True
    with pytest.raises(SystemExit, match="GPU is in use"):
        run(root, code, host, **options)
    campaign = root / "closed_loop_test"
    assert not list((campaign / "runs_aside").iterdir())

    # a second start is refused while the first, or a simulation it left behind, is alive
    host.busy, lock = False, closed_loop_eval.lock_campaign(campaign)
    with pytest.raises(ValueError, match="still running"):
        run(root, code, host, **options)
    log_path = tmp_path / "orphan.log"
    closed_loop_eval.HostTools(tmp_path).simulate(
        ["bash", "-c", "sleep 30 > /dev/null 2>&1 & echo $!"], log_path, {})
    os.close(lock)
    try:
        with pytest.raises(ValueError, match="still running"):
            run(root, code, host, **options)
    finally:
        os.kill(int(log_path.read_text()), signal.SIGTERM)

    # a hung simulation or scorer is stopped after the configured time, with everything it started
    tools = closed_loop_eval.HostTools(tmp_path)
    settings = yaml.safe_load((REPO / "configs" / "closed_loop.yaml").read_text())["closed_loop_eval"]
    assert tools.run_timeout_s == settings["run_timeout_min"] * 60
    tools.run_timeout_s = 1
    with pytest.raises(RuntimeError, match="timed out"):
        tools.simulate(["bash", "-c", "sleep 30 & echo $!; wait"], log_path, {})
    child_pid = int(log_path.read_text())
    deadline_s = time.monotonic() + 5
    with pytest.raises(ProcessLookupError):
        while time.monotonic() < deadline_s:
            os.kill(child_pid, 0)
            time.sleep(0.05)
    # the grace period is for the whole group: a grandchild still cleaning up when the leader has exited gets to finish
    cleaner, cleaned = tmp_path / "cleaner.sh", tmp_path / "cleaned"
    cleaner.write_text('trap \'sleep 1; echo done > "$1"; exit\' TERM\nsleep 30 &\nwait\n')
    with pytest.raises(RuntimeError, match="timed out"):
        tools.simulate(["bash", "-c", 'bash "$0" "$1" & wait', str(cleaner), str(cleaned)], log_path, {})
    assert cleaned.exists()
    scorer_python = tmp_path / "venv_alpasim" / "bin" / "python"
    scorer_python.parent.mkdir(parents=True)
    scorer_python.write_text("#!/bin/sh\nsleep 30\n")
    scorer_python.chmod(0o755)
    with pytest.raises(RuntimeError, match="timed out"):
        tools.score([tmp_path], tmp_path / "scores.csv", 2.2)

    # SIGTERM to the campaign stops the running simulation too; a signal ignored by nohup stays ignored
    child_code = ("import signal, sys\n"
                  f"sys.path.insert(0, {str(REPO / 'scripts' / 'sim')!r})\n"
                  "import closed_loop_eval\n"
                  "signal.signal(signal.SIGHUP, signal.SIG_IGN)\n"
                  "closed_loop_eval.stop_on_signals()\n"
                  "assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN\n"
                  f"tools = closed_loop_eval.HostTools({str(tmp_path)!r})\n"
                  "tools.simulate(['bash', '-c', 'sleep 30 & echo $!; wait'], __import__('pathlib').Path(sys.argv[1]), {})\n")
    signal_log = tmp_path / "signal.log"
    child = subprocess.Popen([sys.executable, "-c", child_code, str(signal_log)])
    deadline_s = time.monotonic() + 30
    while time.monotonic() < deadline_s and not (signal_log.exists() and signal_log.read_text().endswith("\n")):
        time.sleep(0.05)
    grandchild_pid = int(signal_log.read_text())
    child.send_signal(signal.SIGTERM)
    assert child.wait(timeout=30) == 128 + signal.SIGTERM
    deadline_s = time.monotonic() + 5
    with pytest.raises(ProcessLookupError):
        while time.monotonic() < deadline_s:
            os.kill(grandchild_pid, 0)
            time.sleep(0.05)


def test_the_code_folder_must_be_a_clean_git_checkout_and_gives_its_commit(tmp_path):
    _, code = make_world(tmp_path)
    head = commit(code)
    assert closed_loop_eval.code_sha(code, "test") == head == closed_loop_eval.code_sha(code, "rehearsal")

    (code / "untracked.txt").write_text("x")  # untracked files do not make it dirty
    assert closed_loop_eval.code_sha(code, "test") == head

    stray = code / "scripts" / "sim" / "stray.py"  # but an untracked file among the code that runs does
    stray.parent.mkdir(parents=True)
    stray.write_text("x")
    with pytest.raises(ValueError, match="uncommitted changes"):
        closed_loop_eval.code_sha(code, "test")
    stray.unlink()

    (code / "configs" / "eval.yaml").write_text((code / "configs" / "eval.yaml").read_text() + "\n# edited\n")
    with pytest.raises(ValueError, match="uncommitted changes"):
        closed_loop_eval.code_sha(code, "test")
    # a rehearsal still runs, but never records the clean commit for edited code
    assert closed_loop_eval.code_sha(code, "rehearsal") == "unrecorded"

    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(ValueError, match="not a git checkout"):
        closed_loop_eval.code_sha(plain, "test")
    assert closed_loop_eval.code_sha(plain, "rehearsal") == "unrecorded"
    # a folder inside some other checkout is not a checkout of this code
    with pytest.raises(ValueError, match="not a git checkout"):
        closed_loop_eval.code_sha(code / "configs", "test")


def test_an_edit_during_a_campaign_stops_it_without_a_failed_run(tmp_path, real_step_check):
    root, code = make_world(tmp_path)
    host = FakeHost(root, code)
    simulate = host.simulate

    def simulate_then_edit(*arguments):
        (code / "scripts").mkdir(exist_ok=True)
        (code / "scripts" / "stray.py").write_text("x")
        return simulate(*arguments)

    def simulate_then_edit_segments(*arguments):
        (code / "data" / "processed" / "segments.json").write_text('{"edited": true}')
        return simulate(*arguments)

    # segments.json is git-ignored and decides the clip picks, so git alone does not notice this edit
    host.simulate = simulate_then_edit_segments
    with pytest.raises(SystemExit, match="segments.json changed"):
        run(root, code, host)
    assert [row["status"] for row in results(root / "closed_loop_test")] == ["ok"] and len(host.simulated) == 1

    (code / "data" / "processed" / "segments.json").write_text("{}")
    host.simulate = simulate_then_edit
    with pytest.raises(SystemExit, match="uncommitted changes"):
        run(root, code, host)
    assert [row["status"] for row in results(root / "closed_loop_test")] == ["ok", "ok"] and len(host.simulated) == 2


def test_the_sim_length_comes_from_the_config(tmp_path):
    config_path = REPO / "configs" / "closed_loop.yaml"
    words = subprocess.run(["bash", str(REPO / "scripts/sim/host/rollout_length.sh"), sys.executable, str(config_path)],
                           capture_output=True, text=True, check=True).stdout.split()
    campaign = closed_loop_eval.Campaign("test", tmp_path, REPO, None, {})
    assert words[0] == f"runtime.simulation_config.n_sim_steps={campaign.queries_per_run}"
    control_step_s = yaml.safe_load(config_path.read_text())["closed_loop_eval"]["control_step_s"]
    assert words[1] == f"runtime.simulation_config.control_timestep_us={round(control_step_s * 1_000_000)}"
    for script in ("policy_sim.sh", "replay_sim.sh"):
        text = (REPO / "scripts/sim/host" / script).read_text()
        assert "rollout_length.sh" in text and "n_sim_steps=" not in text


def test_test_mode_runs_exactly_the_listed_models_and_reports_the_dose_arm_minus_the_headline(tmp_path):
    headline, dose = ("snow/sim-adj/s1000", "val_sim"), ("snow/sim-adj-real10/s1000", "val_real")

    def outcome(job):
        return {"route_completed": 0.9 if job["run_key"] == dose[0] else 0.5}

    real = yaml.safe_load((REPO / "configs" / "eval.yaml").read_text())
    # the real settings (no own-row drive in closed loop), then the fixture drives, which add the own-row cells
    for name, test_drives, own_rows in (("real", real["test_drives"], {"False"}), ("fixture", None, {"False", "True"})):
        root, code = make_world(tmp_path / name)
        eval_path = code / "configs" / "eval.yaml"
        eval_config = yaml.safe_load(eval_path.read_text())
        eval_config.update(test_models=real["test_models"], test_drives=test_drives or eval_config["test_drives"])
        eval_path.write_text(yaml.safe_dump(eval_config, sort_keys=False))
        freeze(code)
        adapters = closed_loop_eval.selected_adapters(
            code, root / "models", "test", yaml.safe_load((code / "configs" / "closed_loop.yaml").read_text()))
        assert set(adapters) == {STAGE1, headline, dose}
        campaign = run(root, code, FakeHost(root, code, outcome, starts=(100, 200)))
        text = closed_loop_report.build_report(campaign / "results" / "results.csv", code / "configs")[1]
        section = text.split("## Dose arm minus headline")[1].split("\n## ")[0]
        assert "how the checkpoint was picked" in section and "val_sim" in section
        lines = [line for line in section.splitlines() if "| normal | snow/sim-adj-real10/s1000 |" in line]
        assert {line.split("|")[2].strip() for line in lines} == own_rows
        assert all("| route_completed | 0.400 |" in line for line in lines)


def test_the_real_settings_list_only_the_closed_loop_snow_drive(tmp_path, capsys):
    root, code = make_world(tmp_path)
    shutil.copy(REPO / "configs" / "eval.yaml", code / "configs" / "eval.yaml")
    freeze(code)
    wanted = yaml.safe_load((code / "configs" / "closed_loop.yaml").read_text())["clip_rule"]["clips_per_segment"]
    host = FakeHost(root, code)
    clips = [segment for segment, count in wanted.items() for _ in range(count)]
    host.pick_clips = lambda *arguments: ([{"segment": segment, "start_us": start_us}
                                           for start_us, segment in enumerate(clips)], [])
    run(root, code, host, dry_run=True)
    policy_runs = [line.strip() for line in capsys.readouterr().out.splitlines()
                   if line.startswith("  ") and "__replay_" not in line]
    assert len(policy_runs) == len(clips) * EXPECTED_SCENARIO_ROWS * EXPECTED_MODELS
    assert all(run_id.startswith(f"test_{OWN_ROW_TEST}_") for run_id in policy_runs)
    assert [drive for drive, _ in host.fetched] == [OWN_ROW_TEST]
    # the train segment of that drive is training data: no clip is wanted there, and none missing is reported
    assert wanted["train_segment"] == 0 and len(clips) == 2
    campaign = run(root, code, host)
    record = json.loads((campaign / "campaign.json").read_text())
    assert record["finished"] and {clip["own_row"] for clip in record["clips"]} == {False}
    assert list(record["picks"][OWN_ROW_TEST]) == ["heldout_segment"]
    assert "fewer clips than wanted" not in (campaign / "results" / "log.txt").read_text()


def test_a_drive_with_another_role_gets_its_own_row_only_beside_a_main_snow_drive(tmp_path):
    root, code = make_world(tmp_path)
    eval_path = code / "configs" / "eval.yaml"

    def own_rows(*drives):
        eval_config = yaml.safe_load(eval_path.read_text())
        eval_config["test_drives"] = {drive: {"closed_loop": True} for drive in drives}
        eval_path.write_text(yaml.safe_dump(eval_config, sort_keys=False))
        return {drive: own_row for drive, _, own_row in closed_loop_eval.drives_to_run(code, "test", None, None)}

    assert own_rows(CLEAR_TEST, OWN_ROW_TEST) == {CLEAR_TEST: False, OWN_ROW_TEST: False}
    assert own_rows(SNOW_TEST, OWN_ROW_TEST) == {SNOW_TEST: False, OWN_ROW_TEST: True}


def test_report_leaves_out_rows_that_are_not_runs_of_the_campaign(tmp_path):
    root, code = make_world(tmp_path)
    campaign = run(root, code, FakeHost(root, code), mode="rehearsal", recording=SNOW_VAL, start_us=100)
    results_path = campaign / "results" / "results.csv"
    table, text = closed_loop_report.build_report(results_path, code / "configs")
    rows = results(campaign)
    stray = next(row for row in rows if row["run_key"] == SIM_ADJ[0] and row["row"] == "normal")
    with results_path.open("a", newline="") as csv_file:  # a row left over from a clip the campaign dropped
        csv.DictWriter(csv_file, fieldnames=list(stray)).writerow(
            {**stray, "run_id": "dropped_run", "clip": "dropped_clip", "route_completed": "0.0"})
    table_after, text_after = closed_loop_report.build_report(results_path, code / "configs")
    note = "Rows of results.csv that are not runs of this campaign, not counted: 1"
    assert table_after == table
    assert note in text_after and "not runs of this campaign" not in text
    assert text_after.replace(f"{note}\n\n", "") == text


@pytest.mark.parametrize("clip_count", [2, 5, 6])
def test_report_flags_a_verdict_on_fewer_than_six_clips(tmp_path, clip_count):
    def outcome(job):
        return {"route_completed": 0.9 if job["run_key"] == SIM_ADJ[0] else 0.5}

    root, code = make_world(tmp_path)
    host = FakeHost(root, code, outcome)
    host.pick_clips = lambda *arguments: ([{"segment": "heldout_segment", "start_us": start_us}
                                           for start_us in range(clip_count)], [])
    campaign = run(root, code, host)
    text = closed_loop_report.build_report(campaign / "results" / "results.csv", code / "configs")[1]
    top = text.split("## Clips picked")[0]
    verdict = text.split("## Falsification rule")[1].split("\n## ")[0]
    assert f"Snow clips in these numbers: {clip_count}" in top
    assert closed_loop_report.DRIVE_CHANGE_NOTE == report.DRIVE_CHANGE_NOTE and report.DRIVE_CHANGE_NOTE in top
    comparisons = [line for line in verdict.splitlines() if " pick): " in line]
    assert comparisons and all("IMPROVES" in line and "CI [" in line for line in comparisons)
    sections = [section.split("\n") for section in text.split("\n## ")]
    dose_tables = [lines for lines in sections if any(line.startswith("| ") and "-real" in line for line in lines)]
    assert len(dose_tables) > 1  # the dose section and the scenario tables
    for lines in dose_tables:
        first_table_line = next(index for index, line in enumerate(lines) if line.startswith("| "))
        assert closed_loop_report.SAME_DAY_LINE in lines[:first_table_line]
    if clip_count < 6:
        flag = f"{clip_count} clips: NOT CONCLUSIVE, true only on these {clip_count} clips"
        assert flag in top and all(flag in line for line in comparisons)
        assert flag in text.split("## Dose arm minus headline")[1].split("\n## ")[0]
    else:
        assert "NOT CONCLUSIVE" not in text


def test_resume_after_a_clip_is_declared_unbuildable_keeps_the_finished_clip(tmp_path, capsys):
    root, code = make_world(tmp_path)
    shutil.copy(REPO / "configs" / "eval.yaml", code / "configs" / "eval.yaml")
    config_path = code / "configs" / "closed_loop.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["clip_rule"].pop("unbuildable_clips", None)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    freeze(code)
    host = FakeHost(root, code)
    host.pick_clips = lambda *arguments: ([{"segment": "heldout_segment", "start_us": start_us}
                                           for start_us in host.starts], [])
    host.starts, host.build_fail = (100, 200), lambda start_us: start_us == 200
    with pytest.raises(SystemExit, match="build failed"):
        run(root, code, host)
    campaign = root / "closed_loop_test"
    kept_lines = (campaign / "results" / "results.csv").read_bytes().splitlines()
    finished_runs = list(host.simulated)
    assert finished_runs

    earlier_sha = commit(code)
    config["clip_rule"]["unbuildable_clips"] = {OWN_ROW_TEST: {200: "made up"}}
    host.starts, host.build_fail = (100, 300), lambda start_us: False

    other = {**config, "closed_loop_eval": {**config["closed_loop_eval"], "gpu_idle_wait_s": 31}}
    config_path.write_text(yaml.safe_dump(other, sort_keys=False))
    freeze(code)
    with pytest.raises(ValueError, match="already has results"):
        run(root, code, host)
    assert host.simulated == finished_runs

    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    freeze(code)
    capsys.readouterr()
    run(root, code, host, dry_run=True)
    done = f"would resume: {len(finished_runs)} of {2 * len(finished_runs)} runs done already"
    assert done in capsys.readouterr().out and host.simulated == finished_runs
    run(root, code, host)
    record = json.loads((campaign / "campaign.json").read_text())
    assert record["finished"] and not record["build_failed"] and not (campaign / "superseded").exists()
    assert record["earlier_git_shas"] == [earlier_sha] and record["git_sha"] != earlier_sha
    assert (campaign / "results" / "results.csv").read_bytes().splitlines()[:len(kept_lines)] == kept_lines
    new_runs = host.simulated[len(finished_runs):]
    assert len(new_runs) == len(finished_runs) and all("_300__" in run_id for run_id in new_runs)


def test_a_dry_run_with_unfrozen_settings_prints_the_plan_and_changes_nothing(tmp_path, capsys):
    root, code = make_world(tmp_path)
    campaign = run(root, code, FakeHost(root, code))
    (code / "configs" / "eval.yaml").write_text((code / "configs" / "eval.yaml").read_text() + "\n# edited\n")
    host = FakeHost(root, code)
    host.rejected = [{"segment": "train_segment", "target_m": 1.0, "start_us": 50, "reason": "made up reason",
                      "replaced_by_us": 100}]
    capsys.readouterr()

    run(root, code, host, dry_run=True)

    printed = capsys.readouterr().out
    assert "NOT FROZEN: this plan cannot be started" in printed
    assert "train_segment start 100" in printed and "made up reason" in printed and "needs --rerun" in printed
    assert not host.simulated and not (campaign / "superseded").exists()
    with pytest.raises(ValueError, match="differs from the frozen"):
        run(root, code, host, rerun=True)
    assert not host.simulated and not (campaign / "superseded").exists()

    freeze(code)
    run(root, code, host, dry_run=True, rerun=True)
    printed = capsys.readouterr().out
    assert "NOT FROZEN" not in printed and "would move the earlier campaign aside" in printed
