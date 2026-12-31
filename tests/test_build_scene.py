"""Tests for the scene builder of the closed-loop test and its clip rule (build_scene.py, pick_clips.py)."""

import hashlib
import io
import itertools
import json
import subprocess
import sys
import urllib.error
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "sim"))

import boreas_to_ncore  # noqa: E402
import build_scene  # noqa: E402
import pick_clips  # noqa: E402

EVAL = boreas_to_ncore.CLOSED_LOOP_EVAL_CALLER
SPLITS = yaml.safe_load((REPO_ROOT / "configs" / "splits.yaml").read_text())
TEST_RECORDING = SPLITS["drives"]["test"][0]
SNOW_TRAIN_ONLY = "2021-01-26-11-22"  # snow_train on the train segment, test on the held-out segment
START_US = 1_600_000_000_000_000


def test_only_the_locked_program_may_build_a_test_clip(tmp_path, capsys):
    commands = []

    def record(*argv, **options):
        commands.append(argv)

    with pytest.raises(ValueError, match="may not"):
        build_scene.build_scene(TEST_RECORDING, START_US, "clip", tmp_path, run_command=record)
    with pytest.raises((ValueError, SystemExit)):
        build_scene.main(["--recording", TEST_RECORDING, "--start-us", str(START_US), "--name", "clip",
                          "--root", str(tmp_path)])
    assert not commands and not list(tmp_path.iterdir())

    build_scene.build_scene(TEST_RECORDING, START_US, "clip", tmp_path, caller=EVAL, dry_run=True)
    assert EVAL in capsys.readouterr().out

    # snow_train is refused for everyone: its only other role is the held-out segment, for the locked program.
    assert boreas_to_ncore.allowed_segments(SNOW_TRAIN_ONLY, SPLITS, EVAL) == ["heldout_segment"]
    for recording in SPLITS["drives"]["clear_train"][:1] + SPLITS["drives"]["snow_synth_source"][:1]:
        for caller in (EVAL, boreas_to_ncore.CONVERTER_CALLER):
            assert boreas_to_ncore.allowed_segments(recording, SPLITS, caller) == []
    assert boreas_to_ncore.allowed_segments(SNOW_TRAIN_ONLY, SPLITS, boreas_to_ncore.CONVERTER_CALLER) == []


def straight_drive():
    """10 Hz, 10 m/s along x (arc = x), standing 60 s at arc 500; train up to 1000 m, held-out from 1100 to 1500 m."""
    arc_m = np.concatenate([np.arange(0, 500), np.full(600, 500), np.arange(500, 1700)]).astype(np.float64)
    times_us = START_US + np.arange(len(arc_m)) * 100_000
    labels = np.where(arc_m < 1000, "train_segment",
                      np.where((arc_m >= 1100) & (arc_m < 1500), "heldout_segment", "buffer"))
    positions = np.column_stack([arc_m, np.zeros_like(arc_m)])
    return times_us, positions, labels, arc_m


def test_clip_rule_is_fixed():
    rule = {"clip_duration_s": 20.0, "recording_margin_s": 0.5, "handover_s": 2.2, "max_gap_s": 0.25,
            "self_near_m": 15.0, "self_arc_m": 60.0, "min_route_m": 0.1, "min_credible_pace": 0.5,
            "clips_per_segment": {"train_segment": 3, "heldout_segment": 1}}
    intervals = {"train_segment": [[0.0, 1000.0]], "heldout_segment": [[1100.0, 1500.0]]}
    times_us, positions, labels, arc_m = straight_drive()

    picked, rejected = pick_clips.pick_clips(times_us, positions, labels, arc_m, intervals, rule)

    assert (picked, rejected) == pick_clips.pick_clips(times_us, positions, labels, arc_m, intervals, rule)
    assert [clip["segment"] for clip in picked] == ["train_segment"] * 3 + ["heldout_segment"]
    for clip in picked:  # margins included, a clip stays inside its segment
        rows = (times_us >= clip["start_us"] - 500_000) & (times_us < clip["start_us"] + 20_500_000)
        assert set(labels[rows]) == {clip["segment"]}
    # the middle target is where the human stands: the failure is listed with what replaced it
    standing, *at_the_edges = rejected
    assert all("leaves" in entry["reason"] for entry in at_the_edges)  # evenly spaced starts too near a segment end
    assert "does not move" in standing["reason"]
    assert standing["replaced_by_us"] == picked[1]["start_us"] != standing["start_us"]

    # poses that stop 0.5 s before the window's end and resume after it are a gap, as for the converter
    first = int(np.flatnonzero(times_us == picked[0]["start_us"])[0])
    window_end_us = picked[0]["start_us"] + 20_500_000
    kept = (times_us < window_end_us - 400_000) | (times_us > window_end_us + 400_000)
    fault = pick_clips.clip_fault(times_us[kept], positions[kept], labels[kept], first, "train_segment", rule)
    assert fault == "a gap in the poses"


def test_an_unbuildable_clip_is_replaced_and_listed_and_the_other_clip_stays():
    rule = {"clip_duration_s": 20.0, "recording_margin_s": 0.5, "handover_s": 2.2, "max_gap_s": 0.25,
            "self_near_m": 15.0, "self_arc_m": 60.0, "min_route_m": 0.1, "min_credible_pace": 0.5,
            "clips_per_segment": {"train_segment": 2}}
    intervals = {"train_segment": [[0.0, 1000.0]]}
    drive = straight_drive()
    (kept, blocked), _ = pick_clips.pick_clips(*drive, intervals, rule)
    reason = "made up: could not be built"

    (first, replacement), rejected = pick_clips.pick_clips(
        *drive, intervals, {**rule, "unbuildable_clips": {blocked["start_us"]: reason}})

    assert first == kept
    for other_us in (kept["start_us"], blocked["start_us"]):
        assert abs(replacement["start_us"] - other_us) >= 20_000_000
    (entry,) = [entry for entry in rejected if entry["reason"] == reason]
    assert entry == {"segment": "train_segment", "target_m": blocked["target_m"], "start_us": blocked["start_us"],
                     "reason": reason, "replaced_by_us": replacement["start_us"]}


def test_a_rerun_skips_finished_steps_and_redoes_a_half_finished_one(tmp_path):
    runs, crash = [], [True]

    def step(name):
        output = tmp_path / name

        def action(log_path):
            runs.append(name)
            assert not output.exists()
            output.mkdir()
            (output / "partial").write_text(name)
            if name == "second" and crash:
                crash.pop()
                raise subprocess.CalledProcessError(1, name)

        return build_scene.Step(name, [output], lambda: None, action=action)

    steps = [step("first"), step("second"), step("third")]
    with pytest.raises(SystemExit, match="second.*logs/second.log"):
        build_scene.run_steps(steps, tmp_path / "build", tmp_path)
    build_scene.run_steps(steps, tmp_path / "build", tmp_path)

    assert runs == ["first", "second", "second", "third"]
    rows = (tmp_path / "build" / "timings.csv").read_text().splitlines()
    assert [row.split(",")[:2] for row in rows[1:]] == [["first", "done"], ["second", "failed"],
                                                         ["second", "done"], ["third", "done"]]


def test_poses_are_fetched_alone_and_only_for_an_allowed_drive(tmp_path, monkeypatch):
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "sim" / "host"))
    import fetch_clip

    recording = SPLITS["drives"]["snow_val"][0]
    keys = [f"boreas-{recording}/applanix/camera_poses.csv", f"boreas-{recording}/calib/P_camera.txt"]
    prefixes, requests = [], []

    def listing(prefix, *bounds):
        prefixes.append(prefix)
        return [(key, len(b"data")) for key in keys if key.startswith(prefix)]

    def get(url):
        requests.append(url)
        return io.BytesIO(b"data")

    monkeypatch.setattr(fetch_clip, "listing", listing)
    monkeypatch.setattr(fetch_clip, "get", get)

    for refused, caller in ((TEST_RECORDING, None), (SPLITS["drives"]["clear_train"][0], EVAL),
                            (SNOW_TRAIN_ONLY, None)):
        with pytest.raises(ValueError, match="may not"):
            build_scene.fetch_poses(refused, tmp_path, caller=caller)
    assert not prefixes and not list(tmp_path.iterdir())

    boreas_root = build_scene.fetch_poses(recording, tmp_path, work_dir=tmp_path / "work")
    assert boreas_root == tmp_path.resolve() / "work" / "boreas_raw"
    assert prefixes == [f"boreas-{recording}/applanix/camera_poses.csv", f"boreas-{recording}/calib/"]
    assert [(boreas_root / key).read_bytes() for key in keys] == [b"data", b"data"]
    build_scene.fetch_poses(recording, tmp_path, work_dir=tmp_path / "work")
    assert len(requests) == len(keys)


def reconstructed_build(root, name, track_flags):
    """A build folder that has got as far as the export of the scene with cars, which holds these tracks."""
    recording = SPLITS["drives"]["snow_val"][0]
    build_dir = root / "builds" / name
    scene = build_dir / "scenes" / "with_cars" / f"{name}_with_cars_{recording}_{START_US}.usdz"
    scene.parent.mkdir(parents=True)
    with zipfile.ZipFile(scene, "w") as archive:
        archive.writestr("sequence_tracks.json", json.dumps({"clip": {"tracks_data": {"tracks_flags": track_flags}}}))
    (build_dir / "clip.json").write_text(json.dumps(
        {"recording": recording, "start_us": START_US, "name": name, "handover_speed_mps": 5.0}))
    (build_dir / "done").mkdir()
    steps = build_scene.Builder(recording, START_US, name, root, root, None,
                                pick_clips.load_configs(REPO_ROOT / "configs"), None).steps()
    for step in steps:
        (build_dir / "done" / f"{step.name}.json").write_text("{}")
        if step.name == "with_cars_export":
            break
    return recording, build_dir


DONOR_PLY = b"the donor car"


def fake_donor(root, monkeypatch, pids=()):
    """A donor file whose hash the config holds, and these processes on the GPU."""
    (root / "donor_car").mkdir(exist_ok=True)
    (root / "donor_car" / "donor.ply").write_bytes(DONOR_PLY)
    load_configs = pick_clips.load_configs

    def with_donor_hash(config_dir):
        configs = load_configs(config_dir)
        configs["closed_loop"]["hazards"]["donor_car"]["sha256"] = hashlib.sha256(DONOR_PLY).hexdigest()
        return configs

    monkeypatch.setattr(pick_clips, "load_configs", with_donor_hash)
    monkeypatch.setattr(build_scene, "compute_pids", lambda: list(pids))


@pytest.mark.parametrize("donor_bytes", [None, b"another car"])
def test_a_missing_or_wrong_donor_car_says_how_to_cut_your_own(tmp_path, monkeypatch, donor_bytes):
    fake_donor(tmp_path, monkeypatch)
    donor = tmp_path / "donor_car" / "donor.ply"
    donor.unlink() if donor_bytes is None else donor.write_bytes(donor_bytes)
    recording, _ = reconstructed_build(tmp_path, "car_clip", ["DYNAMIC|CONTROLLABLE"])
    with pytest.raises(SystemExit, match="--export-donor.*closed_loop.yaml.*frozen_settings.json"):
        build_scene.build_scene(recording, START_US, "car_clip", tmp_path, run_command=lambda *arguments: None)


def test_a_clip_without_cars_still_builds(tmp_path, monkeypatch, capsys):
    fake_donor(tmp_path, monkeypatch)

    def build(name, track_flags):
        recording, build_dir = reconstructed_build(tmp_path, name, track_flags)
        commands = []

        def runner(command, log_path, environment):
            commands.append(command)
            if "compile-asset-edits" in command:
                output = Path(command[command.index("--output") + 1]).relative_to("/tmp")
                with zipfile.ZipFile(tmp_path / "renderer" / "tmp" / output, "w") as archive:
                    archive.writestr("scene", "baked")
            elif "braking_car_4" in Path(command[4]).parent.name:
                log_path.write_text("Traceback\nValueError: unavoidable: too hard to brake\n")
                raise subprocess.CalledProcessError(1, command)
            elif "stopped_car_4" == Path(command[4]).parent.name:
                log_path.write_text("Traceback\nValueError: the car leaves the recorded path, which is 9.0 m long\n")
                raise subprocess.CalledProcessError(1, command)
            else:
                Path(command[4]).parent.mkdir(parents=True)
                with zipfile.ZipFile(command[4], "w") as archive:
                    archive.writestr("scene", "hazard")

        assert build_scene.build_scene(recording, START_US, name, tmp_path, run_command=runner) == build_dir
        skips = {record.parent.name: json.loads(record.read_text())["skipped"]
                 for record in build_dir.glob("scenes/*/hazard.json")}
        return commands, skips, {marker.stem for marker in (build_dir / "done").iterdir()}

    commands, skips, done = build("no_cars_clip", [])
    assert not commands  # nothing to bake the donor into, so nothing is planted
    assert len(skips) == 4 and "donor_baked" in skips and all("no movable car" in reason for reason in skips.values())
    assert {"donor_bake", "stopped_car_slippery_2"} <= done
    assert "skipped: stopped_car_4: no movable car" in capsys.readouterr().out

    commands, skips, done = build("car_clip", ["NONE", "DYNAMIC|CONTROLLABLE"])
    assert sorted(skips) == ["braking_car_4", "stopped_car_4"] and "unavoidable" in skips["braking_car_4"]
    assert "leaves the recorded path" in skips["stopped_car_4"]
    assert "skipped: braking_car_4: ValueError: unavoidable" in capsys.readouterr().out
    assert "stopped_car_slippery_2" in done
    # the slippery road stays at 2 m/s^2: 4 m/s^2 is above the snow grip limit and plant_car.py would refuse it
    (slippery,) = [command for command in commands if "--road-grip" in command]
    assert float(slippery[slippery.index("--level") + 1]) == 2.0
    bake = commands[0]
    # as in the bake that worked: the baked scene keeps the source's file name
    assert Path(bake[bake.index("--output") + 1]).name == Path(bake[bake.index("--artifact-path") + 1]).name


def test_a_changed_donor_car_is_not_baked(tmp_path, monkeypatch):
    fake_donor(tmp_path, monkeypatch)
    (tmp_path / "donor_car" / "donor.ply").write_bytes(b"another car")
    recording, _ = reconstructed_build(tmp_path, "clip", ["DYNAMIC|CONTROLLABLE"])
    commands = []
    with pytest.raises(SystemExit, match="donor_bake.*sha256"):
        build_scene.build_scene(recording, START_US, "clip", tmp_path, run_command=lambda *argv: commands.append(argv))
    assert not commands


def test_a_gpu_step_refuses_a_busy_gpu_or_a_full_disk(tmp_path, monkeypatch):
    fake_donor(tmp_path, monkeypatch, pids=["4242"])
    recording, build_dir = reconstructed_build(tmp_path, "clip", ["DYNAMIC|CONTROLLABLE"])
    commands = []

    def build():
        build_scene.build_scene(recording, START_US, "clip", tmp_path, run_command=lambda *argv: commands.append(argv))

    clock = itertools.count(step=10.0)  # the wait for a just-ended process of ours, without sleeping
    monkeypatch.setattr(build_scene.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(build_scene.time, "sleep", lambda seconds: None)
    with pytest.raises(SystemExit, match="donor_bake.*4242"):
        build()
    lingering = [["4242"]]  # busy on the first look only: the step starts, then fails on the runner that does nothing
    monkeypatch.setattr(build_scene, "compute_pids", lambda: lingering.pop() if lingering else [])
    with pytest.raises(SystemExit, match="step donor_bake failed"):
        build()
    assert len(commands) == 1
    commands.clear()
    monkeypatch.setattr(build_scene, "compute_pids", list)
    monkeypatch.setattr(build_scene.shutil, "disk_usage", lambda path: SimpleNamespace(free=0))
    with pytest.raises(SystemExit, match="donor_bake.*GiB free"):
        build()
    assert not commands and not (build_dir / "done" / "donor_bake.json").exists()


def test_downloads_slow_down_before_a_retry(tmp_path, monkeypatch):
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "sim" / "host"))
    import fetch_clip

    waits, failures = [], []

    def get(url):
        if failures:
            raise urllib.error.HTTPError(url, failures.pop(), "slow down", {}, None)
        return io.BytesIO(b"<ListBucketResult xmlns='s3'><Contents><Key>a</Key><Size>4</Size></Contents>"
                          b"</ListBucketResult>" if "list-type" in url else b"data")

    monkeypatch.setattr(fetch_clip, "get", get)
    monkeypatch.setattr(fetch_clip.time, "sleep", waits.append)

    failures[:] = [429, 429]
    assert list(fetch_clip.listing("a")) == [("a", 4)]
    failures[:] = [429, 429]
    assert fetch_clip.fetch(("a", 4), tmp_path) == 4
    assert waits == [1, 2, 1, 2]
