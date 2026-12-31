"""Independent contract tests for the open-loop path-error / pace-ratio evaluation.

Every expected number is hand-derived from simple geometry, never computed by the code under test. The chain tests run
the real path: scratch repo_root (configs, test labels, checkpoints) -> eval.main -> derived_metrics -> report.
"""
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from boreas_cosmos_diffusion import derived_metrics, metrics, predict_val, report
from boreas_cosmos_diffusion import eval as eval_module

REPO_ROOT = Path(__file__).resolve().parents[1]
NUM_WAYPOINTS = 64
WAYPOINT_STEP_S = 0.1
FULL_TIMES_S = WAYPOINT_STEP_S * np.arange(1, NUM_WAYPOINTS + 1)
PRIMARY_INDICES = np.arange(1, 20, 2)  # 0.2, 0.4 ... 2.0 s
PRIMARY_TIMES_S = FULL_TIMES_S[PRIMARY_INDICES]
MIN_PATH_M = 1.0  # path_min_length_m of the contract
MIN_CREDIBLE_PACE = 0.5  # pace_ratio_min_credible of the contract
MIN_CHORD_M = 0.1  # path_min_chord_m of the contract
TOO_SLOW = "TOO SLOW TO CREDIT"
HUMAN_SPEED_MPS = 8.0
EXACT = 1e-6  # float64 geometry on straight roads
FLOAT32_TOLERANCE = 1e-4  # predictions go through float32 in the chain


# ---------------------------------------------------------------- pure geometry
def straight(speed_mps, times_s=FULL_TIMES_S, left_m=0.0):
    """(1, len(times), 2): constant speed along +forward, shifted left by left_m."""
    forward = speed_mps * times_s
    return np.stack([forward, np.full_like(forward, left_m)], axis=-1)[None]


ARC_RADIUS_M = 30.0  # tight left turn: ~98 degrees in 6.4 s at HUMAN_SPEED_MPS
ARC_CHORD_M = HUMAN_SPEED_MPS * WAYPOINT_STEP_S
ARC_SAGITTA_M = ARC_CHORD_M ** 2 / (8 * ARC_RADIUS_M)  # largest gap between the arc and the polyline chords (~2.7 mm)


def arc(speed_mps, times_s, outward_m=0.0):
    """(1, len(times), 2): left turn of radius ARC_RADIUS_M centred at (0, R); outward_m moves radially away."""
    angle = speed_mps * times_s / ARC_RADIUS_M
    radius = ARC_RADIUS_M + outward_m
    return np.stack([radius * np.sin(angle), ARC_RADIUS_M - radius * np.cos(angle)], axis=-1)[None]


def path_errors(plan, human_path, human_points):
    """Call the function under test with the contract's minimum path length."""
    return metrics.path_frame_errors(plan, human_path, human_points, MIN_PATH_M, MIN_CHORD_M)


@pytest.mark.parametrize("times_s", [PRIMARY_TIMES_S, FULL_TIMES_S], ids=["2s", "6.4s"])
def test_straight_road_slower_is_on_path_and_shift_is_cross_track(times_s):
    """Catches: path error at equal times (ADE again); forward/left swapped."""
    path, human = straight(HUMAN_SPEED_MPS), straight(HUMAN_SPEED_MPS, times_s)
    slower = path_errors(straight(6.0, times_s), path, human)
    assert slower["path_error"][0] == pytest.approx(0.0, abs=EXACT)
    assert slower["plan_progress"][0] == pytest.approx(6.0 * times_s[-1])
    assert slower["human_progress"][0] == pytest.approx(HUMAN_SPEED_MPS * times_s[-1])
    assert metrics.pace_ratio(slower["plan_progress"], slower["human_progress"]) == pytest.approx(0.75)
    shifted = path_errors(straight(HUMAN_SPEED_MPS, times_s, left_m=1.0), path, human)
    assert shifted["path_error"][0] == pytest.approx(1.0, abs=EXACT)
    assert metrics.pace_ratio(shifted["plan_progress"], shifted["human_progress"]) == pytest.approx(1.0)
    behind = path_errors(np.tile([-3.0, 4.0], (1, len(times_s), 1)), path, human)  # before the origin: 3-4-5 triangle
    assert behind["path_error"][0] == pytest.approx(5.0, abs=EXACT)
    assert behind["plan_progress"][0] == pytest.approx(0.0, abs=EXACT)


def test_arc_road_slower_is_on_path_and_radial_shift_is_cross_track():
    """Catches: equal-time error or |left difference| only. Tolerance = the chord sagitta of the 0.1 s polyline."""
    path, human = arc(HUMAN_SPEED_MPS, FULL_TIMES_S), arc(HUMAN_SPEED_MPS, PRIMARY_TIMES_S)
    slower = path_errors(arc(6.0, PRIMARY_TIMES_S), path, human)
    assert 0.0 <= slower["path_error"][0] <= ARC_SAGITTA_M + EXACT
    # chord length is shorter than arc length by ~3e-5 relative, far inside 1e-3
    assert metrics.pace_ratio(slower["plan_progress"], slower["human_progress"]) == pytest.approx(0.75, abs=1e-3)
    for outward_m in (1.0, -1.0):
        shifted = path_errors(arc(HUMAN_SPEED_MPS, PRIMARY_TIMES_S, outward_m), path, human)
        assert shifted["path_error"][0] == pytest.approx(1.0, abs=ARC_SAGITTA_M + EXACT)
        # inner side near a vertex can project up to offset * chord_angle / 2 = 0.013 m along the path
        assert metrics.pace_ratio(shifted["plan_progress"], shifted["human_progress"]) == pytest.approx(1.0, abs=2e-3)


@pytest.mark.parametrize("plan_speed_mps, times_s", [
    (12.0, PRIMARY_TIMES_S),  # beyond the human's 2 s point, still inside the 6.4 s path
    (40.0, PRIMARY_TIMES_S),  # 80 m at 2 s: beyond the 51.2 m path end
    (12.0, FULL_TIMES_S),  # 76.8 m at 6.4 s: beyond the path end
])
def test_faster_plan_on_the_same_road_is_not_off_the_path(plan_speed_mps, times_s):
    """Catches: path clipped at the human's 2 s point or at its end."""
    result = path_errors(straight(plan_speed_mps, times_s), straight(HUMAN_SPEED_MPS),
                         straight(HUMAN_SPEED_MPS, times_s))
    assert result["path_error"][0] == pytest.approx(0.0, abs=EXACT)
    assert result["plan_progress"][0] == pytest.approx(plan_speed_mps * times_s[-1])
    assert metrics.pace_ratio(result["plan_progress"], result["human_progress"]) == pytest.approx(
        plan_speed_mps / HUMAN_SPEED_MPS)


def test_ray_past_the_end_of_a_curved_path_follows_its_final_direction():
    """Catches: extension along the initial direction / +forward, or no extension."""
    path = arc(HUMAN_SPEED_MPS, FULL_TIMES_S)
    final_step = path[0, -1] - path[0, -2]
    final_direction = final_step / np.linalg.norm(final_step)
    beyond = path[0, -1] + np.arange(1, 11)[:, None] * final_direction  # 1..10 m past the end
    result = path_errors(beyond[None], path, arc(HUMAN_SPEED_MPS, PRIMARY_TIMES_S))
    assert result["path_error"][0] == pytest.approx(0.0, abs=EXACT)
    path_length_m = np.linalg.norm(np.diff(np.vstack([[0.0, 0.0], path[0]]), axis=0), axis=1).sum()
    assert result["plan_progress"][0] == pytest.approx(path_length_m + 10.0)


def test_standing_human_is_nan_and_skipped_in_a_ratio_of_sums():
    """Catches: division by zero; standing frames averaged in; mean of per-frame ratios."""
    human_speeds = (1.0 * HUMAN_SPEED_MPS, 2 * HUMAN_SPEED_MPS, 0.0, 0.05)  # last two: 0 m and 0.32 m of path
    path = np.concatenate([straight(speed) for speed in human_speeds])
    human = np.concatenate([straight(speed, PRIMARY_TIMES_S) for speed in human_speeds])
    plan = np.concatenate([straight(speed, PRIMARY_TIMES_S) for speed in (4.0, 20.0, 5.0, 5.0)])
    result = path_errors(plan, path, human)
    for name in ("path_error", "plan_progress", "human_progress"):
        assert result[name].shape == (4,)
        assert np.isnan(result[name]).tolist() == [False, False, True, True], name
    # sums: (8 + 40) / (16 + 32) = 1.0; the mean of the per-frame ratios would be 0.875
    assert metrics.pace_ratio(result["plan_progress"], result["human_progress"]) == pytest.approx(1.0)


JITTER_M = 0.002  # per-axis bound of the standstill pose noise (millimetres)
STOP_TIME_S = 3.0  # the human stands from here to 6.4 s, 24 m down the road
# last human pose relative to the one before it, (along, left) m: the steps that would turn the end ray
LAST_STEPS = {"sideways": (0.0, JITTER_M), "backwards": (-JITTER_M, 0.0), "random": None}


def diagonal(along_m, left_m=0.0):
    """Points on a straight road at 50 degrees, so that "extend along +forward" cannot pass by accident."""
    heading = np.array([np.cos(np.radians(50.0)), np.sin(np.radians(50.0))])
    normal = np.array([-heading[1], heading[0]])
    return np.asarray(along_m)[..., None] * heading + np.asarray(left_m)[..., None] * normal


def stopped_path(seed, last_step, stop_time_s):
    """(1, 64, 2) human future: HUMAN_SPEED_MPS until stop_time_s, then standing, noise on every pose."""
    noise = np.random.default_rng(seed).uniform(-JITTER_M, JITTER_M, size=(NUM_WAYPOINTS, 2))
    path = diagonal(HUMAN_SPEED_MPS * np.minimum(FULL_TIMES_S, stop_time_s)) + noise
    if last_step is not None:
        path[-1] = path[-2] + diagonal(last_step[0], last_step[1])
    return path[None]


@pytest.mark.parametrize("last_step", LAST_STEPS.values(), ids=LAST_STEPS.keys())
def test_stop_jitter_does_not_steer_the_end_ray(last_step):
    """Catches: end ray direction taken from millimetre noise, so driving on past a stop counts as off the path."""
    for seed in range(8):
        path = stopped_path(seed, last_step, STOP_TIME_S)
        for times_s, plan_speed_mps in ((PRIMARY_TIMES_S, 2 * HUMAN_SPEED_MPS), (FULL_TIMES_S, HUMAN_SPEED_MPS)):
            result = path_errors(diagonal(plan_speed_mps * times_s)[None], path, path[:, :len(times_s)])
            # worst case: both ends of the last kept chord (one driven step) off by the noise radius, the angle
            # carried over the longest distance past the stop, plus the noise radius itself
            noise_radius_m = np.sqrt(2) * JITTER_M
            overshoot_m = plan_speed_mps * times_s[-1] - HUMAN_SPEED_MPS * STOP_TIME_S
            chord_m = HUMAN_SPEED_MPS * WAYPOINT_STEP_S
            tolerance_m = noise_radius_m + 2 * noise_radius_m / chord_m * overshoot_m
            assert result["path_error"][0] == pytest.approx(0.0, abs=tolerance_m), (seed, plan_speed_mps)


def test_human_that_only_stands_with_noise_is_not_counted():
    """Catches: noise accumulated into a path length, so a parked human gets a direction and enters the pace."""
    path = np.concatenate([stopped_path(seed, None, 0.0) for seed in range(8)] + [straight(HUMAN_SPEED_MPS)])
    result = path_errors(np.repeat(straight(HUMAN_SPEED_MPS, PRIMARY_TIMES_S), len(path), axis=0), path,
                         path[:, PRIMARY_INDICES])
    for name in ("path_error", "plan_progress", "human_progress"):
        assert np.isnan(result[name]).tolist() == [True] * 8 + [False], name
    assert metrics.pace_ratio(result["plan_progress"], result["human_progress"]) == pytest.approx(1.0)


def test_standing_still_plan_has_zero_path_error_and_zero_pace():
    """Catches: the pace column that exposes a plan that never moves being dropped."""
    result = path_errors(np.zeros((1, len(PRIMARY_TIMES_S), 2)), straight(HUMAN_SPEED_MPS),
                         straight(HUMAN_SPEED_MPS, PRIMARY_TIMES_S))
    assert result["path_error"][0] == pytest.approx(0.0, abs=EXACT)
    assert metrics.pace_ratio(result["plan_progress"], result["human_progress"]) == pytest.approx(0.0, abs=EXACT)


def test_waypoint_metrics_reports_both_horizons_and_counts_path_frames():
    """Catches: 2 s and 6.4 s columns mixed; standing frame counted; NaN leaking into the row."""
    def plan_of(speed_before_2s, speed_after_2s, left_before_2s, left_after_2s):
        early = FULL_TIMES_S <= 2.0 + EXACT
        forward = np.where(early, speed_before_2s * FULL_TIMES_S,
                           speed_before_2s * 2.0 + speed_after_2s * (FULL_TIMES_S - 2.0))
        return np.stack([forward, np.where(early, left_before_2s, left_after_2s)], axis=-1)[None]

    target_full = np.concatenate([straight(8.0), straight(4.0), straight(0.0)])
    prediction_full = np.concatenate([plan_of(6.0, 6.0, 0.0, 0.0), plan_of(6.0, 2.0, 1.0, 3.0),
                                      plan_of(5.0, 5.0, 7.0, 7.0)])
    row = metrics.waypoint_metrics(prediction_full[:, PRIMARY_INDICES], target_full[:, PRIMARY_INDICES],
                                   prediction_full, target_full, 5.0)
    assert row["num_path_frames"] == 2
    assert row["path_error"] == pytest.approx(0.5)  # frames: 0 and 1 m
    assert row["pace_ratio"] == pytest.approx((12.0 + 12.0) / (16.0 + 8.0))
    steps_before_2s = 20
    moving_error = (steps_before_2s * 1.0 + (NUM_WAYPOINTS - steps_before_2s) * 3.0) / NUM_WAYPOINTS
    assert row["path_error_6.4s"] == pytest.approx(moving_error / 2)
    assert row["pace_ratio_6.4s"] == pytest.approx((38.4 + (12.0 + 2.0 * 4.4)) / (51.2 + 25.6))


# ---------------------------------------------------------------- prediction files
def prediction_arrays(left_m, adapter_hash, run_key):
    """One predict_val-style npz: 6 frames, 3 episodes, distinct targets per frame, plan = target shifted left."""
    speeds = np.arange(4.0, 10.0)
    targets = np.zeros((len(speeds), NUM_WAYPOINTS, 3))
    targets[:, :, 0] = speeds[:, None] * FULL_TIMES_S
    predictions = targets.astype(np.float32)
    predictions[:, :, 1] = left_m
    return {"row_indices": np.arange(6), "episode_index": np.array([0, 0, 1, 1, 2, 2]),
            "timestamp_us": 1_600_000_000_000_000 + np.arange(6), "speed_mps": speeds, "predictions": predictions,
            "targets": targets, "checkpoint_step": 5, "run_key": run_key, "adapter_sha256": adapter_hash}


def save_pair(tmp_path, second_changes):
    """Two valid files; second_changes overrides (or, with None, removes) keys of the second one."""
    first = prediction_arrays(0.5, "a" * 64, "snow/one/s1")
    second = {**prediction_arrays(1.5, "b" * 64, "snow/two/s1"), **second_changes}
    paths = {}
    for label, arrays in (("one", first), ("two", second)):
        paths[label] = tmp_path / f"{label}.npz"
        np.savez(paths[label], **{name: value for name, value in arrays.items() if value is not None})
    return paths


def test_load_prediction_sets_returns_each_file_under_its_label(tmp_path):
    """Control for the refusals below, and catches swapped labels."""
    from boreas_cosmos_diffusion import prediction_sets

    loaded = prediction_sets.load_prediction_sets(save_pair(tmp_path, {}))
    assert set(loaded) == {"one", "two"}
    for label, left_m in (("one", 0.5), ("two", 1.5)):
        assert np.all(loaded[label]["predictions"][:, :, 1] == left_m), label


BASE_ARRAYS = prediction_arrays(1.5, "b" * 64, "snow/two/s1")
BAD_SECOND_FILES = {
    "row_indices_shifted": {"row_indices": np.roll(BASE_ARRAYS["row_indices"], 1)},
    "episodes_shifted": {"episode_index": np.roll(BASE_ARRAYS["episode_index"], 1)},
    "timestamps_shifted": {"timestamp_us": np.roll(BASE_ARRAYS["timestamp_us"], 1)},
    "targets_shifted": {"targets": np.roll(BASE_ARRAYS["targets"], 1, axis=0)},
    "same_adapter_hash": {"adapter_sha256": "a" * 64},
    "identical_predictions": {"predictions": prediction_arrays(0.5, "", "")["predictions"]},
    "no_run_key": {"run_key": None},
    "no_adapter_hash": {"adapter_sha256": None},
}


@pytest.mark.parametrize("changes", BAD_SECOND_FILES.values(), ids=BAD_SECOND_FILES.keys())
def test_load_prediction_sets_refuses_misaligned_or_duplicate_files(tmp_path, changes):
    """Catches: rows shifted by one; the same checkpoint loaded under two names."""
    from boreas_cosmos_diffusion import prediction_sets

    with pytest.raises(ValueError):
        prediction_sets.load_prediction_sets(save_pair(tmp_path, changes))


def write_adapter(checkpoint_dir, content: bytes, file_name="adapter.safetensors"):
    """A fake checkpoint holding only its adapter weights file; returns the independent sha256."""
    (checkpoint_dir / "adapter").mkdir(parents=True, exist_ok=True)
    (checkpoint_dir / "adapter" / file_name).write_bytes(content)
    return hashlib.sha256(content).hexdigest()


@pytest.mark.parametrize("file_name", ["adapter.safetensors", "adapter.pt"])
def test_adapter_sha256_hashes_the_weights_file(tmp_path, file_name):
    """Catches: hashing the path or config instead of the weights; a silent hash of nothing."""
    from boreas_cosmos_diffusion import prediction_sets

    expected = write_adapter(tmp_path / "checkpoint-5", b"weights-of-one-model", file_name)
    assert prediction_sets.adapter_sha256(tmp_path / "checkpoint-5") == expected
    with pytest.raises(FileNotFoundError):
        prediction_sets.adapter_sha256(tmp_path / "checkpoint-6")


def test_predict_val_files_carry_identity_and_expose_a_shared_checkpoint(tmp_path):
    """Real path predict_val -> load_prediction_sets. Catches: two run_keys holding the same adapter weights."""
    from boreas_cosmos_diffusion import prediction_sets

    dataset = tmp_path / "trainval"
    dataset.mkdir()
    (dataset / "manifest.jsonl").write_text("\n".join(json.dumps(
        {"run_id": "r", "episode_index": 0, "timestamp_us": row_index, "frame_paths": [], "frame_timestamps_us": [],
         "label_row": row_index}) for row_index in range(2)))
    np.savez(dataset / "labels.npz", ego_history_xyz=np.zeros((2, 20, 3)), ego_history_rot=np.zeros((2, 20, 3, 3)),
             waypoints_xyz=np.zeros((2, NUM_WAYPOINTS, 3)), waypoints_rot=np.zeros((2, NUM_WAYPOINTS, 3, 3)),
             speed_mps=np.ones(2))
    (dataset / "episodes.csv").write_text("episode_index,role,drive_role\n0,val,clear_val\n")
    paths = {}
    for left_m, run_key in ((0.5, "snow/one/s1"), (1.5, "snow/two/s1")):
        run_dir = tmp_path / run_key
        adapter_hash = write_adapter(run_dir / "checkpoint-5", b"identical weights")
        prediction = np.full((2, NUM_WAYPOINTS, 3), left_m, dtype=np.float32)
        paths[run_key] = predict_val.save_val_predictions(run_dir, dataset, "val_a", [0], 5, 0, run_key=run_key,
                                                          predict_fn=lambda *args, result=prediction: result)
        with np.load(paths[run_key]) as saved:
            assert str(saved["run_key"]) == run_key and str(saved["adapter_sha256"]) == adapter_hash
    with pytest.raises(ValueError):
        prediction_sets.load_prediction_sets(paths)


# ---------------------------------------------------------------- full chain: eval -> derived -> report
# The human drives a straight road at ROAD_ANGLE to the forward axis, so forward/left both move and the lateral
# error differs from the cross-track (path) error.
ROAD_ANGLE_RAD = np.radians(50.0)
ROAD_DIRECTION = np.array([np.cos(ROAD_ANGLE_RAD), np.sin(ROAD_ANGLE_RAD)])
ROAD_NORMAL = np.array([-np.sin(ROAD_ANGLE_RAD), np.cos(ROAD_ANGLE_RAD)])

TRAIN, HELDOUT = "test_train_segment", "test_heldout_segment"
CLEAR_RECORDING, SNOW_RECORDING, DV_RECORDING = "2021-09-02-11-42", "2021-02-02-14-07", "2021-01-26-11-22"
# (segment, recording, weather, moving frames per episode, standing-human frames)
CELLS = [(TRAIN, CLEAR_RECORDING, "clear", (2, 1), 0), (HELDOUT, CLEAR_RECORDING, "clear", (2, 2), 0),
         (TRAIN, SNOW_RECORDING, "snow", (3, 2), 1), (HELDOUT, SNOW_RECORDING, "snow", (4, 3), 0),
         (HELDOUT, DV_RECORDING, "snow", (4, 4), 0)]
CELL_KEYS = [(segment, recording) for segment, recording, *_ in CELLS]
SNOW_CELL_KEYS = [(segment, recording) for segment, recording, weather, *_ in CELLS if weather == "snow"]
BASELINE = ("shared/stage1/s1000", "val_clear")
HEADLINE_SIM, HEADLINE_REAL = ("snow/sim-adj/s1000", "val_sim"), ("snow/sim-adj/s1000", "val_real")
# model -> (checkpoint step, sideways offset m at cell 0, pace)
MODELS = {BASELINE: (10, 3.0, 1.0), HEADLINE_SIM: (11, 0.3, 0.60), HEADLINE_REAL: (12, 0.4, 0.62),
          ("snow/sim/s1000", "val_sim"): (13, 1.1, 1.1), ("snow/sim/s1000", "val_real"): (14, 1.2, 1.2),
          ("snow/sim-adj-real5/s1000", "val_real"): (15, 0.6, 0.75),
          ("snow/sim-adj-real10/s1000", "val_real"): (16, 0.7, 0.65)}
BASELINE_CLEAR_OFFSET_M = 0.5


# The sideways offset grows 1 % per episode number, so no bootstrap CI is degenerate (a zero-width CI turns float
# rounding into negative error bars in the report figure); the models' offsets differ, so differences vary too.
EPISODE_JITTER = 0.01


def episode_offset(model, cell_index, episode_number):
    return base_offset(model, cell_index) * (1 + EPISODE_JITTER * episode_number)


def offset_of(model, cell_index):
    """Planted path error of one model on one cell: frame mean over the moving frames."""
    frames_per_episode = CELLS[cell_index][3]
    return sum(frame_total * episode_offset(model, cell_index, episode_number)
               for episode_number, frame_total in enumerate(frames_per_episode)) / sum(frames_per_episode)


def base_offset(model, cell_index):
    """Offset of one model on one cell before the per-episode growth (unique per model and cell)."""
    if model == BASELINE:
        is_clear = CELLS[cell_index][2] == "clear"
        return BASELINE_CLEAR_OFFSET_M + 0.01 * cell_index if is_clear else MODELS[model][1] + 0.05 * cell_index
    return MODELS[model][1] + 0.01 * cell_index


def experiment_of(model):
    return model[0].split("/")[1]


def road_points(distances_m, left_of_road_m=0.0):
    """(len(distances), 2) points on (or beside) the straight road."""
    return np.asarray(distances_m)[:, None] * ROAD_DIRECTION + left_of_road_m * ROAD_NORMAL


def manifest_layout():
    """One entry per manifest row: (cell index, episode id, standing)."""
    layout = []
    for cell_index, (*_, frames_per_episode, standing_count) in enumerate(CELLS):
        for episode_number, frame_count in enumerate(frames_per_episode):
            layout += [(cell_index, 100 * cell_index + episode_number, False)] * frame_count
        layout += [(cell_index, 100 * cell_index, True)] * standing_count
    return layout


def build_repo(repo_root, overrides):
    """Scratch repo_root: configs, fake test set, selections and checkpoints. overrides: model -> (step, pace)."""
    config_dir = repo_root / "configs"
    config_dir.mkdir(parents=True)
    for name in ("experiments.yaml", "data_prep.yaml"):
        (config_dir / name).write_text((REPO_ROOT / "configs" / name).read_text())
    eval_config = yaml.safe_load((REPO_ROOT / "configs/eval.yaml").read_text())
    eval_config.update(bootstrap_resamples=50, path_min_length_m=MIN_PATH_M, pace_ratio_min_credible=MIN_CREDIBLE_PACE,
                       test_models=[list(model) for model in MODELS])
    drives = list(dict.fromkeys(recording for _, recording, *_ in CELLS))
    eval_config["test_drives"] = {drive: {"closed_loop": False} for drive in drives}  # no "models": every test model
    (config_dir / "eval.yaml").write_text(yaml.safe_dump(eval_config))
    (config_dir / "splits.yaml").write_text(yaml.safe_dump({"drives": {"test": drives}}))
    (config_dir / "train.yaml").write_text("output_root: outputs/train\n")

    layout = manifest_layout()
    label_rows = [len(layout) - 1 - row_index for row_index in range(len(layout))]  # label row != manifest row
    waypoints = np.zeros((len(layout), NUM_WAYPOINTS, 3))
    speeds = np.zeros(len(layout))
    manifest = []
    for row_index, (_, episode_id, standing) in enumerate(layout):
        if not standing:
            waypoints[label_rows[row_index], :, :2] = road_points(HUMAN_SPEED_MPS * FULL_TIMES_S)
            speeds[label_rows[row_index]] = HUMAN_SPEED_MPS
        manifest.append({"run_id": "r", "episode_index": episode_id, "timestamp_us": row_index, "frame_paths": [],
                         "frame_timestamps_us": [], "label_row": label_rows[row_index]})
    test_root = repo_root / "data/processed/test"
    test_root.mkdir(parents=True)
    (test_root / "manifest.jsonl").write_text("\n".join(map(json.dumps, manifest)))
    np.savez(test_root / "labels.npz", ego_history_xyz=np.zeros((len(layout), 20, 3)),
             ego_history_rot=np.zeros((len(layout), 20, 3, 3)), waypoints_xyz=waypoints,
             waypoints_rot=np.zeros((len(layout), NUM_WAYPOINTS, 3, 3)), speed_mps=speeds)

    test_sets, episode_lines = {}, ["episode_index,run_id,weather,tags"]
    for cell_index, (segment, recording, weather, frames_per_episode, _) in enumerate(CELLS):
        episode_ids = [100 * cell_index + episode_number for episode_number in range(len(frames_per_episode))]
        test_sets.setdefault(segment, {})[recording] = episode_ids
        episode_lines += [f"{episode_id},{recording},{weather},tag-{recording}" for episode_id in episode_ids]
    (test_root / "episodes.csv").write_text("\n".join(episode_lines) + "\n")
    (repo_root / "outputs").mkdir()
    (repo_root / "outputs/test_sets.json").write_text(json.dumps(test_sets))

    hashes, selections = {}, {}
    for model, (step, _, _) in MODELS.items():
        run_key, selection = model
        step = overrides.get(model, (step, None))[0]
        selections.setdefault(run_key, {})[selection] = {"val_set": selection, "checkpoint_step": step}
        hashes[model] = write_adapter(repo_root / "outputs/train" / run_key / f"checkpoint-{step}",
                                      f"{run_key} step {step}".encode())
    for run_key, selected in selections.items():
        (repo_root / "outputs/train" / run_key / "selected.json").write_text(json.dumps(selected))
    return hashes, selections


def fake_predictor(repo_root, selections, overrides, copy_from=None):
    """predict_fn planting each model's offset and pace. copy_from: run_key -> run_key whose predictions it returns."""
    model_by_checkpoint = {}
    for run_key, selected in selections.items():
        for selection, pick in selected.items():
            model_by_checkpoint.setdefault((run_key, pick["checkpoint_step"]), (run_key, selection))
    layout = manifest_layout()

    def predict(checkpoint_dir, dataset_dir, sample_ids, eval_seed, **kwargs):
        run_key = Path(checkpoint_dir).parent.relative_to(repo_root / "outputs/train").as_posix()
        step = int(Path(checkpoint_dir).name.split("-")[1])
        if copy_from and run_key in copy_from:
            run_key = copy_from[run_key]
            step = next(iter(selections[run_key].values()))["checkpoint_step"]
        model = model_by_checkpoint[(run_key, step)]
        pace = overrides.get(model, (None, MODELS[model][2]))[1]
        prediction = np.zeros((len(sample_ids), NUM_WAYPOINTS, 3), dtype=np.float32)
        for position, row_index in enumerate(sample_ids):
            cell_index, episode_id, _ = layout[row_index]
            prediction[position, :, :2] = road_points(pace * HUMAN_SPEED_MPS * FULL_TIMES_S,
                                                      episode_offset(model, cell_index, episode_id % 100))
        return prediction

    return predict


def run_chain(repo_root, overrides):
    """eval.main -> compute_derived_metrics -> write_report on a scratch repo; returns the written artefacts."""
    hashes, selections = build_repo(repo_root, overrides)
    assert eval_module.main(["--runs", "*"], repo_root=repo_root,
                            predict_fn=fake_predictor(repo_root, selections, overrides)) == 0
    config = yaml.safe_load((repo_root / "configs/eval.yaml").read_text())
    metrics_csv = repo_root / config["metrics_csv"]
    frames_dir = repo_root / config["eval_frames_dir"]
    derived_csv = repo_root / "outputs/derived_metrics.csv"
    derived_metrics.compute_derived_metrics(metrics_csv, frames_dir, config).to_csv(derived_csv, index=False)
    expected_runs = report.expected_runs_from_experiments(repo_root / "configs/experiments.yaml")
    text = report.write_report(metrics_csv, derived_csv, config, repo_root / "outputs/report", expected_runs).read_text()
    with open(metrics_csv, newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    return {"rows": rows, "derived": pd.read_csv(derived_csv), "report": text, "frames_dir": frames_dir, "hashes": hashes}


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """Every model credible (pace >= 0.6)."""
    return run_chain(tmp_path_factory.mktemp("credible"), {})


@pytest.fixture(scope="module")
def slow_chain(tmp_path_factory):
    """Same, but the headline model stands still on both picks (tiny path error, pace 0)."""
    return run_chain(tmp_path_factory.mktemp("slow"), {HEADLINE_SIM: (11, 0.0), HEADLINE_REAL: (12, 0.0)})


def policy_rows(result):
    """metrics.csv policy rows keyed by (model, cell)."""
    return {((row["run_key"], row["selection"]), (row["test_segment"], row["test_run"])): row
            for row in result["rows"] if row["model"] == "policy"}


def frame_count(cell_index):
    return sum(CELLS[cell_index][3]) + CELLS[cell_index][4]


def expected_lateral(model, cell_index):
    """|left difference| mean over frames and primary steps, from the road geometry."""
    *_, frames_per_episode, standing_count = CELLS[cell_index]
    along_left = HUMAN_SPEED_MPS * PRIMARY_TIMES_S * ROAD_DIRECTION[1]
    pace = MODELS[model][2]
    total = 0.0
    for episode_number, frame_total in enumerate(frames_per_episode):
        offset_left = episode_offset(model, cell_index, episode_number) * ROAD_NORMAL[1]
        total += frame_total * np.abs((pace - 1.0) * along_left + offset_left).mean()
    # standing frames sit in episode 0 and their human target is all zeros
    offset_left = episode_offset(model, cell_index, 0) * ROAD_NORMAL[1]
    total += standing_count * np.abs(pace * along_left + offset_left).mean()
    return total / frame_count(cell_index)


def test_chain_metrics_have_one_row_per_model_and_cell_with_its_own_numbers(chain):
    """Catches: labels swapped between models; a recording missing or doubled; the split recording pooled with other snow rows."""
    assert len([row for row in chain["rows"] if row["model"] == "policy"]) == len(MODELS) * len(CELLS)
    rows = policy_rows(chain)
    assert set(rows) == {(model, cell) for model in MODELS for cell in CELL_KEYS}
    for model, (_, _, pace) in MODELS.items():
        for cell_index, cell in enumerate(CELL_KEYS):
            row, offset = rows[(model, cell)], offset_of(model, cell_index)
            assert int(row["num_frames"]) == frame_count(cell_index)
            # harness check on an existing column: the fakes really produced this model's geometry
            assert float(row["ADE_lateral"]) == pytest.approx(expected_lateral(model, cell_index), abs=FLOAT32_TOLERANCE)
            for column, expected in (("path_error", offset), ("path_error_6.4s", offset), ("pace_ratio", pace),
                                     ("pace_ratio_6.4s", pace)):
                assert float(row[column]) == pytest.approx(expected, abs=FLOAT32_TOLERANCE), (model, cell, column)
            assert int(row["num_path_frames"]) == sum(CELLS[cell_index][3]), (model, cell)
            assert row["adapter_sha256"] == chain["hashes"][model], (model, cell)


def test_chain_constant_velocity_rows_have_path_columns_and_no_adapter(chain):
    """CV drives straight ahead on the diagonal road: cross-track = distance * sin(angle), pace = cos(angle)."""
    rows = [row for row in chain["rows"] if row["model"] == "constant_velocity"]
    assert sorted((row["test_segment"], row["test_run"]) for row in rows) == sorted(CELL_KEYS)
    for row in rows:
        assert row["adapter_sha256"] == ""
        assert float(row["path_error"]) == pytest.approx(
            HUMAN_SPEED_MPS * PRIMARY_TIMES_S.mean() * np.sin(ROAD_ANGLE_RAD), abs=FLOAT32_TOLERANCE)
        assert float(row["pace_ratio"]) == pytest.approx(np.cos(ROAD_ANGLE_RAD), abs=FLOAT32_TOLERANCE)


def test_chain_frame_files_hold_aligned_path_arrays(chain):
    """Catches: per-frame arrays misaligned with their cell; standing frames not NaN."""
    model = ("snow/sim-adj-real5/s1000", "val_real")
    with np.load(chain["frames_dir"] / "snow_sim-adj-real5_s1000__val_real.npz") as frames:
        total = sum(frame_count(cell_index) for cell_index in range(len(CELLS)))
        assert frames["predictions"].shape == (total, NUM_WAYPOINTS, 2)
        for cell_index, (segment, recording) in enumerate(CELL_KEYS):
            keep = (frames["test_segment"] == segment) & (frames["test_run"] == recording)
            errors = frames["error_path"][keep]
            assert np.isnan(errors).sum() == CELLS[cell_index][4]
            episode_numbers = frames["episode_index"][keep] % 100
            expected = np.array([episode_offset(model, cell_index, number) for number in episode_numbers])
            assert errors[~np.isnan(errors)] == pytest.approx(expected[~np.isnan(errors)], abs=FLOAT32_TOLERANCE)
            standing = np.isnan(errors)
            assert np.isnan(frames["plan_progress"][keep][standing]).all()
            human_progress = frames["human_progress"][keep][~standing]
            assert human_progress == pytest.approx(HUMAN_SPEED_MPS * PRIMARY_TIMES_S[-1], abs=FLOAT32_TOLERANCE)
            first_distance = [MODELS[model][2] * HUMAN_SPEED_MPS * WAYPOINT_STEP_S]
            first_points = np.concatenate([road_points(first_distance, offset) for offset in expected])
            assert frames["predictions"][keep][:, 0] == pytest.approx(first_points, abs=FLOAT32_TOLERANCE)


def derived_values(result, metric):
    """{(variant, test_segment): row} for one path-axis metric, refusing doubled rows."""
    table = result["derived"]
    selected = table[(table.metric == metric) & (table.error_axis == "path")]
    keys = list(zip(selected.variant, selected.test_segment))
    assert len(keys) == len(set(keys)), f"doubled {metric} rows"
    return dict(zip(keys, selected.itertuples(index=False)))


def variant_of(model, recording):
    return f"{experiment_of(model)}/{model[1]}/{recording}"


def test_chain_derived_path_axis_rows_belong_to_the_right_model_and_cell(chain):
    """Catches: labels swapped in the formulas; a snow cell missing, doubled or pooled."""
    gains = derived_values(chain, "snow_gain")
    others = [model for model in MODELS if model != BASELINE]
    expected_keys = {(variant_of(model, recording), segment) for model in others for segment, recording in SNOW_CELL_KEYS}
    assert set(gains) == expected_keys
    for model in others:
        for segment, recording in SNOW_CELL_KEYS:
            snow_index = CELL_KEYS.index((segment, recording))
            baseline_snow = offset_of(BASELINE, snow_index)
            gain = baseline_snow - offset_of(model, snow_index)
            key = (variant_of(model, recording), segment)
            assert gains[key].value == pytest.approx(gain, abs=FLOAT32_TOLERANCE), key


def test_chain_derived_pace_ratio_rows_carry_each_models_pace(chain):
    """Catches: pace dropped from the derived table or attributed to another model; standing frame not skipped."""
    paces = derived_values(chain, "pace_ratio")
    for model, (_, _, pace) in MODELS.items():
        for segment, recording in SNOW_CELL_KEYS:
            row = paces[(variant_of(model, recording), segment)]
            assert (row.value, row.ci_low, row.ci_high) == pytest.approx((pace,) * 3, abs=FLOAT32_TOLERANCE), (model, segment)


def markdown_tables(text):
    """[(header cells, [row cells])] for every markdown table in the report."""
    tables, block = [], []
    for line in [*text.splitlines(), ""]:
        if line.startswith("|"):
            block.append([cell.strip() for cell in line.strip().strip("|").split("|")])
        elif block:
            tables.append((block[0], block[2:]))
            block = []
    return tables


def column_name(header_cell):
    return header_cell.lower().replace("_", " ")


def path_error_tables(text):
    """(path error column, pace ratio column, row cells) of every row of the 2 s path_error table(s)."""
    for header, rows in markdown_tables(text):
        names = [column_name(cell) for cell in header]
        for error_column, name in enumerate(names):
            if "path error" not in name or "pace" in name:
                continue
            neighbours = [column for column in (error_column - 1, error_column + 1)
                          if 0 <= column < len(names) and "pace ratio" in names[column]]
            assert neighbours, f"path_error without pace_ratio beside it: {header}"
            if "6.4" in name or "ci" in name.split():
                continue
            for row in rows:
                yield row[error_column], row[neighbours[-1]], " | ".join(row)


def path_error_table_rows(text):
    """{(model, cell): (path error cell, pace ratio cell, whole row)}, constant-velocity rows excluded."""
    found = {}
    for error_cell, pace_cell, joined in path_error_tables(text):
        if "constant" in joined.lower():
            continue
        for model in MODELS:
            for segment, recording in CELL_KEYS:
                if all(part in joined for part in (model[0], model[1], segment, recording)):
                    assert (model, (segment, recording)) not in found, f"doubled report row: {joined}"
                    found[(model, (segment, recording))] = (error_cell, pace_cell, joined)
    return found


def leading_number(cell):
    return float(cell.split()[0])


def test_chain_report_table_shows_each_models_own_path_error_and_pace(chain):
    """Catches: report rows swapped, missing or doubled; pace column dropped."""
    found = path_error_table_rows(chain["report"])
    assert set(found) == {(model, cell) for model in MODELS for cell in CELL_KEYS}
    for (model, cell), (error_cell, pace_cell, joined) in found.items():
        # abs 5e-3: at least two printed decimals
        assert leading_number(error_cell) == pytest.approx(offset_of(model, CELL_KEYS.index(cell)), abs=5.1e-3), joined
        assert leading_number(pace_cell) == pytest.approx(MODELS[model][2], abs=5.1e-3), joined
        assert TOO_SLOW not in joined


def test_chain_report_table_shows_constant_velocity_in_every_cell(chain):
    """Catches: the baseline reference missing from the per-cell table, or showing a model's numbers."""
    expected_error_m = HUMAN_SPEED_MPS * PRIMARY_TIMES_S.mean() * np.sin(ROAD_ANGLE_RAD)
    cells_found = set()
    for error_cell, pace_cell, joined in path_error_tables(chain["report"]):
        if "constant" not in joined.lower():
            continue
        cells = [(segment, recording) for segment, recording in CELL_KEYS if segment in joined and recording in joined]
        assert len(cells) == 1, joined
        cells_found.add(cells[0])
        assert leading_number(error_cell) == pytest.approx(expected_error_m, abs=5.1e-3), joined
        assert leading_number(pace_cell) == pytest.approx(np.cos(ROAD_ANGLE_RAD), abs=5.1e-3), joined
    assert cells_found == set(CELL_KEYS)


def verdict_lines(text):
    return [line for line in text.splitlines() if line.startswith("Verdict (")]


def test_report_verdict_uses_the_path_axis_not_lateral(chain):
    """The headline is better than the baseline in path error but worse in lateral error (it is slower)."""
    rows = policy_rows(chain)
    held_out_snow = (HELDOUT, SNOW_RECORDING)  # no standing frames here, so lateral is clean; one worse cell falsifies
    for headline in (HEADLINE_SIM, HEADLINE_REAL):  # precondition: the two axes disagree
        assert float(rows[(headline, held_out_snow)]["ADE_lateral"]) > float(rows[(BASELINE, held_out_snow)]["ADE_lateral"])
    lines = verdict_lines(chain["report"])
    assert len(lines) == 2
    for line in lines:
        assert "): NOT FALSIFIED" in line, line


def test_report_verdict_with_a_nan_ci_is_not_evaluable(chain, tmp_path):
    """Catches: NaN > 0 being False read as "no improvement", i.e. FALSIFIED from a missing interval."""
    derived = chain["derived"].copy()
    broken = ((derived["metric"] == "snow_gain") & (derived["error_axis"] == "path")
              & (derived["test_segment"] == HELDOUT)
              & (derived["variant"] == variant_of(HEADLINE_REAL, SNOW_RECORDING)))
    assert broken.sum() == 1
    derived.loc[broken, "ci_low"] = np.nan
    derived.to_csv(tmp_path / "derived.csv", index=False)
    repo_root = chain["frames_dir"].parents[1]
    config = yaml.safe_load((repo_root / "configs/eval.yaml").read_text())
    expected_runs = report.expected_runs_from_experiments(repo_root / "configs/experiments.yaml")
    report_path = report.write_report(repo_root / config["metrics_csv"], tmp_path / "derived.csv", config,
                                      tmp_path / "report", expected_runs)
    lines = verdict_lines(report_path.read_text())
    real_line, = [line for line in lines if "val_real" in line]
    sim_line, = [line for line in lines if "val_sim" in line]
    assert "): cannot be evaluated" in real_line and "FALSIFIED" not in real_line, real_line
    assert "): NOT FALSIFIED" in sim_line, sim_line


def test_standing_still_headline_is_marked_too_slow_and_never_an_improvement(slow_chain):
    """Catches: pace column dropped, so a car that never moves wins on path error."""
    rows = policy_rows(slow_chain)
    for cell in SNOW_CELL_KEYS:  # precondition: it "wins" on path error with pace 0
        row = rows[(HEADLINE_REAL, cell)]
        assert float(row["pace_ratio"]) == pytest.approx(0.0, abs=FLOAT32_TOLERANCE)
        assert float(row["path_error"]) < float(rows[(BASELINE, cell)]["path_error"])
    found = path_error_table_rows(slow_chain["report"])
    assert set(found) == {(model, cell) for model in MODELS for cell in CELL_KEYS}
    for (model, _), (_, _, joined) in found.items():
        assert (TOO_SLOW in joined) == (model in (HEADLINE_SIM, HEADLINE_REAL)), joined
    lines = verdict_lines(slow_chain["report"])
    assert len(lines) == 2
    for line in lines:
        assert "NOT FALSIFIED" not in line and "beats baseline" not in line, line


# ---------------------------------------------------------------- eval.main refusals
def assert_eval_refuses_and_writes_nothing(repo_root, predict_fn):
    with pytest.raises(ValueError):
        eval_module.main(["--runs", "*"], repo_root=repo_root, predict_fn=predict_fn)
    assert not (repo_root / "outputs/metrics.csv").exists()
    assert not list((repo_root / "outputs").glob("eval_frames/*.npz"))


def test_eval_refuses_two_run_keys_with_the_same_adapter(tmp_path):
    """Catches: two models silently trained on identical data / one checkpoint under two names."""
    _, selections = build_repo(tmp_path, {})
    for run_key in ("snow/sim/s1000", "snow/sim-adj-real5/s1000"):
        step = selections[run_key]["val_real"]["checkpoint_step"]
        write_adapter(tmp_path / "outputs/train" / run_key / f"checkpoint-{step}", b"the very same weights")
    assert_eval_refuses_and_writes_nothing(tmp_path, fake_predictor(tmp_path, selections, {}))


def test_eval_refuses_two_run_keys_with_identical_predictions(tmp_path):
    """Adapter files differ, the predictions do not."""
    _, selections = build_repo(tmp_path, {})
    predict = fake_predictor(tmp_path, selections, {},
                             copy_from={"snow/sim-adj-real10/s1000": "snow/sim-adj-real5/s1000"})
    assert_eval_refuses_and_writes_nothing(tmp_path, predict)


def test_eval_allows_the_two_picks_of_one_run_to_share_a_checkpoint(tmp_path):
    """Both sim-adj selections at one step: same adapter, same predictions, still two rows per cell."""
    overrides = {HEADLINE_REAL: (MODELS[HEADLINE_SIM][0], MODELS[HEADLINE_SIM][2])}
    hashes, selections = build_repo(tmp_path, overrides)
    assert eval_module.main(["--runs", "*"], repo_root=tmp_path,
                            predict_fn=fake_predictor(tmp_path, selections, overrides)) == 0
    with open(tmp_path / "outputs/metrics.csv", newline="") as csv_file:
        rows = [row for row in csv.DictReader(csv_file) if row["run_key"] == HEADLINE_SIM[0]]
    assert len(rows) == 2 * len(CELLS)
    assert {row["adapter_sha256"] for row in rows} == {hashes[HEADLINE_SIM]}


RUN_A, RUN_B = "snow/sim-adj-real5/s1000", "snow/sim-adj-real10/s1000"


def evaluate(repo_root, run_key, selections, copy_from=None, extra_args=()):
    """One eval.main call restricted to one run."""
    return eval_module.main(["--runs", run_key, *extra_args], repo_root=repo_root,
                            predict_fn=fake_predictor(repo_root, selections, {}, copy_from=copy_from))


def written_outputs(repo_root):
    """{path: bytes} of metrics.csv and everything in the eval_frames folder."""
    outputs_dir = repo_root / "outputs"
    paths = [outputs_dir / "metrics.csv", *(outputs_dir / "eval_frames").rglob("*")]
    return {str(path): path.read_bytes() for path in paths if path.is_file()}


def test_eval_refuses_predictions_identical_to_an_earlier_calls(tmp_path):
    """Catches: the duplicate check only comparing runs of one call."""
    hashes, selections = build_repo(tmp_path, {})
    assert hashes[(RUN_A, "val_real")] != hashes[(RUN_B, "val_real")]  # precondition: the adapter files differ
    assert evaluate(tmp_path, RUN_A, selections) == 0
    before = written_outputs(tmp_path)
    with pytest.raises(ValueError, match="identical"):
        evaluate(tmp_path, RUN_B, selections, copy_from={RUN_B: RUN_A})
    assert written_outputs(tmp_path) == before


def test_eval_accepts_a_second_call_with_different_predictions(tmp_path):
    """Counterpart: an incremental evaluation of another model goes through."""
    _, selections = build_repo(tmp_path, {})
    assert evaluate(tmp_path, RUN_A, selections) == 0
    assert evaluate(tmp_path, RUN_B, selections) == 0
    with open(tmp_path / "outputs/metrics.csv", newline="") as csv_file:
        assert {RUN_A, RUN_B} <= {row["run_key"] for row in csv.DictReader(csv_file)}


@pytest.mark.parametrize("run_key", [RUN_A, HEADLINE_SIM[0]], ids=["one_pick", "two_identical_picks"])
def test_eval_accepts_a_rerun_with_unchanged_predictions(tmp_path, run_key):
    """Counterpart: a run is never a duplicate of its own earlier results, nor one of its picks of the other."""
    overrides = {HEADLINE_REAL: (MODELS[HEADLINE_SIM][0], MODELS[HEADLINE_SIM][2])}
    _, selections = build_repo(tmp_path, overrides)

    def call(*extra_args):
        return eval_module.main(["--runs", run_key, *extra_args], repo_root=tmp_path,
                                predict_fn=fake_predictor(tmp_path, selections, overrides))

    assert call() == 0
    assert call("--rerun") == 0


def test_eval_lock_refuses_before_opening_any_test_file(tmp_path):
    """Regression guard (passes before the change): test paths are absent, so reading them first would raise otherwise."""
    build_repo(tmp_path, {})
    (tmp_path / "outputs/test_sets.json").unlink()
    (tmp_path / "data/processed/test").rename(tmp_path / "moved_away")
    last_run = list(dict.fromkeys(run_key for run_key, _ in MODELS))[-1]
    (tmp_path / "outputs/train" / last_run / "selected.json").unlink()

    def never_predict(*args, **kwargs):
        raise AssertionError("predicted while a run had no selection")

    with pytest.raises(ValueError, match="no selection"):
        eval_module.main(["--runs", "*"], repo_root=tmp_path, predict_fn=never_predict)


# ---------------------------------------------------------------- scripts/score_val_predictions.py
def test_score_script_writes_one_row_per_label_plus_constant_velocity(tmp_path):
    """Catches: rows swapped between labels; pace column dropped or not beside path_error."""
    paths = save_pair(tmp_path, {})
    output_csv = tmp_path / "scores.csv"
    done = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/score_val_predictions.py"), "--predictions",
         f"one={paths['one']}", f"two={paths['two']}", "--output-csv", str(output_csv), "--banner", "val only"],
        cwd=REPO_ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    with open(output_csv, newline="") as csv_file:
        rows = {row["label"]: row for row in csv.DictReader(csv_file)}
    assert set(rows) == {"one", "two", "constant_velocity"}
    # targets run straight ahead, plans are shifted 0.5 / 1.5 m left, constant velocity reproduces the human
    for label, path_error in (("one", 0.5), ("two", 1.5), ("constant_velocity", 0.0)):
        row = rows[label]
        assert float(row["path_error"]) == pytest.approx(path_error, abs=FLOAT32_TOLERANCE), label
        assert float(row["pace_ratio"]) == pytest.approx(1.0, abs=FLOAT32_TOLERANCE), label
        assert float(row["path_error_ci_low"]) == pytest.approx(path_error, abs=FLOAT32_TOLERANCE)
        assert float(row["path_error_ci_high"]) == pytest.approx(path_error, abs=FLOAT32_TOLERANCE)
        assert float(row["pace_ratio_ci_low"]) == pytest.approx(1.0, abs=FLOAT32_TOLERANCE)
        assert float(row["pace_ratio_ci_high"]) == pytest.approx(1.0, abs=FLOAT32_TOLERANCE)
        assert row["banner"] == "val only" and int(row["num_frames"]) == 6 and int(row["num_episodes"]) == 3
    assert rows["two"]["run_key"] == "snow/two/s1" and rows["two"]["adapter_sha256"] == "b" * 64
    header = next(line for line in done.stdout.splitlines() if line.startswith("|") and "path_error" in line)
    columns = [cell.strip() for cell in header.strip("|").split("|")]
    assert abs(columns.index("path_error") - columns.index("pace_ratio")) == 1
