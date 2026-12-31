"""Acceptance tests for waypoints.py: signs, float64 precision, grid-snapped gaps."""

import numpy as np
import pytest

from boreas_cosmos_diffusion.waypoints import (ego_history, future_trajectory, future_waypoints, input_frame_indices,
                                               relative_poses, rotation_only_camera_to_ego, select_frames_by_rate,
                                               yaw_rates)

SOURCE_PERIOD_US = 100_000
SPEED_MPS = 10.0
TURN_RATE_RADPS = 0.3
ENU_OFFSET_M = 6e5
NUM_FUTURE = 10


def _camera_pose(forward_xy: np.ndarray, heading_rad: float, offset_m: float = 0.0) -> np.ndarray:
    """T_enu_camera for a level car: camera z = heading direction (east=cos, north=sin), x right, y down."""
    heading = np.array([np.cos(heading_rad), np.sin(heading_rad), 0.0])
    down = np.array([0.0, 0.0, -1.0])
    right = np.cross(down, heading)  # x = y × z
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2] = right, down, heading
    pose[:2, 3] = forward_xy + offset_m
    return pose


def _track(turn_rate: float, speed: float, num_frames: int, offset_m: float = 0.0):
    """Constant-speed, constant-yaw-rate (left positive) track at the 10 Hz source rate."""
    poses, heading, position = [], 0.0, np.zeros(2)
    dt = SOURCE_PERIOD_US * 1e-6
    for _ in range(num_frames):
        poses.append(_camera_pose(position, heading, offset_m))
        position = position + speed * dt * np.array([np.cos(heading), np.sin(heading)])
        heading += turn_rate * dt
    return np.stack(poses), np.arange(num_frames, dtype=np.int64) * SOURCE_PERIOD_US


def test_straight_left_and_stopped_signs():
    straight, ts = _track(0.0, SPEED_MPS, 30)
    left, _ = _track(TURN_RATE_RADPS, SPEED_MPS, 30)
    stopped, _ = _track(0.0, 0.0, 30)
    wp_straight = future_waypoints(straight, 0, NUM_FUTURE)
    assert wp_straight.dtype == np.float32 and wp_straight.shape == (NUM_FUTURE, 2)
    assert np.allclose(wp_straight[:, 0], SPEED_MPS * SOURCE_PERIOD_US * 1e-6 * np.arange(1, NUM_FUTURE + 1), atol=1e-4)
    assert np.allclose(wp_straight[:, 1], 0.0, atol=1e-4)
    left_wp = future_waypoints(left, 0, NUM_FUTURE)  # first step is straight by construction of _track
    assert (left_wp[1:, 1] > 0).all()  # left turn -> positive left
    assert np.allclose(future_waypoints(stopped, 0, NUM_FUTURE), 0.0, atol=1e-6)
    kept = np.arange(1, 20)
    assert np.allclose(yaw_rates(left, ts, kept), TURN_RATE_RADPS, atol=1e-4)  # left positive
    assert np.allclose(yaw_rates(straight, ts, kept), 0.0, atol=1e-5)
    assert yaw_rates(left, ts, kept).dtype == np.float32
    assert yaw_rates(left, ts, np.array([0]))[0] == 0.0  # first source frame has no predecessor


def test_large_enu_offset_keeps_millimetre_precision():
    near, _ = _track(TURN_RATE_RADPS, SPEED_MPS, 30)
    far, _ = _track(TURN_RATE_RADPS, SPEED_MPS, 30, offset_m=ENU_OFFSET_M)
    assert np.abs(future_waypoints(far, 0, NUM_FUTURE) - future_waypoints(near, 0, NUM_FUTURE)).max() < 1e-3


def test_jittery_10hz_selection_gaps_within_one_and_a_half_periods():
    rng = np.random.default_rng(0)
    nominal = np.arange(200, dtype=np.int64) * SOURCE_PERIOD_US
    jitter = rng.integers(-20_000, 20_001, size=nominal.size)
    timestamps = np.sort(nominal + jitter + 1_600_000_000_000_000)
    target_hz = 5.0
    kept, _ = select_frames_by_rate(timestamps, target_hz)
    gaps = np.diff(timestamps[kept]) / (1e6 / target_hz)
    assert gaps.max() <= 1.5 and gaps.min() >= 0.5 and len(np.unique(kept)) == len(kept)


def test_dropout_keeps_no_frame_beyond_half_a_source_period_of_its_grid_point():
    timestamps = np.arange(100, dtype=np.int64) * SOURCE_PERIOD_US
    timestamps = np.delete(timestamps, np.arange(40, 60))  # 2 s dropout starting exactly on grid point 4.0 s
    target_hz = 5.0
    kept, grid_indices = select_frames_by_rate(timestamps, target_hz)
    offsets_us = timestamps[kept] - grid_indices * (1e6 / target_hz)
    assert np.abs(offsets_us).max() <= SOURCE_PERIOD_US / 2
    assert 20 not in grid_indices  # the 4.0 s grid point had only a frame 100 ms away: dropped, not kept off-grid


# --- v4: ego-frame trajectories and history (float64 relative poses, interpolated, cast last) ---
NUM_HISTORY = 20
STEP_S = 0.1
QUERY_INDEX = 40  # 4 s into a 120-frame track: 1.9 s of past and 6.4 s of future both exist
INPUT_OFFSETS_S = [-2.0, -1.0, -0.5, -0.1, 0.0]
EGO_TRACK_FRAMES = 120


def _camera_to_ego_with_lever_arm(lever_arm_m) -> np.ndarray:
    """Default rotation-only camera->ego with a translation (lever arm, metres) added."""
    transform = rotation_only_camera_to_ego()
    transform[:3, 3] = lever_arm_m
    return transform


def _trajectories(poses, timestamps, camera_to_ego=None):
    """(future_xyz, future_rot, history_xyz, history_rot) at QUERY_INDEX (default camera->ego rotation)."""
    camera_to_ego = rotation_only_camera_to_ego() if camera_to_ego is None else camera_to_ego
    query_us = int(timestamps[QUERY_INDEX])
    future = future_trajectory(poses, timestamps, query_us, 64, STEP_S, camera_to_ego)
    history = ego_history(poses, timestamps, query_us, NUM_HISTORY, STEP_S, camera_to_ego)
    return future + history


@pytest.mark.parametrize("lever_arm_m", [(0.0, 0.0, 0.0), (1.5, -0.4, 0.7)])
def test_ego_frame_axes_signs_and_mid_frame_interpolation(lever_arm_m):
    camera_to_ego = _camera_to_ego_with_lever_arm(lever_arm_m)
    straight, ts = _track(0.0, SPEED_MPS, EGO_TRACK_FRAMES)
    left, _ = _track(TURN_RATE_RADPS, SPEED_MPS, EGO_TRACK_FRAMES)
    stopped, _ = _track(0.0, 0.0, EGO_TRACK_FRAMES)
    future_xyz, future_rot, history_xyz, _ = _trajectories(straight, ts, camera_to_ego)
    horizon_s = STEP_S * np.arange(1, 65)
    assert future_xyz.dtype == np.float32 and future_xyz.shape == (64, 3) and future_rot.shape == (64, 3, 3)
    assert np.allclose(future_xyz[:, 0], SPEED_MPS * horizon_s, atol=1e-4)  # X forward
    assert np.allclose(future_xyz[:, 1:], 0.0, atol=1e-4)
    assert np.allclose(history_xyz[:, 0], -SPEED_MPS * STEP_S * np.arange(NUM_HISTORY - 1, -1, -1), atol=1e-4)
    left_xyz, left_rot, _, _ = _trajectories(left, ts, camera_to_ego)
    assert (left_xyz[1:, 1] > 0).all()  # left turn -> +Y (left)
    yaw_rad = np.arctan2(left_rot[:, 1, 0], left_rot[:, 0, 0])  # ego yaw about Z (up), left positive
    assert np.allclose(yaw_rad, TURN_RATE_RADPS * horizon_s, atol=1e-4)
    assert np.allclose(_trajectories(stopped, ts, camera_to_ego)[0], 0.0, atol=1e-6)
    # Offsets between source frames (0.35 s and -0.05 s) are interpolated, not snapped.
    mid = relative_poses(straight, ts, int(ts[QUERY_INDEX]), [0.35, -0.05], camera_to_ego)
    assert np.allclose(mid[:, 0, 3], [SPEED_MPS * 0.35, -SPEED_MPS * 0.05], atol=1e-6)


def test_enu_offset_keeps_millimetre_precision():
    near, ts = _track(TURN_RATE_RADPS, SPEED_MPS, EGO_TRACK_FRAMES)
    far, _ = _track(TURN_RATE_RADPS, SPEED_MPS, EGO_TRACK_FRAMES, offset_m=ENU_OFFSET_M)
    for near_array, far_array in zip(_trajectories(near, ts), _trajectories(far, ts)):
        assert np.abs(near_array - far_array).max() < 1e-3


def test_history_is_past_only_and_input_frames_never_after_query():
    poses, ts = _track(TURN_RATE_RADPS, SPEED_MPS, EGO_TRACK_FRAMES)
    camera_to_ego = rotation_only_camera_to_ego()
    poisoned = poses.copy()
    poisoned[QUERY_INDEX + 1 :] = np.nan  # any read of a future pose would turn the output into NaN
    history_xyz, history_rot = ego_history(poisoned, ts, int(ts[QUERY_INDEX]), NUM_HISTORY, STEP_S, camera_to_ego)
    assert np.isfinite(history_xyz).all() and np.isfinite(history_rot).all()
    assert (history_xyz[-1] == 0).all() and (history_rot[-1] == np.eye(3)).all()  # last row exactly identity
    with pytest.raises(ValueError):  # only future poses would bracket the earliest history time
        ego_history(poses, ts, int(ts[5]), NUM_HISTORY, STEP_S, camera_to_ego)
    jittery = np.sort(ts + np.random.default_rng(0).integers(-20_000, 20_001, size=ts.size))
    indices = input_frame_indices(jittery, QUERY_INDEX, INPUT_OFFSETS_S)
    assert indices.dtype == np.int64 and indices.shape == (5,) and indices.max() == QUERY_INDEX
    assert (jittery[indices] <= jittery[QUERY_INDEX] + np.rint(np.array(INPUT_OFFSETS_S) * 1e6)).all()
    with pytest.raises(ValueError):
        input_frame_indices(jittery, 3, INPUT_OFFSETS_S)  # -2 s before frame 3 has no earlier frame
