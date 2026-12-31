"""Acceptance tests for the axis gate: it passes on correct axes and fails on swapped or negated axes."""

import numpy as np
import pytest

from boreas_cosmos_diffusion.visual_check import axis_gate, max_future_speed

TARGET_HZ = 5.0
THRESHOLDS = {"straight_max_lateral_m": 0.5, "forward_step_rel_tolerance": 0.2,
              "stopped_max_speed_mps": 0.5, "forward_check_min_speed_mps": 3.0, "left_turn_min_yaw_rate_radps": 0.05}
WAYPOINT_COUNT = 10
FRAMES_PER_SCENARIO = 20
TURN_RADIUS_M = 30.0
STRAIGHT_SPEED_MPS = 10.0
TURN_SPEED_MPS = 6.0
PULLING_AWAY_FRAMES = 40  # more than the stopped frames, so a t-only "stopped" would fail the check


def _scenario_arrays():
    """Straight, stopped and left-turn frames with correct [forward, left] axes."""
    period_s = 1.0 / TARGET_HZ
    step_index = np.arange(1, WAYPOINT_COUNT + 1)
    straight = np.stack([STRAIGHT_SPEED_MPS * period_s * step_index, np.zeros(WAYPOINT_COUNT)], axis=1)
    stopped = np.zeros((WAYPOINT_COUNT, 2))
    yaw_rate = TURN_SPEED_MPS / TURN_RADIUS_M  # circle: omega = v / R
    angle = yaw_rate * period_s * step_index
    turn = np.stack([TURN_RADIUS_M * np.sin(angle), TURN_RADIUS_M * (1 - np.cos(angle))], axis=1)  # left > 0
    # Pulling away: speed ~0 at t but fast afterwards, so a large 2 s distance; must not count as stopped.
    waypoints = np.stack([straight] * FRAMES_PER_SCENARIO + [stopped] * FRAMES_PER_SCENARIO
                         + [turn] * FRAMES_PER_SCENARIO + [straight] * PULLING_AWAY_FRAMES)
    speeds = np.array([STRAIGHT_SPEED_MPS] * FRAMES_PER_SCENARIO + [0.0] * FRAMES_PER_SCENARIO
                      + [TURN_SPEED_MPS] * FRAMES_PER_SCENARIO + [0.0] * PULLING_AWAY_FRAMES)
    future_speeds = np.array([STRAIGHT_SPEED_MPS] * FRAMES_PER_SCENARIO + [0.0] * FRAMES_PER_SCENARIO
                             + [TURN_SPEED_MPS] * FRAMES_PER_SCENARIO + [STRAIGHT_SPEED_MPS] * PULLING_AWAY_FRAMES)
    yaw_rates = np.array([0.0] * (2 * FRAMES_PER_SCENARIO) + [yaw_rate] * FRAMES_PER_SCENARIO
                         + [0.0] * PULLING_AWAY_FRAMES)
    return waypoints, speeds, future_speeds, yaw_rates


def _passed(waypoints, speeds, future_speeds, yaw_rates):
    return {name: result.passed
            for name, result in axis_gate(waypoints, speeds, future_speeds, yaw_rates, TARGET_HZ, THRESHOLDS).items()}


def test_gate_passes_on_correct_axes_and_future_window_respects_episodes():
    assert all(_passed(*_scenario_arrays()).values())
    # Episode 0 frames 0..2 then a gap (frame 5); episode 1 is slow. Window of 2 frames.
    episode = np.array([0, 0, 0, 0, 1, 1])
    frame = np.array([0, 1, 2, 5, 0, 1])
    speed = np.array([0.0, 0.0, 9.0, 1.0, 0.0, 0.0])
    result = max_future_speed(episode, frame, speed, 2)
    # Frame 0's window (0..2) is complete; every other frame lacks t+2, so it is NaN (never "stopped").
    assert result[0] == 9.0 and np.isnan(result[1:]).all()
    # Stop-then-go at an episode end: the labelled tail (still at rest, its pull-away frames dropped) is not stopped.
    tail_speed = np.array([0.0, 0.0, 0.0, 0.0])
    tail_future = max_future_speed(np.zeros(4, dtype=int), np.arange(4), tail_speed, 2)
    assert (tail_future < THRESHOLDS["stopped_max_speed_mps"]).tolist() == [True, True, False, False]


def test_gate_fails_on_swapped_forward_left():
    waypoints, speeds, future_speeds, yaw_rates = _scenario_arrays()
    assert not all(_passed(waypoints[:, :, ::-1], speeds, future_speeds, yaw_rates).values())


def test_gate_fails_on_negated_left():
    waypoints, speeds, future_speeds, yaw_rates = _scenario_arrays()
    negated = waypoints * np.array([1.0, -1.0])
    assert not _passed(negated, speeds, future_speeds, yaw_rates)["left_turn_sign"]


# ---- calibrated frame check, -adj re-timing, waypoint projection (synthetic poses, no data files) ----
from boreas_cosmos_diffusion.boreas_io import CameraTrack  # noqa: E402
from boreas_cosmos_diffusion.visual_check import (  # noqa: E402
    camera_to_ego_from_calib, travel_heading_bias_deg, yawed_camera_to_ego, max_distance_to_polyline, project_ego_points, trajectory_samples, two_second_forward_left)
from boreas_cosmos_diffusion.trajectory_adjust import retime_polyline  # noqa: E402
from boreas_cosmos_diffusion.waypoints import rotation_only_camera_to_ego  # noqa: E402

NUM_FUTURE = 64  # configs/data_prep.yaml preprocess.num_future_waypoints
STEP_S = 0.1  # configs/data_prep.yaml preprocess.trajectory_step_s
SOURCE_PERIOD_US = 100_000  # 10 Hz native camera
TRACK_FRAMES = 160  # 16 s: room for 6.4 s futures
RETIME_TOLERANCE_M = 1e-4
ALPHAS = (0.6, 0.75, 0.9, 1.0)
PRINCIPAL_POINT_COLUMN = 1218.0
PRINCIPAL_POINT_ROW = 1045.0
PROJECTION = np.array([[1440.0, 0, PRINCIPAL_POINT_COLUMN, 0], [0, 1447.0, PRINCIPAL_POINT_ROW, 0], [0, 0, 1, 0]])


def _synthetic_track(speed_mps: float, yaw_rate_radps: float) -> CameraTrack:
    """Car heading east then turning left at a constant rate; camera axes x right (south), y down, z forward."""
    timestamps_us = np.arange(TRACK_FRAMES, dtype=np.int64) * SOURCE_PERIOD_US + 1_600_000_000_000_000
    seconds = np.arange(TRACK_FRAMES) * SOURCE_PERIOD_US / 1e6
    heading = yaw_rate_radps * seconds
    safe_rate = yaw_rate_radps if yaw_rate_radps else 1.0
    east = speed_mps * seconds if not yaw_rate_radps else speed_mps / safe_rate * np.sin(heading)
    north = np.zeros_like(seconds) if not yaw_rate_radps else speed_mps / safe_rate * (1 - np.cos(heading))
    poses = np.tile(np.eye(4), (TRACK_FRAMES, 1, 1))
    poses[:, :3, 0] = np.stack([np.sin(heading), -np.cos(heading), np.zeros_like(heading)], axis=1)  # right
    poses[:, :3, 1] = [0.0, 0.0, -1.0]  # down
    poses[:, :3, 2] = np.stack([np.cos(heading), np.sin(heading), np.zeros_like(heading)], axis=1)  # forward
    poses[:, :3, 3] = np.stack([east + 6e5, north + 5e6, np.zeros_like(east)], axis=1)  # large ENU offsets
    velocities = speed_mps * np.stack([np.cos(heading), np.sin(heading), np.zeros_like(heading)], axis=1)
    return CameraTrack("synthetic", timestamps_us, poses, velocities)


def _gate_on_synthetic_drive(camera_to_ego):
    """Axis gate over a straight, a left-turn and a stopped synthetic track, using the real pipeline functions."""
    samples = [trajectory_samples(_synthetic_track(speed, yaw_rate), camera_to_ego, TARGET_HZ, NUM_FUTURE, STEP_S)
               for speed, yaw_rate in ((STRAIGHT_SPEED_MPS, 0.0), (TURN_SPEED_MPS, TURN_SPEED_MPS / TURN_RADIUS_M),
                                       (0.0, 0.0))]
    joined = {name: np.concatenate([sample[name] for sample in samples]) for name in samples[0]}
    return {name: result.passed for name, result in axis_gate(
        two_second_forward_left(joined["xyz"], STEP_S), joined["speed_mps"], joined["max_future_speed_mps"],
        joined["yaw_rate_radps"], TARGET_HZ, THRESHOLDS).items()}


def test_calibrated_axes_pass_and_swapped_or_negated_fail_on_synthetic_poses():
    correct = rotation_only_camera_to_ego()
    assert all(_gate_on_synthetic_drive(correct).values())
    swapped = correct.copy()
    swapped[:3, :3] = correct[:3, [1, 0, 2]]  # forward <-> left
    negated = correct.copy()
    negated[:3, :3] = correct[:3, :3] * np.array([1.0, -1.0, 1.0])  # left flipped
    assert not all(_gate_on_synthetic_drive(swapped).values())
    assert not _gate_on_synthetic_drive(negated)["left_turn_sign"]


def test_retimed_path_stays_on_input_path():
    real_track = _synthetic_track(TURN_SPEED_MPS, TURN_SPEED_MPS / TURN_RADIUS_M)
    xyz = trajectory_samples(real_track, rotation_only_camera_to_ego(), TARGET_HZ, NUM_FUTURE, STEP_S)["xyz"][:1, :, :2]  # (1, 64, 2)
    polyline = np.concatenate([np.zeros((1, 1, 2)), xyz], axis=1)[0]
    for alpha in ALPHAS:
        retimed = retime_polyline(xyz, np.array([alpha]))
        assert max_distance_to_polyline(retimed[0], polyline) < RETIME_TOLERANCE_M
    assert max_distance_to_polyline(polyline + np.array([0.0, 1.0]), polyline) > 0.9  # off-path points are caught


def test_point_on_optical_axis_projects_to_principal_point_column():
    pixels, in_front = project_ego_points(np.array([[10.0, 0.0, 0.0], [-10.0, 0.0, 0.0]]),
                                          rotation_only_camera_to_ego(), PROJECTION)
    assert in_front.tolist() == [True, False]  # the point behind the camera is flagged, not projected
    assert abs(pixels[0, 0] - PRINCIPAL_POINT_COLUMN) < 1e-9 and abs(pixels[0, 1] - PRINCIPAL_POINT_ROW) < 1e-9


def test_camera_to_ego_from_calib_is_a_rigid_transform_with_forward_on_the_optical_axis(tmp_path):
    """Applanix x right / y forward / z up; lidar rotated 40 deg about z; camera looks along Applanix +y."""
    lidar_yaw = np.deg2rad(40.0)
    applanix_from_lidar = np.eye(4)
    applanix_from_lidar[:2, :2] = [[np.cos(lidar_yaw), -np.sin(lidar_yaw)], [np.sin(lidar_yaw), np.cos(lidar_yaw)]]
    applanix_from_lidar[:3, 3] = [0.1, 0.2, 0.13]
    # Camera x right = Applanix +x, y down = -z, z forward = +y: columns are the camera axes in Applanix coordinates.
    applanix_from_camera = np.eye(4)
    applanix_from_camera[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    applanix_from_camera[:3, 3] = [0.0, 0.64, 0.0]
    camera_from_lidar = np.linalg.inv(applanix_from_camera) @ applanix_from_lidar
    calib_dir = tmp_path / "calib"
    calib_dir.mkdir()
    np.savetxt(calib_dir / "P_camera.txt", np.vstack([PROJECTION, [0, 0, 0, 1]]))
    np.savetxt(calib_dir / "T_applanix_lidar.txt", applanix_from_lidar)
    np.savetxt(calib_dir / "T_camera_lidar.txt", camera_from_lidar)
    np.savetxt(calib_dir / "T_radar_lidar.txt", np.eye(4))
    camera_to_ego = camera_to_ego_from_calib(calib_dir)
    rotation = camera_to_ego[:3, :3]
    assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(rotation), 1.0)
    pixels, in_front = project_ego_points(np.array([[10.0, 0.0, 0.0]]), camera_to_ego, PROJECTION)
    assert in_front[0] and abs(pixels[0, 0] - PRINCIPAL_POINT_COLUMN) < 1e-6


def test_straight_ahead_point_maps_to_scaled_principal_column_for_both_output_sizes():
    from boreas_cosmos_diffusion.visual_check import project_to_output_frame
    crop_box = (0, 106, 2448, 2048 - 106)  # full-width 4:3 row crop as in cosmos3_inputs meta.json
    for output_size in ((512, 384), (640, 480)):
        pixels, _ = project_to_output_frame(np.array([[10.0, 0.0, 0.0]]), rotation_only_camera_to_ego(), PROJECTION,
                                            crop_box, output_size, 2.0)
        expected_column = (PRINCIPAL_POINT_COLUMN - crop_box[0]) * output_size[0] / (crop_box[2] - crop_box[0])
        expected_row = (PRINCIPAL_POINT_ROW - crop_box[1]) * output_size[0] / (crop_box[2] - crop_box[0])
        assert abs(pixels[0, 0] - expected_column) < 1e-9 and abs(pixels[0, 1] - expected_row) < 1e-9


HEADING_THRESHOLDS = {"heading_bias_min_speed_mps": 5.0, "heading_bias_max_abs_yaw_change_deg": 0.5,
                      "heading_bias_lookahead_s": 0.5}
KNOWN_YAW_DEG = -1.6  # ego frame deliberately misaligned, as measured on the real drive


def test_heading_bias_recovers_known_yaw_and_yawing_by_it_zeroes_lateral_drift():
    """Straight track, ego yawed by a known angle: bias equals that angle (sign included); correction removes it."""
    track = _synthetic_track(STRAIGHT_SPEED_MPS, 0.0)
    misaligned = yawed_camera_to_ego(rotation_only_camera_to_ego(), KNOWN_YAW_DEG)
    bias_deg = travel_heading_bias_deg(track, misaligned, HEADING_THRESHOLDS, NUM_FUTURE, STEP_S, TARGET_HZ)
    assert bias_deg == pytest.approx(-KNOWN_YAW_DEG, abs=1e-3)  # ego yawed left => travel appears right
    aligned = yawed_camera_to_ego(misaligned, bias_deg)
    assert travel_heading_bias_deg(track, aligned, HEADING_THRESHOLDS, NUM_FUTURE, STEP_S, TARGET_HZ) == pytest.approx(0, abs=1e-3)
    lateral = trajectory_samples(track, aligned, TARGET_HZ, NUM_FUTURE, STEP_S)["xyz"][:, :, 1]
    assert np.abs(lateral).max() < 1e-3


def test_run_visual_check_on_v4_labels_writes_gate_json(tmp_path):
    """Smoke: the default CLI path reads v4 label keys (waypoints_xyz, ego_history_rot) and writes gate.json."""
    import json

    import pandas as pd

    from boreas_cosmos_diffusion.visual_check import CONFIG_DIR, run_visual_check
    num_frames, num_future, num_history, speed_mps, step_s = 40, 64, 20, 10.0, 0.1
    forward = speed_mps * step_s * np.arange(1, num_future + 1)
    xyz = np.zeros((num_frames, num_future, 3))
    xyz[:, :, 0] = forward
    np.savez(tmp_path / "labels.npz", episode_index=np.zeros(num_frames, dtype=int), frame_index=np.arange(num_frames),
             speed_mps=np.full(num_frames, speed_mps), waypoints_xyz=xyz,
             ego_history_rot=np.tile(np.eye(3), (num_frames, num_history, 1, 1)))
    pd.DataFrame({"episode_index": [0], "role": ["train"], "source": ["real"]}).to_csv(tmp_path / "episodes.csv", index=False)
    loop_length_m, point_count = 100.0, 100
    angle = np.linspace(0, 2 * np.pi, point_count, endpoint=False)
    (tmp_path / "segments.json").write_text(json.dumps({
        "reference_xy_local_m": np.stack([np.cos(angle), np.sin(angle)], axis=1).tolist(),
        "reference_arc_m": np.linspace(0, loop_length_m, point_count, endpoint=False).tolist(),
        "heldout_segment_arc_m": [60.0, 100.0], "segment_buffer_m": 5.0,
        "loop_length_m": loop_length_m}))
    passed = run_visual_check(CONFIG_DIR, tmp_path / "out", tmp_path)
    assert isinstance(passed, bool) and (tmp_path / "out" / "gate.json").exists()


def test_synthetic_overlay_name_gets_model_suffix_unless_nano():
    from boreas_cosmos_diffusion.visual_check import synthetic_overlay_name
    assert synthetic_overlay_name("curve", "snow", "nano") == "curve_snow"
    assert synthetic_overlay_name("curve", "snow", "nano_depth") == "curve_snow_nano_depth"
