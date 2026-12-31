"""Pre-training gate: the waypoint axis check, waypoint example plots and the segment map.

`python -m boreas_cosmos_diffusion.visual_check` reads data/processed/{labels.npz,episodes.csv,segments.json}, uses TRAIN-drive
frames only (test drives are never read), writes plots to outputs/visual_check/ and exits non-zero if the
gate fails. Thresholds come from configs/data_prep.yaml `visual_check`. Training must not start if this fails.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs only
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from boreas_cosmos_diffusion.boreas_io import Calib, CameraTrack, load_camera_track  # noqa: E402
from boreas_cosmos_diffusion.download import crop_box_for_aspect, size_within_pixel_bounds  # noqa: E402
from boreas_cosmos_diffusion.segments import LABEL_HELDOUT, LABEL_TRAIN, LABEL_BUFFER, assign_segments  # noqa: E402
from boreas_cosmos_diffusion.trajectory_adjust import retime_polyline  # noqa: E402
from boreas_cosmos_diffusion.waypoints import (  # noqa: E402
    MICROSECONDS_PER_SECOND, future_trajectory, select_frames_by_rate, yaw_rates)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
PROCESSED_ROOT = REPO_ROOT / "data" / "processed"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "visual_check"
ROLES_FOR_GATE = ("train", "val")  # train drives only; test_train_segment / test_heldout_segment are never read here
SOURCE_REAL = "real"
FORWARD_INDEX, LEFT_INDEX = 0, 1  # waypoint columns: [forward, left]
# Segment-map colours, keyed by the labels segments.assign_segments returns.
SEGMENT_COLOURS = {LABEL_TRAIN: "tab:blue", LABEL_HELDOUT: "tab:orange", LABEL_BUFFER: "tab:gray"}
# Plot layout (cosmetic): example grid width, inches per example panel, marker size, output resolution.
EXAMPLE_GRID_COLUMNS = 5
EXAMPLE_PANEL_INCHES = 3
EXAMPLE_MARKER_SIZE = 3
MAP_FIGURE_INCHES = 7
MAP_POINT_SIZE = 2
PLOT_DPI = 100
# assign_segments inputs that can never trigger off_segment: the reference path is on itself with no heading error.
NO_OFFSET_M = 0.0
NO_HEADING_DIFF_DEG = 0.0
NEVER_OFF_SEGMENT_LIMIT = 1.0

# --- Calibration check and overlay constants ---
VIABILITY_ROOT = PROCESSED_ROOT / "viability"
OVERLAY_OUTPUT_DIR = PROCESSED_ROOT / "visual_check"
# Ego frame in Applanix coordinates (columns = ego X forward, Y left, Z up). The Applanix frame is x right, y forward,
# z up: T_applanix_lidar is a pure z-rotation of 42.6 deg and T_camera_lidar points the camera along lidar azimuth
# 46.8 deg, so the camera looks along Applanix +y (verified numerically by the printed calib check; pyboreas v2.0.0
# calib.py and README state no axis convention).
APPLANIX_FROM_EGO_ROTATION = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
SCORED_STEP_S = 0.2  # the scored 2 s points are at 0.2*k s, k = 1..10
SCORED_HORIZON_S = 2.0
MIN_DEPTH_M = 1e-6  # a projected point needs strictly positive depth in front of the camera
# Overlay: skip points closer than this in the camera frame. A road-plane point 1.9 m below the camera leaves the
# 4:3-cropped frame bottom at ~2.9 m depth (fy * height / (rows below the principal point) from P_camera), so nearer
# points are never visible; 2.0 m keeps a margin and drops the near points that would draw stray dots.
MIN_OVERLAY_DEPTH_M = 2.0
# float32 rounding of waypoints within ~100 m is <= 8e-6 m, so 1e-4 m (0.1 mm) cannot be float noise yet is far below
# any real off-path deviation (the lateral check threshold is 0.5 m).
RETIME_TOLERANCE_M = 1e-4
ALPHA_GRID_SIZE = 5  # alphas tested between the configured minimum and 1.0 (identity)
# Overlay drawing (cosmetic): dot radii in output pixels, text size, number of stills, colormap for time 0.1 -> 6.4 s.
DOT_RADIUS_PX = 2
SCORED_DOT_RADIUS_PX = 4
OVERLAY_FONT_SIZE = 18
NUM_STILLS = 5
TIME_COLORMAP = "viridis"
VIDEO_CODEC = "libx264"
VIDEO_PIXEL_FORMAT = "yuv420p"
OVERLAY_WINDOWS = ("straight", "curve")


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one gate check: pass flag, the measured statistic, and how many frames supported it."""

    passed: bool
    value: float
    num_frames: int


def _median_or_nan(values: np.ndarray) -> float:
    """Median of a possibly empty array (NaN when empty, which makes every comparison below False)."""
    return float(np.median(values)) if len(values) else float("nan")


def max_future_speed(episode_index: np.ndarray, frame_index: np.ndarray, speeds: np.ndarray,
                     num_future: int) -> np.ndarray:
    """Per frame, the max speed over frames t..t+num_future in the same episode (consecutive frame_index).

    NaN where the window is incomplete (frame t+num_future absent: labels.npz drops the last frames of every piece),
    so the caller's `< threshold` comparison is False and such frames never count as "stopped".
    """
    order = np.lexsort((frame_index, episode_index))
    episode_sorted, frame_sorted, speed_sorted = episode_index[order], frame_index[order], speeds[order]
    running_max = speed_sorted.copy()
    window_complete = np.zeros(len(running_max), dtype=bool)
    for offset in range(1, num_future + 1):
        # Row r + offset belongs to the same window iff same episode and frame_index advanced by exactly offset.
        same_window = (episode_sorted[offset:] == episode_sorted[:-offset]) & (
            frame_sorted[offset:] == frame_sorted[:-offset] + offset)
        candidate = np.where(same_window, speed_sorted[offset:], -np.inf)
        running_max[:-offset] = np.maximum(running_max[:-offset], candidate)
        if offset == num_future:
            window_complete[:-offset] = same_window  # the last frame of the window exists => the whole window does
    running_max[~window_complete] = np.nan
    result = np.empty_like(running_max)
    result[order] = running_max
    return result


def axis_gate(waypoints: np.ndarray, speeds: np.ndarray, max_future_speeds: np.ndarray, yaw_rates: np.ndarray,
              target_hz: float, thresholds: dict) -> dict[str, CheckResult]:
    """Check that the [forward, left] axes are right. A check with no supporting frames fails (no evidence).

    Args:
        waypoints: (N, 10, 2) [forward, left] in metres.
        speeds: (N,) m/s.  max_future_speeds: (N,) max speed over t..t+2 s, NaN = incomplete window, never stopped (see max_future_speed).  yaw_rates: (N,) rad/s, left turn positive.
        target_hz: label rate; one waypoint step lasts 1/target_hz s.
        thresholds: the `visual_check` section of configs/data_prep.yaml.

    Returns:
        {"forward_step", "straight_lateral", "stopped_cluster", "left_turn_sign"} -> CheckResult.
    """
    period_s = 1.0 / target_hz
    first_forward = waypoints[:, 0, FORWARD_INDEX]
    first_left = waypoints[:, 0, LEFT_INDEX]
    last_left = waypoints[:, -1, LEFT_INDEX]
    last_distance = np.linalg.norm(waypoints[:, -1, :], axis=1)

    # Straight = fast enough for the step to dominate pose noise, and < straight_max_lateral_m sideways after 2 s.
    straight = (speeds >= thresholds["forward_check_min_speed_mps"]) & (
        np.abs(last_left) < thresholds["straight_max_lateral_m"])
    # Relative error of the first forward step against speed x period (axes right => ~0; swapped => ~1).
    relative_error = np.abs(first_forward[straight] - speeds[straight] * period_s) / (speeds[straight] * period_s)
    forward_error = _median_or_nan(relative_error)
    lateral = _median_or_nan(np.abs(first_left[straight]))

    # Stopped = slow over the whole 2 s window, so a car pulling away from rest is not "stopped".
    stopped = max_future_speeds < thresholds["stopped_max_speed_mps"]
    stopped_distance = _median_or_nan(last_distance[stopped])

    # Left turn: positive yaw rate (left positive) at speed must curve to positive `left`.
    turning = (yaw_rates > thresholds["left_turn_min_yaw_rate_radps"]) & (speeds >= thresholds["forward_check_min_speed_mps"])
    turn_left = _median_or_nan(last_left[turning])

    tolerance = thresholds["forward_step_rel_tolerance"]
    lateral_limit = thresholds["straight_max_lateral_m"]
    return {
        "forward_step": CheckResult(bool(forward_error < tolerance), forward_error, int(straight.sum())),
        "straight_lateral": CheckResult(bool(lateral < lateral_limit), lateral, int(straight.sum())),
        "stopped_cluster": CheckResult(bool(stopped_distance < lateral_limit), stopped_distance, int(stopped.sum())),
        "left_turn_sign": CheckResult(bool(turn_left > 0), turn_left, int(turning.sum())),
    }


def camera_to_ego_from_calib(calib_dir: Path) -> np.ndarray:
    """T_camera_ego (4, 4) float64, the ego pose in the camera frame (same convention as waypoints.relative_poses).

    Ego origin = the Applanix reference point; ego axes X forward, Y left, Z up (APPLANIX_FROM_EGO_ROTATION).
    T_camera_applanix = T_camera_lidar @ inv(T_applanix_lidar); T_camera_ego = T_camera_applanix @ T_applanix_ego.
    No rear-axle offset is applied: Boreas gives no rear-axle point.
    """
    calib = Calib(str(calib_dir))
    camera_from_applanix = calib.T_camera_lidar @ np.linalg.inv(calib.T_applanix_lidar)
    applanix_from_ego = np.eye(4)
    applanix_from_ego[:3, :3] = APPLANIX_FROM_EGO_ROTATION
    return camera_from_applanix @ applanix_from_ego


def travel_heading_bias_deg(track: CameraTrack, camera_to_ego: np.ndarray, thresholds: dict, num_future: int,
                            step_s: float, target_hz: float) -> float:
    """Median angle atan2(left, forward), in degrees, of the waypoint `heading_bias_lookahead_s` ahead.

    Frames used: 5 Hz queries with a full future, speed >= heading_bias_min_speed_mps and |heading change at 2 s|
    <= heading_bias_max_abs_yaw_change_deg (near-straight, moving). On a straight road a correctly aligned ego X
    axis gives 0; a nonzero median is the ego frame's yaw misalignment. Raises ValueError if no frame qualifies.
    """
    samples = trajectory_samples(track, camera_to_ego, target_hz, num_future, step_s)
    qualifies = (samples["speed_mps"] >= thresholds["heading_bias_min_speed_mps"]) & (
        np.abs(np.degrees(samples["yaw_at_2s_rad"])) <= thresholds["heading_bias_max_abs_yaw_change_deg"])
    if not qualifies.any():
        raise ValueError("no near-straight moving frame to measure the heading bias on")
    lookahead_index = int(round(thresholds["heading_bias_lookahead_s"] / step_s)) - 1
    waypoint = samples["xyz"][qualifies, lookahead_index]
    return float(np.median(np.degrees(np.arctan2(waypoint[:, 1], waypoint[:, 0]))))


def yawed_camera_to_ego(camera_to_ego: np.ndarray, yaw_deg: float) -> np.ndarray:
    """T_camera_ego with the ego frame rotated by yaw_deg (left positive) about its own Z axis.

    The new ego X axis points yaw_deg left of the old one, so a travel angle of b deg in the old frame becomes
    b - yaw_deg in the new frame: yawing by the measured bias zeroes it.
    """
    yaw_rad = np.radians(yaw_deg)
    rotation_z = np.eye(4)
    rotation_z[:2, :2] = [[np.cos(yaw_rad), -np.sin(yaw_rad)], [np.sin(yaw_rad), np.cos(yaw_rad)]]
    return camera_to_ego @ rotation_z


def aligned_camera_to_ego(raw_root: Path, sequence_id: str, thresholds: dict, num_future: int, step_s: float,
                          target_hz: float) -> tuple[np.ndarray, float]:
    """(calib transform yawed by this drive's own measured travel bias, raw pre-correction bias in deg).

    Boreas calib is per drive, so the bias is measured per drive; prints the raw bias and the applied correction.
    """
    raw = camera_to_ego_from_calib(raw_root / sequence_id / "calib")
    bias_deg = travel_heading_bias_deg(load_camera_track(raw_root, sequence_id), raw, thresholds, num_future, step_s,
                                       target_hz)
    print(f"{sequence_id}: raw travel-heading bias {bias_deg:.3f} deg; applying yaw correction {bias_deg:.3f} deg")
    return yawed_camera_to_ego(raw, bias_deg), bias_deg


def scored_indices(step_s: float) -> np.ndarray:
    """Indices (into waypoints at step_s, first = step_s) of the scored points 0.2*k s, k = 1..10."""
    return np.arange(1, int(round(SCORED_HORIZON_S / SCORED_STEP_S)) + 1) * int(round(SCORED_STEP_S / step_s)) - 1


def two_second_forward_left(xyz: np.ndarray, step_s: float) -> np.ndarray:
    """(N, 64, 3) ego waypoints -> (N, 10, 2) [forward, left] at the scored 0.2*k s points."""
    return xyz[:, scored_indices(step_s), :2]


def trajectory_samples(track: CameraTrack, camera_to_ego: np.ndarray, target_hz: float,
                       num_future: int, step_s: float) -> dict[str, np.ndarray]:
    """Real future ego trajectories at every 5 Hz query frame that has `num_future * step_s` s of future pose.

    Returns per query: xyz (N, num_future, 3), yaw_at_2s_rad (ego-frame heading change at 2 s, left positive),
    speed_mps (|ENU velocity|), max_future_speed_mps (over the next 2 s of kept frames, NaN if incomplete),
    yaw_rate_radps (past-only, from waypoints.yaw_rates), query_index.
    """
    kept, grid = select_frames_by_rate(track.timestamps_us, target_hz)
    horizon_us = int(round(num_future * step_s * MICROSECONDS_PER_SECOND))
    has_future = track.timestamps_us[kept] + horizon_us <= track.timestamps_us[-1]
    speeds = np.linalg.norm(track.velocities_enu, axis=1)
    kept_speeds = speeds[kept]
    # Window = next 2 s of kept frames = 2 s * target_hz grid steps.
    future_speeds = max_future_speed(np.zeros(len(kept), dtype=int), grid, kept_speeds,
                                     int(round(SCORED_HORIZON_S * target_hz)))
    rates = yaw_rates(track.poses_enu, track.timestamps_us, kept)
    query_indices = kept[has_future]
    two_second_index = int(round(SCORED_HORIZON_S / step_s)) - 1
    xyz_rows, yaw_rows = [], []
    for query_index in query_indices:
        xyz, rotation = future_trajectory(track.poses_enu, track.timestamps_us, int(track.timestamps_us[query_index]),
                                          num_future, step_s, camera_to_ego)
        xyz_rows.append(xyz)
        yaw_rows.append(np.arctan2(rotation[two_second_index, 1, 0], rotation[two_second_index, 0, 0]))
    return {"query_index": query_indices, "xyz": np.stack(xyz_rows), "yaw_at_2s_rad": np.array(yaw_rows),
            "speed_mps": kept_speeds[has_future], "max_future_speed_mps": future_speeds[has_future],
            "yaw_rate_radps": rates[has_future]}


def max_distance_to_polyline(points: np.ndarray, polyline: np.ndarray) -> float:
    """Largest distance (m) from any of `points` (P, 2) to the segments of `polyline` (V, 2)."""
    segment_start, segment_end = polyline[:-1], polyline[1:]
    segment_vector = segment_end - segment_start
    squared_length = np.maximum((segment_vector ** 2).sum(axis=1), np.finfo(np.float64).tiny)
    # Parameter of each point's projection on each segment, clamped to the segment.
    parameter = np.clip(((points[:, None, :] - segment_start) * segment_vector).sum(axis=2) / squared_length, 0.0, 1.0)
    nearest = segment_start + parameter[..., None] * segment_vector
    return float(np.linalg.norm(points[:, None, :] - nearest, axis=2).min(axis=1).max())


def project_ego_points(points_ego: np.ndarray, camera_to_ego: np.ndarray, projection: np.ndarray,
                       min_depth_m: float = MIN_DEPTH_M) -> tuple:
    """Pinhole projection of (N, 3) ego points: (pixels (N, 2) [column, row], in_front (N,) bool).

    Camera coordinates = T_camera_ego @ point; pixel = K @ camera / depth with K = projection[:3, :3] (P_camera's
    last column is zero). Points at depth <= MIN_DEPTH_M are flagged in_front=False and their pixels are NaN.
    """
    homogeneous = np.concatenate([points_ego, np.ones((len(points_ego), 1))], axis=1)
    camera_points = (camera_to_ego @ homogeneous.T).T[:, :3]
    depth = camera_points[:, 2]
    in_front = depth > min_depth_m
    safe_depth = np.where(in_front, depth, 1.0)
    pixels = (camera_points @ projection[:3, :3].T)[:, :2] / safe_depth[:, None]
    pixels[~in_front] = np.nan
    return pixels, in_front


def retime_check(xyz: np.ndarray, alphas: np.ndarray, step_s: float,
                 min_speed_mps: float) -> list[dict]:
    """-adj check per alpha, using trajectory_adjust.retime_polyline on the (N, 64, 2) real paths.

    For each alpha: max distance of the re-timed points from the original polyline [origin, waypoints], and, on frames
    that move at least `min_speed_mps` throughout, whether acceleration and curvature (cross(v, a) / |v|^3, from finite
    differences at step_s) are finite, with their max magnitude for the original and re-timed paths.
    """
    waypoints = xyz[:, :, :2].astype(np.float64)
    origin = np.zeros_like(waypoints[:, :1])

    def dynamics(path: np.ndarray) -> tuple:
        """Speed, acceleration and curvature of (N, 64, 2) paths from finite differences at step_s, origin prepended."""
        velocity = np.diff(np.concatenate([origin, path], axis=1), axis=1) / step_s
        acceleration = np.diff(velocity, axis=1) / step_s
        speed = np.linalg.norm(velocity, axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):  # stationary frames divide by 0; masked out by `moving`
            curvature = (velocity[:, 1:, 0] * acceleration[:, :, 1] - velocity[:, 1:, 1] * acceleration[:, :, 0]) / speed[:, 1:] ** 3
        return speed, acceleration, curvature

    # One mask from the ORIGINAL path (moving throughout the window), shared by the original and re-timed statistics.
    moving = dynamics(waypoints)[0].min(axis=1) >= min_speed_mps
    results = []
    for alpha in alphas:
        retimed = retime_polyline(waypoints, alpha)
        deviation = max(max_distance_to_polyline(retimed[row], np.concatenate([origin[row], waypoints[row]]))
                        for row in range(len(waypoints)))
        result = {"alpha": float(alpha), "max_deviation_m": float(deviation), "num_moving_frames": int(moving.sum()),
                  "on_path": bool(deviation < RETIME_TOLERANCE_M)}
        for name, path in (("original", waypoints), ("retimed", retimed)):
            if not moving.any():  # no evidence: explicit skip, and the verdict treats None as not finite
                result.update({f"{name}_max_accel_mps2": None, f"{name}_max_abs_curvature_per_m": None,
                               f"{name}_finite": None, "skipped_no_moving_frames": True})
                continue
            _, acceleration, curvature = dynamics(path)
            result.update({f"{name}_max_accel_mps2": float(np.linalg.norm(acceleration, axis=2)[moving].max()),
                           f"{name}_max_abs_curvature_per_m": float(np.abs(curvature[moving]).max()),
                           f"{name}_finite": bool(np.isfinite(acceleration[moving]).all() and np.isfinite(curvature[moving]).all())})
        results.append(result)
    return results


def load_train_frames(processed_root: Path) -> dict[str, np.ndarray]:
    """labels.npz restricted to real train/val-role frames (episodes.csv role), i.e. never test drives."""
    labels = np.load(processed_root / "labels.npz")
    episodes = pd.read_csv(processed_root / "episodes.csv")
    allowed = episodes[episodes["role"].isin(ROLES_FOR_GATE) & (episodes["source"] == SOURCE_REAL)]["episode_index"]
    keep = np.isin(labels["episode_index"], allowed.to_numpy())
    return {name: labels[name][keep] for name in labels.files}


def past_yaw_rate(ego_history_rot: np.ndarray, step_s: float) -> np.ndarray:
    """(N,) past-only yaw rate in rad/s, left positive, from labels' ego_history_rot (N, H, 3, 3).

    History is oldest first and the last pose is the query (identity). Row -2 is the pose one step earlier, expressed in
    the query ego frame (X forward, Y left, Z up), so its yaw is (yaw_past - yaw_query) = -(heading change over the step)
    for a CCW (left) turn. Hence rate = -yaw(R_-2) / step_s, with yaw = atan2(R[1,0], R[0,0]).
    """
    previous = ego_history_rot[:, -2].astype(np.float64)
    return -np.arctan2(previous[:, 1, 0], previous[:, 0, 0]) / step_s


def plot_waypoint_examples(scored_waypoints: np.ndarray, speeds: np.ndarray, yaw_rates: np.ndarray, num_examples: int,
                           seed: int, output_path: Path) -> None:
    """Seeded sample of frames, each a top-down plot (x = left, y = forward) of its scored 2 s (N,10,2) waypoints."""
    rng = np.random.default_rng(seed)
    num_frames = len(speeds)
    chosen = rng.choice(num_frames, size=min(num_examples, num_frames), replace=False)
    columns = EXAMPLE_GRID_COLUMNS
    rows = int(np.ceil(len(chosen) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(EXAMPLE_PANEL_INCHES * columns, EXAMPLE_PANEL_INCHES * rows),
                                squeeze=False)
    for axis in axes.ravel():
        axis.axis("off")
    for axis, frame_index in zip(axes.ravel(), chosen):
        waypoints = scored_waypoints[frame_index]
        axis.axis("on")
        axis.plot(-waypoints[:, LEFT_INDEX], waypoints[:, FORWARD_INDEX], "o-", markersize=EXAMPLE_MARKER_SIZE)
        axis.plot(0, 0, "k^")
        axis.set_aspect("equal", adjustable="datalim")
        axis.set_title(f"v={speeds[frame_index]:.1f} m/s, "
                       f"yaw={yaw_rates[frame_index]:.2f} rad/s", fontsize=8)
    figure.supxlabel("top-down: up = forward, left of plot = ego left")
    figure.tight_layout()
    figure.savefig(output_path, dpi=PLOT_DPI)
    plt.close(figure)


def plot_segment_map(segments_json: dict, output_path: Path) -> None:
    """Reference path coloured by arc interval: train segment, held-out segment, buffer (everything else)."""
    reference_xy = np.asarray(segments_json["reference_xy_local_m"])
    arc_m = np.asarray(segments_json["reference_arc_m"])
    start_m, end_m = segments_json["heldout_segment_arc_m"]
    if start_m >= end_m:
        raise ValueError(f"segments.json heldout_segment_arc_m has start >= end: {segments_json['heldout_segment_arc_m']}")
    # Same labelling logic as data prep (buffer on the train side of the held-out segment), with off_segment disabled.
    colour_key = assign_segments(arc_m, np.full(len(arc_m), NO_OFFSET_M), np.full(len(arc_m), NO_HEADING_DIFF_DEG),
                               segments_json["heldout_segment_arc_m"], segments_json["segment_buffer_m"],
                               segments_json["loop_length_m"], NEVER_OFF_SEGMENT_LIMIT, NEVER_OFF_SEGMENT_LIMIT)
    figure, axis = plt.subplots(figsize=(MAP_FIGURE_INCHES, MAP_FIGURE_INCHES))
    for key, colour in SEGMENT_COLOURS.items():
        selected = colour_key == key
        axis.scatter(reference_xy[selected, 0], reference_xy[selected, 1], s=MAP_POINT_SIZE, c=colour, label=key)
    axis.set_aspect("equal")
    axis.legend()
    axis.set_xlabel("east (m, local)")
    axis.set_ylabel("north (m, local)")
    figure.savefig(output_path, dpi=PLOT_DPI)
    plt.close(figure)


def _load_drive(config_dir: Path, raw_root_override: Path | None = None):
    """(data_prep config, reference sequence id, raw root): the frame check uses the clear_train reference drive only."""
    data_prep = yaml.safe_load((config_dir / "data_prep.yaml").read_text())
    reference_drive = yaml.safe_load((config_dir / "segments.yaml").read_text())["reference_drive"]  # a clear_train recording
    raw_root = raw_root_override or REPO_ROOT / data_prep["download"]["raw_root"]
    return data_prep, f"boreas-{reference_drive}", raw_root


def run_x3_check(config_dir: Path = CONFIG_DIR, raw_root: Path | None = None,
                 output_dir: Path = OVERLAY_OUTPUT_DIR) -> bool:
    """Calibrated transform, real-pose axis gate and -adj re-timing check on the clear train drive; True iff all pass."""
    data_prep, sequence_id, raw_root = _load_drive(config_dir, raw_root)
    preprocess, thresholds = data_prep["preprocess"], data_prep["visual_check"]
    camera_to_ego, raw_bias_deg = aligned_camera_to_ego(
        raw_root, sequence_id, thresholds, preprocess["num_future_waypoints"], preprocess["trajectory_step_s"],
        preprocess["target_hz"])
    np.set_printoptions(precision=6, suppress=True)
    print(f"sequence {sequence_id}\nT_camera_ego (ego pose in camera frame):\n{camera_to_ego}")
    print(f"lever arm (Applanix origin in camera frame, m): {camera_to_ego[:3, 3]}")
    print(f"ego X/Y/Z axes in camera coords (columns):\n{camera_to_ego[:3, :3]}")
    track = load_camera_track(raw_root, sequence_id)
    residual_bias_deg = travel_heading_bias_deg(track, camera_to_ego, thresholds, preprocess["num_future_waypoints"],
                                                preprocess["trajectory_step_s"], preprocess["target_hz"])
    residual_ok = abs(residual_bias_deg) <= thresholds["max_residual_heading_bias_deg"]
    print(f"heading bias (deg, left +): raw before correction {raw_bias_deg:.3f}, residual after {residual_bias_deg:.3f}; "
          f"{'PASS' if residual_ok else 'FAIL'} (limit {thresholds['max_residual_heading_bias_deg']})")
    samples = trajectory_samples(track, camera_to_ego, preprocess["target_hz"], preprocess["num_future_waypoints"],
                                 preprocess["trajectory_step_s"])
    num_queries = len(samples["query_index"])

    def gate(transform: np.ndarray) -> dict[str, CheckResult]:
        """Axis gate for the same poses under `transform` (the negative control uses a swapped one)."""
        current = samples if transform is camera_to_ego else trajectory_samples(
            track, transform, preprocess["target_hz"], preprocess["num_future_waypoints"], preprocess["trajectory_step_s"])
        return axis_gate(two_second_forward_left(current["xyz"], preprocess["trajectory_step_s"]), current["speed_mps"],
                         current["max_future_speed_mps"], current["yaw_rate_radps"], preprocess["target_hz"], thresholds)

    results = gate(camera_to_ego)
    swapped = camera_to_ego.copy()
    swapped[:3, :3] = camera_to_ego[:3, [1, 0, 2]]  # negative control: forward <-> left
    control = gate(swapped)
    turning = (samples["yaw_rate_radps"] > thresholds["left_turn_min_yaw_rate_radps"]) & (
        samples["speed_mps"] >= thresholds["forward_check_min_speed_mps"])
    yaw_left_fraction = float((samples["yaw_at_2s_rad"][turning] > 0).mean()) if turning.any() else float("nan")
    print(f"\nAxis gate, {num_queries} 5 Hz query frames with 6.4 s of future pose (calibrated transform):")
    for name, result in results.items():
        print(f"  {'PASS' if result.passed else 'FAIL'} {name:17s} value={result.value:.4f} frames={result.num_frames}  "
              f"| swapped-axes control: {'PASS' if control[name].passed else 'FAIL'} value={control[name].value:.4f}")
    print(f"  left turns: median yaw at 2 s = {_median_or_nan(samples['yaw_at_2s_rad'][turning]):.4f} rad, "
          f"fraction with yaw > 0 = {yaw_left_fraction:.4f}, frames={int(turning.sum())}")

    min_alpha = min(
        bounds["alpha_min"]
        for bounds in yaml.safe_load((config_dir / "trajectory.yaml").read_text())["alpha_ranges"].values())
    moving = samples["speed_mps"] >= thresholds["forward_check_min_speed_mps"]
    adj_results = retime_check(samples["xyz"][moving],
                               np.linspace(min_alpha, 1.0, ALPHA_GRID_SIZE), preprocess["trajectory_step_s"],
                               thresholds["stopped_max_speed_mps"])
    print(f"\n-adj re-timing check ({int(moving.sum())} moving frames, tolerance {RETIME_TOLERANCE_M} m):")
    for row in adj_results:
        print("  " + json.dumps(row))
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "x3_report.json").write_text(json.dumps({
        "sequence": sequence_id, "T_camera_ego": camera_to_ego.tolist(), "lever_arm_m": camera_to_ego[:3, 3].tolist(),
        "raw_heading_bias_deg": raw_bias_deg, "residual_heading_bias_deg": residual_bias_deg,
        "residual_heading_bias_pass": residual_ok, "num_queries": num_queries, "axis_gate": {n: vars(r) for n, r in results.items()},
        "swapped_control": {n: vars(r) for n, r in control.items()},
        "left_turn_yaw_fraction_positive": yaw_left_fraction, "adj": adj_results}, indent=2))
    control_rejected = not any(control[name].passed for name in ("forward_step", "straight_lateral"))
    return residual_ok and control_rejected and all(r.passed for r in results.values()) and all(r["on_path"] and r["retimed_finite"] is True for r in adj_results)



def draw_overlay_frame(image, pixels: np.ndarray, in_front: np.ndarray, scored_mask: np.ndarray, caption: str,
                       fixed_colour: tuple | None = None):
    """Draw time-coloured dots (0.1 -> 6.4 s, scored 0.2*k s ones larger) and a caption on a PIL image (in place).

    fixed_colour (RGB tuple) replaces the time colouring, so a second layer can be told apart; None keeps it.
    """
    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(image)
    colormap = matplotlib.colormaps[TIME_COLORMAP]
    for point_index in np.flatnonzero(in_front)[::-1]:  # far points first so near ones stay on top
        column, row = pixels[point_index]
        radius = SCORED_DOT_RADIUS_PX if scored_mask[point_index] else DOT_RADIUS_PX
        colour = fixed_colour or tuple(int(255 * channel) for channel in colormap(point_index / max(len(pixels) - 1, 1))[:3])
        draw.ellipse((column - radius, row - radius, column + radius, row + radius), fill=colour,
                     outline=(255, 255, 255) if scored_mask[point_index] else None)
    draw.text((6, 4), caption, fill=(255, 255, 0), font=ImageFont.load_default(size=OVERLAY_FONT_SIZE))
    return image


def project_to_output_frame(ground_xyz: np.ndarray, camera_to_ego: np.ndarray, projection: np.ndarray,
                            crop_box: tuple, output_size: tuple, min_depth_m: float) -> tuple:
    """Project ego points into a frame cropped by crop_box (left, top, right, bottom, source px) and resized to
    output_size (width, height): the one projection shared by real frames and generator outputs."""
    left, top, right, _ = crop_box
    pixels, in_front = project_ego_points(ground_xyz, camera_to_ego, projection, min_depth_m)
    return (pixels - np.array([left, top])) * (output_size[0] / (right - left)), in_front


@dataclass
class OverlayContext:
    """Everything needed to draw one frame's waypoints: track, calib, thresholds and trajectory settings."""
    track: CameraTrack
    camera_to_ego: np.ndarray
    projection: np.ndarray
    thresholds: dict
    ego_origin_height_above_road_m: float
    num_future: int
    step_s: float
    speeds: np.ndarray
    scored_mask: np.ndarray


def load_overlay_context(config_dir: Path, raw_root: Path | None, ego_origin_height_override_m: float | None) -> tuple:
    """(OverlayContext, data_prep preprocess config) for the clear train drive."""
    data_prep, sequence_id, raw_root = _load_drive(config_dir, raw_root)
    preprocess, thresholds = data_prep["preprocess"], data_prep["visual_check"]
    calib_dir = raw_root / sequence_id / "calib"
    num_future, step_s = preprocess["num_future_waypoints"], preprocess["trajectory_step_s"]
    camera_to_ego, _ = aligned_camera_to_ego(raw_root, sequence_id, thresholds, num_future, step_s, preprocess["target_hz"])
    track = load_camera_track(raw_root, sequence_id)
    scored_mask = np.zeros(num_future, dtype=bool)
    scored_mask[scored_indices(step_s)] = True
    print(f"lever arm (Applanix origin in camera frame, m): {camera_to_ego[:3, 3]}")
    return OverlayContext(
        track, camera_to_ego, Calib(str(calib_dir)).P0, thresholds,
        thresholds["ego_origin_height_above_road_m"] if ego_origin_height_override_m is None else ego_origin_height_override_m,
        num_future, step_s, np.linalg.norm(track.velocities_enu, axis=1), scored_mask), preprocess


def overlay_waypoints(image, timestamp_us: int, crop_box: tuple, context: OverlayContext):
    """Draw the future waypoints of the frame at timestamp_us on image (already cropped + resized; in place)."""
    track = context.track
    pose_index = int(np.searchsorted(track.timestamps_us, timestamp_us))
    if pose_index >= len(track.timestamps_us) or track.timestamps_us[pose_index] != timestamp_us:
        raise ValueError(f"no pose at frame timestamp {timestamp_us} us (nearest pose index {pose_index} "
                         f"has {track.timestamps_us[min(pose_index, len(track.timestamps_us) - 1)]} us)")
    speed = context.speeds[pose_index]
    horizon_us = int(round(context.num_future * context.step_s * MICROSECONDS_PER_SECOND))
    if timestamp_us + horizon_us > track.timestamps_us[-1]:
        return draw_overlay_frame(image, np.zeros((0, 2)), np.zeros(0, dtype=bool), context.scored_mask,
                                  f"v={speed:.1f} m/s  (no future pose)")
    xyz, _ = future_trajectory(track.poses_enu, track.timestamps_us, int(timestamp_us), context.num_future,
                               context.step_s, context.camera_to_ego)
    # Road plane: drop the ego z by the Applanix height so the path traces the ground under that point.
    ground_xyz = xyz.astype(np.float64) - np.array([0.0, 0.0, context.ego_origin_height_above_road_m])
    pixels, in_front = project_to_output_frame(ground_xyz, context.camera_to_ego, context.projection, crop_box,
                                               image.size, MIN_OVERLAY_DEPTH_M)
    lateral_at_2s = xyz[scored_indices(context.step_s)[-1], 1]
    if speed < context.thresholds["stopped_max_speed_mps"]:
        label = "stopped"
    elif abs(lateral_at_2s) < context.thresholds["straight_max_lateral_m"]:
        label = "straight"
    else:
        label = "turn left" if lateral_at_2s > 0 else "turn right"
    return draw_overlay_frame(image, pixels, in_front, context.scored_mask, f"v={speed:.1f} m/s  {label}")


def write_overlay_outputs(rendered: list, fps: int, output_dir: Path, name: str) -> Path:
    """Write overlay_<name>.mp4 and NUM_STILLS PNG stills overlay_<name>_<n>.png; return the video path."""
    import av
    from PIL import Image
    output_dir.mkdir(parents=True, exist_ok=True)
    height, width = rendered[0].shape[:2]
    video_path = output_dir / f"overlay_{name}.mp4"
    with av.open(str(video_path), "w") as container:
        stream = container.add_stream(VIDEO_CODEC, rate=Fraction(fps))
        stream.width, stream.height, stream.pix_fmt = width, height, VIDEO_PIXEL_FORMAT
        for array in rendered:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(array, format="rgb24")))
        container.mux(stream.encode())
    for still_number, frame_number in enumerate(np.linspace(0, len(rendered) - 1, NUM_STILLS).astype(int)):
        Image.fromarray(rendered[frame_number]).save(output_dir / f"overlay_{name}_{still_number}.png")
    return video_path


def run_overlay_video(window_names: list[str], ego_origin_height_override_m: float | None = None,
                      config_dir: Path = CONFIG_DIR, raw_root: Path | None = None, output_dir: Path = OVERLAY_OUTPUT_DIR) -> None:
    """Waypoint overlay MP4 + stills per viability window, drawn on the model-input framing (crop 4:3, pixel bounds)."""
    from PIL import Image
    context, preprocess = load_overlay_context(config_dir, raw_root, ego_origin_height_override_m)
    windows = json.loads((VIABILITY_ROOT / "windows.json").read_text())
    aspect_width, aspect_height = (int(part) for part in preprocess["crop_aspect"].split(":"))
    output_size = size_within_pixel_bounds(aspect_width, aspect_height, *preprocess["camera_pixel_bounds"])
    for window_name in window_names:
        timestamps_us = windows[window_name]["timestamps_us"]
        fps = int(round(MICROSECONDS_PER_SECOND / np.median(np.diff(timestamps_us))))
        rendered = []
        for timestamp_us in timestamps_us:
            image = Image.open(VIABILITY_ROOT / "frames" / "camera" / f"{timestamp_us}.png").convert("RGB")
            crop_box = crop_box_for_aspect(image.height, image.width, preprocess["crop_aspect"])
            image = image.crop(crop_box).resize(output_size, Image.LANCZOS)
            rendered.append(np.asarray(overlay_waypoints(image, timestamp_us, crop_box, context)))
        video_path = write_overlay_outputs(rendered, fps, output_dir, window_name)
        print(f"{window_name}: {len(rendered)} frames at {fps} fps, {output_size[0]}x{output_size[1]} -> {video_path}")


def synthetic_overlay_name(window_name: str, prompt_key: str, model: str) -> str:
    """overlay_<this>.mp4 name; a non-nano model is suffixed so its overlays do not overwrite the nano ones."""
    return f"{window_name}_{prompt_key}" + ("" if model == "nano" else f"_{model}")


def run_overlay_synthetic(window_names: list[str], prompt_keys: list[str], model: str = "nano",
                          ego_origin_height_override_m: float | None = None, config_dir: Path = CONFIG_DIR,
                          raw_root: Path | None = None, output_dir: Path = OVERLAY_OUTPUT_DIR) -> None:
    """Waypoint overlay MP4 + stills on Cosmos3 outputs per window x prompt (crop from the clip's meta.json)."""
    import av
    from PIL import Image
    context, _ = load_overlay_context(config_dir, raw_root, ego_origin_height_override_m)
    for window_name in window_names:
        input_dir = VIABILITY_ROOT / "cosmos3_inputs" / window_name
        meta = json.loads((input_dir / "meta.json").read_text())
        frame_map = json.loads((input_dir / "frame_map.json").read_text())["frame_index_to_timestamp_us"]
        crop_box = (0, meta["crop_rows_top"], meta["source_width"], meta["source_height"] - meta["crop_rows_bottom"])
        for prompt_key in prompt_keys:
            output_path = VIABILITY_ROOT / "cosmos3_outputs" / model / window_name / prompt_key / "output.mp4"
            if not output_path.exists():
                print(f"{window_name}/{prompt_key}: no {output_path}, skipped")
                continue
            with av.open(str(output_path)) as container:
                frames = [frame.to_image().convert("RGB") for frame in container.decode(video=0)]
            if len(frames) != len(frame_map):
                print(f"{window_name}/{prompt_key}: frame count mismatch, output {len(frames)} vs input "
                      f"{len(frame_map)}; overlaying the first {min(len(frames), len(frame_map))}")
            rendered = [np.asarray(overlay_waypoints(frame, int(frame_map[str(frame_index)]), crop_box, context))
                        for frame_index, frame in enumerate(frames) if str(frame_index) in frame_map]
            video_path = write_overlay_outputs(rendered, meta["fps"], output_dir,
                                             synthetic_overlay_name(window_name, prompt_key, model))
            print(f"{window_name}/{prompt_key}: {len(rendered)} frames -> {video_path} (+ {NUM_STILLS} stills)")


def run_visual_check(config_dir: Path = CONFIG_DIR, output_dir: Path = DEFAULT_OUTPUT_DIR,
                     processed_root: Path = PROCESSED_ROOT) -> bool:
    """Run the gate on train-drive labels, write the plots and a gate.json; True iff every check passes."""
    data_prep = yaml.safe_load((config_dir / "data_prep.yaml").read_text())
    subset_seed = yaml.safe_load((config_dir / "splits.yaml").read_text())["subset_seed"]
    thresholds = data_prep["visual_check"]
    frames = load_train_frames(processed_root)
    preprocess = data_prep["preprocess"]
    scored_waypoints = two_second_forward_left(frames["waypoints_xyz"], preprocess["trajectory_step_s"])
    yaw_rates = past_yaw_rate(frames["ego_history_rot"], preprocess["trajectory_step_s"])
    # Window = next 2 s of kept frames = 2 s * target_hz grid steps (as in trajectory_samples).
    future_speeds = max_future_speed(frames["episode_index"], frames["frame_index"], frames["speed_mps"],
                                     int(round(SCORED_HORIZON_S * preprocess["target_hz"])))
    results = axis_gate(scored_waypoints, frames["speed_mps"], future_speeds, yaw_rates, preprocess["target_hz"],
                        thresholds)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_waypoint_examples(scored_waypoints, frames["speed_mps"], yaw_rates, thresholds["num_examples"], subset_seed,
                           output_dir / "waypoint_examples.png")
    plot_segment_map(json.loads((processed_root / "segments.json").read_text()), output_dir / "segment_map.png")
    (output_dir / "gate.json").write_text(json.dumps(
        {name: {"passed": result.passed, "value": result.value, "num_frames": result.num_frames}
         for name, result in results.items()}, indent=2))
    for name, result in results.items():
        print(f"{'PASS' if result.passed else 'FAIL'} {name}: value={result.value:.4f} frames={result.num_frames}")
    return all(result.passed for result in results.values())


def main(argv=None) -> None:
    """CLI: exit 1 if the axis gate fails."""
    parser = argparse.ArgumentParser(description="Axis gate + waypoint plots + segment map (train drives only)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--processed-root", type=Path, default=PROCESSED_ROOT)
    parser.add_argument("--x3-check", action="store_true", help="calib transform + real-pose axis gate + -adj check")
    parser.add_argument("--overlay-video", action="store_true", help="waypoint overlay MP4s + stills (viability frames)")
    parser.add_argument("--overlay-synthetic", action="store_true", help="waypoint overlay on Cosmos3 output clips")
    parser.add_argument("--prompts", nargs="+", default=["snow"], help="prompt keys for --overlay-synthetic")
    parser.add_argument("--model", default="nano", help="generator output folder for --overlay-synthetic")
    parser.add_argument("--ego-origin-height-m", type=float, default=None,
                        help="override visual_check.ego_origin_height_above_road_m from configs/data_prep.yaml")
    parser.add_argument("--window", choices=[*OVERLAY_WINDOWS, "all"], default="all")
    args = parser.parse_args(argv)
    if args.x3_check:
        raise SystemExit(0 if run_x3_check() else 1)
    window_names = list(OVERLAY_WINDOWS) if args.window == "all" else [args.window]
    if args.overlay_video:
        run_overlay_video(window_names, args.ego_origin_height_m)
        raise SystemExit(0)
    if args.overlay_synthetic:
        run_overlay_synthetic(window_names, args.prompts, args.model, args.ego_origin_height_m)
        raise SystemExit(0)
    raise SystemExit(0 if run_visual_check(CONFIG_DIR, args.output_dir, args.processed_root) else 1)


if __name__ == "__main__":
    main()
