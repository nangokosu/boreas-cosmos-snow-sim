"""Pose-derived labels: future ego-frame waypoints and 5 Hz frame selection. Pure numpy, no pyboreas.

Camera frame convention (Boreas): x right, y down, z forward. For current pose T0 and future pose Tk (T_enu_camera),
T_rel = inv(T0) @ Tk is the future camera pose in the current camera frame; its translation gives
forward = T_rel[2, 3], left = -T_rel[0, 3].

Ego-frame API (Alpamayo contract; float64 relative poses, cast last): relative_poses, future_trajectory,
ego_history (past-only) and input_frame_indices; the functions above are the camera-frame API.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

MICROSECONDS_PER_SECOND = 1_000_000  # unit conversion (µs timestamps -> s), not a tunable
# Yaw rate of the very first source frame of a drive, which has no predecessor: 0.0 = "no turning information"
# (a finite value so downstream normalisation never sees NaN; one frame per drive, so the bias is negligible).
FIRST_FRAME_YAW_RATE_RADPS = 0.0


def select_frames_by_rate(timestamps_us: np.ndarray, target_hz: float) -> tuple:
    """Timestamp-based downsampling onto a fixed grid: for each grid time t0 + m / target_hz, keep the nearest frame.

    A greedy "keep once >= period has elapsed" rule is not used: on a jittery ~10 Hz source two intervals can sum to
    just under the period, so it skips to the third frame (~300 ms gaps) and stretches the "2 s" labels. Snapping to a
    grid bounds every kept time to within half a source period of its grid point, so gaps stay ≈ 1/target_hz.
    Grid points whose nearest frame is farther than half a SOURCE period (median of np.diff of the timestamps, so
    measured from the data) yield no frame (a camera dropout); the resulting gap is handled by data_prep (episode
    split), not here.

    Args:
        timestamps_us: (N,) ascending int64 timestamps in microseconds.
        target_hz: output rate.

    Returns:
        (kept_indices, grid_indices): (M,) ascending, unique int64 indices into timestamps_us of the kept frames, and
        the (M,) integer grid index m of each kept frame's grid point (so its nominal time is t0 + m / target_hz).
    """
    period_us = MICROSECONDS_PER_SECOND / target_hz
    # Grid anchored at the first frame: t0 + m * period for m = 0 .. floor((t_last - t0) / period).
    grid_us = timestamps_us[0] + period_us * np.arange(int((timestamps_us[-1] - timestamps_us[0]) // period_us) + 1)
    # Nearest source frame per grid point: compare the neighbour on each side of the insertion position.
    right_index = np.clip(np.searchsorted(timestamps_us, grid_us), 1, len(timestamps_us) - 1)
    left_index = right_index - 1
    nearest_index = np.where(
        np.abs(timestamps_us[left_index] - grid_us) <= np.abs(timestamps_us[right_index] - grid_us),
        left_index,
        right_index,
    )
    # Drop grid points with no frame within half a source period (camera dropout), then de-duplicate.
    half_source_period_us = np.median(np.diff(timestamps_us)) / 2
    within_tolerance = np.abs(timestamps_us[nearest_index] - grid_us) <= half_source_period_us
    kept_indices, first_grid_position = np.unique(nearest_index[within_tolerance], return_index=True)
    grid_indices = np.flatnonzero(within_tolerance)[first_grid_position]
    return kept_indices.astype(np.int64), grid_indices.astype(np.int64)


def future_waypoints(poses_enu: np.ndarray, current_index: int, num_future: int) -> np.ndarray:
    """Waypoints of the next `num_future` poses in the ego frame of pose `current_index`.

    The relative transform is computed in float64 (ENU translations are ~1e5–1e6 m; float32 would lose cm), and
    only the small relative [forward, left] result is cast to float32.

    Args:
        poses_enu: (N, 4, 4) float64 T_enu_camera at the kept (5 Hz) frames.
        current_index: index of the current frame; requires current_index + num_future < N.
        num_future: number of future waypoints (10 for 2 s at 5 Hz).

    Returns:
        (num_future, 2) float32 array of [forward, left] in metres.
    """
    # Relative transform in float64: inv(T_current) @ T_future for all future poses at once.
    current_inverse = np.linalg.inv(poses_enu[current_index])
    relative = current_inverse @ poses_enu[current_index + 1 : current_index + 1 + num_future]
    # Camera axes: x right, y down, z forward -> forward = z, left = -x; cast only the small result.
    return np.stack([relative[:, 2, 3], -relative[:, 0, 3]], axis=1).astype(np.float32)


def yaw_rates(poses_enu: np.ndarray, timestamps_us: np.ndarray, kept_indices: np.ndarray) -> np.ndarray:
    """Past-only yaw rate (rad/s, left turn positive) of each kept frame, from the previous *source* frame.

    With T_rel = inv(T_prev) @ T_i (float64), the rotation R = T_rel[:3, :3] about the camera y axis (down) by
    angle a has R[0, 2] = sin(a), R[2, 2] = cos(a), so a = atan2(R[0, 2], R[2, 2]). Positive a about "down" turns
    right, so the left-positive yaw is -a; the rate is -a / dt with dt from the µs timestamps. The very first
    source frame (index 0) has no predecessor and gets FIRST_FRAME_YAW_RATE_RADPS.

    Args:
        poses_enu: (N, 4, 4) float64 T_enu_camera for ALL source frames (not only kept ones).
        timestamps_us: (N,) int64 µs timestamps of the source frames.
        kept_indices: (M,) indices into the source frames (e.g. from select_frames_by_rate).

    Returns:
        (M,) float32 yaw rates in rad/s.
    """
    previous_indices = np.maximum(kept_indices - 1, 0)
    relative = np.linalg.inv(poses_enu[previous_indices]) @ poses_enu[kept_indices]
    angle_about_down_rad = np.arctan2(relative[:, 0, 2], relative[:, 2, 2])
    delta_seconds = (timestamps_us[kept_indices] - timestamps_us[previous_indices]) / MICROSECONDS_PER_SECOND
    has_predecessor = kept_indices > 0
    safe_delta = np.where(has_predecessor, delta_seconds, 1.0)  # avoid 0/0 on the first frame (masked below)
    rates = np.where(has_predecessor, -angle_about_down_rad / safe_delta, FIRST_FRAME_YAW_RATE_RADPS)
    return rates.astype(np.float32)


def rotation_only_camera_to_ego() -> np.ndarray:
    """DEFAULT camera->ego transform: axis permutation only, no lever arm (the calibrated transform replaces it).

    Returns T_camera_ego (4, 4) float64, the ego pose expressed in the camera frame. Its columns are the ego axes in
    camera coordinates: ego X (forward) = camera z, ego Y (left) = camera -x, ego Z (up) = camera -y.
    """
    transform = np.eye(4)
    transform[:3, :3] = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    return transform


def relative_poses(poses_enu: np.ndarray, timestamps_us: np.ndarray, query_timestamp_us: int,
                   sample_offsets_s, camera_to_ego: np.ndarray) -> np.ndarray:
    """Ego-frame poses at query time + each offset, as (K, 4, 4) float64 (offset 0 is exactly identity).

    Order matters for precision: the relative pose inv(T_query) @ T_k is formed from the bracketing SOURCE poses in
    float64 first (ENU values are ~1e5-1e6 m; raw ENU is never subtracted or interpolated), and only these small
    relative poses are interpolated at the exact sample times: linear on translation, SLERP on rotation. Finally the
    frame changes from camera to ego with camera_to_ego = T_camera_ego (ego pose in the camera frame):
    T_ego_rel = inv(T_camera_ego) @ T_cam_rel @ T_camera_ego.

    Args:
        poses_enu: (N, 4, 4) float64 T_enu_camera at timestamps_us.
        timestamps_us: (N,) ascending int64 µs timestamps; query_timestamp_us must be one of them.
        sample_offsets_s: K offsets in seconds relative to the query time.
        camera_to_ego: (4, 4) float64 T_camera_ego.

    Raises:
        ValueError: query is not a source timestamp, or a sample time lies outside the source pose times (no
        extrapolation).
    """
    query_index = int(np.searchsorted(timestamps_us, query_timestamp_us))
    if query_index >= len(timestamps_us) or timestamps_us[query_index] != query_timestamp_us:
        raise ValueError(f"query timestamp {query_timestamp_us} us is not a source pose timestamp")
    sample_us = query_timestamp_us + np.rint(np.asarray(sample_offsets_s, dtype=np.float64) * MICROSECONDS_PER_SECOND).astype(np.int64)
    if sample_us.min() < timestamps_us[0] or sample_us.max() > timestamps_us[-1]:
        raise ValueError("a sample time is outside the available pose times")
    # Source poses bracketing each sample time: lower = last pose at or before it, upper = next one (same if exact).
    lower = np.searchsorted(timestamps_us, sample_us, side="right") - 1
    upper = np.where(timestamps_us[lower] == sample_us, lower, lower + 1)
    span_us = (timestamps_us[upper] - timestamps_us[lower]).astype(np.float64)
    fraction = np.where(span_us > 0, (sample_us - timestamps_us[lower]) / np.where(span_us > 0, span_us, 1.0), 0.0)
    # Relative poses of the brackets in float64, then interpolate the small relative poses.
    query_inverse = np.linalg.inv(poses_enu[query_index])
    lower_relative = query_inverse @ poses_enu[lower]
    upper_relative = query_inverse @ poses_enu[upper]
    lower_relative[lower == query_index] = np.eye(4)  # the query pose relative to itself is exactly identity
    upper_relative[upper == query_index] = np.eye(4)
    lower_rotation = Rotation.from_matrix(lower_relative[:, :3, :3])
    rotation_step = (lower_rotation.inv() * Rotation.from_matrix(upper_relative[:, :3, :3])).as_rotvec()
    sample_rotation = lower_rotation * Rotation.from_rotvec(fraction[:, None] * rotation_step)  # SLERP
    interpolated = np.tile(np.eye(4), (len(sample_us), 1, 1))
    interpolated[:, :3, :3] = sample_rotation.as_matrix()
    interpolated[:, :3, 3] = (1 - fraction)[:, None] * lower_relative[:, :3, 3] + fraction[:, None] * upper_relative[:, :3, 3]
    return np.linalg.inv(camera_to_ego) @ interpolated @ camera_to_ego


def future_trajectory(poses_enu: np.ndarray, timestamps_us: np.ndarray, query_timestamp_us: int, num_future: int,
                      step_s: float, camera_to_ego: np.ndarray) -> tuple:
    """Future ego-frame trajectory at step_s, 2 * step_s, ... num_future * step_s: (xyz (N,3), rot (N,3,3)) float32."""
    offsets_s = step_s * np.arange(1, num_future + 1)
    relative = relative_poses(poses_enu, timestamps_us, query_timestamp_us, offsets_s, camera_to_ego)
    return relative[:, :3, 3].astype(np.float32), relative[:, :3, :3].astype(np.float32)  # cast last


def ego_history(poses_enu: np.ndarray, timestamps_us: np.ndarray, query_timestamp_us: int, num_history: int,
                step_s: float, camera_to_ego: np.ndarray) -> tuple:
    """Past-only ego history at -(num_history - 1) * step_s ... 0: (xyz (N,3), rot (N,3,3)) float32, last row identity.

    Every sample time is <= the query time, so the interpolation brackets never include a later pose.
    """
    offsets_s = -step_s * np.arange(num_history - 1, -1, -1)
    relative = relative_poses(poses_enu, timestamps_us, query_timestamp_us, offsets_s, camera_to_ego)
    return relative[:, :3, 3].astype(np.float32), relative[:, :3, :3].astype(np.float32)  # cast last


def input_frame_indices(timestamps_us: np.ndarray, query_index: int, offsets_s) -> np.ndarray:
    """(len(offsets_s),) int64 index of the nearest source frame at or before query time + each offset (µs integers).

    Raises:
        ValueError: an offset is after the query (past-only) or no source frame exists at or before the target.
    """
    target_us = timestamps_us[query_index] + np.rint(np.asarray(offsets_s, dtype=np.float64) * MICROSECONDS_PER_SECOND).astype(np.int64)
    if (target_us > timestamps_us[query_index]).any():
        raise ValueError("input frame offsets must not be after the query frame")
    indices = np.searchsorted(timestamps_us, target_us, side="right") - 1
    if (indices < 0).any():
        raise ValueError("no source frame at or before a requested input-frame time")
    return indices.astype(np.int64)
