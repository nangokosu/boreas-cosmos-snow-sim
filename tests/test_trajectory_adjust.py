"""Acceptance tests for trajectory_adjust."""
import numpy as np
from scipy.spatial.transform import Rotation

from boreas_cosmos_diffusion.trajectory_adjust import adjust_trajectory, sample_alpha

STEP_S = 0.1  # unused numerically by adjust_trajectory; passed as a caller would from data_prep.yaml
NUM_FUTURE = 64
NUM_HISTORY = 20
SPEED_MPS = 5.0
YAW_RATE_RADPS = 0.2  # curved test path: constant yaw rate
ORTHONORMAL_ATOL = 1e-5
ON_PATH_ATOL_M = 1e-4


def _make_sample(speed_mps: float, yaw_rate_radps: float):
    """Unicycle path in the query ego frame: future t = 1..64 steps, history t = -19..0 steps (last = origin)."""
    def pose(time_s: np.ndarray):
        yaw = yaw_rate_radps * time_s
        if yaw_rate_radps == 0:
            xyz = np.stack([speed_mps * time_s, 0 * time_s, 0 * time_s], axis=-1)
        else:
            radius = speed_mps / yaw_rate_radps
            xyz = np.stack([radius * np.sin(yaw), radius * (1 - np.cos(yaw)), 0 * time_s], axis=-1)
        return xyz, Rotation.from_rotvec(np.stack([0 * yaw, 0 * yaw, yaw], axis=-1)).as_matrix()
    future_xyz, future_rot = pose(STEP_S * np.arange(1, NUM_FUTURE + 1))
    history_xyz, history_rot = pose(STEP_S * (np.arange(NUM_HISTORY) - (NUM_HISTORY - 1)))
    return future_xyz, future_rot, history_xyz, history_rot


def _distance_to_polyline(points: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    """Distance of each point to the nearest segment of the polyline."""
    starts, ends = polyline[:-1], polyline[1:]
    segment = ends - starts
    offset = points[:, None, :] - starts[None]
    fraction = np.clip((offset * segment).sum(-1) / (segment * segment).sum(-1), 0, 1)
    nearest = starts[None] + fraction[..., None] * segment[None]
    return np.linalg.norm(points[:, None, :] - nearest, axis=-1).min(axis=1)


def test_alpha_one_is_identity():
    sample = _make_sample(SPEED_MPS, YAW_RATE_RADPS)
    outputs = adjust_trajectory(*sample, SPEED_MPS, 1.0, STEP_S)
    for output, original in zip(outputs[:4], sample):
        np.testing.assert_allclose(output, original, atol=1e-6)
    np.testing.assert_allclose(outputs[4], SPEED_MPS)


def test_constant_speed_straight_line_scales_by_alpha():
    alpha = 0.6
    future_xyz, future_rot, history_xyz, history_rot = _make_sample(SPEED_MPS, 0.0)
    new_future, _, new_history, _, new_speed = adjust_trajectory(
        future_xyz, future_rot, history_xyz, history_rot, SPEED_MPS, alpha, STEP_S)
    np.testing.assert_allclose(new_future, alpha * future_xyz, atol=1e-5)
    np.testing.assert_allclose(new_history, alpha * history_xyz, atol=1e-5)
    np.testing.assert_allclose(new_speed, alpha * SPEED_MPS, atol=1e-6)


def test_output_lies_on_input_polylines_with_batch_alpha_and_valid_rotations():
    sample = _make_sample(SPEED_MPS, YAW_RATE_RADPS)
    batch = [np.stack([array] * 2) for array in sample]
    alphas = np.array([0.7, 0.93])
    new_future, new_future_rot, new_history, new_history_rot, _ = adjust_trajectory(
        *batch, np.full(2, SPEED_MPS), alphas, STEP_S)
    future_polyline = np.concatenate([np.zeros((1, 3)), sample[0]])
    for batch_index in range(2):
        assert _distance_to_polyline(new_future[batch_index].astype(np.float64), future_polyline).max() < ON_PATH_ATOL_M
        assert _distance_to_polyline(new_history[batch_index].astype(np.float64), sample[2]).max() < ON_PATH_ATOL_M
    for rotations in (new_future_rot, new_history_rot):
        rotations = rotations.astype(np.float64)
        np.testing.assert_allclose(rotations @ np.swapaxes(rotations, -1, -2), np.broadcast_to(np.eye(3), rotations.shape), atol=ORTHONORMAL_ATOL)
        np.testing.assert_allclose(np.linalg.det(rotations), 1.0, atol=ORTHONORMAL_ATOL)
    config = {"alpha_ranges": {"snow_storm": {"alpha_min": 0.6, "alpha_max": 0.75}}, "alpha_seed": 0}
    draws = [sample_alpha(config, "snow_storm", episode_index) for episode_index in range(50)]
    assert all(0.6 <= value <= 0.75 for value in draws)
    assert draws == [sample_alpha(config, "snow_storm", episode_index) for episode_index in range(50)]
