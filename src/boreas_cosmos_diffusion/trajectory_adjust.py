"""Weather-adjusted (slowed-pace) trajectories for synthetic samples.

Only clear-source labels plus alpha go in; no Boreas adverse data is used.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def alpha_range_for_prompt(synthetic_config: dict, prompt_key: str) -> str:
    """Name of the `alpha_ranges` entry a prompt declares (configs/synthetic.yaml `prompts.<key>.alpha_range`)."""
    return synthetic_config["prompts"][prompt_key]["alpha_range"]


def sample_alpha(trajectory_config: dict, alpha_range_name: str, episode_index: int) -> float:
    """Draw alpha ~ Uniform[alpha_min, alpha_max] for one synthetic episode.

    `trajectory_config` is the parsed configs/trajectory.yaml; callers resolve `alpha_range_name` from the episode's
    prompt via `alpha_range_for_prompt`, so the pace matches what the prompt depicts. The generator is seeded with
    (alpha_seed, episode_index) so each episode's alpha is reproducible and independent of draw order; the seed does
    not include the range, so one episode keeps the same uniform quantile under every range.
    """
    bounds = trajectory_config["alpha_ranges"][alpha_range_name]
    rng = np.random.default_rng([trajectory_config["alpha_seed"], episode_index])
    return float(rng.uniform(bounds["alpha_min"], bounds["alpha_max"]))


def _check_alpha(alpha, batch_shape: tuple) -> np.ndarray:
    """alpha as float64 broadcast to `batch_shape`; raises ValueError outside (0, 1] or if not broadcastable."""
    alpha = np.asarray(alpha, dtype=np.float64)
    if np.any(alpha > 1) or np.any(alpha <= 0):
        raise ValueError("alpha must be in (0, 1]")
    return np.broadcast_to(alpha, batch_shape)


def _bracket(fractional_index: np.ndarray, num_nodes: int) -> tuple:
    """Lower node index and weight of the upper node for fractional indices into a path of `num_nodes` nodes."""
    lower_index = np.clip(np.floor(fractional_index).astype(int), 0, num_nodes - 2)
    return lower_index, fractional_index - lower_index


def _take(path: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Gather path[..., index[..., m], ...] along the node axis (axis -2 for points, -3 for rotations)."""
    extra_axes = path.ndim - index.ndim
    return np.take_along_axis(path, index.reshape(index.shape + (1,) * extra_axes), axis=index.ndim - 1)


def _lerp_path(path: np.ndarray, fractional_index: np.ndarray) -> np.ndarray:
    """Linear interpolation of path (..., N, D) at fractional node indices (..., M)."""
    lower_index, weight = _bracket(fractional_index, path.shape[-2])
    return _take(path, lower_index) * (1 - weight[..., None]) + _take(path, lower_index + 1) * weight[..., None]


def _slerp_path(rotations: np.ndarray, fractional_index: np.ndarray) -> np.ndarray:
    """Geodesic interpolation of rotations (..., N, 3, 3) at fractional node indices (..., M).

    Vectorised slerp: R(w) = R_lower * exp(w * log(R_lower^T R_upper)) with the log taken as a rotation vector.
    """
    lower_index, weight = _bracket(fractional_index, rotations.shape[-3])
    lower = _take(rotations, lower_index)
    upper = _take(rotations, lower_index + 1)
    lower_rotation = Rotation.from_matrix(lower.reshape(-1, 3, 3))
    relative_rotvec = (lower_rotation.inv() * Rotation.from_matrix(upper.reshape(-1, 3, 3))).as_rotvec()
    result = lower_rotation * Rotation.from_rotvec(weight.reshape(-1, 1) * relative_rotvec)
    return result.as_matrix().reshape(lower.shape)


def retime_polyline(points, alpha) -> np.ndarray:
    """Positions after driving the path (..., K, D) at pace alpha: float64 (..., K, D).

    The ego origin is prepended, so path node j is the real position after j steps; the point after k steps at the
    slowed pace is the real path at time alpha*k steps, i.e. the polyline at fractional index alpha*k (k = 1..K; the
    step length cancels). alpha is a scalar or broadcastable to the batch dims points.shape[:-2].
    """
    points = np.asarray(points, dtype=np.float64)
    num_points = points.shape[-2]
    alpha = _check_alpha(alpha, points.shape[:-2])
    path = np.concatenate([np.zeros_like(points[..., :1, :]), points], axis=-2)
    return _lerp_path(path, alpha[..., None] * np.arange(1, num_points + 1))


def adjust_trajectory(waypoints_xyz, waypoints_rot, history_xyz, history_rot, speeds, alpha, step_s):
    """Re-time a real clear-drive trajectory as if driven at pace alpha (alpha <= 1 is slower).

    Shapes: waypoints_xyz (..., 64, 3), waypoints_rot (..., 64, 3, 3), history_xyz (..., 20, 3),
    history_rot (..., 20, 3, 3), speeds (...), alpha scalar or broadcastable to the batch dims (...), step_s the
    0.1 s sample spacing (from configs/data_prep.yaml). Returns the five adjusted arrays, float32.
    Same path, slower pace: speed is multiplied by alpha; the pose at output time t*step is the real pose at time
    alpha*t*step. Future: nodes [origin, wp1..wp64] at fractional index alpha*k. History: nodes h0..h19 sit at
    times (j-19)*step, h19 is the origin, so output pose j is the real past at fractional index 19 + alpha*(j-19).
    Positions interpolate linearly, rotations by slerp; computed in float64. With alpha = 1 the sample
    times coincide with the nodes, so the arrays come back unchanged. step_s only fixes the time unit, which cancels
    in the index arithmetic, so it is validated (positive) but not used numerically.
    """
    if step_s <= 0:
        raise ValueError("step_s must be positive")
    waypoints_xyz = np.asarray(waypoints_xyz, dtype=np.float64)
    waypoints_rot = np.asarray(waypoints_rot, dtype=np.float64)
    history_xyz = np.asarray(history_xyz, dtype=np.float64)
    history_rot = np.asarray(history_rot, dtype=np.float64)
    speeds = np.asarray(speeds, dtype=np.float64)
    alpha = _check_alpha(alpha, speeds.shape)
    # Step 1: future, with the identity rotation at the origin node.
    num_future = waypoints_xyz.shape[-2]
    future_path_xyz = np.concatenate([np.zeros_like(waypoints_xyz[..., :1, :]), waypoints_xyz], axis=-2)
    identity = np.broadcast_to(np.eye(3), waypoints_rot[..., :1, :, :].shape)
    future_path_rot = np.concatenate([identity, waypoints_rot], axis=-3)
    future_index = alpha[..., None] * np.arange(1, num_future + 1)
    # Step 2: history, last node is the query-time origin.
    num_history = history_xyz.shape[-2]
    history_index = (num_history - 1) + alpha[..., None] * (np.arange(num_history) - (num_history - 1))
    return (
        _lerp_path(future_path_xyz, future_index).astype(np.float32),
        _slerp_path(future_path_rot, future_index).astype(np.float32),
        _lerp_path(history_xyz, history_index).astype(np.float32),
        _slerp_path(history_rot, history_index).astype(np.float32),
        (speeds * alpha).astype(np.float32),
    )
