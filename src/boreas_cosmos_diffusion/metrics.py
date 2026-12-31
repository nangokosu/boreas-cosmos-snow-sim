"""Open-loop waypoint metrics, episode block bootstrap and the derived study formulas (all pure numpy).

Waypoint arrays are (N, K, 2) in metres, last axis [forward, left]. Settings come from ``configs/eval.yaml``
(see ``load_eval_config``); nothing here reads test data.
"""
from pathlib import Path

import numpy as np
import yaml

FORWARD_AXIS = 0  # waypoint component order [forward, left]
LEFT_AXIS = 1
CI_TAIL_PERCENT_SCALE = 100.0  # percentiles are expressed in percent
STEP_FLOAT_GUARD = 1e-9  # keeps products like 1.0 s * 5 Hz from floor/ceil-ing across an integer step
EVAL_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "eval.yaml"


def load_eval_config(path=EVAL_CONFIG_PATH):
    """Read ``configs/eval.yaml`` (config boundary)."""
    with open(path) as config_file:
        return yaml.safe_load(config_file)


def step_errors(prediction, target):
    """Euclidean error per frame and waypoint step: sqrt(dforward^2 + dleft^2), shape (N, K)."""
    return np.linalg.norm(prediction - target, axis=-1)


def ade(errors):
    """Average displacement error: mean over frames and steps."""
    return float(np.mean(errors))


def fde(errors):
    """Final displacement error: mean over frames of the last step's error."""
    return float(np.mean(errors[:, -1]))


def error_at_horizon(errors, horizon_seconds, target_hz):
    """Mean error at time ``horizon_seconds``; step k sits at k / target_hz s (1-based, so index k-1).

    A horizon between two steps (0.5 s -> step 2.5) is the mean of the floor and ceil steps' errors,
    as documented in configs/eval.yaml.
    """
    step_position = horizon_seconds * target_hz
    lower_step = int(np.floor(step_position + STEP_FLOAT_GUARD))
    upper_step = int(np.ceil(step_position - STEP_FLOAT_GUARD))
    return float(np.mean(errors[:, [lower_step - 1, upper_step - 1]]))


def ade_longitudinal(prediction, target):
    """Mean absolute forward error over frames and steps."""
    return float(np.mean(np.abs(prediction - target)[..., FORWARD_AXIS]))


def ade_lateral(prediction, target):
    """Mean absolute left error over frames and steps."""
    return float(np.mean(np.abs(prediction - target)[..., LEFT_AXIS]))


def constant_velocity(speeds_mps, target_hz, step_count):
    """Baseline: forward = speed * k / target_hz, left = 0, k = 1..step_count (required); shape (N, step_count, 2)."""
    step_times = np.arange(1, step_count + 1) / target_hz
    waypoints = np.zeros((len(speeds_mps), step_count, 2))
    waypoints[..., FORWARD_AXIS] = np.asarray(speeds_mps)[:, None] * step_times[None, :]
    return waypoints


def curve_mask(target, curve_min_lateral_m):
    """True where |left| at the final ground-truth waypoint exceeds the threshold."""
    return np.abs(target[:, -1, LEFT_AXIS]) > curve_min_lateral_m


def speed_bin_index(speeds_mps, stopped_max_speed_mps, speed_bin_edges_mps):
    """Bin id per frame: 0 stopped (<= stopped max), then one more per edge (slow, urban, fast)."""
    return np.digitize(speeds_mps, [stopped_max_speed_mps, *speed_bin_edges_mps], right=True)


# ---- Path error and pace ratio ----
def drop_short_steps(path, min_chord_m):
    """``path`` (K, 2) -> (K', 2): the first point, then each point at least ``min_chord_m`` from the last kept one.

    Removes standstill pose jitter, whose random direction would otherwise steer the path's extension.
    """
    kept_indices = [0]
    for point_index in range(1, len(path)):
        if np.linalg.norm(path[point_index] - path[kept_indices[-1]]) >= min_chord_m:
            kept_indices.append(point_index)
    return path[kept_indices]


def _project_on_path(points, path):
    """(distance to path, arc length of the closest path point) per point of one frame.

    ``path`` (K, 2) starts at the origin; past its end it continues as a ray along its last non-zero segment.
    """
    starts, steps = path[:-1], np.diff(path, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    directions = np.divide(steps, lengths[:, None], out=np.zeros_like(steps), where=lengths[:, None] > 0)
    moving = np.flatnonzero(lengths > 0)
    ray_direction = directions[moving[-1]] if len(moving) else np.zeros(2)
    # one candidate per segment plus the ray: starts, unit directions, allowed length and arc length at the start
    starts = np.vstack([starts, path[-1]])
    directions = np.vstack([directions, ray_direction])
    limits = np.append(lengths, np.inf)
    arc_at_start = np.concatenate([[0.0], np.cumsum(lengths)])
    offsets = points[:, None, :] - starts[None, :, :]
    along = np.clip(np.sum(offsets * directions[None], axis=-1), 0.0, limits)  # closest position along each candidate
    distances = np.linalg.norm(offsets - along[..., None] * directions[None], axis=-1)
    closest = np.argmin(distances, axis=1)
    point_rows = np.arange(len(points))
    return distances[point_rows, closest], arc_at_start[closest] + along[point_rows, closest]


def path_frame_errors(prediction_points, target_path, target_points, min_path_length_m, min_chord_m):
    """Per-frame ``path_error`` (mean cross-track distance, m), ``plan_progress`` and ``human_progress`` (m along the
    human's path, last scored point). NaN where the human path is shorter than ``min_path_length_m`` (no direction).
    The path is cleaned with ``drop_short_steps(path, min_chord_m)`` first."""
    frame_count = len(target_path)
    names = ("path_error", "plan_progress", "human_progress")
    result = {name: np.full(frame_count, np.nan) for name in names}
    origin = np.zeros(2)
    for frame_index in range(frame_count):
        path = drop_short_steps(np.vstack([origin, np.asarray(target_path[frame_index], dtype=np.float64)]), min_chord_m)
        if np.linalg.norm(np.diff(path, axis=0), axis=1).sum() < min_path_length_m:
            continue
        distances, plan_arc = _project_on_path(np.asarray(prediction_points[frame_index], dtype=np.float64), path)
        _, human_arc = _project_on_path(np.asarray(target_points[frame_index], dtype=np.float64), path)
        result["path_error"][frame_index] = distances.mean()
        result["plan_progress"][frame_index] = plan_arc[-1]
        result["human_progress"][frame_index] = human_arc[-1]
    return result


def pace_ratio(plan_progress, human_progress):
    """sum(plan progress) / sum(human progress) over frames that have a path; NaN when the human never advanced."""
    has_path = np.isfinite(human_progress)  # a NaN plan on a frame with a path stays NaN instead of being skipped
    human_total = np.sum(human_progress[has_path])
    return float(np.sum(plan_progress[has_path]) / human_total) if human_total > 0 else float("nan")


def mean_path_error(frame_errors):
    """Mean path error over frames that have a path; NaN (never 0) when none has."""
    path_error = frame_errors["path_error"][np.isfinite(frame_errors["human_progress"])]
    return float(path_error.mean()) if len(path_error) else float("nan")


# ---- Derived formulas (scalars or equal-shaped arrays, so they also run on bootstrap draws) ----
def gap(adverse_ade, clear_ade):
    """Weather gap on one test segment: ADE_adverse - ADE_clear."""
    return adverse_ade - clear_ade


def segment_penalty(heldout_segment_ade, train_segment_ade):
    """ADE_held-out-segment test - ADE_train-segment test for the same experiment and weather."""
    return heldout_segment_ade - train_segment_ade


def snow_specific_gain(model_snow_ade, baseline_snow_ade, model_clear_ade, baseline_clear_ade):
    """(model - baseline) on snow minus (model - baseline) on clear; negative = snow-specific improvement."""
    return (model_snow_ade - baseline_snow_ade) - (model_clear_ade - baseline_clear_ade)


def clear_regression(model_clear_ade, baseline_clear_ade):
    """Forgetting: model clear ADE - baseline clear ADE; positive = worse on clear."""
    return model_clear_ade - baseline_clear_ade


def first_significant_dose(doses, gain_ci_low):
    """First dose (``doses`` ascending) whose gain CI lower bound is > 0, else None.

    gain = ADE_sim-adj - ADE_dose, so a positive lower bound means the dose beats sim-adj.
    """
    for dose, ci_low in zip(doses, gain_ci_low):
        if ci_low > 0.0:
            return dose
    return None


def place_reliance_gap(shuffled_ade, ordered_ade):
    """ADE with images shuffled across frames minus ADE with the true images."""
    return shuffled_ade - ordered_ade


def derangement(count, seed):
    """Seeded permutation of range(count) with no fixed point (one random cycle); needs count >= 2."""
    if count < 2:
        raise ValueError(f"a derangement needs count >= 2, got {count}")
    cycle_order = np.random.default_rng(seed).permutation(count)
    permutation = np.empty(count, dtype=np.int64)
    # each element of the cycle maps to the next one, so nothing maps to itself
    permutation[cycle_order] = np.roll(cycle_order, -1)
    return permutation


def waypoint_metrics(prediction_primary, target_primary, prediction_full, target_full, primary_hz):
    """metrics.csv error columns: ADE, FDE, ADE_<h>s per horizon, lateral/longitudinal on the primary arrays,
    ADE_6.4s / FDE_6.4s on the full arrays. ``primary_hz`` is the waypoint rate of the primary arrays.
    path_error / pace_ratio at both horizons use the full target as the reference path."""
    primary_errors = step_errors(prediction_primary, target_primary)
    full_errors = step_errors(prediction_full, target_full)
    row = {"ADE": ade(primary_errors), "FDE": fde(primary_errors)}
    config = load_eval_config()
    for horizon_seconds in config["horizon_breakdown_seconds"]:
        row[f"ADE_{horizon_seconds:g}s"] = error_at_horizon(primary_errors, horizon_seconds, primary_hz)
    row["ADE_lateral"] = ade_lateral(prediction_primary, target_primary)
    row["ADE_longitudinal"] = ade_longitudinal(prediction_primary, target_primary)
    row["ADE_6.4s"] = ade(full_errors)
    row["FDE_6.4s"] = fde(full_errors)
    for suffix, prediction, target in (("", prediction_primary, target_primary), ("_6.4s", prediction_full, target_full)):
        frame_errors = path_frame_errors(prediction, target_full, target, config["path_min_length_m"],
                                         config["path_min_chord_m"])
        row[f"path_error{suffix}"] = mean_path_error(frame_errors)
        row[f"pace_ratio{suffix}"] = pace_ratio(frame_errors["plan_progress"], frame_errors["human_progress"])
    # one count for both horizons: the reference path is the same
    row["num_path_frames"] = int(np.isfinite(frame_errors["human_progress"]).sum())
    return row


# ---- Episode block bootstrap ----
def bootstrap_cell_means(cells, resamples, seed):
    """Bootstrap the frame-mean of each cell by resampling whole episodes.

    ``cells``: name -> (episode_ids per frame, value per frame). Resampled mean = sum of drawn episodes' value
    sums / sum of their frame counts. Cells holding the same episode set share one draw per resample (paired, so
    every formula combining them is bootstrapped jointly); draws come from ``default_rng([seed, group_index])``.
    Returns name -> (resamples,) array.
    """
    draws_by_group = {}
    group_order = []
    draws_by_cell = {}
    for name, (episode_ids, values) in cells.items():
        unique_ids, frame_to_episode = np.unique(episode_ids, return_inverse=True)
        if not len(unique_ids):  # no countable frame in this cell: NaN, never 0
            draws_by_cell[name] = np.full(resamples, np.nan)
            continue
        group_key = np.asarray(unique_ids, dtype=np.int64).tobytes()
        if group_key not in draws_by_group:
            rng = np.random.default_rng([seed, len(group_order)])
            draws_by_group[group_key] = rng.integers(0, len(unique_ids), size=(resamples, len(unique_ids)))
            group_order.append(group_key)
        episode_sums = np.bincount(frame_to_episode, weights=values, minlength=len(unique_ids))
        episode_counts = np.bincount(frame_to_episode, minlength=len(unique_ids))
        drawn = draws_by_group[group_key]
        draws_by_cell[name] = episode_sums[drawn].sum(axis=1) / episode_counts[drawn].sum(axis=1)
    return draws_by_cell


def _confidence_interval(draws, ci_level):
    """Percentile interval of bootstrap draws at ``ci_level``."""
    tail_percent = (1.0 - ci_level) / 2.0 * CI_TAIL_PERCENT_SCALE
    return (float(np.percentile(draws, tail_percent)), float(np.percentile(draws, CI_TAIL_PERCENT_SCALE - tail_percent)))


def summarize_formula(cell_draws, cell_points, formula, ci_level=0.95):
    """Point value + percentile CI of ``formula(values_dict)`` from joint draws.

    ``defined`` is always True here; a caller may override it. Returns value, ci_low, ci_high, defined.
    """
    ci_low, ci_high = _confidence_interval(formula(cell_draws), ci_level)
    return {"value": float(formula(cell_points)), "ci_low": ci_low, "ci_high": ci_high, "defined": True}
