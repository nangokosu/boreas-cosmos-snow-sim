"""Refuse closed-loop rollouts that do not show the policy driving."""

from itertools import combinations
from pathlib import Path

import numpy as np
import yaml

from boreas_cosmos_diffusion.waypoints import MICROSECONDS_PER_SECOND
from closed_loop_metrics import require_finite

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def heading_rad(track: np.ndarray, min_chord_m: float, start_heading_rad: float) -> float:
    """Heading at the last position of `track`: the direction from the latest position at least min_chord_m away."""
    chords = track[-1] - track[:-1]
    far = np.flatnonzero(np.linalg.norm(chords, axis=1) >= min_chord_m)
    return np.arctan2(chords[far[-1], 1], chords[far[-1], 0]) if far.size else start_heading_rad


def seconds_since_policy_start(rollout: dict, field_name: str) -> np.ndarray:
    """A timestamp field as float seconds from policy_start_us (int64 subtraction first keeps the precision)."""
    return (np.asarray(rollout[field_name], dtype=np.int64) - rollout["policy_start_us"]) / MICROSECONDS_PER_SECOND


def positions_at(times_s, sample_s: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """(x, y) positions linearly interpolated at times_s; output shape = times_s shape + (2,)."""
    return np.stack([np.interp(times_s, sample_s, positions[:, axis]) for axis in range(2)], axis=-1)


def into_ego_frames(world_xy: np.ndarray, headings) -> np.ndarray:
    """Rotate world displacements (Q, ..., 2) into the ego frame of each of the Q headings."""
    angles = np.reshape(headings, (-1,) + (1,) * (world_xy.ndim - 2))
    cosines, sines = np.cos(angles), np.sin(angles)
    return np.stack([cosines * world_xy[..., 0] + sines * world_xy[..., 1],
                     cosines * world_xy[..., 1] - sines * world_xy[..., 0]], axis=-1)


def difference_and_scale(first_xy: np.ndarray, second_xy: np.ndarray, min_motion_m: float) -> tuple:
    """(|first - second|, larger of the two lengths) per displacement; both 0 where neither reaches min_motion_m."""
    larger = np.maximum(np.linalg.norm(first_xy, axis=-1), np.linalg.norm(second_xy, axis=-1))
    moving = larger >= min_motion_m
    return np.linalg.norm(first_xy - second_xy, axis=-1) * moving, larger * moving


def driven_queries(rollout: dict, ego: np.ndarray, ego_s: np.ndarray, start_heading_rad: float, last_query_s: float,
                   min_chord_m: float) -> tuple:
    """(indices, times, ego positions, headings) of the policy-driven queries up to last_query_s."""
    query_s = seconds_since_policy_start(rollout, "query_timestamps_us")
    usable = np.flatnonzero((query_s >= 0) & (query_s <= last_query_s))
    if not usable.size:
        raise ValueError(f"rollout {rollout['run_key']}/{rollout['scene_id']} has no query that can be checked")
    positions = positions_at(query_s[usable], ego_s, ego)
    # Positions before each query, plus the query position itself, give its heading.
    headings = [heading_rad(np.vstack([ego[ego_s < query_time_s], position]), min_chord_m, start_heading_rad)
                for query_time_s, position in zip(query_s[usable], positions)]
    return usable, query_s[usable], positions, np.array(headings)


def horizon_errors(rollout: dict, ego, ego_s, human, human_s, start_heading_rad: float, config: dict,
                   plan_step_s: float) -> dict:
    """The car's motion over the tracking horizon against its plan and against the recording's motion at those times.

    All in the car's frame at the query, so a difference along the path counts as much as a sideways one. Motion is
    a displacement, so a constant offset from the recording does not show.
    tracking_fraction: summed |actual - planned| over the summed larger of the two, all queries.
    Over the queries the recording covers, each a summed difference over the summed larger of the two displacements:
    recording_fraction for actual against recorded, plan_departure for planned against recorded.
    """
    horizon_s, min_motion_m = config["tracking_horizon_s"], config["heading_min_chord_m"]
    usable, query_s, positions, headings = driven_queries(rollout, ego, ego_s, start_heading_rad,
                                                          ego_s[-1] - horizon_s, min_motion_m)
    actual = into_ego_frames(positions_at(query_s + horizon_s, ego_s, ego) - positions, headings)
    recorded = into_ego_frames(positions_at(query_s + horizon_s, human_s, human)
                               - positions_at(query_s, human_s, human), headings)
    plans = np.asarray(rollout["planned_xy"], dtype=np.float64)[usable]
    plan_s = plan_step_s * np.arange(plans.shape[1] + 1)  # the plan starts at the car: (0, 0) at time 0
    planned = np.stack([positions_at(horizon_s, plan_s, np.vstack([np.zeros(2), plan])) for plan in plans])
    difference_m, scale_m = difference_and_scale(actual, planned, min_motion_m)
    covered = query_s + horizon_s <= human_s[-1] + plan_step_s / 2
    departure_m, departure_scale_m = difference_and_scale(planned[covered], recorded[covered], min_motion_m)
    copy_m, copy_scale_m = difference_and_scale(actual[covered], recorded[covered], min_motion_m)
    return {"tracking_fraction": share(difference_m.sum(), scale_m.sum()),
            "recording_fraction": share(copy_m.sum(), copy_scale_m.sum()),
            "plan_departure": share(departure_m.sum(), departure_scale_m.sum())}


def share(part_m: float, whole_m: float) -> float:
    """part / whole, 0 when nothing moved."""
    return float(part_m / whole_m) if whole_m > 0 else 0.0


def plan_departure_from_recording(rollout: dict, ego, ego_s, human, human_s, start_heading_rad: float, config: dict,
                                  plan_step_s: float) -> float:
    """Largest share, over the plan's look-ahead times, by which the plans differ from the recorded future.

    Per look-ahead time: summed |plan - recording| over the queries, over the summed larger displacement. Taking the
    worst look-ahead lets a late bend count as much as an early slowdown.
    """
    min_motion_m = config["heading_min_chord_m"]
    usable, query_s, positions, headings = driven_queries(rollout, ego, ego_s, start_heading_rad, human_s[-1],
                                                          min_motion_m)
    plans = np.asarray(rollout["planned_xy"], dtype=np.float64)[usable]
    future_s = query_s[:, None] + plan_step_s * np.arange(1, plans.shape[1] + 1)
    recorded = into_ego_frames(positions_at(future_s, human_s, human) - positions[:, None, :], headings)
    difference_m, scale_m = difference_and_scale(plans, recorded, min_motion_m)
    covered = future_s <= human_s[-1] + plan_step_s / 2  # half a step absorbs timestamp rounding
    difference_m, scale_m = (difference_m * covered).sum(axis=0), (scale_m * covered).sum(axis=0)
    return float(np.max(difference_m[scale_m > 0] / scale_m[scale_m > 0], initial=0.0))


def check_car_is_driven_by_plan(rollout: dict, config: dict, plan_step_s: float, max_tracking_error_fraction: float):
    """Raise ValueError if the car does not follow its plan, or copies the recording while its plan departs."""
    name = f"{rollout['run_key']}/{rollout['scene_id']}"
    origin = np.asarray(rollout["human_xy"], dtype=np.float64)[0]  # float64, relative positions from here on
    human = np.asarray(rollout["human_xy"], dtype=np.float64) - origin
    ego = np.asarray(rollout["ego_xy"], dtype=np.float64) - origin
    human_s = seconds_since_policy_start(rollout, "human_timestamps_us")
    ego_s = seconds_since_policy_start(rollout, "ego_timestamps_us")
    moves = human[1:] - human[0]
    first_move = moves[np.argmax(np.linalg.norm(moves, axis=1) >= config["heading_min_chord_m"])]
    start_heading = np.arctan2(first_move[1], first_move[0])

    errors = horizon_errors(rollout, ego, ego_s, human, human_s, start_heading, config, plan_step_s)
    if errors["tracking_fraction"] > max_tracking_error_fraction:
        raise ValueError(f"{name}: the car does not follow its plan (error {errors['tracking_fraction']:.3f} > "
                         f"{max_tracking_error_fraction}); is it replaying the recording?")
    # A small change of pace stays under the tracking threshold, but a copying car still moves exactly as recorded.
    departure_limit = config["max_replay_plan_departure_fraction"]
    if (errors["plan_departure"] > departure_limit
            and errors["recording_fraction"] < config["max_replay_motion_fraction"]):
        raise ValueError(f"{name}: the car drives the recording rather than its plan (its motion is off the recording's "
                         f"by {errors['recording_fraction']:.4f} while the plan departs by "
                         f"{errors['plan_departure']:.3f})")
    # A plan that only departs beyond the horizon looks the same there; then only an exact copy gives the car away.
    gap_m = np.linalg.norm(ego[ego_s >= 0] - positions_at(ego_s[ego_s >= 0], human_s, human), axis=1)
    if gap_m.max() <= config["replay_position_tolerance_m"]:
        departure = plan_departure_from_recording(rollout, ego, ego_s, human, human_s, start_heading, config,
                                                  plan_step_s)
        if departure > departure_limit:
            raise ValueError(f"{name}: the car replays the recording although its plan departs from it "
                             f"(by {departure:.3f} > {departure_limit})")


def common_times(first: dict, second: dict, time_field: str) -> tuple:
    """(times_us, rows in first, rows in second) of the times from policy_start_us on that both rollouts have."""
    common_us, first_rows, second_rows = np.intersect1d(first[time_field], second[time_field], return_indices=True)
    driven = common_us >= first["policy_start_us"]
    return common_us[driven].astype(np.int64), first_rows[driven], second_rows[driven]


def identical_at_common_times(first: dict, second: dict, field_name: str, time_field: str) -> bool:
    """True when the field is equal at every common driven time.

    No common time (for ego positions, also only the start) is no evidence.
    """
    common_us, first_rows, second_rows = common_times(first, second, time_field)
    if time_field == "ego_timestamps_us":  # the position at the policy start is the shared recorded warm-up
        later = common_us > first["policy_start_us"]
        first_rows, second_rows = first_rows[later], second_rows[later]
    return bool(first_rows.size) and np.array_equal(np.asarray(first[field_name])[first_rows],
                                                    np.asarray(second[field_name])[second_rows])


def same_images_while_apart(first: dict, second: dict, min_apart_m: float) -> bool:
    """True when, at the common query times where the two cars are apart, every pair of camera images is identical."""
    common_us, first_rows, second_rows = common_times(first, second, "query_timestamps_us")
    origin = np.asarray(first["human_xy"], dtype=np.float64)[0]
    positions = []
    for rollout in (first, second):
        times_s = (common_us - rollout["policy_start_us"]) / MICROSECONDS_PER_SECOND
        positions.append(positions_at(times_s, seconds_since_policy_start(rollout, "ego_timestamps_us"),
                                      np.asarray(rollout["ego_xy"], dtype=np.float64) - origin))
    apart = np.flatnonzero(np.linalg.norm(positions[0] - positions[1], axis=1) >= min_apart_m)
    return bool(apart.size) and all(first["image_sha256"][first_rows[row]] == second["image_sha256"][second_rows[row]]
                                    for row in apart)


def validate_rollouts(rollouts, base_model_sha256=None, max_tracking_error_fraction=None) -> None:
    """Raise unless every rollout ran a distinct merged adapter whose plans moved its own car and camera.

    max_tracking_error_fraction defaults to configs/closed_loop.yaml.

    Raises:
        ValueError: unmerged, base-model or shared adapter; two run_keys with the same plans, driving or images on a
        scene; or a car that does not follow its own plan.
    """
    config = yaml.safe_load((CONFIG_DIR / "closed_loop.yaml").read_text())["rollout_checks"]
    plan_step_s = yaml.safe_load((CONFIG_DIR / "data_prep.yaml").read_text())["preprocess"]["trajectory_step_s"]
    if max_tracking_error_fraction is None:
        max_tracking_error_fraction = config["max_tracking_error_fraction"]

    run_key_by_adapter, adapter_by_pick = {}, {}
    for rollout in rollouts:
        run_key, adapter = rollout["run_key"], rollout["adapter_sha256"]
        require_finite(ego_xy=rollout["ego_xy"], planned_xy=rollout["planned_xy"], human_xy=rollout["human_xy"])
        if not rollout["adapter_merged"] or not adapter or adapter == base_model_sha256:
            raise ValueError(f"{run_key}: the adapter is not merged, has no hash, or is the base model")
        if run_key_by_adapter.setdefault(adapter, run_key) != run_key:
            raise ValueError(f"{run_key} and {run_key_by_adapter[adapter]} loaded the same adapter")
        if adapter_by_pick.setdefault((run_key, rollout["selection"]), adapter) != adapter:
            raise ValueError(f"{run_key} ({rollout['selection']}) loaded two different adapters")
        check_car_is_driven_by_plan(rollout, config, plan_step_s, max_tracking_error_fraction)

    for first, second in combinations(rollouts, 2):
        if first["scene_id"] != second["scene_id"] or first["run_key"] == second["run_key"]:
            continue
        pair = f"{first['run_key']} and {second['run_key']} on {first['scene_id']}"
        for field_name, time_field in (("planned_xy", "query_timestamps_us"), ("ego_xy", "ego_timestamps_us")):
            if identical_at_common_times(first, second, field_name, time_field):
                raise ValueError(f"{pair}: identical {field_name}")
        if same_images_while_apart(first, second, config["heading_min_chord_m"]):
            raise ValueError(f"{pair}: the cars drove apart but saw identical images")
