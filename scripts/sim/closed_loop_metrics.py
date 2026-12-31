"""Closed-loop route metrics."""

from pathlib import Path

import numpy as np
import yaml

from boreas_cosmos_diffusion.metrics import drop_short_steps
from boreas_cosmos_diffusion.waypoints import MICROSECONDS_PER_SECOND

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "closed_loop.yaml"
ROUTE_END_TOLERANCE_M = 1e-6  # float noise of projecting the last recorded point onto its own path
# Which kind a car's contact is when several share one time: the order of AlpaSim's CollisionScorer if/elif chain
# (eval/scorers/collision.py), which calls a box on both bumpers "front" and a box on the rear and a side "rear".
CONTACT_PRECEDENCE = ("front", "rear", "lateral")


def require_finite(**arrays) -> None:
    """Raise ValueError naming the first array that holds a NaN or infinity (NaN compares False everywhere)."""
    for name, values in arrays.items():
        if not np.all(np.isfinite(np.asarray(values, dtype=np.float64))):
            raise ValueError(f"{name} holds non-finite values")


def project_onto_path(points_xy: np.ndarray, path_xy: np.ndarray, path_arc_m: np.ndarray) -> tuple:
    """(arc length, sideways distance) of each point's nearest place on the path, extended by a ray past its end."""
    segments = np.diff(path_xy, axis=0)
    lengths = np.diff(path_arc_m)
    offsets = points_xy[:, None, :] - path_xy[None, :-1, :]
    fractions = np.clip(np.sum(offsets * segments, axis=2) / lengths**2, 0.0, None)
    fractions[:, :-1] = np.minimum(fractions[:, :-1], 1.0)  # only the last segment continues as a ray
    distances = np.linalg.norm(offsets - fractions[..., None] * segments, axis=2)
    nearest = np.argmin(distances, axis=1)
    rows = np.arange(len(points_xy))
    return path_arc_m[nearest] + fractions[rows, nearest] * lengths[nearest], distances[rows, nearest]


def from_policy_start(times_s: np.ndarray, points_xy: np.ndarray) -> tuple:
    """(times, positions) from the policy start (time 0) on, the position at the start interpolated."""
    start_xy = [np.interp(0.0, times_s, points_xy[:, axis]) for axis in range(2)]
    return np.concatenate([[0.0], times_s[times_s > 0]]), np.vstack([start_xy, points_xy[times_s > 0]])


def distance_by(window_end_s: float, times_s: np.ndarray, along_m: np.ndarray) -> float:
    """Route distance covered from the first sample to window_end_s, never counting backwards."""
    furthest_m = np.maximum.accumulate(along_m)
    return float(np.interp(window_end_s, times_s, furthest_m) - furthest_m[0])


def first_at_fault_collision(contacts, at_fault_contacts, policy_start_us) -> tuple | None:
    """(timestamp_us, car id) of the earliest collision we caused, or None.

    contacts holds (timestamp_us, car id, kind) in any order, kind in CONTACT_PRECEDENCE. Cars replay the recording
    and do not see us, so each car is judged by its own first contact only: one that starts at our rear is ignored
    from then on (it drives through us). A car whose first contact is before policy_start_us is ignored too:
    it was already overlapping us before the policy drove.
    """
    first_contacts = {}
    for timestamp_us, car_id, kind in sorted(contacts, key=lambda row: (row[0], CONTACT_PRECEDENCE.index(row[2]))):
        first_contacts.setdefault(car_id, (timestamp_us, kind))
    return min(((timestamp_us, car_id) for car_id, (timestamp_us, kind) in first_contacts.items()
                if kind in at_fault_contacts and timestamp_us >= policy_start_us), default=None)


def first_at_fault_collision_us(contacts, at_fault_contacts, policy_start_us) -> int | None:
    """Time of first_at_fault_collision, or None."""
    collision = first_at_fault_collision(contacts, at_fault_contacts, policy_start_us)
    return None if collision is None else collision[0]


def impact_speed_mps(contacts, footprints, at_fault_contacts, policy_start_us) -> float | None:
    """Speed of the car we hit relative to ours (box centres) over the last step before the first at-fault contact.

    footprints is {timestamp_us: (our footprint, {car id: footprint})}, a footprint being (K, 2) corner points.
    None without an at-fault contact, or when the car was not there for a whole step before it.
    """
    collision = first_at_fault_collision(contacts, at_fault_contacts, policy_start_us)
    if collision is None:
        return None
    contact_us, car_id = collision
    step_us = [time_us for time_us in sorted(footprints) if time_us < contact_us][-2:]
    if len(step_us) < 2 or any(car_id not in footprints[time_us][1] for time_us in step_us):
        return None
    offsets = [np.mean(footprints[time_us][1][car_id], axis=0) - np.mean(footprints[time_us][0], axis=0)
               for time_us in step_us]
    return float(np.linalg.norm(offsets[1] - offsets[0]) * MICROSECONDS_PER_SECOND / (step_us[1] - step_us[0]))


def edge_normals(polygon: np.ndarray) -> np.ndarray:
    """Unit normals of a polygon's edges, repeated points skipped."""
    edges = np.roll(polygon, -1, axis=0) - polygon
    lengths = np.linalg.norm(edges, axis=1)
    return edges[lengths > 0][:, ::-1] * [1.0, -1.0] / lengths[lengths > 0, None]


def convex_overlap(first: np.ndarray, second: np.ndarray) -> bool:
    """Whether two convex polygons (K, 2) overlap: no edge normal of either separates them."""
    normals = np.vstack([edge_normals(first), edge_normals(second)])
    first_extent, second_extent = first @ normals.T, second @ normals.T
    return bool(np.all((first_extent.max(axis=0) >= second_extent.min(axis=0))
                       & (second_extent.max(axis=0) >= first_extent.min(axis=0))))


def car_in_path(cars, path_xy, path_arc_m, from_arc_m, to_arc_m, width_m) -> bool:
    """Whether any car footprint overlaps the strip of width_m along the path between the two arc lengths.

    The path continues straight past its end. The strip is one rectangle per path segment.
    """
    end_direction = (path_xy[-1] - path_xy[-2]) / (path_arc_m[-1] - path_arc_m[-2])
    ray_m = max(to_arc_m - path_arc_m[-1], 0.0) + width_m
    path = np.vstack([path_xy, path_xy[-1] + ray_m * end_direction])
    arc_m = np.append(path_arc_m, path_arc_m[-1] + ray_m)
    cuts_m = np.concatenate([[from_arc_m], arc_m[(arc_m > from_arc_m) & (arc_m < to_arc_m)], [to_arc_m]])
    points = np.stack([np.interp(cuts_m, arc_m, path[:, axis]) for axis in range(2)], axis=1)
    for start, end in zip(points[:-1], points[1:]):
        length_m = np.linalg.norm(end - start)
        if length_m == 0:
            continue
        side = (end - start)[::-1] * [-1.0, 1.0] / length_m * width_m / 2
        strip = np.array([start - side, end - side, end + side, start + side])
        if any(convex_overlap(strip, car) for car in cars):
            return True
    return False


def stop_seconds(ego_xy, ego_timestamps_us, human_xy, human_timestamps_us, policy_start_us, simulation_end_us,
                 stopped_speed_mps, footprints) -> dict:
    """needless_stop_s and excused_stop_s: our standing seconds from policy_start_us to the simulation end.

    A step counts when our speed is below stopped_speed_mps and the human drove faster than that at the same place
    along their path. It is excused when something is ahead of us within the distance needed to stop from the human's
    speed there (v^2 / 2a + standstill gap; a and the gap from configs/closed_loop.yaml hazards): a car in our path
    (measured from our front), or a place where the human stood still (measured from our position), only until the
    human moved off from it. Every other counted step is needless. Places past the end of the human's path are not
    counted.
    The strip in which cars are looked for follows the human's path, so a car in our actual lane after a sideways
    departure can be missed, and a follower crossing our stopped car briefly excuses it.
    footprints is as in impact_speed_mps.
    """
    require_finite(ego_xy=ego_xy, human_xy=human_xy)
    origin = np.asarray(human_xy[0], dtype=np.float64)
    human = np.asarray(human_xy, dtype=np.float64) - origin
    ego = np.asarray(ego_xy, dtype=np.float64) - origin
    config = yaml.safe_load(CONFIG_PATH.read_text())
    min_chord_m = config["route_metrics"]["route_min_chord_m"]
    braking_mps2 = config["hazards"]["comfortable_braking_mps2"]
    gap_m = config["hazards"]["standstill_gap_m"]
    path = drop_short_steps(human, min_chord_m)
    if len(path) < 2:
        raise ValueError("the human never moves, so there is no route")
    arc_m = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])

    human_along_m = np.maximum.accumulate(project_onto_path(human, path, arc_m)[0])
    human_step_s = np.diff(np.asarray(human_timestamps_us, dtype=np.int64)) / MICROSECONDS_PER_SECOND
    human_speed_mps = np.diff(human_along_m) / human_step_s
    human_stood = human_speed_mps < stopped_speed_mps
    human_stood_m = human_along_m[:-1][human_stood]
    human_stood_until_us = np.asarray(human_timestamps_us, dtype=np.int64)[1:][human_stood]

    ego_us = np.asarray(ego_timestamps_us, dtype=np.int64)
    ego_step_s = np.diff(ego_us) / MICROSECONDS_PER_SECOND
    stopped = ((np.linalg.norm(np.diff(ego, axis=0), axis=1) / ego_step_s < stopped_speed_mps)
               & (ego_us[:-1] >= policy_start_us) & (ego_us[1:] <= simulation_end_us))
    ego_along_m = project_onto_path(ego, path, arc_m)[0]

    seconds = {"needless_stop_s": 0.0, "excused_stop_s": 0.0}
    for step_index in np.flatnonzero(stopped):
        place_m = ego_along_m[step_index]
        if place_m > human_along_m[-1]:
            continue
        # the human step that first reaches this place
        speed_mps = human_speed_mps[max(np.searchsorted(human_along_m, place_m) - 1, 0)]
        if speed_mps <= stopped_speed_mps:
            continue
        ego_footprint, cars = footprints[int(ego_us[step_index])]
        ego_footprint = np.asarray(ego_footprint, dtype=np.float64) - origin
        normals = edge_normals(ego_footprint)
        width_m = np.ptp(ego_footprint @ normals.T, axis=0).min()
        front_m = project_onto_path(ego_footprint, path, arc_m)[0].max()
        stop_m = speed_mps**2 / (2 * braking_mps2) + gap_m
        # the chord lets a place count when we stand on it but for pose noise
        excused = (np.any((human_stood_m >= place_m - min_chord_m) & (human_stood_m <= place_m + stop_m)
                          & (human_stood_until_us >= ego_us[step_index]))
                   or car_in_path([car - origin for car in cars.values()], path, arc_m, place_m, front_m + stop_m,
                                  width_m))
        seconds["excused_stop_s" if excused else "needless_stop_s"] += float(ego_step_s[step_index])
    return seconds


def rollout_car_contacts(asl_path, eval_config_path) -> list:
    """(timestamp_us, car id, kind) of every car box touching ours, at every step of one AlpaSim rollout.

    AlpaSim's CollisionScorer only returns per-step flags without the car, so this repeats its classification per car
    on the same boxes (same shrink, corner rounding and bumper lines, from the run's eval-config.yaml).
    """
    import asyncio

    from omegaconf import OmegaConf

    from eval.asl_loader import load_scenario_eval_input_from_asl
    from eval.data import SimulationResult
    from eval.schema import EvalConfig

    cfg = OmegaConf.merge(EvalConfig, OmegaConf.load(eval_config_path))
    # No artifacts: they only supply the road map; the run names only label AlpaSim's output.
    scenario = asyncio.run(load_scenario_eval_input_from_asl(
        str(asl_path), cfg, {}, {"run_uuid": "", "run_name": ""}))
    contacts = []
    for step in SimulationResult.from_scenario_input(scenario, cfg).actor_polygons.per_timestep_polygons:
        front_bumper = step.get_front_bumper_line_for_agent("EGO")
        rear_bumper = step.get_rear_bumper_line_for_agent("EGO")
        ego_box = step.boxes[step.get_idx_for_agent("EGO")]
        for car_id, box in zip(step.agent_ids, step.boxes):
            if car_id == "EGO" or not ego_box.intersects(box):
                continue
            kind = ("front" if box.footprint.intersects(front_bumper)
                    else "rear" if box.footprint.intersects(rear_bumper) else "lateral")
            contacts.append((int(step.timestamp_us), car_id, kind))
    return contacts


def route_metrics(ego_xy, ego_timestamps_us, human_xy, human_timestamps_us, policy_start_us,
                  departure_limit_m, collision_us=None) -> dict:
    """route_completed, departed, mean_sideways_m, pace_ratio and its two distances of the policy-driven part of one rollout.

    The route starts where the ego is at policy_start_us, projected on the human path. Only the part from
    policy_start_us to the first departure or the route end counts. pace_ratio is the route distance the car covered
    over the distance the human covered in the same time window: policy start to the car's last counted sample or the
    human's first arrival at the route end, whichever is earlier. NaN when the window is empty or the human covers
    less than route_min_chord_m in it.

    With collision_us (an at-fault collision) the route ends there if it comes no later than the departure and the arrival,
    and the result gains a "collided" flag. A collision before policy_start_us is ignored.

    Raises:
        ValueError: non-finite positions, less than route_min_chord_m of human road past the start (a parked clip),
            or collision_us after the last ego sample.
    """
    require_finite(ego_xy=ego_xy, human_xy=human_xy)
    origin = np.asarray(human_xy[0], dtype=np.float64)
    human = np.asarray(human_xy, dtype=np.float64) - origin
    ego = np.asarray(ego_xy, dtype=np.float64) - origin
    # Times relative to the policy start, so int64 microseconds keep their precision as float seconds.
    ego_s = (np.asarray(ego_timestamps_us, dtype=np.int64) - policy_start_us) / MICROSECONDS_PER_SECOND
    human_s = (np.asarray(human_timestamps_us, dtype=np.int64) - policy_start_us) / MICROSECONDS_PER_SECOND

    # Standstill pose noise would add arc length and aim the end ray at random, so short steps are dropped.
    min_chord_m = yaml.safe_load(CONFIG_PATH.read_text())["route_metrics"]["route_min_chord_m"]
    path = drop_short_steps(human, min_chord_m)
    if len(path) < 2:
        raise ValueError("the human never moves, so there is no route")
    arc_m = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])

    driven_s, driven = from_policy_start(ego_s, ego)
    along_m, sideways_m = project_onto_path(driven, path, arc_m)
    start_arc_m, end_arc_m = along_m[0], arc_m[-1]
    if end_arc_m - start_arc_m < min_chord_m:
        raise ValueError("the human covers no road after the policy starts")

    # Cut at the first departure (excluded), collision or arrival at the route end (both included).
    outside = np.flatnonzero(sideways_m > departure_limit_m)
    stop = outside[0] if outside.size else len(driven)
    collision_s = np.inf
    if collision_us is not None:
        if collision_us > ego_timestamps_us[-1]:
            raise ValueError("collision_us is after the last ego sample")
        if collision_us >= policy_start_us:
            collision_s = (collision_us - policy_start_us) / MICROSECONDS_PER_SECOND
            stop = min(stop, np.searchsorted(driven_s, collision_s, side="right"))
    arrived = np.flatnonzero(along_m[:stop] >= end_arc_m - ROUTE_END_TOLERANCE_M)
    if arrived.size:
        stop = arrived[0] + 1
    # The collision ends the route unless the car had arrived or departed at an earlier sample.
    collided = bool(np.isfinite(collision_s) and (not arrived.size or driven_s[stop - 1] >= collision_s)
                    and (not outside.size or driven_s[outside[0]] >= collision_s))
    departed = bool(outside.size) and not arrived.size and not collided

    covered_m = min(np.max(along_m[:stop], initial=start_arc_m), end_arc_m) - start_arc_m
    # The human starts at the policy start and is projected like the car, so a replay compares equal numbers.
    human_after_s, human_after = from_policy_start(human_s, human)
    human_along_m = project_onto_path(human_after, path, arc_m)[0]
    car_end_s = driven_s[stop - 1] if stop else 0.0
    human_arrivals_s = human_after_s[human_along_m >= end_arc_m - ROUTE_END_TOLERANCE_M]
    window_end_s = np.min(human_arrivals_s, initial=car_end_s)
    pace_ratio, car_m, human_window_m = np.nan, None, None
    if window_end_s > 0:
        human_m = distance_by(window_end_s, human_after_s, human_along_m)
        if human_m >= min_chord_m:
            human_window_m, car_m = human_m, distance_by(window_end_s, driven_s[:stop], along_m[:stop])
            pace_ratio = car_m / human_m
    result = {"route_completed": float(np.clip(covered_m / (end_arc_m - start_arc_m), 0.0, 1.0)),
              "departed": departed,
              "mean_sideways_m": float(np.mean(sideways_m[:stop])) if stop else float(sideways_m[0]),
              "pace_ratio": float(pace_ratio),
              # the two distances behind pace_ratio, for a ratio of sums over scenes; None while it is undefined
              "pace_car_m": car_m, "pace_human_m": human_window_m}
    if collision_us is not None:
        result["collided"] = collided
    return result


def rollout_time_limit_us(human_duration_us, min_credible_pace) -> int:
    """Simulated time a rollout gets: enough for any plan at or above min_credible_pace to finish."""
    return int(round(human_duration_us / min_credible_pace))
