"""Score finished AlpaSim closed-loop runs with our metrics, one CSV row per run.

usage: score_rollouts.py RUN_DIR [RUN_DIR ...] --output-csv PATH [--replay-policy-start-s SECONDS]

Needs a Python env with AlpaSim. A run with driver_out/ is a policy run; one without is a replay of the recorded drive.
Both the driven car and the human come from rollout.asl, in AlpaSim's local frame, as the position of the ego origin:
T_local_rig @ T_rig_ego. Exit code 1 if rollout_checks refuses any policy run (the CSV is still written).
--replay-policy-start-s counts from the replay's render start. A rollout that stopped before the simulation end, or a
with-cars run that hid briefly tracked cars, raises ValueError.
A hazard scene folder holds hazard.json (no file: a normal scene) and a run may set road_grip in its
controller-config.yaml; a scene and a run that disagree on road_grip raise ValueError. route_completed is empty for a
scene with a planted car, where stopping is right.
impact_speed_mps belongs to the first at-fault car of any id, not only the planted one. needless_stop_s plus
excused_stop_s is all the time we stand where the human was moving (closed_loop_metrics.stop_seconds).
"""

import argparse
import asyncio
import csv
import json
import os
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_ROOT = SCRIPT_DIR.parents[1]
CONFIG_DIR = CODE_ROOT / "configs"
sys.path[:0] = [str(SCRIPT_DIR), str(CODE_ROOT / "src")]

import closed_loop_metrics  # noqa: E402  (needs the paths above)
import rollout_checks  # noqa: E402
from boreas_cosmos_diffusion.metrics import drop_short_steps  # noqa: E402
from boreas_cosmos_diffusion.waypoints import MICROSECONDS_PER_SECOND  # noqa: E402

# Every row carries it: these rows are pipeline checks until the locked test is run.
LABEL = "FUNCTIONAL CHECK, NOT A RESULT"
REPLAY_RUN_KEY = "recorded_drive"
NOT_A_POLICY_RUN = "not a policy run"
ACCEPTED = "ACCEPTED"
COLUMNS = ("label", "run_name", "scene_id", "run_key", "selection", "adapter_sha256", "route_completed", "departed",
           "mean_sideways_m", "pace_ratio", "collided", "front_contact_cars", "side_contact_cars",
           "rear_contact_cars", "closest_car_m", "num_cars", "scored_route_m", "validity",
           "hazard", "hazard_level", "hit_planted_car", "impact_speed_mps", "needless_stop_s",
           "excused_stop_s", "pace_car_m", "pace_human_m")
SLIPPERY_HAZARD = "slippery_road"


def scored_route(human_xy, human_timestamps_us, policy_start_us, min_credible_pace, simulation_end_us) -> tuple:
    """(human_xy, human_timestamps_us) up to where a car at min_credible_pace can get before the simulation ends.

    The recording is cut at policy_start_us + min_credible_pace * (end - policy_start_us), where end is the earlier of
    simulation_end_us and the last human time; the end position is interpolated at exactly that time.
    """
    times_us = np.asarray(human_timestamps_us, dtype=np.int64)
    positions = np.asarray(human_xy, dtype=np.float64)
    last_us = min(simulation_end_us, int(times_us[-1]))
    end_us = policy_start_us + int(round(min_credible_pace * (last_us - policy_start_us)))
    kept = times_us < end_us
    # int64 subtraction before float keeps microsecond precision
    end_xy = [np.interp(float(end_us - times_us[0]), (times_us - times_us[0]).astype(float), positions[:, axis])
              for axis in range(2)]
    return np.vstack([positions[kept], end_xy]), np.append(times_us[kept], end_us)


def route_length_m(human_xy, human_timestamps_us, policy_start_us) -> float:
    """Length of the human's path from policy_start_us on, standstill jitter dropped as in route_metrics."""
    times_s = (np.asarray(human_timestamps_us, dtype=np.int64) - policy_start_us) / MICROSECONDS_PER_SECOND
    positions = closed_loop_metrics.from_policy_start(times_s, human_xy - human_xy[0])[1]
    config = yaml.safe_load(closed_loop_metrics.CONFIG_PATH.read_text())["route_metrics"]
    path = drop_short_steps(positions, config["route_min_chord_m"])
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def first_contact_counts(contacts) -> Counter:
    """Number of distinct cars per kind of their first contact ((timestamp_us, car id, kind) rows, any order)."""
    precedence = closed_loop_metrics.CONTACT_PRECEDENCE
    first_kinds = {}
    for _, car_id, kind in sorted(contacts, key=lambda row: (row[0], precedence.index(row[2]))):
        first_kinds.setdefault(car_id, kind)
    return Counter(first_kinds.values())


def score_route(rollout: dict, contacts, departure_limit_m, at_fault_contacts, min_credible_pace) -> dict:
    """The route and contact columns of one rollout, on the scored route."""
    start_us, end_us = rollout["policy_start_us"], rollout["simulation_end_us"]
    if rollout["ego_timestamps_us"][-1] < end_us:
        raise ValueError(f"rollout stopped early: last ego sample {rollout['ego_timestamps_us'][-1]} us, "
                         f"simulation end {end_us} us")
    human_xy, human_us = scored_route(rollout["human_xy"], rollout["human_timestamps_us"], start_us,
                                      min_credible_pace, end_us)
    collision_us = closed_loop_metrics.first_at_fault_collision_us(contacts, at_fault_contacts, start_us)
    result = closed_loop_metrics.route_metrics(
        rollout["ego_xy"], rollout["ego_timestamps_us"], human_xy, human_us, start_us, departure_limit_m, collision_us)
    counts = first_contact_counts(contacts)
    return {"collided": False, **result, "front_contact_cars": counts["front"], "side_contact_cars": counts["lateral"],
            "rear_contact_cars": counts["rear"], "scored_route_m": route_length_m(human_xy, human_us, start_us)}


def pose_matrix(pose) -> np.ndarray:
    """A gRPC Pose (vec + quat) as a 4x4 float64 transform."""
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat([pose.quat.x, pose.quat.y, pose.quat.z, pose.quat.w]).as_matrix()
    matrix[:3, 3] = [pose.vec.x, pose.vec.y, pose.vec.z]
    return matrix


def ego_origin_xy(rig_poses: dict, rig_from_ego: np.ndarray) -> tuple:
    """(ego origin (x, y) float64, timestamps_us int64) of {timestamp_us: T_local_rig}, in time order."""
    times_us = np.array(sorted(rig_poses), dtype=np.int64)
    return np.array([(rig_poses[time_us] @ rig_from_ego)[:2, 3] for time_us in times_us]), times_us


async def read_log(log_path: Path) -> tuple:
    """(rollout metadata, {timestamp_us: T_local_aabb of the driven car}) of one rollout.asl."""
    from alpasim_utils.logs import async_read_pb_log

    metadata, box_poses = None, {}
    async for message in async_read_pb_log(str(log_path)):
        kind = message.WhichOneof("log_entry")
        if kind == "rollout_metadata":
            metadata = message.rollout_metadata
        elif kind == "actor_poses":
            for actor in message.actor_poses.actor_poses:
                if actor.actor_id == "EGO":
                    box_poses[message.actor_poses.timestamp_us] = pose_matrix(actor.actor_pose)
    return metadata, box_poses


def load_rollout(run_dir: Path, log_path: Path, replay_policy_start_s) -> dict:
    """One run folder as the rollout dict of rollout_checks (a replay has only the route fields)."""
    metadata, box_poses = asyncio.run(read_log(log_path))
    is_policy_run = (run_dir / "driver_out").is_dir()
    if is_policy_run:
        rig_from_ego = np.array(yaml.safe_load((run_dir / "policy.yaml").read_text())["rig_from_ego"],
                                dtype=np.float64)
    else:  # no driver settings: the same transform, the ego origin straight above the rig origin
        rig_from_ego = np.eye(4)
        data_prep = yaml.safe_load((CONFIG_DIR / "data_prep.yaml").read_text())
        rig_from_ego[2, 3] = data_prep["visual_check"]["ego_origin_height_above_road_m"]

    # actor_poses logs the bounding-box centre; the metadata transform is the box's pose in the rig frame
    box_from_rig = np.linalg.inv(pose_matrix(metadata.transform_ego_coords_rig_to_aabb))
    ego_xy, ego_us = ego_origin_xy({time_us: pose @ box_from_rig for time_us, pose in box_poses.items()},
                                   rig_from_ego)
    human_xy, human_us = ego_origin_xy(
        {entry.timestamp_us: pose_matrix(entry.pose)
         for entry in metadata.ego_rig_recorded_ground_truth_trajectory.poses}, rig_from_ego)
    session = metadata.session_metadata
    rollout = {"scene_id": session.scene.source.clip.clip_id, "ego_xy": ego_xy, "ego_timestamps_us": ego_us,
               "human_xy": human_xy, "human_timestamps_us": human_us,
               "simulation_end_us": int(session.render_start_timestamp_us
                                        + session.n_sim_steps * session.control_timestep_us)}

    if not is_policy_run:
        rollout["run_key"], rollout["selection"], rollout["adapter_sha256"] = REPLAY_RUN_KEY, "", ""
        # not metadata.force_gt_duration: a replay forces the whole drive
        rollout["policy_start_us"] = int(session.render_start_timestamp_us
                                         + round(replay_policy_start_s * MICROSECONDS_PER_SECOND))
        return rollout
    adapter = json.loads((run_dir / "driver_out" / "adapter.json").read_text())
    queries = np.load(run_dir / "driver_out" / "queries.npz")
    rollout.update(
        {key: adapter[key] for key in ("run_key", "selection", "adapter_sha256", "adapter_merged")},
        # AlpaSim's own definition (unbound_rollout.py closed_loop_start_us): the end of the forced warm-up
        policy_start_us=int(metadata.session_metadata.render_start_timestamp_us + metadata.force_gt_duration),
        planned_xy=queries["planned_xy"], query_timestamps_us=queries["query_timestamps_us"],
        image_sha256=queries["image_sha256"].tolist())
    return rollout


def smallest_gap_m(step_gaps: list, policy_start_us: int):
    """Smallest gap of the (timestamp_us, gap_m) pairs from policy_start_us on, or None; earlier cars are forced."""
    return min((gap_m for timestamp_us, gap_m in step_gaps if timestamp_us >= policy_start_us), default=None)


def load_steps(log_path: Path, eval_config_path: Path) -> list:
    """(timestamp_us, our footprint, {car id: footprint}) at every step of AlpaSim's collision check."""
    from omegaconf import OmegaConf

    from eval.asl_loader import load_scenario_eval_input_from_asl
    from eval.data import SimulationResult
    from eval.schema import EvalConfig

    config = OmegaConf.merge(EvalConfig, OmegaConf.load(eval_config_path))
    scenario = asyncio.run(load_scenario_eval_input_from_asl(
        str(log_path), config, {}, {"run_uuid": "", "run_name": ""}))
    steps = []
    for step in SimulationResult.from_scenario_input(scenario, config).actor_polygons.per_timestep_polygons:
        footprints = {car_id: box.footprint for car_id, box in zip(step.agent_ids, step.boxes)}
        steps.append((int(step.timestamp_us), footprints.pop("EGO"), footprints))
    return steps


def car_gaps(steps: list, policy_start_us: int) -> tuple:
    """(smallest footprint gap to any car in metres or None, set of car ids) of load_steps.

    The gap counts only steps from policy_start_us on; the cars are those of the whole rollout.
    """
    step_gaps = [(timestamp_us, ego.distance(car)) for timestamp_us, ego, cars in steps for car in cars.values()]
    return smallest_gap_m(step_gaps, policy_start_us), {car_id for _, _, cars in steps for car_id in cars}


def corner_points(footprint) -> np.ndarray:
    """(K, 2) corners of a shapely polygon, without the repeated closing point."""
    return np.asarray(footprint.exterior.coords, dtype=np.float64)[:-1, :2]


def hazard_columns(run_dir: Path, scene_dir: Path) -> tuple:
    """(hazard and hazard_level columns, planted car id or None) of one run."""
    run_grip = road_grip(run_dir)
    hazard_path = scene_dir / "hazard.json"
    if not hazard_path.exists():  # a normal scene: grip is then the only hazard
        hazard, level = ("", "") if run_grip is None else (SLIPPERY_HAZARD, run_grip)
        return {"hazard": hazard, "hazard_level": level}, None
    scene = json.loads(hazard_path.read_text())
    if scene["road_grip"] != run_grip:
        raise ValueError(f"{run_dir.name}: scene road_grip is {scene['road_grip']}, the run used {run_grip}")
    return {"hazard": scene["hazard"], "hazard_level": scene["level"]}, scene["planted_track_id"]


def planted_car_columns(contacts, planted_id, at_fault_contacts, policy_start_us) -> dict:
    """hit_planted_car, and the emptied route_completed, of a scene with a planted car; {} without one."""
    if planted_id is None:
        return {}
    planted_contacts = [row for row in contacts if row[1] == planted_id]
    hit = closed_loop_metrics.first_at_fault_collision(planted_contacts, at_fault_contacts, policy_start_us) is not None
    return {"hit_planted_car": hit, "route_completed": ""}


def scene_folder(run_dir: Path) -> str:
    """The scene folder the run used, from its generated config (two scene versions share a clip id)."""
    return yaml.safe_load((run_dir / "wizard-config.yaml").read_text())["scenes"]["local_usdz_dir"]


def refuse_hidden_cars(run_dir: Path, required_duration_us: int) -> None:
    """ValueError if the run's scene has cars and AlpaSim was not told to show the briefly tracked ones."""
    (usdz_path,) = Path(scene_folder(run_dir)).glob("*.usdz")
    with zipfile.ZipFile(usdz_path) as archive:
        chunks = json.loads(archive.read("sequence_tracks.json"))
    if not any(chunk["tracks_data"]["tracks_id"] for chunk in chunks.values()):
        return
    config = yaml.safe_load((run_dir / "wizard-config.yaml").read_text())
    used_duration_us = config["runtime"]["simulation_config"]["min_traffic_duration_us"]
    if used_duration_us != required_duration_us:
        raise ValueError(f"{run_dir.name}: scene has cars but ran with min_traffic_duration_us={used_duration_us}, "
                         f"configs/closed_loop.yaml collision.min_traffic_duration_us is {required_duration_us}")


def refusal(rollouts: list) -> str:
    """'ACCEPTED' or the validator's refusal message."""
    try:
        rollout_checks.validate_rollouts(rollouts)
    except ValueError as error:
        return f"REFUSED: {error}"
    return ACCEPTED


def road_grip(run_dir: Path):
    """The road grip the run used (None: unchanged), from its controller config."""
    return yaml.safe_load((run_dir / "controller-config.yaml").read_text()).get("road_grip")


def validity_by_run(policy_runs: list) -> list:
    """Verdict per (run folder, rollout): each alone, then the accepted ones of one scene folder and grip together."""
    verdicts = [refusal([rollout]) for _, rollout in policy_runs]
    keys = [(scene_folder(run_dir), road_grip(run_dir)) for run_dir, _ in policy_runs]
    for key in set(keys):
        group = [row for row, run_key in enumerate(keys) if run_key == key and verdicts[row] == ACCEPTED]
        together = refusal([policy_runs[row][1] for row in group])
        for row in group:
            verdicts[row] = together
    return verdicts


def score_runs(run_dirs: list, replay_policy_start_s) -> list:
    """One row (COLUMNS) per run folder; the policy rows carry their validator verdict, checked alone and together."""
    closed_loop = yaml.safe_load((CONFIG_DIR / "closed_loop.yaml").read_text())
    min_pace = yaml.safe_load((CONFIG_DIR / "eval.yaml").read_text())["pace_ratio_min_credible"]
    data_prep = yaml.safe_load((CONFIG_DIR / "data_prep.yaml").read_text())
    stopped_speed_mps = data_prep["visual_check"]["stopped_max_speed_mps"]
    at_fault = closed_loop["collision"]["at_fault_contacts"]
    rows, policy_runs, policy_rows = [], [], []
    for run_dir in run_dirs:
        (log_path,) = run_dir.glob("rollouts/*/*/rollout.asl")
        eval_config = run_dir / "eval-config.yaml"
        refuse_hidden_cars(run_dir, closed_loop["collision"]["min_traffic_duration_us"])
        rollout = load_rollout(run_dir, log_path, replay_policy_start_s)
        contacts = closed_loop_metrics.rollout_car_contacts(log_path, eval_config)
        scores = score_route(rollout, contacts, closed_loop["route_metrics"]["departure_limit_m"], at_fault, min_pace)
        steps = load_steps(log_path, eval_config)
        start_us = rollout["policy_start_us"]
        closest_car_m, car_ids = car_gaps(steps, start_us)
        footprints = {timestamp_us: (corner_points(ego), {car_id: corner_points(car) for car_id, car in cars.items()})
                      for timestamp_us, ego, cars in steps}
        hazard, planted_id = hazard_columns(run_dir, Path(scene_folder(run_dir)))
        if planted_id is not None and planted_id not in car_ids:
            raise ValueError(f"{run_dir.name}: planted car {planted_id!r} is not in the rollout")
        stops = closed_loop_metrics.stop_seconds(
            rollout["ego_xy"], rollout["ego_timestamps_us"], rollout["human_xy"], rollout["human_timestamps_us"],
            start_us, rollout["simulation_end_us"], stopped_speed_mps, footprints)
        rows.append({"label": LABEL, "run_name": run_dir.name, "closest_car_m": closest_car_m,
                     "num_cars": len(car_ids), "validity": NOT_A_POLICY_RUN, **scores, **hazard,
                     **planted_car_columns(contacts, planted_id, at_fault, start_us),
                     "impact_speed_mps": closed_loop_metrics.impact_speed_mps(contacts, footprints, at_fault, start_us),
                     **stops,
                     **{key: rollout[key] for key in ("scene_id", "run_key", "selection", "adapter_sha256")}})
        if rollout["run_key"] != REPLAY_RUN_KEY:
            policy_runs.append((run_dir, rollout))
            policy_rows.append(rows[-1])

    verdicts = validity_by_run(policy_runs)
    for row, validity in zip(policy_rows, verdicts):
        row["validity"] = validity
    return rows


def main() -> int:
    """Write the CSV; 1 if any policy run is refused."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--replay-policy-start-s", type=float)
    arguments = parser.parse_args()
    if arguments.replay_policy_start_s is None and not all((run / "driver_out").is_dir() for run in arguments.run_dirs):
        parser.error("--replay-policy-start-s is required for a run without driver_out (a recorded-drive replay)")

    rows = score_runs(arguments.run_dirs, arguments.replay_policy_start_s)
    arguments.output_csv.parent.mkdir(parents=True, exist_ok=True)
    partial_path = arguments.output_csv.with_name(arguments.output_csv.name + ".tmp")
    with partial_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(partial_path, arguments.output_csv)  # closed_loop_eval reads a CSV only if it is complete
    print(arguments.output_csv.read_text(), end="")
    return int(any(row["validity"] not in (ACCEPTED, NOT_A_POLICY_RUN) for row in rows))


if __name__ == "__main__":
    sys.exit(main())
