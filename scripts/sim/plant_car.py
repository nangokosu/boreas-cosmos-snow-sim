"""Write a copy of a scene with one car moved into our lane: a hazard the policy must react to.

Hazard scenes (configs/closed_loop.yaml hazards): a stopped car, or a car ahead that brakes to a standstill,
each with a hazard.json beside the copy. The car is one fixed donor, baked into the scene as a new track (once per
scene, see DONOR_STEPS). A car parked or creeping at a given distance checks that the policy
reacts to a car at all. Only sequence_tracks.json changes, in the format AlpaSim reads
(alpasim_utils/scenario.py TrafficObjects.load_from_json): per track a pose [x, y, z, qx, qy, qz, qw] of the box
centre in the frame of rig_trajectories.json T_rig_worlds. "Our lane" is the path the recording car drove.
"""

import argparse
import hashlib
import io
import json
import pickle
import types
import zipfile
from pathlib import Path

import numpy as np
import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
STANDARD_GRAVITY_MPS2 = 9.80665
# AlpaSim sends the renderer only tracks with this flag (runtime events/camera.py _traffic_trajectories), and only
# these have their own gaussians in our NuRec checkpoints. Any other car is part of the background picture: it cannot
# be moved, and deleting its track removes only its collision box.
MOVABLE_FLAG = "CONTROLLABLE"
# A movable car that is merely deleted is drawn at its recorded pose (AlpaSim unbound_rollout.py hides such cars by
# lowering them 100 m). Collisions are checked from above, so it is also moved far sideways, off every recorded path.
HIDDEN_OFFSET_M = (10_000.0, 10_000.0, -100.0)
HAZARDS = ("stopped_car", "braking_car")
# Time step of the planted car's poses. AlpaSim smooths every track with a spline when it loads it: at the recording's
# 0.05 to 0.1 s steps a 6 m/s2 stop was softened to a 4.4 m/s2 peak, at 0.01 s the peak is 6.1 (2026-12-26).
PLANTED_STEP_US = 10_000
RIGID_LAYER = "model.gaussians_nodes.dynamic_rigids."
# NuRec reads a .ply as Y-up and turns it +90 degrees about x (utils/edit/ply_gaussians.py ZUP_FROM_YUP).
ZUP_FROM_YUP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
# Where the baked, still unplaced donor stands (world frame): far off every road, so it is in no picture.
DONOR_PARKING_M = [10_000.0, 10_000.0, -100.0]
DONOR_STEPS = """Once per scene, with the renderer installed:
1. once ever: plant_car.py DONOR_SOURCE_SCENE DONOR_DIR --export-donor TRACK_ID (needs torch, CPU only)
2. copy DONOR_DIR into renderer/tmp/, then renderer.sh compile-asset-edits
     --artifact-path /mnt/nre-data/SCENE/SCENE.usdz --asset-edits-yaml /tmp/DONOR_DIR/asset_edits.yaml
     --output /tmp/BAKED.usdz
The baked scene is the SOURCE of --hazard."""
TRACKS_NAME = "sequence_tracks.json"
RIG_NAME = "rig_trajectories.json"
PARKED_SPEED_MPS = 0.0
MICROSECONDS_PER_SECOND = 1_000_000  # not imported, so the tool also runs where the repo package is not installed
# Track labels that are vehicles: AlpaSim's car and truck names (trafficsim obstacle_classes.py) and our detector's
# (configs/closed_loop.yaml car_detection.vehicle_classes).
VEHICLE_CLASSES = ("automobile", "vehicle", "car", "truck", "heavy_truck", "bus", "trailer", "other_vehicle",
                   "construction_vehicle", "motorcycle", "bicycle")


def rig_path(rig) -> tuple:
    """(times_us, seconds since the render start, (N,3) positions, metres driven, yaw, pitch) of the recording car.

    The render start is AlpaSim's: the earliest end of a camera's first frame (scenario.py first_camera_frame_end_us),
    from which it counts the handover. Poses recorded before it have negative seconds.
    """
    (trajectory,) = rig["rig_trajectories"]
    poses = np.asarray(trajectory["T_rig_worlds"], dtype=np.float64)
    times_us = np.asarray(trajectory["T_rig_world_timestamps_us"], dtype=np.int64)
    # frames are {camera: [[start_us, end_us], ...]}
    render_start_us = min(frames[0][1] for frames in trajectory["cameras_frame_timestamps_us"].values())
    positions = poses[:, :3, 3]
    arc_m = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))])
    yaws = np.unwrap(np.arctan2(poses[:, 1, 0], poses[:, 0, 0]))
    pitches = np.arcsin(np.clip(poses[:, 2, 0], -1.0, 1.0))  # uphill positive
    return times_us, (times_us - render_start_us) / MICROSECONDS_PER_SECOND, positions, arc_m, yaws, pitches


def track_yaws(track_poses) -> np.ndarray:
    """Unwrapped yaw of each [x, y, z, qx, qy, qz, qw] pose."""
    quat_x, quat_y, quat_z, quat_w = np.asarray(track_poses, dtype=np.float64)[:, 3:].T
    return np.unwrap(np.arctan2(2 * (quat_w * quat_z + quat_x * quat_y), 1 - 2 * (quat_y ** 2 + quat_z ** 2)))


def stopped_car_distance_m(speed_mps, needed_braking_mps2, standstill_gap_m, ego_front_m, car_length_m) -> float:
    """Distance from the ego origin to a standing car's centre that takes needed_braking_mps2 to stop behind.

    Braking from speed v at rate a covers v^2 / (2 a); the standstill gap is left between the two bumpers.
    """
    return speed_mps ** 2 / (2 * needed_braking_mps2) + standstill_gap_m + ego_front_m + car_length_m / 2


def lead_car_arc_m(times_s, arc_m, handover_s, speed_mps, braking_mps2, hold_s, centre_offset_m) -> np.ndarray:
    """Path position of a car ahead that brakes to a standstill, one per time.

    Up to the handover it stays centre_offset_m ahead of the recorded car (arc_m), so the two never overlap. From then
    it holds speed_mps for hold_s, brakes at braking_mps2 and stays where it stops.
    """
    since_handover_s = times_s - handover_s
    braking_s = np.clip(since_handover_s - hold_s, 0.0, speed_mps / braking_mps2)
    driven_m = speed_mps * (np.minimum(since_handover_s, hold_s) + braking_s) - braking_mps2 * braking_s ** 2 / 2
    handover_arc_m = np.interp(handover_s, times_s, arc_m)
    return centre_offset_m + np.where(since_handover_s <= 0, arc_m, handover_arc_m + driven_m)


def plant_track(tracks, rig, track_id, policy_start_s, ego_length_m, ego_x_offset_m, distance_ahead_m=None,
                speed_mps=PARKED_SPEED_MPS, car_arc_m=None, car_times_us=None) -> dict:
    """A copy of sequence_tracks.json with one car moved onto the recorded path.

    The car's centre is car_arc_m metres along the path at each of car_times_us (default: the recorded pose times),
    with the path's heading and pitch. Without car_arc_m it is
    distance_ahead_m ahead of the ego origin at policy_start_s (seconds after the render start, see rig_path, when the
    policy takes over) and moves forward at speed_mps. Its size, label and flags are kept. ego_length_m and ego_x_offset_m
    are the simulated vehicle's aabb_x_m and aabb_x_offset_m (rear face from the ego origin).

    Raises:
        ValueError: unknown or non-vehicle track, a handover outside the recording, a car whose rear end is not ahead
            of the ego's front up to the handover, or one that starts behind the path or drives past its end.
    """
    times_us, times_s, positions, arc_m, yaws, pitches = rig_path(rig)
    if car_times_us is not None:  # the recording car at the planted car's times
        dense_s = np.interp(car_times_us, times_us, times_s)
        ego_arc_m = np.interp(dense_s, times_s, arc_m)
    else:
        car_times_us, dense_s, ego_arc_m = times_us, times_s, arc_m
    planted = json.loads(json.dumps(tracks))  # deep copy
    (sequence,) = planted.values()
    data = sequence["tracks_data"]
    if track_id not in data["tracks_id"]:
        raise ValueError(f"no track {track_id!r}; the scene holds {data['tracks_id']}")
    track_index = data["tracks_id"].index(track_id)
    label = data["tracks_label_class"][track_index]
    if label not in VEHICLE_CLASSES:
        raise ValueError(f"track {track_id!r} is a {label!r}, not a vehicle")
    length_m, _, height_m = sequence["cuboidtracks_data"]["cuboids_dims"][track_index]

    if not 0 <= policy_start_s <= times_s[-1]:
        raise ValueError(f"the handover is outside the recording, which lasts {times_s[-1]:.1f} s")
    if car_arc_m is None:
        car_arc_m = np.interp(policy_start_s, times_s, arc_m) + distance_ahead_m + speed_mps * (dense_s - policy_start_s)
    # A car the ego overlaps during the warm-up is ignored by the collision rule, so it must stay ahead until then.
    warm_up = dense_s <= policy_start_s
    lead_m = car_arc_m - ego_arc_m  # centre to ego origin
    ahead_m = np.append(lead_m[warm_up], np.interp(policy_start_s, dense_s, lead_m))
    if ahead_m.min() - length_m / 2 <= ego_x_offset_m + ego_length_m:
        raise ValueError("the car does not clear the ego's front up to the handover; move it further ahead")
    if car_arc_m.min() < 0 or car_arc_m.max() > arc_m[-1]:
        raise ValueError(f"the car leaves the recorded path, which is {arc_m[-1]:.1f} m long: it would reach "
                         f"{car_arc_m.max():.1f} m")

    half_yaws = np.interp(car_arc_m, arc_m, yaws) / 2
    centres = np.stack([np.interp(car_arc_m, arc_m, positions[:, axis]) for axis in range(3)], axis=1)
    centres[:, 2] += height_m / 2  # the rig origin is on the road, the track pose is the box centre
    half_pitches = -np.interp(car_arc_m, arc_m, pitches) / 2  # a positive turn about y lowers the nose
    cos_yaw, sin_yaw = np.cos(half_yaws), np.sin(half_yaws)
    cos_pitch, sin_pitch = np.cos(half_pitches), np.sin(half_pitches)
    data["tracks_poses"][track_index] = np.column_stack(
        [centres, -sin_yaw * sin_pitch, cos_yaw * sin_pitch, sin_yaw * cos_pitch, cos_yaw * cos_pitch]).tolist()
    data["tracks_timestamps_us"][track_index] = car_times_us.tolist()
    return planted


def footprints_overlap(first_poses, first_size_m, second_poses, second_size_m) -> bool:
    """Whether two rectangles, (N,3) x, y, yaw and (length, width) each, overlap at any of the N times.

    Separating axis test: two rectangles are apart when, along one of their four side directions, the centre distance
    is at least the sum of their half extents.
    """
    offsets = second_poses[:, :2] - first_poses[:, :2]
    rectangles = [(poses[:, 2], np.asarray(size_m[:2]) / 2) for poses, size_m in
                  ((first_poses, first_size_m), (second_poses, second_size_m))]
    apart = np.zeros(len(offsets), dtype=bool)
    for side_yaws, _ in rectangles:
        for quarter_turn in (0.0, np.pi / 2):
            axis = np.stack([np.cos(side_yaws + quarter_turn), np.sin(side_yaws + quarter_turn)], axis=1)
            half_extents = sum(half_length * np.abs(np.cos(yaws - side_yaws - quarter_turn))
                               + half_width * np.abs(np.sin(yaws - side_yaws - quarter_turn))
                               for yaws, (half_length, half_width) in rectangles)
            apart |= np.abs((offsets * axis).sum(axis=1)) >= half_extents
    return bool((~apart).any())


def overlapping_tracks(tracks, planted_id, times_us) -> list:
    """Ids of the other cars whose footprint overlaps the planted car's at a recorded time both exist."""
    (sequence,) = tracks.values()
    data, sizes_m = sequence["tracks_data"], sequence["cuboidtracks_data"]["cuboids_dims"]

    def footprints_at(track_index, query_us):
        """(N,3) x, y, yaw of one track, interpolated at query_us."""
        poses = np.asarray(data["tracks_poses"][track_index], dtype=np.float64)
        track_us = data["tracks_timestamps_us"][track_index]
        return np.stack([np.interp(query_us, track_us, values)
                         for values in (poses[:, 0], poses[:, 1], track_yaws(poses))], axis=1)

    planted_index = data["tracks_id"].index(planted_id)
    overlapping = []
    for track_index, track_id in enumerate(data["tracks_id"]):
        track_us = data["tracks_timestamps_us"][track_index]
        shared_us = times_us[(times_us >= track_us[0]) & (times_us <= track_us[-1])]
        if track_index != planted_index and footprints_overlap(
                footprints_at(planted_index, shared_us), sizes_m[planted_index],
                footprints_at(track_index, shared_us), sizes_m[track_index]):
            overlapping.append(track_id)
    return overlapping


def remove_tracks(tracks, track_ids, times_us) -> dict:
    """A copy without these cars: a movable one stays listed far off the road, any other one is deleted."""
    removed = json.loads(json.dumps(tracks))  # deep copy
    (sequence,) = removed.values()
    data, sizes_m = sequence["tracks_data"], sequence["cuboidtracks_data"]["cuboids_dims"]
    for track_id in track_ids:
        track_index = data["tracks_id"].index(track_id)
        if MOVABLE_FLAG in data["tracks_flags"][track_index]:
            hidden_pose = [*(np.asarray(data["tracks_poses"][track_index][0][:3]) + HIDDEN_OFFSET_M), 0, 0, 0, 1]
            data["tracks_poses"][track_index] = [[float(value) for value in hidden_pose]] * len(times_us)
            data["tracks_timestamps_us"][track_index] = times_us.tolist()
        else:
            for values in (*data.values(), sizes_m):
                del values[track_index]
    return removed


def build_hazard(tracks, rig, hazard, level_mps2, road_grip, settings, policy_start_s, ego_length_m,
                 ego_x_offset_m) -> tuple:
    """(sequence_tracks.json of the hazard scene, hazard.json record).

    hazard is one of HAZARDS; level_mps2 is the braking a stopped car needs from us, or the braking of the car ahead;
    road_grip names an entry of settings["road_grip"] (stopped car only); settings is the config's hazards block.

    Raises:
        ValueError: a stopped car that needs more braking than the road or our car allows, a scene without the baked
            donor car, or any refusal of plant_track.
    """
    if level_mps2 <= 0:
        raise ValueError(f"the braking level must be positive, not {level_mps2}")
    if road_grip is not None and hazard != "stopped_car":
        raise ValueError("a slippery road is combined with the stopped car only")
    grip = None if road_grip is None else settings["road_grip"][road_grip]
    limit_mps2 = settings["max_braking_mps2"] if grip is None else grip * STANDARD_GRAVITY_MPS2
    if hazard == "stopped_car" and level_mps2 > limit_mps2:
        raise ValueError(f"unavoidable: it needs {level_mps2} m/s2 of braking, the limit is {limit_mps2:.2f} m/s2")

    times_us, times_s, _, arc_m, _, _ = rig_path(rig)
    (sequence,) = tracks.values()
    data = sequence["tracks_data"]
    track_id = settings["donor_car"]["track_id"]
    if track_id not in data["tracks_id"]:
        raise ValueError(f"no donor car {track_id!r} in the scene; bake it in first. {DONOR_STEPS}")
    track_index = data["tracks_id"].index(track_id)

    speed_mps = float(np.interp(policy_start_s, times_s, np.gradient(arc_m, times_s)))
    length_m = sequence["cuboidtracks_data"]["cuboids_dims"][track_index][0]
    ego_front_m = ego_x_offset_m + ego_length_m
    car_times_us = np.append(np.arange(times_us[0], times_us[-1], PLANTED_STEP_US), times_us[-1])
    car_times_s = np.interp(car_times_us, times_us, times_s)
    ego_arc_m = np.interp(car_times_s, times_s, arc_m)
    if hazard == "stopped_car":
        distance_m = stopped_car_distance_m(speed_mps, level_mps2, settings["standstill_gap_m"], ego_front_m, length_m)
        car_arc_m = np.full_like(car_times_s, np.interp(policy_start_s, times_s, arc_m) + distance_m)
    else:
        distance_m = speed_mps * settings["following_time_s"] + ego_front_m + length_m / 2
        car_arc_m = lead_car_arc_m(car_times_s, ego_arc_m, policy_start_s, speed_mps, level_mps2,
                                   settings["lead_hold_s"], distance_m)
    planted = plant_track(tracks, rig, track_id, policy_start_s, ego_length_m, ego_x_offset_m, car_arc_m=car_arc_m,
                          car_times_us=car_times_us)
    (planted_sequence,) = planted.values()
    # the bake marks it DYNAMIC only, which AlpaSim treats as part of the background and never sends to the renderer
    planted_sequence["tracks_data"]["tracks_flags"][track_index] = f"DYNAMIC|{MOVABLE_FLAG}"
    removed_ids = overlapping_tracks(planted, track_id, times_us)
    record = {"hazard": "stopped_car_slippery" if road_grip else hazard, "level": level_mps2,
              "planted_track_id": track_id, "road_grip": grip, "removed_track_ids": removed_ids,
              "handover_speed_mps": speed_mps, "bumper_gap_m": distance_m - ego_front_m - length_m / 2}
    return remove_tracks(planted, removed_ids, times_us), record


def ply_columns(positions, rotations_wxyz, scales, densities, albedo, specular) -> dict:
    """The vertex properties of a 3DGS .ply from one car's trained gaussians in its own box frame (metres, z up).

    Undoes what NuRec does to a .ply: it turns positions and rotations from Y-up to Z-up, and reads the higher colour
    coefficients channel by channel. All other values are copied untransformed (raw log scales and logit opacity).
    """
    num_gaussians = len(positions)
    file_positions = positions @ ZUP_FROM_YUP  # row vectors: the inverse rotation
    quat_w, quat_x, quat_y, quat_z = (rotations_wxyz / np.linalg.norm(rotations_wxyz, axis=1, keepdims=True)).T
    half = np.sqrt(0.5)  # (half, -half, 0, 0) is -90 degrees about x, multiplied from the left
    file_rotations = half * np.stack(
        [quat_w + quat_x, quat_x - quat_w, quat_y + quat_z, quat_z - quat_y], axis=1)
    file_specular = specular.reshape(num_gaussians, -1, 3).transpose(0, 2, 1).reshape(num_gaussians, -1)
    named = {("x", "y", "z"): file_positions, ("f_dc_0", "f_dc_1", "f_dc_2"): albedo,
             tuple(f"f_rest_{index}" for index in range(file_specular.shape[1])): file_specular,
             ("opacity",): densities, ("scale_0", "scale_1", "scale_2"): scales,
             ("rot_0", "rot_1", "rot_2", "rot_3"): file_rotations}
    return {name: np.asarray(values[:, column], dtype="<f4")
            for names, values in named.items() for column, name in enumerate(names)}


def read_checkpoint(checkpoint_bytes) -> dict:
    """The state_dict of a NuRec checkpoint without NuRec installed: unknown classes become empty stand-ins."""
    import torch  # only the export step needs it

    class StandIn:
        def __init__(self, *args, **kwargs):
            pass

        def __setstate__(self, state):
            pass

        def __setitem__(self, key, value):
            pass

        def append(self, value):
            pass

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            try:
                return super().find_class(module, name)
            except (ImportError, AttributeError):
                return type(name, (StandIn,), {})

    stand_in_pickle = types.ModuleType("stand_in_pickle")
    stand_in_pickle.Unpickler = Unpickler
    # weights_only=False runs pickled code: our own reconstructions only
    return torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=False,
                      pickle_module=stand_in_pickle)["state_dict"]


def export_donor(source, out_dir, track_id, donor_id) -> None:
    """Write donor.ply, donor.json and the bake's asset_edits.yaml from one rigid car of a reconstructed scene."""
    source, out_dir = Path(source), Path(out_dir)
    if source.is_dir():
        (source,) = source.glob("*.usdz")
    with zipfile.ZipFile(source) as scene:
        (sequence,) = json.loads(scene.read(TRACKS_NAME)).values()
        state = read_checkpoint(scene.read("checkpoint.ckpt"))
    rigid_ids = state["model._extra_state"]["obj_track_ids"]["dynamic_rigids"]
    if track_id not in rigid_ids:
        raise ValueError(f"track {track_id!r} has no rigid gaussians of its own; the rigid cars are {rigid_ids}")
    mask = state[RIGID_LAYER + "gaussian_cuboid_ids"].numpy().reshape(-1) == rigid_ids.index(track_id)
    car = {name: state[RIGID_LAYER + name].detach().numpy().astype(np.float64)[mask] for name in
           ("positions", "rotations", "scales", "densities", "features_albedo", "features_specular")}
    columns = ply_columns(car["positions"], car["rotations"], car["scales"], car["densities"],
                          car["features_albedo"], car["features_specular"])
    vertices = np.zeros(mask.sum(), dtype=[(name, "<f4") for name in columns])
    for name, values in columns.items():
        vertices[name] = values
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(vertices)}",
              *(f"property float {name}" for name in columns), "end_header"]
    content = ("\n".join(header) + "\n").encode() + vertices.tobytes()

    dims_m = sequence["cuboidtracks_data"]["cuboids_dims"][sequence["tracks_data"]["tracks_id"].index(track_id)]
    out_dir.mkdir(parents=True)  # never overwrite a stored donor
    (out_dir / "donor.ply").write_bytes(content)
    (out_dir / "donor.json").write_text(json.dumps(
        {"source_scene": source.name, "track_id": track_id, "dimensions_m": dims_m, "num_gaussians": len(vertices),
         "sha256": hashlib.sha256(content).hexdigest()}, indent=2))
    edit = {"id": donor_id, "asset": "donor.ply", "placement": {"align": "origin", "scale": 1.0},
            "bind": {"type": "world", "track_id": donor_id, "position": DONOR_PARKING_M, "dims": dims_m,
                     "label_class": "automobile"}}
    (out_dir / "asset_edits.yaml").write_text(yaml.safe_dump({"edits": [edit]}))


def plant_scene(source, output, edit) -> None:
    """Copy the scene (a .usdz, or a folder holding one) to output with edited tracks; never overwrites.

    edit(tracks, rig) returns (new tracks, hazard.json record or None).
    """
    source, output = Path(source), Path(output)
    if source.is_dir():
        (source,) = source.glob("*.usdz")
        output = output / source.name
    record_path = output.parent / "hazard.json"
    record_parent_is_source = output.parent.resolve() == source.parent.resolve()
    if output.exists():
        raise FileExistsError(f"{output} exists")
    with zipfile.ZipFile(source) as scene:
        planted, record = edit(json.loads(scene.read(TRACKS_NAME)), json.loads(scene.read(RIG_NAME)))
        if record and record_parent_is_source:
            raise ValueError(f"{output} is beside the source, so its hazard.json would describe the source scene too")
        if record and record_path.exists():
            raise FileExistsError(f"{record_path} exists")
        output.parent.mkdir(parents=True, exist_ok=True)
        # written first: an interrupted copy must not leave a scene that would be scored as normal
        if record:
            record_path.write_text(json.dumps(record, indent=2))
        # shortcut: USD's 64-byte entry alignment is not kept; pad entries if a USD reader rejects the copy.
        with zipfile.ZipFile(output, "x") as copy:
            for entry in scene.infolist():
                content = json.dumps(planted) if entry.filename == TRACKS_NAME else scene.read(entry)
                copy.writestr(entry, content)


def main(argv=None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", help="scene .usdz, or a folder holding one")
    parser.add_argument("output", help="new .usdz, or new folder if source is a folder or with --export-donor")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--hazard", choices=HAZARDS, help="hazard scene, with a hazard.json beside it")
    mode.add_argument("--distance-ahead-m", type=float,
                      help="metres along the recorded path from the ego at the handover to the car centre")
    mode.add_argument("--export-donor", metavar="TRACK_ID", help="store this car as the donor car in the folder OUTPUT")
    parser.add_argument("--level", type=float, help="with --hazard: braking in m/s2")
    parser.add_argument("--road-grip", help="with --hazard stopped_car: entry of hazards.road_grip, e.g. snow")
    parser.add_argument("--track-id", help="with --distance-ahead-m: the car to move")
    parser.add_argument("--policy-start-s", type=float,
                        help="handover to the policy, seconds after the first camera frame end")
    parser.add_argument("--ego-length-m", type=float, help="simulated vehicle aabb_x_m")
    parser.add_argument("--ego-x-offset-m", type=float, help="simulated vehicle aabb_x_offset_m")
    parser.add_argument("--speed-mps", type=float, default=PARKED_SPEED_MPS,
                        help="with --distance-ahead-m; 0 is a parked car")
    parser.add_argument("--config", default=CONFIG_DIR / "closed_loop.yaml")
    arguments = parser.parse_args(argv)
    if arguments.export_donor:
        settings = yaml.safe_load(Path(arguments.config).read_text())["hazards"]
        export_donor(arguments.source, arguments.output, arguments.export_donor, settings["donor_car"]["track_id"])
        return
    if None in (arguments.policy_start_s, arguments.ego_length_m, arguments.ego_x_offset_m):
        parser.error("--policy-start-s, --ego-length-m and --ego-x-offset-m are needed to place a car")
    ego = {"policy_start_s": arguments.policy_start_s, "ego_length_m": arguments.ego_length_m,
           "ego_x_offset_m": arguments.ego_x_offset_m}
    if arguments.hazard:
        if arguments.level is None:
            parser.error("--hazard needs --level")
        settings = yaml.safe_load(Path(arguments.config).read_text())["hazards"]

        def edit(tracks, rig):
            """The hazard scene."""
            return build_hazard(tracks, rig, arguments.hazard, arguments.level, arguments.road_grip, settings, **ego)
    else:
        if arguments.track_id is None:
            parser.error("--distance-ahead-m needs --track-id")

        def edit(tracks, rig):
            """The parked or creeping car."""
            return plant_track(tracks, rig, arguments.track_id, distance_ahead_m=arguments.distance_ahead_m,
                               speed_mps=arguments.speed_mps, **ego), None
    plant_scene(arguments.source, arguments.output, edit)


if __name__ == "__main__":
    main()
