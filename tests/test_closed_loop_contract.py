"""Independent contract tests for the closed-loop modules under scripts/sim/.

Expected values are hand computed, or come from the training data path (data-prep labels + the recipe adapter),
never from the modules under test.
"""

import copy
import hashlib
import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from PIL import Image

from boreas_cosmos_diffusion.alpamayo_adapter import ManifestRecord, sample_to_recipe_item
from boreas_cosmos_diffusion.download import crop_box_for_aspect, size_within_pixel_bounds
from boreas_cosmos_diffusion.waypoints import (ego_history, input_frame_indices, rotation_only_camera_to_ego)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "sim"))
PREPROCESS = yaml.safe_load((REPO_ROOT / "configs" / "data_prep.yaml").read_text())["preprocess"]
SPLITS = yaml.safe_load((REPO_ROOT / "configs" / "splits.yaml").read_text())
MICROSECONDS = 1_000_000
WORLD_ORIGIN_M = np.array([623_000.0, 4_849_000.0, 120.0])  # UTM-sized, so an early float32 cast loses decimetres


def sim_module(module_name):
    """Import a module of scripts/sim/ inside the test, so each test fails on its own while it is missing."""
    return importlib.import_module(module_name)


def yaw_matrix(yaw_rad):
    """3x3 rotation about +z (left positive)."""
    return np.array([[np.cos(yaw_rad), -np.sin(yaw_rad), 0.0], [np.sin(yaw_rad), np.cos(yaw_rad), 0.0], [0.0, 0.0, 1.0]])


# --- build_policy_item -------------------------------------------------------------------------------------------

QUERY_US = 1_600_000_000_000_000
POSE_PERIOD_US = 100_000
POSE_PHASE_US = 37_000  # poses fall between the history sample times, forcing interpolation
FRAME_PERIOD_US = 97_000  # the nearest frame to some offsets is a LATER one, so "nearest" differs from "earlier"
NUM_PAST_SAMPLES = 25  # covers more than the 2 s the policy looks back
CIRCLE_RADIUS_M = 50.0
YAW_RATE_RADPS = 0.2  # left turn
QUERY_HEADING_RAD = 2.3
PIXEL_TOLERANCE = 3  # grey levels: allows a JPEG round trip, far below the 7 levels between neighbouring frames
EDGE_MARGIN_PX = 16  # ignore resampling / JPEG ringing at colour edges
POSITION_TOLERANCE_M = 1e-4
ARC_TOLERANCE_M = 0.02  # linear interpolation between 10 Hz poses on this circle stays within this


def stored_frame_size():
    """(width, height) of the training JPEGs, by the data-prep rule."""
    aspect_width, aspect_height = (int(part) for part in PREPROCESS["crop_aspect"].split(":"))
    return size_within_pixel_bounds(aspect_width, aspect_height, *PREPROCESS["camera_pixel_bounds"])


def circle_pose(seconds_before_query):
    """T_world_ego of a car on a left-hand circle, `seconds_before_query` before the query."""
    travelled_angle = -YAW_RATE_RADPS * seconds_before_query
    local = np.array([CIRCLE_RADIUS_M * np.sin(travelled_angle), CIRCLE_RADIUS_M * (1 - np.cos(travelled_angle)), 0.0])
    pose = np.eye(4)
    pose[:3, :3] = yaw_matrix(QUERY_HEADING_RAD + travelled_angle)
    pose[:3, 3] = WORLD_ORIGIN_M + yaw_matrix(QUERY_HEADING_RAD) @ local
    return pose


def camera_image(frame_number, width, height):
    """Frame `frame_number` steps before the query: R encodes the number, R != B, top-left quadrant marked."""
    image = np.empty((height, width, 3), np.uint8)
    image[:] = (60 + 7 * frame_number, 30, 1 + frame_number)
    image[: height // 2, : width // 2, 1] = 200
    return image


def past_drive(width, height):
    """(frames, poses) up to and including the query, newest first."""
    frames = [(QUERY_US - number * FRAME_PERIOD_US, camera_image(number, width, height)) for number in range(NUM_PAST_SAMPLES)]
    pose_times = [QUERY_US] + [QUERY_US - number * POSE_PERIOD_US - POSE_PHASE_US for number in range(NUM_PAST_SAMPLES)]
    poses = [(time_us, circle_pose((QUERY_US - time_us) / MICROSECONDS)) for time_us in pose_times]
    return frames, poses


def shuffled(items):
    """A fixed non-trivial reordering (the contract accepts any order)."""
    return [items[index] for index in np.random.default_rng(0).permutation(len(items))]


def training_item(frames, poses, tmp_path):
    """The item training would see for the same moment: data-prep labels fed to the recipe adapter."""
    camera_to_ego = rotation_only_camera_to_ego()  # no lever arm: camera and ego interpolation then coincide
    frames, poses = sorted(frames, key=lambda pair: pair[0]), sorted(poses, key=lambda pair: pair[0])
    pose_times = np.array([time_us for time_us, _ in poses], dtype=np.int64)
    camera_poses = np.stack([pose for _, pose in poses]) @ np.linalg.inv(camera_to_ego)  # T_world_camera
    history_xyz, history_rot = ego_history(camera_poses, pose_times, QUERY_US, PREPROCESS["num_history_poses"],
                                           PREPROCESS["trajectory_step_s"], camera_to_ego)
    frame_times = np.array([time_us for time_us, _ in frames], dtype=np.int64)
    query_index = int(np.flatnonzero(frame_times == QUERY_US)[0])
    chosen = input_frame_indices(frame_times, query_index, PREPROCESS["input_frame_offsets_s"])
    images = {f"{frame_times[index]}.jpg": frames[index][1] for index in chosen}
    record = ManifestRecord("run", 0, QUERY_US, tuple(images), tuple(int(frame_times[index]) for index in chosen), 0)
    future_steps = PREPROCESS["num_future_waypoints"]
    labels = {"ego_history_xyz": history_xyz[None], "ego_history_rot": history_rot[None],
              "waypoints_xyz": np.zeros((1, future_steps, 3)), "waypoints_rot": np.zeros((1, future_steps, 3, 3))}
    return sample_to_recipe_item(record, labels, lambda path: images[path.name], tmp_path, tmp_path / "no_test")


def interiors(image_frames):
    """Pixels of the four quadrants away from the colour edges, as int."""
    height, width = image_frames.shape[-2:]
    rows = [slice(EDGE_MARGIN_PX, height // 2 - EDGE_MARGIN_PX), slice(height // 2 + EDGE_MARGIN_PX, height - EDGE_MARGIN_PX)]
    columns = [slice(EDGE_MARGIN_PX, width // 2 - EDGE_MARGIN_PX), slice(width // 2 + EDGE_MARGIN_PX, width - EDGE_MARGIN_PX)]
    return torch.stack([image_frames[..., row, column].int() for row in rows for column in columns])


def assert_same_item(actual, expected):
    """Same keys, shapes, dtypes and values as the training item without its future (clip_id has no input)."""
    assert set(actual) == {key for key in expected if not key.startswith("ego_future")}
    for key in actual:
        if isinstance(expected[key], torch.Tensor):
            assert actual[key].shape == expected[key].shape and actual[key].dtype == expected[key].dtype, key
    for key in ("camera_indices", "absolute_timestamps", "relative_timestamps"):
        assert torch.equal(actual[key], expected[key]), key
    for key in ("ego_history_xyz", "ego_history_rot"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=POSITION_TOLERANCE_M)
    assert (interiors(actual["image_frames"]) - interiors(expected["image_frames"])).abs().max() <= PIXEL_TOLERANCE
    for key in ("t0_us", "requested_t0_us", "camera_pixel_bounds"):
        assert actual[key] == expected[key], key


def test_policy_item_equals_the_training_item_for_the_same_moment(tmp_path):
    driver_input = sim_module("driver_input")
    frames, poses = past_drive(*stored_frame_size())
    item = driver_input.build_policy_item(shuffled(frames), shuffled(poses), QUERY_US, PREPROCESS)
    assert_same_item(item, training_item(frames, poses, tmp_path))
    # independent of the training code: chord positions on the circle, oldest first, ending at the origin
    step_s, count = PREPROCESS["trajectory_step_s"], PREPROCESS["num_history_poses"]
    angles = -YAW_RATE_RADPS * step_s * np.arange(count - 1, -1, -1)
    expected_xy = CIRCLE_RADIUS_M * np.stack([np.sin(angles), 1 - np.cos(angles)], axis=1)
    np.testing.assert_allclose(item["ego_history_xyz"][0, :, :2].numpy(), expected_xy, atol=ARC_TOLERANCE_M)
    np.testing.assert_allclose(item["ego_history_rot"][0, 0].numpy(), yaw_matrix(angles[0]), atol=POSITION_TOLERANCE_M)


def test_policy_item_resizes_larger_frames_to_the_training_size(tmp_path):
    driver_input = sim_module("driver_input")
    width, height = stored_frame_size()
    large_frames, poses = past_drive(2 * width, 2 * height)  # same aspect, so cropping or not makes no difference
    item = driver_input.build_policy_item(large_frames, poses, QUERY_US, PREPROCESS)
    assert_same_item(item, training_item(past_drive(width, height)[0], poses, tmp_path))


RAW_CAMERA_SIZE = (1224, 1024)  # half the Boreas 2448 x 2048 camera, taller than 4:3, so data prep drops rows


def test_policy_item_crops_to_the_training_aspect_before_resizing():
    driver_input = sim_module("driver_input")
    source_width, source_height = RAW_CAMERA_SIZE
    box = crop_box_for_aspect(source_height, source_width, PREPROCESS["crop_aspect"])
    frames, poses = past_drive(source_width, box[3] - box[1])
    raw_frames, expected = [], {}
    for time_us, scene in frames:
        raw = np.full((source_height, source_width, 3), 255, np.uint8)  # white in the rows data prep removes
        raw[box[1] : box[3]] = scene
        raw_frames.append((time_us, raw))
        expected[time_us] = np.asarray(Image.fromarray(raw).crop(box).resize(stored_frame_size(), Image.LANCZOS))
    item = driver_input.build_policy_item(raw_frames, poses, QUERY_US, PREPROCESS)
    expected_frames = torch.from_numpy(np.stack([expected[int(time_us)] for time_us in item["absolute_timestamps"]]))
    expected_frames = expected_frames.permute(0, 3, 1, 2).unsqueeze(1)
    assert item["image_frames"].shape == expected_frames.shape
    off_pixels = (item["image_frames"].int() - expected_frames.int()).abs() > PIXEL_TOLERANCE
    assert off_pixels.float().mean() < 0.02  # room for ringing at colour edges


def test_policy_item_never_uses_the_future():
    driver_input = sim_module("driver_input")
    width, height = stored_frame_size()
    frames, poses = past_drive(width, height)
    future_pose = circle_pose(0.0)
    future_pose[:3, 3] += 1000.0
    later_frames = frames + [(QUERY_US + 1_000, np.full((height, width, 3), 255, np.uint8))]
    later_poses = poses + [(QUERY_US + 1_000, future_pose)]
    clean = driver_input.build_policy_item(frames, poses, QUERY_US, PREPROCESS)
    with_future = driver_input.build_policy_item(later_frames, later_poses, QUERY_US, PREPROCESS)
    for key in ("image_frames", "absolute_timestamps", "ego_history_xyz", "ego_history_rot"):
        assert torch.equal(clean[key], with_future[key]), key
    # no frame at the query itself: the earlier frame is used, although the later one is far nearer
    earlier_only = driver_input.build_policy_item(frames[1:], poses, QUERY_US, PREPROCESS)
    earlier_and_later = driver_input.build_policy_item(later_frames[1:], later_poses, QUERY_US, PREPROCESS)
    for key in ("image_frames", "absolute_timestamps"):
        assert torch.equal(earlier_only[key], earlier_and_later[key]), key
    assert int(earlier_and_later["absolute_timestamps"][-1]) == QUERY_US - FRAME_PERIOD_US
    one_second_ago = QUERY_US - MICROSECONDS
    too_short = {
        "query pose only reachable through a later pose": (frames, [pair for pair in later_poses if pair[0] != QUERY_US]),
        "no frame old enough": ([pair for pair in later_frames if pair[0] >= one_second_ago], poses),
        "no pose old enough": (frames, [pair for pair in later_poses if pair[0] >= one_second_ago]),
        "only future frames": (later_frames[-1:], poses),
    }
    for case_name, (case_frames, case_poses) in too_short.items():
        with pytest.raises(ValueError):
            driver_input.build_policy_item(case_frames, case_poses, QUERY_US, PREPROCESS)
            pytest.fail(case_name)


# --- validate_rollouts -------------------------------------------------------------------------------------------

SIM_STEP_US = 100_000
WARMUP_STEPS = 22
DRIVEN_STEPS = 50
HUMAN_STEPS = 160  # outlasts the drive plus the 6.4 s plan
PLAN_POINTS = 64
ROAD_HEADING_RAD = 0.5
HUMAN_STEP_M = 0.8
BASE_MODEL_SHA = "0" * 64


def human_recording():
    """Straight 8 m/s recording: (xy, timestamps_us)."""
    direction = np.array([np.cos(ROAD_HEADING_RAD), np.sin(ROAD_HEADING_RAD)])
    xy = WORLD_ORIGIN_M[:2] + HUMAN_STEP_M * np.arange(HUMAN_STEPS)[:, None] * direction
    return xy, QUERY_US + SIM_STEP_US * np.arange(HUMAN_STEPS, dtype=np.int64)


def constant_plan(step_forward_m, left_bend_m=0.0):
    """Ego-frame plan (64, 2): forward at a constant step, bending left quadratically."""
    steps = np.arange(1, PLAN_POINTS + 1)
    return np.stack([step_forward_m * steps, left_bend_m * steps**2], axis=1)


CRUISE_PLAN = constant_plan(HUMAN_STEP_M)  # exactly what the human did
SLOW_LEFT_PLAN = constant_plan(0.5, 0.002)
SWERVE_PLAN = constant_plan(HUMAN_STEP_M, 0.05)


def simulate(run_key, plan, scene_id="scene-a", follows_plan=True, renders_from_recording=False, tracking_gain=1.0,
             driven_plan=None, selection="val_real"):
    """Point car: replays the warm-up, then moves by the plan's first point each step; image depends on position."""
    human_xy, human_times = human_recording()
    ego_xy = list(human_xy[: WARMUP_STEPS + 1])
    heading_rad, image_hashes, plans = ROAD_HEADING_RAD, [], []
    for step_index in range(WARMUP_STEPS, WARMUP_STEPS + DRIVEN_STEPS):
        viewpoint = human_xy[step_index] if renders_from_recording else ego_xy[-1]
        image_hashes.append(hashlib.sha256(f"{scene_id} {np.round(viewpoint, 3)}".encode()).hexdigest())
        plans.append(plan)
        if follows_plan:
            move = tracking_gain * yaw_matrix(heading_rad)[:2, :2] @ (plan if driven_plan is None else driven_plan)[0]
            if np.any(move):  # a stopped car keeps its heading
                heading_rad = float(np.arctan2(move[1], move[0]))
            ego_xy.append(ego_xy[-1] + move)
        else:
            ego_xy.append(human_xy[step_index + 1])
    return {"run_key": run_key, "selection": selection, "scene_id": scene_id, "adapter_sha256": hashlib.sha256(run_key.encode()).hexdigest(),
            "adapter_merged": True, "policy_start_us": int(human_times[WARMUP_STEPS]), "ego_xy": np.array(ego_xy),
            "ego_timestamps_us": human_times[: len(ego_xy)].copy(), "planned_xy": np.stack(plans),
            "query_timestamps_us": human_times[WARMUP_STEPS : WARMUP_STEPS + DRIVEN_STEPS].copy(),
            "image_sha256": image_hashes, "human_xy": human_xy, "human_timestamps_us": human_times}


def two_policies():
    """A valid comparison: two run_keys on two scenes; `cruise` happens to reproduce the recording faithfully."""
    return [simulate(run_key, plan, scene_id) for scene_id in ("scene-a", "scene-b")
            for run_key, plan in (("cruise", CRUISE_PLAN), ("slow_left", SLOW_LEFT_PLAN))]


def test_rollouts_of_two_different_policies_are_accepted():
    rollout_checks = sim_module("rollout_checks")
    rollout_checks.validate_rollouts(two_policies(), base_model_sha256=BASE_MODEL_SHA)


def test_rollouts_where_the_policy_does_not_drive_the_car_or_camera_are_refused():
    rollout_checks = sim_module("rollout_checks")
    with pytest.raises(ValueError):  # car replays the recording although the plan swerves
        rollout_checks.validate_rollouts([simulate("swerve", SWERVE_PLAN, follows_plan=False)])
    cruise = simulate("cruise", CRUISE_PLAN)
    slow = simulate("slow_left", SLOW_LEFT_PLAN)
    with pytest.raises(ValueError):  # images come from the recording: identical although the cars drove apart
        rollout_checks.validate_rollouts([simulate("cruise", CRUISE_PLAN, renders_from_recording=True),
                                          simulate("slow_left", SLOW_LEFT_PLAN, renders_from_recording=True)])
    for field_name in ("planned_xy", "ego_xy"):  # two policies with the same plans, or the same driving
        duplicate = {**slow, field_name: cruise[field_name].copy()}
        with pytest.raises(ValueError):
            rollout_checks.validate_rollouts([cruise, duplicate])
            pytest.fail(field_name)


HALF_SPEED_PLAN = constant_plan(HUMAN_STEP_M / 2)
STOP_PLAN = constant_plan(0.0)
LAGGING_GAIN = 0.95  # a controller that covers 95 % of each planned step


def test_replay_is_judged_along_the_path_as_well_as_sideways():
    """Our snow models should drive slower: a car replaying the recording then differs only in distance along it."""
    rollout_checks = sim_module("rollout_checks")
    for case_name, plan in (("half speed", HALF_SPEED_PLAN), ("stop", STOP_PLAN)):
        rollout_checks.validate_rollouts([simulate(case_name, plan)])  # honest: the car really slows or stops
        with pytest.raises(ValueError):
            rollout_checks.validate_rollouts([simulate(case_name, plan, follows_plan=False)])
            pytest.fail(case_name)
    for plan in (CRUISE_PLAN, HALF_SPEED_PLAN, SLOW_LEFT_PLAN):
        rollout_checks.validate_rollouts([simulate("lagging", plan, tracking_gain=LAGGING_GAIN)])


SLIGHTLY_SLOW_PLAN = constant_plan(0.9 * HUMAN_STEP_M)
LATE_BEND_PLAN = constant_plan(HUMAN_STEP_M)  # the recording for the first second, then away to the left
LATE_BEND_PLAN[10:, 1] = 0.05 * np.arange(1, PLAN_POINTS - 9) ** 2
JITTER_M = 0.001


def jittered(rollout):
    """The same rollout with millimetre noise on the car's position."""
    noise = np.random.default_rng(0).normal(0.0, JITTER_M, rollout["ego_xy"].shape)
    return {**rollout, "ego_xy": rollout["ego_xy"] + noise}


def test_replay_is_refused_when_the_plan_differs_only_slightly_or_late():
    rollout_checks = sim_module("rollout_checks")
    for plan in (SLIGHTLY_SLOW_PLAN, CRUISE_PLAN):  # honest cars, the second one agreeing with the recording
        rollout_checks.validate_rollouts([simulate("honest", plan)])
    for case_name, plan in (("10 % slower", SLIGHTLY_SLOW_PLAN), ("late bend", LATE_BEND_PLAN)):
        with pytest.raises(ValueError):
            rollout_checks.validate_rollouts([simulate(case_name, plan, follows_plan=False)])
            pytest.fail(case_name)
    for case_name, plan in (("half speed", HALF_SPEED_PLAN), ("swerve", SWERVE_PLAN)):
        with pytest.raises(ValueError):  # a replay that is not bit-exact is still a replay
            rollout_checks.validate_rollouts([jittered(simulate(case_name, plan, follows_plan=False))])
            pytest.fail(case_name)


def test_standing_still_with_position_jitter_is_accepted():
    rollout_checks = sim_module("rollout_checks")
    stops_after_driving = simulate("stops", STOP_PLAN)
    parked = simulate("parked", STOP_PLAN)  # the human stands still too, so no motion ever gives a heading
    parked["human_xy"] = np.tile(parked["human_xy"][0], (len(parked["human_xy"]), 1))
    parked["ego_xy"] = parked["human_xy"][: len(parked["ego_xy"])].copy()
    for rollout in (stops_after_driving, parked):
        driven = rollout["ego_timestamps_us"] > rollout["policy_start_us"]
        rollout["ego_xy"][driven] = jittered(rollout)["ego_xy"][driven]
        rollout_checks.validate_rollouts([rollout])


NEAR_OFFSET_M, NEAR_PACE = 0.3, 0.95


def test_a_car_that_does_not_follow_its_own_plan_is_refused():
    """Not a replay, and adapters, plans, driving and images all differ: only car versus own plan can refuse these."""
    rollout_checks = sim_module("rollout_checks")
    near = simulate("swerve", SWERVE_PLAN, follows_plan=False)  # near the recording: offset sideways, a bit slower
    driven = near["ego_timestamps_us"] > near["policy_start_us"]
    start_xy = near["ego_xy"][WARMUP_STEPS]
    left = yaw_matrix(ROAD_HEADING_RAD)[:2, 1]
    near["ego_xy"][driven] = start_xy + NEAR_PACE * (near["ego_xy"][driven] - start_xy) + NEAR_OFFSET_M * left
    with pytest.raises(ValueError):
        rollout_checks.validate_rollouts([near, simulate("slow_left", SLOW_LEFT_PLAN)])
    swapped = [simulate("swerve", SWERVE_PLAN, driven_plan=SLOW_LEFT_PLAN),
               simulate("slow_left", SLOW_LEFT_PLAN, driven_plan=SWERVE_PLAN)]
    for rollouts in (swapped, swapped[:1], swapped[1:]):  # each car drives the other policy's plan
        with pytest.raises(ValueError):
            rollout_checks.validate_rollouts(rollouts)


def test_rollouts_without_distinct_merged_adapters_are_refused():
    rollout_checks = sim_module("rollout_checks")
    valid = two_policies()[:2]
    rollout_checks.validate_rollouts(valid, base_model_sha256=BASE_MODEL_SHA)
    bad_values = {"same adapter as the other run": ("adapter_sha256", valid[0]["adapter_sha256"]),
                  "adapter not merged": ("adapter_merged", False), "empty hash": ("adapter_sha256", ""),
                  "base model": ("adapter_sha256", BASE_MODEL_SHA)}
    for case_name, (field_name, bad_value) in bad_values.items():
        broken = copy.deepcopy(valid)
        broken[1][field_name] = bad_value
        with pytest.raises(ValueError):
            rollout_checks.validate_rollouts(broken, base_model_sha256=BASE_MODEL_SHA)
            pytest.fail(case_name)


# --- route_metrics -----------------------------------------------------------------------------------------------

FAST_SPEED_MPS, SLOW_SPEED_MPS = 10.0, 4.0
SPEED_CHANGE_S = 15.0  # non-uniform human speed: time share and distance share of the route differ
HUMAN_DURATION_S = 20.0
POLICY_START_S = 2.2
ROUTE_HEADING_RAD = 0.7
DEPARTURE_LIMIT_M = 2.1
SWERVE_START_M = 100.0
SWERVE_SLOPE = 0.25  # metres sideways per metre along


def human_distance(time_s):
    """Metres the human has driven at `time_s`."""
    return np.where(time_s <= SPEED_CHANGE_S, FAST_SPEED_MPS * time_s,
                    FAST_SPEED_MPS * SPEED_CHANGE_S + SLOW_SPEED_MPS * (time_s - SPEED_CHANGE_S))


ROUTE_END_M = float(human_distance(HUMAN_DURATION_S))
ROUTE_START_M = float(human_distance(POLICY_START_S))


def route_xy(along_m, left_m=0.0):
    """World points at distance `along_m` on the straight route, `left_m` to its left."""
    along_m, left_m = np.broadcast_arrays(along_m, left_m)
    local = np.stack([along_m, left_m], axis=-1)
    return WORLD_ORIGIN_M[:2] + local @ yaw_matrix(ROUTE_HEADING_RAD)[:2, :2].T


def sample_times(end_s, rate_hz):
    """(seconds, int64 microsecond timestamps) from 0 to end_s inclusive."""
    time_s = np.arange(int(round(end_s * rate_hz)) + 1) / rate_hz
    return time_s, QUERY_US + np.rint(time_s * MICROSECONDS).astype(np.int64)


def measure(metrics_module, ego_xy, ego_times_us):
    """route_metrics against the fixed human recording."""
    human_s, human_times_us = sample_times(HUMAN_DURATION_S, 10)
    return metrics_module.route_metrics(ego_xy, ego_times_us, route_xy(human_distance(human_s)), human_times_us,
                                        QUERY_US + int(POLICY_START_S * MICROSECONDS), DEPARTURE_LIMIT_M)


def test_route_metrics_perfect_and_slow_drives_complete_the_route():
    metrics_module = sim_module("closed_loop_metrics")
    time_limit_us = metrics_module.rollout_time_limit_us(int(HUMAN_DURATION_S * MICROSECONDS), 0.5)
    assert time_limit_us == int(HUMAN_DURATION_S / 0.5 * MICROSECONDS)
    for pace in (1.0, 0.5):
        arrival_s = POLICY_START_S + (HUMAN_DURATION_S - POLICY_START_S) / pace
        time_s, times_us = sample_times(min(arrival_s, time_limit_us / MICROSECONDS), 10)  # the simulator's cut-off
        human_clock_s = np.where(time_s <= POLICY_START_S, time_s, POLICY_START_S + pace * (time_s - POLICY_START_S))
        result = measure(metrics_module, route_xy(human_distance(human_clock_s)), times_us)
        assert result["route_completed"] == pytest.approx(1.0, abs=1e-3), pace
        # R9: distance in equal time, up to the human's arrival; the human slows near the end, so not `pace` itself
        car_m = float(human_distance(POLICY_START_S + pace * (HUMAN_DURATION_S - POLICY_START_S)))
        expected = (car_m - ROUTE_START_M) / (ROUTE_END_M - ROUTE_START_M)
        assert result["pace_ratio"] == pytest.approx(expected, abs=1e-3), pace
        assert not result["departed"]
        assert result["mean_sideways_m"] == pytest.approx(0.0, abs=1e-6)


def test_route_metrics_progress_is_distance_after_policy_start_up_to_departure():
    metrics_module = sim_module("closed_loop_metrics")
    time_s, times_us = sample_times(HUMAN_DURATION_S, 100)
    along_m = human_distance(time_s)
    driven_length_m = ROUTE_END_M - ROUTE_START_M

    # swerves out to either side, comes back, and reaches the end: only the part before the first departure counts
    departure_m = SWERVE_START_M + DEPARTURE_LIMIT_M / SWERVE_SLOPE
    offset_m = np.where(along_m <= 130.0, np.clip(along_m - SWERVE_START_M, 0.0, None) * SWERVE_SLOPE, 0.0)
    ramp_length_m = departure_m - SWERVE_START_M
    expected_mean_sideways = SWERVE_SLOPE * ramp_length_m**2 / 2 / (departure_m - ROUTE_START_M)
    for side in (1.0, -1.0):
        swerve = measure(metrics_module, route_xy(along_m, side * offset_m), times_us)
        assert swerve["departed"]
        assert swerve["route_completed"] == pytest.approx((departure_m - ROUTE_START_M) / driven_length_m, abs=3e-3)
        assert swerve["mean_sideways_m"] == pytest.approx(expected_mean_sideways, abs=0.01)

    stop_m = 96.0  # half the route's length, but 9.6 s of its 17.8 s
    stopped_partway = measure(metrics_module, route_xy(np.minimum(along_m, stop_m)), times_us)
    assert stopped_partway["route_completed"] == pytest.approx((stop_m - ROUTE_START_M) / driven_length_m, abs=3e-3)
    assert not stopped_partway["departed"]

    standing = measure(metrics_module, route_xy(np.minimum(along_m, ROUTE_START_M)), times_us)
    assert standing["route_completed"] == pytest.approx(0.0, abs=1e-3)
    assert standing["pace_ratio"] == pytest.approx(0.0, abs=1e-6)  # a standing car against a moving human

    # a sideways warm-up is the recording's business; driving on past the route end is not a departure
    long_time_s, long_times_us = sample_times(HUMAN_DURATION_S + 5.0, 10)
    past_end_m = np.where(long_time_s <= HUMAN_DURATION_S, human_distance(long_time_s),
                          ROUTE_END_M + FAST_SPEED_MPS * (long_time_s - HUMAN_DURATION_S))
    warmup_offset_m = np.where(long_time_s < POLICY_START_S - 0.05, 10.0, 0.0)
    overshoot = measure(metrics_module, route_xy(past_end_m, warmup_offset_m), long_times_us)
    assert overshoot["route_completed"] == pytest.approx(1.0, abs=1e-3)
    assert not overshoot["departed"]
    assert overshoot["mean_sideways_m"] == pytest.approx(0.0, abs=1e-6)


STAND_DISTANCE_M = 100.0
STAND_DURATION_S = 60.0  # long enough that summed millimetre noise would add about a metre of false road
ROLL_ON_M = 10.0


def standing_noise(count, seed):
    """Millimetre position noise, (count, 2)."""
    return np.random.default_rng(seed).normal(0.0, JITTER_M, (count, 2))


def test_route_metrics_ignores_position_noise_of_a_standing_human():
    metrics_module = sim_module("closed_loop_metrics")
    time_s, times_us = sample_times(STAND_DURATION_S, 10)
    stops_m = np.minimum(FAST_SPEED_MPS * time_s, STAND_DISTANCE_M)
    rolls_on_m = np.minimum(FAST_SPEED_MPS * time_s, STAND_DISTANCE_M + ROLL_ON_M)
    standing = stops_m == STAND_DISTANCE_M
    policy_start_us = QUERY_US + int(POLICY_START_S * MICROSECONDS)
    for seed in range(5):
        human_xy = route_xy(stops_m)
        human_xy[standing] += standing_noise(standing.sum(), seed)
        for ego_xy in (human_xy, route_xy(stops_m), route_xy(rolls_on_m)):
            result = metrics_module.route_metrics(ego_xy, times_us, human_xy, times_us, policy_start_us, DEPARTURE_LIMIT_M)
            assert not result["departed"], seed
            assert result["route_completed"] == pytest.approx(1.0, abs=5e-3), seed
        parked_xy = route_xy(np.zeros_like(time_s)) + standing_noise(len(time_s), seed)
        with pytest.raises(ValueError):  # there is no route
            metrics_module.route_metrics(parked_xy, times_us, parked_xy, times_us, policy_start_us, DEPARTURE_LIMIT_M)


def test_route_starts_where_the_car_is_at_policy_start():
    metrics_module = sim_module("closed_loop_metrics")
    time_s, times_us = sample_times(HUMAN_DURATION_S, 10)
    lead_m, stop_m = 15.0, 96.0  # the car begins ahead of where the human was at that moment
    result = measure(metrics_module, route_xy(np.minimum(human_distance(time_s) + lead_m, stop_m)), times_us)
    start_m = ROUTE_START_M + lead_m
    assert result["route_completed"] == pytest.approx((stop_m - start_m) / (ROUTE_END_M - start_m), abs=3e-3)


def test_nan_positions_are_refused():
    metrics_module, rollout_checks = sim_module("closed_loop_metrics"), sim_module("rollout_checks")
    time_s, times_us = sample_times(HUMAN_DURATION_S, 10)
    good_xy = route_xy(human_distance(time_s))
    bad_xy = good_xy.copy()
    bad_xy[len(bad_xy) // 2] = np.nan
    policy_start_us = QUERY_US + int(POLICY_START_S * MICROSECONDS)
    for case_name, ego_xy, human_xy in (("ego", bad_xy, good_xy), ("human", good_xy, bad_xy)):
        with pytest.raises(ValueError):
            metrics_module.route_metrics(ego_xy, times_us, human_xy, times_us, policy_start_us, DEPARTURE_LIMIT_M)
            pytest.fail(case_name)
    for field_name, index in (("ego_xy", WARMUP_STEPS + 5), ("planned_xy", (3, 40, 0)), ("human_xy", -1)):
        rollout = simulate("cruise", CRUISE_PLAN)
        rollout[field_name] = rollout[field_name].copy()
        rollout[field_name][index] = np.nan
        with pytest.raises(ValueError):
            rollout_checks.validate_rollouts([rollout])
            pytest.fail(field_name)


def test_one_run_key_must_keep_one_adapter_across_scenes():
    rollout_checks = sim_module("rollout_checks")
    second = {**simulate("cruise", CRUISE_PLAN, "scene-b"), "adapter_sha256": "1" * 64}
    with pytest.raises(ValueError):
        rollout_checks.validate_rollouts([simulate("cruise", CRUISE_PLAN), second])


def test_shared_images_are_refused_when_one_rollout_lacks_a_query():
    rollout_checks = sim_module("rollout_checks")
    for kept in (slice(None, -1), slice(1, None)):  # compared by query time, not by list position
        cruise, slow = simulate("cruise", CRUISE_PLAN), simulate("slow_left", SLOW_LEFT_PLAN)
        for field_name in ("planned_xy", "query_timestamps_us", "image_sha256"):
            slow[field_name] = slow[field_name][kept]
        rollout_checks.validate_rollouts([cruise, slow])
        with pytest.raises(ValueError):
            rollout_checks.validate_rollouts([cruise, {**slow, "image_sha256": cruise["image_sha256"][kept]}])


def test_policy_item_refuses_a_stale_camera():
    driver_input = sim_module("driver_input")
    max_age_s = yaml.safe_load((REPO_ROOT / "configs" / "train.yaml").read_text())["max_image_age_seconds"]
    newest_allowed = int(max_age_s * MICROSECONDS // FRAME_PERIOD_US)
    frames, poses = past_drive(*stored_frame_size())  # frames[n] is n frame periods old
    driver_input.build_policy_item(frames[newest_allowed:], poses, QUERY_US, PREPROCESS)
    hole_before_one_second = frames[:11] + frames[17:]  # newest frame for the -1 s input is then 0.65 s older
    for case_name, stale in (("stream stopped", frames[newest_allowed + 1 :]), ("hole", hole_before_one_second)):
        with pytest.raises(ValueError):
            driver_input.build_policy_item(stale, poses, QUERY_US, PREPROCESS)
            pytest.fail(case_name)


# --- boreas_to_ncore ---------------------------------------------------------------------------------------------

def test_project_lidar_to_image_on_hand_computed_points():
    boreas_to_ncore = sim_module("boreas_to_ncore")
    # lidar (x forward, y left, z up) -> camera (x right, y down, z forward), then a shift
    camera_from_lidar = np.array([[0.0, -1.0, 0.0, 0.5], [0.0, 0.0, -1.0, -0.25], [1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    projection = np.array([[100.0, 0.0, 320.0, 0.0], [0.0, 200.0, 240.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    points_lidar = np.array([
        [9.0, 0.0, 0.0],     # camera (0.5, -0.25, 10) -> (325, 235)
        [-5.0, 0.0, 0.0],    # depth -4: behind, although its quotient (307.5, 252.5) lies inside the image
        [4.0, 1.0, -0.5],    # camera (-0.5, 0.25, 5) -> (310, 250)
        [1.0, -10.0, 0.0],   # column 845: outside width 640
        [19.0, -2.0, 1.75],  # camera (2.5, -2, 20) -> (332.5, 220)
        [4.0, 0.0, -20.0],   # row 1030: outside height 480
    ])
    pixels, point_indices = boreas_to_ncore.project_lidar_to_image(points_lidar, camera_from_lidar, projection, (640, 480))
    assert list(point_indices) == [0, 2, 4]
    np.testing.assert_allclose(pixels, [[325.0, 235.0], [310.0, 250.0], [332.5, 220.0]], atol=1e-9)


def test_check_clip_role_follows_the_split_config():
    boreas_to_ncore = sim_module("boreas_to_ncore")
    train, heldout = "train_segment", "heldout_segment"
    drives = SPLITS["drives"]
    split_by_segment = "2021-01-26-11-22"  # snow_train on the train segment, test on the held-out one
    callers = ("closed_loop_eval", "smoke", "eval")
    val_clips = [(drives[role][0], train) for role in ("clear_val", "snow_val")]
    test_clips = [(recording, segment) for recording in ("2021-09-02-11-42", "2021-02-02-14-07")
                  for segment in (train, heldout)] + [(split_by_segment, heldout)]
    never = [(recording, segment) for role in ("clear_train", "snow_synth_source", "rain_train")
             for recording in drives[role] for segment in (train, heldout)]
    never += [(split_by_segment, train), ("2021-01-15-12-17", train), ("1999-01-01-00-00", train)]
    never += [(recording, heldout) for recording, _ in val_clips]

    def refused(recording, segment, caller, splits_config=SPLITS):
        """True when check_clip_role raises ValueError."""
        try:
            boreas_to_ncore.check_clip_role(recording, segment, splits_config, caller)
        except ValueError:
            return True
        return False

    for caller in callers:
        assert not any(refused(*clip, caller) for clip in val_clips), caller
        assert [clip for clip in never if not refused(*clip, caller)] == [], caller
        assert all(refused(*clip, caller) == (caller != "closed_loop_eval") for clip in test_clips), caller
    # roles come from the config passed in, not from a built-in list of recording ids
    moved = copy.deepcopy(SPLITS)
    moved["drives"]["clear_train"] += moved["drives"].pop("clear_val")
    moved["drives"]["clear_val"] = []
    assert refused(drives["clear_val"][0], train, "smoke", moved)


def test_identical_plans_are_refused_when_one_rollout_ended_earlier():
    rollout_checks = sim_module("rollout_checks")
    ended_early = 10  # queries (and car positions) the shorter rollout lacks
    for short_index in (0, 1):
        # same plans, but the second car lags a little, so its track and images differ
        pair = [simulate("first", SLOW_LEFT_PLAN), simulate("second", SLOW_LEFT_PLAN, tracking_gain=LAGGING_GAIN)]
        for field_name in ("planned_xy", "query_timestamps_us", "image_sha256", "ego_xy", "ego_timestamps_us"):
            pair[short_index][field_name] = pair[short_index][field_name][:-ended_early]
        with pytest.raises(ValueError, match="planned_xy"):
            rollout_checks.validate_rollouts(pair)
        pair[1]["planned_xy"] = pair[1]["planned_xy"].copy()
        pair[1]["planned_xy"][7, 40] += 0.01  # one common query differs, far beyond the tracked look-ahead
        rollout_checks.validate_rollouts(pair)


# --- rulings after the pre-commit review (R1-R5) -----------------------------------------------------------------

def test_two_selections_of_one_run_key_may_differ_or_coincide():
    rollout_checks = sim_module("rollout_checks")
    by_sim = simulate("sim", SLOW_LEFT_PLAN, selection="val_sim")
    by_real = {**simulate("sim", CRUISE_PLAN, selection="val_real"), "adapter_sha256": "1" * 64}
    rollout_checks.validate_rollouts([by_sim, by_real])  # two checkpoints of one run
    rollout_checks.validate_rollouts([by_sim, {**by_sim, "selection": "val_real"}])  # both picks are one checkpoint
    other_scene = simulate("sim", SLOW_LEFT_PLAN, "scene-b", selection="val_sim")
    with pytest.raises(ValueError, match="adapter"):  # one (run_key, selection), two adapters
        rollout_checks.validate_rollouts([by_sim, {**other_scene, "adapter_sha256": "1" * 64}])
    stolen = {**simulate("other", CRUISE_PLAN, selection="val_real"), "adapter_sha256": by_sim["adapter_sha256"]}
    with pytest.raises(ValueError, match="adapter"):  # two run_keys, one adapter
        rollout_checks.validate_rollouts([by_sim, stolen])


REPLAY_OFFSET_M = 0.03  # just beyond the replay position tolerance
SPEED_LAG_GAIN = 0.2  # per 0.1 s step: a first-order speed loop with a time constant of about 0.5 s


def test_a_slightly_offset_replay_is_refused_when_the_plan_is_slower_or_faster():
    rollout_checks = sim_module("rollout_checks")
    for factor in (0.9, 0.85, 1.1, 1.15):
        replay = simulate("replay", constant_plan(factor * HUMAN_STEP_M), follows_plan=False)
        driven = replay["ego_timestamps_us"] > replay["policy_start_us"]
        replay["ego_xy"][driven] += REPLAY_OFFSET_M * yaw_matrix(ROAD_HEADING_RAD)[:2, 1]
        with pytest.raises(ValueError):
            rollout_checks.validate_rollouts([replay])
            pytest.fail(str(factor))


def test_honest_lagging_cars_with_slower_plans_are_accepted():
    rollout_checks = sim_module("rollout_checks")
    forward = yaw_matrix(ROAD_HEADING_RAD)[:2, 0]
    for factor in (0.9, 0.85):
        plan = constant_plan(factor * HUMAN_STEP_M)
        rollout_checks.validate_rollouts([simulate("gain", plan, tracking_gain=LAGGING_GAIN)])
        lagged = simulate("lagged", plan)  # enters at the recorded speed and slows towards the plan's
        step_m = HUMAN_STEP_M
        for row in range(WARMUP_STEPS + 1, len(lagged["ego_xy"])):
            step_m += SPEED_LAG_GAIN * (factor * HUMAN_STEP_M - step_m)
            lagged["ego_xy"][row] = lagged["ego_xy"][row - 1] + step_m * forward
        rollout_checks.validate_rollouts([lagged])


STOP_FROM_S, STOP_UNTIL_S = 6.0, 12.0


def stopping_distance(time_s, creep_m):
    """Metres along the route: drive, creep `creep_m` during a stop, drive on."""
    before = FAST_SPEED_MPS * np.minimum(time_s, STOP_FROM_S)
    creep = creep_m * np.clip((time_s - STOP_FROM_S) / (STOP_UNTIL_S - STOP_FROM_S), 0.0, 1.0)
    return before + creep + FAST_SPEED_MPS * np.clip(time_s - STOP_UNTIL_S, 0.0, None)


def stop_metrics(metrics_module, ego_along_m, ego_times_us, creep_m, policy_start_s):
    """route_metrics against the recording with a stop."""
    human_s, human_times_us = sample_times(HUMAN_DURATION_S, 10)
    return metrics_module.route_metrics(route_xy(ego_along_m), ego_times_us, route_xy(stopping_distance(human_s, creep_m)),
                                        human_times_us, QUERY_US + int(policy_start_s * MICROSECONDS), DEPARTURE_LIMIT_M)


def test_replayed_pace_is_one_however_the_human_creeps_at_a_stop():
    metrics_module = sim_module("closed_loop_metrics")
    time_s, times_us = sample_times(HUMAN_DURATION_S, 10)
    for creep_m in (0.0, 0.05, 0.09):
        for policy_start_s in (POLICY_START_S, 9.0, 14.0):  # before, inside, after the stop
            result = stop_metrics(metrics_module, stopping_distance(time_s, creep_m), times_us, creep_m, policy_start_s)
            assert result["pace_ratio"] == pytest.approx(1.0, abs=1e-6), (creep_m, policy_start_s)


def test_identical_driving_is_refused_when_one_rollout_is_a_sample_shorter():
    rollout_checks = sim_module("rollout_checks")
    later_different = SLOW_LEFT_PLAN.copy()
    later_different[10:, 1] += 1.0  # same first second, so both cars drive the same
    for short_index in (0, 1):
        pair = [simulate("first", SLOW_LEFT_PLAN), simulate("second", later_different, driven_plan=SLOW_LEFT_PLAN)]
        pair[1]["image_sha256"] = [f"other {digest}" for digest in pair[1]["image_sha256"]]
        for field_name in ("ego_xy", "ego_timestamps_us"):
            pair[short_index][field_name] = pair[short_index][field_name][:-1]
        with pytest.raises(ValueError, match="ego_xy"):
            rollout_checks.validate_rollouts(pair)


def test_pace_of_a_departed_rollout_stops_distance_and_time_together():
    metrics_module = sim_module("closed_loop_metrics")
    time_s, times_us = sample_times(HUMAN_DURATION_S, 10)
    for departs_at_s in (5.0, 10.0, 17.0):
        offset_m = np.where(time_s >= departs_at_s - 0.05, 5.0, 0.0)
        result = measure(metrics_module, route_xy(human_distance(time_s), offset_m), times_us)
        assert result["departed"]
        assert result["pace_ratio"] == pytest.approx(1.0, abs=1e-6), departs_at_s
    for departs_at_s in (POLICY_START_S, POLICY_START_S + 0.1):  # already at the first driven sample
        offset_m = np.where(time_s >= departs_at_s - 0.05, 5.0, 0.0)
        result = measure(metrics_module, route_xy(human_distance(time_s), offset_m), times_us)
        assert result["departed"]
        assert result["route_completed"] == pytest.approx(0.0, abs=0.02)
        assert np.isnan(result["pace_ratio"]), departs_at_s  # empty window: nothing to compare with


# --- rulings after the re-review (R6, R7) ------------------------------------------------------------------------

WAIT_SPEED_MPS = 10.0  # the recording's speed in the R6 and R7 cases


def pace_against(metrics_module, human_along, car_speed_mps, car_end_s, car_end_m):
    """pace_ratio of a car replaying until policy start, then at a constant speed up to `car_end_m`."""
    human_s, human_times_us = sample_times(HUMAN_DURATION_S, 10)
    car_s, car_times_us = sample_times(car_end_s, 10)
    start_m = WAIT_SPEED_MPS * POLICY_START_S
    car_m = np.where(car_s <= POLICY_START_S, WAIT_SPEED_MPS * car_s, start_m + car_speed_mps * (car_s - POLICY_START_S))
    result = metrics_module.route_metrics(route_xy(np.minimum(car_m, car_end_m)), car_times_us,
                                          route_xy(human_along(human_s)), human_times_us,
                                          QUERY_US + int(POLICY_START_S * MICROSECONDS), DEPARTURE_LIMIT_M)
    assert not result["departed"]
    return result["pace_ratio"]


def test_pace_is_distance_in_equal_time_up_to_the_humans_arrival():
    metrics_module = sim_module("closed_loop_metrics")
    end_m = 97.0  # the 12.5 m/s car then arrives exactly on a sample

    def human_along(time_s):
        return np.minimum(WAIT_SPEED_MPS * time_s, end_m)  # arrives at 9.7 s, stands until 20 s

    speeds = (12.5, 10.0, 7.0, 5.0, 4.0, 0.0)
    paces = {speed: pace_against(metrics_module, human_along, speed, 30.0, end_m) for speed in speeds}
    assert paces == pytest.approx({speed: speed / WAIT_SPEED_MPS for speed in speeds}, abs=1e-6)


def test_a_car_that_reaches_the_waiting_human_has_caught_up():
    metrics_module = sim_module("closed_loop_metrics")
    stop_m, leaves_s = 50.0, 15.0

    def human_along(time_s):  # reaches 50 m at 5 s, waits until 15 s, reaches 100 m at 20 s
        return np.minimum(WAIT_SPEED_MPS * time_s, stop_m) + WAIT_SPEED_MPS * np.clip(time_s - leaves_s, 0.0, None)

    # rollout ends: as a 5 m/s car arrives (7.8 s), as a 4 m/s car arrives (9.2 s), after a 4 s wait (11.8 s)
    for speed_mps, car_end_s in ((5.0, 7.8), (4.0, 9.2), (5.0, 11.8)):
        assert pace_against(metrics_module, human_along, speed_mps, car_end_s, stop_m) == pytest.approx(1.0, abs=1e-6)
    # still there when the human has driven on to the end: 28 m against 78 m
    left_behind = pace_against(metrics_module, human_along, 5.0, HUMAN_DURATION_S, stop_m)
    assert left_behind == pytest.approx((stop_m - 22.0) / (100.0 - 22.0), abs=1e-6)


def test_honest_cars_whose_speed_lands_near_the_recordings_are_accepted():
    rollout_checks = sim_module("rollout_checks")
    scale = WAIT_SPEED_MPS * SIM_STEP_US / MICROSECONDS / HUMAN_STEP_M  # the 8 m/s simulator stretched to 10 m/s
    refused = {}
    for pace, gain in ((1.06, 0.95), (1.07, 0.95), (1.08, 0.95), (1.1, 0.85), (1.15, 0.85), (1.25, 0.85)):
        rollout = simulate("honest", constant_plan(pace * HUMAN_STEP_M), tracking_gain=gain)
        for field_name in ("ego_xy", "human_xy"):
            rollout[field_name] = WORLD_ORIGIN_M[:2] + scale * (rollout[field_name] - WORLD_ORIGIN_M[:2])
        rollout["planned_xy"] = scale * rollout["planned_xy"]
        try:
            rollout_checks.validate_rollouts([rollout])
        except ValueError as error:
            refused[pace, gain] = str(error)
    assert not refused


def test_pace_is_never_negative_and_undefined_while_the_human_stands():
    metrics_module = sim_module("closed_loop_metrics")

    def track(knot_times_s, knot_x_m):
        """(xy, timestamps_us) at 10 Hz, piecewise linear in time along y = 0."""
        time_s, times_us = sample_times(knot_times_s[-1], 10)
        x_m = np.interp(time_s, knot_times_s, knot_x_m)
        return np.stack([x_m, np.zeros_like(x_m)], axis=1), times_us

    def pace_of(human, ego, policy_start_s):
        return metrics_module.route_metrics(*ego, *human, QUERY_US + policy_start_s * MICROSECONDS, 2.0)["pace_ratio"]

    human = track([0, 5, 25, 45], [0, 5, 5, 15])  # stands at 5 m from 5 s to 25 s
    assert pace_of(human, human, 24) == pytest.approx(1.0, abs=1e-6)  # a replay
    # R8's car: 0.12 m from 24 s to 34 s, while the human goes from 5 m to 9.5 m
    crawler = track([0, 5, 33, 34], [0, 5, 5, 5.12])
    assert pace_of(human, crawler, 24) == pytest.approx(0.12 / 4.5, abs=1e-6)
    reverser = track([0, 5, 24, 34], [0, 5, 5, 3])
    assert pace_of(human, reverser, 24) == pytest.approx(0.0, abs=1e-6)  # never backwards
    mover = track([0, 5, 10, 20], [0, 5, 5, 8])  # 3 m from 10 s to 20 s, inside the human's stop
    for creep_m in (0.0, 0.05):  # below route_min_chord_m: nothing to compare with
        standing_human = track([0, 5, 25, 45], [0, 5, 5 + creep_m, 15])
        assert np.isnan(pace_of(standing_human, mover, 10)), creep_m
