"""The driver's AlpaSim-free core (frames of reference, refusals, query record)."""

import importlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts/sim/boreas_edge_driver"))

from boreas_edge_driver import core  # noqa: E402

PREPROCESS = yaml.safe_load((REPO_ROOT / "configs/data_prep.yaml").read_text())["preprocess"]
CAMERA_ID = "camera_front_wide_120fov"
FRAME_PERIOD_US = 100_000
QUERY_US = 1_700_000_000_000_000
SPEED_MPS = 8.0
PLAN_SPEED_MPS = 5.0
NUM_PLAN_POINTS = PREPROCESS["num_future_waypoints"]
CAR_YAW_RAD = np.pi / 2  # the car drives north in the local frame
# The ego frame (training labels) sits ahead of, beside and yawed from the simulator's rig.
RIG_FROM_EGO = np.eye(4)
RIG_FROM_EGO[:3, :3] = Rotation.from_euler("z", 10.0, degrees=True).as_matrix()
RIG_FROM_EGO[:3, 3] = [1.5, 0.3, 0.0]


def pose_message(time_us: int, matrix: np.ndarray) -> SimpleNamespace:
    """A stand-in for the gRPC PoseAtTime."""
    quat_x, quat_y, quat_z, quat_w = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return SimpleNamespace(timestamp_us=time_us, pose=SimpleNamespace(
        vec=SimpleNamespace(x=matrix[0, 3], y=matrix[1, 3], z=matrix[2, 3]),
        quat=SimpleNamespace(x=quat_x, y=quat_y, z=quat_z, w=quat_w)))


def rig_pose(seconds_before_query: float) -> np.ndarray:
    """T_local_rig of a car driving straight north."""
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("z", CAR_YAW_RAD).as_matrix()
    pose[:3, 3] = [100.0, 50.0 - SPEED_MPS * seconds_before_query, 2.0]
    return pose


def observation(query_us: int = QUERY_US):
    """(camera_images, ego_pose_history) covering the 2 s before the query."""
    steps = range(22, -1, -1)
    frames = [(query_us - step * FRAME_PERIOD_US, np.full((1024, 1224, 3), step, np.uint8)) for step in steps]
    poses = [pose_message(query_us - step * FRAME_PERIOD_US, rig_pose(step / 10)) for step in steps]
    return {CAMERA_ID: frames}, poses


def straight_plan_in_ego(item, query_index=0):
    """Fake inference: straight ahead in the ego frame at PLAN_SPEED_MPS."""
    times = PREPROCESS["trajectory_step_s"] * np.arange(1, NUM_PLAN_POINTS + 1)
    positions = np.stack([PLAN_SPEED_MPS * times, np.zeros_like(times), np.zeros_like(times)], axis=1)
    return positions, np.tile(np.eye(3), (NUM_PLAN_POINTS, 1, 1))


def make_policy(tmp_path, infer_fn=straight_plan_in_ego, with_adapter=True):
    """A policy on a fake checkpoint and a fake inference function."""
    checkpoint_dir = tmp_path / "checkpoint-1"
    (checkpoint_dir / "adapter").mkdir(parents=True, exist_ok=True)
    if with_adapter:
        (checkpoint_dir / "adapter" / "adapter.safetensors").write_bytes(b"weights")
    settings = {"checkpoint_dir": str(checkpoint_dir), "run_key": "snow/sim/s1000", "selection": "val_real",
                "output_dir": str(tmp_path / "out"), "rig_from_ego": RIG_FROM_EGO.tolist()}
    return core.BoreasPolicy(settings, PREPROCESS, lambda: (infer_fn, ["vlm.linear"]))


def test_plan_comes_back_in_the_rig_frame_of_a_moving_rotated_car(tmp_path):
    seen_items = []

    def recording_infer(item, query_index=0):
        seen_items.append(item)
        return straight_plan_in_ego(item)

    camera_images, poses = observation()
    plan = make_policy(tmp_path, recording_infer).plan(camera_images, poses, navigation=None)

    # the model saw the history of the EGO frame: identity at the query, the previous pose one step behind it
    history = seen_items[0]["ego_history_xyz"][0].numpy()
    ego_step = np.linalg.inv(RIG_FROM_EGO[:3, :3]) @ [SPEED_MPS * FRAME_PERIOD_US / 1e6, 0.0, 0.0]
    np.testing.assert_allclose(history[-1], 0.0, atol=1e-6)
    np.testing.assert_allclose(history[-2], -ego_step, atol=1e-5)

    # each plan pose, placed in the local frame, is the ego pose driving along its own x axis
    local_from_ego_t0 = rig_pose(0.0) @ RIG_FROM_EGO
    np.testing.assert_allclose(plan.local_from_rig_t0, rig_pose(0.0), atol=1e-9)
    for point_index in (0, NUM_PLAN_POINTS - 1):
        ego_future = np.eye(4)
        ego_future[0, 3] = PLAN_SPEED_MPS * PREPROCESS["trajectory_step_s"] * (point_index + 1)
        rig_future = local_from_ego_t0 @ ego_future @ np.linalg.inv(RIG_FROM_EGO)
        planned = np.eye(4)
        planned[:3, :3], planned[:3, 3] = plan.rotations[point_index], plan.positions[point_index]
        np.testing.assert_allclose(plan.local_from_rig_t0 @ planned, rig_future, atol=1e-6)
    assert plan.query_us == QUERY_US
    assert plan.timestamps_us.tolist() == [QUERY_US + 100_000 * step for step in range(1, NUM_PLAN_POINTS + 1)]


def test_refuses_two_cameras_navigation_and_a_missing_adapter(tmp_path):
    camera_images, poses = observation()
    policy = make_policy(tmp_path / "a")
    two_cameras = {**camera_images, "camera_front_tele_30fov": camera_images[CAMERA_ID]}
    with pytest.raises(ValueError, match="one camera"):
        policy.plan(two_cameras, poses, navigation=None)
    with pytest.raises(ValueError, match="navigation"):
        policy.plan(camera_images, poses, navigation=SimpleNamespace(instruction_text="turn left"))
    with pytest.raises(FileNotFoundError):
        make_policy(tmp_path / "b", with_adapter=False)


def test_query_record_keeps_every_completed_query_through_a_kill(tmp_path, monkeypatch):
    policy = make_policy(tmp_path)
    record_path = tmp_path / "out" / "queries.npz"
    for query_number in range(2):
        camera_images, poses = observation(QUERY_US + query_number * FRAME_PERIOD_US)
        policy.plan(camera_images, poses, navigation=None)

    def killed(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(core.os, "replace", killed)  # dies after writing the new file, before publishing it
    camera_images, poses = observation(QUERY_US + 2 * FRAME_PERIOD_US)
    with pytest.raises(KeyboardInterrupt):
        policy.plan(camera_images, poses, navigation=None)

    with np.load(record_path) as record:
        assert record["query_timestamps_us"].tolist() == [QUERY_US, QUERY_US + FRAME_PERIOD_US]
        assert record["planned_xy"].shape == (2, NUM_PLAN_POINTS, 2)
        np.testing.assert_allclose(record["planned_xy"][1, 0], [PLAN_SPEED_MPS * 0.1, 0.0])  # ego frame
        assert len(set(record["image_sha256"])) == 1  # both newest frames are the all-zero image
    adapter = json.loads((tmp_path / "out" / "adapter.json").read_text())
    assert adapter["adapter_merged"] is True and adapter["run_key"] == "snow/sim/s1000"
    assert adapter["session_seed"] is None  # the settings name none, so the eval seed is used
    assert adapter["driver_dir"] == str(Path(core.__file__).resolve().parent)
    with pytest.raises(FileExistsError):  # a restart must not overwrite the record of an earlier server
        make_policy(tmp_path)


def test_refuses_a_query_not_later_than_the_last_recorded_one(tmp_path):
    policy = make_policy(tmp_path)
    policy.plan(*observation(), navigation=None)
    for stale_us in (QUERY_US, QUERY_US - FRAME_PERIOD_US):  # repeated, then an earlier rollout clock
        with pytest.raises(ValueError, match=rf"{stale_us}.*{QUERY_US}.*one driver server per rollout"):
            policy.plan(*observation(stale_us), navigation=None)
    with np.load(tmp_path / "out" / "queries.npz") as record:
        assert record["query_timestamps_us"].tolist() == [QUERY_US]


def test_each_query_gets_the_next_seed(tmp_path):
    seen_indices = []

    def recording_infer(item, query_index=0):
        seen_indices.append(query_index)
        return straight_plan_in_ego(item)

    for policy in (make_policy(tmp_path / "first", recording_infer), make_policy(tmp_path / "second", recording_infer)):
        for query_number in range(3):
            policy.plan(*observation(QUERY_US + query_number * FRAME_PERIOD_US), navigation=None)
    assert seen_indices == [0, 1, 2, 0, 1, 2]  # a new policy restarts, so all models get the same noise per step


def import_model_shell(monkeypatch):
    """boreas_edge_driver.model with the recipe and AlpaSim packages (not installed here) stubbed."""
    stubs = {"alpamayo2edge_sft": {}, "alpamayo2edge_sft.models": {},
             "alpamayo2edge_sft.models.public_inference": {"sample_anchored_trajectories": None},
             "alpasim_driver": {}, "alpasim_driver.models": {},
             "alpasim_driver.models.base": {"BaseTrajectoryModel": object, "TrajectoryPrediction": object},
             "alpasim_utils": {}, "alpasim_utils.geometry": {"Pose": object}}
    for module_name, attributes in stubs.items():
        stub = ModuleType(module_name)
        stub.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, module_name, stub)
        parent_name, _, child_name = module_name.rpartition(".")
        if parent_name:
            setattr(sys.modules[parent_name], child_name, stub)
    monkeypatch.setitem(sys.modules, "boreas_edge_driver.model", None)  # so teardown drops the stubbed import
    del sys.modules["boreas_edge_driver.model"]
    return importlib.import_module("boreas_edge_driver.model")


@pytest.mark.parametrize("session_seed", [None, 7])
def test_the_sampling_seed_is_the_base_seed_plus_the_query_index(monkeypatch, session_seed):
    model = import_model_shell(monkeypatch)
    seeds = []

    def sample_fn(loaded_model, item, generator):
        seeds.append(generator.initial_seed())
        return np.zeros((NUM_PLAN_POINTS, 3))

    def bind_sample_fn(loaded_model):
        sampler = model.public_inference.sample_anchored_trajectories  # the keep_rotations wrapper

        def bound(loaded_model, item, generator):
            sampler()
            return sample_fn(loaded_model, item, generator)

        return bound

    fake_rotations = SimpleNamespace(float=lambda: SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: None)))
    monkeypatch.setattr(model.public_inference, "sample_anchored_trajectories",
                        lambda: (None, {(0, 0, 0): fake_rotations}))
    monkeypatch.setattr(model.predict, "_load_real_model", lambda *args: model.torch.nn.Linear(1, 1))
    monkeypatch.setattr(model.predict, "_recipe_sample_fn", bind_sample_fn)
    monkeypatch.setattr(model, "merge_lora", lambda loaded_model: ["vlm.linear"])
    eval_seed = model.metrics.load_eval_config(model.predict.CONFIG_DIR / "eval.yaml")["eval_seed"]
    settings = {"checkpoint_dir": "unused"} if session_seed is None else {"checkpoint_dir": "unused",
                                                                         "session_seed": session_seed}

    infer_fn, _ = model.load_merged_infer(settings)
    infer_fn({})
    infer_fn({}, 3)
    base_seed = eval_seed if session_seed is None else session_seed
    assert seeds == [base_seed, base_seed + 3]
