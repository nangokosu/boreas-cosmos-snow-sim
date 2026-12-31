"""The driver's AlpaSim-free part: simulator observations -> our policy's input -> plan in the rig frame.

Frames: "local" is the simulator's world, "rig" the simulator's vehicle frame, "ego" the frame of the training labels.
settings["rig_from_ego"] (4x4, T_rig_ego) links the last two, so T_local_ego = T_local_rig @ T_rig_ego,
and an ego-frame plan pose W becomes T_rig_ego @ W @ inv(T_rig_ego) in the rig frame.
"""

import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/sim, where driver_input lives

from driver_input import build_policy_item  # noqa: E402

from boreas_cosmos_diffusion.prediction_sets import adapter_sha256  # noqa: E402
from boreas_cosmos_diffusion.waypoints import MICROSECONDS_PER_SECOND  # noqa: E402

LOGGER = logging.getLogger(__name__)
ADAPTER_RECORD_NAME = "adapter.json"
QUERY_RECORD_NAME = "queries.npz"


class Plan(NamedTuple):
    """One plan, in the rig frame of the query."""

    positions: np.ndarray  # (T, 3)
    rotations: np.ndarray  # (T, 3, 3)
    query_us: int
    timestamps_us: np.ndarray  # (T,) uint64
    local_from_rig_t0: np.ndarray  # 4x4 rig pose at query_us


def pose_to_matrix(pose) -> np.ndarray:
    """A gRPC Pose (vec + quat, active local->rig) as a 4x4 float64 T_local_rig."""
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat([pose.quat.x, pose.quat.y, pose.quat.z, pose.quat.w]).as_matrix()
    matrix[:3, 3] = [pose.vec.x, pose.vec.y, pose.vec.z]
    return matrix


class BoreasPolicy:
    """Answers one driver query at a time and records it."""

    def __init__(self, settings: dict, preprocess_config: dict, load_infer):
        """settings: checkpoint_dir, run_key, selection, output_dir, rig_from_ego, optionally session_seed.

        load_infer() -> (infer_fn, merged module names); infer_fn(item, query_index) -> ((T,3), (T,3,3)) in the ego
        frame at the query, query_index counting the queries already answered. Raises FileNotFoundError without an
        adapter and FileExistsError when output_dir already holds queries.npz.
        """
        sha256 = adapter_sha256(settings["checkpoint_dir"])  # before the slow model load
        output_dir = Path(settings["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        self.record_path = output_dir / QUERY_RECORD_NAME
        if self.record_path.exists():
            raise FileExistsError(f"{self.record_path} holds an earlier server's queries; use a new output_dir")
        self.preprocess_config = preprocess_config
        self.rig_from_ego = np.asarray(settings["rig_from_ego"], dtype=np.float64)
        self.query_timestamps_us, self.planned_xy, self.image_sha256 = [], [], []
        self.infer_fn, merged_names = load_infer()
        if not merged_names:
            raise ValueError("no LoRA module was merged: this would be the base model")
        adapter_record = {"adapter_sha256": sha256, "run_key": settings["run_key"],
                          "selection": settings["selection"], "adapter_merged": True,
                          "num_merged_modules": len(merged_names), "checkpoint_dir": str(settings["checkpoint_dir"]),
                          "session_seed": settings.get("session_seed"),  # null: the eval seed
                          "driver_dir": str(Path(__file__).resolve().parent)}  # which copy of the code drove
        (output_dir / ADAPTER_RECORD_NAME).write_text(json.dumps(adapter_record, indent=2) + "\n")
        LOGGER.info("adapter loaded and merged: %s", adapter_record)

    def plan(self, camera_images: dict, ego_pose_history: list, navigation) -> Plan:
        """camera_images: {camera id: [(timestamp_us, uint8 HWC RGB), ...]}; ego_pose_history: PoseAtTime list.

        The query time is the newest ego pose; anything later than it is never read.
        """
        if len(camera_images) != 1:
            raise ValueError(f"this policy takes one camera, got {sorted(camera_images)}")
        if navigation is not None:
            raise ValueError("this policy takes no navigation instruction")
        if not ego_pose_history:
            raise ValueError("no ego pose yet")
        (frames,) = camera_images.values()
        rig_poses = {int(entry.timestamp_us): pose_to_matrix(entry.pose) for entry in ego_pose_history}
        query_us = max(rig_poses)
        # Catches a second rollout or session mixing into one record, not one whose clock starts after the last query.
        if self.query_timestamps_us and query_us <= self.query_timestamps_us[-1]:
            raise ValueError(f"query {query_us} us is not later than the previous {self.query_timestamps_us[-1]} us: "
                             "use one driver server per rollout")
        item = build_policy_item(frames, [(time_us, pose @ self.rig_from_ego) for time_us, pose in rig_poses.items()],
                                 query_us, self.preprocess_config)
        ego_positions, ego_rotations = self.infer_fn(item, len(self.query_timestamps_us))

        ego_plan = np.tile(np.eye(4), (len(ego_positions), 1, 1))
        ego_plan[:, :3, :3], ego_plan[:, :3, 3] = ego_rotations, ego_positions
        rig_plan = self.rig_from_ego @ ego_plan @ np.linalg.inv(self.rig_from_ego)
        step_us = round(self.preprocess_config["trajectory_step_s"] * MICROSECONDS_PER_SECOND)
        timestamps_us = (query_us + step_us * np.arange(1, len(ego_plan) + 1)).astype(np.uint64)

        newest_image = max((frame for frame in frames if frame[0] <= query_us), key=lambda frame: frame[0])[1]
        self._record(query_us, ego_positions[:, :2], np.ascontiguousarray(newest_image).tobytes())
        return Plan(rig_plan[:, :3, 3], rig_plan[:, :3, :3], query_us, timestamps_us, rig_poses[query_us])

    def _record(self, query_us: int, planned_xy: np.ndarray, image_bytes: bytes) -> None:
        """Append one query and republish queries.npz atomically, so a killed server leaves a readable file."""
        self.query_timestamps_us.append(query_us)
        self.planned_xy.append(np.asarray(planned_xy, dtype=np.float64))
        self.image_sha256.append(hashlib.sha256(image_bytes).hexdigest())
        partial_path = self.record_path.with_suffix(".partial")
        # shortcut: rewrites the whole file per query (tiny for a 20 s clip); append-only if rollouts get long.
        with open(partial_path, "wb") as partial_file:
            np.savez(partial_file, query_timestamps_us=np.asarray(self.query_timestamps_us, dtype=np.int64),
                     planned_xy=np.stack(self.planned_xy), image_sha256=np.asarray(self.image_sha256))
        os.replace(partial_path, self.record_path)
