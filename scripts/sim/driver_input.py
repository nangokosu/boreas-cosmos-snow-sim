"""Policy input for one closed-loop query, built to match the open-loop loader."""

from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from boreas_cosmos_diffusion.alpamayo_adapter import ManifestRecord, sample_to_recipe_item
from boreas_cosmos_diffusion.download import crop_box_for_aspect, size_within_pixel_bounds
from boreas_cosmos_diffusion.waypoints import MICROSECONDS_PER_SECOND, ego_history, input_frame_indices

TRAIN_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "train.yaml"

SIMULATOR_CLIP_ID = "closed_loop"  # the recipe's clip_id key; not a model input
# sample_to_recipe_item only reads frames from inside a dataset dir; the frames here are in memory, keyed by file name.
IN_MEMORY_DATASET_DIR = Path(__file__).resolve().parent
UNUSED_TEST_ROOT = IN_MEMORY_DATASET_DIR / "no_test_root"


def to_training_frame(image: np.ndarray, preprocess_config: dict) -> np.ndarray:
    """Center-crop rows to the training aspect and resize to the stored training size, as download.py does."""
    aspect_width, aspect_height = (int(part) for part in preprocess_config["crop_aspect"].split(":"))
    size = size_within_pixel_bounds(aspect_width, aspect_height, *preprocess_config["camera_pixel_bounds"])
    crop_box = crop_box_for_aspect(image.shape[0], image.shape[1], preprocess_config["crop_aspect"])
    return np.array(Image.fromarray(image).crop(crop_box).resize(size, Image.LANCZOS))


def build_policy_item(camera_frames, ego_poses, query_timestamp_us, preprocess_config, camera_pixel_bounds=None) -> dict:
    """The recipe item (without its future) for the moment `query_timestamp_us`.

    camera_frames: (timestamp_us, uint8 (H, W, 3) RGB) pairs; ego_poses: (timestamp_us, 4x4 float64 T_world_ego)
    pairs; both in any order. Anything later than the query is dropped first, so the future cannot be used.
    ego_poses must already be the calibrated ego frame (its origin and the per-drive yaw correction): the
    caller applies them, nothing here does.
    Known difference from training, to be measured when the driver runs: these frames skip the JPEG round trip.

    Raises:
        ValueError: no frame or pose old enough, a chosen frame staler than train.yaml max_image_age_seconds, or no
            pose at the query time itself.
    """
    images = {timestamp: image for timestamp, image in camera_frames if timestamp <= query_timestamp_us}
    poses = {timestamp: pose for timestamp, pose in ego_poses if timestamp <= query_timestamp_us}
    if not images or not poses:
        raise ValueError(f"no camera frame or ego pose at or before the query {query_timestamp_us} us")

    # The query need not be a frame time: append it, then map it back to the latest past frame.
    frame_times = sorted(images)
    indices = input_frame_indices(np.array(frame_times + [query_timestamp_us], dtype=np.int64), len(frame_times),
                                  preprocess_config["input_frame_offsets_s"])
    chosen_times = [frame_times[min(index, len(frame_times) - 1)] for index in indices]

    max_age_s = yaml.safe_load(TRAIN_CONFIG.read_text())["max_image_age_seconds"]  # the recipe's own limit
    for offset_s, chosen_time in zip(preprocess_config["input_frame_offsets_s"], chosen_times):
        target_us = query_timestamp_us + round(offset_s * MICROSECONDS_PER_SECOND)
        if target_us - chosen_time > max_age_s * MICROSECONDS_PER_SECOND:
            raise ValueError(f"the frame for offset {offset_s} s is older than its target by more than {max_age_s} s")

    pose_times = sorted(poses)
    history_xyz, history_rot = ego_history(
        np.stack([poses[timestamp] for timestamp in pose_times]), np.array(pose_times, dtype=np.int64),
        query_timestamp_us, preprocess_config["num_history_poses"], preprocess_config["trajectory_step_s"],
        np.eye(4))  # the poses are already in the ego frame

    frames_by_name = {f"{timestamp}.jpg": to_training_frame(images[timestamp], preprocess_config)
                      for timestamp in chosen_times}
    record = ManifestRecord(SIMULATOR_CLIP_ID, 0, query_timestamp_us,
                            tuple(f"{timestamp}.jpg" for timestamp in chosen_times), tuple(chosen_times), 0)
    # The adapter also reads future labels; give it empty-valued ones and drop them from the item.
    labels = {"ego_history_xyz": history_xyz[None], "ego_history_rot": history_rot[None],
              "waypoints_xyz": np.zeros((1, 1, 3)), "waypoints_rot": np.zeros((1, 1, 3, 3))}
    item = sample_to_recipe_item(record, labels, lambda path: frames_by_name[path.name], IN_MEMORY_DATASET_DIR,
                                 UNUSED_TEST_ROOT, camera_pixel_bounds)
    return {key: value for key, value in item.items() if not key.startswith("ego_future")}
