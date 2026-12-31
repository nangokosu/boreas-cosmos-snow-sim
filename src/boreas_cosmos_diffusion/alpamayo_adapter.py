"""Boreas adapter for the Alpamayo 2 Edge SFT recipe.

Defines the per-sample manifest of data/processed/trainval/ (one JSON-lines record per query frame, see
ManifestRecord) and turns a record plus its labels.npz row into the dict that the recipe's
`_DrivingDataset.__getitem__` returns (alpamayo-recipes f8528d4, recipes/alpamayo2edge_sft/driving_datasets.py:339-374).
The recipe is not importable outside the policy environment, so only `make_boreas_dataset_class` imports it, lazily, there.

Labels: data prep writes a trainval-only `labels.npz` next to the manifest (never the global
data/processed/labels.npz, which holds test rows); `load_labels` refuses a labels file outside the dataset dir.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# Recipe default camera_pixel_bounds {1: [163840, 196608]} (driving_datasets.py:229-232): camera 1 = front-wide.
FRONT_CAMERA_INDEX = 1
DEFAULT_CAMERA_PIXEL_BOUNDS = {FRONT_CAMERA_INDEX: [163840, 196608]}
LABELS_FILE_NAME = "labels.npz"  # the trainval-only labels file written next to the manifest
LABEL_ARRAY_NAMES = ("ego_history_xyz", "ego_history_rot", "waypoints_xyz", "waypoints_rot")
UNIX_TIME_REFERENCE = "unix"  # the recipe's split manifest time_reference (driving_splits.py)
# The recipe only accepts the dataset names "once" and "tartan" in its split manifest (driving_splits.py:84).
RECIPE_DATASET_NAME = "once"
RECIPE_SPLIT_SCHEMA_VERSION = 1  # driving_splits.py:81
MICROSECONDS_PER_SECOND = 1e6


class ForbiddenTestPathError(ValueError):
    """Raised when a manifest, labels or frame path resolves under the test root or outside the dataset dir."""


@dataclass(frozen=True)
class ManifestRecord:
    """One query frame of data/processed/trainval/manifest.jsonl (the single definition of the schema).

    frame_paths: the input-frame JPEGs relative to the dataset dir, ordered by the config's input offsets
    (-2, -1, -0.5, -0.1, 0 s); frame_timestamps_us: their capture times (int64 microseconds, the file stems);
    label_row: row of labels.npz (ego_history_*, waypoints_*) holding this sample's labels.
    """
    run_id: str
    episode_index: int
    timestamp_us: int
    frame_paths: tuple
    frame_timestamps_us: tuple
    label_row: int


def assert_not_test_path(path, test_root) -> Path:
    """Return the resolved path, raising ForbiddenTestPathError if it lies under the resolved test root.

    Resolving first follows symlinks, so a link into test/ is refused wherever the link itself sits.
    """
    resolved = Path(path).resolve()
    if resolved.is_relative_to(Path(test_root).resolve()):
        raise ForbiddenTestPathError(f"{resolved} is under the test root {test_root} (reserved for eval.py)")
    return resolved


def resolve_inside_dataset(dataset_dir, relative_path, test_root) -> Path:
    """Resolve a path from the manifest/labels, refusing the test root and anything outside the dataset dir.

    An absolute `relative_path` replaces dataset_dir in the join, and `..` can climb out of it; both end up outside
    the resolved dataset dir and are refused.
    """
    dataset_dir = Path(dataset_dir).resolve()
    resolved = assert_not_test_path(dataset_dir / relative_path, test_root)
    if not resolved.is_relative_to(dataset_dir):
        raise ForbiddenTestPathError(f"{resolved} is outside the dataset dir {dataset_dir}")
    return resolved


def read_manifest(manifest_path, dataset_dir, test_root) -> list:
    """Parse the JSON-lines manifest into ManifestRecords, refusing test paths (manifest, dataset dir, every frame)."""
    assert_not_test_path(manifest_path, test_root)
    dataset_dir = assert_not_test_path(dataset_dir, test_root)
    records = []
    for line in Path(manifest_path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for frame_path in row["frame_paths"]:
            resolve_inside_dataset(dataset_dir, frame_path, test_root)
        if len(row["frame_paths"]) != len(row["frame_timestamps_us"]):
            raise ValueError(f"frame_paths and frame_timestamps_us differ in length for episode {row['episode_index']}")
        records.append(ManifestRecord(
            run_id=row["run_id"], episode_index=int(row["episode_index"]), timestamp_us=int(row["timestamp_us"]),
            frame_paths=tuple(row["frame_paths"]), frame_timestamps_us=tuple(int(frame_timestamp_us) for frame_timestamp_us in row["frame_timestamps_us"]),
            label_row=int(row["label_row"])))
    return records


def load_labels(labels_path, dataset_dir, test_root) -> dict:
    """Load the label arrays once into a dict; refuses a labels file outside the dataset dir (e.g. the global one)."""
    resolved = resolve_inside_dataset(dataset_dir, Path(labels_path).resolve(), test_root)
    with np.load(resolved) as npz_file:
        return {name: npz_file[name] for name in LABEL_ARRAY_NAMES}


def load_jpeg(path) -> np.ndarray:
    """Read a JPEG as a uint8 (H, W, 3) array."""
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def sample_to_recipe_item(record: ManifestRecord, labels, image_loader, dataset_dir, test_root,
                          camera_pixel_bounds=None) -> dict:
    """Build the recipe `__getitem__` dict (driving_datasets.py:339-374) for one manifest record.

    labels: mapping with ego_history_xyz/rot and waypoints_xyz/rot arrays indexed by label_row (float64 or float32;
    cast to float32 here, last). image_loader(path) -> uint8 (H, W, 3). One front camera: absent
    cameras are omitted, no masking (driving_datasets.py:7-9, :364). No tokenized_data: the dataset applies the
    trajectory-only preprocess (configs/preprocess/trajectory.yaml) on top of this dict.
    """
    images = [image_loader(resolve_inside_dataset(dataset_dir, frame_path, test_root)) for frame_path in record.frame_paths]
    if len({image.shape for image in images}) != 1:
        raise ValueError("Image dimensions change inside a temporal window")
    frame_timestamps = np.asarray(record.frame_timestamps_us, dtype=np.int64)
    row = record.label_row
    item = {
        "clip_id": record.run_id, "requested_t0_us": record.timestamp_us, "t0_us": record.timestamp_us,
        # [N,1,3,H,W]: N frames, one camera, channels first (driving_datasets.py:361)
        "image_frames": torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).unsqueeze(1),
        "camera_indices": torch.full((len(images),), FRONT_CAMERA_INDEX, dtype=torch.int64),
        "absolute_timestamps": torch.from_numpy(frame_timestamps.copy()),
        "relative_timestamps": torch.tensor((frame_timestamps - record.timestamp_us) / MICROSECONDS_PER_SECOND,
                                            dtype=torch.float32),
        "camera_pixel_bounds": DEFAULT_CAMERA_PIXEL_BOUNDS if camera_pixel_bounds is None else camera_pixel_bounds,
    }
    for item_name, label_name in (("ego_history_xyz", "ego_history_xyz"), ("ego_history_rot", "ego_history_rot"),
                                  ("ego_future_xyz", "waypoints_xyz"), ("ego_future_rot", "waypoints_rot")):
        # leading 1 = the single ego track (recipe shape (1, steps, ...)); float32 cast happens after all float64 work
        item[item_name] = torch.from_numpy(np.asarray(labels[label_name][row]).astype(np.float32)).unsqueeze(0)
    return item


def select_training_records(records, recording_ids, episode_ids) -> list:
    """Manifest records of the listed episodes within the listed recordings, manifest order kept.

    Both filters matter: run arms share recordings and differ only by episode. Raises ValueError when episode_ids is
    empty or a listed episode has no row (never train silently on less than the list).
    """
    wanted_episodes, wanted_recordings = set(episode_ids), set(recording_ids)
    if not wanted_episodes:
        raise ValueError("episode_ids is empty: nothing to train on")
    selected = [record for record in records
                if record.run_id in wanted_recordings and record.episode_index in wanted_episodes]
    missing_episodes = wanted_episodes - {record.episode_index for record in selected}
    if missing_episodes:
        raise ValueError(f"{len(missing_episodes)} listed episode(s) have no manifest row in the split's recordings: "
                         f"{sorted(missing_episodes)}")
    return selected


def build_split_manifest(train_run_ids, val_run_ids, recording_spans_us) -> dict:
    """The recipe's split-manifest JSON (driving_splits.py:77-111): recording ids per split + unix start/end times.

    recording_spans_us: {run_id: (start_time_us, end_time_us)}, covering every raw image/pose clock of that recording.
    """
    return {
        "schema_version": RECIPE_SPLIT_SCHEMA_VERSION, "dataset": RECIPE_DATASET_NAME,
        "train": list(train_run_ids), "val": list(val_run_ids),
        "recordings": {run_id: {"start_time_us": int(recording_spans_us[run_id][0]),
                                "end_time_us": int(recording_spans_us[run_id][1]), "time_reference": UNIX_TIME_REFERENCE}
                       for run_id in (*train_run_ids, *val_run_ids)},
    }


_DATASET_CLASS_NAME = "BoreasDataset"


def __getattr__(name):
    """Module-level lazy `BoreasDataset`, so instances pickle to DataLoader workers (forkserver unpickle resolves it here)."""
    if name == _DATASET_CLASS_NAME:
        return make_boreas_dataset_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def make_boreas_dataset_class():
    """Return BoreasDataset (built once, cached in module globals), a `_DrivingDataset` subclass reading our manifest (lazy import: recipe env only).

    The parent constructor still loads and audits the split manifest (24 h gap); samples then come from our
    manifest records of the listed episodes (of the split's recordings) instead of the recipe's pose indexing. Samples are stored as
    ({"name": run_id}, record) so the parent's `_finish` (max_samples subsample, empty check, clip_ids) works.
    """
    if _DATASET_CLASS_NAME in globals():
        return globals()[_DATASET_CLASS_NAME]
    from alpamayo2edge_sft.driving_datasets import _DrivingDataset  # noqa: PLC0415 - recipe exists only in the policy env

    class BoreasDataset(_DrivingDataset):
        """Boreas front-camera samples from data/processed/trainval/ in the recipe's batch layout."""

        def __init__(self, dataset_dir, manifest_path, labels_path, test_root, split_manifest, split="train", *,
                     episode_ids, num_history_steps,
                     max_pose_gap_seconds, max_image_age_seconds, **recipe_kwargs):
            super().__init__(str(dataset_dir), split_manifest, split, dataset=RECIPE_DATASET_NAME,
                             num_history_steps=num_history_steps, max_pose_gap_seconds=max_pose_gap_seconds,
                             max_image_age_seconds=max_image_age_seconds, **recipe_kwargs)
            self.test_root = Path(test_root).resolve()
            self.dataset_dir = assert_not_test_path(dataset_dir, self.test_root)
            records = read_manifest(manifest_path, self.dataset_dir, self.test_root)
            self._samples = [({"name": record.run_id}, record)
                             for record in select_training_records(records, self.selected_recordings, episode_ids)]
            self._labels = load_labels(labels_path, self.dataset_dir, self.test_root)
            self._finish()

        def __getitem__(self, index):
            _, record = self._samples[index]
            sample = sample_to_recipe_item(record, self._labels, load_jpeg, self.dataset_dir, self.test_root,
                                           self.camera_pixel_bounds)
            if self.preprocess is not None:
                sample["tokenized_data"] = self.preprocess(data=sample)
            return sample

    # Pickle by reference to the module-level name (fails for function-local classes).
    BoreasDataset.__module__ = __name__
    BoreasDataset.__qualname__ = _DATASET_CLASS_NAME
    globals()[_DATASET_CLASS_NAME] = BoreasDataset
    return BoreasDataset
