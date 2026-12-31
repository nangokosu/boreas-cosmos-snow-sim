"""Acceptance tests for alpamayo_adapter.py: recipe batch layout of a manifest sample, test-path refusal."""

import json
import sys
import types

import numpy as np
import pytest
import torch
from PIL import Image

from boreas_cosmos_diffusion.alpamayo_adapter import (ForbiddenTestPathError, ManifestRecord, load_jpeg, load_labels,
                                                      make_boreas_dataset_class, read_manifest, sample_to_recipe_item,
                                                      select_training_records)

NUM_INPUT_FRAMES = 5
NUM_HISTORY = 20
NUM_FUTURE = 64
IMAGE_HEIGHT, IMAGE_WIDTH = 6, 8
QUERY_TIMESTAMP_US = 1_600_000_000_000_000  # unix microseconds: large enough that float32 would lose precision
FRAME_OFFSETS_US = (-2_000_000, -1_000_000, -500_000, -100_000, 0)
FLOAT64_LABEL_VALUE = 0.1 + 1e-12  # not representable in float32: shows the cast happens on the way out


def _write_dataset(dataset_dir):
    """A one-sample dataset: 5 JPEGs, a labels.npz with float64 labels, and a JSON-lines manifest."""
    frame_timestamps = [QUERY_TIMESTAMP_US + offset for offset in FRAME_OFFSETS_US]
    for frame_timestamp in frame_timestamps:
        Image.fromarray(np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), np.uint8)).save(dataset_dir / f"{frame_timestamp}.jpg")
    labels = {
        "ego_history_xyz": np.full((1, NUM_HISTORY, 3), FLOAT64_LABEL_VALUE),
        "ego_history_rot": np.tile(np.eye(3), (1, NUM_HISTORY, 1, 1)),
        "waypoints_xyz": np.full((1, NUM_FUTURE, 3), FLOAT64_LABEL_VALUE),
        "waypoints_rot": np.tile(np.eye(3), (1, NUM_FUTURE, 1, 1)),
    }
    np.savez(dataset_dir / "labels.npz", **labels)
    row = dict(run_id="2021-01-01-00-00", episode_index=3, timestamp_us=QUERY_TIMESTAMP_US,
               frame_paths=[f"{frame_timestamp}.jpg" for frame_timestamp in frame_timestamps],
               frame_timestamps_us=frame_timestamps, label_row=0)
    (dataset_dir / "manifest.jsonl").write_text(json.dumps(row) + "\n")
    return labels


def test_manifest_sample_round_trips_to_recipe_layout(tmp_path):
    labels = _write_dataset(tmp_path)
    test_root = tmp_path / "no_test_here"
    (record,) = read_manifest(tmp_path / "manifest.jsonl", tmp_path, test_root)
    loaded_labels = load_labels(tmp_path / "labels.npz", tmp_path, test_root)
    assert isinstance(loaded_labels, dict) and set(loaded_labels) == set(labels)
    item = sample_to_recipe_item(record, loaded_labels, load_jpeg, tmp_path, test_root)
    assert item["image_frames"].shape == (NUM_INPUT_FRAMES, 1, 3, IMAGE_HEIGHT, IMAGE_WIDTH)
    assert item["image_frames"].dtype == torch.uint8
    assert item["camera_indices"].dtype == torch.int64 and item["camera_indices"].shape == (NUM_INPUT_FRAMES,)
    assert item["absolute_timestamps"].dtype == torch.int64 and int(item["absolute_timestamps"][-1]) == QUERY_TIMESTAMP_US
    assert item["relative_timestamps"].dtype == torch.float32
    assert item["relative_timestamps"].tolist() == pytest.approx([-2.0, -1.0, -0.5, -0.1, 0.0])
    assert item["t0_us"] == QUERY_TIMESTAMP_US and item["clip_id"] == "2021-01-01-00-00"
    for name, steps in (("history", NUM_HISTORY), ("future", NUM_FUTURE)):
        assert item[f"ego_{name}_xyz"].shape == (1, steps, 3) and item[f"ego_{name}_xyz"].dtype == torch.float32
        assert item[f"ego_{name}_rot"].shape == (1, steps, 3, 3) and item[f"ego_{name}_rot"].dtype == torch.float32
    # float64 labels are cast to float32 only at the very end
    assert item["ego_future_xyz"][0, 0, 0].item() == float(np.float32(FLOAT64_LABEL_VALUE))


def _manifest_row(frame_path):
    return dict(run_id="r", episode_index=0, timestamp_us=1, frame_paths=[frame_path] * NUM_INPUT_FRAMES,
                frame_timestamps_us=[1] * NUM_INPUT_FRAMES, label_row=0)


def test_test_and_outside_paths_are_refused(tmp_path):
    processed_dir = tmp_path / "data" / "processed"
    test_dir = processed_dir / "test"
    test_dir.mkdir(parents=True)
    _write_dataset(test_dir)
    trainval_dir = processed_dir / "trainval"
    trainval_dir.mkdir()
    (trainval_dir / "link_to_test").symlink_to(test_dir)
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "frame.jpg").write_bytes(b"")
    manifest_path = trainval_dir / "manifest.jsonl"
    # the test dir itself; a ../test climb; a symlink into test/; an absolute path; a labels file outside the dataset
    with pytest.raises(ForbiddenTestPathError):
        read_manifest(test_dir / "manifest.jsonl", test_dir, test_dir)
    for bad_frame_path in ("../test/x.jpg", "link_to_test/x.jpg", str(tmp_path / "elsewhere" / "frame.jpg")):
        manifest_path.write_text(json.dumps(_manifest_row(bad_frame_path)) + "\n")
        with pytest.raises(ForbiddenTestPathError):
            read_manifest(manifest_path, trainval_dir, test_dir)
    with pytest.raises(ForbiddenTestPathError):
        load_labels(test_dir / "labels.npz", trainval_dir, test_dir)


def test_boreas_dataset_constructs_on_stub_recipe_parent(tmp_path, monkeypatch):
    """clear_train regression: the parent's `_finish` must work on our samples (recipe stub, mirrors driving_datasets.py)."""
    class StubDrivingDataset:
        def __init__(self, root, split_manifest, split, *, dataset, **recipe_kwargs):
            self.selected_recordings = list(split_manifest[split])
            self.camera_pixel_bounds = None
            self.preprocess = None
            self.max_samples = None
            self._samples = []

        def _finish(self):
            if not self._samples:
                raise ValueError("No complete image/history/future windows remain")
            self.clip_ids = [item[0]["name"] for item in self._samples]

        def __len__(self):
            return len(self._samples)

    recipe_package = types.ModuleType("alpamayo2edge_sft")
    recipe_module = types.ModuleType("alpamayo2edge_sft.driving_datasets")
    recipe_module._DrivingDataset = StubDrivingDataset
    monkeypatch.setitem(sys.modules, "alpamayo2edge_sft", recipe_package)
    monkeypatch.setitem(sys.modules, "alpamayo2edge_sft.driving_datasets", recipe_module)
    _write_dataset(tmp_path)
    dataset = make_boreas_dataset_class()(
        tmp_path, tmp_path / "manifest.jsonl", tmp_path / "labels.npz", tmp_path / "no_test_here",
        {"train": ["2021-01-01-00-00"]}, num_history_steps=NUM_HISTORY, max_pose_gap_seconds=1.0,
        max_image_age_seconds=1.0, episode_ids=[3])
    assert len(dataset) == 1 and dataset.clip_ids == ["2021-01-01-00-00"]
    assert dataset[0]["image_frames"].shape == (NUM_INPUT_FRAMES, 1, 3, IMAGE_HEIGHT, IMAGE_WIDTH)


def test_boreas_dataset_pickles_round_trip(tmp_path, monkeypatch):
    """DataLoader workers (forkserver) unpickle the dataset by module-level name."""
    import pickle

    import boreas_cosmos_diffusion.alpamayo_adapter as adapter

    class StubDrivingDataset:
        def __init__(self, root, split_manifest, split, *, dataset, **recipe_kwargs):
            self.selected_recordings = list(split_manifest[split])
            self.camera_pixel_bounds = None
            self.preprocess = None

        def _finish(self):
            self.clip_ids = [item[0]["name"] for item in self._samples]

        def __len__(self):
            return len(self._samples)

    recipe_module = types.ModuleType("alpamayo2edge_sft.driving_datasets")
    recipe_module._DrivingDataset = StubDrivingDataset
    monkeypatch.setitem(sys.modules, "alpamayo2edge_sft", types.ModuleType("alpamayo2edge_sft"))
    monkeypatch.setitem(sys.modules, "alpamayo2edge_sft.driving_datasets", recipe_module)
    monkeypatch.delitem(adapter.__dict__, "BoreasDataset", raising=False)
    _write_dataset(tmp_path)
    dataset = adapter.make_boreas_dataset_class()(
        tmp_path, tmp_path / "manifest.jsonl", tmp_path / "labels.npz", tmp_path / "no_test_here",
        {"train": ["2021-01-01-00-00"]}, num_history_steps=NUM_HISTORY, max_pose_gap_seconds=1.0,
        max_image_age_seconds=1.0, episode_ids=[3])
    restored = pickle.loads(pickle.dumps(dataset))
    assert type(restored) is adapter.BoreasDataset and restored.clip_ids == dataset.clip_ids
    monkeypatch.delitem(adapter.__dict__, "BoreasDataset", raising=False)


def _record(episode_index, timestamp_us, run_id="2021-01-01-00-00"):
    """A manifest record carrying only what row selection reads."""
    return ManifestRecord(run_id=run_id, episode_index=episode_index, timestamp_us=timestamp_us, frame_paths=(),
                          frame_timestamps_us=(), label_row=0)


def test_select_training_records_keeps_only_listed_episodes_in_manifest_order():
    """Two episodes of one recording, one listed: only that one loads; another recording is dropped too."""
    records = [_record(1, 30), _record(0, 10), _record(1, 40), _record(1, 50, run_id="other")]
    kept = select_training_records(records, ["2021-01-01-00-00"], [1])
    assert [record.timestamp_us for record in kept] == [30, 40]


def test_select_training_records_raises_on_missing_or_empty_episodes():
    """A listed episode absent from the manifest (named) and an empty list both refuse."""
    records = [_record(0, 10)]
    with pytest.raises(ValueError, match="7"):
        select_training_records(records, ["2021-01-01-00-00"], [0, 7])
    with pytest.raises(ValueError, match="empty"):
        select_training_records(records, ["2021-01-01-00-00"], [])
