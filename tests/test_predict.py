"""predict acceptance tests (stub sample_fn, tiny fixture dataset in tmp_path)."""
import csv
import json
import shutil

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from boreas_cosmos_diffusion import predict
from boreas_cosmos_diffusion.lora import attach_lora, prepare_stage2_model
from boreas_cosmos_diffusion.train_loop import ADAPTER_SUBDIR, adapter_metadata, save_checkpoint

NUM_SAMPLES = 3
NUM_WAYPOINTS = 64
IMAGE_SIDE = 8
FRAMES_PER_SAMPLE = 2


@pytest.fixture
def dataset_dir(tmp_path):
    """3 samples, each its own episode (episode 2 is a test episode)."""
    dataset = tmp_path / "trainval"
    dataset.mkdir()
    rows = []
    for sample_index in range(NUM_SAMPLES):
        frame_paths = []
        for frame_index in range(FRAMES_PER_SAMPLE):
            name = f"frame_{sample_index}_{frame_index}.jpg"
            Image.fromarray(np.full((IMAGE_SIDE, IMAGE_SIDE, 3), 40 * sample_index + frame_index, np.uint8)).save(dataset / name)
            frame_paths.append(name)
        rows.append({"run_id": "run", "episode_index": sample_index, "timestamp_us": 1000 * sample_index,
                     "frame_paths": frame_paths, "frame_timestamps_us": [1000 * sample_index - 10, 1000 * sample_index],
                     "label_row": sample_index})
    (dataset / "manifest.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    history = np.arange(NUM_SAMPLES, dtype=np.float64).reshape(-1, 1, 1) * np.ones((NUM_SAMPLES, 20, 3))
    np.savez(dataset / "labels.npz", ego_history_xyz=history, ego_history_rot=np.zeros((NUM_SAMPLES, 20, 3, 3)),
             waypoints_xyz=np.zeros((NUM_SAMPLES, NUM_WAYPOINTS, 3)), waypoints_rot=np.zeros((NUM_SAMPLES, NUM_WAYPOINTS, 3, 3)))
    with open(dataset / "episodes.csv", "w", newline="") as episodes_file:
        writer = csv.DictWriter(episodes_file, fieldnames=["episode_index", "role", "drive_role"])
        writer.writeheader()
        for sample_index in range(NUM_SAMPLES):
            is_test = sample_index == NUM_SAMPLES - 1
            writer.writerow({"episode_index": sample_index, "role": "test_train_segment" if is_test else "train",
                             "drive_role": "test" if is_test else "clear_train"})
    return dataset


def stub_sample_fn(model, item, generator):
    """Output depends on the item (history, image) and on the generator draw."""
    noise = torch.rand(NUM_WAYPOINTS, 3, generator=generator)
    return (item["ego_history_xyz"][0, 0, 0] + item["image_frames"].float().mean() + noise).numpy()


def test_shapes_and_two_second_subset():
    waypoints = np.arange(2 * NUM_WAYPOINTS * 3, dtype=np.float32).reshape(2, NUM_WAYPOINTS, 3)
    subset = predict.two_second_subset(waypoints)
    assert subset.shape == (2, 10, 2)
    np.testing.assert_array_equal(subset, waypoints[:, [1, 3, 5, 7, 9, 11, 13, 15, 17, 19], :2])


def test_deterministic_and_order_independent(dataset_dir):
    forward = predict.predict_waypoints("unused", dataset_dir, [0, 1], 7, sample_fn=stub_sample_fn, test_root=dataset_dir.parent / "test")
    again = predict.predict_waypoints("unused", dataset_dir, [0, 1], 7, sample_fn=stub_sample_fn, test_root=dataset_dir.parent / "test")
    reverse = predict.predict_waypoints("unused", dataset_dir, [1, 0], 7, sample_fn=stub_sample_fn, test_root=dataset_dir.parent / "test")
    assert forward.shape == (2, NUM_WAYPOINTS, 3) and forward.dtype == np.float32
    np.testing.assert_array_equal(forward, again)
    np.testing.assert_array_equal(forward, reverse[::-1])
    swapped_images = predict.predict_waypoints("unused", dataset_dir, [0], 7, image_sample_ids=[1], sample_fn=stub_sample_fn,
                                               test_root=dataset_dir.parent / "test")
    assert not np.array_equal(swapped_images[0], forward[0])


def test_donor_images_keep_own_history_timestamps_and_targets(dataset_dir):
    items = {}

    def capture(key):
        def sample_fn(model, item, generator):
            items.setdefault(key, []).append(item)
            return np.zeros((NUM_WAYPOINTS, 3))
        return sample_fn

    keyword = dict(test_root=dataset_dir.parent / "test")
    predict.predict_waypoints("unused", dataset_dir, [0, 1], 0, sample_fn=capture("own"), **keyword)
    predict.predict_waypoints("unused", dataset_dir, [0, 1], 0, image_sample_ids=[1, 0], sample_fn=capture("shuffled"), **keyword)
    for position, donor_position in ((0, 1), (1, 0)):
        shuffled, own = items["shuffled"][position], items["own"][position]
        assert torch.equal(shuffled["image_frames"], items["own"][donor_position]["image_frames"])
        for key in ("absolute_timestamps", "ego_history_xyz", "ego_history_rot", "ego_future_xyz", "ego_future_rot"):
            assert torch.equal(shuffled[key], own[key]), key


def test_refuses_test_episode_unless_for_eval(dataset_dir):
    keyword = dict(sample_fn=stub_sample_fn, test_root=dataset_dir.parent / "test")
    with pytest.raises(ValueError, match="test episode"):
        predict.predict_waypoints("unused", dataset_dir, [NUM_SAMPLES - 1], 0, **keyword)
    # for_eval lifts the path guard too: the dataset sits under the (default-style) test root here
    under_test_root = dict(sample_fn=stub_sample_fn, test_root=dataset_dir.parent)
    with pytest.raises(ValueError):
        predict.predict_waypoints("unused", dataset_dir, [0], 0, **under_test_root)
    assert predict.predict_waypoints("unused", dataset_dir, [NUM_SAMPLES - 1], 0, for_eval=True, **under_test_root).shape == (1, NUM_WAYPOINTS, 3)

# --- stage-2 checkpoint round trip: train_loop save path -> predict loader ---


TINY_FEATURES = 6
TINY_SEED = 3
TINY_CONFIG = {"lora_target_patterns": [r"first", r"second"], "lora_rank": 2, "lora_alpha": 4.0, "lora_dropout": 0.0}
STAGE1_STEP = 5
STAGE2_STEP = 7


class TinyTwoLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(TINY_FEATURES, TINY_FEATURES)
        self.second = nn.Linear(TINY_FEATURES, TINY_FEATURES)

    def forward(self, inputs):
        return self.second(torch.relu(self.first(inputs)))


def tiny_base():
    torch.manual_seed(TINY_SEED)
    return TinyTwoLayer()


def randomise_lora_b(model, seed):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("lora_B"):
                param.copy_(torch.randn(param.shape, generator=generator))


def checkpoint_of(model, root, step, init_from, init_adapter_dir, init_checkpoint_step=None):
    optimizer = torch.optim.AdamW([param for param in model.parameters() if param.requires_grad])
    metadata = adapter_metadata({"model_revision": "r", "seed": 1, "steps": step}, init_from, init_checkpoint_step)
    return save_checkpoint(root, step, model, optimizer, 0, metadata, init_adapter_dir)


def test_stage2_checkpoint_is_self_contained_and_reloads_identically(tmp_path):
    stage1_model = tiny_base()
    attach_lora(stage1_model, TINY_CONFIG["lora_target_patterns"], 2, 4.0, 0.0)
    randomise_lora_b(stage1_model, 10)
    stage1_checkpoint = checkpoint_of(stage1_model, tmp_path / "stage1", STAGE1_STEP, "base", None)
    stage1_adapter_dir = stage1_checkpoint / ADAPTER_SUBDIR

    stage2_model = tiny_base()
    prepare_stage2_model(stage2_model, stage1_adapter_dir, TINY_CONFIG)
    randomise_lora_b(stage2_model, 11)
    stage2_checkpoint = checkpoint_of(stage2_model, tmp_path / "stage2", STAGE2_STEP, "shared/stage1/s1000",
                                      stage1_adapter_dir, STAGE1_STEP)
    features = torch.randn(3, TINY_FEATURES, generator=torch.Generator().manual_seed(12))
    expected_stage1 = stage1_model(features)
    expected_stage2 = stage2_model(features)

    # Move the checkpoint elsewhere and delete the stage-1 run: nothing may depend on the original paths.
    moved_checkpoint = tmp_path / "fetched" / stage2_checkpoint.name
    moved_checkpoint.parent.mkdir()
    shutil.move(stage2_checkpoint, moved_checkpoint)
    shutil.rmtree(tmp_path / "stage1")
    reloaded = tiny_base()
    metadata = predict.load_checkpoint_adapter(reloaded, moved_checkpoint, TINY_CONFIG)
    assert metadata["init_from"] == "shared/stage1/s1000" and metadata["init_checkpoint_step"] == STAGE1_STEP
    assert torch.allclose(reloaded(features), expected_stage2, atol=1e-6)
    assert not torch.allclose(expected_stage1, expected_stage2)  # the stage-2 delta is non-trivial


def test_stage1_checkpoint_metadata_has_init_from_only(tmp_path):
    model = tiny_base()
    attach_lora(model, TINY_CONFIG["lora_target_patterns"], 2, 4.0, 0.0)
    randomise_lora_b(model, 10)
    checkpoint = checkpoint_of(model, tmp_path / "stage1", STAGE1_STEP, "base", None)
    features = torch.randn(3, TINY_FEATURES, generator=torch.Generator().manual_seed(12))
    reloaded = tiny_base()
    metadata = predict.load_checkpoint_adapter(reloaded, checkpoint, TINY_CONFIG)
    assert metadata["init_from"] == "base" and "init_checkpoint_step" not in metadata
    assert torch.allclose(reloaded(features), model(features), atol=1e-6)
