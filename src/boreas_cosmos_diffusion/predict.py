"""Waypoint prediction: 64 ego-frame waypoints per manifest sample from an Alpamayo 2 Edge checkpoint (base + our LoRA).

Used by checkpoint selection (never touches test data) and, with for_eval=True, by eval.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from boreas_cosmos_diffusion import alpamayo_adapter, splits, train
from boreas_cosmos_diffusion.train_loop import ADAPTER_SUBDIR, BASE_INIT_FROM, INIT_ADAPTER_SUBDIR, MODEL_REPO, MODEL_REVISION

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
TEST_ROOT = REPO_ROOT / "data/processed/test"  # reserved for eval.py
# Inference settings of the one-camera path.
COMPONENTS_ORDER = ["image", "traj_history", "prompt", "traj_future"]
COMPONENTS_PROMPT = ["traj_future"]
LABEL_COMPONENTS = ["traj_future"]
DIFFUSION_STEPS = 10  # same value as the one-camera inference smoke test
NO_TEST_ROOT = Path("/dev/null/no-test-root")  # for_eval: a root nothing resolves under, so the adapter path guard passes
IMAGE_ITEM_KEYS = ("image_frames", "camera_indices", "absolute_timestamps", "camera_pixel_bounds")


def two_second_subset(waypoints: np.ndarray) -> np.ndarray:
    """(N,64,>=2) -> (N,10,2) forward/left at the primary-horizon scoring times.

    Scoring points are every 1/target_hz s up to primary_horizon_seconds; with waypoints every trajectory_step_s,
    point k (1-based) sits at index k * (1/target_hz / trajectory_step_s) - 1 (0.2 s steps -> waypoints 2, 4, ..., 20).
    """
    data_config = yaml.safe_load((CONFIG_DIR / "data_prep.yaml").read_text())["preprocess"]
    primary_horizon_seconds = yaml.safe_load((CONFIG_DIR / "eval.yaml").read_text())["primary_horizon_seconds"]
    scoring_period_s = 1.0 / data_config["target_hz"]
    waypoints_per_period = round(scoring_period_s / data_config["trajectory_step_s"])
    num_points = round(primary_horizon_seconds / scoring_period_s)
    indices = [point_number * waypoints_per_period - 1 for point_number in range(1, num_points + 1)]
    return np.asarray(waypoints)[:, indices, :2]


def _load_real_model(checkpoint_dir: Path, snapshot_dir):
    """Base model + our LoRA adapter on CUDA (lazy imports: recipe and CUDA exist only in the policy env on a GPU)."""
    import torch
    from huggingface_hub import snapshot_download

    from boreas_cosmos_diffusion.train_loop import load_model

    train_config = yaml.safe_load((CONFIG_DIR / "train.yaml").read_text())
    if snapshot_dir is None:
        snapshot_dir = snapshot_download(MODEL_REPO, revision=MODEL_REVISION)
    model = load_model(snapshot_dir, torch.device("cuda"))
    load_checkpoint_adapter(model, checkpoint_dir, train_config)
    model.eval()
    return model


def load_checkpoint_adapter(model, checkpoint_dir, train_config: dict) -> dict:
    """Rebuild the checkpoint's LoRA structure on `model` (stage 2: merge the checkpoint's own init_adapter copy first), load it, return metadata."""
    from boreas_cosmos_diffusion.lora import ADAPTER_CONFIG_NAME, attach_lora, load_adapter, prepare_stage2_model

    checkpoint_dir = Path(checkpoint_dir)
    adapter_dir = checkpoint_dir / ADAPTER_SUBDIR
    metadata = json.loads((adapter_dir / ADAPTER_CONFIG_NAME).read_text())["metadata"]
    if "init_from" not in metadata:
        raise ValueError(f"adapter metadata in {adapter_dir} has no init_from; cannot tell stage 1 from stage 2")
    if metadata["init_from"] == BASE_INIT_FROM:
        attach_lora(model, train_config["lora_target_patterns"], train_config["lora_rank"], train_config["lora_alpha"],
                    train_config["lora_dropout"])
    else:
        prepare_stage2_model(model, checkpoint_dir / INIT_ADAPTER_SUBDIR, train_config)
    return load_adapter(model, adapter_dir)


def _recipe_sample_fn(model):
    """Return sample_fn(model, item, generator) -> (64,3): the one-camera preprocess + anchored sampling."""
    import torch
    from alpamayo2edge_sft.models.public_inference import sample_anchored_trajectories
    from alpamayo2edge_sft.processor import Alpamayo2EdgeProcessor

    processor = Alpamayo2EdgeProcessor(model.config)
    device = next(model.parameters()).device

    def sample_fn(model, item, generator):
        sample = {key: item[key] for key in IMAGE_ITEM_KEYS}
        tokenized = processor.preprocess(sample, COMPONENTS_ORDER, COMPONENTS_PROMPT, LABEL_COMPONENTS,
                                         generation_mode=True)
        tokenized.pop("_label_components")
        tokenized.pop("_generation_mode")
        data = {
            "tokenized_data": {key: value.to(device) for key, value in tokenized.items()},
            # [B,1,20,3] and [B,1,20,3,3]: the item's history is (1,20,...), the sampler wants a batch axis too
            "ego_history_xyz": item["ego_history_xyz"].unsqueeze(0).to(device),
            "ego_history_rot": item["ego_history_rot"].unsqueeze(0).to(device),
        }
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
            pred_xyz, _, _ = sample_anchored_trajectories(
                model, data, diffusion_kwargs={"inference_step": DIFFUSION_STEPS, "generator": generator})
        return pred_xyz[0, 0, 0].float().cpu().numpy()

    return sample_fn


def predict_waypoints(checkpoint_dir, dataset_dir, sample_ids, eval_seed, *, for_eval=False, image_sample_ids=None,
                      model=None, sample_fn=None, snapshot_dir=None, test_root=TEST_ROOT) -> np.ndarray:
    """Predicted waypoints (N,64,3) float32, metres, ego frame, one row per id in sample_ids (manifest row indices).

    image_sample_ids: the images come from these rows; timestamps, ego history and targets stay sample_ids' own
    (place-reliance diagnostic). Unless for_eval, refuses any test episode. Each sample gets its own generator seeded eval_seed, so
    the output does not depend on the order of sample_ids. model/sample_fn injection skips loading (unit tests).
    """
    import torch

    dataset_dir = Path(dataset_dir)
    if for_eval:
        test_root = NO_TEST_ROOT  # eval.py is the one caller allowed to read data/processed/test
    records = alpamayo_adapter.read_manifest(dataset_dir / train.MANIFEST_FILE_NAME, dataset_dir, test_root)
    labels = alpamayo_adapter.load_labels(dataset_dir / alpamayo_adapter.LABELS_FILE_NAME, dataset_dir, test_root)
    if image_sample_ids is None:
        image_sample_ids = sample_ids
    if len(image_sample_ids) != len(sample_ids):
        raise ValueError("image_sample_ids must have the same length as sample_ids")
    if not for_eval:
        episodes = splits.read_episodes(dataset_dir / train.EPISODES_FILE_NAME)
        selected_episode_ids = {records[row_index].episode_index for row_index in [*sample_ids, *image_sample_ids]}
        splits.assert_no_test_episodes(selected_episode_ids, episodes)
    if sample_fn is None:
        model = _load_real_model(checkpoint_dir, snapshot_dir) if model is None else model
        sample_fn = _recipe_sample_fn(model)
    generator_device = next(model.parameters()).device if model is not None and hasattr(model, "parameters") else "cpu"

    predictions = []
    for sample_id, image_sample_id in zip(sample_ids, image_sample_ids):
        item = alpamayo_adapter.sample_to_recipe_item(records[sample_id], labels, alpamayo_adapter.load_jpeg,
                                                      dataset_dir, test_root)
        if image_sample_id != sample_id:
            image_item = alpamayo_adapter.sample_to_recipe_item(records[image_sample_id], labels,
                                                                alpamayo_adapter.load_jpeg, dataset_dir, test_root)
            item["image_frames"] = image_item["image_frames"]  # camera index and pixel bounds are one constant
        generator = torch.Generator(device=generator_device).manual_seed(eval_seed)
        predictions.append(np.asarray(sample_fn(model, item, generator), dtype=np.float32))
    return np.stack(predictions) if predictions else np.zeros((0, 0, 3), dtype=np.float32)
