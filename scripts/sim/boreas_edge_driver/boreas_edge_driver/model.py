"""Thin AlpaSim shell around core.BoreasPolicy, registered as `boreas_edge` in the alpasim.models group.

model.checkpoint_path names a small YAML file (ModelConfig accepts no extra keys): checkpoint_dir, run_key,
selection, output_dir, rig_from_ego (4x4), and optionally snapshot_dir (the base model) and session_seed.
"""

from pathlib import Path

import numpy as np
import torch
import yaml
from alpamayo2edge_sft.models import public_inference
from alpasim_driver.models.base import BaseTrajectoryModel, TrajectoryPrediction
from alpasim_utils.geometry import Pose

from boreas_cosmos_diffusion import metrics, predict
from boreas_cosmos_diffusion.lora import merge_lora

from .core import BoreasPolicy


def load_merged_infer(settings: dict):
    """(infer_fn, merged module names): base + adapter merged, sampled exactly as predict_waypoints samples.

    infer_fn(item, query_index) seeds with settings["session_seed"] (else configs/eval.yaml eval_seed) + query_index,
    as AlpaSim's own Alpamayo 2 Edge driver does: new noise at every query, the same noise at the same query for all
    compared models. A one-argument call is query 0, which is how open-loop predictions seed every frame.
    """
    model = predict._load_real_model(Path(settings["checkpoint_dir"]), settings.get("snapshot_dir"))
    merged_names = merge_lora(model)
    eval_seed = metrics.load_eval_config(predict.CONFIG_DIR / "eval.yaml")["eval_seed"]
    device = next(model.parameters()).device

    # _recipe_sample_fn returns positions only and binds the sampler when built: hand it one that keeps rotations.
    sampled = {}
    original_sampler = public_inference.sample_anchored_trajectories

    def keep_rotations(*args, **kwargs):
        result = original_sampler(*args, **kwargs)
        sampled["rotations"] = result[1][0, 0, 0].float().cpu().numpy()
        return result

    public_inference.sample_anchored_trajectories = keep_rotations
    try:
        sample_fn = predict._recipe_sample_fn(model)
    finally:
        public_inference.sample_anchored_trajectories = original_sampler

    base_seed = settings.get("session_seed", eval_seed)

    def infer_fn(item, query_index=0):
        generator = torch.Generator(device=device).manual_seed(base_seed + query_index)
        positions = sample_fn(model, item, generator)
        return np.asarray(positions, dtype=np.float32), sampled.pop("rotations")

    return infer_fn, merged_names


class BoreasEdgeModel(BaseTrajectoryModel):
    """One front camera and past ego poses in, 64 rig-frame poses at 0.1 s out."""

    def __init__(self, settings: dict, camera_id: str, context_length: int, output_frequency_hz: int):
        preprocess_config = yaml.safe_load((predict.CONFIG_DIR / "data_prep.yaml").read_text())["preprocess"]
        self._camera_id = camera_id
        self._context_length = context_length
        self._output_frequency_hz = output_frequency_hz
        self._policy = BoreasPolicy(settings, preprocess_config, lambda: load_merged_infer(settings))

    @classmethod
    def from_config(cls, model_cfg, device, camera_ids, context_length, output_frequency_hz):
        """Refuse configs our policy cannot serve, then load it."""
        preprocess_config = yaml.safe_load((predict.CONFIG_DIR / "data_prep.yaml").read_text())["preprocess"]
        if len(camera_ids) != 1:
            raise ValueError(f"boreas_edge takes one front camera, got {camera_ids}")
        if model_cfg.cfg_guidance_weight is not None:
            raise ValueError("boreas_edge takes no navigation guidance")
        if model_cfg.image_decode_device != "cpu" or model_cfg.num_trajectory_samples != 1:
            raise ValueError("boreas_edge needs image_decode_device=cpu and num_trajectory_samples=1")
        model_hz = round(1.0 / preprocess_config["trajectory_step_s"])
        if output_frequency_hz != model_hz:
            raise ValueError(f"boreas_edge plans at {model_hz} Hz, got output_frequency_hz={output_frequency_hz}")
        # Frames needed to reach the oldest input offset when the camera renders once per decision.
        needed_frames = round(-min(preprocess_config["input_frame_offsets_s"]) * model_hz) + 1
        if context_length is not None and context_length < needed_frames:
            raise ValueError(f"boreas_edge needs context_length >= {needed_frames}, got {context_length}")
        settings = yaml.safe_load(Path(model_cfg.checkpoint_path).read_text())
        return cls(settings, camera_ids[0], context_length or needed_frames, output_frequency_hz)

    @property
    def camera_ids(self) -> list[str]:
        """The one front camera."""
        return [self._camera_id]

    @property
    def context_length(self) -> int:
        """Camera frames the service keeps per query."""
        return self._context_length

    @property
    def output_frequency_hz(self) -> int:
        """Waypoint rate of the plan."""
        return self._output_frequency_hz

    def _encode_command(self, command) -> None:
        """The policy takes no driving command."""
        return None

    def predict(self, prediction_input) -> TrajectoryPrediction:
        """One plan; route and command are ignored, a navigation instruction is refused."""
        self._validate_cameras(prediction_input.camera_images)
        plan = self._policy.plan(prediction_input.camera_images, prediction_input.ego_pose_history,
                                 prediction_input.navigation)
        # float32 only here: AlpaSim's Pose.from_se3 takes nothing else.
        return TrajectoryPrediction(
            plan_positions=plan.positions[np.newaxis].astype(np.float32),
            plan_rotations=plan.rotations[np.newaxis].astype(np.float32),
            model_t0_us=plan.query_us,
            pose_local_to_rig_t0=Pose.from_se3(plan.local_from_rig_t0.astype(np.float32)),
            waypoint_timestamps_us=plan.timestamps_us)
