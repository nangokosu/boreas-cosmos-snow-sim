"""Single-GPU stage-1 LoRA training loop for Alpamayo 2 Edge.

Run inside the Alpamayo env on a GPU node (python -m boreas_cosmos_diffusion.train_loop ...). Recipe, model and
transformers imports are lazy so this module imports outside the policy environment. Recipe facts (alpamayo-recipes f8528d4,
recipes/alpamayo2edge_sft/): joint loss models/sft.py:659-667; no gradient checkpointing in the joint stage
(sft.py:351-355); fp32 master weights + bf16 autocast (sft_base.yaml:109); AdamW/clip sft_base.yaml:93-102.
"""
import argparse
import json
import os
import random
import re
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"

# Pinned model repo, revision and load settings (the revision is also pinned in scripts/setup/policy_env.sh).
MODEL_REPO = "nvidia/Alpamayo2-Edge"
MODEL_REVISION = "b92b6aa326bd3e2235db28f248ad5a30b5890e64"  # pinned revision
# configs/model/release.yaml:3-16: fp32 master weights, bf16 compute via autocast, sdpa attention, joint stage.
MODEL_LOAD_KWARGS = dict(
    dtype=torch.float32, attn_implementation="sdpa", training_stage="joint", qk_gradient_layout=False,
    loss_weights={"future_traj": 1.0, "others": 1.0}, lm_token_loss_weights={"future_traj": 1.0, "text": 0.2},
    require_complete_weights=True,
)
# configs/preprocess/trajectory.yaml:2-5.
PREPROCESS_KWARGS = dict(components_order=["image", "traj_history", "prompt", "traj_future"],
                         components_prompt=["traj_future"], label_components=["traj_future"], generation_mode=False)
COLLATOR_MAX_LENGTH = 8192  # configs/sft_base.yaml:62 (a longer sequence raises, it is not truncated)
FRONT_CAMERA_INDEX = 1  # recipe driving_datasets.py:363
CHECKPOINT_PATTERN = re.compile(r"checkpoint-(\d+)")  # complete checkpoints only; temp dirs are '.checkpoint-N.tmp'
ADAPTER_SUBDIR = "adapter"
INIT_ADAPTER_SUBDIR = "init_adapter"  # stage 2: copy of the merged stage-1 adapter, so a checkpoint is self-contained
BASE_INIT_FROM = "base"  # runs.BASE_INIT; stage 1 starts from the original weights
TRAINING_STATE_NAME = "training_state.pt"
OPTIMIZER_NAME = "optimizer.pt"
LOSS_TERMS = ("loss", "vlm_ce", "expert_diffusion", "future_traj_ce")
TRAIN_DONE_FILE_NAME = "train_done.json"  # written last; its absence marks an unfinished run
ROW_HASH_KEY = "train_row_set_sha256"  # run_info.json copy, read by select_checkpoint
TRAIN_ROW_HASH_FILE_NAME = "train_row_set.sha256"  # rows of this run_dir's checkpoints; train.py never rewrites it


def adapter_metadata(base_metadata: dict, init_from: str, init_checkpoint_step: int | None) -> dict:
    """Adapter metadata: init_from always (predict needs it), init_checkpoint_step (provenance) only for stage 2."""
    metadata = {**base_metadata, "init_from": init_from}
    if init_checkpoint_step is not None:
        metadata["init_checkpoint_step"] = init_checkpoint_step
    return metadata


def build_param_groups(model: torch.nn.Module, base_learning_rate: float, lr_multiplier: dict, weight_decay: float) -> list:
    """AdamW groups over trainable params; lr = base x multiplier of the longest matching name prefix (1.0 if none)."""
    parameters_by_learning_rate: dict = {}
    for parameter_name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        matches = [(prefix, factor) for prefix, factor in lr_multiplier.items() if parameter_name.startswith(prefix)]
        factor = max(matches, key=lambda match: len(match[0]))[1] if matches else 1.0
        parameters_by_learning_rate.setdefault(base_learning_rate * factor, []).append(parameter)
    return [{"params": parameters, "lr": learning_rate, "weight_decay": weight_decay}
            for learning_rate, parameters in sorted(parameters_by_learning_rate.items())]


def shuffled_indices(dataset_length: int, seed: int, start_position: int, count: int):
    """Yield `count` sample indices of the seeded epoch-wise shuffle, starting at global position start_position.

    Epoch e is permutation(seed + e); position p maps to epoch p // length, offset p % length. Being a pure function of
    (seed, position), a resumed run continues the exact data order.
    """
    for position in range(start_position, start_position + count):
        epoch, offset = divmod(position, dataset_length)
        order = np.random.default_rng(seed + epoch).permutation(dataset_length)
        yield int(order[offset])


def save_checkpoint(output_dir, step: int, model, optimizer, data_position: int, metadata: dict, init_adapter_dir=None) -> Path:
    """Write checkpoint-<step>/ (adapter, optimizer, step, RNG states, data position, stage 2: init_adapter copy) to a temp dir, then rename."""
    from boreas_cosmos_diffusion.lora import save_adapter

    output_dir = Path(output_dir)
    final_dir = output_dir / f"checkpoint-{step}"
    temp_dir = output_dir / f".checkpoint-{step}.tmp"
    shutil.rmtree(temp_dir, ignore_errors=True)
    save_adapter(model, temp_dir / ADAPTER_SUBDIR, {**metadata, "step": step})
    if init_adapter_dir is not None:
        shutil.copytree(init_adapter_dir, temp_dir / INIT_ADAPTER_SUBDIR)
    torch.save(optimizer.state_dict(), temp_dir / OPTIMIZER_NAME)
    rng_state = {
        "torch_cpu": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    torch.save({"step": step, "data_position": data_position, "rng": rng_state}, temp_dir / TRAINING_STATE_NAME)
    shutil.rmtree(final_dir, ignore_errors=True)
    os.rename(temp_dir, final_dir)  # complete-only: the final name appears only once everything is written
    return final_dir


def find_latest_checkpoint(output_dir):
    """Newest complete checkpoint-<step> directory under output_dir, or None."""
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        return None
    complete = [(int(match.group(1)), path) for path in output_dir.iterdir()
                if path.is_dir() and (match := CHECKPOINT_PATTERN.fullmatch(path.name))]
    return max(complete)[1] if complete else None


def restore_checkpoint(checkpoint_dir, model, optimizer) -> dict:
    """Load adapter, optimizer state and RNG states; returns {"step", "data_position"}."""
    from boreas_cosmos_diffusion.lora import load_adapter

    checkpoint_dir = Path(checkpoint_dir)
    load_adapter(model, checkpoint_dir / ADAPTER_SUBDIR)
    optimizer.load_state_dict(torch.load(checkpoint_dir / OPTIMIZER_NAME))
    state = torch.load(checkpoint_dir / TRAINING_STATE_NAME, weights_only=False)
    restore_rng_state(checkpoint_dir)
    return {"step": state["step"], "data_position": state["data_position"]}


def restore_rng_state(checkpoint_dir) -> None:
    """Restore torch CPU/CUDA, numpy and python RNG states saved in checkpoint_dir."""
    rng = torch.load(Path(checkpoint_dir) / TRAINING_STATE_NAME, weights_only=False)["rng"]
    torch.set_rng_state(rng["torch_cpu"])
    np.random.set_state(rng["numpy"])
    random.setstate(rng["python"])
    if rng["torch_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["torch_cuda"])


def to_device(value, device: torch.device):
    """Recursively move tensors to device, floats as float32 (recipe trainer.py:149-166 keeps geometry in fp32)."""
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=torch.float32) if torch.is_floating_point(value) else value.to(device)
    return value


def load_model(snapshot_dir: str, device: torch.device):
    """Release checkpoint in the joint stage (fp32 master weights) on device."""
    from alpamayo2edge_sft.models.trainable_alpamayo2_edge import TrainableAlpamayo2Edge

    return TrainableAlpamayo2Edge.from_pretrained(snapshot_dir, **MODEL_LOAD_KWARGS).to(device)


class LazyPreprocess:
    """Picklable tokenisation callable: holds the model config, builds the recipe's preprocess fn on first call in each process."""

    def __init__(self, model_config):
        self.model_config = model_config
        self._function = None

    def __getstate__(self):
        return {"model_config": self.model_config, "_function": None}

    def __call__(self, **kwargs):
        if self._function is None:
            from alpamayo2edge_sft.processor import get_preprocess_data_fn_from_model_config

            self._function = get_preprocess_data_fn_from_model_config(self.model_config, **PREPROCESS_KWARGS)
        return self._function(**kwargs)


def build_loader(arguments, train_config: dict, data_config: dict, model, start_position: int):
    """BoreasDataset (train split) + seeded-order DataLoader over the remaining steps + recipe collator."""
    from alpamayo2edge_sft.processor import Alpamayo2EdgeCollator
    from boreas_cosmos_diffusion.alpamayo_adapter import make_boreas_dataset_class

    preprocess_config = data_config["preprocess"]
    dataset = make_boreas_dataset_class()(
        arguments.dataset_dir, arguments.manifest, arguments.labels, arguments.test_root, arguments.split_manifest,
        split="train", episode_ids=json.loads(arguments.train_episode_ids.read_text()), num_history_steps=None, model_config=model.config,  # recipe derives it from the checkpoint (:203-211)
        max_pose_gap_seconds=train_config["max_pose_gap_seconds"], max_image_age_seconds=train_config["max_image_age_seconds"],
        camera_pixel_bounds={FRONT_CAMERA_INDEX: [int(bound) for bound in preprocess_config["camera_pixel_bounds"]]},
    )
    # Counted from the built dataset, not the id file: the log shows what is really trained on.
    loaded_episodes = {record.episode_index for _, record in dataset._samples}
    print(f"TRAIN_ROWS: {len(dataset._samples)} TRAIN_EPISODES: {len(loaded_episodes)}", flush=True)
    if dataset.num_history_steps != preprocess_config["num_history_poses"]:
        raise SystemExit(f"checkpoint history steps {dataset.num_history_steps} != data_prep num_history_poses {preprocess_config['num_history_poses']}")
    # Tokenisation happens per sample inside the dataset, as the recipe does (workers run it in parallel).
    dataset.preprocess = LazyPreprocess(model.config)
    collator = Alpamayo2EdgeCollator(model.config, max_length=COLLATOR_MAX_LENGTH, pad_to_fixed_length=False)
    remaining_samples = (arguments.steps - start_position // train_config["batch_size"]) * train_config["batch_size"]
    sampler = list(shuffled_indices(len(dataset), arguments.seed, start_position, remaining_samples))
    loader_kwargs = {}
    if train_config["num_workers"] > 0:
        loader_kwargs["multiprocessing_context"] = train_config["dataloader_multiprocessing_context"]
    return torch.utils.data.DataLoader(
        dataset, batch_size=train_config["batch_size"], sampler=sampler, num_workers=train_config["num_workers"],
        collate_fn=collator, **loader_kwargs)


def build_checked_loader(arguments, train_config: dict, data_config: dict, model, start_position: int):
    """build_loader, then exit before step 1 unless its rows are exactly the run's episodes and, when a checkpoint is
    resumed (start_position > 0), the rows it was trained on; record them in the run_dir."""
    from boreas_cosmos_diffusion import train  # lazy: train imports this module
    from boreas_cosmos_diffusion.splits import read_episodes
    from boreas_cosmos_diffusion.training_data_checks import check_loaded_rows, row_set_sha256

    loader = build_loader(arguments, train_config, data_config, model, start_position)
    records = [record for _, record in loader.dataset._samples]
    episodes = read_episodes(arguments.dataset_dir / train.EPISODES_FILE_NAME)
    failures = check_loaded_rows(records, json.loads(arguments.train_episode_ids.read_text()), episodes)
    if failures:
        raise SystemExit("loaded training rows differ from the run's episode list:\n" + "\n".join(failures))
    row_hash = row_set_sha256(records)
    hash_path = arguments.output_dir / TRAIN_ROW_HASH_FILE_NAME
    if start_position > 0 and (not hash_path.exists() or hash_path.read_text().strip() != row_hash):
        raise SystemExit(f"cannot resume: {hash_path} is missing or records other training rows; move the run folder aside")
    hash_path.write_text(row_hash + "\n")
    run_info_path = arguments.output_dir / train.RUN_INFO_FILE_NAME
    loaded_rows = [episodes[record.episode_index] for record in records]
    run_info = {**json.loads(run_info_path.read_text()),
                "rows": len(records), "episodes": len({record.episode_index for record in records}),
                "rows_by_source": dict(Counter(row["source"] for row in loaded_rows)),
                "rows_by_trajectory_mode": dict(Counter(row["trajectory_mode"] for row in loaded_rows)),
                ROW_HASH_KEY: row_hash}
    run_info_path.write_text(json.dumps(run_info, indent=2) + "\n")
    return loader


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """The flags train.build_train_command passes."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for flag in ("dataset-dir", "manifest", "labels", "test-root", "split-manifest", "output-dir",
                 "train-episode-ids"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--init-from", default=BASE_INIT_FROM, help="init run_key recorded in adapter metadata")
    parser.add_argument("--init-adapter-dir", type=Path, default=None, help="stage 1: merged and frozen before the fresh LoRA")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--save-freq", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--resume", choices=["auto"], required=True)
    return parser.parse_args(argv)


def main() -> None:
    """Attach the adapters, resume if a checkpoint exists, check the loaded rows, train."""
    arguments = parse_arguments()
    if not torch.cuda.is_available():
        raise SystemExit("training needs a CUDA GPU")

    device = torch.device("cuda")
    train_config = yaml.safe_load((CONFIG_DIR / "train.yaml").read_text())
    data_config = yaml.safe_load((CONFIG_DIR / "data_prep.yaml").read_text())
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(arguments.seed)
    np.random.seed(arguments.seed)
    torch.manual_seed(arguments.seed)

    from huggingface_hub import snapshot_download
    from boreas_cosmos_diffusion.lora import attach_lora, prepare_stage2_model

    model = load_model(snapshot_download(MODEL_REPO, revision=MODEL_REVISION), device)
    if arguments.init_adapter_dir is not None:
        prepare_stage2_model(model, arguments.init_adapter_dir, train_config)  # merge stage-1 adapter, then fresh LoRA
    else:
        attach_lora(model, train_config["lora_target_patterns"], train_config["lora_rank"], train_config["lora_alpha"],
                    train_config["lora_dropout"])
    optimizer = torch.optim.AdamW(
        build_param_groups(model, train_config["learning_rate"], train_config["lr_multiplier"], train_config["weight_decay"]),
        betas=tuple(train_config["adam_betas"]), eps=train_config["adam_eps"], fused=True)

    step, data_position = 0, 0
    latest = find_latest_checkpoint(arguments.output_dir)  # --resume auto: newest complete checkpoint, else fresh
    if latest is not None:
        restored = restore_checkpoint(latest, model, optimizer)
        step, data_position = restored["step"], restored["data_position"]
        print(f"RESUMED from {latest} at step {step}", flush=True)

    loader = build_checked_loader(arguments, train_config, data_config, model, data_position)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    # The stage-1 adapter dir is <run_dir>/checkpoint-<step>/adapter; its parent name carries the selected step.
    init_checkpoint_step = None if arguments.init_adapter_dir is None else int(
        CHECKPOINT_PATTERN.fullmatch(arguments.init_adapter_dir.parent.name).group(1))
    metadata = adapter_metadata({"model_revision": MODEL_REVISION, "seed": arguments.seed, "steps": arguments.steps},
                                arguments.init_from, init_checkpoint_step)
    if latest is not None:
        restore_rng_state(latest)  # after building the loader, whose creation draws from the torch RNG
    model.train()
    for batch in loader:
        started = time.perf_counter()
        with torch.autocast(device.type, dtype=torch.bfloat16):
            output = model(**to_device(batch, device))
        output.loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, train_config["max_grad_norm"]))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        data_position += train_config["batch_size"]
        record = {name: float(getattr(output, name)) for name in LOSS_TERMS}
        record.update(grad_norm=grad_norm, seconds=time.perf_counter() - started)
        print(f"STEP {step}: " + " ".join(f"{name}={value:.6f}" for name, value in record.items()), flush=True)
        if step % arguments.save_freq == 0 or step == arguments.steps:
            print(f"CHECKPOINT {save_checkpoint(arguments.output_dir, step, model, optimizer, data_position, metadata, arguments.init_adapter_dir)}", flush=True)
    (arguments.output_dir / TRAIN_DONE_FILE_NAME).write_text(json.dumps({"step": step, **metadata}))


if __name__ == "__main__":
    main()
