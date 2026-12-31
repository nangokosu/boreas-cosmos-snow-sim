"""Plain-torch LoRA (no peft): wrap nn.Linear layers, save and load adapter-only checkpoints.

LoRA math: a frozen linear computes y = W x + b. The wrapper adds a low-rank update
y = W x + b + (alpha / rank) * B (A x), with A (rank x in) and B (out x rank). B starts at zero,
so the wrapped model equals the base model until B is trained; only A and B receive gradients.
"""
import json
import math
import re
from pathlib import Path

import torch
from torch import nn

ADAPTER_CONFIG_NAME = "adapter_config.json"
ADAPTER_WEIGHTS_SAFETENSORS = "adapter.safetensors"
ADAPTER_WEIGHTS_TORCH = "adapter.pt"
LORA_PARAM_NAMES = ("lora_A", "lora_B")


class LoRALinear(nn.Module):
    """A frozen nn.Linear plus a trainable low-rank update."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.alpha = alpha
        self.scale = alpha / rank  # LoRA update is scaled by alpha / rank
        self.dropout = nn.Dropout(dropout)
        factory_kwargs = {"dtype": base.weight.dtype, "device": base.weight.device}
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, **factory_kwargs))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, **factory_kwargs))
        # Kaiming-uniform on A as in the LoRA paper; B = 0 keeps the initial update at zero.
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Base output plus scale * B (A dropout(x))."""
        low_rank = self.dropout(inputs) @ self.lora_A.T @ self.lora_B.T
        return self.base(inputs) + self.scale * low_rank


def attach_lora(model: nn.Module, target_patterns: list[str], rank: int, alpha: float, dropout: float) -> list[str]:
    """Freeze all base params and wrap every nn.Linear whose full name fullmatches a pattern.

    Returns the sorted wrapped module names; raises ValueError if nothing matched or if LoRA is
    already attached (a second attach would wrap each LoRALinear's inner `.base` Linear again).
    """
    if _lora_modules(model):
        raise ValueError("model already has LoRA modules attached; merge or strip them before attaching again")
    for param in model.parameters():
        param.requires_grad_(False)
    # Collect first so replacing modules does not disturb the iteration.
    matched = [
        name for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and any(re.fullmatch(pattern, name) for pattern in target_patterns)
    ]
    if not matched:
        raise ValueError(f"no nn.Linear matched target patterns {target_patterns}")
    model.lora_target_patterns = list(target_patterns)
    for name in matched:
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, LoRALinear(model.get_submodule(name), rank, alpha, dropout))
    return sorted(matched)


def _lora_modules(model: nn.Module) -> dict[str, LoRALinear]:
    """Wrapped modules by name."""
    return {name: module for name, module in model.named_modules() if isinstance(module, LoRALinear)}


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Only the LoRA tensors, keyed '<module name>.lora_A' / '.lora_B'."""
    return {
        f"{name}.{param_name}": getattr(module, param_name).detach().cpu()
        for name, module in _lora_modules(model).items() for param_name in LORA_PARAM_NAMES
    }


def load_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Load LoRA tensors; missing or unexpected keys raise KeyError."""
    expected = lora_state_dict(model)
    missing, unexpected = sorted(set(expected) - set(state)), sorted(set(state) - set(expected))
    if missing or unexpected:
        raise KeyError(f"LoRA keys missing {missing}, unexpected {unexpected}")
    modules = _lora_modules(model)
    with torch.no_grad():
        for key, tensor in state.items():
            name, _, param_name = key.rpartition(".")
            getattr(modules[name], param_name).copy_(tensor)


def _adapter_settings(model: nn.Module) -> dict:
    """Rank, alpha, dropout and wrapped names read back from the attached model."""
    modules = _lora_modules(model)
    if not modules:
        raise ValueError("no LoRA modules attached")
    first = next(iter(modules.values()))
    return {
        "rank": first.lora_A.shape[0],
        "alpha": first.alpha,
        "target_patterns": model.lora_target_patterns,
        "dropout": first.dropout.p,
        "wrapped_modules": sorted(modules),
    }


def save_adapter(model: nn.Module, directory, metadata: dict) -> Path:
    """Write LoRA tensors (safetensors, else torch.save) and a JSON config; returns the directory."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    state = lora_state_dict(model)
    # Remove the other format's file so load never reads a stale adapter.
    try:
        from safetensors.torch import save_file
        (directory / ADAPTER_WEIGHTS_TORCH).unlink(missing_ok=True)
        save_file(state, directory / ADAPTER_WEIGHTS_SAFETENSORS)
    except ImportError:
        (directory / ADAPTER_WEIGHTS_SAFETENSORS).unlink(missing_ok=True)
        torch.save(state, directory / ADAPTER_WEIGHTS_TORCH)
    config = {**_adapter_settings(model), "metadata": metadata}
    (directory / ADAPTER_CONFIG_NAME).write_text(json.dumps(config, indent=2))
    return directory


def load_adapter(model: nn.Module, directory) -> dict:
    """Load an adapter saved by save_adapter; raises ValueError on rank/alpha/pattern/target mismatch; returns metadata."""
    directory = Path(directory)
    config = json.loads((directory / ADAPTER_CONFIG_NAME).read_text())
    current = _adapter_settings(model)
    for key in ("rank", "alpha", "target_patterns", "wrapped_modules"):
        if config[key] != current[key]:
            raise ValueError(f"adapter {key} {config[key]} != model {key} {current[key]}")
    safetensors_path = directory / ADAPTER_WEIGHTS_SAFETENSORS
    if safetensors_path.exists():
        from safetensors.torch import load_file
        state = load_file(safetensors_path)
    else:
        state = torch.load(directory / ADAPTER_WEIGHTS_TORCH)
    load_lora_state_dict(model, state)
    return config["metadata"]


def merge_lora(model: nn.Module) -> list[str]:
    """Fold every LoRALinear into its base nn.Linear and return the sorted merged names.

    Merged weight = W + (alpha / rank) * B @ A, computed in float32 and cast back to W's dtype.
    Every parameter ends frozen and `lora_target_patterns` is cleared, so attach_lora may run again.
    """
    modules = _lora_modules(model)
    for name, module in modules.items():
        base = module.base
        with torch.no_grad():
            delta = module.scale * (module.lora_B.float() @ module.lora_A.float())
            base.weight.copy_((base.weight.float() + delta).to(base.weight.dtype))
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, base)
    for param in model.parameters():
        param.requires_grad_(False)
    if hasattr(model, "lora_target_patterns"):
        del model.lora_target_patterns
    return sorted(modules)


def prepare_stage2_model(model: nn.Module, stage1_adapter_dir, train_config: dict) -> list[str]:
    """Merge the saved stage-1 adapter into `model`, then attach a fresh adapter from train_config.

    Returns the wrapped names of the fresh adapter.
    """
    saved = json.loads((Path(stage1_adapter_dir) / ADAPTER_CONFIG_NAME).read_text())
    # Re-create the stage-1 structure with its own saved settings so the weights load exactly.
    attach_lora(model, saved["target_patterns"], saved["rank"], saved["alpha"], saved["dropout"])
    load_adapter(model, stage1_adapter_dir)
    merge_lora(model)
    return attach_lora(
        model, train_config["lora_target_patterns"], train_config["lora_rank"],
        train_config["lora_alpha"], train_config["lora_dropout"],
    )
