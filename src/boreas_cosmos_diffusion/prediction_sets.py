"""Identity of val prediction files: hash the adapter behind them and refuse sets that cannot be compared."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from boreas_cosmos_diffusion.lora import ADAPTER_WEIGHTS_SAFETENSORS, ADAPTER_WEIGHTS_TORCH
from boreas_cosmos_diffusion.train_loop import ADAPTER_SUBDIR

IDENTITY_KEYS = ("run_key", "adapter_sha256")  # scalar strings written by predict_val
ALIGNED_KEYS = ("row_indices", "episode_index", "timestamp_us", "targets")  # must match between compared files


def adapter_sha256(checkpoint_dir) -> str:
    """sha256 of the checkpoint's adapter weights file; FileNotFoundError when there is none."""
    adapter_dir = Path(checkpoint_dir) / ADAPTER_SUBDIR
    for file_name in (ADAPTER_WEIGHTS_SAFETENSORS, ADAPTER_WEIGHTS_TORCH):
        if (adapter_dir / file_name).is_file():
            with open(adapter_dir / file_name, "rb") as weights_file:
                return hashlib.file_digest(weights_file, "sha256").hexdigest()
    raise FileNotFoundError(f"no adapter weights in {adapter_dir}")


def parse_label_paths(values) -> dict[str, Path]:
    """LABEL=NPZ strings -> {label: path} in the given order; ValueError on a malformed pair or a repeated label."""
    paths: dict[str, Path] = {}
    for value in values:
        label, separator, path = value.partition("=")
        if not (label and separator and path):
            raise ValueError(f"expected LABEL=NPZ, got {value!r}")
        if label in paths:
            raise ValueError(f"label {label!r} is given twice")
        paths[label] = Path(path)
    return paths


def load_prediction_sets(npz_paths_by_label: dict) -> dict[str, dict]:
    """{label: arrays} of predict_val npz files, with run_key and adapter_sha256 as str.

    ValueError when a file lacks an identity key, two files do not cover the same frames with the same targets, or two
    labels are the same model (one adapter hash, or identical predictions).
    """
    loaded: dict[str, dict] = {}
    for label, path in npz_paths_by_label.items():
        with np.load(path) as npz_file:
            arrays = {name: npz_file[name] for name in npz_file.files}
        missing_keys = [key for key in IDENTITY_KEYS if key not in arrays]
        if missing_keys:
            raise ValueError(f"{label}: {path} has no {missing_keys}; re-run predict_val")
        arrays.update({key: str(arrays[key]) for key in IDENTITY_KEYS})
        for other_label, other in loaded.items():
            for key in ALIGNED_KEYS:
                if not np.array_equal(arrays[key], other[key]):
                    raise ValueError(f"{label} and {other_label} differ in {key}: not the same frames")
            if arrays["adapter_sha256"] == other["adapter_sha256"]:
                raise ValueError(f"{label} and {other_label} were predicted with one adapter")
            if np.array_equal(arrays["predictions"], other["predictions"]):
                raise ValueError(f"{label} and {other_label} have identical predictions")
        loaded[label] = arrays
    return loaded
