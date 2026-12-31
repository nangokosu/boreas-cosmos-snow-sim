"""Save per-frame val predictions of the selected checkpoint(s), for drawing them over the val camera video.

`python -m boreas_cosmos_diffusion.predict_val --run-key K` (default: env RUN_KEY) reads <run_dir>/selected.json and, for each selection, predicts
every row of that selection's val set with checkpoint-<step>, writing <run_dir>/val_predictions_<val_set>_step<step>.npz
Val sets only: a test episode is refused.
`--val-set NAME` instead predicts val set NAME (episode ids from the dataset's episodes.csv `val_set` column, e.g. val_real_snow,
which splits.json does not list for stage 1) at each distinct checkpoint step of selected.json.
`--shuffle-images` is the place-reliance diagnostic: every row gets another val row's images (seeded by eval_seed)
and the file is named ..._shuffled_images.npz, with the donor of each row in donor_row_indices.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import yaml

from boreas_cosmos_diffusion import alpamayo_adapter, metrics, train
from boreas_cosmos_diffusion.predict import TEST_ROOT, predict_waypoints
from boreas_cosmos_diffusion.prediction_sets import adapter_sha256
from boreas_cosmos_diffusion.select_checkpoint import REPO_ROOT, SELECTED_FILE_NAME, val_row_indices
from boreas_cosmos_diffusion.splits import read_episodes

SPEED_LABEL_NAME = "speed_mps"  # per-label-row ENU speed in the trainval labels.npz (data_prep LABEL_ARRAYS)


def row_derangement(num_rows: int, seed: int) -> np.ndarray:
    """Seeded donor position for each of num_rows positions: each used exactly once, none its own (one random cycle)."""
    if num_rows < 2:
        raise ValueError(f"cannot shuffle images between {num_rows} row(s)")
    order = np.random.default_rng(seed).permutation(num_rows)
    donors = np.empty_like(order)
    donors[order] = np.roll(order, 1)
    return donors


def save_val_predictions(run_dir, dataset_dir, val_set: str, episode_ids, step: int, eval_seed: int,
                         predict_fn=predict_waypoints, *, run_key: str, shuffle_images: bool = False) -> Path:
    """Predict every manifest row of the val set's episodes with checkpoint-<step>; write and return the npz path.

    Keys: row_indices, episode_index, timestamp_us, speed_mps (N,), predictions and targets (N,64,3), checkpoint_step,
    run_key, adapter_sha256. With shuffle_images also donor_row_indices (N,): the manifest row whose images each row got.
    """
    run_dir, dataset_dir = Path(run_dir), Path(dataset_dir)
    episodes = read_episodes(dataset_dir / train.EPISODES_FILE_NAME)
    records = alpamayo_adapter.read_manifest(dataset_dir / train.MANIFEST_FILE_NAME, dataset_dir, TEST_ROOT)
    labels = alpamayo_adapter.load_labels(dataset_dir / alpamayo_adapter.LABELS_FILE_NAME, dataset_dir, TEST_ROOT)
    row_indices = val_row_indices({"val": {val_set: episode_ids}}, records, episodes)[val_set]
    label_rows = [records[row_index].label_row for row_index in row_indices]
    with np.load(dataset_dir / alpamayo_adapter.LABELS_FILE_NAME) as labels_file:  # load_labels keeps only the 4 training arrays
        speed_mps = labels_file[SPEED_LABEL_NAME][label_rows]
    checkpoint_dir = run_dir / f"checkpoint-{step}"
    adapter_hash = adapter_sha256(checkpoint_dir)  # before predicting: a checkpoint without weights fails fast
    name_suffix, donor_arrays, donor_arguments = "", {}, {}
    if shuffle_images:
        donor_row_indices = [row_indices[position] for position in row_derangement(len(row_indices), eval_seed)]
        name_suffix = "_shuffled_images"
        donor_arrays = {"donor_row_indices": np.asarray(donor_row_indices)}
        donor_arguments = {"image_sample_ids": donor_row_indices}
    predictions = predict_fn(checkpoint_dir, dataset_dir, row_indices, eval_seed, **donor_arguments)
    out_path = run_dir / f"val_predictions_{val_set}_step{step}{name_suffix}.npz"
    np.savez(out_path, row_indices=np.asarray(row_indices),
             episode_index=np.asarray([records[row_index].episode_index for row_index in row_indices]),
             timestamp_us=np.asarray([records[row_index].timestamp_us for row_index in row_indices], dtype=np.int64),
             speed_mps=speed_mps, predictions=np.asarray(predictions), targets=labels["waypoints_xyz"][label_rows],
             checkpoint_step=step, run_key=run_key, adapter_sha256=adapter_hash, **donor_arrays)
    return out_path


def val_set_episode_ids(episodes: dict[int, dict], val_set: str) -> list[int]:
    """Sorted episode ids whose episodes.csv `val_set` column equals `val_set`; ValueError if there are none."""
    episode_ids = sorted(episode_index for episode_index, row in episodes.items() if row["val_set"] == val_set)
    if not episode_ids:
        raise ValueError(f"no episode has val_set {val_set!r}")
    return episode_ids


def main(argv: list[str] | None = None, repo_root: Path = REPO_ROOT) -> int:
    """Write one predictions npz per distinct (val_set, step) of <run_dir>/selected.json; refuses if it is missing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-key", default=os.environ.get("RUN_KEY"), help="default: env RUN_KEY")
    parser.add_argument("--val-set", default=None,
                        help="predict this val set (ids from episodes.csv) at the selected step(s) instead of the selected val sets")
    parser.add_argument("--shuffle-images", action="store_true",
                        help="place-reliance diagnostic: each row gets another val row's images")
    args = parser.parse_args(argv)
    if not args.run_key:
        parser.error("give --run-key or set RUN_KEY")
    run_spec = train.resolve_run_spec(args.run_key, repo_root)
    train_config = yaml.safe_load((repo_root / "configs/train.yaml").read_text())
    eval_config = metrics.load_eval_config(repo_root / "configs/eval.yaml")
    paths = train.TrainPaths.under(repo_root, train_config["output_root"])
    run_dir = paths.run_dir(run_spec.run_key)
    selected_path = run_dir / SELECTED_FILE_NAME
    if not selected_path.exists():
        raise ValueError(f"{run_spec.run_key}: no selection ({selected_path} missing)")
    selected = json.loads(selected_path.read_text()).values()
    if args.val_set:
        episode_ids = val_set_episode_ids(read_episodes(paths.dataset_dir / train.EPISODES_FILE_NAME), args.val_set)
        for step in sorted({int(pick["checkpoint_step"]) for pick in selected}):
            print(save_val_predictions(run_dir, paths.dataset_dir, args.val_set, episode_ids, step, eval_config["eval_seed"],
                                       run_key=run_spec.run_key, shuffle_images=args.shuffle_images))
        return 0
    val_episode_ids = json.loads(paths.splits_json.read_text())[run_spec.run_key]["val"]
    picks = {(pick["val_set"], int(pick["checkpoint_step"])) for pick in selected}
    for val_set, step in sorted(picks):
        print(save_val_predictions(run_dir, paths.dataset_dir, val_set, val_episode_ids[val_set], step,
                                   eval_config["eval_seed"], run_key=run_spec.run_key, shuffle_images=args.shuffle_images))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
