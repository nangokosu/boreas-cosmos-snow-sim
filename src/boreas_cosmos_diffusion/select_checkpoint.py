"""Checkpoint selection: score every checkpoint on the run's val sets, pick the best per selection.

`python -m boreas_cosmos_diffusion.select_checkpoint --run-key K` writes outputs/val_scores.csv rows and
<run_dir>/selected.json. Val sets are whole held-out recordings; a test episode in one is refused.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from boreas_cosmos_diffusion import alpamayo_adapter, metrics, train
from boreas_cosmos_diffusion.predict import TEST_ROOT, predict_waypoints, two_second_subset
from boreas_cosmos_diffusion.runs import BASE_INIT, RunSpec, expand_runs, load_experiments_config
from boreas_cosmos_diffusion.splits import assert_no_test_episodes, read_episodes
from boreas_cosmos_diffusion.train_loop import CHECKPOINT_PATTERN, ROW_HASH_KEY, TRAIN_DONE_FILE_NAME

REPO_ROOT = Path(__file__).resolve().parents[2]
SELECTED_FILE_NAME = "selected.json"
VAL_SCORE_COLUMNS = ("run_key", "checkpoint_step", "val_set", "ADE", "FDE", "ADE_lateral", "ADE_longitudinal", "num_frames")
SCORE_KEY_COLUMNS = ("run_key", "checkpoint_step", "val_set")
PICK_METRIC = "ADE"  # primary 2 s ADE
PLANAR_AXES = 2  # forward, left


def checkpoint_dirs(run_dir) -> list[tuple[int, Path]]:
    """Complete checkpoint-<step> dirs of a run as (step, path), ascending step; temp dirs never match the pattern."""
    found = [(int(match.group(1)), path) for path in Path(run_dir).iterdir()
             if path.is_dir() and (match := CHECKPOINT_PATTERN.fullmatch(path.name))]
    return sorted(found)


def val_row_indices(splits_entry: dict, records, episodes) -> dict[str, list[int]]:
    """{val_set: manifest row indices} for splits_entry["val"]; refuses test episodes and val sets with no rows."""
    row_indices_by_val_set = {}
    for val_set, episode_ids in splits_entry["val"].items():
        assert_no_test_episodes([int(episode_id) for episode_id in episode_ids], episodes)
        val_episode_ids = {int(episode_id) for episode_id in episode_ids}
        row_indices = [row_index for row_index, record in enumerate(records) if record.episode_index in val_episode_ids]
        if not row_indices:
            raise ValueError(f"val set {val_set!r} matches no manifest rows")
        row_indices_by_val_set[val_set] = row_indices
    return row_indices_by_val_set


def score_checkpoints(run_spec: RunSpec, run_dir, splits_entry: dict, dataset_dir, eval_seed: int,
                      predict_fn=predict_waypoints) -> list[dict]:
    """One val_scores row per (complete checkpoint, val set) of splits_entry["val"].

    Val episode ids map to manifest rows through ManifestRecord.episode_index; predictions are scored against the
    labels' waypoints_xyz rows: primary = two_second_subset on both sides, full = forward/left of all 64 waypoints.
    """
    dataset_dir = Path(dataset_dir)
    episodes = read_episodes(dataset_dir / train.EPISODES_FILE_NAME)
    records = alpamayo_adapter.read_manifest(dataset_dir / train.MANIFEST_FILE_NAME, dataset_dir, TEST_ROOT)
    labels = alpamayo_adapter.load_labels(dataset_dir / alpamayo_adapter.LABELS_FILE_NAME, dataset_dir, TEST_ROOT)
    primary_hz = yaml.safe_load((REPO_ROOT / "configs/data_prep.yaml").read_text())["preprocess"]["target_hz"]
    # Refuse test episodes before any model is loaded.
    row_indices_by_val_set = val_row_indices(splits_entry, records, episodes)
    score_rows = []
    for step, checkpoint_dir in checkpoint_dirs(run_dir):
        for val_set, row_indices in row_indices_by_val_set.items():
            prediction = predict_fn(checkpoint_dir, dataset_dir, row_indices, eval_seed)
            target = np.stack([labels["waypoints_xyz"][records[row_index].label_row] for row_index in row_indices])
            error_row = metrics.waypoint_metrics(
                two_second_subset(prediction), two_second_subset(target),
                np.asarray(prediction)[:, :, :PLANAR_AXES], target[:, :, :PLANAR_AXES], primary_hz)
            score_rows.append({"run_key": run_spec.run_key, "checkpoint_step": step, "val_set": val_set,
                               **{column: error_row[column] for column in VAL_SCORE_COLUMNS[3:-1]},
                               "num_frames": len(row_indices)})
    return score_rows


def write_val_scores(rows: list[dict], csv_path) -> None:
    """Upsert rows into the CSV by (run_key, checkpoint_step, val_set); sorted by that key, exact columns."""
    csv_path = Path(csv_path)
    merged = {}
    if csv_path.exists():
        with open(csv_path, newline="") as csv_file:
            for row in csv.DictReader(csv_file):
                row["checkpoint_step"] = int(row["checkpoint_step"])
                merged[tuple(row[column] for column in SCORE_KEY_COLUMNS)] = row
    for row in rows:
        merged[tuple(row[column] for column in SCORE_KEY_COLUMNS)] = {column: row[column] for column in VAL_SCORE_COLUMNS}
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=VAL_SCORE_COLUMNS)
        writer.writeheader()
        for key in sorted(merged, key=lambda key: (key[0], int(key[1]), key[2])):
            writer.writerow(merged[key])


def pick_checkpoints(rows: list[dict], run_spec: RunSpec) -> dict:
    """{selection: {"val_set", "checkpoint_step", "ADE"}}: the lowest-ADE step on each selection's val set; ties -> smaller step."""
    picks = {}
    for selection, val_set in zip(run_spec.selections, run_spec.val_sets):
        candidates = [row for row in rows if row["run_key"] == run_spec.run_key and row["val_set"] == val_set]
        if not candidates:
            raise ValueError(f"{run_spec.run_key}: no scored checkpoint on val set {val_set!r} for selection {selection!r}")
        best = min(candidates, key=lambda row: (float(row[PICK_METRIC]), int(row["checkpoint_step"])))
        picks[selection] = {"val_set": val_set, "checkpoint_step": int(best["checkpoint_step"]), PICK_METRIC: float(best[PICK_METRIC])}
    return picks


def require_init_selected(run_spec: RunSpec, output_root) -> None:
    """Stage-2 gate: raise unless the init_from run has a selected.json (no-op for init_from == base)."""
    if run_spec.init_from == BASE_INIT:
        return
    selected_path = Path(output_root) / run_spec.init_from / SELECTED_FILE_NAME
    if not selected_path.exists():
        raise ValueError(f"{run_spec.run_key}: init_from {run_spec.init_from!r} has no selection ({selected_path} missing)")


def require_unique_training_rows(run_spec, output_root, run_specs) -> None:
    """Refuse a new selection unless the run recorded its training rows and no other same-seed run of `run_specs`
    (configs/experiments.yaml) trained on the same ones; other folders under output_root (backups) are ignored."""
    def recorded_hash(run_key: str):
        run_info_path = Path(output_root) / run_key / train.RUN_INFO_FILE_NAME
        return json.loads(run_info_path.read_text()).get(ROW_HASH_KEY) if run_info_path.exists() else None

    row_hash = recorded_hash(run_spec.run_key)
    if row_hash is None:
        raise ValueError(f"{run_spec.run_key}: run_info.json has no {ROW_HASH_KEY}; its training rows were never checked")
    for other in run_specs:
        if other.run_key != run_spec.run_key and other.seed == run_spec.seed and recorded_hash(other.run_key) == row_hash:
            raise ValueError(f"{run_spec.run_key}: same training rows ({ROW_HASH_KEY}) as {other.run_key}")


def main(argv: list[str] | None = None, repo_root: Path = REPO_ROOT) -> int:
    """Score all checkpoints of --run-key, upsert val_scores.csv, write <run_dir>/selected.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-key", required=True)
    args = parser.parse_args(argv)
    run_spec = train.resolve_run_spec(args.run_key, repo_root)
    train_config = yaml.safe_load((repo_root / "configs/train.yaml").read_text())
    eval_config = metrics.load_eval_config(repo_root / "configs/eval.yaml")
    paths = train.TrainPaths.under(repo_root, train_config["output_root"])
    splits_entry = json.loads(paths.splits_json.read_text())[run_spec.run_key]
    run_dir = paths.run_dir(run_spec.run_key)
    done_path = run_dir / TRAIN_DONE_FILE_NAME
    if not done_path.exists():
        raise ValueError(f"{run_spec.run_key}: training not finished ({done_path} missing)")
    experiments = load_experiments_config(repo_root / "configs/experiments.yaml")
    require_unique_training_rows(run_spec, paths.output_root, expand_runs(experiments))
    rows = score_checkpoints(run_spec, run_dir, splits_entry, paths.dataset_dir, eval_config["eval_seed"])
    write_val_scores(rows, repo_root / eval_config["val_scores_csv"])
    (run_dir / SELECTED_FILE_NAME).write_text(json.dumps(pick_checkpoints(rows, run_spec), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
