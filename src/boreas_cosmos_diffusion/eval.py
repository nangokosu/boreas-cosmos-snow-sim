"""Open-loop test evaluation: the only module allowed to read outputs/test_sets.json and data/processed/test/.

`python -m boreas_cosmos_diffusion.eval --runs <glob> [--rerun]` scores the tested (run, selection) pairs
(configs/eval.yaml test_models) of the matching runs on the (test segment, test recording) cells of the drives
eval.yaml test_drives lists them for, plus a run-independent constant-velocity baseline on every listed drive, and
upserts outputs/metrics.csv. Per-frame primary-horizon errors go to <eval_frames_dir>/<slug>__<selection>.npz (slug = run_key with / -> _; constant velocity: constant_velocity.npz) for the episode bootstrap.
Test lock: refuses a run without selected.json, and a run_key already in metrics.csv unless --rerun (logged).
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from boreas_cosmos_diffusion import alpamayo_adapter, metrics, train
from boreas_cosmos_diffusion.predict import NO_TEST_ROOT, predict_waypoints, two_second_subset
from boreas_cosmos_diffusion.prediction_sets import adapter_sha256
from boreas_cosmos_diffusion.runs import RunSpec, expand_runs, filter_runs, limit_to_test_models, load_experiments_config, test_drive_models
from boreas_cosmos_diffusion.select_checkpoint import SELECTED_FILE_NAME
from boreas_cosmos_diffusion.splits import read_episodes

REPO_ROOT = Path(__file__).resolve().parents[2]
METRICS_COLUMNS = ("run_key", "setting", "experiment", "trajectory_mode", "real_dose_percent", "seed", "selection",
                   "test_segment", "test_weather", "test_run", "tags", "model", "ADE", "FDE", "ADE_0.5s", "ADE_1s",
                   "ADE_2s", "ADE_lateral", "ADE_longitudinal", "ADE_6.4s", "FDE_6.4s", "num_frames", "num_episodes",
                   "git_sha", "backend", "gpu", "path_error", "pace_ratio", "path_error_6.4s", "pace_ratio_6.4s",
                   "num_path_frames", "adapter_sha256")
ROW_KEY_COLUMNS = ("run_key", "selection", "test_segment", "test_run", "model")
POLICY_MODEL, BASELINE_MODEL = "policy", "constant_velocity"
BASELINE_RUN_KEY = BASELINE_MODEL  # run-independent rows: written once, keyed by this pseudo run_key
TEST_SETS_PATH = "outputs/test_sets.json"
SPLITS_CONFIG_PATH = "configs/splits.yaml"
PLANAR_AXES = 2  # forward, left
RUN_KEY_EXPERIMENT_PART = 1  # run_key = <setting>/<experiment>/s<seed>
CPU_NAME = "cpu"


def require_selected(runs: list[RunSpec], output_root) -> None:
    """Test lock: raise unless the glob matched runs and every one's selected.json holds each of its selections."""
    if not runs:
        raise ValueError("the --runs glob matches no tested run (configs/eval.yaml test_models)")
    for run_spec in runs:
        selected_path = Path(output_root) / run_spec.run_key / SELECTED_FILE_NAME
        if not selected_path.exists():
            raise ValueError(f"{run_spec.run_key}: no selection ({SELECTED_FILE_NAME} missing); eval waits for every selection")
        selected = json.loads(selected_path.read_text())
        for selection in run_spec.selections:
            if selection not in selected:
                raise ValueError(f"{run_spec.run_key}: {SELECTED_FILE_NAME} lacks the selection {selection}")


def require_distinct_adapters(runs: list[RunSpec], paths, metrics_csv) -> None:
    """Refuse two run_keys holding one adapter, among these selections and the runs already in metrics.csv."""
    run_keys = {run_spec.run_key for run_spec in runs}
    owner_by_hash = {row["adapter_sha256"]: row["run_key"] for row in read_metrics(metrics_csv).values()
                     if row.get("adapter_sha256") and row["run_key"] not in run_keys}
    for run_spec in runs:
        run_dir = paths.run_dir(run_spec.run_key)
        selected = json.loads((run_dir / SELECTED_FILE_NAME).read_text())
        for pick in (selected[selection] for selection in run_spec.selections):
            adapter_hash = adapter_sha256(run_dir / f"checkpoint-{pick['checkpoint_step']}")
            owner = owner_by_hash.setdefault(adapter_hash, run_spec.run_key)
            if owner != run_spec.run_key:
                raise ValueError(f"{owner} and {run_spec.run_key} have the same adapter weights")


def require_distinct_predictions(frame_files: dict, frames_dir) -> None:
    """Refuse identical predictions from two run_keys, among these frame files and those already on disk from other
    run_keys, on the cells both cover (two selections of one run may share a checkpoint). ValueError also for a file
    without predictions."""
    new_slugs = {name.split("__")[0] for name in frame_files}
    arrays_by_name = dict(frame_files)
    for path in sorted(Path(frames_dir).glob("*.npz")):
        # files of the runs evaluated now are about to be replaced; constant velocity is not a run
        if path.stem == BASELINE_MODEL or path.stem.split("__")[0] in new_slugs:
            continue
        with np.load(path) as saved:
            if "predictions" not in saved.files:
                raise ValueError(f"{path} has no predictions: written by an older eval, re-evaluate its run or remove it")
            arrays_by_name[path.stem] = dict(saved)
    for name in sorted(frame_files):
        for other_name, other_arrays in arrays_by_name.items():
            if name.split("__")[0] != other_name.split("__")[0] and _same_on_shared_cells(arrays_by_name[name], other_arrays):
                raise ValueError(f"{name} and {other_name} have identical predictions")


def _same_on_shared_cells(first: dict, second: dict) -> bool:
    """True if two frame files hold identical predictions on the (segment, recording) cells they both cover."""
    cell_lists = [list(zip(arrays["test_segment"].tolist(), arrays["test_run"].tolist())) for arrays in (first, second)]
    shared_cells = set(cell_lists[0]) & set(cell_lists[1])
    if not shared_cells:
        return False
    picked = [arrays["predictions"][[cell in shared_cells for cell in cells]]
              for arrays, cells in zip((first, second), cell_lists)]
    return np.array_equal(*picked)


def read_metrics(metrics_csv) -> dict[tuple, dict]:
    """Existing metrics.csv rows keyed by ROW_KEY_COLUMNS (empty when the file is missing)."""
    if not Path(metrics_csv).exists():
        return {}
    with open(metrics_csv, newline="") as csv_file:
        return {tuple(row[column] for column in ROW_KEY_COLUMNS): row for row in csv.DictReader(csv_file)}


def require_new_runs(runs: list[RunSpec], metrics_csv, rerun: bool) -> None:
    """Refuse a run_key already in metrics.csv unless --rerun."""
    done_run_keys = {key[0] for key in read_metrics(metrics_csv)}
    repeated = [run_spec.run_key for run_spec in runs if run_spec.run_key in done_run_keys]
    if repeated and not rerun:
        raise ValueError(f"already in {metrics_csv}: {repeated}; pass --rerun to re-evaluate (logged)")


def write_metrics(rows: list[dict], metrics_csv) -> None:
    """Upsert rows by ROW_KEY_COLUMNS; exact columns, sorted by key."""
    merged = read_metrics(metrics_csv)
    for row in rows:
        merged[tuple(str(row[column]) for column in ROW_KEY_COLUMNS)] = {column: row[column] for column in METRICS_COLUMNS}
    Path(metrics_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_csv, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=METRICS_COLUMNS)
        writer.writeheader()
        for key in sorted(merged):
            writer.writerow(merged[key])


def _device_fields() -> dict:
    """backend/gpu columns: the CUDA device name when available, else cpu."""
    try:
        import torch
        if torch.cuda.is_available():
            return {"backend": "cuda", "gpu": torch.cuda.get_device_name()}
    except ImportError:
        pass
    return {"backend": CPU_NAME, "gpu": CPU_NAME}


def _load_cells(test_sets: dict, test_root, episodes_csv):
    """One cell per (segment, recording): manifest row indices, episode ids per row, weather, tags, label rows, speeds."""
    test_root = Path(test_root)
    records = alpamayo_adapter.read_manifest(test_root / train.MANIFEST_FILE_NAME, test_root, NO_TEST_ROOT)
    with np.load(test_root / alpamayo_adapter.LABELS_FILE_NAME) as npz_file:
        labels = {name: npz_file[name] for name in ("waypoints_xyz", "speed_mps")}
    episodes = read_episodes(episodes_csv)
    cells = []
    for segment, recordings in test_sets.items():
        for recording, episode_ids in recordings.items():
            id_set = {int(episode_id) for episode_id in episode_ids}
            row_indices = [row_index for row_index, record in enumerate(records) if record.episode_index in id_set]
            if not row_indices:
                raise ValueError(f"{segment}/{recording}: no manifest rows for its episodes")
            label_rows = [records[row_index].label_row for row_index in row_indices]
            first_episode = episodes[int(episode_ids[0])]
            cells.append({"segment": segment, "recording": recording, "row_indices": row_indices,
                          "episode_index": np.array([records[row_index].episode_index for row_index in row_indices]),
                          "target": labels["waypoints_xyz"][label_rows], "speed": labels["speed_mps"][label_rows],
                          "weather": first_episode["weather"], "tags": first_episode["tags"]})
    return cells


def _score_cell(cell: dict, prediction: np.ndarray, primary_hz: float, path_config: dict):
    """(metrics error columns, per-frame arrays) of one prediction (N, K, >=2) on one cell; errors at the primary
    horizon, predictions at all steps."""
    target = cell["target"]
    prediction_primary, target_primary = two_second_subset(prediction), two_second_subset(target)
    error_row = metrics.waypoint_metrics(prediction_primary, target_primary, prediction[:, :, :PLANAR_AXES],
                                         target[:, :, :PLANAR_AXES], primary_hz)
    difference = np.abs(prediction_primary - target_primary)
    frame_errors = {"error_l2": metrics.step_errors(prediction_primary, target_primary).mean(axis=1),
                    "error_lateral": difference[..., metrics.LEFT_AXIS].mean(axis=1),
                    "error_longitudinal": difference[..., metrics.FORWARD_AXIS].mean(axis=1)}
    path_errors = metrics.path_frame_errors(prediction_primary, target[:, :, :PLANAR_AXES], target_primary,
                                            path_config["path_min_length_m"], path_config["path_min_chord_m"])
    frame_errors["error_path"] = path_errors.pop("path_error")
    frame_errors.update(path_errors, predictions=prediction[:, :, :PLANAR_AXES])
    return error_row, frame_errors


def _stack_frames(per_cell: list[tuple[dict, dict]]) -> dict:
    """Concatenate per-cell frame arrays into the npz layout (episode_index, test_segment, test_run, errors, ...)."""
    stacked = {name: np.concatenate([frame_errors[name] for _, frame_errors in per_cell])
               for name in per_cell[0][1]}
    stacked["episode_index"] = np.concatenate([cell["episode_index"] for cell, _ in per_cell])
    for column, key in (("test_segment", "segment"), ("test_run", "recording")):
        stacked[column] = np.concatenate([np.full(len(cell["episode_index"]), cell[key]) for cell, _ in per_cell])
    return stacked


def _row(cell: dict, error_row: dict, identity: dict, shared: dict) -> dict:
    """One metrics.csv row in exact column order."""
    row = {**identity, "test_segment": cell["segment"], "test_weather": cell["weather"], "test_run": cell["recording"],
           "tags": cell["tags"], **error_row, "num_frames": len(cell["row_indices"]),
           "num_episodes": len(set(cell["episode_index"].tolist())), **shared}
    return {column: row[column] for column in METRICS_COLUMNS}


def evaluate_run(run_spec: RunSpec, run_dir, selected: dict, test_sets: dict, test_root, episodes_csv, eval_seed: int,
                 predict_fn=predict_waypoints, shared: dict | None = None, repo_root: Path = REPO_ROOT,
                 drive_models: dict | None = None):
    """Rows + frame-error npz contents for every selection x cell of one run; predict_fn injectable (tests).

    drive_models (runs.test_drive_models) limits each selection to the cells of the drives listing it; None = all."""
    shared = shared or {"git_sha": "", "backend": "", "gpu": ""}
    primary_hz = yaml.safe_load((repo_root / "configs/data_prep.yaml").read_text())["preprocess"]["target_hz"]
    cells = _load_cells(test_sets, test_root, episodes_csv)
    path_config = metrics.load_eval_config(repo_root / "configs/eval.yaml")
    rows, frame_files = [], {}
    slug = run_spec.run_key.replace("/", "_")  # derived_metrics.py reads <slug>__<selection>.npz
    for selection in run_spec.selections:
        pick = selected[selection]
        checkpoint_dir = Path(run_dir) / f"checkpoint-{pick['checkpoint_step']}"
        adapter_hash = adapter_sha256(checkpoint_dir)
        per_cell = []
        for cell in cells:
            if drive_models is not None and (run_spec.run_key, selection) not in drive_models[cell["recording"]]:
                continue
            prediction = np.asarray(predict_fn(checkpoint_dir, test_root, cell["row_indices"], eval_seed, for_eval=True))
            error_row, frame_errors = _score_cell(cell, prediction, primary_hz, path_config)
            identity = {"adapter_sha256": adapter_hash, "run_key": run_spec.run_key, "setting": run_spec.setting,
                        "experiment": run_spec.run_key.split("/")[RUN_KEY_EXPERIMENT_PART],
                        "trajectory_mode": run_spec.trajectory_mode, "real_dose_percent": run_spec.real_dose_percent,
                        "seed": run_spec.seed, "selection": selection, "model": POLICY_MODEL}
            rows.append(_row(cell, error_row, identity, shared))
            per_cell.append((cell, frame_errors))
        frame_files[f"{slug}__{selection}"] = _stack_frames(per_cell)
    return rows, frame_files


def constant_velocity_rows(test_sets: dict, test_root, episodes_csv, shared: dict | None = None, repo_root: Path = REPO_ROOT):
    """Constant-velocity baseline rows (forward = speed x t, left = 0) per cell from the labels' speed_mps."""
    shared = shared or {"git_sha": "", "backend": "", "gpu": ""}
    data_prep = yaml.safe_load((repo_root / "configs/data_prep.yaml").read_text())["preprocess"]
    primary_hz, waypoint_hz = data_prep["target_hz"], 1.0 / data_prep["trajectory_step_s"]
    path_config = metrics.load_eval_config(repo_root / "configs/eval.yaml")
    rows, per_cell = [], []
    for cell in _load_cells(test_sets, test_root, episodes_csv):
        prediction = metrics.constant_velocity(cell["speed"], waypoint_hz, cell["target"].shape[1])
        error_row, frame_errors = _score_cell(cell, prediction, primary_hz, path_config)
        identity = dict.fromkeys(("setting", "experiment", "trajectory_mode", "real_dose_percent", "seed", "selection"), "")
        identity.update(run_key=BASELINE_RUN_KEY, model=BASELINE_MODEL, adapter_sha256="")
        rows.append(_row(cell, error_row, identity, shared))
        per_cell.append((cell, frame_errors))
    return rows, {BASELINE_MODEL: _stack_frames(per_cell)}


def log_reruns(runs: list[RunSpec], output_root, previous_run_keys: set, git_sha: str) -> None:
    """Append an eval re-run entry to run_info.json of each run that was already in metrics.csv (no-op without one)."""
    for run_spec in runs:
        run_info_path = Path(output_root) / run_spec.run_key / train.RUN_INFO_FILE_NAME
        if run_spec.run_key in previous_run_keys and run_info_path.exists():
            run_info = json.loads(run_info_path.read_text())
            run_info.setdefault("rerun_log", []).append({"eval_rerun_git_sha": git_sha,
                                                         "written_utc": datetime.now(timezone.utc).isoformat()})
            run_info_path.write_text(json.dumps(run_info, indent=2) + "\n")


def main(argv: list[str] | None = None, repo_root: Path = REPO_ROOT, predict_fn=None) -> int:
    """Evaluate every tested run matching --runs once all have selections; upsert metrics.csv and write the frame files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, help="fnmatch glob over run_keys")
    parser.add_argument("--rerun", action="store_true", help="re-evaluate run_keys already in metrics.csv (logged)")
    args = parser.parse_args(argv)
    train_config = yaml.safe_load((repo_root / "configs/train.yaml").read_text())
    eval_config = metrics.load_eval_config(repo_root / "configs/eval.yaml")
    tested = limit_to_test_models(expand_runs(load_experiments_config(repo_root / "configs/experiments.yaml")),
                                  eval_config["test_models"])
    runs = filter_runs(tested, args.runs)
    splits_config = yaml.safe_load((repo_root / SPLITS_CONFIG_PATH).read_text())
    drive_models = test_drive_models(eval_config.get("test_drives"), eval_config["test_models"],
                                     splits_config["drives"]["test"])
    listed_pairs = {pair for pairs in drive_models.values() for pair in pairs}
    unlisted_models = [pair for pair in map(tuple, eval_config["test_models"]) if pair not in listed_pairs]
    if unlisted_models:
        raise ValueError(f"test_models listed on no drive of test_drives: {unlisted_models}")
    paths = train.TrainPaths.under(repo_root, train_config["output_root"])
    metrics_csv = repo_root / eval_config["metrics_csv"]
    require_selected(runs, paths.output_root)  # test lock first: nothing below reads test data until it passes
    require_new_runs(runs, metrics_csv, args.rerun)
    require_distinct_adapters(runs, paths, metrics_csv)  # before any prediction is paid for
    previous_run_keys = {key[0] for key in read_metrics(metrics_csv)}
    all_test_sets = json.loads((repo_root / TEST_SETS_PATH).read_text())
    absent_drives = set(drive_models) - {drive for recordings in all_test_sets.values() for drive in recordings}
    if absent_drives:
        raise ValueError(f"listed in test_drives but not in {TEST_SETS_PATH}: {sorted(absent_drives)}")
    test_sets = {segment: {drive: episode_ids for drive, episode_ids in recordings.items() if drive in drive_models}
                 for segment, recordings in all_test_sets.items()}
    episodes_csv = paths.test_root / train.EPISODES_FILE_NAME  # the test set's own table: ids collide with the training one
    shared = {"git_sha": train._git_sha(), **_device_fields()}
    predict_fn = predict_fn or predict_waypoints
    rows, frame_files = [], {}
    for run_spec in runs:
        run_dir = paths.run_dir(run_spec.run_key)
        selected = json.loads((run_dir / SELECTED_FILE_NAME).read_text())
        run_rows, run_frames = evaluate_run(run_spec, run_dir, selected, test_sets, paths.test_root, episodes_csv,
                                            eval_config["eval_seed"], predict_fn, shared, repo_root, drive_models)
        rows += run_rows
        frame_files.update(run_frames)
    frames_dir = repo_root / eval_config["eval_frames_dir"]
    require_distinct_predictions(frame_files, frames_dir)  # nothing is written before this passes
    if args.rerun or BASELINE_RUN_KEY not in {key[0] for key in read_metrics(metrics_csv)}:  # written once, run-independent
        baseline_rows, baseline_frames = constant_velocity_rows(test_sets, paths.test_root, episodes_csv, shared, repo_root)
        rows += baseline_rows
        frame_files.update(baseline_frames)
    write_metrics(rows, metrics_csv)
    log_reruns(runs, paths.output_root, previous_run_keys, shared["git_sha"])  # only after a successful write
    frames_dir.mkdir(parents=True, exist_ok=True)
    for name, arrays in frame_files.items():
        np.savez(frames_dir / f"{name}.npz", **arrays)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
