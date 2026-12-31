"""Stage-1 training launcher: builds the train_loop argv, the recipe split manifest and run_info.json.

`python -m boreas_cosmos_diffusion.train [--run-key K] [--dry-run]` runs inside the Alpamayo env (scripts/setup/policy_env.sh).
The training loop itself is `boreas_cosmos_diffusion.train_loop`. Stage 2 (init_from != base) is refused until the init_from run has a selected.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import yaml

from boreas_cosmos_diffusion.alpamayo_adapter import LABELS_FILE_NAME, build_split_manifest
from boreas_cosmos_diffusion.runs import BASE_INIT, RunSpec, expand_runs, filter_runs, load_experiments_config
from boreas_cosmos_diffusion.train_loop import ADAPTER_SUBDIR, find_latest_checkpoint
from boreas_cosmos_diffusion.splits import assert_no_test_episodes, read_episodes

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_FILE_NAME = "manifest.jsonl"  # per-sample manifest inside data/processed/trainval/ (alpamayo_adapter docstring)
RECORDINGS_FILE_NAME = "recordings.json"  # {run_id: [start_us, end_us]} written by data prep next to the manifest
SPLIT_MANIFEST_FILE_NAME = "split_manifest.json"
RUN_INFO_FILE_NAME = "run_info.json"
TRAIN_EPISODE_IDS_FILE_NAME = "train_episode_ids.json"  # the run's splits.json "train" list, read by train_loop
# Trainval-only episode subset written by data prep next to the manifest; the full episodes.csv holds test rows and is never staged.
EPISODES_FILE_NAME = "episodes.csv"
TRAIN_LOOP_MODULE = "boreas_cosmos_diffusion.train_loop"


@dataclass(frozen=True)
class TrainPaths:
    """Every path the launcher touches; defaults under a repo root."""

    dataset_dir: Path
    test_root: Path
    output_root: Path
    splits_json: Path
    episodes_csv: Path

    @classmethod
    def under(cls, repo_root: Path, output_root: str) -> "TrainPaths":
        """Default layout: data/processed/{trainval,test,episodes.csv}, outputs/splits.json, <output_root>/<run_key>."""
        return cls(dataset_dir=repo_root / "data/processed/trainval", test_root=repo_root / "data/processed/test",
                   output_root=repo_root / output_root, splits_json=repo_root / "outputs/splits.json",
                   episodes_csv=repo_root / "data/processed/trainval" / EPISODES_FILE_NAME)

    def run_dir(self, run_key: str) -> Path:
        """outputs/train/<run_key>."""
        return self.output_root / run_key


def stage1_adapter_dir(run_spec: RunSpec, paths: TrainPaths) -> Path | None:
    """Adapter dir of the init run's selected checkpoint (stage 2), or None when init_from is the base weights."""
    from boreas_cosmos_diffusion.select_checkpoint import SELECTED_FILE_NAME  # lazy: select_checkpoint imports this module

    if run_spec.init_from == BASE_INIT:
        return None
    init_run_dir = paths.run_dir(run_spec.init_from)
    selected_path = init_run_dir / SELECTED_FILE_NAME
    if not selected_path.exists():
        raise ValueError(f"{run_spec.run_key}: init_from {run_spec.init_from!r} has no selection ({selected_path} missing)")
    selections = json.loads(selected_path.read_text())
    if len(selections) != 1:
        raise ValueError(f"{run_spec.init_from}: {len(selections)} selections in {SELECTED_FILE_NAME}, stage 2 inits from exactly one")
    (selection,) = selections.values()
    adapter_dir = init_run_dir / f"checkpoint-{int(selection['checkpoint_step'])}" / ADAPTER_SUBDIR
    if not adapter_dir.is_dir():
        raise ValueError(f"{run_spec.run_key}: selected stage-1 adapter {adapter_dir} is missing")
    return adapter_dir


def build_train_command(run_spec: RunSpec, train_config: dict, paths: TrainPaths) -> list[str]:
    """argv of the train_loop process; save_freq = round(save_fraction * steps), refused below 1.

    Stage 1 (init_from base) uses `steps`; every stage-2 run uses `stage2_steps` (one budget for all arms).
    """
    if run_spec.init_from == BASE_INIT:
        steps = int(train_config["steps"])
    else:
        stage2_steps = train_config.get("stage2_steps")
        if stage2_steps is None or int(stage2_steps) < 1:
            raise ValueError(f"{run_spec.run_key}: train config stage2_steps is {stage2_steps!r}; set it in configs/train.yaml (4 epochs of the snow/sim-adj train frames)")
        steps = int(stage2_steps)
    save_freq = round(float(train_config["save_fraction"]) * steps)
    if save_freq < 1:
        raise ValueError(f"save_fraction {train_config['save_fraction']} x steps {steps} gives save_freq {save_freq} < 1")
    run_dir = paths.run_dir(run_spec.run_key)
    init_adapter_dir = stage1_adapter_dir(run_spec, paths)
    command = ["python", "-m", TRAIN_LOOP_MODULE,
            "--dataset-dir", str(paths.dataset_dir),
            "--manifest", str(paths.dataset_dir / MANIFEST_FILE_NAME),
            "--labels", str(paths.dataset_dir / LABELS_FILE_NAME),
            "--test-root", str(paths.test_root),
            "--split-manifest", str(run_dir / SPLIT_MANIFEST_FILE_NAME),
            "--output-dir", str(run_dir),
            "--train-episode-ids", str(run_dir / TRAIN_EPISODE_IDS_FILE_NAME),
            "--steps", str(steps), "--save-freq", str(save_freq), "--seed", str(run_spec.seed),
            "--resume", "auto",
            "--init-from", run_spec.init_from]
    return command if init_adapter_dir is None else [*command, "--init-adapter-dir", str(init_adapter_dir)]


def split_episode_ids(splits_entry: dict) -> tuple[list[int], list[int]]:
    """(train ids, val ids) of one splits.json entry; val ids are the union over its val sets, first-seen order."""
    train_ids = [int(episode_id) for episode_id in splits_entry["train"]]
    val_ids = list(dict.fromkeys(int(episode_id) for ids in splits_entry["val"].values() for episode_id in ids))
    return train_ids, val_ids


def build_recipe_split_manifest(splits_entry: dict, episodes_csv: Path, recordings_json: Path) -> dict:
    """The recipe's split manifest: run ids of the train/val episodes plus their time spans from recordings.json."""
    episode_table = read_episodes(episodes_csv)
    train_ids, val_ids = split_episode_ids(splits_entry)
    train_run_ids = list(dict.fromkeys(episode_table[episode_id]["run_id"] for episode_id in train_ids))
    val_run_ids = list(dict.fromkeys(episode_table[episode_id]["run_id"] for episode_id in val_ids))
    recording_spans_us = json.loads(Path(recordings_json).read_text())
    return build_split_manifest(train_run_ids, val_run_ids, recording_spans_us)


def _git_sha() -> str:
    """Commit of this run: env GIT_SHA when set (a copy of the code without .git), else the local HEAD."""
    return os.environ.get("GIT_SHA") or subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def _gpu_name() -> str | None:
    """First GPU name from nvidia-smi, or None when nvidia-smi is missing or fails (e.g. a dry run)."""
    try:
        output = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                capture_output=True, text=True, check=True).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        return None
    return output[0].strip() if output else None


def write_run_info(run_dir: Path, run_spec: RunSpec, train_config: dict, splits_json: Path, git_sha: str,
                   backend: str, gpu: str | None) -> Path:
    """Write run_info.json.

    Re-run rule: an existing run_info.json with the same git SHA and splits.json hash is a resume (an interrupted run started again,
    `--resume auto`) and is not logged; a different SHA or splits hash is a re-run and appends the previous run to
    rerun_log. The existing log is always kept.
    """
    run_info_path = run_dir / RUN_INFO_FILE_NAME
    splits_hash = hashlib.sha256(Path(splits_json).read_bytes()).hexdigest()
    rerun_log = []
    if run_info_path.exists():
        previous = json.loads(run_info_path.read_text())
        rerun_log = list(previous.get("rerun_log", []))
        if (previous["git_sha"], previous["splits_json_sha256"]) != (git_sha, splits_hash):
            rerun_log.append({"previous_git_sha": previous["git_sha"], "previous_written_utc": previous["written_utc"]})
    run_info = {"run_key": run_spec.run_key, "git_sha": git_sha, "written_utc": datetime.now(timezone.utc).isoformat(),
                "merged_config": {"train": train_config, "run_spec": asdict(run_spec)},
                "splits_json_sha256": splits_hash,
                "seed": run_spec.seed, "init_from": run_spec.init_from, "backend": backend, "gpu": gpu,
                "rerun_log": rerun_log}
    run_dir.mkdir(parents=True, exist_ok=True)
    run_info_path.write_text(json.dumps(run_info, indent=2) + "\n")
    return run_info_path


def require_resumable(run_dir: Path, train_ids: list[int]) -> None:
    """Refuse a run_dir whose checkpoints were not trained on exactly train_ids (`--resume auto` would continue them)."""
    if find_latest_checkpoint(run_dir) is None:
        return
    ids_path = run_dir / TRAIN_EPISODE_IDS_FILE_NAME
    if not ids_path.exists() or json.loads(ids_path.read_text()) != train_ids:
        raise ValueError(f"{run_dir} holds checkpoints of another or unrecorded episode list "
                         f"({TRAIN_EPISODE_IDS_FILE_NAME}); move it aside before training")


def resolve_run_spec(run_key: str, repo_root: Path = REPO_ROOT) -> RunSpec:
    """The single RunSpec of configs/experiments.yaml whose run_key equals `run_key`."""
    config = load_experiments_config(repo_root / "configs/experiments.yaml")
    matches = filter_runs(expand_runs(config), run_key)
    exact = [run for run in matches if run.run_key == run_key]
    if len(exact) != 1:
        raise ValueError(f"run_key {run_key!r} matches {len(exact)} runs, expected exactly 1")
    return exact[0]


def main(argv: list[str] | None = None, repo_root: Path = REPO_ROOT) -> int:
    """Check the run, write run_info.json and the split manifest, then run the train_loop (dry run: print argv only)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-key", default=os.environ.get("RUN_KEY"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.run_key:
        raise SystemExit("--run-key or env RUN_KEY is required")
    run_spec = resolve_run_spec(args.run_key, repo_root)
    train_config = yaml.safe_load((repo_root / "configs/train.yaml").read_text())
    paths = TrainPaths.under(repo_root, train_config["output_root"])
    from boreas_cosmos_diffusion.select_checkpoint import require_init_selected  # lazy: select_checkpoint imports this module

    require_init_selected(run_spec, paths.output_root)
    splits_entry = json.loads(paths.splits_json.read_text())[run_spec.run_key]
    train_ids, val_ids = split_episode_ids(splits_entry)
    assert_no_test_episodes([*train_ids, *val_ids], read_episodes(paths.episodes_csv))
    command = build_train_command(run_spec, train_config, paths)
    if args.dry_run:
        print(" ".join(command))
        return 0
    run_dir = paths.run_dir(run_spec.run_key)
    require_resumable(run_dir, train_ids)  # before anything is written into run_dir
    split_manifest = build_recipe_split_manifest(splits_entry, paths.episodes_csv, paths.dataset_dir / RECORDINGS_FILE_NAME)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / SPLIT_MANIFEST_FILE_NAME).write_text(json.dumps(split_manifest, indent=2) + "\n")
    (run_dir / TRAIN_EPISODE_IDS_FILE_NAME).write_text(json.dumps(train_ids) + "\n")
    write_run_info(run_dir, run_spec, train_config, paths.splits_json, _git_sha(),
                   "local", _gpu_name())
    # Same interpreter as this launcher (the Alpamayo env), not whatever `python` is on PATH.
    loop_flags = command[command.index("--dataset-dir"):]
    return subprocess.run([sys.executable, "-m", TRAIN_LOOP_MODULE, *loop_flags], check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
