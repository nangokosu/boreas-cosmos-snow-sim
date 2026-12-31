"""Run CLI: expand configs/experiments.yaml and train, then select, each matching run, one after another.

    PYTHONPATH=src python -m boreas_cosmos_diffusion.run --runs '<glob>' [--stages train,select] [--dry-run]

Start it with the policy env's Python (scripts/setup/policy_env.sh): every stage runs under the same interpreter. Runs
keep the config order (stage 1 first) and a run is selected before the next one starts, because stage 2 starts from the
selected stage-1 checkpoint. The first failure stops everything. Before any training, the rows the loader would feed
all stage-2 runs are compared with each other (training_data_checks); any failure refuses the whole call.
"""
import argparse
import json
import shlex
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import yaml

from boreas_cosmos_diffusion import alpamayo_adapter, train, training_data_checks
from boreas_cosmos_diffusion.runs import BASE_INIT, expand_runs, filter_runs, load_experiments_config
from boreas_cosmos_diffusion.splits import read_episodes

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_CONFIG_PATH = REPO_ROOT / "configs" / "experiments.yaml"
STAGE_MODULES = {"train": "boreas_cosmos_diffusion.train", "select": "boreas_cosmos_diffusion.select_checkpoint"}
DEFAULT_STAGES = ",".join(STAGE_MODULES)
DRY_RUN_OUTPUT_SEPARATOR = "\t"  # run key, then the command; the key is the first field
EXIT_SUCCESS = 0
EXIT_FAILURE = 1

CommandRunner = Callable[[Sequence[str]], int]


def run_command(argv: Sequence[str]) -> int:
    """Run one command to completion and return its exit code (the default runner; tests inject their own)."""
    return subprocess.run(list(argv), check=False).returncode


def stage_argv(stage: str, run_key: str) -> list[str]:
    """argv of one stage of one run, with the same Python interpreter as this process."""
    return [sys.executable, "-m", STAGE_MODULES[stage], "--run-key", run_key]


def check_stage2_rows(run_specs: list) -> list[str]:
    """Failures of the relations between the rows the training loader would feed the stage-2 runs (empty = consistent)."""
    train_config = yaml.safe_load((REPO_ROOT / "configs/train.yaml").read_text())
    data_config = yaml.safe_load((REPO_ROOT / "configs/data_prep.yaml").read_text())
    paths = train.TrainPaths.under(REPO_ROOT, train_config["output_root"])
    splits_by_run = json.loads(paths.splits_json.read_text())
    episodes = read_episodes(paths.episodes_csv)
    records = alpamayo_adapter.read_manifest(paths.dataset_dir / train.MANIFEST_FILE_NAME, paths.dataset_dir, paths.test_root)
    records_by_run, failures = {}, []
    for run_spec in run_specs:
        if run_spec.run_key not in splits_by_run:
            failures.append(f"{run_spec.run_key}: not in {paths.splits_json}")
            continue
        train_ids = splits_by_run[run_spec.run_key]["train"]
        unknown_ids = sorted(set(train_ids) - set(episodes))
        if unknown_ids:
            failures.append(f"{run_spec.run_key}: {len(unknown_ids)} train episode(s) missing from {paths.episodes_csv}")
            continue
        recording_ids = {episodes[episode_id]["run_id"] for episode_id in train_ids}
        try:
            records_by_run[run_spec.run_key] = alpamayo_adapter.select_training_records(records, recording_ids, train_ids)
        except ValueError as error:
            failures.append(f"{run_spec.run_key}: {error}")
    specs_by_key = {run_spec.run_key: run_spec for run_spec in run_specs}
    failures += training_data_checks.check_arm_relations(records_by_run, specs_by_key, episodes)
    if records_by_run:
        with np.load(paths.dataset_dir / alpamayo_adapter.LABELS_FILE_NAME) as npz_file:
            labels = {name: npz_file[name] for name in ("speed_mps", "waypoints_xyz", "ego_history_xyz")}
        failures += training_data_checks.check_twin_label_values(
            records_by_run, episodes, labels, data_config["visual_check"]["stopped_max_speed_mps"])[0]
    return failures


def build_parser() -> argparse.ArgumentParser:
    """Command-line options of the run CLI."""
    parser = argparse.ArgumentParser(description="Train and select the runs of configs/experiments.yaml matching a glob.")
    parser.add_argument("--runs", required=True, help="fnmatch glob over run keys, e.g. 'snow/*' or '*'")
    parser.add_argument("--stages", default=DEFAULT_STAGES, help="comma-separated stages: train, select")
    parser.add_argument("--dry-run", action="store_true", help="print each run key and command, run nothing")
    return parser


def main(argv: Sequence[str] | None = None, runner: CommandRunner = run_command) -> int:
    """Run the stages of every run matching --runs in order (or print the commands with --dry-run)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    stages = args.stages.split(",")
    unknown_stages = [stage for stage in stages if stage not in STAGE_MODULES]
    if unknown_stages:
        parser.error(f"unknown stage(s) {unknown_stages}; choose from {list(STAGE_MODULES)}")
    # Expansion validates the yaml at the boundary; an empty selection is an error, not a silent no-op.
    all_runs = expand_runs(load_experiments_config(EXPERIMENTS_CONFIG_PATH))
    selected_runs = filter_runs(all_runs, args.runs)
    if not selected_runs:
        print(f"no runs match --runs {args.runs!r}", file=sys.stderr)
        return EXIT_FAILURE
    if "train" in stages and not args.dry_run and any(run_spec.init_from != BASE_INIT for run_spec in selected_runs):
        # Every stage-2 run, not only the selected ones: a single arm has nothing to be compared with.
        failures = check_stage2_rows([run_spec for run_spec in all_runs if run_spec.init_from != BASE_INIT])
        for failure in failures:
            print(f"training data check: {failure}", file=sys.stderr)
        if failures:
            return EXIT_FAILURE
    for run_spec in selected_runs:
        for stage in stages:
            command = stage_argv(stage, run_spec.run_key)
            if args.dry_run:
                print(f"{run_spec.run_key}{DRY_RUN_OUTPUT_SEPARATOR}{shlex.join(command)}")
                continue
            print(f"{stage} {run_spec.run_key}", flush=True)
            if runner(command) != EXIT_SUCCESS:
                print(f"{stage} failed for {run_spec.run_key}; stopping", file=sys.stderr)
                return EXIT_FAILURE
    return EXIT_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
