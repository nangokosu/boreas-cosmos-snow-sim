"""Per-run train / val episode-id lists from episodes.csv + RunSpecs.

Splits are by whole recording role, never by random frame. Outputs: outputs/splits.json (no test ids, ever) and
outputs/test_sets.json (test_train_segment / test_heldout_segment, read only by eval.py; this module only writes it, never reads it back).
Stage-2 sources (synthetic snow, nested real doses) and val sets are in TRAIN_SELECTORS / VAL_SELECTORS below.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import yaml

from boreas_cosmos_diffusion import runs
from boreas_cosmos_diffusion.data_prep import ROLE_TEST_HELDOUT_SEGMENT, ROLE_TEST_TRAIN_SEGMENT, TEST_DRIVE_ROLE
from boreas_cosmos_diffusion.segments import LABEL_TRAIN

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
EPISODES_CSV = REPO_ROOT / "data/processed/episodes_all.csv"  # real + synthetic rows, written by data_prep --stage assemble (synthetic_assembly); episodes.csv holds the real rows only
OUTPUT_DIR = REPO_ROOT / "outputs"
SPLITS_JSON_NAME, TEST_SETS_JSON_NAME = "splits.json", "test_sets.json"
RECORDING_TIME_FORMAT = "%Y-%m-%d-%H-%M"  # recording ids are YYYY-MM-DD-HH-MM
TEST_EPISODE_ROLES = (ROLE_TEST_TRAIN_SEGMENT, ROLE_TEST_HELDOUT_SEGMENT)  # episodes.csv `role` values (data_prep.py)
STAGE1_DRIVE_ROLE, VAL_CLEAR_DRIVE_ROLE = "clear_train", "clear_val"
SNOW_TRAIN_DRIVE_ROLE, SNOW_VAL_DRIVE_ROLE, SYNTH_SOURCE_DRIVE_ROLE = "snow_train", "snow_val", "snow_synth_source"
SOURCE_REAL, SOURCE_SYNTHETIC = "real", "synthetic"  # episodes.csv `source` values
PERCENT = 100  # real_dose_percent is a percentage
JSON_INDENT = 2


def read_episodes(episodes_csv: Path) -> dict[int, dict]:
    """episodes.csv rows keyed by integer episode_index."""
    with open(episodes_csv, newline="") as episodes_file:
        return {int(row["episode_index"]): row for row in csv.DictReader(episodes_file)}


def _ids_where(episodes: dict[int, dict], drive_role: str, segment: str, source: str = SOURCE_REAL) -> list[int]:
    """Sorted ids of the episodes of one drive role, segment and source (real by default: clear originals, never synthetic twins)."""
    return sorted(episode_id for episode_id, row in episodes.items()
                  if row["drive_role"] == drive_role and row["segment"] == segment and row["source"] == source)


def _synthetic_ids(episodes: dict[int, dict], drive_role: str, weathers, trajectory_mode: str) -> list[int]:
    """Sorted ids of synthetic twins of one source drive role, in the run's weathers and trajectory mode."""
    return sorted(episode_id for episode_id, row in episodes.items()
                  if row["source"] == SOURCE_SYNTHETIC and row["drive_role"] == drive_role
                  and row["synth_weather"] in weathers and row["trajectory_mode"] == trajectory_mode)


def select_real_dose(episodes: dict[int, dict], dose_percent: int, splits_config: dict) -> set[int]:
    """Nested, seeded, arc-stratified dose of the real snow_train train-segment episodes.

    Pool is ordered by (chunk_index, piece_index) (= arc order on the one loop), cut into `dose_arc_strata` contiguous
    equal-count strata, each shuffled with default_rng(subset_seed), then interleaved round-robin. Dose d is the shortest
    prefix whose summed num_frames >= d/100 * the pool's frames, so doses are prefixes of one list and therefore nested.
    """
    pool = sorted(_ids_where(episodes, SNOW_TRAIN_DRIVE_ROLE, LABEL_TRAIN),
                  key=lambda episode_id: (int(episodes[episode_id]["chunk_index"]), int(episodes[episode_id]["piece_index"]), episode_id))
    rng = np.random.default_rng(splits_config["subset_seed"])
    strata = [[int(episode_id) for episode_id in stratum]  # plain ints: numpy int64 is not JSON serializable
              for stratum in np.array_split(np.array(pool, dtype=int), splits_config["dose_arc_strata"])]
    for stratum in strata:
        rng.shuffle(stratum)  # in place, strata in arc order -> deterministic draw order
    interleaved = [stratum[position] for position in range(max(map(len, strata), default=0)) for stratum in strata if position < len(stratum)]
    target_frames = dose_percent / PERCENT * sum(int(episodes[episode_id]["num_frames"]) for episode_id in pool)
    selected, frames = set(), 0
    for episode_id in interleaved:
        if frames >= target_frames:
            break
        selected.add(episode_id)
        frames += int(episodes[episode_id]["num_frames"])
    return selected


# Selectors take (episodes, run_spec, splits_config). A source with no entry, or no episodes yet, makes the run skipped.
TRAIN_SELECTORS = {
    "clear": lambda episodes, run_spec, splits_config: _ids_where(episodes, STAGE1_DRIVE_ROLE, LABEL_TRAIN),
    "synthetic_adverse": lambda episodes, run_spec, splits_config: _synthetic_ids(
        episodes, SYNTH_SOURCE_DRIVE_ROLE, run_spec.weathers, run_spec.trajectory_mode),
    "real_adverse_dose": lambda episodes, run_spec, splits_config: sorted(
        select_real_dose(episodes, run_spec.real_dose_percent, splits_config)),
}
# Val-set names are the ones runs.py derives (selection + setting); this table is keyed by name, never by experiment.
VAL_SELECTORS = {
    "val_clear": lambda episodes, run_spec, splits_config: _ids_where(episodes, VAL_CLEAR_DRIVE_ROLE, LABEL_TRAIN),
    "val_real_snow": lambda episodes, run_spec, splits_config: _ids_where(episodes, SNOW_VAL_DRIVE_ROLE, LABEL_TRAIN),
    "val_sim_snow": lambda episodes, run_spec, splits_config: _synthetic_ids(
        episodes, VAL_CLEAR_DRIVE_ROLE, run_spec.weathers, run_spec.trajectory_mode),
}


def assert_no_test_episodes(episode_ids, episodes: dict[int, dict]) -> None:
    """Raise if any id is unknown or belongs to a test episode role or test drive role."""
    for episode_id in episode_ids:
        if episode_id not in episodes:
            raise ValueError(f"episode {episode_id} is not in episodes.csv")
        row = episodes[episode_id]
        if row["role"] in TEST_EPISODE_ROLES or row["drive_role"] == TEST_DRIVE_ROLE:
            raise ValueError(f"episode {episode_id} is a test episode (role {row['role']!r}); refusing")


def build_run_splits(run_spec, episodes: dict[int, dict], splits_config: dict) -> dict | None:
    """{"train", "val", "train_set_key"} for one RunSpec; None when a source or val set has no selector yet; ValueError when a selector returns no ids."""
    if not all(source in TRAIN_SELECTORS for source in run_spec.sources) or not all(val_set in VAL_SELECTORS for val_set in run_spec.val_sets):
        return None  # stage-2 source or val set not implemented yet
    train_ids = {episode_id for source in run_spec.sources for episode_id in TRAIN_SELECTORS[source](episodes, run_spec, splits_config)}
    val_ids = {val_set: VAL_SELECTORS[val_set](episodes, run_spec, splits_config) for val_set in run_spec.val_sets}
    for set_name, ids in {"train": train_ids, **val_ids}.items():
        if not ids:
            raise ValueError(f"{run_spec.run_key}: the {set_name} set selects no episodes (episodes.csv incomplete?)")
    all_val_ids = {episode_id for ids in val_ids.values() for episode_id in ids}
    overlap = train_ids & all_val_ids
    if overlap:
        raise ValueError(f"{run_spec.run_key}: episodes in both train and val: {sorted(overlap)[:5]}")
    for episode_ids in (train_ids, all_val_ids):
        assert_no_test_episodes(episode_ids, episodes)
    return {"train": sorted(train_ids), "val": val_ids, "train_set_key": run_spec.train_set_key}


def build_test_sets(episodes: dict[int, dict]) -> dict[str, dict[str, list[int]]]:
    """{"test_train_segment": {recording: [ids]}, "test_heldout_segment": {...}}; one entry per recording, so a segment-only recording stays its own row."""
    test_sets: dict[str, dict[str, list[int]]] = {role: {} for role in TEST_EPISODE_ROLES}
    for episode_id in sorted(episodes):
        row = episodes[episode_id]
        if row["role"] in TEST_EPISODE_ROLES:
            test_sets[row["role"]].setdefault(row["run_id"], []).append(episode_id)
    return test_sets


def check_recording_roles(drives: dict[str, list[str]], segments: dict, min_gap_hours: float) -> None:
    """Raise if a recording has two roles without a `segments` entry naming both, or a test recording is too close to a train/val one."""
    roles_by_recording: dict[str, set[str]] = {}
    for role, recordings in drives.items():
        for recording in recordings:
            roles_by_recording.setdefault(recording, set()).add(role)
    split_recordings = set()
    for recording, roles in roles_by_recording.items():
        if len(roles) > 1:
            if not roles <= set(segments.get(recording, {})):
                raise ValueError(f"recording {recording} has roles {sorted(roles)} but `segments` does not list them all")
            split_recordings.add(recording)
    min_gap = timedelta(hours=min_gap_hours)
    for test_recording in drives.get(TEST_DRIVE_ROLE, []):
        test_time = datetime.strptime(test_recording, RECORDING_TIME_FORMAT)
        for role, recordings in drives.items():
            if role == TEST_DRIVE_ROLE:
                continue
            for other in recordings:
                if other == test_recording and other in split_recordings:
                    continue  # exemption: one recording, one role per segment
                gap = abs(test_time - datetime.strptime(other, RECORDING_TIME_FORMAT))
                if gap < min_gap:
                    raise ValueError(f"test recording {test_recording} is within {min_gap_hours} h of {role} recording {other}")


def build_all(splits_config: dict, experiments_config: dict, episodes: dict[int, dict]):
    """(splits dict, test_sets dict, skipped run_keys) after the role and gap checks."""
    check_recording_roles(splits_config["drives"], splits_config.get("segments", {}), splits_config["min_test_gap_hours"])
    splits, skipped = {}, []
    for run_spec in runs.expand_runs(experiments_config):
        run_splits = build_run_splits(run_spec, episodes, splits_config)
        if run_splits is None:
            skipped.append(run_spec.run_key)
        else:
            splits[run_spec.run_key] = run_splits
    return splits, build_test_sets(episodes), skipped


def main(argv=None) -> None:
    """CLI: write outputs/splits.json and outputs/test_sets.json (--test-sets-only: just the latter) and print per-run counts."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes-csv", type=Path, default=EPISODES_CSV)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--test-sets-only", action="store_true", help="write only test_sets.json (test-only episode table)")
    args = parser.parse_args(argv)
    splits_config = yaml.safe_load((CONFIG_DIR / "splits.yaml").read_text())
    if args.test_sets_only:  # no build_run_splits: a test-only table has no training episodes
        check_recording_roles(splits_config["drives"], splits_config.get("segments", {}), splits_config["min_test_gap_hours"])
        test_sets = build_test_sets(read_episodes(args.episodes_csv))
        if not any(test_sets.values()):
            raise SystemExit(f"{args.episodes_csv}: no test episodes")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / TEST_SETS_JSON_NAME).write_text(json.dumps(test_sets, indent=JSON_INDENT, sort_keys=True) + "\n")
        for segment_name, recordings in test_sets.items():
            print(f"{segment_name}: { {recording: len(ids) for recording, ids in recordings.items()} }")
        return
    experiments_config = runs.load_experiments_config(CONFIG_DIR / "experiments.yaml")
    splits, test_sets, skipped = build_all(splits_config, experiments_config, read_episodes(args.episodes_csv))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in ((SPLITS_JSON_NAME, splits), (TEST_SETS_JSON_NAME, test_sets)):
        (args.output_dir / name).write_text(json.dumps(payload, indent=JSON_INDENT, sort_keys=True) + "\n")
    for run_key, run_splits in splits.items():
        val_counts = {val_set: len(ids) for val_set, ids in run_splits["val"].items()}
        print(f"{run_key}: train={len(run_splits['train'])} val={val_counts}")
    for run_key in skipped:
        print(f"skipped (source or val set not implemented yet): {run_key}")


if __name__ == "__main__":
    main()
