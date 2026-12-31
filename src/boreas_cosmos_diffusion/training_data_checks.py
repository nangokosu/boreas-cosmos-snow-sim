"""Guards that compare what a model should train on with what the training loader holds (guards against a loader that filters by recording instead of by episode).

Pure functions over loaded rows (anything with episode_index, timestamp_us, label_row, frame_paths,
frame_timestamps_us). Deliberately independent of alpamayo_adapter.select_training_records, the code they check.
Model roles come from the RunSpec fields, never from run names.
"""
import hashlib
import json
from collections import Counter

import numpy as np

from boreas_cosmos_diffusion.runs import DOSE_SOURCE
from boreas_cosmos_diffusion.splits import SOURCE_REAL, SOURCE_SYNTHETIC

ORIGINAL_MODE = "original"  # episodes.csv trajectory_mode of labels at the recorded pace (runs.ALLOWED_TRAJECTORY_MODES)


def _row_keys(records) -> list[tuple]:
    """(episode_index, label_row, timestamp_us) per row: the identity of one training sample."""
    return [(record.episode_index, record.label_row, record.timestamp_us) for record in records]


def row_set_sha256(records) -> str:
    """Order-independent sha256 of the loaded rows."""
    return hashlib.sha256(json.dumps(sorted(_row_keys(records))).encode()).hexdigest()


def check_loaded_rows(records, expected_episode_ids, episodes: dict) -> list[str]:
    """Failures when the loaded episodes are not exactly the expected ones, each with its episodes.csv num_frames rows."""
    loaded = Counter(record.episode_index for record in records)
    expected = {int(episode_id) for episode_id in expected_episode_ids}
    failures = []
    if expected - set(loaded):
        failures.append(f"listed episodes not loaded: {sorted(expected - set(loaded))}")
    if set(loaded) - expected:
        failures.append(f"loaded episodes not listed: {sorted(set(loaded) - expected)}")
    for episode_id in sorted(expected & set(loaded)):
        if episode_id not in episodes or loaded[episode_id] != int(episodes[episode_id]["num_frames"]):
            frames = episodes.get(episode_id, {}).get("num_frames")
            failures.append(f"episode {episode_id}: {loaded[episode_id]} rows loaded, episodes.csv num_frames is {frames}")
    if len(set(_row_keys(records))) != len(records):
        failures.append("a row is loaded more than once")
    return failures


def _images(records) -> Counter:
    """Order-independent multiset of what the rows show (lists from JSON become hashable tuples)."""
    return Counter(_image(record) for record in records)


def _image(record) -> tuple:
    """What one row shows."""
    return record.timestamp_us, tuple(record.frame_paths), tuple(record.frame_timestamps_us)


def _check_label_versions(run_key: str, run_spec, records, episodes: dict) -> list[str]:
    """Synthetic rows carry the run's label version, real rows the original one."""
    wrong = sorted({record.episode_index for record in records
                    if episodes[record.episode_index]["trajectory_mode"] != (
                        run_spec.trajectory_mode if episodes[record.episode_index]["source"] == SOURCE_SYNTHETIC else ORIGINAL_MODE)})
    return [f"{run_key}: wrong label version (run wants {run_spec.trajectory_mode!r}) in episodes {wrong}"] if wrong else []


def _check_label_twins(records_by_run: dict, run_specs: dict) -> list[str]:
    """Runs that differ only in trajectory_mode show the same images and share no label row."""
    groups: dict = {}
    for run_key in sorted(records_by_run):
        run_spec = run_specs[run_key]
        if run_spec.real_dose_percent is None:
            groups.setdefault((run_spec.setting, run_spec.sources, run_spec.seed), []).append(run_key)
    failures = []
    for first_key, *other_keys in groups.values():
        for other_key in other_keys:  # only label-version arms share a group
            first, other = records_by_run[first_key], records_by_run[other_key]
            if _images(first) != _images(other):
                failures.append(f"{first_key} and {other_key} do not show the same images")
            if {record.label_row for record in first} & {record.label_row for record in other}:
                failures.append(f"{first_key} and {other_key} share a label row")
    return failures


def _check_dose_chains(records_by_run: dict, run_specs: dict, episodes: dict) -> list[str]:
    """no-dose base < smallest dose < ... (strictly nested); every added row is real snow with original labels."""
    chains: dict = {}
    for run_key in records_by_run:
        run_spec = run_specs[run_key]
        base_sources = tuple(source for source in run_spec.sources if source != DOSE_SOURCE)
        chain_key = (run_spec.setting, base_sources, run_spec.trajectory_mode, run_spec.seed)
        chains.setdefault(chain_key, []).append((run_spec.real_dose_percent or 0, run_key))  # base = dose 0
    failures = []
    for chain in chains.values():
        ordered = [run_key for _, run_key in sorted(chain)]
        for smaller_key, larger_key in zip(ordered, ordered[1:]):
            smaller, larger = set(_row_keys(records_by_run[smaller_key])), set(_row_keys(records_by_run[larger_key]))
            if not smaller < larger:
                failures.append(f"{smaller_key} is not strictly inside {larger_key}")
            weathers = run_specs[larger_key].weathers
            not_real = sorted({episode_id for episode_id, _, _ in larger - smaller
                               if (episodes[episode_id]["source"], episodes[episode_id]["trajectory_mode"]) != (SOURCE_REAL, ORIGINAL_MODE)
                               or episodes[episode_id]["weather"] not in weathers})
            if not_real:
                failures.append(f"{larger_key} adds rows that are not real adverse-weather rows with original labels: episodes {not_real}")
    return failures


def check_arm_relations(records_by_run: dict, run_specs: dict, episodes: dict) -> list[str]:
    """Failures of the relations between the runs' loaded rows; runs absent from records_by_run are not compared.

    records_by_run: run_key -> loaded rows; run_specs: run_key -> runs.RunSpec.
    """
    unknown = sorted({record.episode_index for records in records_by_run.values() for record in records} - set(episodes))
    if unknown:
        return [f"loaded episodes missing from the episode table: {unknown}"]
    failures = []
    for run_key in sorted(records_by_run):
        failures += _check_label_versions(run_key, run_specs[run_key], records_by_run[run_key], episodes)
    failures += _check_label_twins(records_by_run, run_specs)
    failures += _check_dose_chains(records_by_run, run_specs, episodes)
    run_by_hash: dict = {}  # (seed, row hash): another seed of a model legitimately repeats its rows
    for run_key in sorted(records_by_run):
        first_key = run_by_hash.setdefault((run_specs[run_key].seed, row_set_sha256(records_by_run[run_key])), run_key)
        if first_key != run_key:
            failures.append(f"{first_key} and {run_key} train on the same row set")
    return failures


def check_twin_label_values(records_by_run: dict, episodes: dict, labels, stopped_max_speed_mps: float) -> tuple[list[str], dict]:
    """(failures, {"compared", "identical"}) over twin rows: one image with original and re-timed (alpha < 1) labels.

    Rows of a car faster than stopped_max_speed_mps must differ in both waypoints and ego history; an adjusted episode
    without any such row fails. labels: the trainval labels.npz arrays, indexed by label_row.
    """
    speeds, waypoints, histories = labels["speed_mps"], labels["waypoints_xyz"], labels["ego_history_xyz"]
    original_rows, adjusted_rows = {}, []
    for records in records_by_run.values():
        for record in records:
            row = episodes.get(record.episode_index)
            if row is None:  # reported by check_arm_relations
                continue
            image = _image(record)
            if row["trajectory_mode"] == ORIGINAL_MODE:
                original_rows[image] = record.label_row
            elif float(row["alpha"]) < 1:
                adjusted_rows.append((record.episode_index, image, record.label_row))
    pairs = {(episode_id, label_row, original_rows[image])
             for episode_id, image, label_row in adjusted_rows if image in original_rows}
    differs_by_episode: dict = {}
    identical = compared = 0
    for episode_id, adjusted_row, original_row in pairs:
        if speeds[original_row] <= stopped_max_speed_mps:
            continue
        same = (np.array_equal(waypoints[adjusted_row], waypoints[original_row])
                or np.array_equal(histories[adjusted_row], histories[original_row]))
        compared += 1
        identical += same
        differs_by_episode[episode_id] = differs_by_episode.get(episode_id, False) or not same
    failures = [f"episode {episode_id}: alpha < 1 but no differing label row (adjusted labels equal the original ones)"
                for episode_id, differs in sorted(differs_by_episode.items()) if not differs]
    if adjusted_rows and not compared:
        failures.append("adjusted rows loaded but no moving twin row to compare their label values with")
    return failures, {"compared": compared, "identical": int(identical)}
