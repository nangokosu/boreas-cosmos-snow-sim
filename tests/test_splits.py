"""Acceptance tests for splits.py (stage-1 part); in-memory episodes plus the real configs/experiments.yaml."""
import json

import pytest

from boreas_cosmos_diffusion import runs, splits
from boreas_cosmos_diffusion.segments import LABEL_HELDOUT, LABEL_TRAIN

SOURCE_RUN_KEY = "shared/stage1/s1000"


SPLITS_CONFIG = {"subset_seed": 0, "dose_arc_strata": 5}
POOL_SIZE = 20  # fixture snow_train episodes


def _row(drive_role, segment=LABEL_TRAIN, role="train", run_id="r", source="real", synth_weather="", mode="original",
         chunk_index="0", piece_index="0", num_frames="10"):
    """episodes.csv-shaped row (all values strings, as csv.DictReader gives them)."""
    return {"drive_role": drive_role, "segment": segment, "role": role, "run_id": run_id, "source": source, "synth_weather": synth_weather,
            "trajectory_mode": mode, "chunk_index": chunk_index, "piece_index": piece_index, "num_frames": num_frames}


def _full_episodes():
    """EPISODES plus every other role: snow_train pool, snow_val, real snow_synth_source originals, synthetic twins in both modes."""
    episodes = dict(EPISODES)
    next_id = 100
    for chunk_index in range(POOL_SIZE):
        episodes[next_id] = _row("snow_train", chunk_index=str(chunk_index), num_frames=str(10 + chunk_index % 3))
        next_id += 1
    episodes[next_id] = _row("snow_train", segment=LABEL_HELDOUT)
    episodes[next_id + 1] = _row("snow_val", role="val")
    episodes[next_id + 2] = _row("snow_synth_source")  # clear original: never selected
    next_id += 3
    for mode in ("original", "weather_adjusted"):
        episodes[next_id] = _row("snow_synth_source", source="synthetic", synth_weather="snow", mode=mode)
        episodes[next_id + 1] = _row("clear_val", role="val", source="synthetic", synth_weather="snow", mode=mode)
        next_id += 2
    return episodes


EPISODES = {
    0: _row("clear_train"), 1: _row("clear_train"), 2: _row("clear_train", segment=LABEL_HELDOUT), 3: _row("clear_val", role="val"),
    4: _row("test", role="test_train_segment", run_id="2021-09-02-11-42"),
    5: _row("test", segment=LABEL_HELDOUT, role="test_heldout_segment", run_id="2021-01-26-11-22"),
}


def _stage1_spec():
    config = runs.load_experiments_config(splits.CONFIG_DIR / "experiments.yaml")
    return next(spec for spec in runs.expand_runs(config) if spec.run_key == SOURCE_RUN_KEY)


def test_no_test_id_in_splits_and_assert_raises():
    run_splits = splits.build_run_splits(_stage1_spec(), EPISODES, SPLITS_CONFIG)
    assert 4 not in run_splits["train"] and 4 not in run_splits["val"]["val_clear"]
    assert 5 not in run_splits["train"] + run_splits["val"]["val_clear"]
    with pytest.raises(ValueError):
        splits.assert_no_test_episodes([4], EPISODES)
    assert set(splits.build_test_sets(EPISODES)["test_heldout_segment"]) == {"2021-01-26-11-22"}


def test_train_is_exactly_clear_train_segment_and_val_disjoint():
    run_splits = splits.build_run_splits(_stage1_spec(), EPISODES, SPLITS_CONFIG)
    assert run_splits["train"] == [0, 1]
    assert run_splits["val"] == {"val_clear": [3]}
    empty_val = {episode_id: row for episode_id, row in EPISODES.items() if row["drive_role"] != "clear_val"}
    with pytest.raises(ValueError, match="val_clear"):
        splits.build_run_splits(_stage1_spec(), empty_val, SPLITS_CONFIG)


def test_gap_check_raises_within_24h_and_exempts_split_recording():
    drives = {"clear_train": ["2021-05-01-10-00"], "snow_train": ["2021-01-26-11-22"], "test": ["2021-05-02-09-00", "2021-01-26-11-22"]}
    segments = {"2021-01-26-11-22": {"snow_train": [LABEL_TRAIN], "test": [LABEL_HELDOUT]}}
    with pytest.raises(ValueError, match="within"):
        splits.check_recording_roles(drives, segments, 24)
    drives["test"] = ["2021-01-26-11-22"]
    splits.check_recording_roles(drives, segments, 24)
    with pytest.raises(ValueError, match="roles"):
        splits.check_recording_roles(drives, {}, 24)


def _specs():
    config = runs.load_experiments_config(splits.CONFIG_DIR / "experiments.yaml")
    return {spec.run_key: spec for spec in runs.expand_runs(config)}


def test_doses_nested_inside_snow_train_deterministic_and_large_enough():
    episodes = _full_episodes()
    pool = {episode_id for episode_id, row in episodes.items() if row["drive_role"] == "snow_train" and row["segment"] == LABEL_TRAIN}
    pool_frames = sum(int(episodes[episode_id]["num_frames"]) for episode_id in pool)
    doses = {percent: splits.select_real_dose(episodes, percent, SPLITS_CONFIG) for percent in (5, 10, 25, 100)}
    assert doses[5] < doses[10] < doses[25] < doses[100] == pool
    assert doses[5] == splits.select_real_dose(episodes, 5, SPLITS_CONFIG)
    assert all(type(episode_id) is int for dose in doses.values() for episode_id in dose)  # splits.json is written with json.dumps
    assert json.dumps(sorted(doses[100]))
    assert sum(int(episodes[episode_id]["num_frames"]) for episode_id in doses[5]) >= 0.05 * pool_frames


def test_all_main_runs_split_with_right_synthetic_mode_and_no_forbidden_rows():
    episodes = _full_episodes()
    config = runs.load_experiments_config(splits.CONFIG_DIR / "experiments.yaml")
    experiments_splits, _, skipped = splits.build_all(
        {"drives": {}, "min_test_gap_hours": 24, **SPLITS_CONFIG}, config, episodes)
    assert skipped == [] and len(experiments_splits) == 5
    for run_key, run_splits in experiments_splits.items():
        every_id = set(run_splits["train"]) | {i for ids in run_splits["val"].values() for i in ids}
        assert all(episodes[i]["role"] not in splits.TEST_EPISODE_ROLES for i in every_id)
        assert not any(episodes[i]["drive_role"] == "snow_synth_source" and episodes[i]["source"] == "real" for i in every_id)
    adj, plain = experiments_splits["snow/sim-adj/s1000"], experiments_splits["snow/sim/s1000"]
    assert {episodes[i]["trajectory_mode"] for i in adj["train"]} == {"weather_adjusted"}
    assert {episodes[i]["trajectory_mode"] for i in plain["train"]} == {"original"}
    assert {episodes[i]["trajectory_mode"] for i in adj["val"]["val_sim_snow"]} == {"weather_adjusted"}


def test_stage1_split_unchanged_by_synthetic_rows():
    assert (splits.build_run_splits(_stage1_spec(), _full_episodes(), SPLITS_CONFIG)
            == splits.build_run_splits(_stage1_spec(), {**EPISODES, **{k: v for k, v in _full_episodes().items() if k >= 100 and v["source"] == "synthetic"}}, SPLITS_CONFIG)
            ) and splits.build_run_splits(_stage1_spec(), _full_episodes(), SPLITS_CONFIG)["train"] == [0, 1]


def test_test_sets_only_leaves_splits_json_untouched(tmp_path):
    episodes_csv = tmp_path / "episodes.csv"
    header = "episode_index,drive_role,role,run_id\n"
    episodes_csv.write_text(header + "4,test,test_train_segment,2021-09-02-11-42\n5,test,test_heldout_segment,2021-01-26-11-22\n")
    splits_json = tmp_path / "splits.json"
    splits_json.write_bytes(b"training splits, not to be touched")
    arguments = ["--test-sets-only", "--episodes-csv", str(episodes_csv), "--output-dir", str(tmp_path)]
    splits.main(arguments)
    assert splits_json.read_bytes() == b"training splits, not to be touched"
    assert json.loads((tmp_path / "test_sets.json").read_text()) == {
        "test_train_segment": {"2021-09-02-11-42": [4]}, "test_heldout_segment": {"2021-01-26-11-22": [5]}}
    (tmp_path / "test_sets.json").unlink()
    episodes_csv.write_text(header + "0,clear_train,train,r\n")
    with pytest.raises(SystemExit, match="no test episodes"):
        splits.main(arguments)
    assert not (tmp_path / "test_sets.json").exists()
