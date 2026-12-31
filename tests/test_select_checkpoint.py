"""Acceptance tests for select_checkpoint.py: argmin picks, test-episode refusal, stage-2 gate."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from boreas_cosmos_diffusion import select_checkpoint
from boreas_cosmos_diffusion.runs import RunSpec

NUM_WAYPOINTS = 64
VAL_SETS = ("val_a", "val_b")


def make_run_spec(init_from="base"):
    return RunSpec(run_key="snow/x/s1", setting="snow", weathers=("snow",), sources=("clear",), val_sets=VAL_SETS,
                   selections=("sel_a", "sel_b"), trajectory_mode="original", seed=1, train_set_key="k", init_from=init_from)


@pytest.fixture
def dataset_dir(tmp_path):
    """Episodes 0 and 1 are val, episode 2 is a test episode; one manifest row per episode, all-zero labels."""
    dataset = tmp_path / "trainval"
    dataset.mkdir()
    rows = [{"run_id": "r", "episode_index": index, "timestamp_us": index, "frame_paths": [], "frame_timestamps_us": [],
             "label_row": index} for index in range(3)]
    (dataset / "manifest.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    np.savez(dataset / "labels.npz", ego_history_xyz=np.zeros((3, 20, 3)), ego_history_rot=np.zeros((3, 20, 3, 3)),
             waypoints_xyz=np.zeros((3, NUM_WAYPOINTS, 3)), waypoints_rot=np.zeros((3, NUM_WAYPOINTS, 3, 3)))
    with open(dataset / "episodes.csv", "w", newline="") as episodes_file:
        writer = csv.DictWriter(episodes_file, fieldnames=["episode_index", "role", "drive_role"])
        writer.writeheader()
        for index, role in enumerate(["val", "val", "test_train_segment"]):
            writer.writerow({"episode_index": index, "role": role, "drive_role": "clear_val"})
    return dataset


def fake_predict(checkpoint_dir, dataset_dir, sample_ids, eval_seed):
    """Constant forward offset per checkpoint: step 1 off by 3 m, step 2 off by 1 m, step 3 off by 1 m (tie)."""
    offset = {"checkpoint-1": 3.0, "checkpoint-2": 1.0, "checkpoint-3": 1.0}[checkpoint_dir.name]
    prediction = np.zeros((len(sample_ids), NUM_WAYPOINTS, 3), dtype=np.float32)
    prediction[:, :, 0] = offset
    return prediction


def test_scores_and_picks_argmin_per_val_set(dataset_dir, tmp_path):
    run_dir = tmp_path / "run"
    for name in ("checkpoint-1", "checkpoint-2", "checkpoint-3", ".checkpoint-4.tmp"):
        (run_dir / name).mkdir(parents=True)
    run_spec = make_run_spec()
    splits_entry = {"val": {"val_a": [0], "val_b": [1]}}
    rows = select_checkpoint.score_checkpoints(run_spec, run_dir, splits_entry, dataset_dir, 0, predict_fn=fake_predict)
    assert len(rows) == 6
    csv_path = tmp_path / "val_scores.csv"
    select_checkpoint.write_val_scores(rows, csv_path)
    select_checkpoint.write_val_scores(rows, csv_path)
    assert len(list(csv.DictReader(open(csv_path)))) == 6
    picks = select_checkpoint.pick_checkpoints(rows, run_spec)
    assert picks["sel_a"]["checkpoint_step"] == 2 and picks["sel_b"]["val_set"] == "val_b"
    assert picks["sel_b"]["checkpoint_step"] == 2 and picks["sel_a"]["ADE"] == pytest.approx(1.0)


def test_refuses_val_set_with_test_episode(dataset_dir, tmp_path):
    (tmp_path / "run" / "checkpoint-1").mkdir(parents=True)
    with pytest.raises(ValueError, match="test episode"):
        select_checkpoint.score_checkpoints(make_run_spec(), tmp_path / "run", {"val": {"val_a": [0, 2]}}, dataset_dir, 0,
                                            predict_fn=fake_predict)


def test_refuses_val_set_matching_no_manifest_rows(dataset_dir, tmp_path):
    (tmp_path / "run" / "checkpoint-1").mkdir(parents=True)
    with pytest.raises(ValueError, match="matches no manifest rows"):
        select_checkpoint.score_checkpoints(make_run_spec(), tmp_path / "run", {"val": {"val_a": []}}, dataset_dir, 0,
                                            predict_fn=fake_predict)


def test_stage2_refuses_without_stage1_selection(tmp_path):
    run_spec = make_run_spec(init_from="shared/stage1/s1")
    with pytest.raises(ValueError, match="no selection"):
        select_checkpoint.require_init_selected(run_spec, tmp_path)
    (tmp_path / "shared/stage1/s1").mkdir(parents=True)
    (tmp_path / "shared/stage1/s1/selected.json").write_text("{}")
    select_checkpoint.require_init_selected(run_spec, tmp_path)


def test_new_selection_needs_a_row_hash_no_other_run_has(tmp_path):
    """No hash -> refused; a hash shared with a same-seed run of the config -> refused; other seeds and backups are ignored."""
    run_specs = [SimpleNamespace(run_key=run_key, seed=seed)
                 for run_key, seed in (("shared/stage1/s1", 1), ("snow/x/s1", 1), ("snow/y/s1", 1), ("snow/x/s2", 2))]
    stage1, first, second, other_seed = run_specs

    def write_run_info(run_key, **fields):
        (tmp_path / run_key).mkdir(parents=True, exist_ok=True)
        (tmp_path / run_key / "run_info.json").write_text(json.dumps(fields))

    def require(run_spec):
        select_checkpoint.require_unique_training_rows(run_spec, tmp_path, run_specs)

    write_run_info(stage1.run_key)  # predates the hash; does not block others
    with pytest.raises(ValueError, match="never checked"):
        require(stage1)
    write_run_info(first.run_key, train_row_set_sha256="aa")
    write_run_info(second.run_key, train_row_set_sha256="bb")
    write_run_info(other_seed.run_key, train_row_set_sha256="aa")
    write_run_info("backup/snow/x/s1", train_row_set_sha256="aa")
    require(first)
    write_run_info(second.run_key, train_row_set_sha256="aa")
    with pytest.raises(ValueError, match="same training rows"):
        require(first)


def test_main_refuses_an_unchecked_run_before_scoring(tmp_path, monkeypatch):
    """A finished run without a row hash is refused by main, and nothing is scored."""
    run_key = "shared/stage1/s1000"
    repo_root = Path(__file__).resolve().parents[1]
    (tmp_path / "configs").mkdir()
    for name in ("experiments.yaml", "train.yaml", "eval.yaml"):
        (tmp_path / "configs" / name).write_text((repo_root / "configs" / name).read_text())
    run_dir = tmp_path / "outputs/train" / run_key
    run_dir.mkdir(parents=True)
    (run_dir / "train_done.json").write_text("{}")
    (run_dir / "run_info.json").write_text("{}")
    (tmp_path / "outputs/splits.json").write_text(json.dumps({run_key: {}}))
    monkeypatch.setattr(select_checkpoint, "score_checkpoints", lambda *arguments: pytest.fail("scored an unchecked run"))
    with pytest.raises(ValueError, match="never checked"):
        select_checkpoint.main(["--run-key", run_key], repo_root=tmp_path)
