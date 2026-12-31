"""Acceptance tests for train.py: argv snapshot, test-episode refusal."""
import json
import types
from pathlib import Path

import pytest
import yaml

from boreas_cosmos_diffusion import train

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE1_RUN_KEY = "shared/stage1/s1000"
EPISODE_HEADER = "episode_index,run_id,role,drive_role,segment\n"


def test_stage1_argv_snapshot():
    run_spec = train.resolve_run_spec(STAGE1_RUN_KEY, REPO_ROOT)
    train_config = {"steps": 20000, "save_fraction": 0.1}
    paths = train.TrainPaths.under(Path("/repo"), "outputs/train")
    assert train.build_train_command(run_spec, train_config, paths) == [
        "python", "-m", "boreas_cosmos_diffusion.train_loop",
        "--dataset-dir", "/repo/data/processed/trainval",
        "--manifest", "/repo/data/processed/trainval/manifest.jsonl",
        "--labels", "/repo/data/processed/trainval/labels.npz",
        "--test-root", "/repo/data/processed/test",
        "--split-manifest", f"/repo/outputs/train/{STAGE1_RUN_KEY}/split_manifest.json",
        "--output-dir", f"/repo/outputs/train/{STAGE1_RUN_KEY}",
        "--train-episode-ids", f"/repo/outputs/train/{STAGE1_RUN_KEY}/train_episode_ids.json",
        "--steps", "20000", "--save-freq", "2000", "--seed", "1000", "--resume", "auto",
        "--init-from", "base"]
    with pytest.raises(ValueError):
        train.build_train_command(run_spec, {"steps": 3, "save_fraction": 0.1}, paths)


def make_repo(tmp_path, val_role):
    """A fake repo root: real configs, an episodes.csv with one train and one val episode, and a splits.json."""
    (tmp_path / "configs").mkdir()
    for name in ("experiments.yaml", "train.yaml", "synthetic.yaml", "trajectory.yaml"):
        (tmp_path / "configs" / name).write_text((REPO_ROOT / "configs" / name).read_text())
    (tmp_path / "data/processed/trainval").mkdir(parents=True)
    (tmp_path / "data/processed/trainval/episodes.csv").write_text(EPISODE_HEADER + f"0,run-a,train,clear_train,train_segment\n1,run-b,{val_role},clear_val,train_segment\n")
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs/splits.json").write_text(json.dumps(
        {STAGE1_RUN_KEY: {"train": [0], "val": {"val_clear": [1]}, "train_set_key": "x"}}))
    return tmp_path


def test_main_refuses_test_episode_in_splits(tmp_path):
    repo_root = make_repo(tmp_path, "test_train_segment")
    with pytest.raises(ValueError, match="test episode"):
        train.main(["--run-key", STAGE1_RUN_KEY, "--dry-run"], repo_root=repo_root)


def test_main_dry_run_prints_argv(tmp_path, capsys):
    repo_root = make_repo(tmp_path, "val")
    assert train.main(["--run-key", STAGE1_RUN_KEY, "--dry-run"], repo_root=repo_root) == 0
    assert "--output-dir" in capsys.readouterr().out
    assert not (repo_root / "outputs/train").exists()


def test_main_refuses_episode_missing_from_trainval_episodes(tmp_path):
    repo_root = make_repo(tmp_path, "val")
    (repo_root / "outputs/splits.json").write_text(json.dumps(
        {STAGE1_RUN_KEY: {"train": [0], "val": {"val_clear": [99]}, "train_set_key": "x"}}))
    with pytest.raises(ValueError, match="not in episodes.csv"):
        train.main(["--run-key", STAGE1_RUN_KEY, "--dry-run"], repo_root=repo_root)


def test_write_run_info_logs_rerun_only_when_sha_or_splits_change(tmp_path):
    run_spec = train.resolve_run_spec(STAGE1_RUN_KEY, REPO_ROOT)
    splits_json = tmp_path / "splits.json"
    splits_json.write_text("{}")
    run_dir = tmp_path / "run"

    def write(git_sha):
        path = train.write_run_info(run_dir, run_spec, {"steps": 1}, splits_json, git_sha, "local", None)
        return json.loads(path.read_text())["rerun_log"]

    assert write("sha1") == []
    assert write("sha1") == []  # same SHA and splits: a resume
    assert [entry["previous_git_sha"] for entry in write("sha2")] == ["sha1"]
    splits_json.write_text('{"changed": 1}')
    assert len(write("sha2")) == 2


STAGE2_RUN_KEY = "snow/sim-adj/s1000"
SELECTED_STEP = 4000


def test_stage2_argv_carries_selected_stage1_adapter_dir(tmp_path):
    train_config = {"steps": 20000, "stage2_steps": 5000, "save_fraction": 0.1}
    paths = train.TrainPaths.under(tmp_path, "outputs/train")
    stage1_dir = paths.run_dir(STAGE1_RUN_KEY)
    (stage1_dir / f"checkpoint-{SELECTED_STEP}" / "adapter").mkdir(parents=True)
    (stage1_dir / "selected.json").write_text(json.dumps(
        {"val_clear": {"val_set": "val_clear", "checkpoint_step": SELECTED_STEP, "ADE": 1.0}}))
    stage2_spec = train.resolve_run_spec(STAGE2_RUN_KEY, REPO_ROOT)
    command = train.build_train_command(stage2_spec, train_config, paths)
    flag_position = command.index("--init-adapter-dir")
    assert command[flag_position + 1] == str(stage1_dir / f"checkpoint-{SELECTED_STEP}" / "adapter")
    stage1_spec = train.resolve_run_spec(STAGE1_RUN_KEY, REPO_ROOT)
    assert "--init-adapter-dir" not in train.build_train_command(stage1_spec, train_config, paths)
    # several selections on the init run: stage 2 must init from exactly one
    (stage1_dir / "selected.json").write_text(json.dumps({"a": {"checkpoint_step": 1}, "b": {"checkpoint_step": 2}}))
    with pytest.raises(ValueError, match="exactly one"):
        train.stage1_adapter_dir(stage2_spec, paths)


def test_stage2_uses_stage2_steps_and_refuses_null(tmp_path):
    paths = train.TrainPaths.under(tmp_path, "outputs/train")
    stage1_dir = paths.run_dir(STAGE1_RUN_KEY)
    (stage1_dir / f"checkpoint-{SELECTED_STEP}" / "adapter").mkdir(parents=True)
    (stage1_dir / "selected.json").write_text(json.dumps({"val_clear": {"checkpoint_step": SELECTED_STEP}}))
    stage2_spec = train.resolve_run_spec(STAGE2_RUN_KEY, REPO_ROOT)
    command = train.build_train_command(stage2_spec, {"steps": 20000, "stage2_steps": 5000, "save_fraction": 0.1}, paths)
    assert command[command.index("--steps") + 1] == "5000"
    assert command[command.index("--save-freq") + 1] == "500"
    for bad_config in ({"steps": 20000, "stage2_steps": None, "save_fraction": 0.1}, {"steps": 20000, "save_fraction": 0.1}):
        with pytest.raises(ValueError, match="stage2_steps is"):
            train.build_train_command(stage2_spec, bad_config, paths)


CHECKPOINT_DIR_NAME = "checkpoint-4000"
RUN_EPISODE_IDS = [0]  # the "train" list make_repo writes into splits.json


def make_resumable_run(tmp_path, monkeypatch, recorded_ids):
    """A fake repo whose stage-1 run dir already holds a checkpoint (and optionally an ids file); the train loop is stubbed."""
    repo_root = make_repo(tmp_path, "val")
    (repo_root / "data/processed/trainval/recordings.json").write_text(json.dumps({"run-a": [0, 1], "run-b": [2, 3]}))
    run_dir = repo_root / "outputs/train" / STAGE1_RUN_KEY
    (run_dir / CHECKPOINT_DIR_NAME).mkdir(parents=True)
    if recorded_ids is not None:
        (run_dir / train.TRAIN_EPISODE_IDS_FILE_NAME).write_text(json.dumps(recorded_ids))
    monkeypatch.setenv("GIT_SHA", "sha")
    monkeypatch.setattr(train, "_gpu_name", lambda: None)
    monkeypatch.setattr(train.subprocess, "run", lambda *_args, **_kwargs: types.SimpleNamespace(returncode=0))
    return repo_root, run_dir


def snapshot(directory):
    """{relative path: file bytes, or None for a directory} of everything under directory."""
    return {str(path.relative_to(directory)): path.read_bytes() if path.is_file() else None
            for path in directory.rglob("*")}


@pytest.mark.parametrize("recorded_ids", [None, [0, 5]], ids=["no_ids_file", "different_list"])
def test_main_refuses_to_resume_checkpoint_of_another_row_set(tmp_path, monkeypatch, recorded_ids):
    repo_root, run_dir = make_resumable_run(tmp_path, monkeypatch, recorded_ids)
    before = snapshot(run_dir)
    with pytest.raises(ValueError, match="move it aside"):
        train.main(["--run-key", STAGE1_RUN_KEY], repo_root=repo_root)
    assert snapshot(run_dir) == before


def test_main_resumes_checkpoint_with_the_same_episode_list(tmp_path, monkeypatch):
    repo_root, run_dir = make_resumable_run(tmp_path, monkeypatch, RUN_EPISODE_IDS)
    assert train.main(["--run-key", STAGE1_RUN_KEY], repo_root=repo_root) == 0
    assert json.loads((run_dir / train.TRAIN_EPISODE_IDS_FILE_NAME).read_text()) == RUN_EPISODE_IDS
