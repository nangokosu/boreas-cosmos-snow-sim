"""Acceptance tests for eval.py: the test lock and one metrics row per model x segment x test recording."""
import csv
import json
import shutil

import numpy as np
import pytest
import yaml

from boreas_cosmos_diffusion import eval as eval_module
from boreas_cosmos_diffusion.runs import RunSpec

NUM_WAYPOINTS = 64
HELDOUT_ONLY_RECORDING = "2021-01-26-11-22"
SNOW_DRIVE, CLEAR_DRIVE = "2021-02-02-14-07", "2021-09-02-11-42"
# (segment, recording, episode ids): the recording split by segment appears on the held-out segment only.
TEST_LAYOUT = {"test_train_segment": {"2021-02-02-14-07": [0]},
               "test_heldout_segment": {"2021-02-02-14-07": [1], HELDOUT_ONLY_RECORDING: [2]}}
SPEED_MPS = 2.0
FORWARD_OFFSET_M = 1.0
PRIMARY_HZ, PRIMARY_STEPS = 5.0, 10  # configs/data_prep.yaml target_hz; 2 s primary horizon


def set_test_drives(config_dir, test_drives):
    """Replace test_drives in a copied eval.yaml."""
    path = config_dir / "eval.yaml"
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), "test_drives": test_drives}))


def make_run_spec():
    return RunSpec(run_key="snow/x/s1", setting="snow", weathers=("snow",), sources=("clear",), val_sets=("val_a",),
                   selections=("sel_a",), trajectory_mode="original", seed=1, train_set_key="k", init_from="base")


@pytest.fixture
def test_root(tmp_path):
    """Fake test dir: one manifest row per episode (ids 0..2), labels with constant speed; real data never touched."""
    root = tmp_path / "test"
    root.mkdir()
    rows = [{"run_id": "r", "episode_index": index, "timestamp_us": index, "frame_paths": [], "frame_timestamps_us": [],
             "label_row": index} for index in range(3)]
    (root / "manifest.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    np.savez(root / "labels.npz", ego_history_xyz=np.zeros((3, 20, 3)), ego_history_rot=np.zeros((3, 20, 3, 3)),
             waypoints_xyz=np.zeros((3, NUM_WAYPOINTS, 3)), waypoints_rot=np.zeros((3, NUM_WAYPOINTS, 3, 3)),
             speed_mps=np.full(3, SPEED_MPS))
    return root


@pytest.fixture
def episodes_csv(tmp_path):
    path = tmp_path / "episodes.csv"
    with open(path, "w", newline="") as episodes_file:
        writer = csv.DictWriter(episodes_file, fieldnames=["episode_index", "run_id", "weather", "tags"])
        writer.writeheader()
        for episode_index, (run_id, tags) in enumerate([("2021-02-02-14-07", "Snow;Loop")] * 2 + [(HELDOUT_ONLY_RECORDING, "Snowing")]):
            writer.writerow({"episode_index": episode_index, "run_id": run_id, "weather": "snow", "tags": tags})
    return path


def fake_predict(checkpoint_dir, dataset_dir, sample_ids, eval_seed, **kwargs):
    prediction = np.zeros((len(sample_ids), NUM_WAYPOINTS, 3), dtype=np.float32)
    prediction[:, :, 0] = FORWARD_OFFSET_M
    return prediction


def test_rows_per_model_are_segments_times_recordings(tmp_path, test_root, episodes_csv):
    run_dir = tmp_path / "run"
    (run_dir / "checkpoint-5" / "adapter").mkdir(parents=True)
    (run_dir / "checkpoint-5" / "adapter" / "adapter.safetensors").write_bytes(b"weights")
    selected = {"sel_a": {"val_set": "val_a", "checkpoint_step": 5, "ADE": 1.0}}
    rows, frames = eval_module.evaluate_run(make_run_spec(), run_dir, selected, TEST_LAYOUT, test_root, episodes_csv, 0,
                                            predict_fn=fake_predict)
    assert len(rows) == 3  # 1 selection x (1 train-segment + 2 held-out-segment recording cells)
    assert [(row["test_segment"], row["test_run"]) for row in rows] == [
        ("test_train_segment", "2021-02-02-14-07"), ("test_heldout_segment", "2021-02-02-14-07"),
        ("test_heldout_segment", HELDOUT_ONLY_RECORDING)]
    assert list(rows[0]) == list(eval_module.METRICS_COLUMNS)
    assert rows[2]["tags"] == "Snowing" and rows[0]["num_frames"] == 1 and rows[0]["num_episodes"] == 1
    assert rows[0]["ADE_longitudinal"] == pytest.approx(FORWARD_OFFSET_M) and rows[0]["ADE_lateral"] == pytest.approx(0.0)
    frame_file = frames[make_run_spec().run_key.replace("/", "_") + "__sel_a"]  # derived_metrics.py file-name contract
    assert sorted(frame_file["episode_index"]) == [0, 1, 2] and frame_file["error_l2"].shape == (3,)


def test_constant_velocity_rows_use_label_speed(test_root, episodes_csv):
    rows, frames = eval_module.constant_velocity_rows(TEST_LAYOUT, test_root, episodes_csv)
    assert len(rows) == 3 and {row["model"] for row in rows} == {"constant_velocity"}
    # all-zero targets: forward error at step k is SPEED * k / hz; lateral stays 0
    # primary steps sit at k / PRIMARY_HZ s, k = 1..10: forward error = SPEED * mean(k) / PRIMARY_HZ
    expected_forward = SPEED_MPS * np.mean(np.arange(1, PRIMARY_STEPS + 1)) / PRIMARY_HZ
    assert rows[0]["ADE_lateral"] == pytest.approx(0.0) and rows[0]["ADE_longitudinal"] == pytest.approx(expected_forward)
    assert "constant_velocity" in frames


def test_refuses_run_without_selection_and_logged_rerun(tmp_path):
    runs_dir = tmp_path / "outputs/train"
    run_spec = make_run_spec()
    with pytest.raises(ValueError, match="no selection"):
        eval_module.require_selected([run_spec], runs_dir)
    (runs_dir / run_spec.run_key).mkdir(parents=True)
    (runs_dir / run_spec.run_key / "selected.json").write_text(json.dumps({"sel_a": {}}))
    eval_module.require_selected([run_spec], runs_dir)
    metrics_csv = tmp_path / "metrics.csv"
    eval_module.write_metrics([{**dict.fromkeys(eval_module.METRICS_COLUMNS, ""), "run_key": run_spec.run_key,
                                "selection": "s", "test_segment": "a", "test_run": "b", "model": "policy"}], metrics_csv)
    with pytest.raises(ValueError, match="already in"):
        eval_module.require_new_runs([run_spec], metrics_csv, rerun=False)
    eval_module.require_new_runs([run_spec], metrics_csv, rerun=True)


def test_rerun_log_only_for_previously_evaluated_runs(tmp_path):
    run_spec = make_run_spec()
    run_info_path = tmp_path / run_spec.run_key / "run_info.json"
    run_info_path.parent.mkdir(parents=True)
    run_info_path.write_text(json.dumps({"rerun_log": []}))
    eval_module.log_reruns([run_spec], tmp_path, set(), "sha")
    assert json.loads(run_info_path.read_text())["rerun_log"] == []
    eval_module.log_reruns([run_spec], tmp_path, {run_spec.run_key}, "sha")
    assert json.loads(run_info_path.read_text())["rerun_log"][0]["eval_rerun_git_sha"] == "sha"


def test_refuses_an_adapter_already_evaluated_under_another_run_key(tmp_path):
    """A later, narrower --runs call must not re-enter an evaluated model under a second name."""
    run_spec = make_run_spec()
    paths = eval_module.train.TrainPaths.under(tmp_path, "outputs/train")
    checkpoint_dir = paths.run_dir(run_spec.run_key) / "checkpoint-5"
    (checkpoint_dir / "adapter").mkdir(parents=True)
    (checkpoint_dir / "adapter" / "adapter.safetensors").write_bytes(b"weights")
    (paths.run_dir(run_spec.run_key) / "selected.json").write_text(json.dumps({"sel_a": {"checkpoint_step": 5}}))
    metrics_csv = tmp_path / "metrics.csv"
    eval_module.write_metrics([{**dict.fromkeys(eval_module.METRICS_COLUMNS, ""), "run_key": "snow/other/s1",
                                "selection": "s", "test_segment": "a", "test_run": "b", "model": "policy",
                                "adapter_sha256": eval_module.adapter_sha256(checkpoint_dir)}], metrics_csv)
    with pytest.raises(ValueError, match="same adapter"):
        eval_module.require_distinct_adapters([run_spec], paths, metrics_csv)


def test_main_reads_weather_from_the_test_sets_own_episodes(tmp_path, test_root, episodes_csv):
    """The training table and the test set's table share ids; only the test set's own weather may reach metrics.csv."""
    run_key = "shared/stage1/s1000"
    shutil.copytree(eval_module.REPO_ROOT / "configs", tmp_path / "configs")
    set_test_drives(tmp_path / "configs", {SNOW_DRIVE: {"closed_loop": True}, HELDOUT_ONLY_RECORDING: {"closed_loop": False}})
    processed_root = tmp_path / "data/processed"
    processed_root.mkdir(parents=True)
    test_root.rename(processed_root / "test")
    (processed_root / "test" / "episodes.csv").write_text(episodes_csv.read_text())
    (processed_root / "episodes.csv").write_text(episodes_csv.read_text().replace(",snow,", ",clear,"))
    run_dir = tmp_path / "outputs/train" / run_key
    (run_dir / "checkpoint-5" / "adapter").mkdir(parents=True)
    (run_dir / "checkpoint-5" / "adapter" / "adapter.safetensors").write_bytes(b"weights")
    (run_dir / "selected.json").write_text(json.dumps({"val_clear": {"checkpoint_step": 5}}))
    (tmp_path / "outputs/test_sets.json").write_text(json.dumps(TEST_LAYOUT))
    assert eval_module.main(["--runs", run_key], repo_root=tmp_path, predict_fn=fake_predict) == 0
    metrics_path = tmp_path / eval_module.metrics.load_eval_config(tmp_path / "configs/eval.yaml")["metrics_csv"]
    with open(metrics_path, newline="") as metrics_file:
        assert {row["test_weather"] for row in csv.DictReader(metrics_file)} == {"snow"}


def test_only_the_listed_test_models_are_evaluated_and_a_missing_listed_pick_is_refused(tmp_path, test_root, episodes_csv):
    shutil.copytree(eval_module.REPO_ROOT / "configs", tmp_path / "configs")
    set_test_drives(tmp_path / "configs", {SNOW_DRIVE: {"closed_loop": True}, HELDOUT_ONLY_RECORDING: {"closed_loop": False}})
    processed_root = tmp_path / "data/processed"
    processed_root.mkdir(parents=True)
    test_root.rename(processed_root / "test")
    (processed_root / "test" / "episodes.csv").write_text(episodes_csv.read_text())
    picks = {"shared/stage1/s1000": ("val_clear",), "snow/sim-adj/s1000": ("val_sim", "val_real"),
             "snow/sim-adj-real10/s1000": ("val_real",)}  # sim and real5 have no selection at all
    for step, (run_key, selections) in enumerate(picks.items()):
        run_dir = tmp_path / "outputs/train" / run_key
        adapter = run_dir / f"checkpoint-{step}" / "adapter"
        adapter.mkdir(parents=True)
        (adapter / "adapter.safetensors").write_bytes(run_key.encode())
        (run_dir / "selected.json").write_text(json.dumps({name: {"checkpoint_step": step} for name in selections}))
    (tmp_path / "outputs/test_sets.json").write_text(json.dumps(TEST_LAYOUT))

    def predict(checkpoint_dir, dataset_dir, sample_ids, eval_seed, **kwargs):  # one distinct plan per checkpoint
        prediction = fake_predict(checkpoint_dir, dataset_dir, sample_ids, eval_seed)
        prediction[:, :, 1] = int(checkpoint_dir.name.split("-")[1])
        return prediction

    assert eval_module.main(["--runs", "*"], repo_root=tmp_path, predict_fn=predict) == 0
    with open(tmp_path / "outputs/metrics.csv", newline="") as metrics_file:
        rows = [row for row in csv.DictReader(metrics_file) if row["model"] == "policy"]
    assert {(row["run_key"], row["selection"]) for row in rows} == {
        ("shared/stage1/s1000", "val_clear"), ("snow/sim-adj/s1000", "val_sim"),
        ("snow/sim-adj-real10/s1000", "val_real")}

    (tmp_path / "outputs/train/snow/sim-adj/s1000/selected.json").write_text(json.dumps({"val_real": {"checkpoint_step": 1}}))
    (tmp_path / "outputs/test_sets.json").unlink()  # reading test data first would raise something else
    with pytest.raises(ValueError, match="lacks the selection val_sim"):
        eval_module.main(["--runs", "*", "--rerun"], repo_root=tmp_path, predict_fn=predict)


def test_each_model_is_tested_only_on_its_listed_drives(tmp_path, test_root, episodes_csv):
    shutil.copytree(eval_module.REPO_ROOT / "configs", tmp_path / "configs")
    stage1 = ["shared/stage1/s1000", "val_clear"]
    set_test_drives(tmp_path / "configs", {CLEAR_DRIVE: {"models": [stage1], "closed_loop": False},
                                           SNOW_DRIVE: {"closed_loop": True}})
    processed_root = tmp_path / "data/processed"
    processed_root.mkdir(parents=True)
    test_root.rename(processed_root / "test")
    (processed_root / "test" / "episodes.csv").write_text(episodes_csv.read_text())
    models = [tuple(stage1), ("snow/sim-adj/s1000", "val_sim"), ("snow/sim-adj-real10/s1000", "val_real")]
    for step, (run_key, selection) in enumerate(models):
        adapter = tmp_path / "outputs/train" / run_key / f"checkpoint-{step}" / "adapter"
        adapter.mkdir(parents=True)
        (adapter / "adapter.safetensors").write_bytes(run_key.encode())
        (adapter.parents[1] / "selected.json").write_text(json.dumps({selection: {"checkpoint_step": step}}))
    # episode 0 snow drive, 1 clear drive, 2 a drive that is not listed
    (tmp_path / "outputs/test_sets.json").write_text(json.dumps(
        {"test_train_segment": {SNOW_DRIVE: [0], CLEAR_DRIVE: [1]},
         "test_heldout_segment": {HELDOUT_ONLY_RECORDING: [2]}}))

    def predict(checkpoint_dir, dataset_dir, sample_ids, eval_seed, **kwargs):  # one distinct plan per checkpoint
        prediction = fake_predict(checkpoint_dir, dataset_dir, sample_ids, eval_seed)
        prediction[:, :, 1] = int(checkpoint_dir.name.split("-")[1])
        return prediction

    assert eval_module.main(["--runs", "*"], repo_root=tmp_path, predict_fn=predict) == 0
    with open(tmp_path / "outputs/metrics.csv", newline="") as metrics_file:
        rows = [(row["run_key"], row["test_run"]) for row in csv.DictReader(metrics_file)]
    assert sorted(rows) == sorted([
        ("shared/stage1/s1000", CLEAR_DRIVE), ("shared/stage1/s1000", SNOW_DRIVE),
        ("snow/sim-adj/s1000", SNOW_DRIVE), ("snow/sim-adj-real10/s1000", SNOW_DRIVE),
        ("constant_velocity", CLEAR_DRIVE), ("constant_velocity", SNOW_DRIVE)])
