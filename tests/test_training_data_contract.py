"""End-to-end guard: what each model of configs/experiments.yaml should train on == what the training loader is fed.

The real chain runs on a tmp_path repo (expand_runs -> splits.build_all -> train.main -> train_loop.parse_arguments /
build_loader -> BoreasDataset -> sampler); only the subprocess call, git/gpu lookups and the recipe package are stubbed.
Expected rows come from the fixture, not from the code under test.
"""
import csv
import dataclasses
import json
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from boreas_cosmos_diffusion import alpamayo_adapter, run, runs, select_checkpoint, splits, train, train_loop, training_data_checks

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_NAMES = ("experiments.yaml", "train.yaml", "synthetic.yaml", "trajectory.yaml", "data_prep.yaml", "splits.yaml")
ORIGINAL, ADJUSTED = "original", "weather_adjusted"
MODE_CODE = {ORIGINAL: 1, ADJUSTED: 2}  # written into every label so a loaded tensor says which label version it is
MODE_CODE_SCALE = 10_000  # label value = mode code * scale + image number; small integers are exact in float32
FRAMES_PER_EPISODE = 2
DOSE_POOL_EPISODES = 20  # large enough that every dose step (5, 10, 25, 50, 100 %) adds episodes
EPISODES_PER_RECORDING = 3
FAKE_STEPS = 1000  # more than any fixture run's rows, so the sampler holds at least one full epoch
STAGE1_SELECTED_STEP = 100
NUM_HISTORY, NUM_FUTURE, NUM_INPUT_FRAMES = 20, 64, 5
IMAGE_SIZE = (8, 6)
EPISODE_COLUMNS = ("episode_index", "run_id", "weather", "segment", "source", "drive_role", "synth_weather", "trajectory_mode",
                   "alpha", "role", "chunk_index", "piece_index", "num_frames")


class Fixture:
    """Episodes, manifest rows and labels of a small trainval dir, plus the ids of each data group."""

    def __init__(self):
        self.episodes, self.manifest_rows, self.label_values = [], [], []
        self.clear_ids, self.dose_pool_ids = [], []
        self.synthetic_ids = {ORIGINAL: [], ADJUSTED: []}
        self.image_count = 0

    def add(self, run_id, drive_role, images, *, weather="clear", source="real", mode=ORIGINAL, role="train", chunk=0):
        """One episode showing `images` (numbers); returns its id."""
        episode_id = len(self.episodes)
        synthetic = source == "synthetic"
        self.episodes.append(dict(zip(EPISODE_COLUMNS, (
            episode_id, run_id, weather, "train_segment", source, drive_role, "snow" if synthetic else "", mode,
            "0.7" if mode == ADJUSTED else "", role,
            chunk, 0, len(images)))))
        folder = "synthetic/frames/p/c" if synthetic else f"frames/{run_id}"
        for image_number in images:
            self.manifest_rows.append({
                "run_id": run_id, "episode_index": episode_id, "timestamp_us": image_number,
                "frame_paths": [f"{folder}/{image_number}.jpg"] * NUM_INPUT_FRAMES,
                "frame_timestamps_us": [image_number] * NUM_INPUT_FRAMES, "label_row": len(self.label_values)})
            self.label_values.append(MODE_CODE[mode] * MODE_CODE_SCALE + image_number)
        return episode_id

    def new_images(self):
        """FRAMES_PER_EPISODE unused image numbers."""
        first = self.image_count + 1
        self.image_count += FRAMES_PER_EPISODE
        return list(range(first, first + FRAMES_PER_EPISODE))


def build_fixture() -> Fixture:
    """Several episodes per recording: clear, synthesis sources with both label versions, a real dose pool, val drives."""
    fixture = Fixture()
    for run_id in ("2021-04-08-12-44", "2021-05-06-13-19"):
        for chunk in range(EPISODES_PER_RECORDING):
            fixture.clear_ids.append(fixture.add(run_id, "clear_train", fixture.new_images(), chunk=chunk))
    for run_id, drive_role, role in (("2021-10-15-12-35", "snow_synth_source", "train"),
                                     ("2021-10-22-11-36", "snow_synth_source", "train"),
                                     ("2021-11-02-11-16", "clear_val", "val")):
        for chunk in range(EPISODES_PER_RECORDING):
            images = fixture.new_images()
            fixture.add(run_id, drive_role, images, role=role, chunk=chunk)  # the clear original
            for mode in (ORIGINAL, ADJUSTED):  # twins: same images, different labels
                twin_id = fixture.add(run_id, drive_role, images, weather="snow", source="synthetic", mode=mode,
                                      role=role, chunk=chunk)
                if drive_role == "snow_synth_source":
                    fixture.synthetic_ids[mode].append(twin_id)
    for chunk in range(DOSE_POOL_EPISODES):
        fixture.dose_pool_ids.append(fixture.add("2021-01-26-11-22", "snow_train", fixture.new_images(), weather="snow", chunk=chunk))
    for chunk in range(EPISODES_PER_RECORDING):
        fixture.add("2020-12-01-13-26", "snow_val", fixture.new_images(), weather="snow", role="val", chunk=chunk)
    return fixture


def write_repo(repo_root: Path, fixture: Fixture) -> Path:
    """configs/ (real, with a short step budget) and data/processed/trainval/ of the fixture."""
    (repo_root / "configs").mkdir(parents=True)
    for name in CONFIG_NAMES:
        (repo_root / "configs" / name).write_text((REPO_ROOT / "configs" / name).read_text())
    train_config = yaml.safe_load((repo_root / "configs/train.yaml").read_text())
    train_config.update(steps=FAKE_STEPS, stage2_steps=FAKE_STEPS, num_workers=0)
    (repo_root / "configs/train.yaml").write_text(yaml.safe_dump(train_config))
    trainval = repo_root / "data/processed/trainval"
    trainval.mkdir(parents=True)
    with open(trainval / "episodes.csv", "w", newline="") as episodes_file:
        writer = csv.DictWriter(episodes_file, fieldnames=EPISODE_COLUMNS)
        writer.writeheader()
        writer.writerows(fixture.episodes)
    (trainval / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in fixture.manifest_rows))
    values = np.asarray(fixture.label_values, dtype=np.float64)
    np.savez(trainval / "labels.npz", speed_mps=np.full(len(values), 10.0),  # a moving car
             ego_history_xyz=np.broadcast_to(-values[:, None, None], (len(values), NUM_HISTORY, 3)),
             ego_history_rot=np.broadcast_to(np.eye(3), (len(values), NUM_HISTORY, 3, 3)),
             waypoints_xyz=np.broadcast_to(values[:, None, None], (len(values), NUM_FUTURE, 3)),
             waypoints_rot=np.broadcast_to(np.eye(3), (len(values), NUM_FUTURE, 3, 3)))
    for frame_path in {path for row in fixture.manifest_rows for path in row["frame_paths"]}:
        (trainval / frame_path).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", IMAGE_SIZE).save(trainval / frame_path)
    run_ids = {row["run_id"] for row in fixture.manifest_rows}
    (trainval / "recordings.json").write_text(json.dumps({run_id: [0, 1] for run_id in run_ids}))
    return repo_root


def stub_recipe(monkeypatch, num_history_poses: int) -> None:
    """The recipe package (training environment only): parent dataset, collator, preprocess factory."""
    class StubDrivingDataset:
        def __init__(self, root, split_manifest, split, *, dataset, **recipe_kwargs):
            self.selected_recordings = json.loads(Path(split_manifest).read_text())[split]
            self.num_history_steps = num_history_poses
            self.camera_pixel_bounds = None
            self.preprocess = None

        def _finish(self):
            self.clip_ids = [sample[0]["name"] for sample in self._samples]

        def __len__(self):
            return len(self._samples)

    package = types.ModuleType("alpamayo2edge_sft")
    datasets_module = types.ModuleType("alpamayo2edge_sft.driving_datasets")
    datasets_module._DrivingDataset = StubDrivingDataset
    processor_module = types.ModuleType("alpamayo2edge_sft.processor")
    processor_module.Alpamayo2EdgeCollator = lambda *arguments, **keywords: list
    for module in (package, datasets_module, processor_module):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.delitem(alpamayo_adapter.__dict__, "BoreasDataset", raising=False)  # class is cached per parent


@pytest.fixture
def chain(tmp_path, monkeypatch):
    """splits.json from the real split builder and, per run of experiments.yaml, the argv train.main launches."""
    fixture = build_fixture()
    repo_root = write_repo(tmp_path, fixture)
    data_config = yaml.safe_load((repo_root / "configs/data_prep.yaml").read_text())
    train_config = yaml.safe_load((repo_root / "configs/train.yaml").read_text())
    experiments = runs.load_experiments_config(repo_root / "configs/experiments.yaml")
    run_specs = {run_spec.run_key: run_spec for run_spec in runs.expand_runs(experiments)}
    splits_config = yaml.safe_load((repo_root / "configs/splits.yaml").read_text())
    splits_by_run, _, skipped = splits.build_all(
        splits_config, experiments, splits.read_episodes(repo_root / "data/processed/trainval/episodes.csv"))
    assert skipped == [] and set(splits_by_run) == set(run_specs)  # no model may go uncovered
    (repo_root / "outputs").mkdir()
    (repo_root / "outputs/splits.json").write_text(json.dumps(splits_by_run))

    launched = []
    monkeypatch.setattr(train.subprocess, "run", lambda command, **keywords: launched.append(command) or SimpleNamespace(returncode=0))
    monkeypatch.setattr(train, "_git_sha", lambda: "sha")
    monkeypatch.setattr(train, "_gpu_name", lambda: None)
    paths = train.TrainPaths.under(repo_root, train_config["output_root"])
    argv_by_run = {}
    for run_key, run_spec in run_specs.items():  # experiments.yaml order: an init run precedes its dependants
        if run_spec.init_from != runs.BASE_INIT:
            init_dir = paths.run_dir(run_spec.init_from)
            (init_dir / f"checkpoint-{STAGE1_SELECTED_STEP}/adapter").mkdir(parents=True, exist_ok=True)
            (init_dir / "selected.json").write_text(json.dumps({"val_clear": {"checkpoint_step": STAGE1_SELECTED_STEP}}))
        assert train.main(["--run-key", run_key], repo_root=repo_root) == 0
        argv_by_run[run_key] = launched[-1][3:]  # drop `python -m <module>`
    stub_recipe(monkeypatch, data_config["preprocess"]["num_history_poses"])
    yield SimpleNamespace(fixture=fixture, repo_root=repo_root, paths=paths, run_specs=run_specs, argv_by_run=argv_by_run,
                          train_config=train_config, data_config=data_config)
    alpamayo_adapter.__dict__.pop("BoreasDataset", None)


def loader_for(chain, run_key, build=None):
    """The loader of one run, from the argv train.main produced."""
    arguments = train_loop.parse_arguments(chain.argv_by_run[run_key])
    build = build or train_loop.build_loader
    return build(arguments, chain.train_config, chain.data_config, SimpleNamespace(config=None), 0)


def test_every_model_trains_on_exactly_its_own_rows(chain, capsys):
    """For every run: one epoch draws exactly its own episodes' rows, with its own labels; TRAIN_ROWS says so."""
    fixture = chain.fixture
    mode_by_episode = {episode["episode_index"]: episode["trajectory_mode"] for episode in fixture.episodes}
    records_by_run, futures_by_run = {}, {}
    for run_key, run_spec in chain.run_specs.items():
        loader = loader_for(chain, run_key)
        epoch = list(loader.sampler)[:len(loader.dataset)]
        drawn = [loader.dataset._samples[row_index][1] for row_index in epoch]
        records_by_run[run_key] = drawn
        drawn_ids = {record.episode_index for record in drawn}

        expected_ids = set()
        if "clear" in run_spec.sources:
            expected_ids |= set(fixture.clear_ids)
        if "synthetic_adverse" in run_spec.sources:
            expected_ids |= set(fixture.synthetic_ids[run_spec.trajectory_mode])
        if runs.DOSE_SOURCE in run_spec.sources:
            dose_ids = drawn_ids & set(fixture.dose_pool_ids)
            expected_count = math.ceil(run_spec.real_dose_percent / splits.PERCENT * len(fixture.dose_pool_ids))
            assert len(dose_ids) == expected_count, run_key
            expected_ids |= dose_ids
        assert sorted((record.episode_index, record.timestamp_us) for record in drawn) == sorted(
            (row["episode_index"], row["timestamp_us"]) for row in fixture.manifest_rows if row["episode_index"] in expected_ids), run_key
        assert f"TRAIN_ROWS: {len(drawn)} TRAIN_EPISODES: {len(expected_ids)}" in capsys.readouterr().out

        loader.dataset.preprocess = None  # the recipe tokeniser is available only in the training environment
        for row_index in epoch:
            record = loader.dataset._samples[row_index][1]
            item = loader.dataset[row_index]
            own_value = MODE_CODE[mode_by_episode[record.episode_index]] * MODE_CODE_SCALE + record.timestamp_us
            if "synthetic_adverse" in run_spec.sources and record.episode_index not in fixture.dose_pool_ids:
                own_value = MODE_CODE[run_spec.trajectory_mode] * MODE_CODE_SCALE + record.timestamp_us
            assert torch.all(item["ego_future_xyz"] == own_value) and torch.all(item["ego_history_xyz"] == -own_value), run_key
            futures_by_run.setdefault(run_key, {})[record.timestamp_us] = item["ego_future_xyz"]

    assert training_data_checks.check_arm_relations(records_by_run, chain.run_specs, splits.read_episodes(chain.paths.episodes_csv)) == []
    # the same image carries different labels in the two label-version arms
    twins = [run_key for run_key, run_spec in chain.run_specs.items()
             if run_spec.sources == ("synthetic_adverse",)]
    first, second = (futures_by_run[run_key] for run_key in twins)
    assert set(first) == set(second)
    assert all(not torch.equal(first[image], second[image]) for image in first)


def test_job_start_records_the_rows_and_selection_accepts_them(chain):
    """build_checked_loader writes counts + a distinct row-set hash into run_info.json for every run."""
    hashes = set()
    for run_key in chain.run_specs:
        loader = loader_for(chain, run_key, train_loop.build_checked_loader)
        run_info = json.loads((chain.paths.run_dir(run_key) / train.RUN_INFO_FILE_NAME).read_text())
        assert run_info["rows"] == len(loader.dataset) == sum(run_info["rows_by_source"].values())
        assert sum(run_info["rows_by_trajectory_mode"].values()) == run_info["rows"]
        assert run_info["episodes"] == len(json.loads((chain.paths.run_dir(run_key) / train.TRAIN_EPISODE_IDS_FILE_NAME).read_text()))
        assert run_info["run_key"] == run_key  # the launcher's fields are kept
        hashes.add(run_info["train_row_set_sha256"])
    assert len(hashes) == len(chain.run_specs)
    for run_key in chain.run_specs:
        select_checkpoint.require_unique_training_rows(chain.run_specs[run_key], chain.paths.output_root,
                                                       chain.run_specs.values())


def test_resume_needs_the_row_hash_of_the_first_launch(chain):
    """Resume: unchanged rows pass, changed or unrecorded rows exit; a restart without a checkpoint rewrites the hash."""
    run_key = next(run_key for run_key, run_spec in chain.run_specs.items() if run_spec.init_from == runs.BASE_INIT)
    arguments = train_loop.parse_arguments(chain.argv_by_run[run_key])
    resume_position = chain.train_config["batch_size"]

    def launch(start_position):
        train_loop.build_checked_loader(arguments, chain.train_config, chain.data_config, SimpleNamespace(config=None), start_position)

    launch(0)
    launch(resume_position)
    manifest = arguments.dataset_dir / train.MANIFEST_FILE_NAME
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    changed = next(row for row in rows if row["episode_index"] == chain.fixture.clear_ids[0])
    changed["label_row"] = rows[-1]["label_row"]  # same episodes and counts, other rows
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    run_info_path = arguments.output_dir / train.RUN_INFO_FILE_NAME
    run_info = json.loads(run_info_path.read_text())
    del run_info[train_loop.ROW_HASH_KEY]  # every launch of train.main rewrites run_info.json without it
    run_info_path.write_text(json.dumps(run_info))
    with pytest.raises(SystemExit, match="resum"):
        launch(resume_position)
    assert train_loop.ROW_HASH_KEY not in json.loads(run_info_path.read_text())
    launch(0)  # killed before the first checkpoint: starts cleanly on the new rows
    launch(resume_position)
    (arguments.output_dir / train_loop.TRAIN_ROW_HASH_FILE_NAME).unlink()
    with pytest.raises(SystemExit, match="resum"):
        launch(resume_position)


def test_main_exits_before_step_one_when_rows_differ_from_the_episode_table(chain, monkeypatch, capsys):
    """train_loop.main runs the job-start check: a wrong num_frames stops it before any training step."""
    episodes_csv = chain.paths.episodes_csv
    with open(episodes_csv, newline="") as episodes_file:
        rows = list(csv.DictReader(episodes_file))
    rows[chain.fixture.clear_ids[0]]["num_frames"] = FRAMES_PER_EPISODE + 1
    with open(episodes_csv, "w", newline="") as episodes_file:
        writer = csv.DictWriter(episodes_file, fieldnames=EPISODE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    run_key = next(run_key for run_key, run_spec in chain.run_specs.items() if run_spec.init_from == runs.BASE_INIT)
    model = torch.nn.Linear(1, 1)
    model.config = None
    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = lambda *arguments, **keywords: "snapshot"
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(sys, "argv", ["train_loop", *chain.argv_by_run[run_key]])
    monkeypatch.setattr(train_loop, "CONFIG_DIR", chain.repo_root / "configs")
    monkeypatch.setattr(train_loop.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(train_loop, "load_model", lambda snapshot_dir, device: model)
    monkeypatch.setattr("boreas_cosmos_diffusion.lora.attach_lora", lambda *arguments: [])
    monkeypatch.setattr(train_loop.torch.optim, "AdamW", lambda *arguments, **keywords: None)
    monkeypatch.setattr(train_loop.torch, "manual_seed", lambda seed: None)  # main seeds torch globally
    monkeypatch.setattr(train_loop, "find_latest_checkpoint", lambda output_dir: None)  # the chain's checkpoint is a bare dir
    monkeypatch.setattr(train_loop.torch.utils.data.DataLoader, "__iter__",
                        lambda loader: pytest.fail("training started on unchecked rows"))
    with pytest.raises(SystemExit, match="differ"):
        train_loop.main()
    assert "STEP " not in capsys.readouterr().out
    run_info = json.loads((chain.paths.run_dir(run_key) / train.RUN_INFO_FILE_NAME).read_text())
    assert "train_row_set_sha256" not in run_info


def record(episode_index, image_number, label_row):
    """A loaded row as the checks see it."""
    return SimpleNamespace(episode_index=episode_index, timestamp_us=image_number, label_row=label_row,
                           frame_paths=(f"{image_number}.jpg",), frame_timestamps_us=(image_number,))


def test_row_set_hash_ignores_order_and_sees_a_changed_label_row():
    rows = [record(0, 1, 0), record(0, 2, 1)]
    assert training_data_checks.row_set_sha256(rows) == training_data_checks.row_set_sha256(rows[::-1])
    assert training_data_checks.row_set_sha256(rows) != training_data_checks.row_set_sha256([record(0, 1, 0), record(0, 2, 9)])


def test_check_loaded_rows_reports_wrong_episodes_and_counts():
    episodes = {0: {"num_frames": "2"}, 1: {"num_frames": "1"}}
    good = [record(0, 1, 0), record(0, 2, 1)]
    assert training_data_checks.check_loaded_rows(good, [0], episodes) == []
    for bad_records, expected_ids in (([*good, record(1, 3, 2)], [0]), (good, [0, 1]), (good[:1], [0]),
                                      ([good[0], good[0]], [0])):
        assert training_data_checks.check_loaded_rows(bad_records, expected_ids, episodes)


def test_arm_relations_report_every_broken_relation():
    """sim / sim-adj share labels or differ in images; a dose that is not a superset; two runs with one row set."""
    experiments = runs.load_experiments_config(REPO_ROOT / "configs/experiments.yaml")
    run_specs = {run_spec.run_key: run_spec for run_spec in runs.expand_runs(experiments)}
    sim, adjusted, five, ten = (f"snow/{name}/s1000" for name in ("sim", "sim-adj", "sim-adj-real5", "sim-adj-real10"))
    episodes = {episode_id: {"source": source, "trajectory_mode": mode, "weather": "snow"} for episode_id, source, mode in (
        (0, "synthetic", ORIGINAL), (1, "synthetic", ADJUSTED), (2, "real", ORIGINAL), (3, "real", ORIGINAL))}
    good = {sim: [record(0, 1, 0)], adjusted: [record(1, 1, 1)], five: [record(1, 1, 1), record(2, 2, 2)],
            ten: [record(1, 1, 1), record(2, 2, 2), record(3, 3, 3)]}

    def failures(**changes):
        return " | ".join(training_data_checks.check_arm_relations(
            good | {{"sim": sim, "five": five, "ten": ten}[name]: rows for name, rows in changes.items()}, run_specs, episodes))

    assert failures() == ""
    assert "label row" in failures(sim=[record(0, 1, 1)])
    assert "images" in failures(sim=[record(0, 7, 0)])
    assert "label version" in failures(sim=[record(1, 1, 0)])
    assert "strictly" in failures(ten=[record(1, 1, 1), record(3, 3, 3)])
    assert "strictly" in failures(ten=good[five])
    assert "same row set" in failures(ten=good[five])
    assert "not real" in failures(five=[record(1, 1, 1), record(0, 1, 0)])
    other_seed = run_specs | {ten: dataclasses.replace(run_specs[ten], seed=run_specs[ten].seed + 1)}
    assert "same row set" not in " | ".join(training_data_checks.check_arm_relations(good | {ten: good[five]}, other_seed, episodes))


def test_run_refuses_to_train_when_the_loader_picks_rows_by_recording_only(chain, monkeypatch, capsys):
    """The old loader bug (episode list ignored) stops `run` before any train command; the right loader passes."""
    monkeypatch.setattr(run, "REPO_ROOT", chain.repo_root)
    monkeypatch.setattr(run, "EXPERIMENTS_CONFIG_PATH", chain.repo_root / "configs/experiments.yaml")
    started = []
    runner = lambda argv: started.append(argv) or 0
    assert run.main(["--runs", "*", "--stages", "train"], runner=runner) == 0
    assert run.main(["--runs", "snow/sim-adj*", "--stages", "train"], runner=runner) == 0  # no original-pace twin selected
    started.clear()
    monkeypatch.setattr(alpamayo_adapter, "select_training_records",
                        lambda records, recording_ids, episode_ids: [row for row in records if row.run_id in recording_ids])
    assert run.main(["--runs", "*"], runner=runner) == 1
    assert started == []
    assert "train on the same row set" in capsys.readouterr().err
    # One selected arm is still compared with all stage-2 arms.
    assert run.main(["--runs", "snow/sim-adj-real5*"], runner=runner) == 1
    assert started == []
    assert "snow/sim-adj-real10/s1000" in capsys.readouterr().err
