"""Acceptance tests for data_prep --stage labels (v4) on fake straight-line drives (10 Hz, 10 m/s, 1 m per sample)."""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from helpers.fake_boreas import write_fake_boreas_sequence  # noqa: E402

from boreas_cosmos_diffusion.segments import LABEL_HELDOUT, LABEL_TRAIN  # noqa: E402
from boreas_cosmos_diffusion.data_prep import (EPISODE_COLUMNS, FRAME_LIST_DIR, LABEL_ARRAYS, build_labels,
                                                  inside_native_span, read_segment_buffer_m, resolve_recording_segments)  # noqa: E402

SOURCE_PERIOD_US = 100_000
SPEED_MPS = 10.0
NUM_SOURCE_FRAMES = 4000  # 400 s -> a 4000 m straight line
HELDOUT_SEGMENT_ARC_M, SEGMENT_BUFFER_M = [2000.0, 4000.0], 100.0
CHUNK_SECONDS = 30.0  # Train segment (0-1900 m at 10 m/s = 190 s) gives 6 full chunks + 1 partial per drive
TARGET_HZ = 5.0
NUM_FUTURE_WAYPOINTS = 64
NUM_HISTORY_POSES = 20
TRAJECTORY_STEP_S = 0.1
INPUT_FRAME_OFFSETS_S = [-2.0, -1.0, -0.5, -0.1, 0.0]
PAST_S, FUTURE_S = 2.0, 6.4  # input window and label horizon the pieces must contain
NUM_PAST_FRAMES = 10  # PAST_S * TARGET_HZ
NUM_FUTURE_FRAMES = 32  # FUTURE_S * TARGET_HZ
MAX_GAP_PERIODS = 1.5
DROPOUT_DRIVE = "2021-01-26-11-22"
# 2 s of missing source frames: one mid-chunk (74-76 s, chunk 2 spans 60-90 s) and one starting right at a chunk
# boundary (120-122 s: the last frame before is at 119.9 s, 100 ms off grid point 120.0 s; regression for grid-slot chunks).
DROPOUT_SOURCE_SLICES = (slice(740, 760), slice(1200, 1220))
# Role-keyed recordings as in configs/splits.yaml; DROPOUT_DRIVE is snow_train (train segment) and test (held-out segment only).
CLEAR_TRAIN_ID, CLEAR_VAL_ID, SNOW_VAL_ID = "2021-04-08-12-44", "2021-11-02-11-16", "2020-12-01-13-26"
TEST_CLEAR_ID, TEST_SNOW_ID = "2021-09-02-11-42", "2021-02-02-14-07"
DRIVES = {"clear_train": [CLEAR_TRAIN_ID], "clear_val": [CLEAR_VAL_ID], "snow_train": [DROPOUT_DRIVE], "snow_val": [SNOW_VAL_ID],
          "test": [TEST_CLEAR_ID, TEST_SNOW_ID, DROPOUT_DRIVE]}
SEGMENTS = {DROPOUT_DRIVE: {"snow_train": [LABEL_TRAIN], "test": [LABEL_HELDOUT]}, TEST_CLEAR_ID: {"test": [LABEL_HELDOUT, LABEL_TRAIN]},
            TEST_SNOW_ID: {"test": [LABEL_HELDOUT, LABEL_TRAIN]}}
WEATHER_OF = {CLEAR_TRAIN_ID: "clear", CLEAR_VAL_ID: "clear", SNOW_VAL_ID: "snow", DROPOUT_DRIVE: "snow", TEST_CLEAR_ID: "clear",
              TEST_SNOW_ID: "snow"}
TRAIN_ROLE_IDS = {CLEAR_TRAIN_ID, DROPOUT_DRIVE}
PROCESSED_DIRS = []  # filled by the fixture: the directory of the main run
# The held-out segment is kept whole; the train segment ends SEGMENT_BUFFER_M before A starts. The straight line reaches only arc 0-4000 of the 8000 m
# reference loop (the closing segment counts), so the far side of the held-out segment creates no train-segment frames here.
EFFECTIVE_TRAIN_ARC_M = [0.0, HELDOUT_SEGMENT_ARC_M[0] - SEGMENT_BUFFER_M]
EFFECTIVE_HELDOUT_ARC_M = HELDOUT_SEGMENT_ARC_M
BASE_TIMESTAMP_US = 1_600_000_000_000_000


@pytest.fixture()
def labels_output(tmp_path):
    """Write 6 fake drives + weather csv, run build_labels; return (episode rows, label arrays, rerun(seed, reverse)).
    The processed dir is exposed as labels_output's fourth item via the module-level PROCESSED_DIRS list.

    rerun(subset_seed, reverse_train_order) re-runs build_labels into a fresh dir and returns its episode rows."""
    boreas_root = tmp_path / "boreas"
    timestamps_us = 1_600_000_000_000_000 + SOURCE_PERIOD_US * np.arange(NUM_SOURCE_FRAMES, dtype=np.int64)
    arc_m = SPEED_MPS * (timestamps_us - timestamps_us[0]) / 1e6
    positions = np.stack([arc_m, np.zeros_like(arc_m), np.zeros_like(arc_m)], axis=1)
    velocities = np.tile([SPEED_MPS, 0.0, 0.0], (NUM_SOURCE_FRAMES, 1))
    weather_lines = ["dataset,sequence,segment,tags,tag_source,weather"]
    for drive_id, weather in WEATHER_OF.items():
        keep = np.ones(NUM_SOURCE_FRAMES, dtype=bool)
        if drive_id == DROPOUT_DRIVE:
            for dropout_slice in DROPOUT_SOURCE_SLICES:
                keep[dropout_slice] = False
        write_fake_boreas_sequence(boreas_root, f"boreas-{drive_id}", timestamps_us[keep], positions[keep], velocities[keep])
        weather_lines.append(f"Boreas,{drive_id},Glen Shields,Tag1;Tag2,website,{weather}")
    weather_csv = tmp_path / "weather.csv"
    weather_csv.write_text("\n".join(weather_lines) + "\n")
    def run(processed_root, roles=None, recordings=None):
        """Run build_labels on the fake drives; return (episode rows, label arrays)."""
        build_labels(
            boreas_root=boreas_root, processed_root=processed_root, weather_csv=weather_csv,
            drives=DRIVES, segments=SEGMENTS, roles=roles, recordings=recordings, chunk_seconds=CHUNK_SECONDS, target_hz=TARGET_HZ,
            num_future_waypoints=NUM_FUTURE_WAYPOINTS, num_history_poses=NUM_HISTORY_POSES,
            trajectory_step_s=TRAJECTORY_STEP_S, input_frame_offsets_s=INPUT_FRAME_OFFSETS_S,
            max_gap_periods=MAX_GAP_PERIODS,
            segments_config=dict(reference_drive=CLEAR_TRAIN_ID,
                               heldout_segment_arc_m=HELDOUT_SEGMENT_ARC_M, segment_buffer_m=SEGMENT_BUFFER_M, max_segment_offset_m=5.0,
                               max_heading_diff_deg=45.0, min_heading_speed_mps=0.5,
                               reference_heading_lookahead_m=2.0))
        with open(processed_root / "episodes.csv", newline="") as episodes_file:
            episode_rows = list(csv.DictReader(episodes_file))
        return episode_rows, dict(np.load(processed_root / "labels.npz"))

    episode_rows, labels = run(tmp_path / "processed")
    PROCESSED_DIRS[:] = [tmp_path / "processed"]

    def rerun(roles=None, recordings=None):
        """Re-run into a fresh directory (optionally only `roles`) and return the episode rows."""
        return run(tmp_path / f"rerun_{'_'.join(roles or recordings or ['all'])}", roles, recordings)[0]

    return episode_rows, labels, rerun


def test_no_episode_crosses_segment_buffer_chunk_or_gap_and_has_full_past_and_future(labels_output):
    episode_rows, labels, _ = labels_output
    period_us = 1e6 / TARGET_HZ
    frames_per_chunk = int(CHUNK_SECONDS * TARGET_HZ)
    for row in episode_rows:
        episode_mask = labels["episode_index"] == int(row["episode_index"])
        timestamps = labels["timestamp_us"][episode_mask]
        assert len(timestamps) == int(row["num_frames"])
        # No gap: consecutive kept frames exactly one grid step apart (the 2 s dropout must split an episode).
        assert np.all(np.diff(timestamps) == period_us)
        # Past and future inside ONE segment interval: arc of the query minus 2 s and plus 6.4 s stays in the interval.
        arc_m = SPEED_MPS * (timestamps - BASE_TIMESTAMP_US) / 1e6
        interval = EFFECTIVE_TRAIN_ARC_M if row["segment"] == LABEL_TRAIN else EFFECTIVE_HELDOUT_ARC_M
        assert arc_m.min() - SPEED_MPS * PAST_S >= interval[0] and arc_m.max() + SPEED_MPS * FUTURE_S <= interval[1]
        # Inside one chunk: past + queries + future grid frames fit in a chunk.
        assert int(row["num_frames"]) <= frames_per_chunk - NUM_PAST_FRAMES - NUM_FUTURE_FRAMES
        # Earliest input frame is the nearest source frame at or before query - 2 s (source period 100 ms).
        earliest = labels["input_frame_timestamps_us"][episode_mask][:, 0]
        assert np.all((timestamps - earliest >= PAST_S * 1e6) & (timestamps - earliest < PAST_S * 1e6 + SOURCE_PERIOD_US))
    assert any(int(row["num_frames"]) == frames_per_chunk - NUM_PAST_FRAMES - NUM_FUTURE_FRAMES for row in episode_rows)
    # Native-span rule: a jittered query whose nearest-earlier -2 s input frame is one source period before the
    # piece start is dropped (query 1.95 s after a piece starting at source frame 5: target 0.45 s -> frame at 0.4 s).
    source_us = SOURCE_PERIOD_US * np.arange(200)
    start_us, end_us = int(source_us[5]), int(source_us[150])
    queries_us = np.array([start_us + 1_950_000, start_us + 2_000_000, start_us + 3_000_000])
    kept_mask = inside_native_span(queries_us, start_us, end_us, source_us, -PAST_S, 1.9, FUTURE_S)
    assert kept_mask.tolist() == [False, True, True]
    assert not inside_native_span(queries_us[-1:] + 6_000_000, start_us, end_us, source_us, -PAST_S, 1.9, FUTURE_S)[0]
    dropout_rows = [row for row in episode_rows if row["run_id"] == DROPOUT_DRIVE and row["segment"] == LABEL_TRAIN]
    assert max(int(row["piece_index"]) for row in dropout_rows) >= 1, "the dropout must split a chunk into pieces"


def test_roles_segments_whole_recording_val_and_frame_lists(labels_output):
    episode_rows, labels, rerun = labels_output
    processed_dir = PROCESSED_DIRS[0]

    def rows_of(drive_id, drive_role=None):
        return [row for row in episode_rows if row["run_id"] == drive_id and drive_role in (None, row["drive_role"])]

    # The held-out segment exists only as test: no non-test row is the held-out segment, and the held-out rows of the recording split by segment are test_heldout_segment.
    assert all(row["segment"] == LABEL_TRAIN for row in episode_rows if row["role"] in ("train", "val"))
    assert {row["role"] for row in rows_of(DROPOUT_DRIVE, "test")} == {"test_heldout_segment"}
    assert {row["role"] for row in rows_of(DROPOUT_DRIVE, "snow_train")} == {"train"}
    for test_id in (TEST_CLEAR_ID, TEST_SNOW_ID):
        assert {row["role"] for row in rows_of(test_id)} == {"test_train_segment", "test_heldout_segment"}
    # Role mapping and whole-recording val sets: every train-segment chunk of clear_val / snow_val is val, none is train.
    assert {(row["role"], row["val_set"]) for row in rows_of(CLEAR_VAL_ID, "clear_val")} == {("val", "val_clear")}
    assert {(row["role"], row["val_set"]) for row in rows_of(SNOW_VAL_ID, "snow_val")} == {("val", "val_real_snow")}
    assert {row["role"] for row in rows_of(CLEAR_TRAIN_ID, "clear_train")} == {"train"}
    # Same geometry as clear_train, so clear_val holds every train-segment chunk clear_train has: no block was cut out of it.
    assert {row["chunk_index"] for row in rows_of(CLEAR_VAL_ID)} == {row["chunk_index"] for row in rows_of(CLEAR_TRAIN_ID)}
    # Frame lists: sorted int64, train-role drives hold only train-segment frames; a clear train/val drive lists its
    # continuous native-rate frames (superset of the input-frame-only snow lists).
    frame_lists = {drive_id: np.load(processed_dir / FRAME_LIST_DIR / f"{drive_id}.npy") for drive_id in WEATHER_OF}
    for drive_id in (CLEAR_TRAIN_ID, CLEAR_VAL_ID, SNOW_VAL_ID):
        assert frame_lists[drive_id].dtype == np.int64 and np.all(np.diff(frame_lists[drive_id]) > 0)
        arc_m = SPEED_MPS * (frame_lists[drive_id] - BASE_TIMESTAMP_US) / 1e6
        assert arc_m.min() >= EFFECTIVE_TRAIN_ARC_M[0] and arc_m.max() < EFFECTIVE_TRAIN_ARC_M[1]
    clear_list = set(frame_lists[CLEAR_TRAIN_ID].tolist())
    for row in rows_of(CLEAR_TRAIN_ID):
        first_input_us = int(labels["input_frame_timestamps_us"][labels["episode_index"] == int(row["episode_index"])][0, 0])
        assert set(range(first_input_us, int(row["last_timestamp_us"]) + 1, SOURCE_PERIOD_US)) <= clear_list
    assert len(frame_lists[SNOW_VAL_ID]) < len(clear_list)
    # --roles filter labels only the requested roles; its rows equal those of the full run, up to episode_index.
    only_clear_roles = rerun(["clear_train", "clear_val"])
    assert {row["drive_role"] for row in only_clear_roles} == {"clear_train", "clear_val"}
    def drop_index(rows):
        return [{column_name: cell_value for column_name, cell_value in row.items() if column_name != "episode_index"}
                for row in rows]

    assert drop_index(only_clear_roles) == drop_index([row for row in episode_rows if row["drive_role"] in ("clear_train", "clear_val")])


def test_overlapping_recording_segments_raise(tmp_path):
    # Segment names are validated at the config boundary.
    with pytest.raises(ValueError, match="unknown segment names"):
        resolve_recording_segments({"clear_train": ["rec-1"]}, {"rec-1": {"clear_train": ["b"]}})
    # The segment buffer comes from the segments CLI's segments.json; a missing, null or stale file refuses with a pointer to the CLI.
    segments_json = tmp_path / "segments.json"
    with pytest.raises(SystemExit, match="boreas_cosmos_diffusion.segments"):
        read_segment_buffer_m(segments_json, HELDOUT_SEGMENT_ARC_M)
    segments_json.write_text('{"segment_buffer_m": null}')
    with pytest.raises(SystemExit, match="segment_buffer_m"):
        read_segment_buffer_m(segments_json, HELDOUT_SEGMENT_ARC_M)
    segments_json.write_text(f'{{"segment_buffer_m": 123.5, "heldout_segment_arc_m": {HELDOUT_SEGMENT_ARC_M}}}')
    with pytest.raises(SystemExit, match="stale.*re-run"):  # no train_segment_intervals_m: written before the rename
        read_segment_buffer_m(segments_json, HELDOUT_SEGMENT_ARC_M)
    segments_json.write_text(f'{{"segment_buffer_m": 123.5, "train_segment_intervals_m": [], "heldout_segment_arc_m": [1.0, 2.0]}}')
    with pytest.raises(SystemExit, match="stale.*re-run"):  # heldout_segment_arc_m differs from the config
        read_segment_buffer_m(segments_json, HELDOUT_SEGMENT_ARC_M)
    segments_json.write_text(f'{{"segment_buffer_m": 123.5, "train_segment_intervals_m": [], "heldout_segment_arc_m": {HELDOUT_SEGMENT_ARC_M}}}')
    assert read_segment_buffer_m(segments_json, HELDOUT_SEGMENT_ARC_M) == 123.5
    drives = {"clear_train": ["rec-1"], "clear_val": ["rec-1"], "test": ["rec-2"]}
    with pytest.raises(ValueError, match="rec-1"):
        resolve_recording_segments(drives, {})  # same recording, same default train segment, two roles
    # A recording listed in `segments` has two roles, one per segment: the roles use disjoint segments and resolve cleanly.
    resolved = resolve_recording_segments({"snow_train": ["rec-1"], "test": ["rec-1"]},
                                          {"rec-1": {"snow_train": [LABEL_TRAIN], "test": [LABEL_HELDOUT]}})
    assert resolved == [("snow_train", "rec-1", (LABEL_TRAIN,)), ("test", "rec-1", (LABEL_HELDOUT,))]
    with pytest.raises(ValueError, match="rec-1"):  # a non-test role may not claim the held-out segment
        resolve_recording_segments({"clear_train": ["rec-1"]}, {"rec-1": {"clear_train": [LABEL_HELDOUT]}})


def test_labels_shapes_dtypes_and_history_ends_at_identity(labels_output):
    episode_rows, labels, _ = labels_output
    assert list(episode_rows[0].keys()) == list(EPISODE_COLUMNS)
    assert set(labels) == set(LABEL_ARRAYS)
    num_samples = len(labels["episode_index"])
    expected_shapes = {"input_frame_timestamps_us": (num_samples, len(INPUT_FRAME_OFFSETS_S)),
                       "ego_history_xyz": (num_samples, NUM_HISTORY_POSES, 3),
                       "ego_history_rot": (num_samples, NUM_HISTORY_POSES, 3, 3),
                       "waypoints_xyz": (num_samples, NUM_FUTURE_WAYPOINTS, 3),
                       "waypoints_rot": (num_samples, NUM_FUTURE_WAYPOINTS, 3, 3)}
    for name, shape in expected_shapes.items():
        assert labels[name].shape == shape
        assert labels[name].dtype == (np.int64 if name == "input_frame_timestamps_us" else np.float32)
    assert np.array_equal(labels["ego_history_xyz"][:, -1], np.zeros((num_samples, 3), dtype=np.float32))
    assert np.array_equal(labels["ego_history_rot"][:, -1], np.tile(np.eye(3, dtype=np.float32), (num_samples, 1, 1)))
    # Straight line at SPEED_MPS: step k is 1 m (10 m/s * 0.1 s) further, forwards in the future, backwards in the past.
    step_index = np.arange(1, NUM_FUTURE_WAYPOINTS + 1)
    assert np.allclose(np.linalg.norm(labels["waypoints_xyz"], axis=2), SPEED_MPS * TRAJECTORY_STEP_S * step_index, atol=1e-3)
    history_back = np.arange(NUM_HISTORY_POSES - 1, -1, -1)
    assert np.allclose(np.linalg.norm(labels["ego_history_xyz"], axis=2), SPEED_MPS * TRAJECTORY_STEP_S * history_back, atol=1e-3)
    assert np.allclose(labels["speed_mps"], SPEED_MPS)


def test_cli_loader_reads_each_drives_calib_dir_once(monkeypatch, tmp_path):
    """The labels CLI passes the calibrated transform (not the rotation-only default), loaded once per drive."""
    from boreas_cosmos_diffusion import data_prep, visual_check

    loaded_dirs = []
    marker_matrix = np.full((4, 4), 7.0)
    monkeypatch.setattr(visual_check, "aligned_camera_to_ego",
                        lambda root, sequence_id, *settings: loaded_dirs.append(root / sequence_id / "calib")
                        or (marker_matrix, 0.0))
    preprocess = {"num_future_waypoints": 64, "trajectory_step_s": 0.1, "target_hz": 5}
    camera_to_ego_of_drive = data_prep.calibrated_camera_to_ego_of(tmp_path, {}, preprocess)
    assert camera_to_ego_of_drive("2021-04-08-12-44") is marker_matrix
    assert camera_to_ego_of_drive("2021-04-08-12-44") is marker_matrix
    assert loaded_dirs == [tmp_path / "boreas-2021-04-08-12-44" / "calib"]


# ---- --stage assemble, real entries ----
ASSEMBLE_RUNS = {"train": "2021-04-08-12-44", "val": "2021-11-02-11-16", "test_train_segment": "2021-09-02-11-42"}
ASSEMBLE_QUERIES_PER_EPISODE = 3
ASSEMBLE_FRAME_STEP_US = 200_000
ASSEMBLE_NUM_SOURCE_FRAMES = 40


def build_processed_fixture(tmp_path):
    """Hand-made labels stage output: one episode per role, JPEG stand-ins for every input frame, fake poses."""
    processed_root, boreas_root = tmp_path / "processed", tmp_path / "boreas"
    rng = np.random.default_rng(0)
    source_timestamps_us = BASE_TIMESTAMP_US + ASSEMBLE_FRAME_STEP_US * np.arange(ASSEMBLE_NUM_SOURCE_FRAMES, dtype=np.int64)
    positions = np.zeros((ASSEMBLE_NUM_SOURCE_FRAMES, 3))
    episode_rows, per_row = [], {name: [] for name in LABEL_ARRAYS}
    for episode_index, (role, run_id) in enumerate(ASSEMBLE_RUNS.items()):
        write_fake_boreas_sequence(boreas_root, f"boreas-{run_id}", source_timestamps_us, positions, positions)
        episode_rows.append({column: "" for column in EPISODE_COLUMNS} | dict(
            episode_index=episode_index, run_id=run_id, source="real", role=role, drive_role="x", segment=LABEL_TRAIN))
        for query in range(ASSEMBLE_QUERIES_PER_EPISODE):
            input_timestamps = source_timestamps_us[query:query + len(INPUT_FRAME_OFFSETS_S)]
            for input_timestamp in input_timestamps:
                frame_path = processed_root / "frames" / run_id / f"{input_timestamp}.jpg"
                frame_path.parent.mkdir(parents=True, exist_ok=True)
                frame_path.write_bytes(f"{run_id}{input_timestamp}".encode())
            for name, value in (("episode_index", episode_index), ("frame_index", query), ("timestamp_us", input_timestamps[-1]),
                                ("speed_mps", 1.0), ("input_frame_timestamps_us", input_timestamps),
                                ("ego_history_xyz", rng.normal(size=(NUM_HISTORY_POSES, 3))),
                                ("ego_history_rot", rng.normal(size=(NUM_HISTORY_POSES, 3, 3))),
                                ("waypoints_xyz", rng.normal(size=(NUM_FUTURE_WAYPOINTS, 3))),
                                ("waypoints_rot", rng.normal(size=(NUM_FUTURE_WAYPOINTS, 3, 3)))):
                per_row[name].append(value)
    with open(processed_root / "episodes.csv", "w", newline="") as episodes_file:
        writer = csv.DictWriter(episodes_file, fieldnames=EPISODE_COLUMNS)
        writer.writeheader()
        writer.writerows(episode_rows)
    labels = {name: np.asarray(values) for name, values in per_row.items()}
    np.savez(processed_root / "labels.npz", **labels)
    return processed_root, boreas_root, labels


def test_assemble_trainval_labels_match_source_and_adapter_accepts_it(tmp_path):
    from boreas_cosmos_diffusion.alpamayo_adapter import read_manifest
    from boreas_cosmos_diffusion.data_prep import assemble_real_sets

    processed_root, boreas_root, labels = build_processed_fixture(tmp_path)
    assert assemble_real_sets(processed_root, boreas_root) == ["trainval", "test"]
    trainval_dir, test_dir = processed_root / "trainval", processed_root / "test"
    records = read_manifest(trainval_dir / "manifest.jsonl", trainval_dir, test_root=test_dir)
    train_val_rows = np.flatnonzero(labels["episode_index"] < 2)  # episodes 0 (train) and 1 (val)
    assert len(records) == len(train_val_rows) == 2 * ASSEMBLE_QUERIES_PER_EPISODE
    with np.load(trainval_dir / "labels.npz") as set_labels:
        for name in LABEL_ARRAYS:
            assert np.array_equal(set_labels[name], labels[name][train_val_rows])
        for record in records:  # label_row points at this record's own labels
            assert set_labels["timestamp_us"][record.label_row] == record.timestamp_us
    # No test run, episode or frame leaks into trainval/.
    assert {record.run_id for record in records} == {ASSEMBLE_RUNS["train"], ASSEMBLE_RUNS["val"]}
    assert not list((trainval_dir / "frames" / ASSEMBLE_RUNS["test_train_segment"]).glob("*")) and (test_dir / "frames" / ASSEMBLE_RUNS["test_train_segment"]).is_dir()
    # Hard links (same inode), never copies or symlinks.
    linked = trainval_dir / records[0].frame_paths[0]
    assert not linked.is_symlink() and linked.stat().st_ino == (processed_root / records[0].frame_paths[0]).stat().st_ino


def test_assemble_is_byte_identical_on_rerun_and_refuses_missing_frames_and_unknown_roles(tmp_path):
    from boreas_cosmos_diffusion.data_prep import assemble_real_sets

    processed_root, boreas_root, _ = build_processed_fixture(tmp_path)
    assemble_real_sets(processed_root, boreas_root)
    names = ("manifest.jsonl", "labels.npz", "episodes.csv", "recordings.json")
    first = {f"{set_name}/{name}": (processed_root / set_name / name).read_bytes() for set_name in ("trainval", "test") for name in names}
    assemble_real_sets(processed_root, boreas_root)
    assert first == {key: (processed_root / key).read_bytes() for key in first}
    victim = next((processed_root / "frames" / ASSEMBLE_RUNS["train"]).glob("*.jpg"))
    victim.unlink()
    with pytest.raises(FileNotFoundError, match="source frames missing"):
        assemble_real_sets(processed_root, boreas_root)
    episodes_path = processed_root / "episodes.csv"
    original_text = episodes_path.read_text()
    episodes_path.write_text(original_text.replace(",test_train_segment,", ",test_segB,"))
    with pytest.raises(ValueError, match="test_segB"):
        assemble_real_sets(processed_root, boreas_root)
    episodes_path.write_text(original_text)


def test_real_only_and_recordings_refuse_the_default_processed_root(monkeypatch, tmp_path):
    from boreas_cosmos_diffusion import data_prep

    monkeypatch.setattr(data_prep, "REPO_ROOT", tmp_path)  # the default folder is now inside tmp_path, never the real one
    default_root = tmp_path / "data" / "processed"
    default_root.mkdir(parents=True)
    linked_root = tmp_path / "linked"
    linked_root.symlink_to(default_root)
    for stage_function in ("build_labels", "assemble_real_sets"):
        monkeypatch.setattr(data_prep, stage_function, lambda *args, **kwargs: pytest.fail("stage ran"))
    for arguments in (["--stage", "assemble", "--real-only"], ["--stage", "labels", "--recordings", "2021-09-02-11-42"]):
        for root_arguments in ([], ["--processed-root", str(default_root)], ["--processed-root", str(linked_root)],
                               ["--processed-root", str(default_root / "test")], ["--processed-root", str(linked_root / "test")]):
            with pytest.raises(SystemExit, match="separate --processed-root"):
                data_prep.main(arguments + root_arguments)
    with pytest.raises(SystemExit, match="1999-01-01-00-00"):  # unknown recording for the selected role
        data_prep.main(["--stage", "labels", "--roles", "test", "--recordings", "1999-01-01-00-00",
                        "--processed-root", str(tmp_path / "separate")])
    assert not list(default_root.iterdir()) and not (tmp_path / "separate").exists()


def test_recordings_and_real_only_reach_the_stages(labels_output, monkeypatch, tmp_path):
    """--recordings keeps only those recordings after the all-role check; --real-only assembles without synthetic twins."""
    from boreas_cosmos_diffusion import data_prep

    build_labels_arguments, assemble_arguments = [], []
    monkeypatch.setattr(data_prep, "build_labels", lambda **arguments: build_labels_arguments.append(arguments))
    monkeypatch.setattr(data_prep, "assemble_real_sets", lambda *arguments: assemble_arguments.append(arguments))
    monkeypatch.setattr(data_prep, "read_segment_buffer_m", lambda *arguments: SEGMENT_BUFFER_M)
    separate_root = str(tmp_path / "separate")
    data_prep.main(["--stage", "labels", "--roles", "test", "--recordings", "2021-09-02-11-42", "--processed-root", separate_root])
    data_prep.main(["--stage", "assemble", "--real-only", "--processed-root", separate_root])
    assert build_labels_arguments[0]["recordings"] == ["2021-09-02-11-42"]
    assert assemble_arguments[0][3] is None  # synthetic_settings
    episode_rows, _, rerun = labels_output
    only_one = rerun(recordings=[TEST_CLEAR_ID])
    assert {row["run_id"] for row in only_one} == {TEST_CLEAR_ID}
    assert len(only_one) == len([row for row in episode_rows if row["run_id"] == TEST_CLEAR_ID])


def test_real_only_assemble_of_a_test_only_folder_writes_test_and_no_trainval(monkeypatch, tmp_path):
    from boreas_cosmos_diffusion import data_prep

    monkeypatch.setitem(globals(), "ASSEMBLE_RUNS", {"test_train_segment": "2021-09-02-11-42"})
    processed_root, boreas_root, _ = build_processed_fixture(tmp_path)
    data_prep.main(["--stage", "assemble", "--real-only", "--processed-root", str(processed_root), "--boreas-root", str(boreas_root)])
    with open(processed_root / "test" / "episodes.csv", newline="") as episodes_file:
        assert [(row["run_id"], row["role"]) for row in csv.DictReader(episodes_file)] == [("2021-09-02-11-42", "test_train_segment")]
    assert len((processed_root / "test" / "manifest.jsonl").read_text().splitlines()) == ASSEMBLE_QUERIES_PER_EPISODE
    assert not (processed_root / "trainval").exists()


def test_assemble_never_replaces_a_set_with_an_empty_one(tmp_path):
    """A role filter with no train/val rows keeps trainval/ as it is; one with no rows at all errors and keeps both sets."""
    from boreas_cosmos_diffusion.data_prep import assemble_real_sets

    processed_root, boreas_root, _ = build_processed_fixture(tmp_path)
    episodes_path = processed_root / "episodes.csv"
    with open(episodes_path, newline="") as episodes_file:
        episode_rows = list(csv.DictReader(episodes_file))
    for row in episode_rows:
        row["drive_role"] = "test" if row["role"].startswith("test_") else "clear_train"
    with open(episodes_path, "w", newline="") as episodes_file:
        writer = csv.DictWriter(episodes_file, fieldnames=EPISODE_COLUMNS)
        writer.writeheader()
        writer.writerows(episode_rows)
    assemble_real_sets(processed_root, boreas_root)

    def set_bytes(set_name):
        set_dir = processed_root / set_name
        return {str(path.relative_to(set_dir)): path.read_bytes() for path in set_dir.rglob("*") if path.is_file()}

    trainval_before = set_bytes("trainval")
    assert assemble_real_sets(processed_root, boreas_root, ["test"]) == ["test"]
    assert set_bytes("trainval") == trainval_before
    test_before = set_bytes("test")
    with pytest.raises(SystemExit, match="clear_trian"):
        assemble_real_sets(processed_root, boreas_root, ["clear_trian"])
    assert set_bytes("trainval") == trainval_before and set_bytes("test") == test_before
