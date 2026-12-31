"""Acceptance tests for the synthetic part of data_prep --stage assemble: fixtures with tiny mp4 renders written here."""

import csv
import json
import sys
from pathlib import Path

import av
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from helpers.fake_boreas import write_fake_boreas_sequence  # noqa: E402

from boreas_cosmos_diffusion.data_prep import EPISODE_COLUMNS, LABEL_ARRAYS, assemble_real_sets  # noqa: E402
from boreas_cosmos_diffusion.synthetic_assembly import alpha_seed, build_synthetic_episodes, rendered_pairs  # noqa: E402
from boreas_cosmos_diffusion.trajectory_adjust import adjust_trajectory, sample_alpha  # noqa: E402

NATIVE_STEP_US = 100_000
BASE_US = 1_600_000_000_000_000
NUM_NATIVE_FRAMES = 100
INPUT_OFFSET_NATIVE_FRAMES = (20, 10, 5, 1, 0)  # -2, -1, -0.5, -0.1, 0 s at 10 Hz
RUNS = {"snow_synth_source": "2021-10-15-12-35", "clear_val": "2021-11-02-11-16", "test": "2021-09-02-11-42"}
PROMPT_KEY, ALPHA_RANGE = "snow_a", "snow_storm"
SYNTHETIC_CONFIG = {"generator_model": "nano_depth", "rejected_clips": [],
                    "prompts": {PROMPT_KEY: {"weather": "snow", "alpha_range": ALPHA_RANGE}}}
TRAJECTORY_CONFIG = {"alpha_seed": 0, "alpha_ranges": {ALPHA_RANGE: {"alpha_min": 0.6, "alpha_max": 0.75}}}
PREPROCESS_CONFIG = {"crop_aspect": "4:3", "camera_pixel_bounds": [150, 200], "jpeg_quality": 95}
SETTINGS = dict(synthetic_config=SYNTHETIC_CONFIG, trajectory_config=TRAJECTORY_CONFIG, preprocess_config=PREPROCESS_CONFIG, step_s=0.1)
REAL_JPEG_SIZE = (16, 12)  # largest 4:3 size inside [150, 200] pixels
VIDEO_SIZE = (32, 24)
LUMA_BASE, LUMA_PER_FRAME, LUMA_TOLERANCE = 8, 3, 8  # frame k of a render is a flat gray of LUMA_BASE + LUMA_PER_FRAME * k


def native_timestamps(first, last):
    """Native-rate timestamps of native frame indices first..last inclusive."""
    return [BASE_US + NATIVE_STEP_US * index for index in range(first, last + 1)]


def write_render(path, num_frames):
    """Write an mp4 whose frame k is flat gray LUMA_BASE + LUMA_PER_FRAME * k."""
    path.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(path), "w")
    stream = container.add_stream("libx264", rate=10)
    stream.width, stream.height, stream.pix_fmt = VIDEO_SIZE[0], VIDEO_SIZE[1], "yuv420p"
    for frame_index in range(num_frames):
        gray = np.full((VIDEO_SIZE[1], VIDEO_SIZE[0], 3), LUMA_BASE + LUMA_PER_FRAME * frame_index, dtype=np.uint8)
        for packet in stream.encode(av.VideoFrame.from_ndarray(gray, format="rgb24")):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def clip(clip_id, run_id, drive_role, first, last, owned_first, owned_last):
    """A plan.json clip over native frames first..last owning owned_first..owned_last."""
    return dict(clip_id=clip_id, run_id=run_id, chunk_index=0, piece_index=0, drive_role=drive_role, segment="train_segment",
                timestamps_us=native_timestamps(first, last), owned_timestamps_us=native_timestamps(owned_first, owned_last),
                prompt_key=PROMPT_KEY)


def build_fixture(tmp_path, render_frames=None):
    """Real stage output (3 roles, one episode each), plan.json, clips.csv and rendered clips.

    SYN source: queries at native frames 20..90 step 10, two clips A (0-59, owns 0-49) and B (40-99, owns 50-99); the
    query at 50 owns B but its window starts at 30, so the one-render rule drops it. VAL source: one clip (0-59).
    """
    processed_root, boreas_root = tmp_path / "processed", tmp_path / "boreas"
    rng = np.random.default_rng(0)
    episode_rows, per_row = [], {name: [] for name in LABEL_ARRAYS}
    queries = {"snow_synth_source": range(20, 100, 10), "clear_val": range(20, 60, 10), "test": range(20, 40, 10)}
    for episode_index, (drive_role, run_id) in enumerate(RUNS.items()):
        write_fake_boreas_sequence(boreas_root, f"boreas-{run_id}", np.array(native_timestamps(0, NUM_NATIVE_FRAMES - 1), dtype=np.int64),
                                   np.zeros((NUM_NATIVE_FRAMES, 3)), np.zeros((NUM_NATIVE_FRAMES, 3)))
        role = {"snow_synth_source": "train", "clear_val": "val", "test": "test_train_segment"}[drive_role]
        episode_rows.append({column: "" for column in EPISODE_COLUMNS} | dict(
            episode_index=episode_index, run_id=run_id, source="real", role=role, drive_role=drive_role, segment="train_segment",
            chunk_index=0, piece_index=0, weather="clear", tags="Sun",
            val_set="val_clear" if role == "val" else ""))
        for query in queries[drive_role]:
            input_timestamps = [BASE_US + NATIVE_STEP_US * (query - offset) for offset in INPUT_OFFSET_NATIVE_FRAMES]
            for input_timestamp in input_timestamps:
                frame_path = processed_root / "frames" / run_id / f"{input_timestamp}.jpg"
                frame_path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", REAL_JPEG_SIZE).save(frame_path)
            for name, value in (("episode_index", episode_index), ("frame_index", query), ("timestamp_us", input_timestamps[-1]),
                                ("speed_mps", 1.0 + rng.random()), ("input_frame_timestamps_us", input_timestamps),
                                ("ego_history_xyz", rng.normal(size=(20, 3))), ("ego_history_rot", np.tile(np.eye(3), (20, 1, 1))),
                                ("waypoints_xyz", np.cumsum(np.abs(rng.normal(size=(64, 3))), axis=0)),
                                ("waypoints_rot", np.tile(np.eye(3), (64, 1, 1)))):
                per_row[name].append(value)
    with open(processed_root / "episodes.csv", "w", newline="") as episodes_file:
        writer = csv.DictWriter(episodes_file, fieldnames=EPISODE_COLUMNS)
        writer.writeheader()
        writer.writerows(episode_rows)
    labels = {name: np.asarray(values) for name, values in per_row.items()}
    labels["ego_history_xyz"] = labels["ego_history_xyz"].astype(np.float32)
    np.savez(processed_root / "labels.npz", **labels)
    clips = [clip("syn_k0", RUNS["snow_synth_source"], "snow_synth_source", 0, 59, 0, 49),
             clip("syn_k1", RUNS["snow_synth_source"], "snow_synth_source", 40, 99, 50, 99),
             clip("val_k0", RUNS["clear_val"], "clear_val", 0, 59, 0, 59)]
    synthetic_dir = processed_root / "synthetic"
    synthetic_dir.mkdir()
    (synthetic_dir / "plan.json").write_text(json.dumps(dict(clips=clips, todo=[])))
    with open(synthetic_dir / "clips.csv", "w", newline="") as registry_file:
        writer = csv.DictWriter(registry_file, fieldnames=["clip_id", "source_run", "chunk_index", "prompt_key", "weather", "alpha_range", "gate2_status"])
        writer.writeheader()
        for planned in clips:
            writer.writerow(dict(clip_id=planned["clip_id"], source_run=planned["run_id"], chunk_index=0, prompt_key=PROMPT_KEY,
                                 weather="snow", alpha_range=ALPHA_RANGE, gate2_status="pending"))
            write_render(synthetic_dir / "outputs" / "nano_depth" / planned["clip_id"] / PROMPT_KEY / "output.mp4",
                         (render_frames or {}).get(planned["clip_id"], len(planned["timestamps_us"])))
    return processed_root, boreas_root, labels, episode_rows


def read_rows(processed_root):
    """The real episodes.csv rows, as the assemble stage reads them."""
    with open(processed_root / "episodes.csv", newline="") as episodes_file:
        return list(csv.DictReader(episodes_file))


def test_synthetic_labels_original_equal_source_and_adjusted_use_a_reproducible_alpha(tmp_path):
    processed_root, _, labels, _ = build_fixture(tmp_path)
    first = build_synthetic_episodes(processed_root, read_rows(processed_root), labels, **SETTINGS)
    second = build_synthetic_episodes(processed_root, read_rows(processed_root), labels, **SETTINGS)
    assert first.episode_rows == second.episode_rows
    for name in LABEL_ARRAYS:
        assert np.array_equal(first.labels[name], second.labels[name])
    by_mode = {mode: [row for row in first.episode_rows if row["trajectory_mode"] == mode and row["run_id"] == RUNS["clear_val"]]
               for mode in ("original", "weather_adjusted")}
    original_row, adjusted_row = by_mode["original"][0], by_mode["weather_adjusted"][0]
    assert original_row["alpha"] == "" and original_row["source"] == "synthetic" and original_row["val_set"] == "val_sim_snow"
    alpha = float(adjusted_row["alpha"])
    assert 0.6 <= alpha <= 0.75
    source_rows = np.flatnonzero(labels["episode_index"] == 1)  # the clear_val real episode
    for mode_row, is_adjusted in ((original_row, False), (adjusted_row, True)):
        mode_labels = np.flatnonzero(first.labels["episode_index"] == int(mode_row["episode_index"]))
        assert len(mode_labels) == len(source_rows) == int(mode_row["num_frames"])
        expected = {name: labels[name][source_rows] for name in LABEL_ARRAYS}
        if is_adjusted:
            (expected["waypoints_xyz"], expected["waypoints_rot"], expected["ego_history_xyz"], expected["ego_history_rot"],
             expected["speed_mps"]) = adjust_trajectory(expected["waypoints_xyz"], expected["waypoints_rot"], expected["ego_history_xyz"],
                                                         expected["ego_history_rot"], expected["speed_mps"], alpha, SETTINGS["step_s"])
        for name in ("waypoints_xyz", "waypoints_rot", "ego_history_xyz", "ego_history_rot", "speed_mps", "timestamp_us", "input_frame_timestamps_us"):
            assert np.array_equal(first.labels[name][mode_labels], expected[name]), name
    assert alpha == sample_alpha(TRAJECTORY_CONFIG, ALPHA_RANGE, alpha_seed("val_k0", PROMPT_KEY))


def test_one_render_rule_drops_cross_clip_queries_and_frames_are_real_size_and_mapped(tmp_path):
    processed_root, _, labels, _ = build_fixture(tmp_path)
    result = build_synthetic_episodes(processed_root, read_rows(processed_root), labels, **SETTINGS)
    assert result.dropped_query_count == 1
    source_run = RUNS["snow_synth_source"]
    kept = sorted(int(timestamp) for timestamp in result.labels["timestamp_us"][
        np.isin(result.labels["episode_index"], [int(row["episode_index"]) for row in result.episode_rows
                                                 if row["run_id"] == source_run and row["trajectory_mode"] == "original"])])
    assert BASE_US + NATIVE_STEP_US * 50 not in kept and len(kept) == 7
    frame_dir = processed_root / "synthetic" / "frames" / PROMPT_KEY / "syn_k1"
    with Image.open(frame_dir / f"{BASE_US + NATIVE_STEP_US * 60}.jpg") as image:
        assert image.size == REAL_JPEG_SIZE
        luma = np.asarray(image.convert("L")).mean()
    assert abs(luma - (LUMA_BASE + LUMA_PER_FRAME * (60 - 40))) <= LUMA_TOLERANCE  # native frame 60 is frame 20 of clip B
    processed_root, _, labels, _ = build_fixture(tmp_path / "short", render_frames={"val_k0": 59})
    with pytest.raises(ValueError, match="frame count"):
        build_synthetic_episodes(processed_root, read_rows(processed_root), labels, **SETTINGS)


def test_trainval_has_twins_but_no_synthesis_source_or_test_rows_and_real_rows_match_real_only(tmp_path):
    processed_root, boreas_root, labels, _ = build_fixture(tmp_path)
    assemble_real_sets(processed_root, boreas_root)
    real_only_text = (processed_root / "trainval" / "episodes.csv").read_text()
    real_only_labels = dict(np.load(processed_root / "trainval" / "labels.npz"))
    assemble_real_sets(processed_root, boreas_root, synthetic_settings=SETTINGS)
    trainval_rows = list(csv.DictReader((processed_root / "trainval" / "episodes.csv").open()))
    assert not [row for row in trainval_rows if row["source"] == "real" and row["drive_role"] == "snow_synth_source"]
    assert not [row for row in trainval_rows if row["role"].startswith("test")]
    assert {row["drive_role"] for row in trainval_rows if row["source"] == "synthetic"} == {"snow_synth_source", "clear_val"}
    real_rows = [row for row in trainval_rows if row["source"] == "real"]
    assert real_rows and real_only_text.splitlines()[1:] == [line for line in (processed_root / "trainval" / "episodes.csv").read_text().splitlines()[1:]
                                                          if ",real," in line]
    with np.load(processed_root / "trainval" / "labels.npz") as trainval_labels:
        real_ids = [int(row["episode_index"]) for row in real_rows]
        for name in LABEL_ARRAYS:
            assert np.array_equal(trainval_labels[name][np.isin(trainval_labels["episode_index"], real_ids)], real_only_labels[name])
    all_rows = list(csv.DictReader((processed_root / "episodes_all.csv").open()))
    assert len(all_rows) == len(read_rows(processed_root)) + len(trainval_rows) - len(real_rows)
    assert max(int(row["episode_index"]) for row in all_rows) > max(int(row["episode_index"]) for row in read_rows(processed_root))


def test_rendered_pairs_yields_each_pair_once_and_skips_a_torn_row(tmp_path):
    processed_root, _, _, _ = build_fixture(tmp_path)
    registry_path = processed_root / "synthetic" / "clips.csv"
    lines = registry_path.read_text().splitlines()
    # a repeated (clip, prompt) row (defensive: a registry may hold a repeated pair) and a torn last line (concurrent append, values missing)
    registry_path.write_text("\n".join(lines + [lines[1], lines[1].split(",")[0] + ",partial"]) + "\n")
    pairs = rendered_pairs(processed_root, {"generator_model": "nano_depth", "rejected_clips": []})
    assert [(plan_clip["clip_id"], row["prompt_key"]) for plan_clip, row, _ in pairs] == [
        ("syn_k0", PROMPT_KEY), ("syn_k1", PROMPT_KEY), ("val_k0", PROMPT_KEY)]
