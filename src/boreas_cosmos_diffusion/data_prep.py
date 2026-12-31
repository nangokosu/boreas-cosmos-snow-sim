"""Label generation: 5 Hz query frames, speed, segments, chunks, ego history + 64 waypoints, input-frame lists -> episodes.csv + labels.npz.

`python -m boreas_cosmos_diffusion.data_prep --stage labels` processes every recording of the role-keyed configs/splits.yaml
(`--roles clear_train clear_val` limits it to some roles, `--recordings ID...` to some recordings; `--recordings` and
`--stage assemble --real-only` need a separate `--processed-root`, so the training data is never overwritten). Pose is used only
here, to make labels; the outputs hold speed, the past-only ego history and future waypoints, never raw pose.
Each drive's kept 5 Hz frames are labelled with a segment (segments.py), cut into contiguous single-segment stretches (buffer
and off_segment frames break them), cut into `chunk_seconds` chunks, split further at gaps > max_gap_periods, and each piece
drops its first 2 s and last 6.4 s of frames (no full past/future in the piece). One piece = one episode. Train and val roles keep
train segment only (their held-out segment is never touched); the test role keeps both; splits.yaml `segments` overrides that per recording
(2021-01-26-11-22: train segment as snow_train, held-out segment as test). Val sets are whole recordings (clear_val, snow_val).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml

from boreas_cosmos_diffusion.synthetic_assembly import SYNTHESIS_SOURCE_DRIVE_ROLE, build_synthetic_episodes
from boreas_cosmos_diffusion.segments import (LABEL_HELDOUT, LABEL_TRAIN, assign_segments, build_reference, project_onto_reference)
from boreas_cosmos_diffusion.waypoints import (MICROSECONDS_PER_SECOND, ego_history, future_trajectory, input_frame_indices,
                                               rotation_only_camera_to_ego, select_frames_by_rate)

# Repository root (src/boreas_cosmos_diffusion/data_prep.py -> two levels up), so paths do not depend on the cwd.
REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
WEATHER_CSV = REPO_ROOT / "data" / "sequence_weather.csv"
EPISODE_COLUMNS = ("episode_index", "run_id", "weather", "tags", "segment", "source", "drive_role", "synth_weather", "synth_prompt", "trajectory_mode",
                   "alpha", "role", "val_set", "chunk_index", "piece_index", "num_frames", "first_timestamp_us",
                   "last_timestamp_us")
LABEL_ARRAYS = ("episode_index", "frame_index", "timestamp_us", "speed_mps", "input_frame_timestamps_us",
                "ego_history_xyz", "ego_history_rot", "waypoints_xyz", "waypoints_rot")
FRAME_LIST_DIR = "frame_lists"  # processed_root/frame_lists/<run_id>.npy, read by download.read_timestamps_file
CLEAR_WEATHER = "clear"
ROUNDING_DECIMALS = 6  # float-noise guard for seconds * hz; not a tunable
# The val set that each val role's whole recordings form. Roles absent here are train roles or test.
VAL_SET_BY_DRIVE_ROLE = {"clear_val": "val_clear", "snow_val": "val_real_snow"}
TEST_DRIVE_ROLE = "test"
# splits.yaml segment names are the segments.py labels themselves.
SPLIT_SEGMENT_NAMES = (LABEL_TRAIN, LABEL_HELDOUT)
DEFAULT_SEGMENTS_NON_TEST = (LABEL_TRAIN,)  # train and val roles never touch the held-out segment
DEFAULT_SEGMENTS_TEST = (LABEL_HELDOUT, LABEL_TRAIN)
SOURCE_REAL = "real"
TRAJECTORY_ORIGINAL = "original"
ROLE_TRAIN, ROLE_VAL, ROLE_TEST_TRAIN_SEGMENT, ROLE_TEST_HELDOUT_SEGMENT = "train", "val", "test_train_segment", "test_heldout_segment"
SEGMENTS_JSON_NAME = "segments.json"  # written by `python -m boreas_cosmos_diffusion.segments` into the processed root
SEQUENCE_PREFIX = "boreas-"  # pyboreas folder naming
REQUIRED_SEGMENTS_KEYS = ("heldout_segment_arc_m", "max_segment_offset_m",
                        "max_heading_diff_deg")
# --stage assemble (real entries only): the two physical sets.
TRAINVAL_DIR_NAME, TEST_DIR_NAME = "trainval", "test"
TRAINVAL_ROLES, TEST_ROLES = (ROLE_TRAIN, ROLE_VAL), (ROLE_TEST_TRAIN_SEGMENT, ROLE_TEST_HELDOUT_SEGMENT)
MANIFEST_NAME, LABELS_NAME, EPISODES_NAME, RECORDINGS_NAME = "manifest.jsonl", "labels.npz", "episodes.csv", "recordings.json"
EPISODES_ALL_NAME = "episodes_all.csv"  # real + synthetic rows (splits.py input for stage 2); episodes.csv stays the real labels-stage output
FRAMES_DIR_NAME = "frames"  # processed_root/frames/<run_id>/<timestamp_us>.jpg, also the layout inside each set
FRAME_SUFFIX = ".jpg"
STAGING_SUFFIX = ".staging"  # a set is built here, then renamed over the old one
NPY_SUFFIX = ".npy"
ZIP64_FOR_LARGE_ARRAYS = True  # labels.npz may pass 4 GB with many drives; zip64 costs nothing when small
ZIP_FIXED_DATE_TIME = (1980, 1, 1, 0, 0, 0)  # earliest zip date: np.savez stamps the clock, which breaks byte-identical re-runs


@dataclass(frozen=True)
class Piece:
    """One episode before indexing: kept-frame positions (into the drive's kept arrays) plus chunk bookkeeping."""

    segment: str
    chunk_index: int
    piece_index: int
    kept_positions: np.ndarray
    span_first_position: int  # first and last kept-frame position of the piece BEFORE the past/future drop: its native span
    span_last_position: int



def make_pieces(kept_grid_indices: np.ndarray, kept_segments: np.ndarray, chunk_seconds: float, target_hz: float,
                max_gap_periods: float, num_future: int, segments_to_keep: tuple, num_past: int = 0) -> list:
    """Cut kept frames into episodes: stretch -> chunk -> gap piece -> drop the first num_past and last num_future frames.

    A stretch is a run of consecutive kept frames with the same segment label in `segments_to_keep` (buffer, off_segment and
    unwanted segments end it). Chunk index = floor((grid index - stretch's first grid index) / (chunk_seconds * target_hz)), i.e. by the frame's
    grid slot rather than its own timestamp (a frame snapped from just before a boundary stays in its slot's chunk, so
    a chunk holds at most chunk_seconds * target_hz frames); gaps are measured in grid steps. Numbered per segment across
    stretches so (segment, chunk_index) is unique. A piece is a gap-free run inside one chunk; pieces with no frame left
    after the future drop are discarded.

    Returns:
        List of Piece, ordered by segment then time.
    """
    frames_per_chunk = round(chunk_seconds * target_hz)
    pieces = []
    for segment_name in segments_to_keep:
        next_chunk_index = 0
        is_segment = kept_segments == segment_name
        # Stretch boundaries: positions where membership flips (np.diff on the padded boolean mask).
        edges = np.flatnonzero(np.diff(np.concatenate([[False], is_segment, [False]]).astype(np.int8)))
        for stretch_start, stretch_stop in zip(edges[0::2], edges[1::2]):
            positions = np.arange(stretch_start, stretch_stop)
            stretch_grid = kept_grid_indices[positions]
            chunk_of_frame = ((stretch_grid - stretch_grid[0]) // frames_per_chunk).astype(np.int64)
            for chunk_number in np.unique(chunk_of_frame):
                chunk_positions = positions[chunk_of_frame == chunk_number]
                chunk_grid = kept_grid_indices[chunk_positions]
                # Split where consecutive frames are further apart than max_gap_periods grid steps.
                split_points = np.flatnonzero(np.diff(chunk_grid) > max_gap_periods) + 1
                for piece_index, piece_positions in enumerate(np.split(chunk_positions, split_points)):
                    kept = piece_positions[num_past:len(piece_positions) - num_future]  # need full past and future in-piece
                    if len(kept):
                        pieces.append(Piece(segment_name, next_chunk_index + int(chunk_number), piece_index, kept,
                                            int(piece_positions[0]), int(piece_positions[-1])))
            next_chunk_index += int(chunk_of_frame.max()) + 1
    return pieces


def resolve_recording_segments(drives: dict, segments: dict, roles: list | None = None) -> list:
    """Expand role-keyed `drives` into (drive_role, recording_id, segment names) assignments, one per (role, recording).

    A segment tuple comes from `segments[recording][role]` when listed, else the role default (test: both segments; every
    other role: the train segment only). Raises ValueError if a non-test role claims the held-out segment or if any (recording,
    segment) pair gets more than one role. The check runs over every role before `roles` filters the result.
    """
    assignments = []
    claimed_by = {}  # (recording, segment) -> role
    for drive_role, recording_ids in drives.items():
        for recording_id in recording_ids:
            default = DEFAULT_SEGMENTS_TEST if drive_role == TEST_DRIVE_ROLE else DEFAULT_SEGMENTS_NON_TEST
            segment_names = tuple(segments.get(recording_id, {}).get(drive_role, default))
            unknown_names = sorted(set(segment_names) - set(SPLIT_SEGMENT_NAMES))
            if unknown_names:
                raise ValueError(f"recording {recording_id} role {drive_role}: unknown segment names {unknown_names}")
            if drive_role != TEST_DRIVE_ROLE and LABEL_HELDOUT in segment_names:
                raise ValueError(f"recording {recording_id}: non-test role {drive_role} may not use the held-out segment")
            for segment_name in segment_names:
                previous_role = claimed_by.setdefault((recording_id, segment_name), drive_role)
                if previous_role != drive_role:
                    raise ValueError(f"recording {recording_id} segment {segment_name} has two roles: "
                                     f"{previous_role} and {drive_role} (list it under `segments` only if its roles use disjoint segments)")
            assignments.append((drive_role, recording_id, segment_names))
    return [assignment for assignment in assignments if roles is None or assignment[0] in roles]


def read_segment_buffer_m(segments_json: Path, expected_heldout_segment_arc_m: list) -> float:
    """The buffer metres the segments CLI derived (segments.json `segment_buffer_m`), so labels match the segment map exactly.

    Refuses a segments.json written before the held-out-segment rename (no `train_segment_intervals_m`) or for another
    `heldout_segment_arc_m` than configs/segments.yaml, since its buffer would not belong to this config.
    """
    rerun_hint = "re-run `python -m boreas_cosmos_diffusion.segments`"
    if not segments_json.is_file():
        raise SystemExit(f"{segments_json} not found: run `python -m boreas_cosmos_diffusion.segments` first (it derives segment_buffer_m)")
    derived = json.loads(segments_json.read_text())
    if derived.get("segment_buffer_m") is None:
        raise SystemExit(f"{segments_json} has no segment_buffer_m: {rerun_hint}")
    if "train_segment_intervals_m" not in derived:
        raise SystemExit(f"{segments_json} is stale (no train_segment_intervals_m): {rerun_hint}")
    if list(derived.get("heldout_segment_arc_m", [])) != list(expected_heldout_segment_arc_m):
        raise SystemExit(f"{segments_json} is stale (heldout_segment_arc_m differs from configs/segments.yaml): {rerun_hint}")
    return derived["segment_buffer_m"]


def segment_labels_for_track(track, reference, segments_config: dict) -> np.ndarray:
    """Per source frame segment label, computed exactly as segments.main does."""
    arc_m, offset_m, heading_diff_deg = project_onto_reference(
        track.poses_enu[:, :2, 3], track.velocities_enu[:, :2], reference, segments_config["min_heading_speed_mps"])
    return assign_segments(arc_m, offset_m, heading_diff_deg, segments_config["heldout_segment_arc_m"],
                         segments_config["segment_buffer_m"], reference.loop_length_m,
                         segments_config["max_segment_offset_m"], segments_config["max_heading_diff_deg"])


def frames_needed(duration_s: float, target_hz: float) -> int:
    """Whole 5 Hz grid steps covering duration_s (rounded to 6 decimals first so 6.4 * 5.0 is 32, not 32.000000000000004)."""
    return int(np.ceil(round(duration_s * target_hz, ROUNDING_DECIMALS)))


def inside_native_span(query_timestamps_us: np.ndarray, span_start_us: int, span_end_us: int,
                       source_timestamps_us: np.ndarray, earliest_input_offset_s: float, history_seconds: float,
                       future_seconds: float) -> np.ndarray:
    """Boolean mask of queries whose every input frame and pose sample lies in [span_start_us, span_end_us].

    The span is the piece's native-rate time span (first to last of its 5 Hz frames before the drop). The earliest
    input frame is the nearest source frame at or before query + earliest_input_offset_s (it may fall up to one source
    period before the 5 Hz-based start); the history reaches query - history_seconds and the future query +
    future_seconds. Pose brackets of in-span sample times are in-span source frames, so these three bounds suffice.
    """
    target_us = query_timestamps_us + int(round(earliest_input_offset_s * MICROSECONDS_PER_SECOND))
    earliest_index = np.searchsorted(source_timestamps_us, target_us, side="right") - 1
    earliest_input_us = np.where(earliest_index >= 0, source_timestamps_us[np.maximum(earliest_index, 0)], span_start_us - 1)
    history_start_us = query_timestamps_us - int(round(history_seconds * MICROSECONDS_PER_SECOND))
    future_end_us = query_timestamps_us + int(round(future_seconds * MICROSECONDS_PER_SECOND))
    return (earliest_input_us >= span_start_us) & (history_start_us >= span_start_us) & (future_end_us <= span_end_us)


def build_labels(boreas_root: Path, processed_root: Path, weather_csv: Path, drives: dict, segments: dict, chunk_seconds: float,
                 target_hz: float, num_future_waypoints: int,
                 num_history_poses: int, trajectory_step_s: float, input_frame_offsets_s: list,
                 max_gap_periods: float, segments_config: dict,
                 camera_to_ego_of_drive: Callable[[str], np.ndarray] | None = None, roles: list | None = None,
                 recordings: list | None = None) -> None:
    """Write episodes.csv, labels.npz and frame_lists/<run_id>.npy under processed_root.

    `drives` is the role-keyed splits.yaml mapping {role: [recording ids]}, `segments` its per-recording segment overrides,
    `roles` and `recordings` optional filters (None = every one). Val roles (clear_val, snow_val) label whole recordings: all their chunks are val.

    A query frame is kept only if its piece (same-segment, gap-free, one chunk) holds the 2 s of past grid frames and the
    full 6.4 s of future grid frames, so the first frames_needed(past) and last frames_needed(future) frames of every
    piece are not queries. `camera_to_ego_of_drive(drive_id)` gives the drive's camera->ego transform (the CLI passes the calibrated one);
    None = waypoints.rotation_only_camera_to_ego() for every drive.
    """
    from boreas_cosmos_diffusion.boreas_io import load_camera_track  # deferred: keeps the pure functions pyboreas-free

    if camera_to_ego_of_drive is None:
        camera_to_ego_of_drive = lambda drive_id: rotation_only_camera_to_ego()  # noqa: E731  (test default only)
    past_seconds = max(-min(input_frame_offsets_s), (num_history_poses - 1) * trajectory_step_s)
    num_past = frames_needed(past_seconds, target_hz)
    num_future = frames_needed(num_future_waypoints * trajectory_step_s, target_hz)
    with open(weather_csv, newline="") as weather_file:
        weather_rows = {row["sequence"]: row for row in csv.DictReader(weather_file)}

    def track_of(drive_id):
        """Load one drive's camera track from the raw root."""
        return load_camera_track(boreas_root, SEQUENCE_PREFIX + drive_id)

    reference_track = track_of(segments_config["reference_drive"])
    reference = build_reference(reference_track.poses_enu[:, :2, 3], segments_config["reference_heading_lookahead_m"])
    episode_rows, per_frame, frame_lists = [], {name: [] for name in LABEL_ARRAYS}, {}
    assignments = resolve_recording_segments(drives, segments, roles)
    if recordings is not None:  # filtered after the role check above, which must see every role
        assignments = [assignment for assignment in assignments if assignment[1] in recordings]
    for drive_role, drive_id, segment_names in assignments:
        is_test = drive_role == TEST_DRIVE_ROLE
        weather, tags = weather_rows[drive_id]["weather"], weather_rows[drive_id]["tags"]
        track = track_of(drive_id)
        camera_to_ego = camera_to_ego_of_drive(drive_id)
        kept, kept_grid_indices = select_frames_by_rate(track.timestamps_us, target_hz)
        kept_timestamps = track.timestamps_us[kept]
        kept_segments = segment_labels_for_track(track, reference, segments_config)[kept]
        speeds = np.linalg.norm(track.velocities_enu[kept, :3], axis=1).astype(np.float32)
        # Only the role's segments: a non-test role never labels the held-out segment, so it yields no episode and no frame-list entry.
        pieces = make_pieces(kept_grid_indices, kept_segments, chunk_seconds, target_hz, max_gap_periods, num_future,
                             tuple(sorted(segment_names, reverse=True)), num_past)
        # Keep a query only if all its input frames and pose samples lie in its own piece's native-rate span.
        trimmed_pieces = []
        for piece in pieces:
            in_span = inside_native_span(
                kept_timestamps[piece.kept_positions], int(kept_timestamps[piece.span_first_position]),
                int(kept_timestamps[piece.span_last_position]), track.timestamps_us, min(input_frame_offsets_s),
                (num_history_poses - 1) * trajectory_step_s, num_future_waypoints * trajectory_step_s)
            if in_span.any():
                trimmed_pieces.append(replace(piece, kept_positions=piece.kept_positions[in_span]))
        pieces = trimmed_pieces
        if not pieces:
            raise ValueError(f"{drive_role} recording {drive_id} has no chunks on segments {segment_names} (check segments.yaml and the data)")
        drive_input_timestamps, drive_native_ranges = [], []
        for piece in pieces:
            if is_test:
                role, val_set = (ROLE_TEST_TRAIN_SEGMENT if piece.segment == LABEL_TRAIN else ROLE_TEST_HELDOUT_SEGMENT), ""
            elif drive_role in VAL_SET_BY_DRIVE_ROLE:
                role, val_set = ROLE_VAL, VAL_SET_BY_DRIVE_ROLE[drive_role]
            else:
                role, val_set = ROLE_TRAIN, ""
            episode_index = len(episode_rows)
            positions = piece.kept_positions
            episode_rows.append(dict(
                episode_index=episode_index, run_id=drive_id, weather=weather, tags=tags, segment=piece.segment,
                source=SOURCE_REAL, drive_role=drive_role, synth_weather="", trajectory_mode=TRAJECTORY_ORIGINAL, alpha="", role=role,
                val_set=val_set, chunk_index=piece.chunk_index, piece_index=piece.piece_index,
                num_frames=len(positions), first_timestamp_us=int(kept_timestamps[positions[0]]),
                last_timestamp_us=int(kept_timestamps[positions[-1]])))
            piece_labels = {name: [] for name in LABEL_ARRAYS}
            piece_input_indices = []
            for position in positions:
                source_index = int(kept[position])
                query_timestamp_us = int(track.timestamps_us[source_index])
                # Past-only: every offset is <= 0 (input_frame_indices raises otherwise), poses at/before the query.
                input_indices = input_frame_indices(track.timestamps_us, source_index, input_frame_offsets_s)
                history_xyz, history_rot = ego_history(track.poses_enu, track.timestamps_us, query_timestamp_us,
                                                       num_history_poses, trajectory_step_s, camera_to_ego)
                future_xyz, future_rot = future_trajectory(track.poses_enu, track.timestamps_us, query_timestamp_us,
                                                           num_future_waypoints, trajectory_step_s, camera_to_ego)
                piece_input_indices.append(input_indices)
                for name, value in (("input_frame_timestamps_us", track.timestamps_us[input_indices]),
                                    ("ego_history_xyz", history_xyz), ("ego_history_rot", history_rot),
                                    ("waypoints_xyz", future_xyz), ("waypoints_rot", future_rot)):
                    piece_labels[name].append(value)
            for name, values in piece_labels.items():
                if values:
                    per_frame[name].append(np.stack(values))
            per_frame["episode_index"].append(np.full(len(positions), episode_index, dtype=np.int64))
            per_frame["frame_index"].append(np.arange(len(positions), dtype=np.int64))
            per_frame["timestamp_us"].append(kept_timestamps[positions])
            per_frame["speed_mps"].append(speeds[positions])
            drive_input_timestamps.append(track.timestamps_us[np.concatenate(piece_input_indices)])
            # Continuous native-rate span of the piece: earliest input frame of its first query .. its last query.
            drive_native_ranges.append(track.timestamps_us[piece_input_indices[0].min():int(kept[positions[-1]]) + 1])
        frame_list_parts = list(drive_input_timestamps)
        if not is_test and weather == CLEAR_WEATHER:
            frame_list_parts += drive_native_ranges  # synthesis needs continuous native-rate video
        # A recording with two roles is visited twice: merge its frame lists.
        frame_lists.setdefault(drive_id, []).extend(frame_list_parts)
    processed_root.mkdir(parents=True, exist_ok=True)
    (processed_root / FRAME_LIST_DIR).mkdir(exist_ok=True)
    for drive_id, parts in frame_lists.items():
        np.save(processed_root / FRAME_LIST_DIR / f"{drive_id}.npy", np.unique(np.concatenate(parts)).astype(np.int64))
    with open(processed_root / "episodes.csv", "w", newline="") as episodes_file:
        writer = csv.DictWriter(episodes_file, fieldnames=EPISODE_COLUMNS)
        writer.writeheader()
        writer.writerows(episode_rows)
    np.savez(processed_root / "labels.npz", **{name: np.concatenate(chunks) for name, chunks in per_frame.items()})


def write_deterministic_npz(path: Path, arrays: dict) -> None:
    """Write an uncompressed .npz (np.load-compatible) whose bytes depend only on the arrays, not on the clock."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        for name, array in arrays.items():
            with archive.open(zipfile.ZipInfo(name + NPY_SUFFIX, date_time=ZIP_FIXED_DATE_TIME), "w", force_zip64=ZIP64_FOR_LARGE_ARRAYS) as member:
                np.lib.format.write_array(member, np.ascontiguousarray(array), allow_pickle=False)


def plan_set(processed_root: Path, episode_rows: list, labels: dict, frame_dir_by_episode: dict | None = None) -> dict:
    """Pure plan of one set: its labels, manifest records and unique frame paths, in label-row order.

    label_row of a record is the row inside the set's own labels.npz (the global rows are re-indexed). Raises
    FileNotFoundError naming the count and the first missing source frame. Frames sit in frames/<run_id>/ unless
    `frame_dir_by_episode` (episode_index -> dir relative to the processed root, synthetic episodes) says otherwise.
    """
    frame_dir_by_episode = frame_dir_by_episode or {}
    run_of_episode = {int(row["episode_index"]): row["run_id"] for row in episode_rows}
    label_rows = np.flatnonzero(np.isin(labels["episode_index"], list(run_of_episode)))
    set_labels = {name: labels[name][label_rows] for name in LABEL_ARRAYS}
    records, frame_paths = [], set()
    for set_row in range(len(label_rows)):
        run_id = run_of_episode[int(set_labels["episode_index"][set_row])]
        input_timestamps_us = [int(timestamp_us) for timestamp_us in set_labels["input_frame_timestamps_us"][set_row]]
        frame_dir = frame_dir_by_episode.get(int(set_labels["episode_index"][set_row]), f"{FRAMES_DIR_NAME}/{run_id}")
        relative_paths = [f"{frame_dir}/{timestamp_us}{FRAME_SUFFIX}" for timestamp_us in input_timestamps_us]
        frame_paths.update(relative_paths)
        records.append(dict(run_id=run_id, episode_index=int(set_labels["episode_index"][set_row]),
                            timestamp_us=int(set_labels["timestamp_us"][set_row]), frame_paths=relative_paths,
                            frame_timestamps_us=input_timestamps_us, label_row=set_row))
    missing = sorted(path for path in frame_paths if not (processed_root / path).is_file())
    if missing:
        raise FileNotFoundError(f"{len(missing)} source frames missing, first: {processed_root / missing[0]}")
    return dict(labels=set_labels, records=records, frame_paths=sorted(frame_paths), episode_rows=episode_rows)


def write_set(processed_root: Path, set_name: str, plan: dict, recording_spans_us: dict) -> None:
    """Build the set in a staging dir (frames as HARD links, never copies or symlinks), then replace the old set.

    A failed link (e.g. EXDEV across devices) raises: copying would fill the disk, and the adapter
    refuses symlinks that leave the dataset dir.
    """
    staging_dir = processed_root / (set_name + STAGING_SUFFIX)
    shutil.rmtree(staging_dir, ignore_errors=True)
    for relative_path in plan["frame_paths"]:
        (staging_dir / relative_path).parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(processed_root / relative_path, staging_dir / relative_path)
        except OSError as error:
            raise RuntimeError(f"hard link of {relative_path} into {staging_dir} failed (no copy fallback): {error}") from error
    (staging_dir / MANIFEST_NAME).write_text("".join(json.dumps(record, sort_keys=True) + "\n" for record in plan["records"]))
    write_deterministic_npz(staging_dir / LABELS_NAME, plan["labels"])
    with open(staging_dir / EPISODES_NAME, "w", newline="") as episodes_file:
        writer = csv.DictWriter(episodes_file, fieldnames=EPISODE_COLUMNS)
        writer.writeheader()
        writer.writerows(plan["episode_rows"])
    (staging_dir / RECORDINGS_NAME).write_text(json.dumps(recording_spans_us, sort_keys=True, indent=2) + "\n")
    shutil.rmtree(processed_root / set_name, ignore_errors=True)
    staging_dir.rename(processed_root / set_name)


def assemble_real_sets(processed_root: Path, boreas_root: Path, drive_roles: list | None = None, synthetic_settings: dict | None = None) -> list:
    """Write data/processed/trainval/ (train+val rows) and data/processed/test/ from labels stage output, each only if it has rows.

    `drive_roles` filters episodes by their splits.yaml drive_role (None = all). Returns the set names written.
    A set without rows is left as it is on disk, never replaced by an empty one; SystemExit if neither set has rows.
    Real snow_synth_source originals are synthesis sources only and never enter a set. With `synthetic_settings`
    (keyword arguments of synthetic_assembly.build_synthetic_episodes minus the data) the synthetic twins of every accepted
    rendered clip join trainval/ (indices after the real ones) and the real + synthetic rows are also written to
    <processed_root>/episodes_all.csv; the real episodes.csv and labels.npz are inputs and never rewritten.
    """
    from boreas_cosmos_diffusion.boreas_io import load_camera_track  # deferred: keeps the pure functions pyboreas-free

    with open(processed_root / EPISODES_NAME, newline="") as episodes_file:
        real_rows = [row for row in csv.DictReader(episodes_file) if row["source"] == SOURCE_REAL]
    episode_rows = [row for row in real_rows if (drive_roles is None or row["drive_role"] in drive_roles)
                    and row["drive_role"] != SYNTHESIS_SOURCE_DRIVE_ROLE]
    with np.load(processed_root / LABELS_NAME) as labels_file:
        labels = {name: labels_file[name] for name in LABEL_ARRAYS}
    frame_dir_by_episode = {}
    if synthetic_settings is not None:
        synthetic = build_synthetic_episodes(processed_root, real_rows, labels, **synthetic_settings)
        print(f"synthetic assembly: {len(synthetic.episode_rows)} episodes, {synthetic.dropped_query_count} queries dropped by the one-render rule")
        episode_rows = episode_rows + synthetic.episode_rows
        frame_dir_by_episode = synthetic.frame_dir_by_episode
        labels = {name: np.concatenate([labels[name], synthetic.labels[name]]) for name in LABEL_ARRAYS}
        with open(processed_root / EPISODES_ALL_NAME, "w", newline="") as all_file:
            writer = csv.DictWriter(all_file, fieldnames=EPISODE_COLUMNS)
            writer.writeheader()
            writer.writerows(real_rows + synthetic.episode_rows)
    unknown_roles = sorted({row["role"] for row in episode_rows} - set(TRAINVAL_ROLES) - set(TEST_ROLES))
    if unknown_roles:  # e.g. an old role name left in episodes.csv: refuse instead of silently dropping the test set
        raise ValueError(f"episodes.csv roles not assignable to trainval/ or test/: {unknown_roles}")
    plans = {}
    for set_name, roles in ((TRAINVAL_DIR_NAME, TRAINVAL_ROLES), (TEST_DIR_NAME, TEST_ROLES)):
        set_rows = [row for row in episode_rows if row["role"] in roles]
        if set_rows:
            plans[set_name] = plan_set(processed_root, set_rows, labels, frame_dir_by_episode)
    if not plans:
        raise SystemExit(f"assemble: no episodes for drive roles {drive_roles}; existing sets are left as they are")
    for set_name, plan in plans.items():
        spans_us = {}
        for run_id in sorted({record["run_id"] for record in plan["records"]}):
            timestamps_us = load_camera_track(boreas_root, SEQUENCE_PREFIX + run_id).timestamps_us
            spans_us[run_id] = [int(timestamps_us[0]), int(timestamps_us[-1])]
        write_set(processed_root, set_name, plan, spans_us)
    return list(plans)


def calibrated_camera_to_ego_of(boreas_root: Path, thresholds: dict, preprocess: dict) -> Callable[[str], np.ndarray]:
    """Return drive_id -> calibrated, heading-aligned camera->ego transform, computed once per drive.

    `thresholds` = data_prep.yaml `visual_check`, `preprocess` = its `preprocess` (heading-bias settings).
    """
    from boreas_cosmos_diffusion.visual_check import aligned_camera_to_ego  # deferred: pulls in matplotlib/pyboreas

    cache: dict[str, np.ndarray] = {}

    def camera_to_ego_of_drive(drive_id: str) -> np.ndarray:
        """Load (once) and return the drive's transform."""
        if drive_id not in cache:
            cache[drive_id], _ = aligned_camera_to_ego(
                boreas_root, SEQUENCE_PREFIX + drive_id, thresholds, preprocess["num_future_waypoints"],
                preprocess["trajectory_step_s"], preprocess["target_hz"])
        return cache[drive_id]

    return camera_to_ego_of_drive


def main(argv=None) -> None:
    """CLI: `--stage labels` reads configs/ and writes data/processed/{episodes.csv,labels.npz}."""
    parser = argparse.ArgumentParser(description="Data preparation")
    parser.add_argument("--stage", choices=["labels", "assemble"], required=True)
    parser.add_argument("--boreas-root", type=Path, default=None)
    parser.add_argument("--processed-root", type=Path, default=None)
    parser.add_argument("--roles", nargs="+", default=None, help="label only these splits.yaml roles (default: every role)")
    parser.add_argument("--recordings", nargs="+", default=None, help="label only these recordings (needs a separate --processed-root)")
    parser.add_argument("--real-only", action="store_true", help="assemble without synthetic twins (needs a separate --processed-root)")
    args = parser.parse_args(argv)
    data_prep = yaml.safe_load((CONFIG_DIR / "data_prep.yaml").read_text())
    if args.recordings and args.stage == "assemble":
        parser.error("--recordings applies to --stage labels only")
    if args.recordings or args.real_only:  # both write a partial episode table, which must never replace the training one
        default_root = REPO_ROOT / data_prep["preprocess"]["processed_root"]
        given_root = args.processed_root
        # samefile also catches a differently-cased spelling on a case-insensitive disk
        if given_root is None or default_root.resolve() in (given_root.resolve(), *given_root.resolve().parents) or (
                given_root.exists() and default_root.exists() and given_root.samefile(default_root)):
            raise SystemExit(f"--recordings / --real-only need a separate --processed-root, not {default_root}")
    if args.stage == "assemble":
        preprocess = data_prep["preprocess"]
        synthetic_settings = None if args.real_only else dict(
            synthetic_config=yaml.safe_load((CONFIG_DIR / "synthetic.yaml").read_text()),
            trajectory_config=yaml.safe_load((CONFIG_DIR / "trajectory.yaml").read_text()),
            preprocess_config=preprocess, step_s=preprocess["trajectory_step_s"])
        assemble_real_sets(args.processed_root or REPO_ROOT / preprocess["processed_root"],
                           args.boreas_root or REPO_ROOT / data_prep["download"]["raw_root"], args.roles, synthetic_settings)
        return
    splits = yaml.safe_load((CONFIG_DIR / "splits.yaml").read_text())
    unknown_roles = sorted(set(args.roles or []) - set(splits["drives"]))
    if unknown_roles:
        raise SystemExit(f"--roles: not in configs/splits.yaml drives: {unknown_roles}")
    if args.recordings:
        role_recordings = {recording for role, recording_ids in splits["drives"].items() if args.roles is None or role in args.roles for recording in recording_ids}
        unknown_recordings = sorted(set(args.recordings) - role_recordings)
        if unknown_recordings:
            raise SystemExit(f"--recordings: not among the recordings of the selected roles: {unknown_recordings}")
    segments_config = yaml.safe_load((CONFIG_DIR / "segments.yaml").read_text())
    missing = [key for key in REQUIRED_SEGMENTS_KEYS if segments_config.get(key) is None]
    if missing:
        raise SystemExit(f"configs/segments.yaml: unset (null) keys, set them first: {missing}")
    segments_config["segment_buffer_m"] = read_segment_buffer_m(
        (args.processed_root or REPO_ROOT / data_prep["preprocess"]["processed_root"]) / SEGMENTS_JSON_NAME,
        segments_config["heldout_segment_arc_m"])
    preprocess = data_prep["preprocess"]
    boreas_root = args.boreas_root or REPO_ROOT / data_prep["download"]["raw_root"]
    build_labels(
        boreas_root=boreas_root,
        processed_root=args.processed_root or REPO_ROOT / preprocess["processed_root"], weather_csv=WEATHER_CSV,
        drives=splits["drives"], segments=splits.get("segments", {}), roles=args.roles, recordings=args.recordings,
        chunk_seconds=splits["chunk_seconds"], target_hz=preprocess["target_hz"],
        num_future_waypoints=preprocess["num_future_waypoints"], num_history_poses=preprocess["num_history_poses"],
        trajectory_step_s=preprocess["trajectory_step_s"], input_frame_offsets_s=preprocess["input_frame_offsets_s"],
        max_gap_periods=preprocess["max_gap_periods"],
        segments_config=segments_config, camera_to_ego_of_drive=calibrated_camera_to_ego_of(boreas_root, data_prep["visual_check"], preprocess))


if __name__ == "__main__":
    main()
