"""Train / held-out segment assignment by arc-length projection onto a reference loop.

The reference path is the clear train drive's camera positions in float64 local metres (relative to its first
sample). Every drive's frames are projected onto it (nearest reference sample) to get an arc length; the held-out segment
is a fixed arc interval from `configs/segments.yaml` kept whole; the train segment is every other arc farther than segment_buffer_m from it. Pose is used only here, for labels.
The reference heading comes from path geometry and a frame's heading from its ENU velocity direction, never from
CSV Euler angles (gimbal lock).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

LABEL_HELDOUT = "heldout_segment"
LABEL_TRAIN = "train_segment"
LABEL_BUFFER = "buffer"
LABEL_OFF_SEGMENT = "off_segment"
# Rows of the (frames x reference) squared-distance matrix computed at once (bounds memory at chunk x M floats).
PROJECTION_CHUNK_ROWS = 512
DEFAULT_OUTPUT = Path("data/processed/segments.json")
SEGMENTS_CONFIG = Path("configs/segments.yaml")
SPLITS_CONFIG = Path("configs/splits.yaml")
DATA_PREP_CONFIG = Path("configs/data_prep.yaml")
# segment_buffer_m is derived (buffer_metres_from_speeds), so the yaml keys it comes from are required instead.
REQUIRED_CONFIG_KEYS = ("heldout_segment_arc_m", "camera_sight_seconds",
                        "max_segment_offset_m", "max_heading_diff_deg", "min_heading_speed_mps",
                        "reference_heading_lookahead_m", "reference_drive")
P95_PERCENT = 95.0  # percentile of the speed bound (95th-percentile clear_train speed)


@dataclass(frozen=True)
class Reference:
    """Reference loop: float64 local xy (M,2), cumulative arc length (M,), heading (M,) rad, closed-loop length."""

    xy_local_m: np.ndarray
    arc_m: np.ndarray
    heading_rad: np.ndarray
    origin_enu_m: np.ndarray
    loop_length_m: float


def _heading_rad(velocity_xy: np.ndarray) -> np.ndarray:
    """Heading angle of the ENU velocity direction, atan2(north, east)."""
    return np.arctan2(velocity_xy[:, 1], velocity_xy[:, 0])


def _path_heading_rad(local_xy: np.ndarray, arc_m: np.ndarray, loop_length_m: float,
                      reference_heading_lookahead_m: float) -> np.ndarray:
    """Heading of the path at each sample: direction to the first sample >= reference_heading_lookahead_m further
    along the closed path (the first sample is appended at arc = loop length so the end of the path wraps)."""
    closed_xy = np.vstack([local_xy, local_xy[:1]])
    closed_arc_m = np.append(arc_m, loop_length_m)
    # Zero-length steps (stopped vehicle) share one arc value, so the look-ahead lands beyond them.
    ahead_index = np.minimum(np.searchsorted(closed_arc_m, arc_m + reference_heading_lookahead_m),
                             len(closed_xy) - 1)
    step = closed_xy[ahead_index] - local_xy
    return np.arctan2(step[:, 1], step[:, 0])


def build_reference(positions_enu_xy: np.ndarray, reference_heading_lookahead_m: float) -> Reference:
    """Build the reference from the clear train drive's ENU (east, north) positions.

    Local metres = ENU minus the FIRST sample, subtracted in float64 (the allowed localisation). Arc length is the
    cumulative sum of segment lengths; the loop length adds the closing segment last -> first. Heading is from path
    geometry (not velocity), so stopped stretches of the reference still have a heading.
    """
    positions = np.asarray(positions_enu_xy, dtype=np.float64)
    origin = positions[0].copy()
    local = positions - origin
    segment_m = np.linalg.norm(np.diff(local, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(segment_m)])
    closing_m = float(np.linalg.norm(local[0] - local[-1]))
    loop_length_m = float(arc[-1] + closing_m)
    return Reference(local, arc, _path_heading_rad(local, arc, loop_length_m, reference_heading_lookahead_m), origin, loop_length_m)


def project_onto_reference(frame_xy_enu: np.ndarray, frame_velocity_xy: np.ndarray, reference: Reference,
                           min_heading_speed_mps: float):
    """Project frames onto the nearest reference sample (vectorised, chunked).

    Returns (arc_m, offset_m, heading_diff_deg). heading_diff_deg is the absolute wrapped angle between the frame's
    velocity heading and the reference heading at the nearest sample (NaN where the frame is slower than
    min_heading_speed_mps, i.e. heading unknown: the velocity direction is noise for a stopped vehicle).
    """
    local = np.asarray(frame_xy_enu, dtype=np.float64) - reference.origin_enu_m
    nearest = np.empty(len(local), dtype=np.int64)
    offset = np.empty(len(local), dtype=np.float64)
    for start_row in range(0, len(local), PROJECTION_CHUNK_ROWS):
        block = local[start_row:start_row + PROJECTION_CHUNK_ROWS]
        # Squared distance of every block point to every reference sample, then the argmin per point.
        sq_dist = ((block[:, None, :] - reference.xy_local_m[None, :, :]) ** 2).sum(axis=2)
        block_nearest = sq_dist.argmin(axis=1)
        nearest[start_row:start_row + len(block)] = block_nearest
        offset[start_row:start_row + len(block)] = np.sqrt(sq_dist[np.arange(len(block)), block_nearest])
    velocity = np.asarray(frame_velocity_xy, dtype=np.float64)
    # Wrap the angle difference into [-pi, pi] via atan2(sin, cos), then take the magnitude in degrees.
    delta = _heading_rad(velocity) - reference.heading_rad[nearest]
    heading_diff_deg = np.degrees(np.abs(np.arctan2(np.sin(delta), np.cos(delta))))
    heading_diff_deg[np.linalg.norm(velocity, axis=1) < min_heading_speed_mps] = np.nan
    return reference.arc_m[nearest], offset, heading_diff_deg


def _circular_distance(arc_m, point_m, loop_length_m):
    """Distance along a closed loop between arc positions (handles wrap-around)."""
    raw = np.abs(arc_m - point_m)
    return np.minimum(raw, loop_length_m - raw)


def assign_segments(arc_m, offset_m, heading_diff_deg, heldout_segment_arc_m, segment_buffer_m,
                  loop_length_m, max_segment_offset_m, max_heading_diff_deg) -> np.ndarray:
    """Label each frame train_segment, heldout_segment, buffer or off_segment (object array of str).

    off_segment: offset > max_segment_offset_m or heading difference > max_heading_diff_deg (NaN heading passes).
    Otherwise the held-out segment is the fixed interval [heldout_segment_arc_m[0], heldout_segment_arc_m[1]), kept whole. Every other frame is train_segment when
    its circular arc distance to the nearer held-out edge is >= segment_buffer_m, else `buffer` (so the buffer sits only on
    the train side of both joins, including across the loop wrap).
    """
    arc_m = np.asarray(arc_m)
    in_heldout = (arc_m >= heldout_segment_arc_m[0]) & (arc_m < heldout_segment_arc_m[1])
    # Circular distance to the nearer held-out edge; frames outside it at least segment_buffer_m away are train_segment.
    edge_distance_m = np.minimum(_circular_distance(arc_m, heldout_segment_arc_m[0], loop_length_m),
                                 _circular_distance(arc_m, heldout_segment_arc_m[1], loop_length_m))
    labels = np.full(arc_m.shape, LABEL_BUFFER, dtype=object)
    labels[~in_heldout & (edge_distance_m >= segment_buffer_m)] = LABEL_TRAIN
    labels[in_heldout] = LABEL_HELDOUT
    off_segment = (np.asarray(offset_m) > max_segment_offset_m) | (np.nan_to_num(heading_diff_deg) > max_heading_diff_deg)
    labels[off_segment] = LABEL_OFF_SEGMENT
    return labels


def train_segment_intervals(heldout_segment_arc_m, segment_buffer_m, loop_length_m) -> list:
    """Arc intervals [start_m, end_m) of the train segment on the reference loop: the loop minus the held-out segment and a buffer each side.

    Unwrapped, the train segment runs from the held-out segment's end + buffer to the held-out segment's start + loop length - buffer; it is split at the loop length
    when it crosses the wrap, giving one or two intervals (none if the buffers consume the whole remainder).
    """
    start_m = heldout_segment_arc_m[1] + segment_buffer_m
    end_m = heldout_segment_arc_m[0] - segment_buffer_m + loop_length_m
    if start_m >= end_m:
        return []
    if end_m <= loop_length_m:
        return [[start_m, end_m]]
    if start_m >= loop_length_m:
        return [[start_m - loop_length_m, end_m - loop_length_m]]
    return [[start_m, loop_length_m], [0.0, end_m - loop_length_m]]


def buffer_metres_from_speeds(speeds_mps, horizon_seconds, sight_seconds) -> dict:
    """Segment buffer in metres from driving speeds.

    buffer_m = horizon_seconds x p95(speed) + sight_seconds x median(speed): a sample's past plus future window,
    driven fast, plus how far the camera sees. It is the minimum gap so no held-out-segment test frame's input or label window,
    nor camera sight, reaches a trained frame.
    Returns buffer_m, median_speed_mps, p95_speed_mps, sight_m, lower_bound_m (equal to buffer_m).
    """
    speeds = np.asarray(speeds_mps, dtype=np.float64)
    median_speed_mps = float(np.median(speeds))
    p95_speed_mps = float(np.percentile(speeds, P95_PERCENT))
    sight_m = sight_seconds * median_speed_mps
    lower_bound_m = horizon_seconds * p95_speed_mps + sight_m
    return {"buffer_m": lower_bound_m, "median_speed_mps": median_speed_mps, "p95_speed_mps": p95_speed_mps,
            "sight_m": sight_m, "lower_bound_m": lower_bound_m}


def segment_fractions(labels: np.ndarray) -> dict:
    """Fraction of frames per label (all four labels always present)."""
    return {label: float(np.mean(labels == label)) if len(labels) else 0.0
            for label in (LABEL_HELDOUT, LABEL_TRAIN, LABEL_BUFFER, LABEL_OFF_SEGMENT)}


def main(argv=None) -> None:
    """CLI: write segments.json (reference path, intervals, derived buffer, per-drive fractions) for every role drive."""
    from boreas_cosmos_diffusion.boreas_io import load_camera_track  # deferred: keeps the pure functions pyboreas-free

    parser = argparse.ArgumentParser(description="Assign train/held-out/buffer/off_segment and write segments.json")
    parser.add_argument("--boreas-root", type=Path, default=Path("data/raw/boreas"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--segments-config", type=Path, default=SEGMENTS_CONFIG)
    parser.add_argument("--splits-config", type=Path, default=SPLITS_CONFIG)
    parser.add_argument("--data-prep-config", type=Path, default=DATA_PREP_CONFIG)
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.segments_config.read_text())
    missing = [key for key in REQUIRED_CONFIG_KEYS if config.get(key) is None]
    if missing:
        raise SystemExit(f"{args.segments_config}: unset (null) keys, set them first: {missing}")
    splits = yaml.safe_load(args.splits_config.read_text())
    # Every recording of every role once (2021-01-26-11-22 has two roles), minus the excluded ones, in file order.
    drive_ids = [drive_id for drive_id in dict.fromkeys(
        drive_id for group in splits["drives"].values() for drive_id in group) if drive_id not in splits["excluded"]]
    preprocess = yaml.safe_load(args.data_prep_config.read_text())["preprocess"]
    # Past window = the earliest input-frame offset; future window = the label horizon (2 s + 6.4 s).
    horizon_seconds = (-min(preprocess["input_frame_offsets_s"])
                       + preprocess["num_future_waypoints"] * preprocess["trajectory_step_s"])

    def track_of(drive_id):
        return load_camera_track(args.boreas_root, f"boreas-{drive_id}")

    # Buffer metres from the clear_train recordings' pose speeds, before any label exists (train drives only).
    clear_train_speeds_mps = np.concatenate([np.linalg.norm(track_of(drive_id).velocities_enu[:, :3], axis=1)
                                    for drive_id in splits["drives"]["clear_train"]])
    buffer = buffer_metres_from_speeds(clear_train_speeds_mps, horizon_seconds, config["camera_sight_seconds"])
    reference_track = track_of(config["reference_drive"])
    reference = build_reference(reference_track.poses_enu[:, :2, 3], config["reference_heading_lookahead_m"])
    fractions = {}
    for drive_id in drive_ids:
        track = track_of(drive_id)
        arc_m, offset_m, heading_diff_deg = project_onto_reference(
            track.poses_enu[:, :2, 3], track.velocities_enu[:, :2], reference, config["min_heading_speed_mps"])
        labels = assign_segments(arc_m, offset_m, heading_diff_deg, config["heldout_segment_arc_m"], buffer["buffer_m"],
                               reference.loop_length_m, config["max_segment_offset_m"], config["max_heading_diff_deg"])
        fractions[drive_id] = segment_fractions(labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "reference_drive": config["reference_drive"],
        "origin_enu_m": reference.origin_enu_m.tolist(),
        "reference_xy_local_m": reference.xy_local_m.tolist(),
        "reference_arc_m": reference.arc_m.tolist(),
        "loop_length_m": reference.loop_length_m,
        "heldout_segment_arc_m": config["heldout_segment_arc_m"],
        "segment_buffer_m": buffer["buffer_m"],
        "train_segment_intervals_m": train_segment_intervals(config["heldout_segment_arc_m"], buffer["buffer_m"],
                                                     reference.loop_length_m),
        "segment_buffer_derivation": {**buffer, "horizon_seconds": horizon_seconds,
                                    "sight_seconds": config["camera_sight_seconds"]},
        "fraction_per_segment": fractions,
    }))


if __name__ == "__main__":
    main()
