"""Pooled synthetic-snow clip plan, prompt assignment and synthesis to-do. No generator calls.

CLI: `python -m boreas_cosmos_diffusion.synthesize plan --processed-root P --out plan.json`.
"""
import argparse
import csv
import json
import zlib
from pathlib import Path

import numpy as np
import yaml

from boreas_cosmos_diffusion.data_prep import FRAME_LIST_DIR
from boreas_cosmos_diffusion.segments import LABEL_TRAIN
from boreas_cosmos_diffusion.splits import VAL_CLEAR_DRIVE_ROLE

SYNTH_SOURCE_DRIVE_ROLE = "snow_synth_source"
# snow_synth_source clips are the stage-2 synthesis source; clear_val clips give the val_sim_snow twins.
ALLOWED_DRIVE_ROLES = frozenset({SYNTH_SOURCE_DRIVE_ROLE, VAL_CLEAR_DRIVE_ROLE})
# only train-segment frames are ever synthesized.
REQUIRED_SEGMENT = LABEL_TRAIN
# Registry statuses a rendered pair may be kept under, best first; rejected pairs are never kept (gate2_status column).
KEEP_STATUS_ORDER = ("accepted", "pending")
REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
SEQUENCE_PREFIX = "boreas-"  # pyboreas folder naming
MICROSECONDS_PER_SECOND = 1_000_000


def _largest_remainder_quota(weights, total):
    """Split `total` clips over prompts proportionally to `weights`: floor shares, then extras to the largest remainders."""
    weight_sum = sum(weights.values())
    shares = {key: total * weight / weight_sum for key, weight in weights.items()}
    quota = {key: int(share) for key, share in shares.items()}
    by_remainder = sorted(shares, key=lambda key: (-(shares[key] - quota[key]), key))
    for key in by_remainder[: total - sum(quota.values())]:
        quota[key] += 1
    return quota


def assign_prompts(clips, prompt_mix, seed, existing_rows=()):
    """Give each clip one prompt: per-drive weight-proportional quota, sticky to rendered pairs, spread along arc, seeded.

    clips: dicts {run_id, chunk_index, drive_role, segment, arc_m}. prompt_mix: {prompt_key: weight} (weight <= 0 = unused).
    existing_rows: clips.csv rows. A clip keeps an already-rendered prompt if it is still in the mix and the drive's quota
    for it is not full (accepted rows first, then pending, never rejected), so a mix change renders only missing pairs.
    The other clips take the remaining quotas by an arc-spread interleave: prompt p with r_p slots puts its j-th item at
    key (j + u_p) / r_p, u_p ~ U(0,1) from an rng derived per drive (crc32 of run_id), so other drives never move.
    Returns the clips with `prompt_key` added, ordered by (run_id, arc_m, chunk_index).
    """
    for clip in clips:
        if clip["drive_role"] not in ALLOWED_DRIVE_ROLES or clip["segment"] != REQUIRED_SEGMENT:
            raise ValueError(f"clip not allowed for synthesis: {clip}")
    weights = {key: weight for key, weight in sorted(prompt_mix.items()) if weight > 0}
    if not weights:
        raise ValueError("prompt_mix has no prompt with a positive weight")
    assigned = []
    for run_id in sorted({clip["run_id"] for clip in clips}):
        drive_clips = sorted((clip for clip in clips if clip["run_id"] == run_id),
                             key=lambda clip: (clip["arc_m"], clip["chunk_index"]))
        remaining = _largest_remainder_quota(weights, len(drive_clips))
        kept = {}
        drive_rows = sorted((row for row in existing_rows if row["source_run"] == run_id), key=lambda row: row["prompt_key"])
        for status in KEEP_STATUS_ORDER:
            for clip in drive_clips:
                if clip["chunk_index"] in kept:
                    continue
                for row in drive_rows:
                    if (int(row["chunk_index"]) == clip["chunk_index"]
                            and row.get("gate2_status") == status and remaining.get(row["prompt_key"], 0) > 0):
                        kept[clip["chunk_index"]] = row["prompt_key"]
                        remaining[row["prompt_key"]] -= 1
                        break
        rng = np.random.default_rng([seed, zlib.crc32(run_id.encode())])
        keyed = []
        for prompt_key in weights:
            offset = rng.random()
            keyed += [((item_index + offset) / remaining[prompt_key], prompt_key) for item_index in range(remaining[prompt_key])]
        keyed.sort()
        fill = iter(prompt_key for _, prompt_key in keyed)
        assigned += [dict(clip, prompt_key=kept.get(clip["chunk_index"]) or next(fill)) for clip in drive_clips]
    return assigned


def read_clips_registry(path):
    """Read clips.csv into a list of row dicts; a missing file means no rows."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def plan_source_clips(episode_rows, frame_timestamps_by_run, clip_frames, max_gap_us, input_window_us):
    """Cut each episode's native-frame window into fixed-length clips; returns (clips, dropped_runs).

    episode_rows: dicts {run_id, chunk_index, piece_index, drive_role, segment, first_timestamp_us, last_timestamp_us}.
    The window of an episode is its native frames from first_timestamp_us - input_window_us to last_timestamp_us. The window
    is split into contiguous runs (no step > max_gap_us), each run into clips of exactly clip_frames frames; the last clip
    of a run is shifted back to end on the run's last frame. A run shorter than clip_frames is dropped (returned in
    dropped_runs as {clip_prefix, num_frames}). Each timestamp is owned by the first clip covering it (`owned_timestamps_us`).
    Raises ValueError for an episode that is not an allowed role on the train segment.
    """
    clips, dropped_runs = [], []
    for episode in episode_rows:
        if episode["drive_role"] not in ALLOWED_DRIVE_ROLES or episode["segment"] != REQUIRED_SEGMENT:
            raise ValueError(f"episode not allowed for synthesis: {episode}")
        frames = np.asarray(frame_timestamps_by_run[episode["run_id"]], dtype=np.int64)
        window_start_us = int(episode["first_timestamp_us"]) - input_window_us
        window = frames[(frames >= window_start_us) & (frames <= int(episode["last_timestamp_us"]))]
        # A new contiguous run starts after every step larger than max_gap_us.
        run_starts = np.concatenate([[0], np.flatnonzero(np.diff(window) > max_gap_us) + 1, [len(window)]])
        clip_prefix = f"{episode['run_id']}_c{episode['chunk_index']}_p{episode['piece_index']}"
        clip_number = 0
        for run_begin, run_end in zip(run_starts[:-1], run_starts[1:]):
            run_frames = window[run_begin:run_end]
            if len(run_frames) < clip_frames:
                if len(run_frames) == 0:
                    continue
                dropped_runs.append({"clip_prefix": clip_prefix, "num_frames": int(len(run_frames))})
                continue
            clip_begins = list(range(0, len(run_frames) - clip_frames + 1, clip_frames))
            if clip_begins[-1] + clip_frames < len(run_frames):
                clip_begins.append(len(run_frames) - clip_frames)  # shifted back to end on the run's last frame
            already_owned = 0  # frames of the run covered by earlier clips
            for clip_begin in clip_begins:
                clip_timestamps = run_frames[clip_begin:clip_begin + clip_frames]
                clips.append({
                    "clip_id": f"{clip_prefix}_k{clip_number}", "run_id": episode["run_id"],
                    "chunk_index": int(episode["chunk_index"]), "piece_index": int(episode["piece_index"]),
                    "drive_role": episode["drive_role"], "segment": episode["segment"],
                    "timestamps_us": clip_timestamps.tolist(),
                    "owned_timestamps_us": run_frames[already_owned:clip_begin + clip_frames].tolist()})
                already_owned = clip_begin + clip_frames
                clip_number += 1
    return clips, dropped_runs


def build_plan(episode_rows, frame_timestamps_by_run, arc_by_run_timestamp, clip_frames, max_gap_us, input_window_us,
               prompt_mix, seed, registry_rows):
    """Plan clips, give each chunk one prompt (clips inherit it) and list the clips still to render.

    arc_by_run_timestamp: {run_id: {timestamp_us: arc_m}}; a chunk's arc_m is its first frame's arc.
    todo = one {clip_id, prompt_key} per clip whose (clip_id, prompt_key) is not a registry row.
    """
    clips, dropped_runs = plan_source_clips(episode_rows, frame_timestamps_by_run, clip_frames, max_gap_us, input_window_us)
    chunk_stamps = {}
    for clip in clips:
        chunk_stamps.setdefault((clip["run_id"], clip["chunk_index"]), (clip, []))[1].extend(clip["timestamps_us"])
    chunks = [{"run_id": run_id, "chunk_index": chunk_index, "drive_role": first_clip["drive_role"],
               "segment": first_clip["segment"],
               "arc_m": float(arc_by_run_timestamp[run_id][stamps[0]])}  # first frame, not the mean: the loop wraps at arc 0
              for (run_id, chunk_index), (first_clip, stamps) in chunk_stamps.items()]
    prompt_of_chunk = {(chunk["run_id"], chunk["chunk_index"]): chunk["prompt_key"]
                       for chunk in assign_prompts(chunks, prompt_mix, seed, registry_rows)}
    rendered = {(row.get("clip_id"), row["prompt_key"]) for row in registry_rows}
    todo = []
    for clip in clips:
        clip["prompt_key"] = prompt_of_chunk[(clip["run_id"], clip["chunk_index"])]
        if (clip["clip_id"], clip["prompt_key"]) not in rendered:
            todo.append({"clip_id": clip["clip_id"], "prompt_key": clip["prompt_key"]})
    return {"clips": clips, "todo": todo, "dropped_runs": dropped_runs}


def _read_episode_rows(episodes_csv):
    """Read episodes.csv rows of allowed synthesis roles, ints parsed (other roles are not synthesis sources)."""
    with open(episodes_csv, newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["drive_role"] in ALLOWED_DRIVE_ROLES]
    for row in rows:
        for key in ("chunk_index", "piece_index", "first_timestamp_us", "last_timestamp_us"):
            row[key] = int(row[key])
    return rows


def _arc_by_timestamp(run_ids, frame_timestamps_by_run, boreas_root, segments_config):
    """Arc position (m) along the reference loop of every native frame of each run, via the segments machinery."""
    from boreas_cosmos_diffusion.boreas_io import load_camera_track  # deferred: keeps the pure functions pyboreas-free
    from boreas_cosmos_diffusion.segments import build_reference, project_onto_reference

    reference_track = load_camera_track(boreas_root, SEQUENCE_PREFIX + segments_config["reference_drive"])
    reference = build_reference(reference_track.poses_enu[:, :2, 3], segments_config["reference_heading_lookahead_m"])
    arc_by_run = {}
    for run_id in run_ids:
        track = load_camera_track(boreas_root, SEQUENCE_PREFIX + run_id)
        frame_indices = np.searchsorted(track.timestamps_us, frame_timestamps_by_run[run_id])
        arc_m, _, _ = project_onto_reference(track.poses_enu[frame_indices, :2, 3], track.velocities_enu[frame_indices, :2],
                                             reference, segments_config["min_heading_speed_mps"])
        arc_by_run[run_id] = dict(zip(frame_timestamps_by_run[run_id].tolist(), arc_m.tolist()))
    return arc_by_run


def main(argv=None):
    """CLI `plan`: write {clips, todo, dropped_runs} for the snow_synth_source / clear_val train-segment clips."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan"])
    parser.add_argument("--processed-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/processed/synthetic/plan.json"))
    parser.add_argument("--boreas-root", type=Path, default=None)
    parser.add_argument("--weather", default="snow", help="prompt_mix weather to assign from")
    args = parser.parse_args(argv)
    synthetic = yaml.safe_load((CONFIG_DIR / "synthetic.yaml").read_text())
    data_prep = yaml.safe_load((CONFIG_DIR / "data_prep.yaml").read_text())
    segments_config = yaml.safe_load((CONFIG_DIR / "segments.yaml").read_text())
    preprocess = data_prep["preprocess"]
    clip_frames = synthetic["synthesis_clip_frames"]
    boreas_root = args.boreas_root or REPO_ROOT / data_prep["download"]["raw_root"]
    episode_rows = _read_episode_rows(args.processed_root / "episodes.csv")
    run_ids = sorted({row["run_id"] for row in episode_rows})
    frame_timestamps_by_run = {run_id: np.load(args.processed_root / FRAME_LIST_DIR / f"{run_id}.npy") for run_id in run_ids}
    # A gap larger than max_gap_periods target periods ends a contiguous run (same rule as the episode pieces).
    max_gap_us = int(round(preprocess["max_gap_periods"] / preprocess["target_hz"] * MICROSECONDS_PER_SECOND))
    input_window_us = int(round(-min(preprocess["input_frame_offsets_s"]) * MICROSECONDS_PER_SECOND))
    plan = build_plan(
        episode_rows, frame_timestamps_by_run, _arc_by_timestamp(run_ids, frame_timestamps_by_run, boreas_root, segments_config),
        clip_frames, max_gap_us, input_window_us, synthetic["prompt_mix"][args.weather], synthetic["prompt_assignment_seed"],
        read_clips_registry(REPO_ROOT / synthetic["clips_registry"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(plan))
    print(f"clips={len(plan['clips'])} todo={len(plan['todo'])} dropped_runs={len(plan['dropped_runs'])} "
          f"dropped_frames={sum(run['num_frames'] for run in plan['dropped_runs'])}")


if __name__ == "__main__":
    main()
