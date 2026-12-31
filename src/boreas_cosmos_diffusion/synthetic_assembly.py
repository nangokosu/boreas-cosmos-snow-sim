"""Synthetic twins for stage 2: rendered clips -> JPEG frames, episodes and labels.

Reads data/processed/synthetic/{plan.json, clips.csv, outputs/<generator_model>/<clip_id>/<prompt_key>/output.mp4} (what
`transfer_client run` writes). Output frame k of a render is native frame `timestamps_us[k]` of its plan clip
(frame_map.json is not read; the plan holds the same mapping), and a different frame count is an error.

One-render rule: a synthetic query frame is kept only if its timestamp is owned by the clip and all its input-frame
timestamps lie inside that same clip, so no input window mixes two independent renders. Each rendered (clip, prompt) pair gives one
episode per trajectory mode (`original`: the source's real labels; `weather_adjusted`: re-timed by alpha). Frames live at
synthetic/frames/<prompt_key>/<clip_id>/<timestamp_us>.jpg: clips overlap in time and are rendered independently, so the clip id
is part of the path (a (prompt, run, timestamp) path would let two renders overwrite each other).
"""

import csv
import json
import zlib
from pathlib import Path
from typing import NamedTuple

import av
import numpy as np
from PIL import Image

from boreas_cosmos_diffusion.download import crop_box_for_aspect, size_within_pixel_bounds
from boreas_cosmos_diffusion.trajectory_adjust import adjust_trajectory, alpha_range_for_prompt, sample_alpha

SYNTHETIC_DIR_NAME = "synthetic"
PLAN_NAME, REGISTRY_NAME, OUTPUTS_DIR_NAME, RENDER_NAME = "plan.json", "clips.csv", "outputs", "output.mp4"
SYNTHETIC_FRAMES_DIR = f"{SYNTHETIC_DIR_NAME}/frames"  # relative to the processed root
REJECTED_STATUS = "rejected"
SOURCE_SYNTHETIC = "synthetic"
TRAJECTORY_ORIGINAL, TRAJECTORY_WEATHER_ADJUSTED = "original", "weather_adjusted"
TRAJECTORY_MODES = (TRAJECTORY_ORIGINAL, TRAJECTORY_WEATHER_ADJUSTED)
VAL_SIM_SNOW = "val_sim_snow"  # val_set of the twins of val-role episodes
ROLE_VAL = "val"
SYNTHESIS_SOURCE_DRIVE_ROLE = "snow_synth_source"  # real originals of this role are synthesis sources only
LABEL_ARRAYS_ADJUSTED = ("waypoints_xyz", "waypoints_rot", "ego_history_xyz", "ego_history_rot", "speed_mps")  # adjust_trajectory's output order


class SyntheticAssembly(NamedTuple):
    """Result of build_synthetic_episodes: new episode rows, their labels, frame dir per episode, dropped query count."""
    episode_rows: list
    labels: dict
    frame_dir_by_episode: dict
    dropped_query_count: int


def alpha_seed(clip_id: str, prompt_key: str) -> int:
    """Stable integer seed of one (clip, prompt) pair, so alpha does not change when other clips get rendered."""
    return zlib.crc32(f"{clip_id}/{prompt_key}".encode())


def rendered_pairs(processed_root: Path, synthetic_config: dict) -> list:
    """(plan clip, registry row, output.mp4 path) of every accepted, rendered pair, in plan order then prompt key.

    Accepted = registry row not `rejected` (pending counts as accepted), clip id not in `rejected_clips`, render file present.
    No plan or no registry means nothing is rendered yet.
    """
    synthetic_dir = processed_root / SYNTHETIC_DIR_NAME
    if not (synthetic_dir / PLAN_NAME).is_file() or not (synthetic_dir / REGISTRY_NAME).is_file():
        return []
    plan_clips = json.loads((synthetic_dir / PLAN_NAME).read_text())["clips"]
    with open(synthetic_dir / REGISTRY_NAME, newline="") as registry_file:
        # A torn last line (concurrent appends) leaves a column None; a repeated (clip, prompt) row counts once (defensive: a registry may hold a repeated pair, e.g. a merged or older registry).
        registry_rows = list({(row["clip_id"], row["prompt_key"]): row for row in csv.DictReader(registry_file)
                              if None not in row and None not in row.values()}.values())
    pairs = []
    for plan_clip in plan_clips:
        for registry_row in sorted((row for row in registry_rows if row["clip_id"] == plan_clip["clip_id"]), key=lambda row: row["prompt_key"]):
            render_path = (synthetic_dir / OUTPUTS_DIR_NAME / synthetic_config["generator_model"] / plan_clip["clip_id"]
                           / registry_row["prompt_key"] / RENDER_NAME)
            if (registry_row["gate2_status"] != REJECTED_STATUS and plan_clip["clip_id"] not in synthetic_config["rejected_clips"]
                    and render_path.is_file()):
                pairs.append((plan_clip, registry_row, render_path))
    return pairs


def select_clip_queries(labels: dict, source_episode_index: int, plan_clip: dict) -> tuple:
    """(kept label rows, dropped count) of the source episode's queries for one clip: the one-render rule."""
    owned = set(plan_clip["owned_timestamps_us"])
    in_clip = set(plan_clip["timestamps_us"])
    kept, dropped = [], 0
    for label_row in np.flatnonzero(labels["episode_index"] == source_episode_index):
        if int(labels["timestamp_us"][label_row]) not in owned:
            continue
        if all(int(timestamp_us) in in_clip for timestamp_us in labels["input_frame_timestamps_us"][label_row]):
            kept.append(label_row)
        else:
            dropped += 1
    return np.asarray(kept, dtype=np.int64), dropped


def write_clip_frames(render_path: Path, plan_clip: dict, needed_timestamps_us, frame_dir: Path, preprocess_config: dict) -> None:
    """Decode the render, check one frame per plan timestamp, write the needed ones as real-size JPEGs (existing files are kept)."""
    needed = sorted(set(needed_timestamps_us))
    if all((frame_dir / f"{timestamp_us}.jpg").is_file() for timestamp_us in needed):
        return
    aspect_width, aspect_height = (int(part) for part in preprocess_config["crop_aspect"].split(":"))
    output_size = size_within_pixel_bounds(aspect_width, aspect_height, *preprocess_config["camera_pixel_bounds"])
    with av.open(str(render_path)) as container:
        decoded = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    timestamps_us = plan_clip["timestamps_us"]
    if len(decoded) != len(timestamps_us):
        raise ValueError(f"{render_path}: frame count {len(decoded)} differs from the plan's {len(timestamps_us)}")
    frame_dir.mkdir(parents=True, exist_ok=True)
    frame_by_timestamp = dict(zip(timestamps_us, decoded))
    for timestamp_us in needed:
        final_path = frame_dir / f"{timestamp_us}.jpg"
        if final_path.is_file():
            continue
        image = Image.fromarray(frame_by_timestamp[timestamp_us])
        temporary_path = frame_dir / f"{timestamp_us}.jpg.tmp"
        image.crop(crop_box_for_aspect(image.height, image.width, preprocess_config["crop_aspect"])).resize(
            output_size, Image.LANCZOS).save(temporary_path, format="JPEG", quality=preprocess_config["jpeg_quality"])
        temporary_path.replace(final_path)  # atomic: a killed run never leaves a half file that a rerun would skip


def build_synthetic_episodes(processed_root: Path, real_rows: list, labels: dict, synthetic_config: dict, trajectory_config: dict,
                             preprocess_config: dict, step_s: float) -> SyntheticAssembly:
    """Write the synthetic frames and return the synthetic episode rows + labels of every accepted rendered pair.

    `real_rows` are all real episodes.csv rows (dicts of strings), `labels` the global labels arrays. New episode indices
    start after the largest real index, in plan order, prompt key, then trajectory mode. alpha ~ Uniform(prompt's range), seeded
    per (clip, prompt) by `alpha_seed`; labels are stored with the source label dtypes.
    """
    source_episode_by_key = {(row["run_id"], int(row["chunk_index"]), int(row["piece_index"])): row for row in real_rows}
    next_index = max((int(row["episode_index"]) for row in real_rows), default=-1) + 1
    new_rows, label_parts, frame_dirs, dropped_total = [], {name: [] for name in labels}, {}, 0
    for plan_clip, registry_row, render_path in rendered_pairs(processed_root, synthetic_config):
        prompt_key = registry_row["prompt_key"]
        source_row = source_episode_by_key[(plan_clip["run_id"], int(plan_clip["chunk_index"]), int(plan_clip["piece_index"]))]
        kept_rows, dropped = select_clip_queries(labels, int(source_row["episode_index"]), plan_clip)
        dropped_total += dropped
        if not len(kept_rows):
            continue
        frame_dir_relative = f"{SYNTHETIC_FRAMES_DIR}/{prompt_key}/{plan_clip['clip_id']}"
        needed_timestamps_us = {int(timestamp_us) for row in kept_rows for timestamp_us in labels["input_frame_timestamps_us"][row]}
        write_clip_frames(render_path, plan_clip, needed_timestamps_us, processed_root / frame_dir_relative, preprocess_config)
        prompt = synthetic_config["prompts"][prompt_key]
        alpha_range_name = alpha_range_for_prompt(synthetic_config, prompt_key)
        for trajectory_mode in TRAJECTORY_MODES:
            source_labels = {name: labels[name][kept_rows] for name in labels}
            alpha = ""
            if trajectory_mode != TRAJECTORY_ORIGINAL:
                alpha = sample_alpha(trajectory_config, alpha_range_name, alpha_seed(plan_clip["clip_id"], prompt_key))
                adjusted = adjust_trajectory(*(source_labels[name] for name in LABEL_ARRAYS_ADJUSTED), alpha, step_s)
                for name, array in zip(LABEL_ARRAYS_ADJUSTED, adjusted):
                    source_labels[name] = array.astype(labels[name].dtype)
            source_labels["episode_index"] = np.full(len(kept_rows), next_index, dtype=labels["episode_index"].dtype)
            query_timestamps_us = source_labels["timestamp_us"]
            new_rows.append(source_row | dict(
                episode_index=next_index, weather=prompt["weather"], source=SOURCE_SYNTHETIC, synth_weather=prompt["weather"],
                synth_prompt=prompt_key, trajectory_mode=trajectory_mode, alpha=repr(alpha) if alpha != "" else "",
                val_set=VAL_SIM_SNOW if source_row["role"] == ROLE_VAL else "", num_frames=len(kept_rows),
                first_timestamp_us=int(query_timestamps_us.min()), last_timestamp_us=int(query_timestamps_us.max())))
            for name in labels:
                label_parts[name].append(source_labels[name])
            frame_dirs[next_index] = frame_dir_relative
            next_index += 1
    new_labels = {name: np.concatenate(parts) if parts else labels[name][:0] for name, parts in label_parts.items()}
    return SyntheticAssembly(new_rows, new_labels, frame_dirs, dropped_total)
