"""Counts over data/processed/episodes.csv.

Writes outputs/counts.csv and outputs/counts.md: episodes, query frames and minutes per
run_id x drive_role x segment x role x source x synth_weather, then per drive_role the native-rate frames and download
size (native frames x --raw-frame-bytes), the synthetic clip count (synthetic_gpu_hours_budget / --gpu-hours-per-clip)
and the segment buffer read from segments.json. Test rows are reported in their own section; no computed value uses them.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EPISODES_PATH = REPO_ROOT / "data" / "processed" / "episodes.csv"
DEFAULT_SEGMENTS_PATH = REPO_ROOT / "data" / "processed" / "segments.json"
DEFAULT_OUT_DIR = REPO_ROOT / "outputs"
DATA_PREP_CONFIG_PATH = REPO_ROOT / "configs" / "data_prep.yaml"
SYNTHETIC_CONFIG_PATH = REPO_ROOT / "configs" / "synthetic.yaml"
MICROSECONDS_PER_SECOND = 1_000_000
SECONDS_PER_MINUTE = 60
BYTES_PER_GB = 1e9  # decimal GB, as `aws s3 ls` sizes are usually quoted

# Vocabulary of episodes.csv; fixed by the file contract, not tunable settings.
SOURCE_REAL = "real"
TEST_DRIVE_ROLE = "test"
GROUP_COLUMNS = ["run_id", "drive_role", "segment", "role", "source", "synth_weather"]
MISSING_VALUE_TEXT = "unset"


def past_window_us(preprocess: dict) -> int:
    """Past span in microseconds a query's native span starts before it: the larger of the input-frame reach and the
    pose-history reach (same formula as data_prep.build_labels)."""
    past_seconds = max(-min(preprocess["input_frame_offsets_s"]),
                       (preprocess["num_history_poses"] - 1) * preprocess["trajectory_step_s"])
    return round(past_seconds * MICROSECONDS_PER_SECOND)


def native_frames_of_drive(drive_episodes: pd.DataFrame, frame_list_path: Path, pre_roll_us: int):
    """Native-rate frames of one drive inside the union of its episodes' windows [first - pre_roll, last];
    None when the frame list is missing."""
    if not Path(frame_list_path).exists():
        return None
    frame_timestamps_us = np.load(frame_list_path)
    covered = np.zeros(len(frame_timestamps_us), dtype=bool)
    for first_us, last_us in zip(drive_episodes["first_timestamp_us"], drive_episodes["last_timestamp_us"]):
        covered |= (frame_timestamps_us >= int(first_us) - pre_roll_us) & (frame_timestamps_us <= int(last_us))
    return int(covered.sum())


def build_count_table(episodes: pd.DataFrame, query_rate_hz: float) -> pd.DataFrame:
    """Episodes, query frames and minutes per GROUP_COLUMNS group (every role, test included)."""
    grouped = episodes.assign(synth_weather=episodes["synth_weather"].astype(object).fillna(""))
    table = (grouped.groupby(GROUP_COLUMNS, dropna=False)
             .agg(episodes=("num_frames", "size"), frames=("num_frames", "sum")).reset_index())
    table["minutes"] = table["frames"] / query_rate_hz / SECONDS_PER_MINUTE
    return table


def summarize_roles(episodes: pd.DataFrame, query_rate_hz: float, pre_roll_us: int, frame_list_dir: Path,
                    raw_frame_bytes) -> dict:
    """Per drive_role: query frames, minutes, native frames and download bytes (None when an input is unset).
    Only real rows count towards native frames (synthetic frames are not downloaded)."""
    summary = {}
    for drive_role, role_episodes in episodes.groupby("drive_role"):
        frames = int(role_episodes["num_frames"].sum())
        native_frames = 0
        for run_id, drive_episodes in role_episodes[role_episodes["source"] == SOURCE_REAL].groupby("run_id"):
            drive_native = native_frames_of_drive(drive_episodes, Path(frame_list_dir) / f"{run_id}.npy", pre_roll_us)
            native_frames = None if native_frames is None or drive_native is None else native_frames + drive_native
        summary[drive_role] = {
            "frames": frames, "minutes": frames / query_rate_hz / SECONDS_PER_MINUTE, "native_frames": native_frames,
            "download_bytes": None if native_frames is None or raw_frame_bytes is None
            else native_frames * raw_frame_bytes}
    return summary


def synthetic_clip_count(gpu_hours_budget, gpu_hours_per_clip):
    """Clips the GPU-hour budget buys (floor); None when either input is unset. Uses no episodes row."""
    if gpu_hours_budget is None or gpu_hours_per_clip is None:
        return None
    return math.floor(gpu_hours_budget / gpu_hours_per_clip)


def _markdown_table(table: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub markdown table (no tabulate dependency)."""
    header = "| " + " | ".join(table.columns) + " |"
    divider = "| " + " | ".join("---" for _ in table.columns) + " |"
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join([header, divider, *body])


def _role_lines(role_summary: dict) -> list:
    """One markdown bullet per drive_role."""
    lines = []
    for drive_role, values in role_summary.items():
        gigabytes = (MISSING_VALUE_TEXT if values["download_bytes"] is None
                     else f"{values['download_bytes'] / BYTES_PER_GB:.3f}")
        native = MISSING_VALUE_TEXT if values["native_frames"] is None else values["native_frames"]
        lines.append(f"- {drive_role}: frames={values['frames']}, minutes={values['minutes']:.2f}, "
                     f"native_frames={native}, download_GB={gigabytes}")
    return lines


def write_outputs(episodes: pd.DataFrame, out_dir: Path, query_rate_hz: float, pre_roll_us: int, frame_list_dir: Path,
                  raw_frame_bytes, segments_path: Path, gpu_hours_budget, gpu_hours_per_clip) -> dict:
    """Write counts.csv and counts.md; return the computed per-role summaries and the synthetic clip count."""
    out_dir.mkdir(parents=True, exist_ok=True)
    count_table = build_count_table(episodes, query_rate_hz)
    count_table.to_csv(out_dir / "counts.csv", index=False)
    non_test = episodes[episodes["drive_role"] != TEST_DRIVE_ROLE]
    test_only = episodes[episodes["drive_role"] == TEST_DRIVE_ROLE]
    roles = summarize_roles(non_test, query_rate_hz, pre_roll_us, frame_list_dir, raw_frame_bytes)
    test_roles = summarize_roles(test_only, query_rate_hz, pre_roll_us, frame_list_dir, raw_frame_bytes)
    clips = synthetic_clip_count(gpu_hours_budget, gpu_hours_per_clip)
    segments_file = Path(segments_path)
    buffer_text = (json.dumps(json.loads(segments_file.read_text()).get("segment_buffer_derivation"))
                   if segments_file.exists() else MISSING_VALUE_TEXT)
    sections = ["# Counts", "## Count table (every role)", _markdown_table(count_table),
                "## Per role (test excluded)", "\n".join(_role_lines(roles)),
                "## Synthetic clips (budget / GPU-hours per clip; no test row used)",
                f"clips = {MISSING_VALUE_TEXT if clips is None else clips}",
                "## Segment buffer (segments.json)", buffer_text,
                "## Test roles (reported only, never used in a computed value)", "\n".join(_role_lines(test_roles))]
    (out_dir / "counts.md").write_text("\n\n".join(sections) + "\n")
    return {"roles": roles, "test_roles": test_roles, "synthetic_clips": clips}


def main() -> None:
    """CLI: read episodes.csv, write counts.csv / counts.md and print counts.md."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=Path, default=DEFAULT_EPISODES_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--segments", type=Path, default=DEFAULT_SEGMENTS_PATH)
    parser.add_argument("--raw-frame-bytes", type=int, help="bytes per raw camera PNG (measure with aws s3 ls)")
    parser.add_argument("--gpu-hours-per-clip", type=float, help="measured GPU-hours per synthesized clip")
    arguments = parser.parse_args()
    preprocess = yaml.safe_load(DATA_PREP_CONFIG_PATH.read_text())["preprocess"]
    gpu_hours_budget = yaml.safe_load(SYNTHETIC_CONFIG_PATH.read_text())["synthetic_gpu_hours_budget"]
    write_outputs(pd.read_csv(arguments.episodes), arguments.out_dir, preprocess["target_hz"],
                  past_window_us(preprocess), arguments.episodes.parent / "frame_lists", arguments.raw_frame_bytes,
                  arguments.segments, gpu_hours_budget, arguments.gpu_hours_per_clip)
    print((arguments.out_dir / "counts.md").read_text())


if __name__ == "__main__":
    main()
