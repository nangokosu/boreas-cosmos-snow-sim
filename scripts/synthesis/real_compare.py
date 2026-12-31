"""Look check (view-only): find the real snow-TRAIN-drive camera frame at the same place as each contact-sheet
column frame of every viability window, download only those PNGs anonymously, and save them cropped+resized like the
source frames to <viability-dir>/real_compare/<window>/<frame_index>.png plus matches.json (read by contact_sheet.py).

Never a test drive; output is outside every training path. Thresholds come from configs/viability.yaml.
Heading = direction of travel (atan2(vel_north, vel_east)) as in pick_windows.py; candidates are frames moving at
least min_speed_mps because heading is undefined at rest.
"""
import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from boreas_cosmos_diffusion.download import CAMERA_FOLDER_NAME, build_sync_command  # noqa: E402
from pick_windows import POSES_CSV_RELATIVE_PATH, RAW_BOREAS_ROOT, load_poses  # noqa: E402

VIABILITY_CONFIG_PATH = PROJECT_ROOT / "configs" / "viability.yaml"
DATA_PREP_CONFIG_PATH = PROJECT_ROOT / "configs" / "data_prep.yaml"
DEFAULT_VIABILITY_DIR = PROJECT_ROOT / "data" / "processed" / "viability"
SYNTHESIS_SCRIPTS_DIR = PROJECT_ROOT / "scripts" / "synthesis"
REAL_COMPARE_DIR_NAME = "real_compare"
MATCHES_FILE_NAME = "matches.json"
NO_MATCH_INDEX = -1
EASTING_COLUMN = "easting"
NORTHING_COLUMN = "northing"
FULL_TURN_DEG = 360.0


def load_module(script_path):
    """Import a script that is not on the package path (sibling scripts) without running its CLI."""
    spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_positions_xy(poses_csv_path):
    """(N, 2) float64 ENU (easting, northing) metres of every camera frame; ENU is never cast to float32."""
    table = np.genfromtxt(poses_csv_path, delimiter=",", names=True, dtype=np.float64)
    return np.stack([table[EASTING_COLUMN], table[NORTHING_COLUMN]], axis=1)


def match_frames(query_positions_xy, query_headings, candidate_positions_xy, candidate_headings,
                 max_distance_m, max_heading_diff_deg):
    """Per query, the index of the nearest candidate (planar distance, float64) whose heading differs by at most
    max_heading_diff_deg (difference wrapped to [-180, 180]) and whose distance is at most max_distance_m;
    NO_MATCH_INDEX when none. Headings are radians. Returns (indices, distances_m, heading_diffs_deg)."""
    candidate_positions_xy = np.asarray(candidate_positions_xy, dtype=np.float64)
    indices, distances_m, heading_diffs_deg = [], [], []
    for query_position, query_heading in zip(np.asarray(query_positions_xy, dtype=np.float64), query_headings):
        distance_m = np.linalg.norm(candidate_positions_xy - query_position, axis=1)
        diff_deg = np.degrees(np.asarray(candidate_headings) - query_heading)
        diff_deg = (diff_deg + FULL_TURN_DEG / 2) % FULL_TURN_DEG - FULL_TURN_DEG / 2  # wrap to [-180, 180)
        allowed = (np.abs(diff_deg) <= max_heading_diff_deg) & (distance_m <= max_distance_m)
        if not allowed.any():
            indices.append(NO_MATCH_INDEX)
            distances_m.append(None)
            heading_diffs_deg.append(None)
            continue
        best_index = int(np.argmin(np.where(allowed, distance_m, np.inf)))
        indices.append(best_index)
        distances_m.append(float(distance_m[best_index]))
        heading_diffs_deg.append(float(abs(diff_deg[best_index])))
    return indices, distances_m, heading_diffs_deg


def main(argument_list=None):
    """CLI: match, print the table, download the matched PNGs, write real_compare/<window>/."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--viability-dir", type=Path, default=DEFAULT_VIABILITY_DIR)
    args = parser.parse_args(argument_list)
    config = yaml.safe_load(VIABILITY_CONFIG_PATH.read_text())
    download_config = yaml.safe_load(DATA_PREP_CONFIG_PATH.read_text())["download"]
    sample_indices = load_module(SYNTHESIS_SCRIPTS_DIR / "contact_sheet.py").sample_indices
    crop_and_resize = load_module(SYNTHESIS_SCRIPTS_DIR / "prepare_clips.py").crop_and_resize
    min_speed_mps = config["min_speed_mps"]

    snow_drive = config["real_compare_drive"]
    snow_csv = RAW_BOREAS_ROOT / f"boreas-{snow_drive}" / POSES_CSV_RELATIVE_PATH
    snow_timestamps_us, snow_velocity, snow_headings = load_poses(snow_csv)
    snow_positions = load_positions_xy(snow_csv)
    moving_rows = np.flatnonzero(np.linalg.norm(snow_velocity, axis=1) >= min_speed_mps)

    clear_csv = RAW_BOREAS_ROOT / f"boreas-{config['source_drive']}" / POSES_CSV_RELATIVE_PATH
    clear_timestamps_us, _, clear_headings = load_poses(clear_csv)
    clear_positions = load_positions_xy(clear_csv)
    clear_row_by_timestamp = {int(timestamp): row for row, timestamp in enumerate(clear_timestamps_us)}

    print("window\tframe\tquery_ts_us\tmatched_ts_us\tdistance_m\theading_diff_deg")
    records = {}
    for window_dir in sorted((args.viability_dir / "cosmos3_inputs").iterdir()):
        frame_map_path = window_dir / "frame_map.json"
        if not frame_map_path.exists():
            continue
        frame_map = json.loads(frame_map_path.read_text())["frame_index_to_timestamp_us"]
        column_frames = sample_indices(len(frame_map))
        query_timestamps = [int(frame_map[str(frame_index)]) for frame_index in column_frames]
        query_rows = [clear_row_by_timestamp[timestamp] for timestamp in query_timestamps]
        candidate_hits, distances_m, heading_diffs = match_frames(
            clear_positions[query_rows], clear_headings[query_rows], snow_positions[moving_rows],
            snow_headings[moving_rows], config["real_compare_max_distance_m"],
            config["real_compare_max_heading_diff_deg"])
        columns = []
        for frame_index, query_ts, hit, distance_m, heading_diff in zip(
                column_frames, query_timestamps, candidate_hits, distances_m, heading_diffs):
            matched_ts = None if hit == NO_MATCH_INDEX else int(snow_timestamps_us[moving_rows[hit]])
            columns.append({"frame_index": frame_index, "query_timestamp_us": query_ts,
                            "matched_timestamp_us": matched_ts, "distance_m": distance_m,
                            "heading_diff_deg": heading_diff})
            detail = "no match" if matched_ts is None else f"{matched_ts}\t{distance_m:.2f}\t{heading_diff:.2f}"
            print(f"{window_dir.name}\t{frame_index}\t{query_ts}\t{detail}")
        records[window_dir.name] = (window_dir, columns)

    matched_timestamps = sorted({column["matched_timestamp_us"] for _, columns in records.values()
                                 for column in columns if column["matched_timestamp_us"] is not None})
    camera_dir = RAW_BOREAS_ROOT / f"boreas-{snow_drive}" / CAMERA_FOLDER_NAME
    if matched_timestamps:
        subprocess.run(build_sync_command(f"boreas-{snow_drive}", RAW_BOREAS_ROOT,
                                          [f"{timestamp}.png" for timestamp in matched_timestamps],
                                          download_config, subfolder=CAMERA_FOLDER_NAME), check=True)
    from PIL import Image
    for window_name, (window_dir, columns) in records.items():
        aspect_label = json.loads((window_dir / "meta.json").read_text())["aspect"]
        output_dir = args.viability_dir / REAL_COMPARE_DIR_NAME / window_name
        output_dir.mkdir(parents=True, exist_ok=True)
        for column in columns:
            if column["matched_timestamp_us"] is None:
                continue
            raw_path = camera_dir / f"{column['matched_timestamp_us']}.png"
            with Image.open(raw_path) as raw_image:
                crop_and_resize(raw_image.convert("RGB"), aspect_label).save(output_dir / f"{column['frame_index']}.png")
        (output_dir / MATCHES_FILE_NAME).write_text(json.dumps({"drive": snow_drive, "columns": columns}, indent=1))
        print(f"wrote {output_dir}")
    for timestamp in matched_timestamps:
        (camera_dir / f"{timestamp}.png").unlink(missing_ok=True)  # raw PNGs are ~3.2 MB each; disk is tight


if __name__ == "__main__":
    main()
