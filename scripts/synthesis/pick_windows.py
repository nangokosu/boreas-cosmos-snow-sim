"""Pick one straight and one curve window of consecutive camera frames for the generator preview.

Reads the source drive's `applanix/camera_poses.csv` (one row per
camera frame), keeps only windows where the car moves, and writes the chosen windows to a JSON file that the
preview scripts consume. All thresholds come from `configs/viability.yaml`.
The CSV heading column is not used: roll, pitch and heading there are Euler angles of the camera pose, near gimbal
lock (pitch about 1.55 rad), so heading jumps when the car does not turn. Heading is taken from the velocity direction.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VIABILITY_CONFIG_PATH = PROJECT_ROOT / "configs" / "viability.yaml"
RAW_BOREAS_ROOT = PROJECT_ROOT / "data" / "raw" / "boreas"
POSES_CSV_RELATIVE_PATH = Path("applanix") / "camera_poses.csv"
DEFAULT_VIABILITY_DIR = PROJECT_ROOT / "data" / "processed" / "viability"
WINDOWS_FILE_NAME = "windows.json"  # name the other viability scripts read

# Column names of camera_poses.csv. GPSTime is the frame timestamp in microseconds (the frame file stem).
TIMESTAMP_COLUMN = "GPSTime"
VELOCITY_COLUMNS = ("vel_east", "vel_north", "vel_up")  # ENU linear velocity, m/s

MICROSECONDS_PER_SECOND = 1_000_000  # Timestamp unit of GPSTime
VELOCITY_EAST_INDEX = 0  # Position of vel_east in VELOCITY_COLUMNS
VELOCITY_NORTH_INDEX = 1  # Position of vel_north in VELOCITY_COLUMNS
FIRST_ROW_INDEX = 0  # Index of the first frame of a window
LAST_ROW_INDEX = -1  # Index of the last frame of a window


def load_poses(poses_csv_path):
    """Read the pose CSV into int64 timestamps (us), an (N, 3) ENU velocity array and an (N,) heading array (rad).

    Heading = atan2(vel_north, vel_east), the direction of travel. Only valid where speed > 0, which the moving-window
    filter guarantees for every frame used.
    """
    with open(poses_csv_path, newline="") as poses_file:
        rows = list(csv.DictReader(poses_file))
    timestamps_us = np.array([int(row[TIMESTAMP_COLUMN]) for row in rows], dtype=np.int64)  # exact integer parse
    velocity_enu = np.array([[float(row[column]) for column in VELOCITY_COLUMNS] for row in rows], dtype=np.float64)
    heading_rad = np.arctan2(velocity_enu[:, VELOCITY_NORTH_INDEX], velocity_enu[:, VELOCITY_EAST_INDEX])
    return timestamps_us, velocity_enu, heading_rad


def camera_rate_hz(timestamps_us):
    """Measured camera rate: 1 / median frame interval, with the interval converted from us to seconds."""
    median_interval_us = np.median(np.diff(timestamps_us))
    return MICROSECONDS_PER_SECOND / median_interval_us


def window_candidates(speed_mps, heading_rad, window_num_frames, min_speed_mps):
    """Score every window of `window_num_frames` consecutive rows (window k starts at row k).

    Returns (is_moving, heading_change_deg, mean_speed_mps), each of length num_starts.
    A window is moving only if every frame has speed >= min_speed_mps. Heading change is the absolute net change
    from the first to the last frame after np.unwrap within the window, so the +-pi wrap is not counted as a turn.
    """
    speed_windows = np.lib.stride_tricks.sliding_window_view(speed_mps, window_num_frames)
    heading_windows = np.unwrap(np.lib.stride_tricks.sliding_window_view(heading_rad, window_num_frames), axis=1)
    is_moving = (speed_windows >= min_speed_mps).all(axis=1)
    heading_change_rad = np.abs(heading_windows[:, LAST_ROW_INDEX] - heading_windows[:, FIRST_ROW_INDEX])
    heading_change_deg = np.degrees(heading_change_rad)
    mean_speed_mps = speed_windows.mean(axis=1)
    return is_moving, heading_change_deg, mean_speed_mps


def pick_straight(is_moving, heading_change_deg, straight_max_change_deg):
    """Start row of the moving window with the smallest heading change, among those at most the straight limit."""
    eligible_starts = np.flatnonzero(is_moving & (heading_change_deg <= straight_max_change_deg))
    if eligible_starts.size == 0:
        raise ValueError("no moving window with heading change <= straight_max_heading_change_deg")
    return int(eligible_starts[np.argmin(heading_change_deg[eligible_starts])])


def pick_curve(is_moving, heading_change_deg, curve_min_change_deg, straight_start_row, window_num_frames):
    """Start row of the moving window with the largest heading change, at least the curve limit and not overlapping
    the straight window (two windows of length N starting at rows a and b overlap iff |a - b| < N)."""
    all_starts = np.arange(is_moving.size)
    does_not_overlap = np.abs(all_starts - straight_start_row) >= window_num_frames
    eligible_starts = np.flatnonzero(is_moving & (heading_change_deg >= curve_min_change_deg) & does_not_overlap)
    if eligible_starts.size == 0:
        raise ValueError("no non-overlapping moving window with heading change >= curve_min_heading_change_deg")
    return int(eligible_starts[np.argmax(heading_change_deg[eligible_starts])])


def describe_window(start_row, window_num_frames, timestamps_us, speed_mps, heading_change_deg, mean_speed_mps):
    """JSON-ready record for one window: its timestamps (int us), heading change (deg) and mean speed (m/s)."""
    end_row = start_row + window_num_frames
    return {
        "timestamps_us": timestamps_us[start_row:end_row].tolist(),
        "heading_change_deg": float(heading_change_deg[start_row]),
        "mean_speed_mps": float(mean_speed_mps[start_row]),
        "start_row": start_row,
    }


def parse_arguments():
    """Command-line options: the viability data directory (windows.json is written inside it)."""
    argument_parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argument_parser.add_argument("--viability-dir", type=Path, default=DEFAULT_VIABILITY_DIR, help="viability data directory")
    return argument_parser.parse_args()


def main():
    """Load config and poses, pick the straight and curve windows, write the JSON and print a summary."""
    arguments = parse_arguments()
    with open(VIABILITY_CONFIG_PATH) as config_file:
        config = yaml.safe_load(config_file)

    poses_csv_path = RAW_BOREAS_ROOT / f"boreas-{config['source_drive']}" / POSES_CSV_RELATIVE_PATH
    timestamps_us, velocity_enu, heading_rad = load_poses(poses_csv_path)
    speed_mps = np.linalg.norm(velocity_enu, axis=1)  # speed = norm of the ENU velocity vector
    window_num_frames = config["window_num_frames"]

    is_moving, heading_change_deg, mean_speed_mps = window_candidates(
        speed_mps, heading_rad, window_num_frames, config["min_speed_mps"]
    )
    straight_start_row = pick_straight(is_moving, heading_change_deg, config["straight_max_heading_change_deg"])
    curve_start_row = pick_curve(
        is_moving, heading_change_deg, config["curve_min_heading_change_deg"], straight_start_row, window_num_frames
    )

    windows = {
        "straight": describe_window(
            straight_start_row, window_num_frames, timestamps_us, speed_mps, heading_change_deg, mean_speed_mps
        ),
        "curve": describe_window(
            curve_start_row, window_num_frames, timestamps_us, speed_mps, heading_change_deg, mean_speed_mps
        ),
    }
    output_path = arguments.viability_dir / WINDOWS_FILE_NAME
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as output_file:
        json.dump(windows, output_file, indent=2)

    print(f"source_drive: {config['source_drive']}")
    print(f"frames: {timestamps_us.size}")
    print(f"camera_rate_hz: {camera_rate_hz(timestamps_us)}")
    print(f"moving_windows: {int(is_moving.sum())} of {is_moving.size} (window_num_frames={window_num_frames})")
    for kind, window in windows.items():
        print(
            f"{kind}: start_row={window['start_row']} first_timestamp_us={window['timestamps_us'][FIRST_ROW_INDEX]} "
            f"heading_change_deg={window['heading_change_deg']:.3f} mean_speed_mps={window['mean_speed_mps']:.3f}"
        )
    print(f"output: {output_path}")


if __name__ == "__main__":
    main()
