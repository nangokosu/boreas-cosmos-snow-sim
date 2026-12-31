"""One-off: contact sheet of one front-camera frame per Boreas drive, for hand-tagging weather.

For every sequence in data/sequence_weather.csv it picks the moving frame whose horizontal ENU position is
nearest the reference point (the moving frame nearest the mid-time of the clear reference drive), so every drive
shows the car at the same place. A candidate must also face the reference way (velocity heading). A drive with no
such candidate falls back to its own mid-time moving frame (matched=False). Exactly one PNG per drive is downloaded
anonymously, the sheet and selection CSV are written to the scratchpad, and the PNGs are deleted afterwards.

Outputs (scratchpad): drive_contact_sheet.jpg (or drive_contact_sheet_1.jpg, _2.jpg, ... if taller than
MAX_SHEET_HEIGHT_PX) and drive_contact_sheet.csv with columns sequence, timestamp_us, distance_to_reference_m,
matched, speed_mps.
"""
import csv
import argparse
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEATHER_CSV_PATH = PROJECT_ROOT / "data" / "sequence_weather.csv"
DEFAULT_SCRATCH_DIR = Path(tempfile.gettempdir()) / "boreas-drive-tags"
REFERENCE_SEQUENCE = "2021-04-08-12-44"
BUCKET_URI = "s3://boreas"
TIMESTAMP_COLUMN = "GPSTime"
EASTING_COLUMN = "easting"
NORTHING_COLUMN = "northing"
ALTITUDE_COLUMN = "altitude"
VEL_EAST_COLUMN = "vel_east"
VEL_NORTH_COLUMN = "vel_north"
VEL_UP_COLUMN = "vel_up"
# Speed below which a frame counts as stopped (parking lot, traffic lights). Drives run near 13.8 m/s; the
# stationary velocity noise is about 0.005 m/s, so 2.0 m/s separates stops from driving with wide margin.
MIN_MOVING_SPEED_MPS = 2.0
# Radius for a same-place match: about two lanes plus shoulder on Glen Shields, so a car in either lane at the
# same spot matches and a parallel road or a different stretch of the loop does not.
MAX_MATCH_DISTANCE_M = 10.0
# Heading tolerance: a same-direction pass through the same spot differs by a few degrees on curves; 30 deg
# still rejects opposite-direction passes (about 180 deg) and crossing traffic (about 90 deg).
MAX_HEADING_DIFF_DEG = 30.0
FULL_TURN_DEG = 360.0
HALF_TURN_DEG = 180.0
COLUMN_COUNT = 6
THUMB_WIDTH_PX = 480
TILE_GAP_PX = 12
LABEL_FONT_SIZE = 22
LABEL_LINE_HEIGHT_PX = 28
LABEL_LINE_COUNT = 3
MAX_SHEET_HEIGHT_PX = 8000
BACKGROUND_COLOUR = (255, 255, 255)
TEXT_COLOUR = (0, 0, 0)
UNTAGGED_TEXT = "untagged"
UNMATCHED_TEXT = "(unmatched)"
JPEG_QUALITY = 90
SELECTION_CSV_COLUMNS = ["sequence", "timestamp_us", "distance_to_reference_m", "matched", "speed_mps"]


@dataclass
class DrivePoses:
    """Per-frame arrays of one drive: int64 µs timestamps, float64 ENU position (m) and ENU velocity (m/s)."""

    timestamp_us: np.ndarray
    position_enu: np.ndarray
    velocity_enu: np.ndarray


@dataclass(frozen=True)
class ReferencePoint:
    """Reference place: horizontal ENU position (m, float64) and velocity heading (deg)."""

    east_north_m: np.ndarray
    heading_deg: float


@dataclass(frozen=True)
class FrameSelection:
    """Chosen row of a drive's pose arrays, its horizontal distance to the reference (m), and whether it matched."""

    row_index: int
    distance_m: float
    matched: bool


def load_poses(csv_path):
    """Read applanix/camera_poses.csv into DrivePoses, using the column names from its header."""
    with open(csv_path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    timestamp_us = np.array([int(row[TIMESTAMP_COLUMN]) for row in rows], dtype=np.int64)
    position_enu = np.array(
        [[float(row[EASTING_COLUMN]), float(row[NORTHING_COLUMN]), float(row[ALTITUDE_COLUMN])] for row in rows],
        dtype=np.float64,
    )
    velocity_enu = np.array(
        [[float(row[VEL_EAST_COLUMN]), float(row[VEL_NORTH_COLUMN]), float(row[VEL_UP_COLUMN])] for row in rows],
        dtype=np.float64,
    )
    return DrivePoses(timestamp_us, position_enu, velocity_enu)


def speed_mps(velocity_enu):
    """Speed ||velocity|| over all three ENU components, per frame."""
    return np.linalg.norm(velocity_enu, axis=1)


def heading_deg(velocity_enu):
    """Velocity heading in degrees, atan2(north, east), per frame."""
    return np.degrees(np.arctan2(velocity_enu[:, 1], velocity_enu[:, 0]))


def heading_difference_deg(heading_a_deg, heading_b_deg):
    """Absolute angular difference in degrees, wrapped into [0, 180]."""
    wrapped = (heading_a_deg - heading_b_deg + HALF_TURN_DEG) % FULL_TURN_DEG - HALF_TURN_DEG
    return np.abs(wrapped)


def moving_mask(poses):
    """True where the frame is moving faster than MIN_MOVING_SPEED_MPS."""
    return speed_mps(poses.velocity_enu) >= MIN_MOVING_SPEED_MPS


def nearest_moving_index_to_time(poses, target_us):
    """Row index of the moving frame whose timestamp is nearest target_us."""
    moving_indices = np.flatnonzero(moving_mask(poses))
    if moving_indices.size == 0:
        raise ValueError("drive has no moving frame")
    time_gaps = np.abs(poses.timestamp_us[moving_indices].astype(np.float64) - target_us)
    return int(moving_indices[np.argmin(time_gaps)])


def mid_time_us(poses):
    """Midpoint of the drive's time span, in µs (float64)."""
    return (float(poses.timestamp_us.min()) + float(poses.timestamp_us.max())) / 2.0


def find_reference(reference_poses):
    """Reference point: the moving frame nearest the mid-time of the reference drive."""
    row_index = nearest_moving_index_to_time(reference_poses, mid_time_us(reference_poses))
    return ReferencePoint(
        east_north_m=reference_poses.position_enu[row_index, :2].copy(),
        heading_deg=float(heading_deg(reference_poses.velocity_enu[row_index : row_index + 1])[0]),
    )


def select_drive_frame(poses, reference):
    """Pick the moving frame nearest the reference place that faces the reference way.

    Candidates are moving frames within MAX_MATCH_DISTANCE_M of the reference whose heading is within
    MAX_HEADING_DIFF_DEG of the reference heading; the nearest one wins (matched=True). With no candidate, the
    drive's own mid-time moving frame is taken instead (matched=False). Distances are float64 metres.
    """
    moving = moving_mask(poses)
    if not moving.any():
        raise ValueError("drive has no moving frame")
    offsets_m = poses.position_enu[:, :2] - reference.east_north_m
    distance_m = np.hypot(offsets_m[:, 0], offsets_m[:, 1])
    heading_gap_deg = heading_difference_deg(heading_deg(poses.velocity_enu), reference.heading_deg)
    candidate = moving & (distance_m <= MAX_MATCH_DISTANCE_M) & (heading_gap_deg <= MAX_HEADING_DIFF_DEG)
    if candidate.any():
        candidate_indices = np.flatnonzero(candidate)
        row_index = int(candidate_indices[np.argmin(distance_m[candidate_indices])])
        return FrameSelection(row_index, float(distance_m[row_index]), True)
    row_index = nearest_moving_index_to_time(poses, mid_time_us(poses))
    return FrameSelection(row_index, float(distance_m[row_index]), False)


def ensure_pose_csv(sequence, drives_dir):
    """Path of the drive's pose CSV in drives_dir, downloading applanix/camera_poses.csv anonymously if it is missing."""
    pose_path = drives_dir / f"{sequence}.csv"
    if not pose_path.exists():
        drives_dir.mkdir(parents=True, exist_ok=True)
        source = f"{BUCKET_URI}/boreas-{sequence}/applanix/camera_poses.csv"
        subprocess.run(["aws", "s3", "cp", "--no-sign-request", "--no-progress", source, str(pose_path)], check=True)
    return pose_path


def download_frame(sequence, timestamp_us, frames_dir):
    """Download the one camera PNG for a drive's selected timestamp (anonymous), return its local path."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    destination = frames_dir / f"{sequence}.png"
    source = f"{BUCKET_URI}/boreas-{sequence}/camera/{timestamp_us}.png"
    subprocess.run(["aws", "s3", "cp", "--no-sign-request", "--no-progress", source, str(destination)], check=True)
    return destination


def read_weather_rows():
    """Rows of data/sequence_weather.csv keyed by sequence id."""
    with open(WEATHER_CSV_PATH, newline="") as handle:
        return {row["sequence"]: row for row in csv.DictReader(handle)}


def time_of_day(sequence):
    """Local time of day from a sequence id such as 2021-04-08-12-44 -> 12:44."""
    _year, _month, _day, hour, minute = sequence.split("-")
    return f"{hour}:{minute}"


def tile_label_lines(sequence, weather_row, matched):
    """Three label lines: sequence and time, weather and tags (or untagged), and (unmatched) when fallback was used."""
    weather = weather_row.get("weather", "")
    if weather:
        tag_line = f"{weather} | {weather_row['tags']}"
    else:
        tag_line = UNTAGGED_TEXT
    lines = [f"{sequence}  {time_of_day(sequence)}", tag_line]
    if not matched:
        lines.append(UNMATCHED_TEXT)
    return lines


def fit_width(image):
    """Scale an image to THUMB_WIDTH_PX wide, keeping its aspect ratio."""
    thumb_height = round(image.height * THUMB_WIDTH_PX / image.width)
    return image.resize((THUMB_WIDTH_PX, thumb_height))


def group_rows(tiles):
    """Split a list of tiles into rows of COLUMN_COUNT."""
    return [tiles[start : start + COLUMN_COUNT] for start in range(0, len(tiles), COLUMN_COUNT)]


def row_height(row):
    """Height of one grid row: its tallest tile (thumbnail plus label block) plus the gap below it."""
    return max(tile["thumb"].height + LABEL_LINE_COUNT * LABEL_LINE_HEIGHT_PX for tile in row) + TILE_GAP_PX


def split_rows_into_sheets(rows):
    """Greedy split of grid rows into sheets no taller than MAX_SHEET_HEIGHT_PX."""
    sheets, current, current_height = [], [], TILE_GAP_PX
    for row in rows:
        height = row_height(row)
        if current and current_height + height > MAX_SHEET_HEIGHT_PX:
            sheets.append(current)
            current, current_height = [], TILE_GAP_PX
        current.append(row)
        current_height += height
    if current:
        sheets.append(current)
    return sheets


def draw_sheet(sheet_rows, font):
    """Render one sheet: thumbnails with their label lines under each, row by row."""
    sheet_width = COLUMN_COUNT * (THUMB_WIDTH_PX + TILE_GAP_PX) + TILE_GAP_PX
    sheet_height = sum(row_height(row) for row in sheet_rows) + TILE_GAP_PX
    sheet = Image.new("RGB", (sheet_width, sheet_height), BACKGROUND_COLOUR)
    draw = ImageDraw.Draw(sheet)
    top_y = TILE_GAP_PX
    for row in sheet_rows:
        for column_index, tile in enumerate(row):
            left_x = TILE_GAP_PX + column_index * (THUMB_WIDTH_PX + TILE_GAP_PX)
            sheet.paste(tile["thumb"], (left_x, top_y))
            text_y = top_y + tile["thumb"].height
            for line_index, line in enumerate(tile["label"]):
                draw.text((left_x, text_y + line_index * LABEL_LINE_HEIGHT_PX), line, fill=TEXT_COLOUR, font=font)
        top_y += row_height(row)
    return sheet


def sheet_output_paths(sheet_count, sheet_stem_path):
    """sheet_stem_path for one sheet, otherwise drive_contact_sheet_1.jpg, _2.jpg, ..."""
    if sheet_count == 1:
        return [sheet_stem_path]
    return [sheet_stem_path.with_name(f"{sheet_stem_path.stem}_{sheet_number}.jpg") for sheet_number in range(1, sheet_count + 1)]


def main():
    """Select, download, draw, write the CSV, then delete the downloaded PNGs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch-dir", type=Path, default=DEFAULT_SCRATCH_DIR,
                        help="scratch root: drives/ (pose CSVs), drive_frames/, the sheet(s) and the selection CSV")
    scratch_dir = parser.parse_args().scratch_dir
    drives_dir = scratch_dir / "drives"
    frames_dir = scratch_dir / "drive_frames"
    sheet_stem_path = scratch_dir / "drive_contact_sheet.jpg"
    selection_csv_path = scratch_dir / "drive_contact_sheet.csv"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    weather_rows = read_weather_rows()
    sequences = sorted(weather_rows)
    reference = find_reference(load_poses(ensure_pose_csv(REFERENCE_SEQUENCE, drives_dir)))
    font = ImageFont.load_default(size=LABEL_FONT_SIZE)

    selection_rows, tiles, downloaded = [], [], []
    for sequence in sequences:
        poses = load_poses(ensure_pose_csv(sequence, drives_dir))
        selection = select_drive_frame(poses, reference)
        timestamp_us = int(poses.timestamp_us[selection.row_index])
        speed = float(speed_mps(poses.velocity_enu[selection.row_index : selection.row_index + 1])[0])
        png_path = download_frame(sequence, timestamp_us, frames_dir)
        downloaded.append(png_path)
        with Image.open(png_path) as frame:
            thumb = fit_width(frame.convert("RGB"))
        tiles.append({"thumb": thumb, "label": tile_label_lines(sequence, weather_rows[sequence], selection.matched)})
        selection_rows.append(
            {
                "sequence": sequence,
                "timestamp_us": timestamp_us,
                "distance_to_reference_m": selection.distance_m,
                "matched": selection.matched,
                "speed_mps": speed,
            }
        )

    sheets = split_rows_into_sheets(group_rows(tiles))
    for sheet_rows, output_path in zip(sheets, sheet_output_paths(len(sheets), sheet_stem_path)):
        draw_sheet(sheet_rows, font).save(output_path, quality=JPEG_QUALITY)

    with open(selection_csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SELECTION_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(selection_rows)

    for png_path in downloaded:
        png_path.unlink()


if __name__ == "__main__":
    main()
