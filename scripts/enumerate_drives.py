"""Enumerate every public-ground-truth original-Boreas sequence (pyboreas `odom_train`) into data/sequence_weather.csv.

Existing rows keep their values; new rows get frame count / duration from applanix/camera_poses.csv (the only file
downloaded per sequence). Tags are never guessed: unknown tags stay empty with tag_source=missing unless a
hand-filled --tags-csv (columns: sequence,tags[,route,weather]) supplies them (tag_source=hand). The hand CSV
overwrites tags, route and weather of rows whose tag_source is empty, missing or hand (so later edits take effect);
rows with tag_source=website are never overwritten.
"""
import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

from boreas_cosmos_diffusion.boreas_io import odom_train

REPO_ROOT = Path(__file__).resolve().parents[1]
WEATHER_CSV = REPO_ROOT / "data" / "sequence_weather.csv"
DEFAULT_SCRATCH_DIR = Path(tempfile.gettempdir()) / "boreas-drive-tags"
S3_POSES_TEMPLATE = "s3://boreas/boreas-{sequence}/applanix/camera_poses.csv"
# Rows from these tag sources are (re)written by the hand CSV; "website" rows are never overwritten.
HAND_OVERWRITABLE_SOURCES = ("", "missing", "hand")
# ~3.2 MB per raw camera PNG.
RAW_PNG_MB = 3.2
MB_PER_GB = 1000.0
MICROSECONDS_PER_SECOND = 1e6
COLUMNS = ["dataset", "sequence", "route", "tags", "tag_source", "weather", "gt_public", "num_camera_frames",
           "est_camera_gb", "duration_s", "start_local_time"]


def sequence_ids(split=odom_train):
    """Return sorted bare sequence ids (e.g. 2021-04-08-12-44) from a pyboreas split list of [name] entries."""
    return sorted({entry[0].removeprefix("boreas-") for entry in split})


def start_local_time(sequence):
    """ISO local start time parsed from an id of the form YYYY-MM-DD-HH-MM."""
    year, month, day, hour, minute = sequence.split("-")
    return f"{year}-{month}-{day}T{hour}:{minute}"


def pose_stats(poses_csv_text):
    """(row count, duration in seconds) from camera_poses.csv text; first column is GPSTime in microseconds."""
    timestamps = [int(row[0]) for row in list(csv.reader(poses_csv_text.splitlines()))[1:] if row]
    return len(timestamps), (max(timestamps) - min(timestamps)) / MICROSECONDS_PER_SECOND


def fetch_pose_stats(sequence, drives_dir):
    """Download one sequence's camera_poses.csv into drives_dir (cached) and return pose_stats of it."""
    target = drives_dir / f"{sequence}.csv"
    if not target.exists():
        drives_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["aws", "s3", "cp", "--no-sign-request", S3_POSES_TEMPLATE.format(sequence=sequence),
                        str(target)], check=True)
    return pose_stats(target.read_text())


def merge_rows(sequences, existing_rows, frame_stats, tags_rows):
    """Build the output rows: existing rows keep every original value; tags_rows fill only missing tags."""
    existing = {row["sequence"]: dict(row) for row in existing_rows}
    out = []
    for sequence in sequences:
        row = existing.get(sequence) or {"dataset": "Boreas", "sequence": sequence, "route": "", "tags": "",
                                         "tag_source": "missing", "weather": ""}
        hand = tags_rows.get(sequence)
        if hand and row["tag_source"] in HAND_OVERWRITABLE_SOURCES:
            row.update(tags=hand["tags"], tag_source="hand")
            for key in ("route", "weather"):
                if hand.get(key):
                    row[key] = hand[key]
        num_frames, duration_s = frame_stats[sequence]
        row.update(gt_public=True, num_camera_frames=num_frames, duration_s=round(duration_s, 1),
                   est_camera_gb=round(num_frames * RAW_PNG_MB / MB_PER_GB, 1),
                   start_local_time=start_local_time(sequence))
        out.append(row)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tags-csv", type=Path, help="hand-filled CSV: sequence,tags[,route,weather]")
    parser.add_argument("--scratch-dir", type=Path, default=DEFAULT_SCRATCH_DIR,
                        help="scratch root; camera_poses CSVs are cached in <scratch-dir>/drives")
    args = parser.parse_args()
    drives_dir = args.scratch_dir / "drives"
    sequences = sequence_ids()
    with WEATHER_CSV.open() as handle:
        existing_rows = list(csv.DictReader(handle))
    tags_rows = {}
    if args.tags_csv:
        with args.tags_csv.open() as handle:
            tags_rows = {row["sequence"]: row for row in csv.DictReader(handle)}
    frame_stats = {sequence: fetch_pose_stats(sequence, drives_dir) for sequence in sequences}
    rows = merge_rows(sequences, existing_rows, frame_stats, tags_rows)
    with WEATHER_CSV.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rows, {sum(1 for row in rows if row['tags'])} with tags, "
          f"{sum(row['est_camera_gb'] for row in rows):.1f} GB total", file=sys.stderr)


if __name__ == "__main__":
    main()
