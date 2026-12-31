"""Disk-bounded streaming download of Boreas camera frames.

Anonymous `aws s3 sync --no-sign-request
--exclude '*' --include ...`, syncing only the needed subfolder. Raw PNGs (~3.2 MB each) never accumulate: each
batch is row-cropped to `crop_aspect` (full width kept), resized to the largest size inside `camera_pixel_bounds`,
stored as a JPEG, and its PNGs are deleted before the next batch (configs/data_prep.yaml).

Timestamp list (`--timestamps-file`, written by `data_prep --stage labels`): one integer microsecond timestamp
(the camera frame file stem) per row. `.npy` = 1-D integer array; any other extension = text/CSV whose first
comma-separated column is the timestamp (a header row is skipped if it is not an integer).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import numpy as np
import yaml
from PIL import Image

# Camera frames live in <sequence>/camera/<timestamp_us>.png (pyboreas layout).
CAMERA_FOLDER_NAME = "camera"
BYTES_PER_GIB = 1024 ** 3

# Allowed deviation (pixels) of the stored height from the exact aspect ratio, from integer rounding.
ASPECT_TOLERANCE_PIXELS = 1

# A command runner: takes the argv list and raises on failure (injected so tests avoid the network).
CommandRunner = Callable[[List[str]], None]


def build_sync_command(sequence_id: str, raw_root: Path, include_patterns: Sequence[str], download_config: Dict,
                       subfolder: str = "") -> List[str]:
    """Build an anonymous, filtered `aws s3 sync` argv list.

    Args:
        sequence_id: S3 prefix / folder name, e.g. `boreas-2021-04-08-12-44`.
        raw_root: local pyboreas root that will contain the sequence folder.
        include_patterns: key patterns relative to the synced folder.
        download_config: `download` block of configs/data_prep.yaml (needs `bucket`).
        subfolder: folder inside the sequence to sync ("" = whole prefix); narrowing it shrinks the S3 listing.

    Returns:
        argv list; `--exclude '*'` precedes the includes because later AWS CLI filters take precedence.
    """
    # Source and destination are the same relative folder, so pyboreas's layout is kept.
    relative_folder = f"{sequence_id}/{subfolder}" if subfolder else sequence_id
    command = ["aws", "s3", "sync", f"s3://{download_config['bucket']}/{relative_folder}",
               str(raw_root / relative_folder), "--no-sign-request", "--no-progress", "--exclude", "*"]
    for include_pattern in include_patterns:
        command.extend(["--include", include_pattern])
    return command


def subprocess_run(command: List[str]) -> None:
    """Run argv (never through a shell); a non-zero exit raises CalledProcessError."""
    subprocess.run(command, check=True)


def download_poses_and_calib(sequence_id: str, raw_root: Path, download_config: Dict,
                             run_command: CommandRunner) -> Path:
    """Fetch only applanix/camera_poses.csv and calib/ of one run.

    Args:
        sequence_id: pyboreas folder name.
        raw_root: local pyboreas root.
        download_config: `download` config block.
        run_command: command runner.

    Returns:
        The local sequence folder.
    """
    run_command(build_sync_command(sequence_id, raw_root, download_config["poses_and_calib_patterns"],
                                   download_config))
    return raw_root / sequence_id


def crop_box_for_aspect(height: int, width: int, aspect_label: str) -> tuple:
    """PIL crop box (left, top, right, bottom) keeping the full width and center-cropping rows to the aspect.

    Same rule as `crop_rows` in scripts/synthesis/prepare_clips.py: kept height = width * aspect_h /
    aspect_w, removed rows split equally with the extra row at the bottom.

    Raises:
        ValueError: the frame is wider than the aspect (would need column crops).
    """
    aspect_width, aspect_height = (int(part) for part in aspect_label.split(":"))
    kept_height = round(width * aspect_height / aspect_width)
    if kept_height > height:
        raise ValueError(f"frame {width}x{height} is wider than {aspect_label}; column crop not implemented")
    removed_rows = height - kept_height
    top = removed_rows // 2
    return 0, top, width, height - (removed_rows - top)


def size_within_pixel_bounds(aspect_width: int, aspect_height: int, min_pixels: int, max_pixels: int) -> tuple:
    """Largest integer (width, height) of the aspect with min_pixels <= width * height <= max_pixels.

    Height is round(width * aspect_height / aspect_width), so the aspect is met within one pixel.

    Raises:
        ValueError: no integer size fits the bounds.
    """
    # Upper bound on width: width * (width * ah / aw) <= max_pixels.
    start_width = math.isqrt(max_pixels * aspect_width // aspect_height) + 1
    for width in range(start_width, 0, -1):
        height = round(width * aspect_height / aspect_width)
        if width * height < min_pixels:
            break
        if (width * height <= max_pixels
                and abs(width * aspect_height / aspect_width - height) <= ASPECT_TOLERANCE_PIXELS):
            return width, height
    raise ValueError(f"no {aspect_width}:{aspect_height} size fits [{min_pixels}, {max_pixels}] pixels")


def read_timestamps_file(timestamps_path: Path) -> List[int]:
    """Read the per-drive timestamp list (format in the module docstring)."""
    if timestamps_path.suffix == ".npy":
        return [int(timestamp) for timestamp in np.load(timestamps_path)]
    timestamps = []
    for line in timestamps_path.read_text().splitlines():
        first_column = line.split(",")[0].strip()
        if first_column.lstrip("-").isdigit():
            timestamps.append(int(first_column))
    return timestamps


def stream_camera_frames(sequence_id: str, raw_root: Path, timestamps_us: Sequence[int], output_dir: Path,
                         download_config: Dict, preprocess_config: Dict, run_command: CommandRunner) -> List[Path]:
    """Download the given camera frames in batches, crop + resize each to a JPEG, delete the PNGs.

    Resumable: timestamps whose JPEG already exists in `output_dir` are skipped.

    Args:
        sequence_id: pyboreas folder name.
        raw_root: local pyboreas root (transient PNG location).
        timestamps_us: 5 Hz frame timestamps (image file stems) to fetch.
        output_dir: destination of `<timestamp>.jpg` files.
        download_config: `download` config block (`frames_per_batch`).
        preprocess_config: `preprocess` config block (`camera_pixel_bounds`, `crop_aspect`, `jpeg_quality`).
        run_command: command runner.

    Returns:
        JPEG paths in input order.

    Raises:
        FileNotFoundError: a requested PNG is absent after its batch's sync (sync skips missing keys silently).
        OSError: free disk is below the configured minimum before a batch.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    camera_dir = raw_root / sequence_id / CAMERA_FOLDER_NAME
    aspect_width, aspect_height = (int(part) for part in preprocess_config["crop_aspect"].split(":"))
    min_pixels, max_pixels = preprocess_config["camera_pixel_bounds"]
    output_size = size_within_pixel_bounds(aspect_width, aspect_height, min_pixels, max_pixels)
    min_free_bytes = download_config["min_free_gb"] * BYTES_PER_GIB
    # Step 1: resume - only timestamps without a JPEG still need fetching.
    # dict.fromkeys drops duplicate timestamps (a second pass would hit an already-deleted PNG), keeping order.
    pending = [timestamp for timestamp in dict.fromkeys(timestamps_us)
               if not (output_dir / f"{timestamp}.jpg").is_file()]
    batch_size = download_config["frames_per_batch"]
    for batch_start in range(0, len(pending), batch_size):
        batch = pending[batch_start:batch_start + batch_size]
        # Step 2: refuse the batch when the disk is nearly full (raw_root may not exist yet: check its parent).
        free_bytes = shutil.disk_usage(raw_root if raw_root.exists() else raw_root.parent).free
        if free_bytes < min_free_bytes:
            raise OSError(f"free disk {free_bytes} B is below the minimum {min_free_bytes} B; refusing batch")
        run_command(build_sync_command(sequence_id, raw_root, [f"{timestamp}.png" for timestamp in batch],
                                       download_config, subfolder=CAMERA_FOLDER_NAME))
        # Step 3: verify every requested PNG arrived (sync silently skips missing keys).
        for timestamp in batch:
            if not (camera_dir / f"{timestamp}.png").is_file():
                raise FileNotFoundError(f"camera frame {timestamp} missing after sync: {camera_dir}")
        # Step 4: center-crop rows to the aspect, resize to the pixel-budget size, save JPEG, delete the PNG.
        for timestamp in batch:
            png_path = camera_dir / f"{timestamp}.png"
            with Image.open(png_path) as source_image:
                rgb_image = source_image.convert("RGB")
                crop_box = crop_box_for_aspect(rgb_image.height, rgb_image.width, preprocess_config["crop_aspect"])
                # Write to a temp name then rename atomically, so a kill never leaves a partial .jpg that resume skips.
                temporary_path = output_dir / f"{timestamp}.jpg.tmp"
                rgb_image.crop(crop_box).resize(output_size, Image.LANCZOS).save(
                    temporary_path, format="JPEG", quality=preprocess_config["jpeg_quality"])
                os.replace(temporary_path, output_dir / f"{timestamp}.jpg")
            png_path.unlink()
    return [output_dir / f"{timestamp}.jpg" for timestamp in timestamps_us]


def frame_status(frames_root: Path, expected_timestamps_by_drive: Dict[str, Sequence[int]]) -> Dict[str, tuple]:
    """JPEGs on disk vs expected, per drive.

    Args:
        frames_root: folder holding one `<run_id>/` JPEG folder per drive.
        expected_timestamps_by_drive: run id -> expected frame timestamps.

    Returns:
        run id -> (jpegs present, jpegs expected).
    """
    return {run_id: (sum((frames_root / run_id / f"{timestamp}.jpg").is_file() for timestamp in timestamps),
                     len(timestamps))
            for run_id, timestamps in expected_timestamps_by_drive.items()}


def main() -> None:
    """CLI: `--status --expected <csv run_id,timestamp_us>` or `--poses-and-calib <run_id>...`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data_prep.yaml"))
    parser.add_argument("--status", action="store_true", help="print JPEGs on disk vs expected per drive")
    parser.add_argument("--expected", type=Path, help="CSV with columns run_id,timestamp_us (used by --status)")
    parser.add_argument("--frames-root", type=Path, default=Path("data/processed/frames"))
    parser.add_argument("--stream-frames", metavar="RUN_ID", help="download + preprocess frames of this run")
    parser.add_argument("--timestamps-file", type=Path, help="timestamp list for --stream-frames (see docstring)")
    parser.add_argument("--poses-and-calib", nargs="*", metavar="RUN_ID", help="sync poses+calib for these runs")
    args = parser.parse_args()
    if args.status and args.expected is None:
        parser.error("--status requires --expected")
    if args.stream_frames and args.timestamps_file is None:
        parser.error("--stream-frames requires --timestamps-file")
    config = yaml.safe_load(args.config.read_text())
    download_config = config["download"]
    if args.poses_and_calib:
        for run_id in args.poses_and_calib:
            download_poses_and_calib(f"boreas-{run_id}", Path(download_config["raw_root"]), download_config,
                                     subprocess_run)
    if args.stream_frames:
        stream_camera_frames(f"boreas-{args.stream_frames}", Path(download_config["raw_root"]),
                             read_timestamps_file(args.timestamps_file), args.frames_root / args.stream_frames,
                             download_config, config["preprocess"], subprocess_run)
    if args.status:
        expected_by_drive = defaultdict(list)
        with args.expected.open() as expected_file:
            for row in csv.DictReader(expected_file):
                expected_by_drive[row["run_id"]].append(int(row["timestamp_us"]))
        for run_id, (present, expected) in frame_status(args.frames_root, expected_by_drive).items():
            print(f"{run_id}: {present}/{expected} JPEGs")


if __name__ == "__main__":
    main()
