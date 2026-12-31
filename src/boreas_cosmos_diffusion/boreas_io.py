"""Single import point for pyboreas: load a run and read its camera frames' poses, velocities and timestamps.

pyboreas (asrl-pyboreas==2.0.0) supplies sequence loading, per-frame T_enu_camera poses and ENU velocities; this
module only adapts them to plain numpy arrays. No other module imports pyboreas.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyboreas.data.bounding_boxes import BoundingBox, BoundingBoxes  # noqa: F401  (re-exported: hand-label reader)
from pyboreas.data.calib import Calib  # noqa: F401  (re-exported: visual_check loads calib/ through it)
from pyboreas.data.sequence import Sequence
from pyboreas.data.splits import odom_train  # noqa: F401  (re-exported: scripts/enumerate_drives.py lists public-GT sequences)
from pyboreas.utils.utils import yawPitchRollToRot  # noqa: F401  (re-exported with the label reader)


def detection_overlap():
    """pyboreas's (boxOverlap, MIN_OVERLAP). Imported on use: its module needs shapely, which is not installed by
    default."""
    from pyboreas.eval.detection import MIN_OVERLAP, boxOverlap

    return boxOverlap, MIN_OVERLAP


@dataclass(frozen=True)
class CameraTrack:
    """Camera timeline of one run, read from applanix/camera_poses.csv (no images needed).

    Attributes:
        sequence_id: pyboreas folder name, e.g. `boreas-2021-04-08-12-44`.
        timestamps_us: (N,) int64 frame timestamps in microseconds, ascending, parsed from each frame's file stem
            (`frame.frame`, a string) — never from `frame.timestamp` (float seconds; ×1e6 can round 1 µs off and
            then the S3 key `<ts>.png` no longer matches).
        poses_enu: (N, 4, 4) float64 T_enu_camera. Kept float64: ENU translations are large, float32 loses cm.
        velocities_enu: (N, 3) float64 ENU velocity in m/s.
    """

    sequence_id: str
    timestamps_us: np.ndarray
    poses_enu: np.ndarray
    velocities_enu: np.ndarray


def load_camera_track(boreas_root: Path, sequence_id: str) -> CameraTrack:
    """Load a run's camera poses/velocities through pyboreas.

    Args:
        boreas_root: directory containing `boreas-<sequence>` folders.
        sequence_id: folder name, e.g. `boreas-2021-04-08-12-44`.

    Returns:
        The run's CameraTrack (float64 poses and velocities).
    """
    # Frames are built from camera_poses.csv rows when it exists, so camera/ may be empty (pyboreas only warns).
    sequence = Sequence(str(boreas_root), [sequence_id])
    camera_frames = sequence.camera_frames
    # frame.frame is the timestamp stem (µs string); int() keeps it exact, unlike frame.timestamp (float seconds).
    timestamps_us = np.array([int(frame.frame) for frame in camera_frames], dtype=np.int64)
    poses_enu = np.stack([frame.pose for frame in camera_frames]).astype(np.float64, copy=False)
    # frame.velocity is (6, 1): rows 0-2 linear ENU velocity, rows 3-5 angular.
    velocities_enu = np.stack([frame.velocity[:3, 0] for frame in camera_frames]).astype(np.float64, copy=False)
    return CameraTrack(sequence_id, timestamps_us, poses_enu, velocities_enu)


def camera_image_paths(boreas_root: Path, sequence_id: str, start_us: int, end_us: int) -> list:
    """[(timestamp_us, PNG path)] of the camera frames with start_us <= timestamp < end_us (files are not opened)."""
    sequence = Sequence(str(boreas_root), [sequence_id])
    return [(int(frame.frame), Path(frame.path)) for frame in sequence.camera_frames if start_us <= int(frame.frame) < end_us]


def lidar_scan_timestamps_us(boreas_root: Path, sequence_id: str, start_us: int, end_us: int) -> list:
    """Mid-scan stems of the scan files on disk with start_us <= stem < end_us (files are not opened)."""
    sequence = Sequence(str(boreas_root), [sequence_id])
    return [int(frame.frame) for frame in sequence.lidar_frames
            if start_us <= int(frame.frame) < end_us and Path(frame.path).is_file()]


def iter_lidar_scans(boreas_root: Path, sequence_id: str, start_us: int, end_us: int):
    """Yield the raw (not motion-compensated) scans whose mid-scan file stem lies in [start_us, end_us); scans
    listed in lidar_poses.csv but missing on disk are skipped.

    Each scan is (N, 6) [x, y, z, intensity, ring, time]: lidar frame at each point's measure time, time in epoch
    seconds float64 (pyboreas adds the mid-scan stem to the stored relative time).
    """
    sequence = Sequence(str(boreas_root), [sequence_id])
    for frame in sequence.lidar_frames:
        if start_us <= int(frame.frame) < end_us and Path(frame.path).is_file():
            frame.load_data()
            yield frame.points
            frame.unload_data()
