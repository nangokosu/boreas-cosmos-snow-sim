"""Write a minimal on-disk pyboreas sequence (poses CSV + calib files, no images) for tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

# pyboreas Calib() loads exactly these four matrices; Sequence only needs them to exist and parse.
CALIB_FILENAMES = ("P_camera.txt", "T_applanix_lidar.txt", "T_camera_lidar.txt", "T_radar_lidar.txt")
# Header of applanix/camera_poses.csv as in real Boreas drives (column order is what pyboreas indexes).
CAMERA_POSES_HEADER = (
    "GPSTime,easting,northing,altitude,vel_east,vel_north,vel_up,roll,pitch,heading,angvel_z,angvel_y,angvel_x"
)


def write_fake_boreas_sequence(
    boreas_root: Path,
    sequence_id: str,
    timestamps_us: np.ndarray,
    positions_enu: np.ndarray,
    velocities_enu: np.ndarray,
    headings_rad: np.ndarray | None = None,
) -> Path:
    """Create `<boreas_root>/<sequence_id>/{applanix/camera_poses.csv, calib/*.txt}` loadable by pyboreas.Sequence.

    Args:
        boreas_root: directory that will hold the sequence folder.
        sequence_id: folder name, e.g. `boreas-2099-01-01-00-00`.
        timestamps_us: (N,) integer microsecond timestamps (written verbatim as the CSV GPSTime column).
        positions_enu: (N, 3) easting, northing, altitude in metres (written with repr precision).
        velocities_enu: (N, 3) east, north, up velocity in m/s.
        headings_rad: (N,) heading column (default zeros); roll, pitch and angular rates are written as 0.

    Returns:
        The sequence folder path.
    """
    sequence_dir = Path(boreas_root) / sequence_id
    (sequence_dir / "applanix").mkdir(parents=True, exist_ok=True)
    (sequence_dir / "calib").mkdir(parents=True, exist_ok=True)
    for calib_filename in CALIB_FILENAMES:
        np.savetxt(sequence_dir / "calib" / calib_filename, np.eye(4))

    headings = np.zeros(len(timestamps_us)) if headings_rad is None else headings_rad
    csv_lines = [CAMERA_POSES_HEADER]
    for frame_index, timestamp_us in enumerate(timestamps_us):
        easting, northing, altitude = positions_enu[frame_index]
        vel_east, vel_north, vel_up = velocities_enu[frame_index]
        # columns: GPSTime, e, n, alt, ve, vn, vu, roll, pitch, heading, angvel_z, angvel_y, angvel_x
        float_columns = [easting, northing, altitude, vel_east, vel_north, vel_up, 0.0, 0.0,
                         headings[frame_index], 0.0, 0.0, 0.0]
        # repr(float(...)) round-trips exactly and avoids numpy 2's "np.float64(...)" repr.
        csv_lines.append(",".join([str(int(timestamp_us))] + [repr(float(value)) for value in float_columns]))
    (sequence_dir / "applanix" / "camera_poses.csv").write_text("\n".join(csv_lines) + "\n")
    return sequence_dir
