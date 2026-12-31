"""Tests for the pyboreas adapter."""

from pathlib import Path

import numpy as np
import pytest

from boreas_cosmos_diffusion.boreas_io import load_camera_track
from helpers.fake_boreas import write_fake_boreas_sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_BOREAS_ROOT = REPO_ROOT / "data" / "raw" / "boreas"
REAL_SEQUENCE_ID = "boreas-2021-04-08-12-44"  # clear train drive
# Large ENU offset (UTM-like) and 1e5 µs spacing; a timestamp >2^53 / 1e6 style value would expose float rounding.
FAKE_SEQUENCE_ID = "boreas-2099-01-01-00-00"
FAKE_FIRST_TIMESTAMP_US = 1_617_900_271_209_806
FAKE_FRAME_PERIOD_US = 100_001
FAKE_NUM_FRAMES = 5
FAKE_ENU_OFFSET_M = np.array([6.0e5, 4.8e6, 100.0])


def test_load_camera_track_fields_and_dtypes(tmp_path):
    """Timestamps stay exact int64 µs; poses/velocities are float64 with the documented shapes."""
    timestamps_us = FAKE_FIRST_TIMESTAMP_US + FAKE_FRAME_PERIOD_US * np.arange(FAKE_NUM_FRAMES, dtype=np.int64)
    positions_enu = FAKE_ENU_OFFSET_M + np.arange(FAKE_NUM_FRAMES)[:, None] * np.array([1.0, 0.5, 0.0])
    velocities_enu = np.tile(np.array([1.0, 0.5, 0.1]), (FAKE_NUM_FRAMES, 1))
    write_fake_boreas_sequence(tmp_path, FAKE_SEQUENCE_ID, timestamps_us, positions_enu, velocities_enu)

    track = load_camera_track(tmp_path, FAKE_SEQUENCE_ID)

    assert track.sequence_id == FAKE_SEQUENCE_ID
    assert track.timestamps_us.dtype == np.int64
    np.testing.assert_array_equal(track.timestamps_us, timestamps_us)
    assert track.poses_enu.shape == (FAKE_NUM_FRAMES, 4, 4) and track.poses_enu.dtype == np.float64
    assert track.velocities_enu.shape == (FAKE_NUM_FRAMES, 3) and track.velocities_enu.dtype == np.float64
    np.testing.assert_allclose(track.poses_enu[:, :3, 3], positions_enu, rtol=0, atol=1e-9)
    np.testing.assert_allclose(track.velocities_enu, velocities_enu)


def test_only_boreas_io_imports_pyboreas():
    """The single-adapter rule: no other module under src/ mentions pyboreas imports."""
    import_prefixes = ("import pyboreas", "from pyboreas")
    offenders = [
        str(path)
        for path in (REPO_ROOT / "src").rglob("*.py")
        if path.name != "boreas_io.py"
        and any(line.lstrip().startswith(import_prefixes) for line in path.read_text().splitlines())
    ]
    assert offenders == []


@pytest.mark.realdata
def test_load_real_drive_poses():
    """One synced drive (poses + calib only) loads with ascending int64 timestamps and sane shapes."""
    track = load_camera_track(REAL_BOREAS_ROOT, REAL_SEQUENCE_ID)
    assert track.timestamps_us.dtype == np.int64 and np.all(np.diff(track.timestamps_us) > 0)
    assert track.poses_enu.shape == (len(track.timestamps_us), 4, 4)
    assert track.velocities_enu.shape == (len(track.timestamps_us), 3)
