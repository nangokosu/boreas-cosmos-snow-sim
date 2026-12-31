"""Smoke test for scripts/drive_contact_sheet.py frame selection: fake pose arrays, no network."""
import importlib.util
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "drive_contact_sheet.py"


def load_script_module():
    """Import drive_contact_sheet.py by path without running its main()."""
    spec = importlib.util.spec_from_file_location("drive_contact_sheet", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_select_drive_frame_same_heading_then_mid_time_fallback():
    """Stopped and wrong-heading frames are skipped; with no same-heading candidate the mid-time moving frame is used."""
    sheet = load_script_module()
    reference = sheet.ReferencePoint(east_north_m=np.array([0.0, 0.0]), heading_deg=0.0)
    # Rows: stopped at the reference; moving east 1 m away (match); moving west 0.5 m away (wrong heading);
    # moving east 100 m away (too far).
    poses = sheet.DrivePoses(
        timestamp_us=np.array([0, 1_000_000, 2_000_000, 3_000_000], dtype=np.int64),
        position_enu=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.0, 0.0], [100.0, 0.0, 0.0]]),
        velocity_enu=np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [-10.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
    )
    selection = sheet.select_drive_frame(poses, reference)
    assert (selection.row_index, selection.matched) == (1, True)
    assert selection.distance_m == 1.0

    # Only a wrong-heading frame is near: fallback to the moving frame nearest the drive's mid-time (1.5 s).
    poses_wrong_heading_only = sheet.DrivePoses(
        timestamp_us=np.array([0, 1_000_000, 2_000_000], dtype=np.int64),
        position_enu=np.array([[0.5, 0.0, 0.0], [100.0, 0.0, 0.0], [200.0, 0.0, 0.0]]),
        velocity_enu=np.array([[-10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
    )
    fallback = sheet.select_drive_frame(poses_wrong_heading_only, reference)
    assert fallback.matched is False
    assert fallback.row_index == 1
