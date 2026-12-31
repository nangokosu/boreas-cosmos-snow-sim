"""Smoke test for enumerate_drives.merge_rows (fake sequences and counts, no network)."""
import importlib.util
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "enumerate_drives.py"
spec = importlib.util.spec_from_file_location("enumerate_drives", SCRIPT_PATH)
enumerate_drives = importlib.util.module_from_spec(spec)
spec.loader.exec_module(enumerate_drives)

EXISTING_ROW = {"dataset": "Boreas", "sequence": "2021-04-08-12-44", "route": "Glen Shields", "tags": "Sun;Loop",
                "tag_source": "website", "weather": "clear"}


def test_merge_preserves_existing_adds_all_and_merges_tags():
    odom_ids = enumerate_drives.sequence_ids()
    assert len(odom_ids) == 31 and "2021-04-08-12-44" in odom_ids
    fake_ids = ["2021-04-08-12-44", "2020-11-26-13-58"]
    stats = {sequence: (1000, 100.0) for sequence in fake_ids}
    rows = enumerate_drives.merge_rows(fake_ids, [EXISTING_ROW], stats, {})
    assert {key: rows[0][key] for key in EXISTING_ROW} == EXISTING_ROW
    assert rows[1]["tag_source"] == "missing" and rows[1]["tags"] == ""
    assert rows[1]["est_camera_gb"] == 3.2 and rows[1]["start_local_time"] == "2020-11-26T13:58"
    merged = enumerate_drives.merge_rows(fake_ids, [EXISTING_ROW], stats,
                                         {"2020-11-26-13-58": {"tags": "Sun", "route": "Alternate"},
                                          "2021-04-08-12-44": {"tags": "Rain"}})
    assert merged[1]["tags"] == "Sun" and merged[1]["tag_source"] == "hand"
    assert merged[0]["tags"] == "Sun;Loop"
    hand_row = {**merged[1]}
    reedited = enumerate_drives.merge_rows(fake_ids, [EXISTING_ROW, hand_row], stats,
                                           {"2020-11-26-13-58": {"tags": "Snow", "weather": "snow-patches"}})
    assert reedited[1]["tags"] == "Snow" and reedited[1]["weather"] == "snow-patches"
