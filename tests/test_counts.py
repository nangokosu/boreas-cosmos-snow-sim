"""Smoke test for the counts script: per-role totals; test rows never move computed values."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from counts import write_outputs  # noqa: E402
from boreas_cosmos_diffusion.segments import LABEL_TRAIN  # noqa: E402

QUERY_RATE_HZ = 5.0            # test value: fake query rate
PRE_ROLL_US = 2_000_000        # test value: fake past window
FRAME_STEP_US = 100_000        # test value: fake native grid


def _row(run_id, drive_role, role, num_frames, first_us, last_us, source="real", segment=LABEL_TRAIN):
    """One episodes.csv row with the columns the counts script reads."""
    return {"run_id": run_id, "drive_role": drive_role, "segment": segment, "role": role, "weather": "x",
            "source": source, "synth_weather": "", "num_frames": num_frames, "first_timestamp_us": first_us,
            "last_timestamp_us": last_us}


def _run(tmp_path, rows, gpu_hours_budget):
    """Run write_outputs on fake episodes + frame lists + segments.json; return the results dict."""
    frame_list_dir = tmp_path / "frame_lists"
    frame_list_dir.mkdir(exist_ok=True)
    for run_id in {row["run_id"] for row in rows}:
        np.save(frame_list_dir / f"{run_id}.npy", np.arange(0, 100_000_000, FRAME_STEP_US, dtype=np.int64))
    segments_path = tmp_path / "segments.json"
    segments_path.write_text(json.dumps({"segment_buffer_m": 488.5, "segment_buffer_derivation": {"buffer_m": 488.5}}))
    return write_outputs(pd.DataFrame(rows), tmp_path / "out", query_rate_hz=QUERY_RATE_HZ, pre_roll_us=PRE_ROLL_US,
                         frame_list_dir=frame_list_dir, raw_frame_bytes=1000, segments_path=segments_path,
                         gpu_hours_budget=gpu_hours_budget, gpu_hours_per_clip=0.5)


def test_per_role_totals_and_test_rows_do_not_move_synthetic_count(tmp_path):
    """Query frames, minutes and native frames sum per drive_role; the synthetic clip count ignores test rows."""
    train_rows = [_row("clear_train_a", "clear_train", "train", 50, 10_000_000, 20_000_000),
                  _row("clear_train_a", "clear_train", "train", 30, 30_000_000, 40_000_000),
                  _row("clear_val_a", "clear_val", "val", 10, 50_000_000, 51_000_000)]
    test_rows = [_row("t_a", "test", "test_train_segment", 999, 10_000_000, 90_000_000)]
    results = _run(tmp_path, train_rows, gpu_hours_budget=10.0)
    results_with_test = _run(tmp_path, train_rows + test_rows, gpu_hours_budget=10.0)
    assert results["roles"]["clear_train"]["frames"] == 80
    assert results["roles"]["clear_train"]["minutes"] == 80 / QUERY_RATE_HZ / 60
    # Windows [8 s, 20 s] and [28 s, 40 s] at 0.1 s: 121 frames each, disjoint.
    assert results["roles"]["clear_train"]["native_frames"] == 242
    assert results["roles"]["clear_train"]["download_bytes"] == 242 * 1000
    assert results["synthetic_clips"] == 20
    assert results_with_test["synthetic_clips"] == results["synthetic_clips"]
    assert results_with_test["roles"]["clear_train"] == results["roles"]["clear_train"]
    assert results_with_test["test_roles"]["test"]["frames"] == 999
    assert (tmp_path / "out" / "counts.csv").exists() and (tmp_path / "out" / "counts.md").exists()
