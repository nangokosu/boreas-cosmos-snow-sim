"""Smoke test for scripts/synthesis/prepare_clips.py: frame mapping, crop and video frame count."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

av = pytest.importorskip("av")
pytest.importorskip("skimage")  # prepare_clips imports skimage; the shared .venv lacks it (run in a venv that has it)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "synthesis" / "prepare_clips.py"


def test_prepare_window_maps_frames_and_crops(tmp_path):
    spec = importlib.util.spec_from_file_location("prepare_clips", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Tiny fake frames with the Boreas aspect (2448x2048 = 1.195): 120 wide x 100 high; timestamps 0.1 s apart.
    timestamps = [1_000_000 + step * 100_000 for step in range(4)]
    paths = []
    for frame_index, timestamp in enumerate(timestamps):
        path = tmp_path / f"{timestamp}.png"
        Image.fromarray(np.full((100, 120, 3), 40 * frame_index, dtype=np.uint8)).save(path)
        paths.append(path)
    # Fake depth: a ramp, so min/max scaling is exercised.
    depth_estimator = lambda frame: np.arange(frame.shape[0] * frame.shape[1], dtype=np.float32).reshape(frame.shape[:2])
    output_dir = tmp_path / "out"
    meta = module.prepare_window(paths, timestamps, output_dir, depth_estimator, canny_sigma=1.0)
    # 4:3 kept height for width 120 is 90, so 10 rows are removed, split 5/5.
    assert (meta["crop_rows_top"], meta["crop_rows_bottom"], meta["aspect"], meta["fps"]) == (5, 5, "4:3", 10)
    frame_map = json.loads((output_dir / "frame_map.json").read_text())["frame_index_to_timestamp_us"]
    assert frame_map == {str(index): ts for index, ts in enumerate(timestamps)}
    for video_name in ("source.mp4", "depth.mp4", "edge.mp4"):
        with av.open(str(output_dir / video_name)) as container:
            assert sum(1 for _ in container.decode(video=0)) == len(timestamps)
    assert len(list((output_dir / "frames").glob("*.png"))) == len(timestamps)
