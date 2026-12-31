"""Smoke test for scripts/synthesis/contact_sheet.py: fake viability dir, contact sheet and pair PNGs written."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

av = pytest.importorskip("av")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "synthesis" / "contact_sheet.py"
FAKE_WIDTH = 64
FAKE_HEIGHT = 48
FAKE_FRAME_COUNT = 3


def write_fake_mp4(path, frame_count):
    """Write a tiny H.264 MP4 of flat grey frames with av."""
    container = av.open(str(path), mode="w")
    stream = container.add_stream("libx264", rate=10)
    stream.width, stream.height, stream.pix_fmt = FAKE_WIDTH, FAKE_HEIGHT, "yuv420p"
    for frame_index in range(frame_count):
        frame_array = np.full((FAKE_HEIGHT, FAKE_WIDTH, 3), 40 * frame_index, dtype=np.uint8)
        for packet in stream.encode(av.VideoFrame.from_ndarray(frame_array, format="rgb24")):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def test_contact_sheet_and_pair_written_with_grid_size(tmp_path):
    spec = importlib.util.spec_from_file_location("contact_sheet", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Fake window "straight": source frames as PNGs and a synthetic snow clip under the nano output layout.
    frames_dir = tmp_path / "cosmos3_inputs" / "straight" / "frames"
    frames_dir.mkdir(parents=True)
    for frame_index in range(FAKE_FRAME_COUNT):
        Image.fromarray(np.full((FAKE_HEIGHT, FAKE_WIDTH, 3), 90, dtype=np.uint8)).save(frames_dir / f"{frame_index:04d}.png")
    snow_dir = tmp_path / "cosmos3_outputs" / module.GENERATOR_MODEL / "straight" / "snow"
    snow_dir.mkdir(parents=True)
    write_fake_mp4(snow_dir / "output.mp4", FAKE_FRAME_COUNT)

    # Real-snow row: one matched column (frame 1, the pair frame) and "no match" elsewhere.
    real_dir = tmp_path / "real_compare" / "straight"
    real_dir.mkdir(parents=True)
    Image.fromarray(np.full((FAKE_HEIGHT, FAKE_WIDTH, 3), 200, dtype=np.uint8)).save(real_dir / "1.png")
    (real_dir / "matches.json").write_text(json.dumps({"drive": "fake-drive", "columns": [
        {"frame_index": 1, "query_timestamp_us": 1, "matched_timestamp_us": 2, "distance_m": 1.5, "heading_diff_deg": 0.0}]}))

    module.main(["--viability-dir", str(tmp_path), "--weathers", "snow"])

    sheet = Image.open(tmp_path / "contact_sheet_snow.png")
    thumb_height = round(FAKE_HEIGHT * module.THUMB_WIDTH / FAKE_WIDTH)
    expected_width = module.LABEL_WIDTH + module.NUM_COLUMNS * module.THUMB_WIDTH + (module.NUM_COLUMNS - 1) * module.COLUMN_GAP
    expected_height = module.HEADER_HEIGHT + 3 * (thumb_height + module.ROW_GAP)
    assert sheet.size == (expected_width, expected_height)
    pair = Image.open(tmp_path / "pair_straight_snow.png")
    assert pair.size == (3 * FAKE_WIDTH + 2 * module.PAIR_GAP, module.PAIR_LABEL_HEIGHT + FAKE_HEIGHT)


def test_non_nano_model_suffixes_sheet_and_pair_names(tmp_path):
    spec = importlib.util.spec_from_file_location("contact_sheet", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    frames_dir = tmp_path / "cosmos3_inputs" / "straight" / "frames"
    frames_dir.mkdir(parents=True)
    for frame_index in range(FAKE_FRAME_COUNT):
        Image.fromarray(np.full((FAKE_HEIGHT, FAKE_WIDTH, 3), 90, dtype=np.uint8)).save(frames_dir / f"{frame_index:04d}.png")
    snow_dir = tmp_path / "cosmos3_outputs" / "nano_depth" / "straight" / "snow"
    snow_dir.mkdir(parents=True)
    write_fake_mp4(snow_dir / "output.mp4", FAKE_FRAME_COUNT)
    module.main(["--viability-dir", str(tmp_path), "--weathers", "snow", "--no-real", "--model", "nano_depth"])
    assert (tmp_path / "contact_sheet_snow_nano_depth.png").exists()
    assert (tmp_path / "pair_straight_snow_nano_depth.png").exists()
