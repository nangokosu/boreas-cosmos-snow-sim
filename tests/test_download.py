"""Acceptance tests for download.py (fake aws runner, no network)."""

import importlib.util
from collections import namedtuple
from pathlib import Path

import pytest
from PIL import Image

from boreas_cosmos_diffusion.download import (build_sync_command, crop_box_for_aspect, size_within_pixel_bounds,
                                              stream_camera_frames)

SEQUENCE_ID = "boreas-2021-04-08-12-44"
DOWNLOAD_CONFIG = {"bucket": "boreas", "frames_per_batch": 2, "min_free_gb": 0.0}
# Tiny 4:3 bounds so the fixture image stays small: 16x12 = 192 px lies in [150, 200].
PREPROCESS_CONFIG = {"camera_pixel_bounds": [150, 200], "crop_aspect": "4:3", "jpeg_quality": 90}
SOURCE_IMAGE_SIZE = (40, 40)  # (width, height); rows are cropped to 4:3 (40x30) then resized
BOREAS_FRAME_HEIGHT, BOREAS_FRAME_WIDTH = 2048, 2448
PREPARE_CLIPS_PATH = Path(__file__).resolve().parents[1] / "scripts" / "synthesis" / "prepare_clips.py"
CAMERA_PIXEL_BOUNDS = (163840, 196608)


def make_fake_runner(raw_root: Path, commands: list, missing_timestamps=()):
    """Runner that records argv and writes a PNG for every `--include <ts>.png` (except `missing_timestamps`)."""
    def run_command(argv):
        commands.append(argv)
        camera_dir = raw_root / SEQUENCE_ID / "camera"
        camera_dir.mkdir(parents=True, exist_ok=True)
        include_values = [argv[index + 1] for index, token in enumerate(argv) if token == "--include"]
        for pattern in include_values:
            if int(pattern.removesuffix(".png")) not in missing_timestamps:
                Image.new("RGB", SOURCE_IMAGE_SIZE, (10, 20, 30)).save(camera_dir / pattern)
    return run_command


def test_exclude_precedes_include():
    argv = build_sync_command(SEQUENCE_ID, Path("/root"), ["1.png", "2.png"], DOWNLOAD_CONFIG, subfolder="camera")
    assert argv.index("--exclude") < argv.index("--include")
    assert "--no-sign-request" in argv


def test_batches_delete_pngs_and_rerun_is_noop(tmp_path):
    raw_root, output_dir, commands = tmp_path / "raw", tmp_path / "jpg", []
    runner = make_fake_runner(raw_root, commands)
    timestamps = [1, 2, 3]
    paths = stream_camera_frames(SEQUENCE_ID, raw_root, timestamps, output_dir, DOWNLOAD_CONFIG, PREPROCESS_CONFIG,
                                 runner)
    assert [path.name for path in paths] == ["1.jpg", "2.jpg", "3.jpg"]
    assert len(commands) == 2  # 3 frames, 2 per batch
    assert not list((raw_root / SEQUENCE_ID / "camera").glob("*.png"))
    assert Image.open(paths[0]).size == (16, 12)
    assert not list(output_dir.glob("*.tmp"))
    commands.clear()
    stream_camera_frames(SEQUENCE_ID, raw_root, timestamps, output_dir, DOWNLOAD_CONFIG, PREPROCESS_CONFIG, runner)
    assert commands == []


def test_missing_png_raises(tmp_path):
    raw_root, commands = tmp_path / "raw", []
    runner = make_fake_runner(raw_root, commands, missing_timestamps=(2,))
    with pytest.raises(FileNotFoundError, match="2"):
        stream_camera_frames(SEQUENCE_ID, raw_root, [1, 2], tmp_path / "jpg", DOWNLOAD_CONFIG, PREPROCESS_CONFIG,
                             runner)


def test_insufficient_disk_space_raises(tmp_path, monkeypatch):
    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr("shutil.disk_usage", lambda path: Usage(1000, 999, 1))
    commands = []
    runner = make_fake_runner(tmp_path / "raw", commands)
    config = {**DOWNLOAD_CONFIG, "min_free_gb": 5.0}
    with pytest.raises(OSError):
        stream_camera_frames(SEQUENCE_ID, tmp_path / "raw", [1], tmp_path / "jpg", config, PREPROCESS_CONFIG,
                             runner)
    assert commands == []



def test_size_within_pixel_bounds_and_crop_matches_prepare_clips():
    min_pixels, max_pixels = CAMERA_PIXEL_BOUNDS
    width, height = size_within_pixel_bounds(4, 3, min_pixels, max_pixels)
    assert min_pixels <= width * height <= max_pixels
    assert abs(width * 3 / 4 - height) <= 1
    spec = importlib.util.spec_from_file_location("prepare_clips", PREPARE_CLIPS_PATH)
    prepare_clips = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare_clips)
    top, bottom = prepare_clips.crop_rows(BOREAS_FRAME_HEIGHT, BOREAS_FRAME_WIDTH, "4:3")
    assert crop_box_for_aspect(BOREAS_FRAME_HEIGHT, BOREAS_FRAME_WIDTH, "4:3") == (
        0, top, BOREAS_FRAME_WIDTH, BOREAS_FRAME_HEIGHT - bottom)
