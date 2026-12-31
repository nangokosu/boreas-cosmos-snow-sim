"""CPU-only tests for scripts/synthesis/run_transfer.py: output normalisation and raw-first saving."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("av")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "synthesis" / "run_transfer.py"
NUM_FRAMES, HEIGHT, WIDTH = 4, 6, 8
SYNTHETIC_YAML = ("prompts:\n  snow: {weather: snow, text: s}\n  rain: {weather: rain, text: r}\n"
                  "  snow_preserve: {weather: snow, text: keep layout}\n")


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("run_transfer", SCRIPT)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def test_pil_frame_list_becomes_thwc_uint8(module):
    frames = [Image.fromarray(np.full((HEIGHT, WIDTH, 3), 10 * index, dtype=np.uint8)) for index in range(NUM_FRAMES)]
    video = module.normalize_video(frames)
    assert video.shape == (NUM_FRAMES, HEIGHT, WIDTH, 3) and video.dtype == np.uint8


def test_batched_channels_first_float_becomes_thwc_uint8(module):
    batch = np.full((1, 3, NUM_FRAMES, HEIGHT, WIDTH), 0.5, dtype=np.float32)
    video = module.normalize_video(batch)
    assert video.shape == (NUM_FRAMES, HEIGHT, WIDTH, 3) and video.dtype == np.uint8 and video[0, 0, 0, 0] == 128
    with pytest.raises(ValueError, match="Ambiguous"):
        module.normalize_video(np.zeros((3, 3, HEIGHT, WIDTH)))


def test_raw_survives_a_failed_video_write(module, tmp_path, monkeypatch):
    def failing_write_video(path, frames, fps):
        raise ValueError("Expected numpy array with ndim `3` but got `2`")

    monkeypatch.setattr(module, "write_video", failing_write_video)
    fake_cuda = SimpleNamespace(reset_peak_memory_stats=lambda: None, synchronize=lambda: None,
                                max_memory_allocated=lambda: 0)
    fake_torch = SimpleNamespace(cuda=fake_cuda, Generator=lambda device: SimpleNamespace(manual_seed=lambda seed: None))
    pipe = lambda **kwargs: np.zeros((1, 3, NUM_FRAMES, HEIGHT, WIDTH), dtype=np.float32)
    window_dir = tmp_path / "window"
    window_dir.mkdir()
    meta = {"num_frames": NUM_FRAMES, "height": HEIGHT, "width": WIDTH, "fps": 10}
    clip = module.run_clip(pipe, fake_torch, lambda path: path, window_dir, meta, "snow", "snow_preserve", "prompt",
                           tmp_path, module.MODEL_CONFIGS["nano"])
    assert (tmp_path / module.RAW_FILE_NAME).exists()
    assert clip["prompt_key"] == "snow_preserve" and clip["weather"] == "snow"
    assert "ndim" in clip["error"] and clip["raw_shape"] == [1, 3, NUM_FRAMES, HEIGHT, WIDTH]


def test_unconvertible_output_is_pickled_and_out_of_range_floats_raise(module, tmp_path):
    ragged = [np.zeros((2, 2)), np.zeros((3, 3))]
    info = module.save_raw_output(ragged, tmp_path)
    assert info["raw_file"] == module.RAW_PICKLE_FILE_NAME and len(module.load_raw(tmp_path / info["raw_file"])) == 2
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(ValueError, match="min -1.0"):
        module.normalize_video(np.full((NUM_FRAMES, HEIGHT, WIDTH, 3), -1.0, dtype=np.float32))


def test_clip_with_recorded_error_is_rerendered_not_skipped(module, tmp_path, monkeypatch):
    inputs_dir, outputs_dir = tmp_path / "inputs", tmp_path / "outputs"
    window_dir = inputs_dir / "window"
    window_dir.mkdir(parents=True)
    (window_dir / "meta.json").write_text('{"fps": 10}')
    synthetic_yaml = tmp_path / "synthetic.yaml"
    synthetic_yaml.write_text(SYNTHETIC_YAML)
    output_dir = outputs_dir / "nano" / "window" / "snow"
    output_dir.mkdir(parents=True)
    (output_dir / "output.mp4").write_bytes(b"partial")
    (output_dir / "clip.json").write_text('{"error": "x", "model_revision": "rev", "seed": 2026}')
    np.save(output_dir / module.RAW_FILE_NAME, np.zeros((NUM_FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8))
    monkeypatch.setattr(module, "write_video", lambda path, frames, fps: path.write_bytes(b"full"))
    monkeypatch.setattr(module, "package_versions", lambda freeze_file: {})
    monkeypatch.setattr("sys.argv", ["run_transfer.py", "--inputs-dir", str(inputs_dir), "--outputs-dir", str(outputs_dir),
                                     "--synthetic-yaml", str(synthetic_yaml), "--prompts", "snow"])
    module.main()
    assert (output_dir / "output.mp4").read_bytes() == b"full"
    assert "error" not in module.json.loads((output_dir / "clip.json").read_text())


def test_unknown_prompt_key_errors_and_snow_preserve_text_reaches_prompt_json(module, tmp_path, monkeypatch, capsys):
    inputs_dir, outputs_dir = tmp_path / "inputs", tmp_path / "outputs"
    (inputs_dir / "window").mkdir(parents=True)
    (inputs_dir / "window" / "meta.json").write_text('{"fps": 10}')
    synthetic_yaml = tmp_path / "synthetic.yaml"
    synthetic_yaml.write_text(SYNTHETIC_YAML)
    base_argv = ["run_transfer.py", "--inputs-dir", str(inputs_dir), "--outputs-dir", str(outputs_dir),
                 "--synthetic-yaml", str(synthetic_yaml)]
    monkeypatch.setattr("sys.argv", base_argv + ["--prompts", "hail"])
    with pytest.raises(SystemExit):
        module.main()
    assert "hail" in capsys.readouterr().err
    output_dir = outputs_dir / "nano" / "window" / "snow_preserve"
    (inputs_dir / "window" / "meta.json").write_text(
        module.json.dumps({"fps": 10, "num_frames": NUM_FRAMES, "height": HEIGHT, "width": WIDTH}))
    monkeypatch.setattr(module, "write_video", lambda path, frames, fps: path.write_bytes(b"full"))
    monkeypatch.setattr(module, "package_versions", lambda freeze_file: {})
    fake_cuda = SimpleNamespace(reset_peak_memory_stats=lambda: None, synchronize=lambda: None,
                                max_memory_allocated=lambda: 0, get_device_name=lambda index: "fake",
                                empty_cache=lambda: None)
    fake_torch = SimpleNamespace(cuda=fake_cuda, Generator=lambda device: SimpleNamespace(manual_seed=lambda seed: None))
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)
    monkeypatch.setitem(__import__("sys").modules, "diffusers", SimpleNamespace(utils=SimpleNamespace(load_video=None)))
    monkeypatch.setitem(__import__("sys").modules, "diffusers.utils", SimpleNamespace(load_video=lambda path: path))
    monkeypatch.setattr(module, "load_pipeline", lambda torch, config: (lambda **kwargs: np.zeros(
        (NUM_FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8), "none"))
    monkeypatch.setattr("sys.argv", base_argv + ["--prompts", "snow_preserve"])
    module.main()
    clip = module.json.loads((output_dir / "clip.json").read_text())
    assert clip["prompt_key"] == "snow_preserve" and clip["weather"] == "snow"
    assert module.json.loads((output_dir / "prompt.json").read_text()) == {"scene": "keep layout"}


def test_a_killed_render_keeps_its_metadata_and_unreadable_metadata_regenerates(module, tmp_path, monkeypatch):
    """raw.npy is registered only with the model revision and seed that made it."""
    inputs_dir, outputs_dir = tmp_path / "inputs", tmp_path / "outputs"
    (inputs_dir / "window").mkdir(parents=True)
    (inputs_dir / "window" / "meta.json").write_text(
        module.json.dumps({"fps": 10, "num_frames": NUM_FRAMES, "height": HEIGHT, "width": WIDTH}))
    synthetic_yaml = tmp_path / "synthetic.yaml"
    synthetic_yaml.write_text(SYNTHETIC_YAML)
    output_dir = outputs_dir / "nano" / "window" / "snow"
    generated = []
    fake_cuda = SimpleNamespace(reset_peak_memory_stats=lambda: None, synchronize=lambda: None,
                                max_memory_allocated=lambda: 0, get_device_name=lambda index: "fake",
                                empty_cache=lambda: None)
    fake_torch = SimpleNamespace(cuda=fake_cuda, Generator=lambda device: SimpleNamespace(manual_seed=lambda seed: None))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(utils=SimpleNamespace(load_video=None)))
    monkeypatch.setitem(sys.modules, "diffusers.utils", SimpleNamespace(load_video=lambda path: path))

    def pipe(**kwargs):
        generated.append(1)
        return np.zeros((NUM_FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8)

    def killed(path, frames, fps):
        raise KeyboardInterrupt

    monkeypatch.setattr(module, "load_pipeline", lambda torch, config: (pipe, "none"))
    monkeypatch.setattr(module, "package_versions", lambda freeze_file: {})
    monkeypatch.setattr(module, "write_video", killed)
    monkeypatch.setattr("sys.argv", ["run_transfer.py", "--inputs-dir", str(inputs_dir), "--outputs-dir",
                                     str(outputs_dir), "--synthetic-yaml", str(synthetic_yaml), "--prompts", "snow"])
    with pytest.raises(KeyboardInterrupt):
        module.main()
    revision = module.MODEL_CONFIGS["nano"]["revision"]
    assert not module.is_finished(output_dir) and (output_dir / module.RAW_FILE_NAME).exists()
    monkeypatch.setattr(module, "write_video", lambda path, frames, fps: path.write_bytes(b"full"))
    module.main()  # re-render from raw.npy, metadata kept
    clip = module.json.loads((output_dir / "clip.json").read_text())
    assert len(generated) == 1 and module.is_finished(output_dir)
    assert (clip["model_revision"], clip["seed"]) == (revision, module.SEED)

    (output_dir / "clip.json").write_text('{"model_rev')  # truncated
    module.main()
    clip = module.json.loads((output_dir / "clip.json").read_text())
    assert len(generated) == 2 and (clip["model_revision"], clip["seed"]) == (revision, module.SEED)


def test_nano_depth_differs_from_nano_only_in_control_hints(module):
    nano, nano_depth = module.MODEL_CONFIGS["nano"], module.MODEL_CONFIGS["nano_depth"]
    assert nano_depth["control_hints"] == ("depth",)
    assert {**nano_depth, "control_hints": nano["control_hints"]} == nano
