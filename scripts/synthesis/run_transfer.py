"""Cosmos3-Nano snow/rain transfer for every window x prompt key.

Runs inside the generator env (scripts/setup/cosmos3_env.sh) on an NVIDIA GPU. Per clip it writes
<outputs>/<model>/<window>/<prompt key>/{raw.npy, output.mp4, prompt.json, clip.json}; raw.npy is saved before any
conversion, so a failed video write never loses the generation, and a rerun re-renders output.mp4 from raw.npy without
calling the pipeline. clip.json holds wall time, peak GPU memory, raw type/shape, frame counts, resolution, fps,
package versions and the model revision. Finished clips are skipped (resumable).
Uses the diffusers API (`Cosmos3OmniModularPipeline`, `control_videos={hint: video}`);
a per-clip failure is recorded in clip.json (not raised) and the rest go on.
"""
import argparse
import json
import os
import pickle
import time
import traceback
from importlib import metadata
from pathlib import Path

import numpy as np
import yaml

# Model constants block, selected by --model (nano, nano_depth; Cosmos3-Nano-Sim-Transfer was dropped: it returned flat grey noise).
# nano: HF sha of nvidia/Cosmos3-Nano checked on the Hub (not gated); sampling settings from
# the diffusers modular transfer defaults for edge/depth: 3.0 / 1.5 / flow shift 10.0; the diffusers example
# uses 35 steps.
MODEL_CONFIGS = {
    "nano": {"model_id": "nvidia/Cosmos3-Nano", "revision": "45666784803b3a7ad577e0def405f9afcc3bddb2",
             "pipeline_class": "Cosmos3OmniModularPipeline", "num_inference_steps": 35, "guidance_scale": 3.0,
             "control_guidance": 1.5, "flow_shift": 10.0,
             # edge (Canny, computed in prepare_clips) + depth (Depth Anything V2 Small)
             "control_hints": ("edge", "depth")},
}
# nano_depth: same settings, depth-only control so snow can cover lane markings the Canny edge traces.
MODEL_CONFIGS["nano_depth"] = {**MODEL_CONFIGS["nano"], "control_hints": ("depth",)}
# Fixed seed; 2026 is the value in the Cosmos Framework CLI example.
SEED = 2026
# Modules with at least this many parameters get layer (block-level) offload; smaller ones stay on the GPU.
# 1e9: the 16B model's blocks dominate; encoders/VAEs below 1B are cheap to keep resident.
OFFLOAD_MIN_PARAMS = 10**9
PACKAGES_TO_RECORD = ("torch", "torchvision", "diffusers", "transformers", "accelerate", "av", "imageio",
                      "imageio-ffmpeg", "huggingface_hub", "numpy", "pillow")
BYTES_PER_GIB = 2**30
RAW_FILE_NAME = "raw.npy"
RAW_PICKLE_FILE_NAME = "raw.pkl"  # fallback when the output is not a plain numeric array
CHANNELS = 3  # RGB
SINGLE_VIDEO_BATCH = 1  # a 5-D output must be a batch of exactly one video


def build_prompt_json(prompt_text):
    """Wrap the verbatim prompt in the JSON caption structure of the NVIDIA blog example ({"scene": ...})."""
    return {"scene": prompt_text}


def package_versions(freeze_file):
    """Installed versions of the packages that matter, plus the diffusers git sha line from the build freeze file."""
    versions = {name: metadata.version(name) for name in PACKAGES_TO_RECORD}
    if freeze_file and Path(freeze_file).exists():
        versions["freeze_file_diffusers_sha"] = next(
            (line.strip() for line in Path(freeze_file).read_text().splitlines() if line.startswith("diffusers_sha=")), None)
    return versions


def to_numpy(output):
    """Pipeline output (PIL image, tensor, array, or arbitrarily nested list/tuple of them) -> one numpy array."""
    if isinstance(output, (list, tuple)):
        return np.stack([to_numpy(item) for item in output])
    if hasattr(output, "convert"):  # PIL image
        return np.asarray(output.convert("RGB"))
    if hasattr(output, "detach"):  # torch tensor; floats go through float32 because numpy has no bfloat16
        output = output.detach().cpu()
        return output.float().numpy() if output.is_floating_point() else output.numpy()
    return np.asarray(output)


def atomic_write(path, write_to_handle):
    """Write through a temp file then rename, so a killed write never leaves a partial `path`."""
    temporary_path = path.with_name(path.name + ".tmp")
    with open(temporary_path, "wb") as handle:
        write_to_handle(handle)
    os.replace(temporary_path, path)


def write_clip_json(clip_path, clip):
    """Write clip.json atomically, so a killed run never leaves a truncated file."""
    atomic_write(clip_path, lambda handle: handle.write(json.dumps(clip, indent=1).encode()))


def read_clip_json(clip_path):
    """clip.json as a dict; {} when it is missing or unreadable."""
    try:
        return json.loads(clip_path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_raw_output(videos, output_dir):
    """Save the raw pipeline output before any conversion; returns {raw_type, raw_shape, raw_file}.

    Normal case: raw.npy (numeric array). If the output cannot become a plain numeric array (ragged, mixed shapes,
    unknown object), the original object is pickled to raw.pkl instead, so the generation is never lost.
    """
    info = {"raw_type": type(videos).__name__}
    try:
        array = to_numpy(videos)
        if array.dtype == object:
            raise ValueError("object-dtype array")
        atomic_write(output_dir / RAW_FILE_NAME, lambda handle: np.save(handle, array))
        info.update(raw_shape=list(array.shape), raw_file=RAW_FILE_NAME)
    except Exception:  # noqa: BLE001 - any failure here must not lose the generation
        atomic_write(output_dir / RAW_PICKLE_FILE_NAME, lambda handle: pickle.dump(videos, handle))
        info.update(raw_shape=None, raw_file=RAW_PICKLE_FILE_NAME, raw_note="numpy conversion failed; original pickled")
    print("raw output:", info, flush=True)
    return info


def find_raw_file(output_dir):
    """Path of the saved raw output (raw.npy preferred, else raw.pkl), or None."""
    return next((path for path in (output_dir / RAW_FILE_NAME, output_dir / RAW_PICKLE_FILE_NAME) if path.exists()), None)


def load_raw(raw_path):
    """Load a raw output saved by save_raw_output (the pickle is our own file, written by this script)."""
    if raw_path.suffix == ".pkl":
        with open(raw_path, "rb") as handle:
            return pickle.load(handle)
    return np.load(raw_path)


def normalize_video(videos):
    """Normalise a pipeline output to (T,H,W,3) uint8.

    Accepts a list of PIL frames, a nested list or batch of one, and 4-D or 5-D arrays/tensors whose single size-3 axis
    is the channel axis in any position (the remaining axes must already be ordered T,H,W). Raises ValueError naming the
    shape when the layout is ambiguous.
    """
    array = to_numpy(videos)
    if array.ndim == 5:  # (1, ...) batch of one
        if array.shape[0] != SINGLE_VIDEO_BATCH:
            raise ValueError(f"Cannot normalise a batch of {array.shape[0]} videos, shape {array.shape}")
        array = array[0]
    if array.ndim != 4:
        raise ValueError(f"Expected a 4-D video after removing a batch of one, got shape {array.shape}")
    channel_axes = [axis for axis, size in enumerate(array.shape) if size == CHANNELS]
    if len(channel_axes) != 1:
        raise ValueError(f"Ambiguous video layout, shape {array.shape}: need exactly one size-{CHANNELS} axis")
    array = np.moveaxis(array, channel_axes[0], -1)
    if array.dtype != np.uint8:  # floats must be in [0, 1] (diffusers "np" output); anything else is not guessed
        if not np.issubdtype(array.dtype, np.floating) or array.min() < 0.0 or array.max() > 1.0:
            raise ValueError(f"Cannot scale video of shape {array.shape}, dtype {array.dtype}, min {array.min()}, "
                             f"max {array.max()} to uint8: expected uint8 or floats in [0, 1]")
        array = (array * 255).round().astype(np.uint8)
    return array


def write_video(path, frames, fps):
    """Write (T,H,W,3) uint8 frames as an H.264 MP4 at integer fps (crf 1, near-lossless)."""
    import av
    container = av.open(str(path), "w")
    stream = container.add_stream("libx264", rate=fps)
    stream.height, stream.width = frames.shape[1:3]
    stream.pix_fmt, stream.options = "yuv420p", {"crf": "1"}
    for frame in frames:
        for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def load_pipeline(torch, model_config):
    """Download the pinned revision, build the modular pipeline in BF16 with layer offload; returns (pipe, mode)."""
    import diffusers
    from diffusers import UniPCMultistepScheduler
    from diffusers.hooks import apply_group_offloading
    from huggingface_hub import snapshot_download
    local_path = snapshot_download(model_config["model_id"], revision=model_config["revision"])
    pipe = getattr(diffusers, model_config["pipeline_class"]).from_pretrained(local_path, dtype=torch.bfloat16)
    # Guardrail off (cosmos_guardrail not installed; public Boreas street footage, fixed weather prompts, outputs stay local).
    pipe.disable_safety_checker()
    pipe.load_components(dtype=torch.bfloat16)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=model_config["flow_shift"],
                                                         use_karras_sigmas=False)
    onload_device, offload_device = torch.device("cuda"), torch.device("cpu")
    for component in pipe.components.values():
        if not isinstance(component, torch.nn.Module):
            continue
        num_params = sum(parameter.numel() for parameter in component.parameters())
        if num_params >= OFFLOAD_MIN_PARAMS:
            apply_group_offloading(component, onload_device=onload_device, offload_device=offload_device,
                                   offload_type="block_level", num_blocks_per_group=1)
        else:
            component.to(onload_device)
    return pipe, "group_offload_block_level"


def render_clip(videos, output_dir, fps):
    """Normalise `videos` (pipeline output or raw.npy content), write output.mp4, return its frame-count fields."""
    frames = normalize_video(videos)
    (output_dir / "output.mp4").unlink(missing_ok=True)  # a failed earlier write may have left a partial file
    write_video(output_dir / "output.mp4", frames, fps)
    return {"output_frames": int(frames.shape[0]), "output_height": int(frames.shape[1]),
            "output_width": int(frames.shape[2])}


def run_clip(pipe, torch, load_video, window_dir, meta, weather, prompt_key, prompt_text, output_dir, model_config):
    """Generate one clip and return its clip.json dict; a post-processing failure keeps raw.npy and is recorded."""
    prompt_json = build_prompt_json(prompt_text)
    (output_dir / "prompt.json").write_text(json.dumps(prompt_json, indent=1))
    control_videos = {hint: load_video(str(window_dir / f"{hint}.mp4")) for hint in model_config["control_hints"]}
    sampling = {name: model_config[name] for name in ("num_inference_steps", "guidance_scale", "control_guidance")}
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.time()
    videos = pipe(prompt=json.dumps(prompt_json), control_videos=control_videos, num_frames=meta["num_frames"],
                  height=meta["height"], width=meta["width"], fps=float(meta["fps"]),
                  generator=torch.Generator("cuda").manual_seed(SEED), output="videos", **sampling)
    raw_info = save_raw_output(videos, output_dir)  # first thing after the pipeline call: never lose the generation
    torch.cuda.synchronize()
    wall_seconds = time.time() - start
    clip = {"wall_time_s": wall_seconds, "max_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
            "max_memory_allocated_gib": torch.cuda.max_memory_allocated() / BYTES_PER_GIB,
            "input_frames": meta["num_frames"], "input_height": meta["height"], "input_width": meta["width"],
            "fps": meta["fps"], "weather": weather, "prompt_key": prompt_key, "controls": list(model_config["control_hints"]), "seed": SEED,
            **raw_info}
    try:
        clip.update(render_clip(videos, output_dir, meta["fps"]))
    except Exception:  # noqa: BLE001 - raw.npy is already on disk; record and let a rerun re-render it
        clip["error"] = traceback.format_exc()
        print(clip["error"], flush=True)
    return clip


def is_finished(output_dir):
    """A clip is finished only when output.mp4 exists and clip.json parses without an "error" key."""
    clip_path = output_dir / "clip.json"
    if not (output_dir / "output.mp4").exists() or not clip_path.exists():
        return False
    try:
        return "error" not in json.loads(clip_path.read_text())
    except json.JSONDecodeError:
        return False


def main():
    """CLI: loop over windows x prompt keys, write outputs, skip finished clips, re-render from raw.npy when present."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--outputs-dir", type=Path, required=True)
    parser.add_argument("--synthetic-yaml", type=Path, required=True)
    parser.add_argument("--freeze-file", type=Path)
    parser.add_argument("--model", choices=sorted(MODEL_CONFIGS), default="nano")
    parser.add_argument("--windows", nargs="*", help="window directory names to run (default: all)")
    parser.add_argument("--prompts", nargs="*", help="prompt keys of synthetic.yaml to run (default: all)")
    args = parser.parse_args()
    model_config = MODEL_CONFIGS[args.model]
    prompts = yaml.safe_load(args.synthetic_yaml.read_text())["prompts"]  # key -> {weather, text}
    prompt_keys = args.prompts or list(prompts)
    unknown_keys = [key for key in prompt_keys if key not in prompts]
    if unknown_keys:
        parser.error(f"unknown prompt key(s) {unknown_keys}; allowed: {list(prompts)}")
    window_dirs = sorted(path for path in args.inputs_dir.iterdir()
                         if (path / "meta.json").exists() and (not args.windows or path.name in args.windows))
    pending = {}  # (window, prompt key) -> output_dir that still needs the pipeline or a re-render
    for window_dir in window_dirs:
        for prompt_key in prompt_keys:
            output_dir = args.outputs_dir / args.model / window_dir.name / prompt_key
            output_dir.mkdir(parents=True, exist_ok=True)
            if is_finished(output_dir):
                print("skip finished", window_dir.name, prompt_key, flush=True)
            else:
                pending[(window_dir, prompt_key)] = output_dir
    versions = package_versions(args.freeze_file)
    pipe = torch = load_video = None
    offload_mode = load_seconds = None
    for (window_dir, prompt_key), output_dir in pending.items():
        meta = json.loads((window_dir / "meta.json").read_text())
        raw_path = find_raw_file(output_dir)
        clip_path = output_dir / "clip.json"
        previous = read_clip_json(clip_path)
        # Re-render without regenerating, unless the metadata that says what made the raw file is gone.
        if raw_path is not None and {"model_revision", "seed"} <= previous.keys():
            clip = {key: value for key, value in previous.items() if key != "error"}
            try:
                clip.update(render_clip(load_raw(raw_path), output_dir, meta["fps"]))
                clip["rerendered_from_raw"] = True
            except Exception:  # noqa: BLE001 - record and continue
                clip["error"] = traceback.format_exc()
                print(clip["error"], flush=True)
            write_clip_json(clip_path, clip)
            print(window_dir.name, prompt_key, "re-render", {key: clip.get(key) for key in ("output_frames", "error")}, flush=True)
            continue
        if pipe is None:  # load lazily so a pure re-render needs no GPU
            import torch
            from diffusers.utils import load_video
            print("cuda device:", torch.cuda.get_device_name(0), flush=True)
            load_start = time.time()
            pipe, offload_mode = load_pipeline(torch, model_config)
            load_seconds = time.time() - load_start
        common = {"model": args.model, "model_id": model_config["model_id"], "model_revision": model_config["revision"],
                  "pipeline_class": model_config["pipeline_class"], "offload_mode": offload_mode,
                  "model_load_s": load_seconds, "package_versions": versions,
                  "guardrails": "disabled (nvidia/Cosmos-1.0-Guardrail is gated; cosmos_guardrail not installed)"}
        # Metadata goes to disk before the pipeline so a kill cannot lose it; "error" keeps the clip unfinished.
        common.update(seed=SEED, weather=prompts[prompt_key]["weather"], prompt_key=prompt_key)
        for raw_file_name in (RAW_FILE_NAME, RAW_PICKLE_FILE_NAME):  # an old raw file must not pair with new metadata
            (output_dir / raw_file_name).unlink(missing_ok=True)
        write_clip_json(clip_path, {**common, "error": "not finished"})
        try:
            clip = run_clip(pipe, torch, load_video, window_dir, meta, prompts[prompt_key]["weather"], prompt_key, prompts[prompt_key]["text"], output_dir, model_config)
        except Exception:  # noqa: BLE001 - record and continue with the remaining clips
            clip = {"error": traceback.format_exc(), "weather": prompts[prompt_key]["weather"], "prompt_key": prompt_key}
            print(clip["error"], flush=True)
        write_clip_json(clip_path, {**common, **clip})
        print(window_dir.name, prompt_key, {key: clip.get(key) for key in ("wall_time_s", "output_frames")}, flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
