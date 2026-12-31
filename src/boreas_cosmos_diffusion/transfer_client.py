"""Synthetic-weather render runner: plan.json in, rendered clips + clips.csv rows out.

  run --plan plan.json --synthesis-root R --generator-python P

Runs in the repo env (depth estimator, video I/O); only the generator itself runs under `P`, the Python of the env
built by scripts/setup/cosmos3_env.sh. Re-running the same command renders only the pairs that are not finished.

Layout under R: clips/<clip_id>/ (source.mp4, edge.mp4, depth.mp4, frame_map.json, meta.json, clip_info.json),
outputs/<model>/<clip_id>/<prompt_key>/ (output.mp4, clip.json: written by scripts/synthesis/run_transfer.py; raw.npy
or raw.pkl only while a pair is unfinished or failed), clips.csv.
Plan format: {clips: [{clip_id, run_id, chunk_index, piece_index, drive_role, segment, timestamps_us,
owned_timestamps_us}], todo: [{clip_id, prompt_key}]}.
"""
import argparse
import csv
import fcntl
import json
import os
import shutil
import statistics
import subprocess
import sys
import traceback
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SYNTHESIS_SCRIPTS_DIR = REPO_ROOT / "scripts" / "synthesis"
sys.path.insert(0, str(SYNTHESIS_SCRIPTS_DIR))
import run_transfer  # noqa: E402  (is_finished, MODEL_CONFIGS; top-level imports are numpy and yaml only)

from boreas_cosmos_diffusion.download import build_sync_command, subprocess_run  # noqa: E402

# clips.csv columns, in order.
REGISTRY_COLUMNS = ("clip_id", "source_run", "chunk_index", "prompt_key", "weather", "alpha_range", "first_timestamp_us",
                    "last_timestamp_us", "num_frames", "generator_revision", "gen_seed", "gate2_status")
PENDING_STATUS = "pending"
PARTIAL_MARKER = "partial"  # in-progress files are written under this name, then os.replace'd onto the final name
MICROSECONDS_PER_SECOND = 1_000_000
CLIP_INFO_NAME = "clip_info.json"
FREEZE_FILE_NAME = "cosmos3-env-freeze.txt"  # written by scripts/setup/cosmos3_env.sh next to the env folder


# ---- one (clip, prompt) pair ------------------------------------------------------------------------

def append_registry_row(registry_path, row):
    """Append `row` to clips.csv under an exclusive file lock; a (clip_id, prompt_key) pair already there is not repeated."""
    registry_path = Path(registry_path)
    with registry_path.open("a+", newline="") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)  # released when the handle closes
        handle.seek(0)
        existing_rows = list(csv.DictReader(handle))
        if any(existing["clip_id"] == row["clip_id"] and existing["prompt_key"] == row["prompt_key"] for existing in existing_rows):
            return
        writer = csv.DictWriter(handle, fieldnames=REGISTRY_COLUMNS)
        if not existing_rows and os.fstat(handle.fileno()).st_size == 0:
            writer.writeheader()
        writer.writerow(row)


def registry_row(clip_info, prompt_key, prompt, clip_json):
    """One clips.csv row from the clip's info, the prompt entry of synthetic.yaml and run_transfer's clip.json."""
    timestamps = clip_info["timestamps_us"]
    return {"clip_id": clip_info["clip_id"], "source_run": clip_info["run_id"], "chunk_index": clip_info["chunk_index"],
            "prompt_key": prompt_key, "weather": prompt["weather"], "alpha_range": prompt["alpha_range"],
            "first_timestamp_us": min(timestamps), "last_timestamp_us": max(timestamps), "num_frames": len(timestamps),
            "generator_revision": clip_json["model_revision"], "gen_seed": clip_json["seed"],
            "gate2_status": PENDING_STATUS}


def render_pair(synthesis_root, clip_id, prompt_key, synthetic_config, run_depth, run_generator):
    """Render one (clip, prompt) pair; returns "skipped", "rendered" or "failed".

    Finished pairs (output.mp4 and an error-free clip.json) are skipped. Otherwise depth.mp4 is made if missing, the
    generator runs (it saves raw.npy first and records an error in clip.json instead of raising), and only an
    error-free result gets a registry row, so a failed pair keeps raw.npy and has no row. A finished pair's raw.npy (or raw.pkl) is
    deleted to save disk space; a failed pair keeps it for debugging.
    """
    synthesis_root = Path(synthesis_root)
    clip_dir = synthesis_root / "clips" / clip_id
    output_dir = synthesis_root / "outputs" / synthetic_config["generator_model"] / clip_id / prompt_key
    already_finished = run_transfer.is_finished(output_dir)
    if not already_finished:
        if not (clip_dir / "depth.mp4").exists():
            run_depth(clip_dir)
        run_generator(clip_id, prompt_key)
        if not run_transfer.is_finished(output_dir):
            return "failed"
    clip_info = json.loads((clip_dir / CLIP_INFO_NAME).read_text())
    clip_json = json.loads((output_dir / "clip.json").read_text())
    append_registry_row(synthesis_root / "clips.csv", registry_row(clip_info, prompt_key, synthetic_config["prompts"][prompt_key], clip_json))
    for raw_file_name in (run_transfer.RAW_FILE_NAME, run_transfer.RAW_PICKLE_FILE_NAME):  # raw.pkl is run_transfer's fallback
        (output_dir / raw_file_name).unlink(missing_ok=True)
    return "skipped" if already_finished else "rendered"


def compute_depth(clip_dir, depth_model_id):
    """Write clip_dir/depth.mp4 (Depth Anything V2 Small on every source frame, one min/max per clip) on the GPU."""
    import av
    import prepare_clips
    import torch
    from reference_scores import build_depth_estimator
    meta = json.loads((clip_dir / "meta.json").read_text())
    with av.open(str(clip_dir / "source.mp4")) as container:
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    estimator = build_depth_estimator(depth_model_id, "cuda" if torch.cuda.is_available() else "cpu")
    # Write beside the target (the .mp4 suffix keeps the container format), then rename: a killed task never leaves a truncated depth.mp4.
    partial_path = clip_dir / f"depth.{PARTIAL_MARKER}.mp4"
    prepare_clips.write_video(partial_path, prepare_clips.depth_controls([estimator(frame) for frame in frames]), meta["fps"])
    os.replace(partial_path, clip_dir / "depth.mp4")


def generator_command(synthesis_root, generator_python, clip_id, prompt_key, generator_model):
    """argv of run_transfer.py (generator env) for exactly one clip directory and one prompt key."""
    # <prefix>/cosmos3-env/bin/python -> <prefix>; run_transfer skips a freeze file that does not exist.
    freeze_file = Path(generator_python).parent.parent.parent / FREEZE_FILE_NAME
    return [str(generator_python), str(SYNTHESIS_SCRIPTS_DIR / "run_transfer.py"),
            "--inputs-dir", str(Path(synthesis_root) / "clips"), "--outputs-dir", str(Path(synthesis_root) / "outputs"),
            "--synthetic-yaml", str(REPO_ROOT / "configs" / "synthetic.yaml"), "--freeze-file", str(freeze_file),
            "--model", generator_model, "--windows", clip_id, "--prompts", prompt_key]


# ---- clip preparation (CPU) -----------------------------------------------------------------------

def prepare_clip(clip, png_dir, clip_dir, canny_sigma):
    """Write source.mp4, edge.mp4, frame_map.json, clip_info.json and (last, as the done marker) meta.json for one clip."""
    import numpy as np
    from PIL import Image
    import prepare_clips
    timestamps = clip["timestamps_us"]
    clip_dir.mkdir(parents=True, exist_ok=True)
    first = Image.open(png_dir / f"{timestamps[0]}.png")
    aspect_label = prepare_clips.nearest_aspect(first.height, first.width)
    top, bottom = prepare_clips.crop_rows(first.height, first.width, aspect_label)
    measured_fps = MICROSECONDS_PER_SECOND / statistics.median(b - a for a, b in zip(timestamps, timestamps[1:]))
    fps = round(measured_fps)
    frames = [np.asarray(prepare_clips.crop_and_resize(Image.open(png_dir / f"{timestamp}.png").convert("RGB"), aspect_label))
              for timestamp in timestamps]
    prepare_clips.write_video(clip_dir / "source.mp4", frames, fps)
    prepare_clips.write_video(clip_dir / "edge.mp4", [prepare_clips.edge_control(frame, canny_sigma) for frame in frames], fps)
    (clip_dir / "frame_map.json").write_text(json.dumps(
        {"frame_index_to_timestamp_us": {str(index): int(timestamp) for index, timestamp in enumerate(timestamps)}}))
    (clip_dir / CLIP_INFO_NAME).write_text(json.dumps(clip))
    meta = {"num_frames": len(frames), "fps": fps, "measured_fps": measured_fps, "aspect": aspect_label,
            "width": frames[0].shape[1], "height": frames[0].shape[0], "source_width": first.width,
            "source_height": first.height, "crop_rows_top": top, "crop_rows_bottom": bottom}
    (clip_dir / "meta.json").write_text(json.dumps(meta, indent=1))


def clip_batches(clips, max_frames):
    """Group consecutive clips of one run so each group holds at most max_frames frames (one clip at least)."""
    batches, current, current_frames = [], [], 0
    for clip in clips:
        if current and current_frames + len(clip["timestamps_us"]) > max_frames:
            batches.append(current)
            current, current_frames = [], 0
        current.append(clip)
        current_frames += len(clip["timestamps_us"])
    return batches + ([current] if current else [])


def prepare_from_plan(plan, synthesis_root, data_prep_config, canny_sigma, run_command_fn=subprocess_run):
    """Stream the native PNGs of every todo clip (anonymous s3 sync, exclude-first), build its window dir, delete the PNGs."""
    synthesis_root = Path(synthesis_root)
    clips_by_id = {clip["clip_id"]: clip for clip in plan["clips"]}
    needed = [clips_by_id[clip_id] for clip_id in dict.fromkeys(row["clip_id"] for row in plan["todo"])]
    needed = [clip for clip in needed if not (synthesis_root / "clips" / clip["clip_id"] / "meta.json").exists()]
    download_config = data_prep_config["download"]
    raw_root = synthesis_root / "raw_png"
    for run_id in sorted({clip["run_id"] for clip in needed}):
        run_clips = [clip for clip in needed if clip["run_id"] == run_id]
        camera_dir = raw_root / f"boreas-{run_id}" / "camera"
        for batch in clip_batches(run_clips, download_config["frames_per_batch"]):
            batch_timestamps = list(dict.fromkeys(timestamp for clip in batch for timestamp in clip["timestamps_us"]))
            run_command_fn(build_sync_command(f"boreas-{run_id}", raw_root, [f"{timestamp}.png" for timestamp in batch_timestamps],
                                              download_config, subfolder="camera"))
            missing = [timestamp for timestamp in batch_timestamps if not (camera_dir / f"{timestamp}.png").is_file()]
            if missing:  # sync skips absent keys silently
                raise FileNotFoundError(f"{len(missing)} camera frames missing after sync in {camera_dir}, first {missing[0]}")
            for clip in batch:
                prepare_clip(clip, camera_dir, synthesis_root / "clips" / clip["clip_id"], canny_sigma)
            shutil.rmtree(camera_dir)  # PNGs are ~3.2 MB each: never keep them past their batch


# ---- run the plan -----------------------------------------------------------------------------------

def main(argument_list=None):
    """CLI entry: prepare the clips of plan.todo, then render every pair; exits 1 if any pair failed."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="render every unfinished (clip, prompt) pair of a plan")
    run_parser.add_argument("--plan", type=Path, required=True)
    run_parser.add_argument("--synthesis-root", type=Path, required=True)
    run_parser.add_argument("--generator-python", type=Path, required=True)
    args = parser.parse_args(argument_list)
    configs = REPO_ROOT / "configs"
    viability_config = yaml.safe_load((configs / "viability.yaml").read_text())["geometry_score"]
    synthetic_config = yaml.safe_load((configs / "synthetic.yaml").read_text())
    plan = json.loads(args.plan.read_text())
    prepare_from_plan(plan, args.synthesis_root, yaml.safe_load((configs / "data_prep.yaml").read_text()),
                      viability_config["canny_sigma"])
    failed_pairs = []
    for row in plan["todo"]:  # a failed pair does not stop the others: they are independent
        try:
            status = render_pair(
                args.synthesis_root, row["clip_id"], row["prompt_key"], synthetic_config,
                lambda clip_dir: compute_depth(clip_dir, viability_config["depth_model_id"]),
                lambda clip_id, prompt_key: subprocess.run(generator_command(
                    args.synthesis_root, args.generator_python, clip_id, prompt_key, synthetic_config["generator_model"]), check=False))
        except Exception:  # depth, decode or registry errors raise in this process; KeyboardInterrupt still stops the run
            traceback.print_exc()
            status = "failed"
        print(f"{row['clip_id']} {row['prompt_key']}: {status}", flush=True)
        if status == "failed":
            failed_pairs.append((row["clip_id"], row["prompt_key"]))
    if failed_pairs:
        print(f"{len(failed_pairs)} of {len(plan['todo'])} pairs failed: {failed_pairs}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
