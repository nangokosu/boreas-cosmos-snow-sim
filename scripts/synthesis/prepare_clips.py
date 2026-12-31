"""Turn each sample window into Cosmos3 transfer inputs.

Per window it writes, under <output_dir>/<window>/:
  source.mp4   cropped + resized source clip (near-lossless)
  depth.mp4    precomputed depth control (Depth Anything V2 Small, grey, per-clip min/max scaled; near = bright)
  edge.mp4     Canny edge control (white edges on black); the diffusers pipeline takes a precomputed control video
  frames/NNNN.png   the cropped + resized source frames (scoring reference, index i == output frame i)
  frame_map.json    {"frame_index_to_timestamp_us": {...}}
  meta.json         fps (measured), size, crop rows, aspect label
"""
import argparse
import json
from pathlib import Path

import av
import numpy as np
import yaml
from PIL import Image
from skimage.feature import canny

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VIABILITY_DIR = PROJECT_ROOT / "data" / "processed" / "viability"
# Aspects the model accepts (inputs within 5 % of 16:9 or 4:3) with the 480p output size.
# 640x480 is 4:3 at 480 rows (multiple of 16); the model documentation gives no 480p size, so this is an assumption.
SUPPORTED_ASPECTS = {"4:3": (4, 3, (640, 480)), "16:9": (16, 9, (832, 480))}
# Near-lossless H.264: crf 1 (0 would force a High 4:4:4 profile that some decoders reject).
VIDEO_CRF = "1"
VIDEO_PIX_FMT = "yuv420p"
# uint8 range, used to scale control maps.
MAX_UINT8 = 255
# Microseconds per second, for the frame rate from timestamp differences.
MICROSECONDS_PER_SECOND = 1_000_000


def nearest_aspect(height, width):
    """Return the label of the supported aspect whose width/height ratio is closest to the frame's."""
    frame_ratio = width / height
    return min(SUPPORTED_ASPECTS, key=lambda label: abs(SUPPORTED_ASPECTS[label][0] / SUPPORTED_ASPECTS[label][1] - frame_ratio))


def crop_rows(height, width, aspect_label):
    """Rows (top, bottom) to remove so the full-width frame has the aspect; equal split, extra row at the bottom.

    Only a frame wider-aspect-than-source needs row cropping (Boreas 2448x2048 is narrower than 4:3): the kept height
    is width * aspect_h / aspect_w. Raises if the frame is already wider than the aspect (would need column crops).
    """
    aspect_w, aspect_h, _ = SUPPORTED_ASPECTS[aspect_label]
    kept_height = round(width * aspect_h / aspect_w)
    if kept_height > height:
        raise ValueError(f"frame {width}x{height} is wider than {aspect_label}; column crop not implemented")
    removed = height - kept_height
    return removed // 2, removed - removed // 2


def crop_and_resize(image, aspect_label):
    """Center-crop rows of a PIL image to the aspect (full width kept), then resize to the 480p size."""
    top, bottom = crop_rows(image.height, image.width, aspect_label)
    cropped = image.crop((0, top, image.width, image.height - bottom))
    return cropped.resize(SUPPORTED_ASPECTS[aspect_label][2], Image.LANCZOS)


def edge_control(frame_rgb, sigma):
    """Canny edge map of an RGB uint8 frame as a 3-channel white-on-black uint8 image."""
    gray = frame_rgb.astype(np.float32).mean(axis=2) / MAX_UINT8
    edges = canny(gray, sigma=sigma).astype(np.uint8) * MAX_UINT8
    return np.repeat(edges[:, :, None], 3, axis=2)


def depth_controls(depth_maps):
    """Scale a list of float depth maps with one min/max over the whole clip (keeps frames temporally consistent)."""
    low = min(float(depth.min()) for depth in depth_maps)
    high = max(float(depth.max()) for depth in depth_maps)
    scaled = [((depth - low) / (high - low) * MAX_UINT8).round().astype(np.uint8) for depth in depth_maps]
    return [np.repeat(depth[:, :, None], 3, axis=2) for depth in scaled]


def write_video(path, frames, fps):
    """Write a list of HxWx3 uint8 frames as an H.264 MP4 at integer `fps`."""
    height, width = frames[0].shape[:2]
    container = av.open(str(path), "w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width, stream.height, stream.pix_fmt = width, height, VIDEO_PIX_FMT
    stream.options = {"crf": VIDEO_CRF}
    for frame in frames:
        for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
            container.mux(packet)
    for packet in stream.encode():  # flush
        container.mux(packet)
    container.close()


def prepare_window(frame_paths, timestamps_us, output_dir, depth_estimator, canny_sigma):
    """Write all inputs of one window (see module docstring); returns the meta dict."""
    first = Image.open(frame_paths[0])
    aspect_label = nearest_aspect(first.height, first.width)
    top, bottom = crop_rows(first.height, first.width, aspect_label)
    # Frame rate from the median timestamp step (int microseconds), rounded for the MP4 container.
    measured_fps = MICROSECONDS_PER_SECOND / float(np.median(np.diff(timestamps_us)))
    fps = round(measured_fps)
    (output_dir / "frames").mkdir(parents=True, exist_ok=True)
    frames = []
    for frame_index, frame_path in enumerate(frame_paths):
        frame = crop_and_resize(Image.open(frame_path).convert("RGB"), aspect_label)
        frame.save(output_dir / "frames" / f"{frame_index:04d}.png")
        frames.append(np.asarray(frame))
    write_video(output_dir / "source.mp4", frames, fps)
    write_video(output_dir / "edge.mp4", [edge_control(frame, canny_sigma) for frame in frames], fps)
    write_video(output_dir / "depth.mp4", depth_controls([depth_estimator(frame) for frame in frames]), fps)
    (output_dir / "frame_map.json").write_text(json.dumps(
        {"frame_index_to_timestamp_us": {str(index): int(ts) for index, ts in enumerate(timestamps_us)}}))
    meta = {"num_frames": len(frames), "fps": fps, "measured_fps": measured_fps, "aspect": aspect_label,
            "width": frames[0].shape[1], "height": frames[0].shape[0], "source_width": first.width,
            "source_height": first.height, "crop_rows_top": top, "crop_rows_bottom": bottom}
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main():
    """CLI: prepare every window of windows.json; prints each meta."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viability-dir", type=Path, default=DEFAULT_VIABILITY_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_VIABILITY_DIR / "cosmos3_inputs")
    args = parser.parse_args()
    # Heavy imports only here so the smoke test needs neither torch nor transformers.
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "synthesis"))
    import torch
    from reference_scores import build_depth_estimator
    config = yaml.safe_load((PROJECT_ROOT / "configs" / "viability.yaml").read_text())["geometry_score"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    depth_estimator = build_depth_estimator(config["depth_model_id"], device)
    windows = json.loads((args.viability_dir / "windows.json").read_text())
    for window_name, window in windows.items():
        paths = [args.viability_dir / "frames" / "camera" / f"{ts}.png" for ts in window["timestamps_us"]]
        meta = prepare_window(paths, window["timestamps_us"], args.output_dir / window_name, depth_estimator,
                              config["canny_sigma"])
        print(window_name, json.dumps(meta))


if __name__ == "__main__":
    main()
