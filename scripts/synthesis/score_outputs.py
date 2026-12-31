"""Score every Cosmos3 output clip against its cropped source frames, frame i vs i.

Reads <inputs>/<window>/{frames/NNNN.png, meta.json} and <outputs>/<window>/<weather>/{output.mp4, clip.json};
writes <viability-dir>/cosmos3_scores.json and prints window x weather: frames in/out, edge_f1 and depth_spearman
mean/median/p5, s per clip, peak GiB. A frame-count mismatch is recorded and only the overlapping frames are scored.
"""
import argparse
import json
import sys
from pathlib import Path

import av
import numpy as np
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VIABILITY_DIR = PROJECT_ROOT / "data" / "processed" / "viability"
LOW_PERCENTILE = 5


def decode_video(path):
    """Decode an MP4 into a list of HxWx3 uint8 RGB arrays."""
    with av.open(str(path)) as container:
        return [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]


def summarize(values):
    """mean / median / p5 of a list of floats."""
    return {"mean": float(np.mean(values)), "median": float(np.median(values)),
            f"p{LOW_PERCENTILE}": float(np.percentile(values, LOW_PERCENTILE))}


def score_clip(source_frame_paths, output_frames, config, depth_estimator, score_pair):
    """Per-frame scores for frame i of the output vs source frame i over the overlapping frames."""
    num_scored = min(len(source_frame_paths), len(output_frames))
    pair_scores = [score_pair(np.asarray(Image.open(source_frame_paths[index]).convert("RGB")), output_frames[index],
                              config, depth_estimator) for index in range(num_scored)]
    return {"num_scored": num_scored, "frames_in": len(source_frame_paths), "frames_out": len(output_frames),
            "frame_count_match": len(source_frame_paths) == len(output_frames),
            "edge_f1": [pair["edge_f1"] for pair in pair_scores],
            "depth_spearman": [pair["depth_spearman"] for pair in pair_scores]}


def main():
    """CLI: score all clips, write cosmos3_scores.json, print the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viability-dir", type=Path, default=DEFAULT_VIABILITY_DIR)
    parser.add_argument("--inputs-dir", type=Path)
    parser.add_argument("--outputs-dir", type=Path)
    parser.add_argument("--scores-path", type=Path)
    args = parser.parse_args()
    inputs_dir = args.inputs_dir or args.viability_dir / "cosmos3_inputs"
    outputs_dir = args.outputs_dir or args.viability_dir / "cosmos3_outputs"
    scores_path = args.scores_path or args.viability_dir / "cosmos3_scores.json"
    sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "synthesis"))
    import torch
    from geometry_score import score_pair
    from reference_scores import build_depth_estimator
    config = yaml.safe_load((PROJECT_ROOT / "configs" / "viability.yaml").read_text())["geometry_score"]
    depth_estimator = build_depth_estimator(config["depth_model_id"], "mps" if torch.backends.mps.is_available() else "cpu")
    results = {}
    for output_path in sorted(outputs_dir.glob("*/*/output.mp4")):
        weather_dir, window_name, weather = output_path.parent, output_path.parent.parent.name, output_path.parent.name
        source_paths = sorted((inputs_dir / window_name / "frames").glob("*.png"))
        scores = score_clip(source_paths, decode_video(output_path), config, depth_estimator, score_pair)
        clip_json = weather_dir / "clip.json"
        clip = json.loads(clip_json.read_text()) if clip_json.exists() else {}
        scores["wall_time_s"] = clip.get("wall_time_s")
        scores["max_memory_allocated_gib"] = clip.get("max_memory_allocated_gib")
        results[f"{window_name}/{weather}"] = scores
    scores_path.write_text(json.dumps(results))
    print(f"{'window/weather':<16} {'in':>4} {'out':>4} {'match':>5}  "
          f"{'edge mean':>9} {'median':>7} {'p5':>6}  {'depth mean':>10} {'median':>7} {'p5':>6}  {'s/clip':>8} {'GiB':>6}")
    for key, entry in results.items():
        edge, depth = summarize(entry["edge_f1"]), summarize(entry["depth_spearman"])
        seconds, gib = entry["wall_time_s"], entry["max_memory_allocated_gib"]
        print(f"{key:<16} {entry['frames_in']:>4} {entry['frames_out']:>4} {str(entry['frame_count_match']):>5}  "
              f"{edge['mean']:>9.3f} {edge['median']:>7.3f} {edge['p5']:>6.3f}  "
              f"{depth['mean']:>10.3f} {depth['median']:>7.3f} {depth['p5']:>6.3f}  "
              f"{'n/a' if seconds is None else format(seconds, '.1f'):>8} {'n/a' if gib is None else format(gib, '.2f'):>6}")


if __name__ == "__main__":
    main()
