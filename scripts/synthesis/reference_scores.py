"""Reference geometry scores on REAL frames: (frame i, frame i+k) inside each window, plus (i, i) sanity check."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from geometry_score import score_pair

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VIABILITY_DIR = PROJECT_ROOT / "data" / "processed" / "viability"
SANITY_OFFSET = 0  # (i, i) must give 1.0 for both scores
PERCENTILES = (5, 50, 95)


def build_depth_estimator(model_id, device):
    """Return a callable uint8 RGB -> 2D relative-depth array (Depth Anything V2, anonymous HF download)."""
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()

    def estimate(rgb):
        inputs = processor(images=Image.fromarray(rgb), return_tensors="pt").to(device)
        with torch.no_grad():
            depth = model(**inputs).predicted_depth  # (1, H', W')
        depth = torch.nn.functional.interpolate(depth[None], size=rgb.shape[:2], mode="bicubic")[0, 0]
        return depth.float().cpu().numpy()

    return estimate


def main():
    """Score all pairs, write reference_scores.json, print the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viability-dir", type=Path, default=DEFAULT_VIABILITY_DIR)
    viability_dir = parser.parse_args().viability_dir
    config = yaml.safe_load((PROJECT_ROOT / "configs" / "viability.yaml").read_text())["geometry_score"]
    windows = json.loads((viability_dir / "windows.json").read_text())
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    estimator = build_depth_estimator(config["depth_model_id"], device)
    load = lambda ts: np.asarray(Image.open(viability_dir / "frames" / "camera" / f"{ts}.png").convert("RGB"))
    results = {}
    for window_name, window in windows.items():
        timestamps = window["timestamps_us"]
        for offset in [SANITY_OFFSET] + config["reference_frame_offsets"]:
            pair_scores, start = [], time.time()
            for frame_index in range(len(timestamps) - offset):
                pair_scores.append(score_pair(load(timestamps[frame_index]), load(timestamps[frame_index + offset]),
                                              config, estimator))
            results[f"{window_name}/k={offset}"] = {
                "num_pairs": len(pair_scores),
                "seconds_per_pair": (time.time() - start) / len(pair_scores),
                "edge_f1": [p["edge_f1"] for p in pair_scores],
                "depth_spearman": [p["depth_spearman"] for p in pair_scores],
            }
    (viability_dir / "reference_scores.json").write_text(json.dumps(results))
    header = "window/offset      n   " + "  ".join(f"edge_f1_p{q:<2}" for q in PERCENTILES) + "  edge_mean  " \
        + "  ".join(f"depth_p{q:<2}" for q in PERCENTILES) + "  depth_mean  s/pair"
    print(header)
    for key, entry in results.items():
        edge_pcts = np.percentile(entry["edge_f1"], PERCENTILES)
        depth_pcts = np.percentile(entry["depth_spearman"], PERCENTILES)
        print(f"{key:<16} {entry['num_pairs']:>3}   " + "  ".join(f"{v:10.4f}" for v in edge_pcts)
              + f"  {np.mean(entry['edge_f1']):9.4f}  " + "  ".join(f"{v:8.4f}" for v in depth_pcts)
              + f"  {np.mean(entry['depth_spearman']):10.4f}  {entry['seconds_per_pair']:6.2f}")


if __name__ == "__main__":
    main()
