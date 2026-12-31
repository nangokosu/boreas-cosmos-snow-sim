"""Diagnostic: how many Cosmos3 synthetic snow clips carry a "hood artifact" (an enlarged bonnet drawn over the road)?

Two scores per clip inside a row band above the real bonnet (configs/synthetic.yaml hood_artifact_scan); low = suspicious:
  motion_score    median over band pixels of std_synthetic / (std_source + eps), temporal std over the clip's matched frames
                  (a bonnet drawn static over moving road barely changes over time).
  structure_score median over frames of the Pearson correlation of the vertical Sobel gradient of the band crops
                  (the road layout is preserved -> high; a bonnet drawn over it -> low).
Reads only the synthetic folder; never touches test data. Changes no data.
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import ndimage  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "synthesis"))
from score_outputs import decode_video  # noqa: E402

SCORE_NAMES = ("motion_score", "structure_score")
# Added to the source's temporal std so a pixel that never moves in the source (std 0) gives a finite ratio, not inf/NaN.
MOTION_EPSILON = 1e-3
RGB_TO_GRAY_WEIGHTS = np.array([0.299, 0.587, 0.114])  # ITU-R BT.601 luma
AXIS_ROWS = 0  # vertical Sobel gradient = derivative along image rows
CLEAN_LABEL, ARTIFACT_LABEL = "clean", "artifact"
QUARTILES = (0.25, 0.5, 0.75)
SHEET_PANEL_INCHES, SHEET_ASPECT, SHEET_DPI, TITLE_FONT_SIZE = 4.0, 0.75, 80, 8
FRAME_MAP_NAME, SOURCE_VIDEO_NAME, CLIPS_DIR_NAME, FRAMES_DIR_NAME = "frame_map.json", "source.mp4", "clips", "frames"


def band_rows(height: int, config: dict) -> tuple[int, int]:
    """Row range [top, bottom) of the scored band for a frame of `height` rows, from the config's height fractions."""
    return int(round(config["band_top_fraction"] * height)), int(round(config["band_bottom_fraction"] * height))


def to_gray(rgb: np.ndarray) -> np.ndarray:
    """Luma of an (..., 3) RGB array as float64."""
    return rgb.astype(np.float64) @ RGB_TO_GRAY_WEIGHTS


def motion_score(source_gray_frames: np.ndarray, synthetic_gray_frames: np.ndarray, band: tuple[int, int]) -> float:
    """Median over band pixels of std_synthetic / (std_source + MOTION_EPSILON); std is over the frame axis (needs >= 2 frames)."""
    top, bottom = band
    source_std = source_gray_frames[:, top:bottom].std(axis=0)
    synthetic_std = synthetic_gray_frames[:, top:bottom].std(axis=0)
    return float(np.median(synthetic_std / (source_std + MOTION_EPSILON)))


def structure_score(source_gray: np.ndarray, synthetic_gray: np.ndarray, band: tuple[int, int]) -> float:
    """Pearson correlation of the vertical Sobel gradients of the two band crops; 0.0 when either gradient is constant."""
    top, bottom = band
    source_gradient = ndimage.sobel(source_gray[top:bottom], axis=AXIS_ROWS).ravel()
    synthetic_gradient = ndimage.sobel(synthetic_gray[top:bottom], axis=AXIS_ROWS).ravel()
    if source_gradient.std() == 0 or synthetic_gradient.std() == 0:
        return 0.0
    return float(np.corrcoef(source_gradient, synthetic_gradient)[0, 1])


def match_frames(clip_dir: Path, frames_dir: Path) -> tuple[list[tuple[int, Path]], int]:
    """(source frame index, synthetic jpg) pairs matched by exact timestamp, sorted by index, and the count of unmatched jpgs."""
    frame_map = json.loads((clip_dir / FRAME_MAP_NAME).read_text())["frame_index_to_timestamp_us"]
    index_by_timestamp = {int(stamp): int(index) for index, stamp in frame_map.items()}
    pairs, unmatched = [], 0
    for jpg_path in frames_dir.glob("*.jpg"):
        if jpg_path.stem.isdigit() and int(jpg_path.stem) in index_by_timestamp:
            pairs.append((index_by_timestamp[int(jpg_path.stem)], jpg_path))
        else:
            unmatched += 1
    return sorted(pairs), unmatched


def load_pair_gray(source_rgb_frames: list, frame_index: int, jpg_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(source gray, synthetic gray, source rgb, synthetic rgb) with the synthetic frame resized to the source frame's size."""
    from PIL import Image
    source_rgb = source_rgb_frames[frame_index]
    height, width = source_rgb.shape[:2]
    synthetic_rgb = np.asarray(Image.open(jpg_path).convert("RGB").resize((width, height)))
    return to_gray(source_rgb), to_gray(synthetic_rgb), source_rgb, synthetic_rgb


def score_clip(clip_dir: Path, frames_dir: Path, config: dict) -> dict:
    """Both scores of one clip over its timestamp-matched frames (NaN when fewer than two frames match)."""
    pairs, unmatched = match_frames(clip_dir, frames_dir)
    result = {"num_scored_frames": len(pairs), "num_unmatched_frames": unmatched, "motion_score": np.nan, "structure_score": np.nan}
    if len(pairs) < 2:
        return result
    source_rgb_frames = decode_video(clip_dir / SOURCE_VIDEO_NAME)
    band = band_rows(source_rgb_frames[0].shape[0], config)
    gray_pairs = [load_pair_gray(source_rgb_frames, index, path)[:2] for index, path in pairs]
    source_gray, synthetic_gray = (np.stack(frames) for frames in zip(*gray_pairs))
    result["motion_score"] = motion_score(source_gray, synthetic_gray, band)
    result["structure_score"] = float(np.median([structure_score(src, syn, band) for src, syn in gray_pairs]))
    return result


LABELLED_COLUMNS = ["label", "prompt_key", "timestamp_us", "clip_id", "frame_structure_score", "clip_motion_score", "clip_structure_score"]
REQUIRED_LABEL_COLUMNS = {"label", "prompt_key", "timestamp_us"}


def labelled_frame_rows(labels: pd.DataFrame, clip_scores: pd.DataFrame, processed_root: Path, config: dict) -> pd.DataFrame:
    """One row per (label row, clip whose frames folder holds that timestamp under that prompt), with frame and clip scores.
    Each clip's source.mp4 is decoded and its frames matched once, however many labels fall in it; a failing clip is skipped."""
    rows = []
    for clip in clip_scores.itertuples():
        clip_labels = labels[labels.prompt_key == clip.prompt_key]
        frames_dir = processed_root / "synthetic" / FRAMES_DIR_NAME / clip.prompt_key / clip.clip_id
        if clip_labels.empty or not frames_dir.is_dir() or isinstance(clip.error, str):
            continue
        clip_dir = processed_root / "synthetic" / CLIPS_DIR_NAME / clip.clip_id
        index_by_path = {path: index for index, path in match_frames(clip_dir, frames_dir)[0]}
        source_rgb_frames = None
        for label_row in clip_labels.itertuples():
            jpg_path = frames_dir / f"{label_row.timestamp_us}.jpg"
            if not jpg_path.exists():
                continue
            frame_score = np.nan
            if jpg_path in index_by_path:
                if source_rgb_frames is None:
                    source_rgb_frames = decode_video(clip_dir / SOURCE_VIDEO_NAME)
                band = band_rows(source_rgb_frames[0].shape[0], config)
                source_gray, synthetic_gray = load_pair_gray(source_rgb_frames, index_by_path[jpg_path], jpg_path)[:2]
                frame_score = structure_score(source_gray, synthetic_gray, band)
            rows.append({"label": label_row.label, "prompt_key": label_row.prompt_key, "timestamp_us": label_row.timestamp_us,
                         "clip_id": clip.clip_id, "frame_structure_score": frame_score,
                         "clip_motion_score": clip.motion_score, "clip_structure_score": clip.structure_score})
    return pd.DataFrame(rows, columns=LABELLED_COLUMNS)


def group_stats(clip_scores: pd.DataFrame, group_column: str) -> pd.DataFrame:
    """Clip count and quartiles (25 %, median, 75 %) of both scores per value of `group_column`."""
    grouped = clip_scores.groupby(group_column)
    table = grouped.size().rename("clips").to_frame()
    for score_name in SCORE_NAMES:
        for quantile in QUARTILES:
            table[f"{score_name} q{int(quantile * 100)}"] = grouped[score_name].quantile(quantile)
    return table.round(3).reset_index()


def clip_labels_table(labelled: pd.DataFrame) -> pd.DataFrame:
    """One row per labelled clip: `artifact` if ANY of its labelled frames is labelled artifact, else `clean` (any other label);
    `conflicting` is True when the clip's frames carry both an artifact and a non-artifact label."""
    is_artifact = labelled.label == ARTIFACT_LABEL
    clips = labelled.drop_duplicates("clip_id").set_index("clip_id")[["clip_motion_score", "clip_structure_score"]]
    clips["is_artifact"] = is_artifact.groupby(labelled.clip_id).any()
    clips["conflicting"] = is_artifact.groupby(labelled.clip_id).any() & (~is_artifact).groupby(labelled.clip_id).any()
    return clips


def _separation_row(score_name: str, is_artifact: pd.Series, scores: pd.Series) -> dict:
    """Min/max of artifact vs clean scores of one score and whether artifact max < clean min (NaN scores dropped)."""
    artifact, clean = scores[is_artifact].dropna(), scores[~is_artifact].dropna()
    return {"score": score_name, "artifact_n": len(artifact), "artifact_min": artifact.min(), "artifact_max": artifact.max(),
            "clean_n": len(clean), "clean_min": clean.min(), "clean_max": clean.max(),
            "separates": bool(len(artifact) and len(clean) and artifact.max() < clean.min())}


def separation_table(labelled: pd.DataFrame) -> pd.DataFrame:
    """Clip-level separation of both clip scores (clip labels from clip_labels_table)."""
    clips = clip_labels_table(labelled)
    return pd.DataFrame([_separation_row(name, clips.is_artifact, clips[f"clip_{name}"]) for name in SCORE_NAMES]).round(3)


def frame_separation_table(labelled: pd.DataFrame) -> pd.DataFrame:
    """Frame-level separation of frame_structure_score using each labelled frame's own label (no clip aggregation)."""
    return pd.DataFrame([_separation_row("frame_structure_score", labelled.label == ARTIFACT_LABEL, labelled.frame_structure_score)]).round(3)


def flagged_table(clip_scores: pd.DataFrame, config: dict) -> pd.DataFrame | None:
    """Clips whose flag_score is below flag_threshold; None while either is null in the config."""
    if config.get("flag_threshold") is None or config.get("flag_score") is None:
        return None
    return clip_scores[clip_scores[config["flag_score"]] < config["flag_threshold"]]


def markdown_table(table: pd.DataFrame) -> str:
    """Pipe table of a DataFrame."""
    header = "| " + " | ".join(map(str, table.columns)) + " |\n|" + "---|" * len(table.columns) + "\n"
    return header + "".join("| " + " | ".join(map(str, row)) + " |\n" for row in table.itertuples(index=False))


def write_summary(path: Path, clip_scores: pd.DataFrame, labelled: pd.DataFrame, config: dict) -> None:
    """summary.md: TL;DR, separation table, per-source_run and per-prompt stats, flagged clips when a threshold is set."""
    flagged = flagged_table(clip_scores, config)
    error_count = int(clip_scores.error.notna().sum())
    conflicts = clip_labels_table(labelled).query("conflicting").index.tolist() if len(labelled) else []
    lines = ["# Hood-artifact scan", "", "## TL;DR",
             f"- {len(clip_scores)} clips; {error_count} errored; {int(clip_scores.motion_score.isna().sum())} without a motion score (error or under two matched frames).",
             f"- Band rows {config['band_top_fraction']}-{config['band_bottom_fraction']} of the height; low score = suspicious.",
             "- " + ("flag threshold not set: scores only." if flagged is None
                     else f"{len(flagged)} clips flagged ({config['flag_score']} < {config['flag_threshold']})."), "",
             "## Separation of labelled frames' clips", (markdown_table(separation_table(labelled)) + "\n" + (f"Clips with conflicting labels: {', '.join(conflicts)}\n" if conflicts else "No clip has conflicting labels.\n")
                 if len(labelled) else "No labelled frame found.\n"),
             "## Separation of labelled frames (frame-level labels)", markdown_table(frame_separation_table(labelled)) if len(labelled) else "No labelled frame found.\n",
             "## Per source_run", markdown_table(group_stats(clip_scores, "source_run")),
             "## Per prompt_key", markdown_table(group_stats(clip_scores, "prompt_key"))]
    if flagged is not None:
        flagged = flagged.assign(synthetic_frames=flagged.num_scored_frames + flagged.num_unmatched_frames)
        for column in ("source_run", "prompt_key"):
            summary = flagged.groupby(column).agg(flagged_clips=("clip_id", "size"), synthetic_frames=("synthetic_frames", "sum"),
                                                  clip_ids=("clip_id", ", ".join)).reset_index()
            lines += [f"## Flagged per {column}", markdown_table(summary)]
    path.write_text("\n".join(lines) + "\n")


def write_sheet(path: Path, clip_ids: list, scores: dict, processed_root: Path, prompt_by_clip: dict, config: dict) -> None:
    """One row per clip (middle matched frame: source | synthetic), titled with clip_id and score."""
    figure, axes = plt.subplots(len(clip_ids), 2, figsize=(2 * SHEET_PANEL_INCHES, len(clip_ids) * SHEET_PANEL_INCHES * SHEET_ASPECT), squeeze=False)
    for axis_row, clip_id in zip(axes, clip_ids):
        clip_dir = processed_root / "synthetic" / CLIPS_DIR_NAME / clip_id
        pairs, _ = match_frames(clip_dir, processed_root / "synthetic" / FRAMES_DIR_NAME / prompt_by_clip[clip_id] / clip_id)
        frame_index, jpg_path = pairs[len(pairs) // 2]
        _, _, source_rgb, synthetic_rgb = load_pair_gray(decode_video(clip_dir / SOURCE_VIDEO_NAME), frame_index, jpg_path)
        for axis, image, name in zip(axis_row, (source_rgb, synthetic_rgb), ("source", "synthetic")):
            axis.imshow(image)
            axis.set_title(f"{name} {clip_id} {scores[clip_id]:.3f}", fontsize=TITLE_FONT_SIZE)
            axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=SHEET_DPI)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-root", type=Path, default=Path("data/processed"))
    parser.add_argument("--config", type=Path, default=Path("configs/synthetic.yaml"))
    parser.add_argument("--labels", type=Path, default=Path("data/diagnostics/hood_artifact_labels.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/hood_scan"))
    parser.add_argument("--sheet-count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())["hood_artifact_scan"]
    labels = pd.read_csv(args.labels)  # read first: a missing or malformed labels file fails before the long scoring loop
    missing_columns = REQUIRED_LABEL_COLUMNS - set(labels.columns)
    if missing_columns:
        parser.error(f"{args.labels} lacks columns {sorted(missing_columns)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    registry = list(csv.DictReader((args.processed_root / "synthetic" / "clips.csv").open()))
    rows = []
    for registry_row in registry:
        frames_dir = args.processed_root / "synthetic" / FRAMES_DIR_NAME / registry_row["prompt_key"] / registry_row["clip_id"]
        error = None
        try:
            scores = score_clip(args.processed_root / "synthetic" / CLIPS_DIR_NAME / registry_row["clip_id"], frames_dir, config)
        except Exception as exception:  # one bad clip must not abort the scan; it is recorded and reported
            error = f"{type(exception).__name__}: {exception}"
            scores = {"num_scored_frames": 0, "num_unmatched_frames": 0, "motion_score": np.nan, "structure_score": np.nan}
            print(f"ERROR {registry_row['clip_id']}: {error}", flush=True)
        rows.append({"clip_id": registry_row["clip_id"], "source_run": registry_row["source_run"], "prompt_key": registry_row["prompt_key"], **scores, "error": error})
        print(f"scored {len(rows)}/{len(registry)} {registry_row['clip_id']}", flush=True)
    clip_scores = pd.DataFrame(rows, columns=["clip_id", "source_run", "prompt_key", "num_scored_frames", "num_unmatched_frames",
                                              "motion_score", "structure_score", "error"])
    clip_scores.to_csv(args.output_dir / "clip_scores.csv", index=False)
    labelled = labelled_frame_rows(labels, clip_scores, args.processed_root, config)
    labelled.to_csv(args.output_dir / "labelled_frames.csv", index=False)
    write_summary(args.output_dir / "summary.md", clip_scores, labelled, config)
    prompt_by_clip = dict(zip(clip_scores.clip_id, clip_scores.prompt_key))
    scored = clip_scores.dropna(subset=list(SCORE_NAMES))
    for score_name in SCORE_NAMES:
        by_score = dict(zip(scored.clip_id, scored[score_name]))
        ordered = sorted(by_score, key=by_score.get)
        lowest, rest = ordered[:args.sheet_count], ordered[args.sheet_count:]
        random_sample = random.Random(args.seed).sample(rest, min(args.sheet_count, len(rest)))
        for suffix, clip_ids in (("lowest", lowest), ("random", random_sample)):
            if clip_ids:
                write_sheet(args.output_dir / f"sheet_{score_name}_{suffix}.png", clip_ids, by_score, args.processed_root, prompt_by_clip, config)


if __name__ == "__main__":
    main()
