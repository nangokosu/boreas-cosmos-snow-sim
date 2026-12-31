"""Video of the human's path with each model's planned path on top, for one val recording or one test clip.

Usage: python scripts/plot_val_trajectories.py --predictions LABEL=NPZ [LABEL=NPZ ...] [--banner TEXT]
           [--start-us US] [--duration-s S] [--output-dir DIR] [--name NAME]

Reads predict_val npz files of one recording (val_clear, val_real_snow, ...), the local data/processed/trainval manifest
+ frames and the recording's raw poses/calib. Each frame: the camera view with the paths on the road, beside a top view in
metres; dots every DOT_INTERVAL_S, so a slower plan has its dots closer together. Writes <NAME>_overlay.mp4 (+ stills
overlay_<NAME>_<n>.png), with --start-us/--duration-s also <NAME>_clip_overlay.mp4, and prints one 2 s ADE table per model.
Open loop: the path never feeds back into the car.

Test clip (only with BOTH flags; without them test data is refused):
       --test-dataset-dir DIR --test-run ID --start-us US --duration-s S --predictions LABEL=eval_frames/<slug>__<sel>.npz ...
DIR holds eval's manifest.jsonl, labels.npz and the clip's query frames (--list-frames prints them). eval.py's npz has no
timestamp, so each row is matched to a manifest row by its episode and its stored errors, which only that frame's target
reproduces. Only the clip is rendered and no ADE table is printed (outputs/metrics.csv is canonical).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from boreas_cosmos_diffusion.alpamayo_adapter import LABELS_FILE_NAME, read_manifest
from boreas_cosmos_diffusion.boreas_io import Calib
from boreas_cosmos_diffusion.download import crop_box_for_aspect, size_within_pixel_bounds
from boreas_cosmos_diffusion.metrics import (
    ade, ade_lateral, ade_longitudinal, curve_mask, load_eval_config, path_frame_errors, step_errors,
)
from boreas_cosmos_diffusion.predict import NO_TEST_ROOT
from boreas_cosmos_diffusion.prediction_sets import load_prediction_sets, parse_label_paths
from boreas_cosmos_diffusion.visual_check import (
    CONFIG_DIR, MIN_OVERLAY_DEPTH_M, PROCESSED_ROOT, REPO_ROOT, SCORED_HORIZON_S, aligned_camera_to_ego,
    draw_overlay_frame, project_to_output_frame, two_second_forward_left, write_overlay_outputs)

TRAINVAL_DIR = PROCESSED_ROOT / "trainval"
TEST_ROOT = PROCESSED_ROOT / "test"  # only passed to read_manifest so it can refuse it; never read
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "figures"
DEFAULT_OUTPUT_NAME = "stage1_val"  # default --name; write_overlay_outputs writes overlay_<name>.mp4 + overlay_<name>_<n>.png stills
VIDEO_FILE_SUFFIX = "_overlay.mp4"  # final video is <name>_overlay.mp4
CLIP_NAME_SUFFIX = "_clip"
MICROSECONDS_PER_SECOND = 1_000_000
EVAL_ERROR_KEYS = ("error_l2", "error_lateral", "error_longitudinal")  # per frame, saved by eval.py
# eval.py's errors are recomputed from the same float arrays, so only rounding differs. On 2020-12-01-13-26 val data all
# but 11-12 of 1652 frames had a single match at this value; the others were at 0.018 m/s or less.
MATCH_TOLERANCE_M = 1e-5
OPEN_LOOP_NOTE = "open loop: the plan never moves the car"

MAX_MODELS = 3  # more paths than this are unreadable on one road; also the all-pairs cap of the palette
HUMAN_COLOUR = (255, 255, 255)  # wide white ribbon with black edges: unlike any model and visible on snow and asphalt
HUMAN_DOT_COLOUR = (1, 1, 1)  # black time dots on the white ribbon; not (0, 0, 0), which draw_overlay_frame treats as unset
# dataviz reference palette, dark slots 1-3 (blue, orange, aqua); validate_palette.js --pairs all passes them.
MODEL_COLOURS = ((51, 140, 237), (231, 102, 36), (0, 168, 136))
CASING_COLOUR = (0, 0, 0)

DOT_INTERVAL_S = 0.5  # equal-time dots: 12 over the 6.4 s plan, far enough apart to see pace differences
UPSCALE_FACTOR = 2  # panels are drawn at the model-input size, then doubled so text and dots are legible
# Line widths are in pre-upscale pixels. The human ribbon is wider than a dot so a model line on top leaves white edges;
# the model line is thinner than a dot so the equal-time dots stand out as beads.
HUMAN_CASING_WIDTH_PX = 9
HUMAN_LINE_WIDTH_PX = 7
MODEL_LINE_WIDTH_PX = 1

# Top view: fixed range so frames are comparable; 70 m ahead holds a 6.4 s plan up to about 39 km/h, faster ones leave
# the top edge. A few metres behind keep the car marker on screen.
BIRDS_EYE_FORWARD_RANGE_M = (-5.0, 70.0)
BIRDS_EYE_GRID_STEP_M = 10.0
BIRDS_EYE_WIDTH_FRACTION = 0.5  # of the camera panel width: about 25 m to each side
CAR_MARKER_HALF_PX = 4  # pre-upscale

SURFACE_COLOUR = (25, 25, 25)
GRID_COLOUR = (60, 60, 60)
TEXT_COLOUR = (239, 239, 239)
MUTED_TEXT_COLOUR = (156, 156, 156)
BANNER_FILL = (176, 0, 32)  # red bar: the warning must not be mistaken for a caption
BANNER_HEIGHT_PX = 40
BANNER_FONT_PX = 28
HEADER_ROW_PX = 30
HEADER_HEIGHT_PX = HEADER_ROW_PX * (MAX_MODELS + 2) + 10  # status row, human row, one per model, padding
FONT_PX = 22
SMALL_FONT_PX = 16
MARGIN_PX = 12
SWATCH_WIDTH_PX = 36
SWATCH_HEIGHT_PX = 8
LABEL_COLUMN_PX = 240  # room for a model label before its numbers


def parse_predictions(values: list[str]) -> dict[str, Path]:
    """LABEL=NPZ strings -> {label: path}, in the given order (which fixes each label's colour)."""
    if len(values) > MAX_MODELS:
        raise ValueError(f"at most {MAX_MODELS} models can be shown, got {len(values)}")
    return parse_label_paths(values)


def clip_positions(timestamps_us: np.ndarray, start_us: int | None, duration_s: float | None) -> np.ndarray:
    """Positions in the time-sorted timestamps within [start, start + duration); None means from the first / to the end."""
    start = timestamps_us[0] if start_us is None else start_us
    selected = timestamps_us >= start
    if duration_s is not None:
        selected &= timestamps_us < start + duration_s * MICROSECONDS_PER_SECOND
    if not selected.any():
        raise ValueError(f"no frame in the clip starting at {start} us lasting {duration_s} s")
    return np.flatnonzero(selected)


def birds_eye_pixels(xy: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """(N, 2+) [forward, left] metres -> (N, 2) [column, row]: forward up, left on the left, one scale for both axes."""
    width, height = size
    nearest_m, farthest_m = BIRDS_EYE_FORWARD_RANGE_M
    pixels_per_m = height / (farthest_m - nearest_m)
    return np.stack([width / 2 - xy[:, 1] * pixels_per_m, (farthest_m - xy[:, 0]) * pixels_per_m], axis=1)


def draw_path(image: Image.Image, pixels: np.ndarray, in_front: np.ndarray, colour: tuple, is_human: bool,
              step_s: float, start_pixel: np.ndarray | None = None) -> None:
    """One path on a panel (in place): line through all visible points, then a dot every DOT_INTERVAL_S.

    start_pixel begins the line only (the car in the top view); dots are still counted from the first waypoint.

    The dot at the scored horizon (2 s) is larger and ringed.
    """
    draw = ImageDraw.Draw(image)
    visible = [tuple(point) for point in pixels[in_front]]  # one polyline, so wide lines have no notches at the joints
    if start_pixel is not None:
        visible = [tuple(start_pixel), *visible]
    widths = ((CASING_COLOUR, HUMAN_CASING_WIDTH_PX), (colour, HUMAN_LINE_WIDTH_PX)) if is_human else (
        (colour, MODEL_LINE_WIDTH_PX),)
    for line_colour, width in widths if visible else ():
        draw.line(visible, fill=line_colour, width=width, joint="curve")
    points_per_dot = int(round(DOT_INTERVAL_S / step_s))
    dot_indices = np.arange(points_per_dot - 1, len(pixels), points_per_dot)
    is_scored_horizon = dot_indices == int(round(SCORED_HORIZON_S / step_s)) - 1
    draw_overlay_frame(image, pixels[dot_indices], in_front[dot_indices], is_scored_horizon, "",
                       fixed_colour=HUMAN_DOT_COLOUR if is_human else colour)


def birds_eye_background(size: tuple[int, int]) -> Image.Image:
    """Empty top view: grid lines every BIRDS_EYE_GRID_STEP_M and a triangle at the car."""
    image = Image.new("RGB", size, SURFACE_COLOUR)
    draw = ImageDraw.Draw(image)
    for forward_m in np.arange(0.0, BIRDS_EYE_FORWARD_RANGE_M[1], BIRDS_EYE_GRID_STEP_M):
        row = birds_eye_pixels(np.array([[forward_m, 0.0]]), size)[0, 1]
        draw.line([(0, row), (size[0], row)], fill=GRID_COLOUR)
    column, row = birds_eye_pixels(np.zeros((1, 2)), size)[0]
    draw.polygon([(column, row - CAR_MARKER_HALF_PX), (column - CAR_MARKER_HALF_PX, row + CAR_MARKER_HALF_PX),
                  (column + CAR_MARKER_HALF_PX, row + CAR_MARKER_HALF_PX)], fill=MUTED_TEXT_COLOUR)
    return image


def upscale(image: Image.Image) -> Image.Image:
    """The panel enlarged by UPSCALE_FACTOR."""
    return image.resize((image.width * UPSCALE_FACTOR, image.height * UPSCALE_FACTOR), Image.LANCZOS)


def render_frame(camera_image: Image.Image, project, human_xyz: np.ndarray, model_xyz: dict, status_text: str,
                 metric_texts: dict, banner: str, step_s: float, human_note: str = "") -> np.ndarray:
    """One video frame as an RGB array: banner, legend header, camera panel beside the top view.

    project maps (N, 3) ego points to (pixels in camera_image, in_front). model_xyz and metric_texts are keyed by label.
    """
    camera = camera_image.copy()
    birds_eye = birds_eye_background((int(camera.width * BIRDS_EYE_WIDTH_FRACTION), camera.height))
    # Human first, so every model is drawn on top of the wide ribbon.
    paths = [(human_xyz, HUMAN_COLOUR, True)] + [
        (xyz, MODEL_COLOURS[model_index], False) for model_index, xyz in enumerate(model_xyz.values())]
    for xyz, colour, is_human in paths:
        # Predictions carry no height, so on a slope they take the human path's to land where it does.
        draw_path(camera, *project(np.column_stack([xyz[:, :2], human_xyz[:, 2]])), colour, is_human, step_s)
        # The path starts at the car in the top view.
        pixels = birds_eye_pixels(xyz, birds_eye.size)
        car_pixel = birds_eye_pixels(np.zeros((1, 2)), birds_eye.size)[0]
        draw_path(birds_eye, pixels, np.ones(len(pixels), dtype=bool), colour, is_human, step_s, car_pixel)

    camera, birds_eye = upscale(camera), upscale(birds_eye)
    banner_height = BANNER_HEIGHT_PX if banner else 0
    top = banner_height + HEADER_HEIGHT_PX
    canvas = Image.new("RGB", (camera.width + birds_eye.width, top + camera.height), SURFACE_COLOUR)
    canvas.paste(camera, (0, top))
    canvas.paste(birds_eye, (camera.width, top))
    draw = ImageDraw.Draw(canvas)
    font, small_font = ImageFont.load_default(size=FONT_PX), ImageFont.load_default(size=SMALL_FONT_PX)
    if banner:
        draw.rectangle((0, 0, canvas.width, banner_height - 1), fill=BANNER_FILL)
        draw.text((canvas.width / 2, banner_height / 2), banner, fill=TEXT_COLOUR,
                  font=ImageFont.load_default(size=BANNER_FONT_PX), anchor="mm")

    # Header: status, then one legend row per path with that model's numbers.
    draw.text((MARGIN_PX, banner_height + HEADER_ROW_PX / 2 + 4), status_text, fill=TEXT_COLOUR, font=font, anchor="lm")
    draw.text((canvas.width - MARGIN_PX, banner_height + HEADER_ROW_PX / 2 + 4),
              f"dots every {DOT_INTERVAL_S:g} s, ringed dot = {SCORED_HORIZON_S:g} s; errors cover the first "
              f"{SCORED_HORIZON_S:g} s; pace 1.00 = human", fill=MUTED_TEXT_COLOUR, font=small_font, anchor="rm")
    legend = [("Human driver", HUMAN_COLOUR, human_note)] + [
        (label, MODEL_COLOURS[model_index], metric_texts[label]) for model_index, label in enumerate(model_xyz)]
    for row_index, (label, colour, numbers) in enumerate(legend, start=1):
        middle = banner_height + HEADER_ROW_PX * (row_index + 0.5) + 4
        draw.rectangle((MARGIN_PX, middle - SWATCH_HEIGHT_PX / 2, MARGIN_PX + SWATCH_WIDTH_PX,
                        middle + SWATCH_HEIGHT_PX / 2), fill=colour)
        text_left = 2 * MARGIN_PX + SWATCH_WIDTH_PX
        draw.text((text_left, middle), label, fill=TEXT_COLOUR, font=font, anchor="lm")
        draw.text((text_left + LABEL_COLUMN_PX, middle), numbers, fill=TEXT_COLOUR, font=font, anchor="lm")

    # Top-view annotations, drawn after upscaling so they stay sharp.
    draw.text((camera.width + MARGIN_PX, top + MARGIN_PX), "Top view, forward is up", fill=TEXT_COLOUR, font=small_font)
    for forward_m in np.arange(BIRDS_EYE_GRID_STEP_M, BIRDS_EYE_FORWARD_RANGE_M[1], BIRDS_EYE_GRID_STEP_M):
        row = birds_eye_pixels(np.array([[forward_m, 0.0]]), (birds_eye.width, birds_eye.height))[0, 1]
        draw.text((canvas.width - MARGIN_PX, top + row), f"{forward_m:.0f} m", fill=MUTED_TEXT_COLOUR,
                  font=small_font, anchor="rb")
    draw.line([(camera.width, top), (camera.width, canvas.height)], fill=GRID_COLOUR, width=UPSCALE_FACTOR)
    return np.asarray(canvas)


def metric_text(path_error: float, plan_progress: float, human_progress: float, min_path_length_m: float) -> str:
    """This frame's path error and pace ratio; n/a where the human barely moved (no direction, or a division by ~0)."""
    if np.isnan(path_error):
        return f"path error n/a   pace n/a   (human path under {min_path_length_m:g} m)"
    pace = f"{plan_progress / human_progress:.2f}" if human_progress >= min_path_length_m else f"n/a (human moved under {min_path_length_m:g} m)"
    return f"path error {path_error:.2f} m   pace {pace}"


def match_eval_rows(records, waypoints_xyz: np.ndarray, eval_arrays: dict, test_run: str, step_s: float,
                    wanted=None) -> np.ndarray:
    """Predictions (len(wanted), 64, 2) of one eval.py frame file for records[wanted] (positions; None = all).

    records are all of the test drive's manifest records.

    A row matches a record when it has the record's episode and its prediction against the record's target gives the
    stored errors. Several matches (a standing car) fall back to the same position within the episode, which relies
    on eval.py writing rows in manifest order. ValueError when an episode's row count differs, a record has no row or
    two records get one row.
    """
    drive_rows = np.flatnonzero(eval_arrays["test_run"] == test_run)
    matched_rows, by_position = [], 0
    for record in records if wanted is None else [records[position] for position in wanted]:
        episode_rows = drive_rows[eval_arrays["episode_index"][drive_rows] == record.episode_index]
        record_count = sum(other.episode_index == record.episode_index for other in records)
        if len(episode_rows) != record_count:
            raise ValueError(f"episode {record.episode_index}: {len(episode_rows)} eval rows, {record_count} manifest rows")
        predicted = two_second_forward_left(eval_arrays["predictions"][episode_rows], step_s)
        target = two_second_forward_left(waypoints_xyz[record.label_row][None], step_s)
        difference = np.abs(predicted - target)
        errors = (step_errors(predicted, target).mean(axis=1), difference[..., 1].mean(axis=1),
                  difference[..., 0].mean(axis=1))
        agrees = np.all([np.abs(error - eval_arrays[key][episode_rows]) <= MATCH_TOLERANCE_M
                         for key, error in zip(EVAL_ERROR_KEYS, errors)], axis=0)
        candidates = episode_rows[agrees]
        if len(candidates) > 1:
            by_position += 1
            position = sum(other.episode_index == record.episode_index and other.timestamp_us < record.timestamp_us
                           for other in records)
            candidates = candidates[candidates == episode_rows[position:position + 1]]
        if len(candidates) != 1:
            raise ValueError(f"no eval row for timestamp {record.timestamp_us}, episode {record.episode_index}: "
                             "the npz and the test dataset dir are not from the same test build")
        matched_rows.append(candidates[0])
    if len(set(matched_rows)) != len(matched_rows):
        raise ValueError("two manifest rows matched one eval row")
    if by_position:
        print(f"{by_position} frames matched by their position in the episode (standing car)")
    return eval_arrays["predictions"][matched_rows]


def load_test_clip(dataset_dir: Path, test_run: str, npz_paths: dict, start_us: int, duration_s: float,
                   step_s: float) -> dict:
    """Rows of one test drive's clip, time-sorted, in the layout load_val_rows returns."""
    records = read_manifest(dataset_dir / "manifest.jsonl", dataset_dir, NO_TEST_ROOT)
    drive = sorted((record for record in records if record.run_id == test_run), key=lambda record: record.timestamp_us)
    if not drive:
        raise ValueError(f"no manifest row of {test_run} in {dataset_dir}")
    timestamps_us = np.array([record.timestamp_us for record in drive])
    clip = clip_positions(timestamps_us, start_us, duration_s)
    with np.load(dataset_dir / LABELS_FILE_NAME) as labels:
        waypoints_xyz, speeds_mps = labels["waypoints_xyz"], labels["speed_mps"]
    predictions = {}
    for label, path in npz_paths.items():
        with np.load(path) as npz_file:
            eval_arrays = {name: npz_file[name] for name in ("predictions", "episode_index", "test_run", *EVAL_ERROR_KEYS)}
        matched = match_eval_rows(drive, waypoints_xyz, eval_arrays, test_run, step_s, clip).astype(np.float64)
        if any(np.array_equal(matched, other[..., :2]) for other in predictions.values()):
            raise ValueError(f"{label} has the same predictions as another model")
        predictions[label] = np.pad(matched, ((0, 0), (0, 0), (0, 1)))  # eval keeps forward/left only; z is unused
    clip_records = [drive[position] for position in clip]
    return {"sequence_id": f"boreas-{test_run}", "dataset_dir": dataset_dir, "records": clip_records,
            "timestamp_us": timestamps_us[clip], "predictions": predictions,
            "targets": waypoints_xyz[[record.label_row for record in clip_records]].astype(np.float64),
            "speed_mps": speeds_mps[[record.label_row for record in clip_records]]}


def load_val_rows(npz_paths: dict) -> dict:
    """Every frame of predict_val npz files of one recording, time-sorted, with its local trainval records."""
    for label, path in npz_paths.items():
        with np.load(path) as npz_file:
            if "test_run" in npz_file.files:
                raise ValueError(f"{label}: {path} holds test results; pass --test-dataset-dir and --test-run")
    sets = load_prediction_sets(npz_paths)
    results = next(iter(sets.values()))  # rows, episodes, timestamps and targets are identical across sets
    records = read_manifest(TRAINVAL_DIR / "manifest.jsonl", TRAINVAL_DIR, TEST_ROOT)
    assert_records_match_npz(records, results)
    order = np.argsort(results["timestamp_us"], kind="stable")
    clip_records = [records[int(row_index)] for row_index in results["row_indices"][order]]
    run_ids = {record.run_id for record in clip_records}
    if len(run_ids) != 1:
        raise ValueError(f"expected one recording in the npz, found {sorted(run_ids)}")
    for label, predicted in sets.items():
        print(f"{label}: checkpoint step {int(predicted['checkpoint_step'])}")
    return {"sequence_id": f"boreas-{run_ids.pop()}", "dataset_dir": TRAINVAL_DIR, "records": clip_records,
            "timestamp_us": results["timestamp_us"][order], "speed_mps": results["speed_mps"][order],
            "targets": results["targets"][order].astype(np.float64),
            "predictions": {label: predicted["predictions"][order].astype(np.float64)
                            for label, predicted in sets.items()}}


class LazyFrames:
    """Sequence of video frames rendered on demand: a whole recording does not fit in memory as arrays."""

    def __init__(self, render, positions: np.ndarray):
        """render(position) -> RGB array; positions are the frames of this video, in order."""
        self.render, self.positions = render, positions

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, frame_number: int) -> np.ndarray:
        return self.render(self.positions[frame_number])

    def __iter__(self):
        return (self.render(position) for position in self.positions)


def write_video(frames: LazyFrames, fps: int, output_dir: Path, name: str) -> Path:
    """Write stills + video via write_overlay_outputs and rename the video to <name>_overlay.mp4."""
    video_path = write_overlay_outputs(frames, fps, output_dir, name)
    return video_path.replace(output_dir / f"{name}{VIDEO_FILE_SUFFIX}")


def source_image_size(calib_dir: Path) -> tuple[int, int]:
    """(width, height) of the raw camera frames, read from the calib intrinsics (the stored JPEGs are cropped+resized)."""
    width, height = yaml.safe_load((calib_dir / "camera0_intrinsics.yaml").read_text())["image_size"]
    return int(width), int(height)


def error_table(predictions: np.ndarray, targets: np.ndarray, step_s: float, curve_min_lateral_m: float) -> list[tuple]:
    """Rows (name, frames, ADE, lateral ADE, longitudinal ADE) over the scored 2 s points: all, curve, straight."""
    predicted, target = (two_second_forward_left(array, step_s) for array in (predictions, targets))
    is_curve = curve_mask(target, curve_min_lateral_m)
    rows = []
    for name, selected in (("all", np.ones(len(target), dtype=bool)), ("curve", is_curve), ("straight", ~is_curve)):
        if selected.any():
            rows.append((name, int(selected.sum()), ade(step_errors(predicted[selected], target[selected])),
                         ade_lateral(predicted[selected], target[selected]),
                         ade_longitudinal(predicted[selected], target[selected])))
    return rows


def assert_records_match_npz(records, results: dict) -> None:
    """Raise ValueError at the first npz row whose local manifest record has another timestamp or episode."""
    for result_position, row_index in enumerate(results["row_indices"]):
        record = records[int(row_index)]
        npz_timestamp_us, npz_episode_index = int(results["timestamp_us"][result_position]), int(results["episode_index"][result_position])
        if record.timestamp_us != npz_timestamp_us or record.episode_index != npz_episode_index:
            raise ValueError(
                f"npz row {result_position} (manifest row {int(row_index)}): npz has timestamp_us {npz_timestamp_us}, episode "
                f"{npz_episode_index}; local manifest has {record.timestamp_us}, {record.episode_index}; the local trainval "
                "differs from the one used for the predictions")


def main(argv=None) -> None:
    """Render the val video (and optional clip) plus 2 s ADE tables, or only the clip of a test drive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", nargs="+", metavar="LABEL=NPZ")
    parser.add_argument("--banner", default="", help="warning burned into every frame and still")
    parser.add_argument("--start-us", type=int, help="first timestamp of the extra clip")
    parser.add_argument("--duration-s", type=float, help="length of the extra clip")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--name", default=DEFAULT_OUTPUT_NAME, help="stem for the stills and the <name>_overlay.mp4 video")
    parser.add_argument("--test-dataset-dir", type=Path, help="copy of eval's test dataset dir; needs --test-run")
    parser.add_argument("--test-run", help="test recording id, e.g. YYYY-MM-DD-HH-MM")
    parser.add_argument("--list-frames", action="store_true", help="print the test clip's frame paths and exit")
    arguments = parser.parse_args(argv)
    is_test = arguments.test_dataset_dir is not None
    if is_test != (arguments.test_run is not None):
        parser.error("--test-dataset-dir and --test-run go together")
    if is_test and (arguments.start_us is None or arguments.duration_s is None):
        parser.error("a test clip needs --start-us and --duration-s")
    if arguments.list_frames:
        if not is_test:
            parser.error("--list-frames is for a test clip")
        records = read_manifest(arguments.test_dataset_dir / "manifest.jsonl", arguments.test_dataset_dir, NO_TEST_ROOT)
        end_us = arguments.start_us + arguments.duration_s * MICROSECONDS_PER_SECOND
        for record in records:
            if record.run_id == arguments.test_run and arguments.start_us <= record.timestamp_us < end_us:
                print(record.frame_paths[-1])
        return
    if arguments.predictions is None:
        parser.error("--predictions is required")

    data_prep = yaml.safe_load((CONFIG_DIR / "data_prep.yaml").read_text())
    preprocess, thresholds = data_prep["preprocess"], data_prep["visual_check"]
    num_future, step_s = preprocess["num_future_waypoints"], preprocess["trajectory_step_s"]
    eval_config = load_eval_config()
    min_path_length_m = eval_config["path_min_length_m"]

    npz_paths = parse_predictions(arguments.predictions)
    if is_test:
        rows = load_test_clip(arguments.test_dataset_dir, arguments.test_run, npz_paths, arguments.start_us,
                              arguments.duration_s, step_s)
    else:
        rows = load_val_rows(npz_paths)
    sequence_id, timestamps_us, targets = rows["sequence_id"], rows["timestamp_us"], rows["targets"]

    # Per-drive camera->ego (with its own yaw calibration) and projection.
    raw_root = REPO_ROOT / data_prep["download"]["raw_root"]
    camera_to_ego, _ = aligned_camera_to_ego(raw_root, sequence_id, thresholds, num_future, step_s, preprocess["target_hz"])
    calib_dir = raw_root / sequence_id / "calib"
    projection = Calib(str(calib_dir)).P0
    source_width, source_height = source_image_size(calib_dir)
    crop_box = crop_box_for_aspect(source_height, source_width, preprocess["crop_aspect"])
    aspect_width, aspect_height = (int(part) for part in preprocess["crop_aspect"].split(":"))
    output_size = size_within_pixel_bounds(aspect_width, aspect_height, *preprocess["camera_pixel_bounds"])
    height_shift = np.array([0.0, 0.0, thresholds["ego_origin_height_above_road_m"]])  # road plane under the Applanix point

    def project(xyz: np.ndarray) -> tuple:
        """Ego waypoints dropped onto the road -> (pixels in the stored frame, in_front)."""
        return project_to_output_frame(xyz - height_shift, camera_to_ego, projection, crop_box, output_size,
                                       MIN_OVERLAY_DEPTH_M)

    # Per-frame 2 s path errors for the header.
    frame_errors = {
        label: path_frame_errors(two_second_forward_left(predicted, step_s), targets[..., :2],
                                 two_second_forward_left(targets, step_s), min_path_length_m,
                                 eval_config["path_min_chord_m"])
        for label, predicted in rows["predictions"].items()}
    note, count_text = "", ""
    if is_test:
        expected_count = int(round(arguments.duration_s * preprocess["target_hz"]))
        count_text = f"drew {len(timestamps_us)} of {expected_count} query frames"
        note = f"drive {arguments.test_run}, {OPEN_LOOP_NOTE}"
        print(count_text)

    def render(position: int) -> np.ndarray:
        """Video frame for time-sorted row `position`."""
        record = rows["records"][position]
        image = Image.open(rows["dataset_dir"] / record.frame_paths[-1]).convert("RGB")  # frame at the query time (0 s)
        if image.size != output_size:
            raise ValueError(f"stored frame {image.size} differs from the configured output size {output_size}")
        elapsed_s = (timestamps_us[position] - timestamps_us[0]) / MICROSECONDS_PER_SECOND
        speed_mps = float(rows["speed_mps"][position])
        status = (f"t = {elapsed_s:.1f} s    speed {speed_mps:.1f} m/s    "
                  f"timestamp {int(timestamps_us[position])} us" + (f"    {count_text}" if count_text else ""))
        texts = {label: metric_text(*(errors[key][position] for key in ("path_error", "plan_progress", "human_progress")),
                                    min_path_length_m) for label, errors in frame_errors.items()}
        model_xyz = {label: predicted[position] for label, predicted in rows["predictions"].items()}
        return render_frame(image, project, targets[position], model_xyz, status, texts, arguments.banner, step_s, note)

    fps = int(preprocess["target_hz"])
    every_position = np.arange(len(timestamps_us))
    videos = [(arguments.name, every_position)]
    if is_test:  # the rows already are the clip
        videos = [(arguments.name + CLIP_NAME_SUFFIX, every_position)]
    elif arguments.start_us is not None or arguments.duration_s is not None:
        clip = clip_positions(timestamps_us, arguments.start_us, arguments.duration_s)
        videos.insert(0, (arguments.name + CLIP_NAME_SUFFIX, clip))  # short one first: quick to check
    for name, positions in videos:
        video_path = write_video(LazyFrames(render, positions), fps, arguments.output_dir, name)
        print(f"{len(positions)} frames -> {video_path}")

    if is_test:
        return
    for label, predicted in rows["predictions"].items():
        print(label)
        print(f"{'subset':<10}{'frames':>8}{'ADE 2s':>10}{'lateral':>10}{'longitud.':>10}")
        for name, frame_count, total, lateral, longitudinal in error_table(
                predicted, targets, step_s, eval_config["curve_min_lateral_m"]):
            print(f"{name:<10}{frame_count:>8}{total:>10.4f}{lateral:>10.4f}{longitudinal:>10.4f}")


if __name__ == "__main__":
    main()
