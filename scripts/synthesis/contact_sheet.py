"""Judge Cosmos3-Nano synthetic weather by eye, source vs synthetic frame.

For every window under <viability-dir>/cosmos3_inputs/ that has a synthetic clip
(<viability-dir>/cosmos3_outputs/nano/<window>/<weather>/output.mp4) it writes, into <viability-dir>:
  contact_sheet_<weathers joined by _>.png   per window: a header row of frame indices, a source row, one synthetic
                                row per weather and, when <viability-dir>/real_compare/<window>/ exists, a real-snow row
                                (NUM_COLUMNS evenly spaced frame indices, np.linspace over the clip length); the
                                real-snow row is skipped with --no-real (blind judging)
  pair_<window>_<weather>.png   full-size source and synthetic frame (plus the real snow frame when present) side by
                                side at the middle column
Windows without a synthetic clip are skipped with a printed note.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VIABILITY_DIR = PROJECT_ROOT / "data" / "processed" / "viability"
SCORE_OUTPUTS_SCRIPT = PROJECT_ROOT / "scripts" / "synthesis" / "score_outputs.py"
GENERATOR_MODEL = "nano"
DEFAULT_WEATHER = "snow"
# Frames per contact-sheet row, spread evenly over the clip with np.linspace.
NUM_COLUMNS = 5
# Pixel layout of the contact sheet.
THUMB_WIDTH = 240
COLUMN_GAP = 4
LABEL_WIDTH = 150
HEADER_HEIGHT = 24
ROW_GAP = 6
FONT_SIZE = 14
# Label bar height above each half of the pair image.
PAIR_LABEL_HEIGHT = 24
PAIR_GAP = 8
BACKGROUND_COLOUR = (255, 255, 255)
TEXT_COLOUR = (0, 0, 0)
SOURCE_ROW_NAME = "source"
# real_compare.py output: <viability-dir>/real_compare/<window>/{matches.json, <frame_index>.png}.
REAL_COMPARE_DIR_NAME = "real_compare"
MATCHES_FILE_NAME = "matches.json"
BLANK_TILE_COLOUR = (230, 230, 230)
TILE_TEXT_COLOUR = (255, 255, 255)
TILE_TEXT_STROKE = 1


def load_decode_video():
    """Import decode_video from score_outputs.py (the house MP4 decoder) without running its CLI."""
    spec = importlib.util.spec_from_file_location("score_outputs", SCORE_OUTPUTS_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.decode_video


def sample_indices(clip_length):
    """NUM_COLUMNS frame indices evenly spaced over frames 0 .. clip_length - 1 (rounded to integers)."""
    return np.linspace(0, clip_length - 1, NUM_COLUMNS).round().astype(int).tolist()


def fit_thumbnail(image):
    """Scale an image to THUMB_WIDTH wide, keeping its aspect ratio."""
    thumb_height = round(image.height * THUMB_WIDTH / image.width)
    return image.resize((THUMB_WIDTH, thumb_height))


def load_font():
    """Default PIL font at FONT_SIZE."""
    return ImageFont.load_default(size=FONT_SIZE)


def column_x(column_index):
    """Left edge of a contact-sheet column, after the label gutter."""
    return LABEL_WIDTH + column_index * (THUMB_WIDTH + COLUMN_GAP)


def block_height(block):
    """Height of one window block: its header row plus each image row and its gap."""
    return HEADER_HEIGHT + sum(thumbs[0].height + ROW_GAP for _, thumbs in block["rows"])


def draw_block(sheet, block, top_y, font):
    """Paste one window block (header of frame indices, then the image rows) into sheet, starting at top_y."""
    canvas_draw = ImageDraw.Draw(sheet)
    header_text_y = top_y + HEADER_HEIGHT // 4
    canvas_draw.text((0, header_text_y), block["window"], fill=TEXT_COLOUR, font=font)
    for column_index, frame_index in enumerate(block["indices"]):
        canvas_draw.text((column_x(column_index), header_text_y), f"frame {frame_index}", fill=TEXT_COLOUR, font=font)
    row_y = top_y + HEADER_HEIGHT
    for row_name, thumbs in block["rows"]:
        canvas_draw.text((0, row_y), row_name, fill=TEXT_COLOUR, font=font)
        for column_index, thumb in enumerate(thumbs):
            sheet.paste(thumb, (column_x(column_index), row_y))
        row_y += thumbs[0].height + ROW_GAP


def build_contact_sheet(blocks):
    """Compose all window blocks into one image. Each block: {"window", "indices", "rows": [(name, [thumbs])]}."""
    font = load_font()
    sheet_width = LABEL_WIDTH + NUM_COLUMNS * THUMB_WIDTH + (NUM_COLUMNS - 1) * COLUMN_GAP
    sheet = Image.new("RGB", (sheet_width, sum(block_height(block) for block in blocks)), BACKGROUND_COLOUR)
    top_y = 0
    for block in blocks:
        draw_block(sheet, block, top_y, font)
        top_y += block_height(block)
    return sheet


def build_pair_image(source_image, synthetic_image, window_name, weather, real_image=None, real_label=None):
    """Full-size source and synthetic frame (and the real snow frame when given) side by side under label bars."""
    font = load_font()
    panels = [(source_image, f"{window_name} source"), (synthetic_image, f"{window_name} {weather}")]
    if real_image is not None:
        panels.append((real_image, real_label))
    pair_width = sum(panel.width for panel, _ in panels) + PAIR_GAP * (len(panels) - 1)
    pair_height = PAIR_LABEL_HEIGHT + max(panel.height for panel, _ in panels)
    pair = Image.new("RGB", (pair_width, pair_height), BACKGROUND_COLOUR)
    pair_draw = ImageDraw.Draw(pair)
    left_x = 0
    for panel, label in panels:
        pair.paste(panel, (left_x, PAIR_LABEL_HEIGHT))
        pair_draw.text((left_x, PAIR_LABEL_HEIGHT // 4), label, fill=TEXT_COLOUR, font=font)
        left_x += panel.width + PAIR_GAP
    return pair


def load_real_matches(real_dir, frame_indices, blank_size):
    """Real-snow tiles for the given frame indices from real_compare.py's output folder, or None when it is absent.

    Returns (thumbs, full_images, matches): a blank tile labelled "no match" and a None full image where a column has no
    match; matches maps frame index (int) to that column's record from matches.json.
    """
    matches_path = real_dir / MATCHES_FILE_NAME
    if not matches_path.exists():
        return None
    record = json.loads(matches_path.read_text())
    matches = {column["frame_index"]: column for column in record["columns"]}
    font = load_font()
    thumbs, full_images = [], []
    for frame_index in frame_indices:
        column = matches.get(frame_index)
        image_path = real_dir / f"{frame_index}.png"
        if column is None or column["matched_timestamp_us"] is None or not image_path.exists():
            thumb = Image.new("RGB", blank_size, BLANK_TILE_COLOUR)
            ImageDraw.Draw(thumb).text((COLUMN_GAP, COLUMN_GAP), "no match", fill=TEXT_COLOUR, font=font)
            thumbs.append(thumb)
            full_images.append(None)
            continue
        full_image = Image.open(image_path).convert("RGB")
        thumb = fit_thumbnail(full_image)
        ImageDraw.Draw(thumb).text((COLUMN_GAP, COLUMN_GAP), f"{record['drive']} d={column['distance_m']:.1f} m",
                                   fill=TILE_TEXT_COLOUR, font=font, stroke_width=TILE_TEXT_STROKE, stroke_fill=TEXT_COLOUR)
        thumbs.append(thumb)
        full_images.append(full_image)
    return thumbs, full_images, matches


def main(argument_list=None):
    """CLI: write contact_sheet_<weathers>.png and one pair_<window>_<weather>.png per window and weather with a clip."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--viability-dir", type=Path, default=DEFAULT_VIABILITY_DIR)
    parser.add_argument("--weathers", nargs="+", default=[DEFAULT_WEATHER])
    parser.add_argument("--no-real", action="store_true",
                        help="blind judging: never load or draw the real-snow row/panel")
    parser.add_argument("--model", default=GENERATOR_MODEL, help="generator output folder; non-nano names get a _<model> suffix")
    args = parser.parse_args(argument_list)
    model_suffix = "" if args.model == GENERATOR_MODEL else f"_{args.model}"
    decode_video = load_decode_video()
    inputs_dir = args.viability_dir / "cosmos3_inputs"
    outputs_dir = args.viability_dir / "cosmos3_outputs" / args.model
    blocks = []
    for window_dir in sorted(path for path in inputs_dir.iterdir() if (path / "frames").is_dir()):
        window_name = window_dir.name
        synthetic_by_weather = {}
        for weather in args.weathers:
            output_path = outputs_dir / window_name / weather / "output.mp4"
            if output_path.exists():
                synthetic_by_weather[weather] = decode_video(output_path)
            else:
                print(f"skip {window_name} {weather}: no {output_path}")
        if not synthetic_by_weather:
            continue
        source_paths = sorted((window_dir / "frames").glob("*.png"))
        clip_length = min([len(source_paths)] + [len(frames) for frames in synthetic_by_weather.values()])
        print(f"{window_name}: source frames {len(source_paths)}, "
              + ", ".join(f"{weather} frames {len(frames)}" for weather, frames in synthetic_by_weather.items())
              + f", compared {clip_length}")
        indices = sample_indices(clip_length)
        source_thumbs = [fit_thumbnail(Image.open(source_paths[frame_index]).convert("RGB")) for frame_index in indices]
        rows = [(f"{window_name} {SOURCE_ROW_NAME}", source_thumbs)]
        for weather, frames in synthetic_by_weather.items():
            rows.append((f"{window_name} {weather}",
                         [fit_thumbnail(Image.fromarray(frames[frame_index])) for frame_index in indices]))
        real = None if args.no_real else load_real_matches(
            args.viability_dir / REAL_COMPARE_DIR_NAME / window_name, indices, source_thumbs[0].size)
        if real is not None:
            rows.append((f"{window_name} real snow", real[0]))
        blocks.append({"window": window_name, "indices": indices, "rows": rows})
        # The pair shows the middle contact-sheet column (the clip's middle frame for odd clip lengths).
        middle_column = NUM_COLUMNS // 2
        middle_index = indices[middle_column]
        real_image, real_label = None, None
        if real is not None and real[1][middle_column] is not None:
            real_image = real[1][middle_column]
            real_label = f"{window_name} real snow d={real[2][middle_index]['distance_m']:.1f} m"
        for weather, frames in synthetic_by_weather.items():
            pair = build_pair_image(Image.open(source_paths[middle_index]).convert("RGB"),
                                    Image.fromarray(frames[middle_index]), window_name, weather, real_image, real_label)
            pair_path = args.viability_dir / f"pair_{window_name}_{weather}{model_suffix}.png"
            pair.save(pair_path)
            print(f"wrote {pair_path}")
    if not blocks:
        print(f"no window has an output for weathers {args.weathers}; nothing written")
        return
    sheet_path = args.viability_dir / f"contact_sheet_{'_'.join(args.weathers)}{model_suffix}.png"
    build_contact_sheet(blocks).save(sheet_path)
    print(f"wrote {sheet_path}")


if __name__ == "__main__":
    main()
