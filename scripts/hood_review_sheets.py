"""Diagnostic: thumbnail review sheets so a person can label every synthetic snow clip by eye for a "hood artifact"
(an enlarged mirrored car bonnet drawn across the lower third).

Each clip is one cell of three thumbnails (its first, middle and last synthetic frame), numbered by review index in
(source_run, clip_id) order. Writes review_sheet_<NN>.png files and review_index.csv to the output folder.
Reads only the synthetic folder (registry + frames); never test data. Changes no data.
"""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

THUMB_WIDTH = 200  # thumbnail width in px; height keeps each frame's aspect ratio
CLIPS_PER_ROW = 3
ROWS_PER_SHEET = 8
CLIPS_PER_SHEET = CLIPS_PER_ROW * ROWS_PER_SHEET
FRAME_POSITIONS = ("first", "middle", "last")
THUMBS_PER_CLIP = len(FRAME_POSITIONS)
THUMB_GAP_PX = 6  # gap between the thumbnails of one clip
CELL_GAP_PX = 40  # gap between clip cells, so clips are clearly separated
CELL_PADDING_PX = 6  # space between a cell's border and its thumbnails
MARGIN_PX = 20  # white margin around the whole sheet
LABEL_FONT_SIZE = 36  # the "#<index>" label above each cell
LABEL_BAND_PX = LABEL_FONT_SIZE + 12  # vertical room reserved above each cell's thumbnails for its label
BACKGROUND_COLOUR = (255, 255, 255)
LABEL_COLOUR = (0, 0, 0)
CELL_BORDER_COLOUR = (190, 190, 190)
SYNTHETIC_DIR_NAME = "synthetic"
FRAMES_DIR_NAME = "frames"
REGISTRY_NAME = "clips.csv"
FRAME_SUFFIX = ".jpg"
SHEET_FILE_PATTERN = "review_sheet_{sheet_number:02d}.png"
INDEX_FILE_NAME = "review_index.csv"
INDEX_COLUMNS = [
    "review_index", "clip_id", "source_run", "prompt_key", "sheet",
    "first_timestamp_us", "middle_timestamp_us", "last_timestamp_us",
]
DEFAULT_PROCESSED_ROOT = "data/processed"
DEFAULT_OUTPUT_DIR = "outputs/hood_scan"


def sorted_frame_paths(frames_dir: Path) -> list[Path]:
    """The clip's frame JPEGs sorted numerically by timestamp stem; non-digit stems are skipped."""
    frame_paths = [path for path in frames_dir.glob(f"*{FRAME_SUFFIX}") if path.stem.isdigit()]
    return sorted(frame_paths, key=lambda path: int(path.stem))


def picked_frame_paths(frame_paths: list[Path]) -> dict[str, Path]:
    """The first, middle and last frame of a time-sorted list (the middle one rounds down for an even count)."""
    if not frame_paths:
        raise ValueError("clip has no frames to review")
    return {
        "first": frame_paths[0],
        "middle": frame_paths[len(frame_paths) // 2],
        "last": frame_paths[-1],
    }


def load_review_clips(processed_root: Path) -> list[dict]:
    """Registry rows ordered by (source_run, clip_id), each with its review frame paths and timestamps.
    Raises when a registry clip has no frames folder content, so the review numbering never silently skips a clip."""
    synthetic_dir = processed_root / SYNTHETIC_DIR_NAME
    registry_rows = list(csv.DictReader((synthetic_dir / REGISTRY_NAME).open()))
    registry_rows.sort(key=lambda row: (row["source_run"], row["clip_id"]))
    review_clips = []
    for registry_row in registry_rows:
        frames_dir = synthetic_dir / FRAMES_DIR_NAME / registry_row["prompt_key"] / registry_row["clip_id"]
        try:
            picked = picked_frame_paths(sorted_frame_paths(frames_dir))
        except ValueError as error:
            raise ValueError(f"{registry_row['clip_id']} ({frames_dir}): {error}") from error
        review_clips.append({
            "clip_id": registry_row["clip_id"],
            "source_run": registry_row["source_run"],
            "prompt_key": registry_row["prompt_key"],
            "frame_paths": picked,
            "timestamps_us": {position: int(picked[position].stem) for position in FRAME_POSITIONS},
        })
    return review_clips


def load_thumbnail(frame_path: Path) -> Image.Image:
    """The frame as an RGB image THUMB_WIDTH px wide, height from its own aspect ratio."""
    with Image.open(frame_path) as frame_image:
        rgb_image = frame_image.convert("RGB")
        thumb_height = round(rgb_image.height * THUMB_WIDTH / rgb_image.width)
        return rgb_image.resize((THUMB_WIDTH, thumb_height), Image.Resampling.LANCZOS)


def clip_cell_width() -> int:
    """Width of one clip cell: its thumbnails side by side with the gaps between them, plus padding."""
    return THUMBS_PER_CLIP * THUMB_WIDTH + (THUMBS_PER_CLIP - 1) * THUMB_GAP_PX + 2 * CELL_PADDING_PX


def build_sheet(sheet_clips: list[dict], first_review_index: int, label_font: ImageFont.FreeTypeFont) -> Image.Image:
    """One sheet: rows of CLIPS_PER_ROW cells, each cell labelled '#<review index>' above its three thumbnails."""
    cell_width = clip_cell_width()
    rows = [sheet_clips[start:start + CLIPS_PER_ROW] for start in range(0, len(sheet_clips), CLIPS_PER_ROW)]
    thumbs_per_row = [
        [[load_thumbnail(clip["frame_paths"][position]) for position in FRAME_POSITIONS] for clip in row]
        for row in rows
    ]
    row_thumb_heights = [max(thumb.height for cell in row for thumb in cell) for row in thumbs_per_row]
    row_heights = [LABEL_BAND_PX + CELL_PADDING_PX * 2 + thumb_height for thumb_height in row_thumb_heights]
    sheet_width = 2 * MARGIN_PX + CLIPS_PER_ROW * cell_width + (CLIPS_PER_ROW - 1) * CELL_GAP_PX
    sheet_height = 2 * MARGIN_PX + sum(row_heights) + (len(rows) - 1) * CELL_GAP_PX
    sheet_image = Image.new("RGB", (sheet_width, sheet_height), BACKGROUND_COLOUR)
    draw = ImageDraw.Draw(sheet_image)
    cell_top = MARGIN_PX
    review_index = first_review_index
    for row_index, row_cells in enumerate(thumbs_per_row):
        for column_index, cell_thumbs in enumerate(row_cells):
            cell_left = MARGIN_PX + column_index * (cell_width + CELL_GAP_PX)
            cell_bottom = cell_top + row_heights[row_index]
            draw.rectangle([cell_left, cell_top, cell_left + cell_width - 1, cell_bottom - 1], outline=CELL_BORDER_COLOUR)
            draw.text((cell_left + CELL_PADDING_PX, cell_top + CELL_PADDING_PX), f"#{review_index}", font=label_font, fill=LABEL_COLOUR)
            thumb_top = cell_top + LABEL_BAND_PX + CELL_PADDING_PX
            for thumb_index, thumb in enumerate(cell_thumbs):
                thumb_left = cell_left + CELL_PADDING_PX + thumb_index * (THUMB_WIDTH + THUMB_GAP_PX)
                sheet_image.paste(thumb, (thumb_left, thumb_top))
            review_index += 1
        cell_top += row_heights[row_index] + CELL_GAP_PX
    return sheet_image


def write_review_outputs(review_clips: list[dict], output_dir: Path) -> int:
    """Writes every review sheet and review_index.csv; returns the number of sheets written."""
    output_dir.mkdir(parents=True, exist_ok=True)
    label_font = ImageFont.load_default(size=LABEL_FONT_SIZE)
    index_rows = []
    sheet_count = 0
    for sheet_start in range(0, len(review_clips), CLIPS_PER_SHEET):
        sheet_count += 1
        sheet_clips = review_clips[sheet_start:sheet_start + CLIPS_PER_SHEET]
        first_review_index = sheet_start + 1
        build_sheet(sheet_clips, first_review_index, label_font).save(output_dir / SHEET_FILE_PATTERN.format(sheet_number=sheet_count))
        for offset, clip in enumerate(sheet_clips):
            index_rows.append({
                "review_index": first_review_index + offset,
                "clip_id": clip["clip_id"],
                "source_run": clip["source_run"],
                "prompt_key": clip["prompt_key"],
                "sheet": sheet_count,
                "first_timestamp_us": clip["timestamps_us"]["first"],
                "middle_timestamp_us": clip["timestamps_us"]["middle"],
                "last_timestamp_us": clip["timestamps_us"]["last"],
            })
    with (output_dir / INDEX_FILE_NAME).open("w", newline="") as index_file:
        writer = csv.DictWriter(index_file, fieldnames=INDEX_COLUMNS)
        writer.writeheader()
        writer.writerows(index_rows)
    return sheet_count


def main() -> None:
    """CLI: build review sheets for every clip of the synthetic registry."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed-root", type=Path, default=Path(DEFAULT_PROCESSED_ROOT))
    parser.add_argument("--output-dir", type=Path, default=Path(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()
    review_clips = load_review_clips(args.processed_root)
    sheet_count = write_review_outputs(review_clips, args.output_dir)
    print(f"{len(review_clips)} clips on {sheet_count} sheets -> {args.output_dir}")


if __name__ == "__main__":
    main()
