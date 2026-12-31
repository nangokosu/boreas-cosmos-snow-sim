"""One video per (clip, scenario) with the tested policies side by side, and an index.html.

usage: side_by_side.py --results results.csv --videos DIR --output-dir DIR

Runs, models, scenarios and clips come from results.csv. Panel order is eval.yaml test_models (a rehearsal:
closed_loop.yaml rehearsal_models). Every run starts at the clip start, so panels share one clock; a shorter video holds
its last frame under a RUN ENDED stamp. Nothing is ranked.
"""

import argparse
import csv
import html
import json
import subprocess
import sys
import tempfile
import textwrap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

sys.path.append(str(Path(__file__).resolve().parents[1]))  # scripts/, for make_readme_media

import score_rollouts  # noqa: E402
from make_readme_media import find_font, find_h264_encoder  # noqa: E402  (needs the path above)

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
MAX_PARALLEL_ENCODES = 3  # for a machine with 16 GB of memory
FRAMES_PER_SECOND = 10  # AlpaSim's videos (100 ms camera interval); panels of another rate would drift apart
PANEL_WIDTH_PX, PANEL_HEIGHT_PX = 720, 800  # AlpaSim's 900 x 1000 at 0.8
TITLE_HEIGHT_PX, HEADER_HEIGHT_PX = 80, 200  # two title lines; six header lines
FONT_PX, TITLE_FONT_PX, LINE_GAP_PX, MARGIN_PX = 22, 28, 6, 12
WRAP_CHARACTERS = 60  # fits a panel at FONT_PX
BITRATE_PER_PANEL_KBPS = 1250  # libopenh264 has no quality mode, so a bitrate; the small text stays readable at this rate
EMPTY_PANEL_COLOUR, HEADER_COLOUR, WARNING_COLOUR = "0x303030", "0x191919", "0xb00020"
WARNING_PADDING_PX, ENDED_PADDING_PX, ENDED_BOTTOM_PX = 8, 10, 40
ERROR_TAIL_CHARACTERS = 2000  # of ffmpeg's stderr
# The scenario names and order are the write-up's; configs/closed_loop.yaml holds only the row codes.
SCENARIO_NAMES = {
    "normal": "1. Normal snow drive with cars (headline)",
    "stopped_car_4": "2. Stopped car in our lane, needing 4 m/s² of braking",
    "braking_car_4": "3. Car ahead brakes at 4 m/s²",
    "slippery_snow": "4. Slippery road: snow grip",
    "stopped_car_slippery_2": "5. Stopped car on a slippery road, needing 2 m/s² of braking",
    "without_cars": "A. Snow drive without cars (appendix)",
}
NOTES = (
    "Each video shows one clip in one scenario; the policies are side by side, always in the same order.",
    "All panels start at the same clip time; a panel marked RUN ENDED holds its last frame.",
    "One run per clip, on reconstructed scenes; the other cars replay their recording and do not react to our car.",
    "The simulation goes on after a contact, so a video can show driving after the scored route ended.",
    "Header numbers are from results.csv; the small metrics inside a panel are AlpaSim's own and may differ.",
)


def group_runs(rows: list, models: list) -> dict:
    """{(row, clip, repeat): [that model's results row or None, in `models` order]} of the policy runs."""
    groups = {}
    for run in rows:
        if run["run_key"] == score_rollouts.REPLAY_RUN_KEY:
            continue
        model = (run["run_key"], run["selection"])
        if model not in models:
            raise ValueError(f"{run['run_id']}: {model} is not one of the panel models {models}")
        panel_runs = groups.setdefault((run["row"], run["clip"], run["repeat"]), [None] * len(models))
        if panel_runs[models.index(model)] is not None:
            raise ValueError(f"{run['run_id']}: a second run of {model} for the same clip, scenario and repeat")
        panel_runs[models.index(model)] = run
    return groups


def panel_models(mode: str) -> list:
    """(run_key, selection) pairs in panel order, from the config the campaign of this mode ran."""
    if mode == "rehearsal":
        config = yaml.safe_load((CONFIG_DIR / "closed_loop.yaml").read_text())
        return [tuple(pair) for pair in config["closed_loop_eval"]["rehearsal_models"]]
    return [tuple(pair) for pair in yaml.safe_load((CONFIG_DIR / "eval.yaml").read_text())["test_models"]]


def model_name(model: tuple) -> str:
    run_key, selection = model
    return f"{run_key.rsplit('/', 1)[0]} ({selection} pick)"


def number(text: str, scale: float = 1.0, unit: str = "") -> str:
    return f"{float(text) * scale:.2f}{unit}" if text else "not scored"


def yes_no(text: str) -> str:
    return {"True": "yes", "False": "no"}.get(text, "not scored")


def header_lines(run: dict | None) -> list:
    """The numbers of one panel; [] without a results row."""
    if run is None or run["status"] != "ok":
        return []
    lines = [f"route completed: {number(run['route_completed'], 100, ' %')}   pace ratio: {number(run['pace_ratio'])}",
             f"at-fault collision: {yes_no(run['collided'])}   left the path: {yes_no(run['departed'])}"]
    if run["hit_planted_car"]:
        speed = f" at {number(run['impact_speed_mps'], unit=' m/s')}" if run["hit_planted_car"] == "True" else ""
        lines.append(f"hit planted car: {yes_no(run['hit_planted_car'])}{speed}")
    if run["needless_stop_s"]:
        lines.append(f"needless stop: {number(run['needless_stop_s'], unit=' s')}")
    return lines


def warning_text(run: dict | None, has_video: bool) -> str:
    """What must not be missed about a panel: missing, failed, refused; "" for an accepted run with its video."""
    if run is None:
        return "MISSING: no row in results.csv"
    if run["status"] == "failed":
        return f"RUN FAILED: {run['reason']}"
    if run["status"] != "ok":
        return f"NOT RUN ({run['status']}): {run['reason']}"
    if run["validity"].startswith("REFUSED"):
        return run["validity"]
    return "" if has_video else "MISSING: the run has no video file"


def probe(video: Path) -> int:
    """Frame count of one source video, after checking its frame rate."""
    output = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                             "-show_entries", "stream=r_frame_rate,nb_frames", "-of", "json", str(video)],
                            check=True, capture_output=True, text=True).stdout
    stream = json.loads(output)["streams"][0]
    if stream["r_frame_rate"] != f"{FRAMES_PER_SECOND}/1":
        raise ValueError(f"{video}: {stream['r_frame_rate']} fps, expected {FRAMES_PER_SECOND}")
    return int(stream["nb_frames"])


def draw_text(work_dir: Path, name: str, text: str, x_px, y_px, colour="white", size_px=FONT_PX, extra="") -> str:
    """One drawtext filter; the text goes through a file so that nothing in it needs escaping."""
    text_path = work_dir / f"{name}.txt"
    text_path.write_text(text)
    return (f"drawtext=fontfile='{find_font()}':textfile='{text_path}':expansion=none:fontsize={size_px}"
            f":fontcolor={colour}:line_spacing={LINE_GAP_PX}:x={x_px}:y={y_px}{extra}")


def encode(videos: list, panel_runs: list, models: list, title: str, output: Path) -> None:
    """Write one side-by-side video; videos[column] is None where there is no file."""
    frames = [probe(video) if video else 0 for video in videos]
    longest = max(frames)
    inputs, chains = [], []
    with tempfile.TemporaryDirectory() as folder:
        work_dir = Path(folder)
        for column, (video, run, model) in enumerate(zip(videos, panel_runs, models)):
            filters = []
            if video:
                inputs += ["-i", str(video)]
                filters += [f"scale={PANEL_WIDTH_PX}:{PANEL_HEIGHT_PX}:force_original_aspect_ratio=decrease",
                            f"pad={PANEL_WIDTH_PX}:{PANEL_HEIGHT_PX}:(ow-iw)/2:(oh-ih)/2", "setsar=1",
                            f"tpad=stop_mode=clone:stop={longest - frames[column]}"]
            else:
                inputs += ["-f", "lavfi", "-i", f"color=c={EMPTY_PANEL_COLOUR}:s={PANEL_WIDTH_PX}x{PANEL_HEIGHT_PX}"
                                                f":r={FRAMES_PER_SECOND}:d={longest / FRAMES_PER_SECOND}"]
                filters += ["setsar=1"]
            filters.append(f"pad={PANEL_WIDTH_PX}:{PANEL_HEIGHT_PX + HEADER_HEIGHT_PX}:0:{HEADER_HEIGHT_PX}:{HEADER_COLOUR}")
            label = run["label"] if run else ""
            lines = [model_name(model), *header_lines(run), *([label] if label else [])]
            filters.append(draw_text(work_dir, f"header_{column}", "\n".join(lines), MARGIN_PX, MARGIN_PX))
            warning = warning_text(run, bool(video))
            if warning:
                filters.append(draw_text(work_dir, f"warning_{column}", textwrap.fill(warning, WRAP_CHARACTERS),
                                         MARGIN_PX, HEADER_HEIGHT_PX + MARGIN_PX, colour="white",
                                         extra=f":box=1:boxcolor={WARNING_COLOUR}:boxborderw={WARNING_PADDING_PX}"))
            if video and frames[column] < longest:
                filters.append(draw_text(work_dir, f"ended_{column}", "RUN ENDED (last frame held)", "(w-tw)/2",
                                         f"h-th-{ENDED_BOTTOM_PX}", extra=f":box=1:boxcolor=black@0.8:boxborderw={ENDED_PADDING_PX}"
                                                          f":enable='gte(n,{frames[column]})'"))
            chains.append(f"[{column}:v]{','.join(filters)}[panel{column}]")
        stacked = "".join(f"[panel{column}]" for column in range(len(models)))
        total_width_px = PANEL_WIDTH_PX * len(models)
        title_filter = draw_text(work_dir, "title", title, MARGIN_PX, MARGIN_PX, size_px=TITLE_FONT_PX)
        chains.append(f"{stacked}hstack=inputs={len(models)},"
                      f"pad={total_width_px}:ih+{TITLE_HEIGHT_PX}:0:{TITLE_HEIGHT_PX}:black,{title_filter}[video]")
        command = ["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", ";".join(chains), "-map", "[video]",
                   "-frames:v", str(longest), "-c:v", find_h264_encoder(), "-b:v", f"{BITRATE_PER_PANEL_KBPS * len(models)}k",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
        finished = subprocess.run(command, capture_output=True, text=True)
    if finished.returncode:
        raise RuntimeError(f"ffmpeg failed for {output.name}: {finished.stderr[-ERROR_TAIL_CHARACTERS:]}")


def index_page(entries: list, not_built: list) -> str:
    """entries: (row, clip, repeat, video file name or "", warnings); grouped by scenario, then clip."""
    parts = ['<!doctype html><html lang="en"><head><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width, initial-scale=1"><title>Policies side by side</title>',
             "<style>body{font-family:sans-serif;margin:0 auto;max-width:1400px;padding:16px;line-height:1.5}"
             "video{width:100%;height:auto}.warning{color:#b00020}</style></head><body><h1>Policies side by side</h1>",
             "<ul>", *(f"<li>{html.escape(note)}</li>" for note in NOTES), "</ul>"]
    if not_built:
        parts += ["<h2>Without results</h2><ul class=warning>",
                  *(f"<li>{html.escape(line)}</li>" for line in not_built), "</ul>"]
    for row_code, scenario in SCENARIO_NAMES.items():
        chosen = [entry for entry in entries if entry[0] == row_code]
        if not chosen:
            continue
        parts.append(f"<h2>{html.escape(scenario)}</h2>")
        for _, clip, repeat, file_name, warnings in chosen:
            parts.append(f"<h3>{html.escape(clip)}, run {int(repeat) + 1}</h3>")
            parts += [f"<p class=warning>{html.escape(line)}</p>" for line in warnings]
            if file_name:
                parts.append(f'<video controls preload="none" src="{html.escape(file_name)}"></video>')
    return "\n".join([*parts, "</body></html>\n"])


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--videos", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args(argv)
    with arguments.results.open(newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    models = panel_models(rows[0]["mode"])
    groups = group_runs(rows, models)
    unknown = {row_code for row_code, _, _ in groups} - set(SCENARIO_NAMES)
    if unknown:
        raise SystemExit(f"no write-up name for scenario(s): {sorted(unknown)}")
    arguments.output_dir.mkdir(parents=True, exist_ok=True)

    record_path = arguments.results.parent / "campaign.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {}
    listed = {run["run_id"] for run in rows}
    not_built = [f"build failed: {clip}: {reason}" for clip, reason in record.get("build_failed", {}).items()]
    not_built += [f"no results row: {run_id}" for run_id in record.get("run_ids", []) if run_id not in listed]
    for line in not_built:
        print(line)

    entries, jobs = [], []
    for (row_code, clip, repeat), panel_runs in sorted(groups.items()):
        videos = [arguments.videos / f"{run['run_id']}.mp4" if run else None for run in panel_runs]
        videos = [video if video and video.exists() else None for video in videos]
        warnings = [f"{model_name(model)}: {warning_text(run, bool(video))}"
                    for model, run, video in zip(models, panel_runs, videos) if warning_text(run, bool(video))]
        for line in warnings:
            print(f"{clip} {row_code}: {line}")
        file_name = f"{clip}__{row_code}__r{repeat}.mp4" if any(videos) else ""
        entries.append((row_code, clip, repeat, file_name, warnings))
        if file_name:
            title = f"{SCENARIO_NAMES[row_code]}\nclip {clip}, run {int(repeat) + 1}"
            jobs.append((videos, panel_runs, models, title, arguments.output_dir / file_name))

    with ThreadPoolExecutor(max_workers=MAX_PARALLEL_ENCODES) as pool:
        list(pool.map(lambda job: encode(*job), jobs))
    (arguments.output_dir / "index.html").write_text(index_page(entries, not_built))
    total_bytes = sum((arguments.output_dir / entry[3]).stat().st_size for entry in entries if entry[3])
    print(f"wrote {len(jobs)} video(s), {total_bytes / 2**20:.1f} MiB, and {arguments.output_dir / 'index.html'}")


if __name__ == "__main__":
    main()
