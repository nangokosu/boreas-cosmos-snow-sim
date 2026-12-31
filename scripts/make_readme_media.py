"""Build docs/media/: one GIF (shown in the README) and one H.264 MP4 (download) per video.

usage: python3 scripts/make_readme_media.py [name-substring]

Needs ffmpeg with drawtext on PATH. The inputs are under outputs/ and data/processed/, which are not in the
repository: this script records how the committed media were made and cannot be run from a fresh clone.
"""

import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
MEDIA_DIR = REPO_ROOT / "docs/media"

MAX_PARALLEL_ENCODES = 4
MEBIBYTE = 1024 * 1024
MAX_GIF_BYTES, MAX_MP4_BYTES, MAX_TOTAL_BYTES = 8_000_000, 10 * MEBIBYTE, 200 * MEBIBYTE
PAGE_WIDTH_PX = 828  # GitHub shows about 830 px; a GIF made at that width is not rescaled by the browser
HOLD_LAST_S = 0.4  # one closed-loop GIF frame: keeps each video's final frame in its GIF
GIF_FRAME_RATE, GIF_COLOURS = 2.5, 96  # closed loop; every 4th source frame keeps 12 GIFs small
MP4_BITRATE_KBPS = 1200  # about 3 MiB for 20 s: under MAX_MP4_BYTES and keeps docs/media small
# Line and marker colours that cover few pixels and would get no palette entry among the camera greys: they are
# painted onto a strip under the frames that palettegen sees. Only for videos with such overlays; a reserved colour
# pulls similar scene colours (such as a yellow centre line) towards itself or starves them of entries.
CLOSED_KEEP_COLOURS = ("0x20D020", "0xD85030", "0xFFA500",
                       "0xE070A0", "0xF0B0D0",  # pink render artefacts far off the path, else shown red
                       "0x24E424", "0xFC9C0C", "0x0C840C", "0xC85840", "0xB48454")  # plan and recorded lines
# Planted-car videos: our car, plan, planted car, other cars and the COLLISION banner (scenario_video.py colours).
PLANTED_KEEP_COLOURS = ("0x338CED", "0xD28E05", "0xE24D8B", "0xCFCFCF", "0xDC3C3D")
# The dull yellow centre line of the reconstruction video covers too few pixels and turns grey without these.
RECONSTRUCTION_KEEP_COLOURS = ("0x484838", "0x584838", "0x685848")
PALETTE_PATCH_PX = 48
# Synthetic colour scenes band badly with a small palette.
OTHER_GIF_COLOURS = {"open_loop_snow": 48, "reconstruction_vs_real": 64,
                     "synthetic_snow_curve": 192, "synthetic_snow_straight": 192}
# Camera-footage GIFs: their own frame rates.
OTHER_GIF_FRAME_RATES = {"open_loop_snow": 5, "reconstruction_vs_real": 3,
                         "synthetic_snow_curve": 4, "synthetic_snow_straight": 3}

# Display order, plain names and colours (those of scripts/plot_val_trajectories.py MODEL_COLOURS).
MODELS = (
    ("shared-stage1-s1000__val_clear", "No-snow", "0x338CED"),
    ("snow-sim-adj-s1000__val_sim", "sim2real", "0xE76624"),
    ("snow-sim-adj-real10-s1000__val_real", "sim2real + real snow", "0x00A888"),
)
HUMAN_COLOUR = "white"
OPEN_LOOP_KEEP_COLOURS = (HUMAN_COLOUR, *(colour for _, _, colour in MODELS))
BACKGROUND, TEXT_COLOUR = "0x191919", "0xEFEFEF"

# Closed loop: 900x1000 single-run videos. Crops are w:h:x:y.
CLOSED_DIR = REPO_ROOT / "outputs/closed_loop/test/results/videos"
CLOSED_CLIPS = (("clip1", "Clip 1", "1611679340689895"), ("clip2", "Clip 2", "1611679320689828"))
CLOSED_SCENARIOS = (
    ("normal", "normal", "Normal snow drive"),
    ("stopped_car", "stopped_car_4", "Stopped car in our lane"),
    ("braking_car", "braking_car_4", "Car ahead brakes hard"),
    ("slippery", "slippery_snow", "Slippery road"),
    ("stopped_car_slippery", "stopped_car_slippery_2", "Stopped car, slippery road"),
    ("no_cars", "without_cars", "No other cars"),
)
CAMERA_CROP = "566:440:168:550"  # below the simulator's "Command" label: the policy gets no navigation command
TOP_VIEW_CROP = "474:390:62:113"  # inside the top view's frame; the metric table on its right is dropped
CLOSED_MP4_WIDTH_PX = 1104  # 368 px per model column
CLOSED_FIRST_FRAME = 1  # frame 0 is stamped before the clip start
SOURCE_FRAME_RATE = 10
# Planted-car scenes are not cropped from AlpaSim's videos, which have the recorded drive burnt in (the human never met
# the planted car). Their inputs are drawn from the raw logs: scripts/sim/scenario_video.py --no-human.
PLANTED_DIR = REPO_ROOT / "outputs/closed_loop/test/hazard_panels"
PLANTED_SCENARIOS = ("stopped_car", "braking_car", "stopped_car_slippery")
CLOSED_CONFIG = REPO_ROOT / "configs/closed_loop.yaml"


class PanelStyle(NamedTuple):
    """How one kind of closed-loop input video is cut into panels and labelled."""

    first_frame: int
    camera_crop: str
    map_crop: str
    lead_in: str
    caption: str


ALPASIM_STYLE = PanelStyle(
    CLOSED_FIRST_FRAME, CAMERA_CROP, TOP_VIEW_CROP, "recorded lead-in, t < 0",
    "Green: recorded drive. Orange: that model's plan. Top view: green box = its car, grey = other cars, faint outline = recorded car.")
PLANTED_STYLE = PanelStyle(
    0,  # these videos start at the clip start
    "766:640:0:92",  # the whole camera image; the header with the internal model name is above it
    "540:540:833:152",  # map around our car (at x=1103, y=604): 35 m ahead; the scale bar below is left out
    "before the model takes over",
    "Top view: blue = the model's car and its path, orange = its plan, pink = planted car, light grey = other cars.")
TENTHS_PER_SECOND = 10  # the running time is printed with one decimal

OPEN_LOOP_VIDEO = REPO_ROOT / "outputs/figures/test_snow_0126_clip_overlay.mp4"
OPEN_LOOP_CROP = "1536:768:0:160"  # drops the header with internal run names; the header is redrawn here
OPEN_LOOP_FRAME_RATE = 5
RECONSTRUCTION_VIDEO = REPO_ROOT / "outputs/closed_loop/with_cars/replay_vs_real_snow_with_cars.mp4"
VIABILITY_DIR = REPO_ROOT / "data/processed/viability"
SYNTHETIC_PROMPTS = ("snow_ind10", "snow_ind12", "snow_ind13")


def takeover_frame() -> int:
    """Source frame where the policy takes over (t = 0 in the reports): the recorded drive is replayed for handover_s.

    Checked against the time stamp inside the videos.
    """
    handover_s = yaml.safe_load(CLOSED_CONFIG.read_text())["clip_rule"]["handover_s"]
    return CLOSED_FIRST_FRAME + round(handover_s * SOURCE_FRAME_RATE)


def find_font() -> str:
    """DejaVu Sans from matplotlib when installed (same glyphs on any machine), else the macOS Arial."""
    try:
        import matplotlib
        return str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf")
    except ImportError:
        return "/System/Library/Fonts/Supplemental/Arial.ttf"


def find_h264_encoder() -> str:
    """libx264 where the ffmpeg build has it, else libopenh264."""
    listing = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], check=True, capture_output=True, text=True).stdout
    return "libx264" if " libx264 " in listing else "libopenh264"


class Canvas:
    """Draws text onto an ffmpeg chain for one output width; sizes are given for PAGE_WIDTH_PX and scaled."""

    def __init__(self, work_dir: Path, width_px: int):
        self.work_dir, self.width_px, self.text_count = work_dir, width_px, 0

    def px(self, page_px: float) -> int:
        """A length at page width, scaled to this output and rounded to even (yuv420p needs even sizes)."""
        return 2 * round(page_px * self.width_px / PAGE_WIDTH_PX / 2)

    def text(self, text: str, x, y, size: int = 15, colour: str = TEXT_COLOUR, enable: str = "",
             y_expression: str = "", expand: bool = False) -> str:
        """One drawtext filter; the text goes through a file so that nothing in it needs filtergraph escaping."""
        self.text_count += 1
        text_path = self.work_dir / f"text_{self.width_px}_{self.text_count}.txt"
        text_path.write_text(text)
        x = self.px(x) if isinstance(x, (int, float)) else x
        enabled = f":enable='{enable}'" if enable else ""
        expansion = "" if expand else ":expansion=none"  # only the running time is expanded; "10%" must stay literal
        return (f"drawtext=fontfile='{find_font()}':textfile='{text_path}'{expansion}:fontsize={self.px(size)}"
                f":fontcolor={colour}:x={x}:y={y_expression or self.px(y)}{enabled}")

    def chip(self, colour: str, x: int, y: int) -> str:
        """A filled square that keys a model name to its colour."""
        return f"drawbox=x={self.px(x)}:y={self.px(y)}:w={self.px(12)}:h={self.px(12)}:color={colour}:t=fill"


def closed_loop_graph(canvas: Canvas, title: str, style: PanelStyle) -> str:
    """Three model columns (camera above top view) under a title and a running time, ending at label [video]."""
    column_px = canvas.width_px // len(MODELS)
    name_px, title_px, legend_px = 28, 28, 26  # heights of the three text bands at page width
    chains = []
    for column, (_, name, _) in enumerate(MODELS):  # no colour chips: orange already means "plan" in these panels
        chains.append(
            f"[{column}:v]trim=start_frame={style.first_frame},setpts=PTS-STARTPTS,split[cam{column}][top{column}];"
            f"[cam{column}]crop={style.camera_crop},scale={column_px}:-2:flags=lanczos[camera{column}];"
            f"[top{column}]crop={style.map_crop},scale={column_px}:-2:flags=lanczos[plan{column}];"
            f"[camera{column}][plan{column}]vstack,pad=iw:ih+{canvas.px(name_px)}:0:{canvas.px(name_px)}:{BACKGROUND},"
            f"{canvas.text(name, 6, 7)},"
            f"drawbox=x=iw-1:y=0:w=1:h=ih:color={BACKGROUND}:t=fill[column{column}]")
    takeover_index = takeover_frame() - CLOSED_FIRST_FRAME
    elapsed = f"(n-{takeover_index})"
    time_text = (f"t = %{{eif:trunc({elapsed}/{SOURCE_FRAME_RATE}):d}}."
                 f"%{{eif:mod({elapsed},{SOURCE_FRAME_RATE}):d}} s")
    columns = "".join(f"[column{column}]" for column in range(len(MODELS)))
    chains.append(
        f"{columns}hstack=inputs={len(MODELS)},"
        f"pad=iw:ih+{canvas.px(title_px + legend_px)}:0:{canvas.px(title_px)}:{BACKGROUND},"
        + ",".join((
            canvas.text(title, 6, 6, size=16),
            canvas.text(time_text, "w-tw-8", 6, size=16, enable=f"gte(n,{takeover_index})", expand=True),
            canvas.text(style.lead_in, "w-tw-8", 6, size=16, enable=f"lt(n,{takeover_index})"),
            canvas.text(style.caption, 6, 0, size=12, y_expression=f"h-{canvas.px(19)}"),
        )) + "[video]")
    return ";".join(chains)


def open_loop_graph(canvas: Canvas) -> str:
    """The overlay video under a new header with plain model names and the clip time."""
    header_px = 52
    legend = [canvas.chip(HUMAN_COLOUR, 6, 30), canvas.text("Human driver", 24, 29)]
    for (_, name, colour), x_px in zip(MODELS, (160, 260, 360)):
        legend += [canvas.chip(colour, x_px, 30), canvas.text(name, x_px + 18, 29)]
    time_text = (f"t = %{{eif:trunc(n/{OPEN_LOOP_FRAME_RATE}):d}}."
                 f"%{{eif:mod(n,{OPEN_LOOP_FRAME_RATE})*{TENTHS_PER_SECOND // OPEN_LOOP_FRAME_RATE}:d}} s")
    return (f"[0:v]crop={OPEN_LOOP_CROP},scale={canvas.width_px}:-2:flags=lanczos,"
            f"pad=iw:ih+{canvas.px(header_px)}:0:{canvas.px(header_px)}:{BACKGROUND},"
            + ",".join([canvas.text("Open loop, real snow: plans are drawn on recorded video and never move the car", 6, 7),
                        canvas.text(time_text, "w-tw-8", 29, expand=True), *legend]) + "[video]")


def reconstruction_graph(canvas: Canvas) -> str:
    """The source is already labelled; only rescale it."""
    return f"[0:v]scale={canvas.width_px}:-2:flags=lanczos[video]"


def synthetic_graph(canvas: Canvas) -> str:
    """2x2 grid: the clear source, then the three snow prompts."""
    labels = ["Clear source (real)"] + [f"Synthetic, prompt {prompt}" for prompt in SYNTHETIC_PROMPTS]
    cell_px = canvas.width_px // 2
    chains = [f"[{cell}:v]scale={cell_px}:-2:flags=lanczos,"
              f"{canvas.text(label, 6, 6, colour='white')}:box=1:boxcolor=black@0.75:boxborderw={canvas.px(4)}[cell{cell}]"
              for cell, label in enumerate(labels)]
    cells = "".join(f"[cell{cell}]" for cell in range(len(labels)))
    return ";".join([*chains, f"{cells}xstack=inputs={len(labels)}:layout=0_0|w0_0|0_h0|w0_h0[video]"])


def media_table() -> list:
    """(output name, input files, graph builder taking a Canvas, MP4 width in px) for every video."""
    table = []
    for scenario_name, scenario_code, scenario_title in CLOSED_SCENARIOS:
        for clip_name, clip_title, start_us in CLOSED_CLIPS:
            planted = scenario_name in PLANTED_SCENARIOS
            folder, style = (PLANTED_DIR, PLANTED_STYLE) if planted else (CLOSED_DIR, ALPASIM_STYLE)
            inputs = [folder / f"test_2021-01-26-11-22_{start_us}__{scenario_code}__{model_key}__r0.mp4"
                      for model_key, _, _ in MODELS]
            title = f"{clip_title}: {scenario_title}. Reconstructed scene, one run."
            table.append((f"closed_{clip_name}_{scenario_name}", inputs,
                          lambda canvas, title=title, style=style: closed_loop_graph(canvas, title, style),
                          CLOSED_MP4_WIDTH_PX))
    table.append(("open_loop_snow", [OPEN_LOOP_VIDEO], open_loop_graph, 1536))
    table.append(("reconstruction_vs_real", [RECONSTRUCTION_VIDEO], reconstruction_graph, 1728))
    for scene in ("curve", "straight"):
        inputs = [VIABILITY_DIR / f"cosmos3_inputs/{scene}/source.mp4"]
        inputs += [VIABILITY_DIR / f"cosmos3_outputs/nano_depth/{scene}/{prompt}/output.mp4"
                   for prompt in SYNTHETIC_PROMPTS]
        table.append((f"synthetic_snow_{scene}", inputs, synthetic_graph, 1280))
    return table


def run_ffmpeg(inputs: list, graph: str, output_arguments: list, output: Path) -> None:
    """One deterministic ffmpeg run (no metadata, bit-exact muxing)."""
    command = ["ffmpeg", "-y", "-v", "error"]
    for input_path in inputs:
        command += ["-i", str(input_path)]
    command += ["-filter_complex", graph, *output_arguments, "-map_metadata", "-1",
                "-fflags", "+bitexact", "-flags:v", "+bitexact", str(output)]
    subprocess.run(command, check=True)


def build(entry: tuple, encoder: str) -> None:
    """Write one video's MP4 and GIF and check both size limits."""
    name, inputs, graph_builder, mp4_width_px = entry
    with tempfile.TemporaryDirectory() as folder:
        mp4_path, gif_path = MEDIA_DIR / f"{name}.mp4", MEDIA_DIR / f"{name}.gif"
        run_ffmpeg(inputs, graph_builder(Canvas(Path(folder), mp4_width_px)),
                   ["-map", "[video]", "-an", "-c:v", encoder, "-b:v", f"{MP4_BITRATE_KBPS}k",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart"], mp4_path)
        # The GIF is composed at page width (not shrunk from the MP4) so that its text stays sharp.
        keep = (OPEN_LOOP_KEEP_COLOURS if name == "open_loop_snow"
                else PLANTED_KEEP_COLOURS if inputs[0].parent == PLANTED_DIR
                else CLOSED_KEEP_COLOURS if name.startswith("closed_")
                else RECONSTRUCTION_KEEP_COLOURS if name == "reconstruction_vs_real" else ())
        patches = "".join(f"drawbox=x={index * PALETTE_PATCH_PX}:y=ih-{PALETTE_PATCH_PX}:w={PALETTE_PATCH_PX}"
                           f":h={PALETTE_PATCH_PX}:color={colour}:t=fill,"
                          for index, colour in enumerate(keep))
        # Closed loop only: clone the last frame, else the frame rate cut drops the end of the run from the GIF.
        hold = "" if name in OTHER_GIF_FRAME_RATES else f"tpad=stop_mode=clone:stop_duration={HOLD_LAST_S},"
        gif_graph = (graph_builder(Canvas(Path(folder), PAGE_WIDTH_PX))
                     + f";[video]{hold}"
                     f"fps={OTHER_GIF_FRAME_RATES.get(name, GIF_FRAME_RATE)}:round=up:start_time=0,"
                     f"split[frames][sample];"
                     f"[sample]{f'pad=iw:ih+{PALETTE_PATCH_PX},{patches}' if keep else ''}"
                       f"palettegen=max_colors={OTHER_GIF_COLOURS.get(name, GIF_COLOURS)}:stats_mode=full[palette];"
                       f"[frames][palette]paletteuse=dither=none:diff_mode=rectangle[gif]")
        run_ffmpeg(inputs, gif_graph, ["-map", "[gif]", "-loop", "0"], gif_path)
    for path, limit in ((mp4_path, MAX_MP4_BYTES), (gif_path, MAX_GIF_BYTES)):
        if path.stat().st_size > limit:
            raise SystemExit(f"{path.name}: {path.stat().st_size} bytes is over the limit of {limit}")


def main() -> None:
    """Encode every table entry whose name contains the optional argument, then check the folder's total size."""
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is not on PATH")
    wanted = sys.argv[1] if len(sys.argv) > 1 else ""
    table = [entry for entry in media_table() if wanted in entry[0]]
    missing = [str(path.relative_to(REPO_ROOT)) for entry in table for path in entry[1] if not path.is_file()]
    if missing:
        raise SystemExit(f"missing inputs: {missing}")
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    encoder = find_h264_encoder()
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL_ENCODES) as pool:
        list(pool.map(lambda entry: build(entry, encoder), table))
    for path in sorted(MEDIA_DIR.iterdir()):
        print(f"{path.stat().st_size:>10d}  {path.name}")
    total_bytes = sum(path.stat().st_size for path in MEDIA_DIR.iterdir())
    print(f"{total_bytes:>10d}  total")
    if total_bytes > MAX_TOTAL_BYTES:
        raise SystemExit(f"docs/media is {total_bytes} bytes, over {MAX_TOTAL_BYTES}")


if __name__ == "__main__":
    main()
