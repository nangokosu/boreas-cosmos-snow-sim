"""One policy run as one mp4 to judge by eye: the policy's camera image beside a heading-up view from above.

usage: scenario_video.py RUN_DIR OUTPUT.mp4 --title "Stopped car in our lane, needs 4 m/s2 of braking" [--no-human]

--no-human leaves out everything about the recorded human drive (its path, speed, LEFT THE PATH) and the map legend,
for planted-car scenes: the human never met the planted car.

Needs a Python env with AlpaSim. Footprints, contacts, the planted car and the road grip are read with the scorer's own
functions (score_rollouts.py), so the drawn boxes are the boxes the scorer checks. COLLISION is the scorer's first
at-fault contact. LEFT THE PATH is measured against the whole human path, so it can also show after the end of the
scored route, where the scorer no longer counts a departure.
"""

import argparse
import asyncio
import io
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

import closed_loop_metrics
import score_rollouts
from boreas_cosmos_diffusion.metrics import drop_short_steps
from boreas_cosmos_diffusion.waypoints import MICROSECONDS_PER_SECOND

# Layout in pixels; both sides are even, as yuv420p needs.
CAMERA_WIDTH_PX, PANEL_HEIGHT_PX = 766, 640  # the camera image's 1224 x 1024 shape
MAP_WIDTH_PX = 674
MAP_CROP_RIGHT_PX = 606  # with --no-human: right edge of the map crop of scripts/make_readme_media.py PLANTED_STYLE
TOP_HEIGHT_PX, BOTTOM_HEIGHT_PX = 92, 108
VIDEO_WIDTH_PX = CAMERA_WIDTH_PX + MAP_WIDTH_PX
VIDEO_HEIGHT_PX = TOP_HEIGHT_PX + PANEL_HEIGHT_PX + BOTTOM_HEIGHT_PX
MAP_AHEAD_M, MAP_BEHIND_M = 40.0, 10.0  # fixed scale: the view never zooms
SCALE_BAR_M = 10.0
PLAN_DOT_SPACING_S = 1.0
SUPERSAMPLE = 2  # the map is drawn this much larger and shrunk, for smooth lines
FRAMES_PER_SECOND = 10  # AlpaSim's camera interval is 100 ms, so the video runs in real time
KMH_PER_MPS = 3.6
# Dark surface; car, plan and planted-car hues pass a pairwise colour check (all pairs), red is its status colour.
SURFACE, TEXT, MUTED = "#191919", "#efefef", "#a8a8a8"
EGO_COLOUR, PLAN_COLOUR, PLANTED_COLOUR = "#338ced", "#d28e05", "#e24d8b"
HUMAN_COLOUR, OTHER_CAR_COLOUR, ALERT_COLOUR = "#8a8a8a", "#cfcfcf", "#dc3c3d"


def to_view(points_xy, origin_xy, forward_xy, pixels_per_m: float, anchor_px) -> np.ndarray:
    """Local-frame points (N, 2) as pixels of a heading-up view: origin_xy at anchor_px, forward up, left left."""
    forward = np.asarray(forward_xy, dtype=np.float64) / np.linalg.norm(forward_xy)
    left = np.array([-forward[1], forward[0]])
    offsets = np.asarray(points_xy, dtype=np.float64) - origin_xy
    return np.asarray(anchor_px) - pixels_per_m * np.stack([offsets @ left, offsets @ forward], axis=1)


def first_departure_us(ego_xy, ego_us, human_xy, policy_start_us, departure_limit_m, min_chord_m):
    """Time of the first policy-driven sample more than departure_limit_m from the human path, or None."""
    origin = np.asarray(human_xy[0], dtype=np.float64)
    path = drop_short_steps(human_xy - origin, min_chord_m)
    arc_m = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    sideways_m = closed_loop_metrics.project_onto_path(ego_xy - origin, path, arc_m)[1]
    outside = np.flatnonzero((sideways_m > departure_limit_m) & (ego_us >= policy_start_us))
    return int(ego_us[outside[0]]) if outside.size else None


def speed_mps(positions_xy, times_us, time_us: int) -> float:
    """Speed over the sample interval ending at time_us (the first interval at the first sample)."""
    end_row = int(np.clip(np.searchsorted(times_us, time_us), 1, len(times_us) - 1))
    step_s = (times_us[end_row] - times_us[end_row - 1]) / MICROSECONDS_PER_SECOND
    return float(np.linalg.norm(positions_xy[end_row] - positions_xy[end_row - 1]) / step_s)


async def read_camera_frames(log_path: Path) -> list:
    """[(frame_end_us, image bytes)] as AlpaSim sent them to the driver."""
    from alpasim_utils.logs import async_read_pb_log

    frames = []
    async for message in async_read_pb_log(str(log_path)):
        if message.WhichOneof("log_entry") == "driver_camera_image":
            image = message.driver_camera_image.camera_image
            frames.append((image.frame_end_us, image.image_bytes))
    return frames


def load_run(run_dir: Path) -> dict:
    """Everything the frames are drawn from."""
    if not (run_dir / "driver_out").is_dir():
        raise ValueError(f"{run_dir} has no driver_out: only policy runs have a video")
    (log_path,) = run_dir.glob("rollouts/*/*/rollout.asl")
    closed_loop = yaml.safe_load((score_rollouts.CONFIG_DIR / "closed_loop.yaml").read_text())
    data_prep = yaml.safe_load((score_rollouts.CONFIG_DIR / "data_prep.yaml").read_text())
    rollout = score_rollouts.load_rollout(run_dir, log_path, None)
    steps = score_rollouts.load_steps(log_path, run_dir / "eval-config.yaml")
    contacts = closed_loop_metrics.rollout_car_contacts(log_path, run_dir / "eval-config.yaml")
    start_us = rollout["policy_start_us"]

    # ego pose per step, for the heading of the view and for placing each plan in the local frame
    metadata, box_poses = asyncio.run(score_rollouts.read_log(log_path))
    box_from_rig = np.linalg.inv(score_rollouts.pose_matrix(metadata.transform_ego_coords_rig_to_aabb))
    rig_from_ego = np.array(yaml.safe_load((run_dir / "policy.yaml").read_text())["rig_from_ego"], dtype=np.float64)
    local_from_ego = {time_us: pose @ box_from_rig @ rig_from_ego for time_us, pose in box_poses.items()}

    hazard, planted_id = score_rollouts.hazard_columns(run_dir, Path(score_rollouts.scene_folder(run_dir)))
    queries = np.load(run_dir / "driver_out" / "queries.npz")
    return {
        "rollout": rollout,
        "camera": asyncio.run(read_camera_frames(log_path)),
        "steps": steps,
        "step_us": np.array([step[0] for step in steps], dtype=np.int64),
        "local_from_ego": local_from_ego,
        "query_us": queries["query_timestamps_us"],
        "planned_xy": queries["planned_xy"],
        "plan_dot_stride": round(PLAN_DOT_SPACING_S / data_prep["preprocess"]["trajectory_step_s"]),
        "planted_id": planted_id,
        "road_grip": yaml.safe_load((run_dir / "controller-config.yaml").read_text()).get("road_grip"),
        "model_name": rollout["run_key"].rsplit("/", 1)[0],  # drops the seed
        "collision_us": closed_loop_metrics.first_at_fault_collision_us(
            contacts, closed_loop["collision"]["at_fault_contacts"], start_us),
        "departure_us": first_departure_us(
            rollout["ego_xy"], rollout["ego_timestamps_us"], rollout["human_xy"], start_us,
            closed_loop["route_metrics"]["departure_limit_m"], closed_loop["route_metrics"]["route_min_chord_m"]),
    }


def font(size_px: int, bold: bool = False):
    """DejaVu Sans, which ships with matplotlib in the AlpaSim env."""
    from matplotlib import font_manager

    weight = "bold" if bold else "normal"
    return ImageFont.truetype(font_manager.findfont(f"DejaVu Sans:weight={weight}"), size_px)


def draw_map(run: dict, step_row: int) -> Image.Image:
    """The view from above at one simulator step."""
    time_us, ego_footprint, cars = run["steps"][step_row]
    rollout = run["rollout"]
    size = (MAP_WIDTH_PX * SUPERSAMPLE, PANEL_HEIGHT_PX * SUPERSAMPLE)
    pixels_per_m = size[1] / (MAP_AHEAD_M + MAP_BEHIND_M)
    anchor = (size[0] / 2, MAP_AHEAD_M * pixels_per_m)
    pose = run["local_from_ego"][time_us]

    def pixels(points_xy) -> list:
        """Local points as PIL coordinate tuples."""
        return [tuple(point) for point in to_view(points_xy, pose[:2, 3], pose[:2, 0], pixels_per_m, anchor)]

    image = Image.new("RGB", size, SURFACE)
    draw = ImageDraw.Draw(image)
    line_px = 3 * SUPERSAMPLE
    if not run["no_human"]:
        draw.line(pixels(rollout["human_xy"]), fill=HUMAN_COLOUR, width=line_px, joint="curve")
    driven = rollout["ego_xy"][rollout["ego_timestamps_us"] <= time_us]
    if len(driven) > 1:
        draw.line(pixels(driven), fill=EGO_COLOUR, width=line_px, joint="curve")

    for car_id, footprint in cars.items():
        planted = car_id == run["planted_id"]
        outline = pixels(score_rollouts.corner_points(footprint))
        draw.polygon(outline, fill=PLANTED_COLOUR if planted else OTHER_CAR_COLOUR)
        if planted:
            right_px = max(point[0] for point in outline)
            middle_px = float(np.mean([point[1] for point in outline]))
            label_font, label_px, anchor_side = font(18 * SUPERSAMPLE, bold=True), right_px + 8 * SUPERSAMPLE, "lm"
            label_end_px = label_px + draw.textlength("planted car", font=label_font)
            if run["no_human"] and label_end_px > MAP_CROP_RIGHT_PX * SUPERSAMPLE:  # left of the car instead
                label_px, anchor_side = min(point[0] for point in outline) - 8 * SUPERSAMPLE, "rm"
            draw.text((label_px, middle_px), "planted car", fill=PLANTED_COLOUR, anchor=anchor_side, font=label_font)
    draw.polygon(pixels(score_rollouts.corner_points(ego_footprint)), outline=EGO_COLOUR, width=line_px)

    query_row = int(np.searchsorted(run["query_us"], time_us, side="right")) - 1
    if query_row >= 0:  # the latest plan made by now, placed with the pose it was made from
        local_from_ego = run["local_from_ego"][int(run["query_us"][query_row])]
        plan = run["planned_xy"][query_row] @ local_from_ego[:2, :2].T + local_from_ego[:2, 3]
        draw.line(pixels(np.vstack([local_from_ego[:2, 3], plan])), fill=PLAN_COLOUR, width=line_px, joint="curve")
        for u_px, v_px in pixels(plan[run["plan_dot_stride"] - 1::run["plan_dot_stride"]]):
            radius = 4 * SUPERSAMPLE
            draw.ellipse((u_px - radius, v_px - radius, u_px + radius, v_px + radius), fill=PLAN_COLOUR)

    text_font = font(15 * SUPERSAMPLE)
    if not run["no_human"]:
        legend = [("recorded human path", HUMAN_COLOUR), ("our car and path driven", EGO_COLOUR),
                  (f"current plan, dot every {PLAN_DOT_SPACING_S:g} s", PLAN_COLOUR), ("other cars", OTHER_CAR_COLOUR)]
        if run["planted_id"] is not None:
            legend.append(("planted car", PLANTED_COLOUR))
        draw.rectangle((6 * SUPERSAMPLE, 6 * SUPERSAMPLE, 290 * SUPERSAMPLE, (18 + 22 * len(legend)) * SUPERSAMPLE),
                       fill=SURFACE, outline=HUMAN_COLOUR)  # cars pass behind the legend, not through it
        for row, (text, colour) in enumerate(legend):
            top_px = (12 + 22 * row) * SUPERSAMPLE
            draw.rectangle((12 * SUPERSAMPLE, top_px + 6 * SUPERSAMPLE, 30 * SUPERSAMPLE, top_px + 12 * SUPERSAMPLE),
                           fill=colour)
            draw.text((38 * SUPERSAMPLE, top_px), text, fill=TEXT, font=text_font)
    bar_left, bar_v = 16 * SUPERSAMPLE, size[1] - 20 * SUPERSAMPLE
    bar_right = bar_left + SCALE_BAR_M * pixels_per_m
    draw.line((bar_left, bar_v, bar_right, bar_v), fill=TEXT, width=line_px)
    draw.text((bar_right + 8 * SUPERSAMPLE, bar_v), f"{SCALE_BAR_M:g} m", fill=TEXT, font=text_font, anchor="lm")
    return image.resize((MAP_WIDTH_PX, PANEL_HEIGHT_PX), Image.Resampling.LANCZOS)


def draw_frame(run: dict, title: str, time_us: int, image_bytes: bytes) -> np.ndarray:
    """One video frame: title strip, camera and map, numbers strip."""
    rollout = run["rollout"]
    step_row = int(np.abs(run["step_us"] - time_us).argmin())
    step_us, ego_footprint, cars = run["steps"][step_row]
    canvas = Image.new("RGB", (VIDEO_WIDTH_PX, VIDEO_HEIGHT_PX), SURFACE)
    camera = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    canvas.paste(camera.resize((CAMERA_WIDTH_PX, PANEL_HEIGHT_PX), Image.Resampling.LANCZOS), (0, TOP_HEIGHT_PX))
    canvas.paste(draw_map(run, step_row), (CAMERA_WIDTH_PX, TOP_HEIGHT_PX))
    draw = ImageDraw.Draw(canvas)

    elapsed_s = (step_us - run["camera"][0][0]) / MICROSECONDS_PER_SECOND
    phase = "recorded drive (warm-up)" if step_us < rollout["policy_start_us"] else "policy drives"
    draw.text((16, 10), title, fill=TEXT, font=font(30, bold=True))
    draw.text((16, 56), f"model {run['model_name']}   |   {phase}   |   t = {elapsed_s:4.1f} s", fill=MUTED,
              font=font(22))
    draw.text((VIDEO_WIDTH_PX - 16, 58), score_rollouts.LABEL, fill=PLAN_COLOUR, font=font(22, bold=True),
              anchor="ra")

    speeds = {"our car": speed_mps(rollout["ego_xy"], rollout["ego_timestamps_us"], step_us)}
    if not run["no_human"]:
        speeds["human (same clock time)"] = speed_mps(rollout["human_xy"], rollout["human_timestamps_us"], step_us)
    lines = [f"speed, {name}: {value * KMH_PER_MPS:5.1f} km/h  ({value:4.1f} m/s)" for name, value in speeds.items()]
    bottom_px = TOP_HEIGHT_PX + PANEL_HEIGHT_PX
    for row, line in enumerate(lines):
        draw.text((16, bottom_px + 16 + 40 * row), line, fill=TEXT, font=font(24))
    extras = []
    if run["planted_id"] is not None:
        planted = cars.get(run["planted_id"])
        gap = "not in the scene now" if planted is None else f"{ego_footprint.distance(planted):.1f} m"
        extras.append(f"gap to planted car: {gap}")
    if run["road_grip"] is not None:
        extras.append(f"road grip: {run['road_grip']}")
    for row, line in enumerate(extras):
        draw.text((CAMERA_WIDTH_PX + 16, bottom_px + 16 + 40 * row), line, fill=TEXT, font=font(24))

    departure_us = None if run["no_human"] else run["departure_us"]
    alerts = [text for text, since_us in (("COLLISION", run["collision_us"]), ("LEFT THE PATH", departure_us))
              if since_us is not None and step_us >= since_us]
    left_px = 16
    for text in alerts:  # over the camera image, where the eye is
        width_px = draw.textlength(text, font=font(36, bold=True))
        draw.rectangle((left_px, TOP_HEIGHT_PX + 16, left_px + width_px + 28, TOP_HEIGHT_PX + 72), fill=ALERT_COLOUR)
        draw.text((left_px + 14, TOP_HEIGHT_PX + 23), text, fill="white", font=font(36, bold=True))
        left_px += width_px + 44
    return np.asarray(canvas)


def main() -> None:
    """Write the video and print what it shows."""
    import imageio.v2 as imageio

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output_path", type=Path)
    parser.add_argument("--title", required=True)
    parser.add_argument("--no-human", action="store_true", help="leave out the recorded human drive and the legend")
    arguments = parser.parse_args()
    run = load_run(arguments.run_dir)
    run["no_human"] = arguments.no_human
    arguments.output_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(arguments.output_path, fps=FRAMES_PER_SECOND, codec="libx264", pixelformat="yuv420p",
                            macro_block_size=2, output_params=["-movflags", "+faststart"]) as writer:
        for time_us, image_bytes in run["camera"]:
            writer.append_data(draw_frame(run, arguments.title, time_us, image_bytes))
    start_us = run["camera"][0][0]
    events = {name: None if run[key] is None else (run[key] - start_us) / MICROSECONDS_PER_SECOND
              for name, key in (("collision_s", "collision_us"), ("departure_s", "departure_us"))}
    print(f"{score_rollouts.LABEL}: {arguments.output_path} frames {len(run['camera'])} "
          f"size {VIDEO_WIDTH_PX}x{VIDEO_HEIGHT_PX} planted {run['planted_id']} grip {run['road_grip']} {events}")


if __name__ == "__main__":
    main()
