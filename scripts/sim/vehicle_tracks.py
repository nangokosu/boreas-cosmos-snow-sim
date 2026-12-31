"""Join per-scan vehicle boxes (detect_vehicles.py) into one path per car, checked against camera labels.

Boxes and tracks are in the converter's local world frame; a box is x, y, z (centre), length, width, height, yaw.
The camera masks come from a segmentation model and are not perfect: a real car it misses is dropped here, and
"missed" blobs may be people or label noise (every movable class counts). Used only to build simulator scenes.

    python scripts/sim/vehicle_tracks.py --detections detections.npz --ncore-manifest DIR/CLIP.json --labels-dir DIR \
        --output tracks.json [--overlay out.mp4]

ncore, zarr and av are imported inside functions, so the tracking and the camera check run without them.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import numpy as np
import yaml
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull

MICROSECONDS_PER_SECOND = 1_000_000
NEAR_PLANE_M = 0.1  # box edges are cut here before projecting; any small positive depth, only avoids dividing by zero
UNLINKABLE_COST = 1e9  # far above any ground distance, so the assignment first maximises the number of allowed links
# corner index = 4*(front) + 2*(left) + (top); two corners share an edge when exactly one of the three differs
CORNER_SIGNS = np.array([[front, left, top] for front in (-0.5, 0.5) for left in (-0.5, 0.5) for top in (-0.5, 0.5)])
BOX_EDGES = [(first, first | bit) for first in range(8) for bit in (1, 2, 4) if not first & bit]
TABLE_KEYS_PER_CLIP = ("clip", "processed_scan_times_us")  # every other detection array has one row per box
TRACK_COLOUR, MISSED_COLOUR = (0, 255, 0), (255, 0, 0)
LINE_WIDTH_PX, LABEL_FONT_PX = 4, 36


class CameraView(NamedTuple):
    """A rectified pinhole camera and where it was at each of its frames."""

    intrinsics: np.ndarray      # (3, 3)
    frame_times_us: np.ndarray  # (F,) int64
    world_camera: np.ndarray    # (F, 4, 4) float64 T_world_camera (x right, y down, z forward)
    image_size: tuple           # (width, height)

    def nearest_frame(self, time_us) -> int:
        """Index of the frame closest in time."""
        return int(np.abs(self.frame_times_us - time_us).argmin())


@dataclass
class VehicleTrack:
    """One car: a centre and heading per processed scan from its first to its last detection, one size."""

    track_id: str
    class_id: str
    timestamps_us: np.ndarray  # (N,) int64
    centers: np.ndarray        # (N, 3) float64 local world
    size: np.ndarray           # (3,) length, width, height
    yaw: np.ndarray            # (N,) radians, CCW from world x
    num_detections: int = 0    # scans with a detection; the other timestamps are filled in


def box_corners(box) -> np.ndarray:
    """(8, 3) world corners of one box, in CORNER_SIGNS order."""
    cosine, sine = np.cos(box[6]), np.sin(box[6])
    offsets = CORNER_SIGNS * box[3:6]
    return box[:3] + offsets @ np.array([[cosine, sine, 0.0], [-sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def to_camera(points_world, world_camera) -> np.ndarray:
    """World points in the camera frame (inverse of the rigid transform, float64)."""
    return (points_world - world_camera[:3, 3]) @ world_camera[:3, :3]


def project(points_camera, intrinsics) -> np.ndarray:
    """(N, 2) pixels of camera-frame points that are in front of the camera."""
    pixels = points_camera @ intrinsics.T
    return pixels[:, :2] / pixels[:, 2:3]


def projected_edges(box, projection, frame_index) -> list:
    """The box's 12 edges as pixel segments, cut at the near plane; edges wholly behind the camera are left out."""
    corners = to_camera(box_corners(box), projection.world_camera[frame_index])
    segments = []
    for first, second in BOX_EDGES:
        start, end = corners[first], corners[second]
        if start[2] < NEAR_PLANE_M and end[2] < NEAR_PLANE_M:
            continue
        if start[2] < NEAR_PLANE_M or end[2] < NEAR_PLANE_M:
            cut = start + (end - start) * (NEAR_PLANE_M - start[2]) / (end[2] - start[2])
            start, end = (cut, end) if start[2] < NEAR_PLANE_M else (start, cut)
        segments.append(project(np.array([start, end]), projection.intrinsics))
    return segments


def clip_to_image(polygon, image_size) -> np.ndarray:
    """The part of a convex polygon inside the image (Sutherland-Hodgman, one image border after the other)."""
    for axis, limit, sign in ((0, 0, 1), (0, image_size[0], -1), (1, 0, 1), (1, image_size[1], -1)):
        inside_distance = sign * (polygon[:, axis] - limit)  # >= 0 on the image's side of this border
        clipped = []
        for vertex_index, (point, distance) in enumerate(zip(polygon, inside_distance)):
            previous_point, previous_distance = polygon[vertex_index - 1], inside_distance[vertex_index - 1]
            if (distance >= 0) != (previous_distance >= 0):  # the edge crosses the border: add the crossing
                share = previous_distance / (previous_distance - distance)
                clipped.append(previous_point + share * (point - previous_point))
            if distance >= 0:
                clipped.append(point)
        polygon = np.array(clipped).reshape(-1, 2)
    return polygon


def polygon_area(polygon) -> float:
    """Shoelace area."""
    if len(polygon) < 3:
        return 0.0
    columns, rows = polygon[:, 0], polygon[:, 1]
    return 0.5 * abs(np.dot(columns, np.roll(rows, -1)) - np.dot(rows, np.roll(columns, -1)))


def box_outline(box, projection, frame_index) -> tuple:
    """(share of the box's outline that is inside the image, (row and column slices, bool mask) of that part).

    The second item is None when nothing of the box is in the image.
    """
    segments = projected_edges(box, projection, frame_index)
    if not segments:
        return 0.0, None
    pixels = np.concatenate(segments)
    outline = pixels[ConvexHull(pixels).vertices]
    visible = clip_to_image(outline, projection.image_size)
    visible = np.clip(visible, 0, projection.image_size)  # a crossing can round to just outside, shifting the window
    if not polygon_area(visible):
        return 0.0, None
    corner = np.floor(visible.min(axis=0)).astype(int)
    size = np.ceil(visible.max(axis=0)).astype(int) - corner
    canvas = Image.new("1", (int(size[0]), int(size[1])), 0)
    ImageDraw.Draw(canvas).polygon([tuple(vertex) for vertex in visible - corner], fill=1)
    window = (slice(corner[1], corner[1] + size[1]), slice(corner[0], corner[0] + size[0]))
    return polygon_area(visible) / polygon_area(outline), (window, np.array(canvas, dtype=bool))


def box_at_time(box, velocity, scan_time_us, time_us) -> np.ndarray:
    """The box moved with its ground velocity from the scan time to time_us."""
    moved = np.array(box, dtype=np.float64)
    moved[:2] += velocity * ((time_us - scan_time_us) / MICROSECONDS_PER_SECOND)
    return moved


def frame_box(detections, box_index, projection) -> tuple:
    """(nearest camera frame index, the box at that frame's time)."""
    scan_time_us = detections["scan_time_us"][box_index]
    frame_index = projection.nearest_frame(scan_time_us)
    return frame_index, box_at_time(detections["box"][box_index], detections["velocity"][box_index], scan_time_us,
                                    projection.frame_times_us[frame_index])


def hidden_by_lidar(detections, projection, scan_points, config) -> np.ndarray:
    """Per box: do most lidar returns inside its outline lie nearer to the camera than the whole box?

    Args:
        scan_points: scan time (us) -> (N, 3) lidar points of that scan in the local world.
    """
    is_hidden = np.zeros(len(detections["score"]), dtype=bool)
    width, height = projection.image_size
    for scan_time_us in np.unique(detections["scan_time_us"]):
        frame_index = projection.nearest_frame(scan_time_us)
        points = to_camera(scan_points(int(scan_time_us)), projection.world_camera[frame_index])
        points = points[points[:, 2] >= NEAR_PLANE_M]
        pixels = np.floor(project(points, projection.intrinsics)).astype(int)
        in_image = np.all((pixels >= 0) & (pixels < [width, height]), axis=1)
        points, pixels = points[in_image], pixels[in_image]
        for box_index in np.flatnonzero(detections["scan_time_us"] == scan_time_us):
            _, box = frame_box(detections, box_index, projection)
            _, outline = box_outline(box, projection, frame_index)
            if outline is None:
                continue
            (rows, columns), mask = outline
            local = pixels - [columns.start, rows.start]
            inside = np.all((local >= 0) & (local < mask.shape[::-1]), axis=1)
            inside[inside] = mask[local[inside, 1], local[inside, 0]]
            if not inside.any():
                continue
            nearest_box_depth = to_camera(box_corners(box), projection.world_camera[frame_index])[:, 2].min()
            front_share = np.mean(points[inside, 2] < nearest_box_depth)
            is_hidden[box_index] = front_share >= config["min_hidden_lidar_share"]
    return is_hidden


def confirm_with_camera(detections, vehicle_masks, projection, config, is_hidden=None) -> dict:
    """The detections that agree with the vehicle pixels of their camera frame.

    Args:
        vehicle_masks: {frame time (us): (H, W) bool, True = movable-class pixel}, for the frame nearest each scan.
        is_hidden: optional per-box bool (hidden_by_lidar); a hidden box without vehicle pixels is judged by score.
    Returns:
        The detections table with the rejected rows removed.
    """
    scores = detections["score"]
    keep = np.zeros(len(scores), dtype=bool)
    for box_index, score in enumerate(scores):
        if score < config["low_score_threshold"]:
            continue
        frame_index, box = frame_box(detections, box_index, projection)
        in_image_share, outline = box_outline(box, projection, frame_index)
        strong = score >= config["score_threshold"]
        if outline is None or in_image_share < config["min_in_image_share"]:
            keep[box_index] = strong  # the camera cannot judge it
        else:
            window, mask = outline
            vehicle_pixels = np.count_nonzero(vehicle_masks[int(projection.frame_times_us[frame_index])][window] & mask)
            if not vehicle_pixels:
                keep[box_index] = strong and is_hidden is not None and bool(is_hidden[box_index])
            else:
                keep[box_index] = strong or vehicle_pixels / mask.sum() >= config["min_vehicle_pixel_fraction"]

    return {key: values if key in TABLE_KEYS_PER_CLIP else values[keep] for key, values in detections.items()}


def uncovered_blobs(outlines, scan_times_us, vehicle_masks, projection, config) -> list:
    """The vehicle-pixel blobs no outline of their frame touches, in the camera frames nearest the scans.

    Args:
        outlines: {frame index: [(row and column slices, bool mask)]} as box_outline returns them.
    Returns:
        [{frame_time_us, pixel_box [x0, y0, x1, y1], pixel_count}]
    """
    missed = []
    min_blob_pixels = config["min_missed_blob_share"] * projection.image_size[0] * projection.image_size[1]
    for frame_index in sorted({projection.nearest_frame(time_us) for time_us in scan_times_us}):
        frame_time_us = int(projection.frame_times_us[frame_index])
        blob_ids, _ = ndimage.label(vehicle_masks[frame_time_us])
        # shortcut: a car merged in the mask with a boxed one is not reported; split blobs if that hides real misses
        covered = {blob_id for window, mask in outlines.get(frame_index, [])
                   for blob_id in np.unique(blob_ids[window][mask])}
        for blob_id, (rows, columns) in enumerate(ndimage.find_objects(blob_ids), start=1):
            pixel_count = int(np.count_nonzero(blob_ids[rows, columns] == blob_id))
            if blob_id not in covered and pixel_count >= min_blob_pixels:
                missed.append({"frame_time_us": frame_time_us,
                               "pixel_box": [columns.start, rows.start, columns.stop, rows.stop],
                               "pixel_count": pixel_count})
    return missed


def track_box_at(track, time_us) -> np.ndarray:
    """The track's box at a time: centre interpolated (held beyond the ends), heading of the nearest timestamp."""
    seconds = (track.timestamps_us - time_us) / MICROSECONDS_PER_SECOND
    center = [np.interp(0.0, seconds, track.centers[:, axis]) for axis in range(3)]
    return np.array([*center, *track.size, track.yaw[np.abs(seconds).argmin()]])


def missed_by_tracks(tracks, scan_times_us, vehicle_masks, projection, config) -> list:
    """uncovered_blobs where only the final tracks' boxes cover, so a car the tracker dropped is reported."""
    outlines = {}
    for scan_time_us in scan_times_us:
        frame_index = projection.nearest_frame(scan_time_us)
        for track in tracks:
            if scan_time_us in track.timestamps_us:
                box = track_box_at(track, projection.frame_times_us[frame_index])
                _, outline = box_outline(box, projection, frame_index)
                if outline is not None:
                    outlines.setdefault(frame_index, []).append(outline)
    return uncovered_blobs(outlines, scan_times_us, vehicle_masks, projection, config)


def link_detections(detections, config) -> list:
    """Lists of box row indices, one per car: one-to-one assignment scan by scan to the predicted ground positions."""
    times_us, boxes, velocities = detections["scan_time_us"], detections["box"], detections["velocity"]
    max_gap_us = round(config["max_gap_s"] * MICROSECONDS_PER_SECOND)
    window_us = round(config["smoothing_window_s"] * MICROSECONDS_PER_SECOND)
    tracks, open_tracks = [], []
    for scan_time_us in np.unique(times_us):
        rows = np.flatnonzero(times_us == scan_time_us)
        open_tracks = [track for track in open_tracks if scan_time_us - times_us[track[-1]] <= max_gap_us]
        predicted = []
        for track in open_tracks:
            last = track[-1]
            if len(track) == 1:
                velocity = velocities[last]
            else:  # the track's own motion, over up to one smoothing window and at least one step
                reference = next((row for row in track[:-1] if times_us[last] - times_us[row] <= window_us), track[-2])
                velocity = (boxes[last, :2] - boxes[reference, :2]) / (
                    (times_us[last] - times_us[reference]) / MICROSECONDS_PER_SECOND)
            predicted.append(boxes[last, :2] + velocity * ((scan_time_us - times_us[last]) / MICROSECONDS_PER_SECOND))
        linked = set()
        if predicted:
            distance = np.linalg.norm(np.array(predicted)[:, None] - boxes[rows, :2][None], axis=2)
            allowed = distance <= config["link_distance_m"]
            for track_index, column in zip(*linear_sum_assignment(np.where(allowed, distance, UNLINKABLE_COST))):
                if allowed[track_index, column]:
                    open_tracks[track_index].append(rows[column])
                    linked.add(rows[column])
        started = [[row] for row in rows if row not in linked]
        tracks += started
        open_tracks += started
    return tracks


def local_line_fit(times_s, values, half_window_s) -> tuple:
    """(smoothed values, rates) from a straight-line fit around each sample.

    A line (not a mean) keeps the one-sided windows at the two ends from pulling them towards the middle.
    """
    smoothed, rates = np.empty_like(values), np.zeros_like(values)
    for sample_index, time_s in enumerate(times_s):
        near = np.abs(times_s - time_s) <= half_window_s
        design = np.column_stack([np.ones(near.sum()), times_s[near] - time_s])
        smoothed[sample_index], rates[sample_index] = np.linalg.lstsq(design, values[near], rcond=None)[0]
    return smoothed, rates


def parked_heading(yaws, scores) -> float:
    """Mean axis (modulo 180 degrees), pointing the way most of the score does."""
    axis = 0.5 * np.arctan2(np.sum(scores * np.sin(2 * yaws)), np.sum(scores * np.cos(2 * yaws)))
    forward = np.sum(scores * np.sign(np.cos(yaws - axis))) >= 0
    return float(np.angle(np.exp(1j * (axis if forward else axis + np.pi))))


def build_track(detections, rows, config) -> VehicleTrack:
    """One car from its linked rows: gaps filled, parked cars held still, moving cars smoothed."""
    times_us, boxes, scores = detections["scan_time_us"][rows], detections["box"][rows], detections["score"][rows]
    scan_times_us = np.unique(detections["processed_scan_times_us"])
    scan_times_us = scan_times_us[(scan_times_us >= times_us[0]) & (scan_times_us <= times_us[-1])]
    seconds = (scan_times_us - times_us[0]) / MICROSECONDS_PER_SECOND
    detected_seconds = (times_us - times_us[0]) / MICROSECONDS_PER_SECOND
    filled = np.column_stack([np.interp(seconds, detected_seconds, boxes[:, axis]) for axis in range(3)])
    centers, rates = local_line_fit(seconds, filled, config["smoothing_window_s"] / 2)

    displacement = centers[-1] - centers[0]
    if np.linalg.norm(displacement[:2]) < config["min_moving_displacement_m"]:
        centers = np.tile(np.median(boxes[:, :3], axis=0), (len(seconds), 1))
        yaw = np.full(len(seconds), parked_heading(boxes[:, 6], scores))
    else:
        moving = np.linalg.norm(rates[:, :2], axis=1) >= config["min_heading_speed_mps"]
        yaw = np.arctan2(rates[:, 1], rates[:, 0])
        nearest_detection = np.abs(seconds[:, None] - detected_seconds[None]).argmin(axis=1)
        for sample_index in np.flatnonzero(~moving):  # nearly still: the detector's axis, front chosen by the motion
            reference = (yaw[np.flatnonzero(moving)[np.abs(seconds[moving] - seconds[sample_index]).argmin()]]
                         if moving.any() else np.arctan2(displacement[1], displacement[0]))
            detector_yaw = boxes[nearest_detection[sample_index], 6]
            flip = np.pi if np.cos(detector_yaw - reference) < 0 else 0.0
            yaw[sample_index] = np.angle(np.exp(1j * (detector_yaw + flip)))

    class_names = detections["class_name"][rows]
    class_id = max(np.unique(class_names), key=lambda name: scores[class_names == name].sum())
    return VehicleTrack(track_id="", class_id=str(class_id), timestamps_us=scan_times_us.astype(np.int64),
                        centers=centers, size=np.median(boxes[:, 3:6], axis=0), yaw=yaw, num_detections=len(rows))


def build_tracks(detections, config) -> list:
    """[VehicleTrack] from the (camera-confirmed) detections table; `config` is the car_tracks section."""
    tracks = [build_track(detections, np.array(rows), config) for rows in link_detections(detections, config)
              if len(rows) >= config["min_detections"]]
    tracks.sort(key=lambda track: (track.timestamps_us[0], *track.centers[0]))
    for track_index, track in enumerate(tracks):
        track.track_id = f"car_{track_index:03d}"
    return tracks


def save_tracks(tracks, clip_name, path) -> None:
    """Plain JSON; Python prints floats so they read back exactly."""
    records = [{key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in asdict(track).items()}
               for track in tracks]
    Path(path).write_text(json.dumps({"clip": clip_name, "tracks": records}, indent=1))


def load_tracks(path) -> tuple:
    """(clip name, [VehicleTrack]) from save_tracks' file."""
    saved = json.loads(Path(path).read_text())
    tracks = [VehicleTrack(**{**record, "timestamps_us": np.array(record["timestamps_us"], dtype=np.int64),
                              **{key: np.array(record[key], dtype=np.float64) for key in ("centers", "size", "yaw")}})
              for record in saved["tracks"]]
    return saved["clip"], tracks


def read_clip(manifest_path) -> tuple:
    """(CameraView, scan time -> world lidar points, frame time -> RGB image) from the converted NCore clip."""
    import boreas_to_ncore

    loader = boreas_to_ncore.open_ncore(manifest_path)
    camera = loader.get_camera_sensor(boreas_to_ncore.CAMERA_ID)
    lidar = loader.get_lidar_sensor(boreas_to_ncore.LIDAR_ID)
    frame_times_us = camera.frames_timestamps_us[:, 1].astype(np.int64)

    def world_sensor(sensor_id, times_us):
        """(N, 4, 4) float64 T_world_sensor at the times."""
        poses = loader.pose_graph.evaluate_poses(sensor_id, "world", np.asarray(times_us, dtype=np.uint64))
        return np.asarray(poses, dtype=np.float64)

    model = camera.model_parameters
    intrinsics = np.diag([*model.focal_length, 1.0])
    intrinsics[:2, 2] = model.principal_point
    projection = CameraView(intrinsics, frame_times_us, world_sensor(boreas_to_ncore.CAMERA_ID, frame_times_us),
                            tuple(int(side) for side in model.resolution))
    scan_intervals_us = lidar.frames_timestamps_us.astype(np.int64)

    def scan_points(scan_time_us):
        """World points of the stored scan whose middle is nearest the detector's scan time."""
        scan_index = int(np.abs(scan_intervals_us.mean(axis=1) - scan_time_us).argmin())
        start_us, end_us = scan_intervals_us[scan_index]
        if not start_us <= scan_time_us <= end_us:
            raise ValueError(f"no lidar scan of {manifest_path} covers {scan_time_us}")
        points = lidar.get_frame_point_cloud(scan_index, motion_compensation=True, with_start_points=False).xyz_m_end
        pose = world_sensor(boreas_to_ncore.LIDAR_ID, [end_us])[0]
        return points @ pose[:3, :3].T + pose[:3, 3]

    def frame_image(frame_time_us):
        """The camera frame at exactly this frame time."""
        return camera.get_frame_image(int(np.flatnonzero(frame_times_us == frame_time_us)[0])).convert("RGB")

    return projection, scan_points, frame_image


def write_overlay(tracks, missed, projection, frame_image, downscale, output_path) -> None:
    """Video of the camera frames with each track's 3D box and id, and the missed blobs in red."""
    import av

    frame_times_us = projection.frame_times_us
    frames_per_second = Fraction(round(MICROSECONDS_PER_SECOND / np.median(np.diff(frame_times_us))))
    half_frame_us = np.median(np.diff(frame_times_us)) / 2
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(output_path), "w") as container:
        stream = container.add_stream("libx264", rate=frames_per_second)
        # libx264 with yuv420p needs even sides
        stream.width, stream.height = (side // downscale // 2 * 2 for side in projection.image_size)
        stream.pix_fmt = "yuv420p"
        for frame_index, frame_time_us in enumerate(frame_times_us):
            image = frame_image(frame_time_us)
            draw = ImageDraw.Draw(image)
            for blob in missed:
                if blob["frame_time_us"] == frame_time_us:
                    draw.rectangle(blob["pixel_box"], outline=MISSED_COLOUR, width=LINE_WIDTH_PX)
            for track in tracks:
                if not (track.timestamps_us[0] - half_frame_us <= frame_time_us
                        <= track.timestamps_us[-1] + half_frame_us):
                    continue
                segments = projected_edges(track_box_at(track, frame_time_us), projection, frame_index)
                for segment in segments:
                    draw.line([tuple(point) for point in segment], fill=TRACK_COLOUR, width=LINE_WIDTH_PX)
                if segments:
                    anchor = np.concatenate(segments).min(axis=0) - [0, LABEL_FONT_PX]
                    draw.text(tuple(anchor), track.track_id, fill=TRACK_COLOUR, font_size=LABEL_FONT_PX)
            video_frame = av.VideoFrame.from_image(image.resize((stream.width, stream.height)))
            container.mux(stream.encode(video_frame))
        container.mux(stream.encode())


def print_table(tracks, missed, clip_start_us) -> None:
    """One line per track, then the number of missed blobs."""
    print("track    class  first_s  last_s  detections  displacement_m  mean_speed_mps")
    for track in tracks:
        first_s, last_s = (track.timestamps_us[[0, -1]] - clip_start_us) / MICROSECONDS_PER_SECOND
        steps = np.linalg.norm(np.diff(track.centers[:, :2], axis=0), axis=1)
        mean_speed = steps.sum() / (last_s - first_s) if last_s > first_s else 0.0
        print(f"{track.track_id}  {track.class_id}  {first_s:.2f}  {last_s:.2f}  {track.num_detections}  "
              f"{np.linalg.norm(track.centers[-1] - track.centers[0]):.2f}  {mean_speed:.2f}")
    print(f"tracks: {len(tracks)}; missed vehicle blobs: {len(missed)} "
          f"in {len({blob['frame_time_us'] for blob in missed})} frames")


def main(argv=None, caller=None) -> None:  # None: a command line, never allowed a test drive
    """CLI: confirm one clip's detections with the camera, build the tracks, write tracks.json."""
    import boreas_to_ncore
    import detect_vehicles

    parser = argparse.ArgumentParser(description="Vehicle tracks from detections, checked against camera labels")
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--ncore-manifest", type=Path, required=True, help="the clip converted with its vehicles")
    parser.add_argument("--labels-dir", type=Path, required=True, help="NuRec tools' label files of that conversion")
    parser.add_argument("--output", type=Path, required=True, help="tracks.json")
    parser.add_argument("--overlay", type=Path, help="also write this mp4 for a person to check")
    parser.add_argument("--config", type=Path, default=Path("configs/closed_loop.yaml"))
    parser.add_argument("--splits-config", type=Path, default=Path("configs/splits.yaml"))
    args = parser.parse_args(argv)

    config = yaml.safe_load(args.config.read_text())
    with np.load(args.detections) as saved:
        detections = dict(saved)
    clip_name = str(detections["clip"])
    recording = clip_name.split("_")[0]  # a converted clip is named <recording>_<start_us>
    detect_vehicles.check_recording_allowed(recording, yaml.safe_load(args.splits_config.read_text()), caller)
    if args.ncore_manifest.stem != clip_name:
        raise SystemExit(f"detections are of {clip_name}, the manifest is {args.ncore_manifest.name}")

    projection, scan_points, frame_image = read_clip(args.ncore_manifest)
    camera_movable, _ = boreas_to_ncore.load_label_masks(args.labels_dir, clip_name,
                                                         config["vehicle_removal"]["movable_classes"])
    frame_shape = projection.image_size[::-1]
    mask_times_us = {int(projection.frame_times_us[projection.nearest_frame(time_us)])
                     for time_us in detections["processed_scan_times_us"]}
    vehicle_masks = {time_us: boreas_to_ncore.check_label_shape(camera_movable(time_us), frame_shape,
                                                               boreas_to_ncore.CAMERA_ID, time_us)
                     for time_us in mask_times_us}
    is_hidden = hidden_by_lidar(detections, projection, scan_points, config["car_detection"])
    kept = confirm_with_camera(detections, vehicle_masks, projection, config["car_detection"], is_hidden)
    print(f"boxes: {len(detections['score'])} detected, {len(kept['score'])} kept")
    tracks = build_tracks(kept, config["car_tracks"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_tracks(tracks, clip_name, args.output)
    missed = missed_by_tracks(tracks, detections["processed_scan_times_us"], vehicle_masks, projection,
                              config["car_detection"])
    print_table(tracks, missed, detections["processed_scan_times_us"].min())
    if args.overlay:
        write_overlay(tracks, missed, projection, frame_image, boreas_to_ncore.OVERLAY_DOWNSCALE, args.overlay)


if __name__ == "__main__":
    main()
