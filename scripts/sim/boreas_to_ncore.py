"""Boreas -> NCore converter for closed-loop scenes.

One clip of one recording (front camera + lidar + poses) becomes an NCore v4 dataset that NuRec reconstructs.

Frames: the NCore rig is data prep's calibrated ego frame (x forward, y left, z up) moved down onto the road
(AlpaSim's rig origin is on the ground; no rear-axle shift, Boreas gives no rear-axle point). World = ENU minus the
rig position at the clip start, subtracted in float64; the local poses and sensor extrinsics are stored float32,
and world_global holds the offset in float64.

The nvidia-ncore imports are deferred: the package exists in venv_ncore only (never `pip install ncore`).

    python scripts/sim/boreas_to_ncore.py --recording R --start-us T --boreas-root D --output-dir O \
        [--config C] [--segments-json S] [--overlay-dir P] [--vehicles remove|tracks --labels-dir L [--tracks F]]

`--vehicles remove` builds a static scene: movable pixels are marked unused and movable or unlabelled lidar points
dropped, from the label files NuRec's tools wrote beside an earlier conversion of the same clip (venv_ncore only).
`--vehicles tracks` writes the tracked cars (vehicle_tracks.py) as moving boxes and removes only what no box covers.
"""

import argparse
import dataclasses
import io
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw
from scipy import ndimage

from boreas_cosmos_diffusion.data_prep import (SEQUENCE_PREFIX, TEST_DRIVE_ROLE, VAL_SET_BY_DRIVE_ROLE,
                                               read_segment_buffer_m, resolve_recording_segments,
                                               segment_labels_for_track)
from boreas_cosmos_diffusion.segments import LABEL_HELDOUT, LABEL_TRAIN, build_reference
from vehicle_tracks import CameraView, box_outline, load_tracks, track_box_at

# scripts/sim/closed_loop_eval.py, the only caller that may reconstruct test drives
CLOSED_LOOP_EVAL_CALLER = "closed_loop_eval"
CONVERTER_CALLER = "boreas_to_ncore"  # every command line: never allowed to read a test drive

# The names NuRec's dataset/ncore.yaml and AlpaSim expect, so no id override is needed (the lidar is a Velodyne).
CAMERA_ID = "camera_front_wide_120fov"
LIDAR_ID = "lidar_gt_top_p128_v4p5"
EGO_MASK_NAME = "ego"  # the only camera mask NuRec reads
# per-frame bool (H, W), True = use the pixel; NuRec's EGO_FRAMEMASKS mode reads this key and dilates by itself
VALID_PIXEL_MASK_KEY = "without_vehicles"

MICROSECONDS_PER_SECOND = 1_000_000
# AlpaSim refuses a camera frame whose end is not after its start; the image time is the end
FRAME_START_LEAD_US = 1
POSE_MARGIN_US = 200_000  # poses kept around the clip: longer than a half lidar scan (0.052 s) plus one pose period
PIXEL_CENTRE_OFFSET = 0.5  # NCore's image origin is the top-left corner of pixel 0; P_camera's is taken as its centre
MAX_RAW_INTENSITY = 255.0  # Boreas lidar intensity is 0..255, NCore wants 0..1
MASKED_VALUE = 255  # nonzero mask pixels are ignored by NuRec
# sizes of the OpenCV distortion vectors in ncore/impl/data/types.py (k1..k6, p1 p2, s1..s4)
RADIAL_COEFFS, TANGENTIAL_COEFFS, THIN_PRISM_COEFFS = 6, 2, 4

OVERLAY_COUNT = 3
OVERLAY_DEPTH_RANGE_M = (3.0, 60.0)  # colour scale ends (log), near to far
OVERLAY_DOT_RADIUS_PX = 2
OVERLAY_DOWNSCALE = 2


def check_clip_role(recording, segment, splits_config, caller) -> None:
    """Allow val clips on the train segment for anyone, and test clips only for the closed-loop eval.

    Raises:
        ValueError: any other (recording, segment) pair for this caller.
    """
    roles = [role for role, recording_id, segment_names
             in resolve_recording_segments(splits_config["drives"], splits_config.get("segments", {}))
             if recording_id == recording and segment in segment_names]
    role = roles[0] if roles else None  # resolve_recording_segments guarantees at most one
    if role in VAL_SET_BY_DRIVE_ROLE and segment == LABEL_TRAIN:
        return
    if role == TEST_DRIVE_ROLE and caller == CLOSED_LOOP_EVAL_CALLER:
        return
    raise ValueError(f"caller {caller!r} may not reconstruct {recording} {segment} (role: {role})")


def allowed_segments(recording, splits_config, caller) -> list:
    """The segments of this recording that the caller may reconstruct (empty for a training or excluded drive)."""
    allowed = []
    for segment in (LABEL_TRAIN, LABEL_HELDOUT):
        try:
            check_clip_role(recording, segment, splits_config, caller)
        except ValueError:
            continue
        allowed.append(segment)
    return allowed


def require_drive(recording, splits_config, caller) -> None:
    """ValueError when the caller may reconstruct no segment of this drive; needs no file, so it runs first."""
    if not allowed_segments(recording, splits_config, caller):
        raise ValueError(f"caller {caller!r} may not reconstruct any segment of {recording}")


def check_clip(recording, track, start_us, end_us, splits_config, segments_config, segments_json: Path, caller):
    """Indices of the pose frames in [start_us, end_us), after the role check on their one segment (poses only)."""
    in_clip = np.flatnonzero((track.timestamps_us >= start_us) & (track.timestamps_us < end_us))
    if not len(in_clip):
        raise ValueError(f"no camera pose of {recording} in [{start_us}, {end_us})")
    # The segment of every clip frame, labelled exactly as data prep labels training frames.
    buffer_m = read_segment_buffer_m(segments_json, segments_config["heldout_segment_arc_m"])
    saved = json.loads(segments_json.read_text())
    reference = build_reference(np.array(saved["reference_xy_local_m"]) + np.array(saved["origin_enu_m"]),
                                segments_config["reference_heading_lookahead_m"])
    labels = set(segment_labels_for_track(track, reference, {**segments_config, "segment_buffer_m": buffer_m})[in_clip])
    if len(labels) != 1:
        raise ValueError(f"the clip must lie inside one segment, it covers {sorted(labels)}")
    check_clip_role(recording, labels.pop(), splits_config, caller)
    return in_clip


def project_lidar_to_image(points_lidar, T_camera_lidar, P_camera, image_size) -> tuple:
    """(pixels (M, 2), point_indices (M,)) of the lidar points in front of the camera and inside (width, height)."""
    points = np.asarray(points_lidar, dtype=np.float64)[:, :3]
    homogeneous = np.column_stack([points, np.ones(len(points))])
    in_camera = homogeneous @ np.asarray(T_camera_lidar, dtype=np.float64).T
    front = np.flatnonzero(in_camera[:, 2] > 0)  # test depth before dividing by it
    projected = in_camera[front] @ np.asarray(P_camera, dtype=np.float64)[:3, :in_camera.shape[1]].T
    pixels = projected[:, :2] / projected[:, 2:3]
    inside = np.all((pixels >= 0) & (pixels < np.asarray(image_size)), axis=1)
    return pixels[inside], front[inside]


def lidar_keep_mask(points_rig, range_m, intensity, ncore_config) -> np.ndarray:
    """True for the lidar points to keep: not the own car, and not a near, faint, airborne return (falling snow).

    Args:
        points_rig: (N, 3) points in the rig frame (z = height above the road).
        range_m: (N,) distance from the lidar.
        intensity: (N,) raw intensity 0..255.
        ncore_config: the `ncore` section of configs/closed_loop.yaml.
    """
    own_car = ((np.abs(points_rig[:, 0]) <= ncore_config["ego_box_half_length_m"])
               & (np.abs(points_rig[:, 1]) <= ncore_config["ego_box_half_width_m"]))
    clutter = ((range_m <= ncore_config["clutter_max_range_m"])
               & (intensity <= ncore_config["clutter_max_intensity"])
               & (points_rig[:, 2] > ncore_config["clutter_min_height_above_road_m"]))
    return ~(own_car | clutter)


def vehicle_mask(label_image, class_names, vehicle_names) -> np.ndarray:
    """True where the class index in label_image (pixels or lidar points) is one of vehicle_names."""
    unknown = sorted(set(vehicle_names) - set(class_names))
    if unknown:
        raise ValueError(f"movable classes {unknown} are not label classes {list(class_names)}")
    return np.isin(label_image, [list(class_names).index(name) for name in vehicle_names])


def grow_mask(mask, iterations) -> np.ndarray:
    """The bool mask grown by `iterations` pixels (cross-shaped neighbourhood); 0 leaves it as it is."""
    # scipy reads iterations=0 as "repeat until nothing changes"
    return ndimage.binary_dilation(mask, iterations=iterations) if iterations else mask


def check_label_shape(mask, expected_shape, sensor, timestamp_us) -> np.ndarray:
    """The mask, or ValueError when it does not have one value per pixel or point of its frame."""
    if mask.shape != expected_shape:
        raise ValueError(f"{sensor} labels at {timestamp_us}: shape {mask.shape}, the data has {expected_shape}")
    return mask


def covers_times(track, times_us, half_period_us) -> np.ndarray:
    """True where a time lies between the track's first and last sample, plus half a scan period on each side."""
    return ((times_us >= track.timestamps_us[0] - half_period_us)
            & (times_us <= track.timestamps_us[-1] + half_period_us))


def tracked_pixels(tracks, time_us, half_period_us, padding_m, view, frame_index) -> np.ndarray:
    """(H, W) bool: the pixels inside the outline of a padded box of a track that covers the frame time."""
    covered = np.zeros(view.image_size[::-1], dtype=bool)
    for track in tracks:
        if not covers_times(track, time_us, half_period_us):
            continue
        box = track_box_at(track, time_us)
        box[3:6] += padding_m  # added to the full size, as NuRec pads
        _, outline = box_outline(box, view, frame_index)
        if outline is not None:
            window, mask = outline
            covered[window] |= mask
    return covered


def tracked_points(points_world, times_us, tracks, half_period_us, padding_m) -> np.ndarray:
    """(N,) bool: the points inside a padded track box, each box taken at the point's own time."""
    inside = np.zeros(len(times_us), dtype=bool)
    for track in tracks:
        covered = np.flatnonzero(covers_times(track, times_us, half_period_us))
        if not len(covered):
            continue
        times = times_us[covered]
        # track_box_at for many times at once: centre interpolated, heading of the nearest sample
        centers = np.column_stack([np.interp(times, track.timestamps_us, track.centers[:, axis]) for axis in range(3)])
        midpoints_us = (track.timestamps_us[1:] + track.timestamps_us[:-1]) / 2
        yaw = track.yaw[np.searchsorted(midpoints_us, times)]
        offset = points_world[covered] - centers
        along = offset[:, 0] * np.cos(yaw) + offset[:, 1] * np.sin(yaw)
        across = offset[:, 1] * np.cos(yaw) - offset[:, 0] * np.sin(yaw)
        local = np.abs(np.column_stack([along, across, offset[:, 2]]))
        inside[covered] |= np.all(local <= (track.size + padding_m) / 2, axis=1)
    return inside


def tracks_in_interval(tracks, start_us, end_us) -> list:
    """The tracks cut to their samples inside [start_us, end_us]; tracks with none are left out."""
    kept = []
    for track in tracks:
        inside = (track.timestamps_us >= start_us) & (track.timestamps_us <= end_us)
        if inside.any():
            kept.append(dataclasses.replace(track, timestamps_us=track.timestamps_us[inside],
                                            centers=track.centers[inside], yaw=track.yaw[inside]))
    return kept


def cuboid_observations(tracks, class_names) -> list:
    """One NCore cuboid per track sample, in the local world frame ("world"; "world_global" is offset from it)."""
    from ncore.impl.data.types import BBox3, CuboidTrackObservation, LabelSource

    unknown = sorted({track.class_id for track in tracks} - set(class_names))
    if unknown:
        raise ValueError(f"car_tracks.ncore_class_names has no NuRec name for the classes {unknown}")
    return [CuboidTrackObservation(
        track_id=track.track_id, class_id=class_names[track.class_id], timestamp_us=int(timestamp_us),
        reference_frame_id="world", reference_frame_timestamp_us=int(timestamp_us),
        bbox3=BBox3(centroid=tuple(center.tolist()), dim=tuple(track.size.tolist()), rot=(0.0, 0.0, float(yaw))),
        source=LabelSource.EXTERNAL)
        for track in tracks for timestamp_us, center, yaw in zip(track.timestamps_us, track.centers, track.yaw)]


def load_label_masks(labels_dir: Path, clip_name, vehicle_names) -> tuple:
    """(camera_movable, lidar_removed) for ClipData, read lazily from NuRec tools' label stores (venv_ncore only)."""
    import zarr
    from ncore.impl.data.stores import IndexedTarStore

    def sensor_labels(file_suffix, group_name, sensor_id):
        """The sensor's label group and a reader of one decoded label array by frame or scan end time."""
        store = IndexedTarStore(Path(labels_dir) / f"{clip_name}.aux.{file_suffix}.zarr.itar", mode="r")
        group = zarr.open(store=store, mode="r")["aux"][group_name][sensor_id]

        def read(timestamp_us):
            """The decoded label array of one camera frame or lidar scan."""
            if str(timestamp_us) not in group:
                raise ValueError(f"no {sensor_id} label at {timestamp_us} in {labels_dir}")
            array = group[str(timestamp_us)]
            return np.array(Image.open(io.BytesIO(array[()]), formats=[array.attrs["format"]]))

        return group.attrs, read

    camera_attrs, camera_labels = sensor_labels("sseg", "semantic_segmentation", CAMERA_ID)
    lidar_attrs, lidar_labels = sensor_labels("lidar-sseg", "lidar_semantic_segmentation", LIDAR_ID)

    def camera_movable(timestamp_us):
        """Image mask of the pixels labelled as something that can move."""
        return vehicle_mask(camera_labels(timestamp_us), camera_attrs["stuff_classes"], vehicle_names)

    def lidar_removed(timestamp_us):
        """Per-point mask of the scan returns to leave out of the scene."""
        labels = lidar_labels(timestamp_us).reshape(-1)
        # unlabelled points lie outside the front view, where a car could not be recognised
        return (vehicle_mask(labels, lidar_attrs["stuff_classes"], vehicle_names)
                | (labels == lidar_attrs["ignore_label"]))

    return camera_movable, lidar_removed


@dataclass
class ClipData:
    """Everything write_ncore stores, already in NCore's frames."""

    name: str
    pose_timestamps_us: np.ndarray  # (P,) int64, ascending
    world_rig: np.ndarray           # (P, 4, 4) float64 T_world_rig, local world
    world_origin: np.ndarray        # (3,) float64, ENU position of the local world origin
    rig_camera: np.ndarray          # (4, 4) T_rig_camera
    rig_lidar: np.ndarray           # (4, 4) T_rig_lidar
    projection: np.ndarray          # Boreas P_camera (rectified pinhole, no distortion)
    camera_frames: list             # [(timestamp_us, PNG path)]
    lidar_scans: Iterable           # (point_times_us (N,), xyz in the lidar frame (N, 3), raw intensity (N,))
    hood_mask: Image.Image          # "L" image, nonzero = own car
    camera_movable: Callable = None  # frame end us -> (H, W) bool, True = exclude the pixel
    lidar_removed: Callable = None   # scan end us -> (N,) bool, True = drop the point
    camera_mask_growth_px: int = 0   # grows camera_movable only (car shadows are not labelled)
    tracks: list = None              # [VehicleTrack] in the local world; their boxes are exempt from both masks
    track_class_names: dict = dataclasses.field(default_factory=dict)  # track class -> NuRec label name
    track_pixel_padding_m: list = None  # added to the box's length, width, height for the image mask
    track_point_padding_m: list = None  # the same for the lidar


def write_ncore(clip: ClipData, output_dir: Path) -> Path:
    """Write the clip as an NCore v4 dataset; returns the sequence manifest JSON NuRec reads."""
    from ncore.impl.common.transformations import HalfClosedInterval, PoseInterpolator
    from ncore.impl.data.types import OpenCVPinholeCameraModelParameters, ShutterType
    from ncore.impl.data.v4.components import (CameraSensorComponent, CuboidsComponent, IntrinsicsComponent,
                                               LidarSensorComponent, MasksComponent, PosesComponent,
                                               SequenceComponentGroupsReader, SequenceComponentGroupsWriter)
    from ncore.impl.data.v4.types import ComponentGroupAssignments

    tracks = tracks_in_interval(clip.tracks or [], clip.pose_timestamps_us[0], clip.pose_timestamps_us[-1])
    observations = cuboid_observations(tracks, clip.track_class_names)  # before anything is written
    # half the period of the scans the detector processed, from the tracks' own sample times
    steps_us = np.concatenate([np.diff(track.timestamps_us) for track in tracks] or [[]])
    half_period_us = np.median(steps_us) / 2 if len(steps_us) else 0.0
    rig_poses = PoseInterpolator(clip.world_rig, clip.pose_timestamps_us)

    output_dir.mkdir(parents=True, exist_ok=True)
    groups = ComponentGroupAssignments.create(camera_ids=[CAMERA_ID], lidar_ids=[LIDAR_ID], radar_ids=[],
                                              point_clouds_ids=[], camera_labels_ids=[], profile="separate-sensors")
    pose_timestamps = clip.pose_timestamps_us.astype(np.uint64)
    store = SequenceComponentGroupsWriter(
        output_dir_path=output_dir, store_base_name=clip.name, sequence_id=clip.name,
        sequence_timestamp_interval_us=HalfClosedInterval.from_start_end(int(pose_timestamps[0]),
                                                                         int(pose_timestamps[-1])),
        store_type="itar", generic_meta_data={})

    poses = store.register_component_writer(PosesComponent.Writer, component_instance_name="default",
                                            group_name=groups.poses_component_group, generic_meta_data={})
    # float32 like NCore's KITTI converter: NuRec multiplies float32 points by these (the world is local, so it is small)
    poses.store_dynamic_pose(source_frame_id="rig", target_frame_id="world", poses=clip.world_rig.astype(np.float32),
                             timestamps_us=pose_timestamps)
    world_global = np.eye(4)
    world_global[:3, 3] = clip.world_origin
    poses.store_static_pose(source_frame_id="world", target_frame_id="world_global", pose=world_global)
    for sensor_id, rig_sensor in ((CAMERA_ID, clip.rig_camera), (LIDAR_ID, clip.rig_lidar)):
        poses.store_static_pose(source_frame_id=sensor_id, target_frame_id="rig", pose=rig_sensor.astype(np.float32))

    width, height = clip.hood_mask.size
    intrinsics = store.register_component_writer(IntrinsicsComponent.Writer, component_instance_name="default",
                                                 group_name=groups.intrinsics_component_group, generic_meta_data={})
    intrinsics.store_camera_intrinsics(camera_id=CAMERA_ID, camera_model_parameters=OpenCVPinholeCameraModelParameters(
        resolution=np.array([width, height], dtype=np.uint64), shutter_type=ShutterType.GLOBAL,
        external_distortion_parameters=None,
        principal_point=(clip.projection[:2, 2] + PIXEL_CENTRE_OFFSET).astype(np.float32),
        focal_length=np.array([clip.projection[0, 0], clip.projection[1, 1]], dtype=np.float32),
        # frames are rectified: zero distortion. NuRec takes OpenCV pinhole, not NCore's ideal pinhole
        radial_coeffs=np.zeros(RADIAL_COEFFS, dtype=np.float32),
        tangential_coeffs=np.zeros(TANGENTIAL_COEFFS, dtype=np.float32),
        thin_prism_coeffs=np.zeros(THIN_PRISM_COEFFS, dtype=np.float32)))
    masks = store.register_component_writer(MasksComponent.Writer, component_instance_name="default",
                                            group_name=groups.masks_component_group, generic_meta_data={})
    masks.store_camera_masks(camera_id=CAMERA_ID, mask_images={EGO_MASK_NAME: clip.hood_mask})

    camera = store.register_component_writer(CameraSensorComponent.Writer, component_instance_name=CAMERA_ID,
                                             group_name=groups.camera_component_groups.get(CAMERA_ID),
                                             generic_meta_data={})
    if tracks:
        frame_times_us = np.array([timestamp_us for timestamp_us, _ in clip.camera_frames], dtype=np.int64)
        intrinsics_matrix = np.diag([clip.projection[0, 0], clip.projection[1, 1], 1.0])
        intrinsics_matrix[:2, 2] = clip.projection[:2, 2] + PIXEL_CENTRE_OFFSET
        view = CameraView(intrinsics_matrix, frame_times_us,
                          rig_poses.interpolate_to_timestamps(frame_times_us, dtype=np.float64) @ clip.rig_camera,
                          (width, height))
    for frame_index, (timestamp_us, image_path) in enumerate(clip.camera_frames):
        generic_data = {}
        if clip.camera_movable is not None:
            movable = check_label_shape(clip.camera_movable(timestamp_us), (height, width), CAMERA_ID, timestamp_us)
            covered = (tracked_pixels(tracks, timestamp_us, half_period_us, clip.track_pixel_padding_m, view,
                                      frame_index) if tracks else np.zeros_like(movable))
            # the growth never enters a tracked car
            unused = grow_mask(movable & ~covered, clip.camera_mask_growth_px) & ~covered
            generic_data[VALID_PIXEL_MASK_KEY] = ~unused
        camera.store_frame(image_binary_data=Path(image_path).read_bytes(), image_format="png",
                           frame_timestamps_us=np.array([timestamp_us - FRAME_START_LEAD_US, timestamp_us], dtype=np.uint64),
                           generic_data=generic_data, generic_meta_data={})

    lidar = store.register_component_writer(LidarSensorComponent.Writer, component_instance_name=LIDAR_ID,
                                            group_name=groups.lidar_component_groups.get(LIDAR_ID),
                                            generic_meta_data={})
    for point_times_us, xyz, intensity in clip.lidar_scans:
        # taken before any point is dropped: the scan keeps its time, which is also its label key
        scan_interval_us = np.array([point_times_us.min(), point_times_us.max()], dtype=np.uint64)
        if clip.lidar_removed is not None:
            scan_end_us = int(scan_interval_us[1])
            keep = ~check_label_shape(clip.lidar_removed(scan_end_us), (len(xyz),), LIDAR_ID, scan_end_us)
            if tracks:  # a removed point inside a tracked car's box stays
                dropped = np.flatnonzero(~keep)
                # each point is in the lidar frame at its own time
                world_lidar = (rig_poses.interpolate_to_timestamps(point_times_us[dropped], dtype=np.float64)
                               @ clip.rig_lidar)
                points_world = np.einsum("nij,nj->ni", world_lidar[:, :3, :3], xyz[dropped]) + world_lidar[:, :3, 3]
                keep[dropped] = tracked_points(points_world, point_times_us[dropped], tracks, half_period_us,
                                               clip.track_point_padding_m)
            point_times_us, xyz, intensity = point_times_us[keep], xyz[keep], intensity[keep]
        distance = np.linalg.norm(xyz, axis=1)
        # Raw points: each direction is in the lidar frame at its own time; NCore does the motion compensation.
        lidar.store_frame(
            direction=(xyz / distance[:, None]).astype(np.float32), timestamp_us=point_times_us.astype(np.uint64),
            model_element=None, distance_m=distance[None].astype(np.float32),
            intensity=(intensity[None] / MAX_RAW_INTENSITY).astype(np.float32),
            frame_timestamps_us=scan_interval_us,
            generic_data={}, generic_meta_data={})

    # NCore's loader (and NuRec's) requires the component to exist, also without tracks.
    store.register_component_writer(CuboidsComponent.Writer, component_instance_name="default",
                                    group_name=groups.cuboid_track_observations_component_group,
                                    generic_meta_data={}).store_observations(observations)

    reader = SequenceComponentGroupsReader(store.finalize())
    manifest_path = output_dir / f"{clip.name}.json"
    manifest_path.write_text(json.dumps(reader.get_sequence_meta().to_dict(), indent=2))
    return manifest_path


def open_ncore(manifest_path: Path):
    """NCore's own sequence loader for a written dataset (the manifest lists its stores)."""
    from ncore.impl.data.v4.compat import SequenceLoaderV4
    from ncore.impl.data.v4.components import SequenceComponentGroupsReader

    return SequenceLoaderV4(SequenceComponentGroupsReader([Path(manifest_path)]))


def render_overlays(manifest_path: Path, overlay_dir: Path, camera_timestamps_us=None) -> list:
    """Draw lidar on camera frames, both read back from the written dataset; returns the PNG paths.

    The scan ending nearest each camera time is motion-compensated by NCore to its end time, then moved into the
    camera frame at the camera time, so static structure must line up if poses, times and calibration are right.
    """
    import matplotlib

    loader = open_ncore(manifest_path)
    camera, lidar = loader.get_camera_sensor(CAMERA_ID), loader.get_lidar_sensor(LIDAR_ID)
    camera_times = camera.frames_timestamps_us[:, 1].astype(np.int64)
    lidar_times = lidar.frames_timestamps_us[:, 1].astype(np.int64)
    if not camera_timestamps_us:
        # evenly spaced inside the clip, away from both ends
        camera_timestamps_us = camera_times[(np.arange(1, OVERLAY_COUNT + 1) * len(camera_times)) // (OVERLAY_COUNT + 1)]
    model = camera.model_parameters
    projection = np.eye(4)
    projection[[0, 1], [0, 1]] = model.focal_length
    projection[:2, 2] = model.principal_point  # NCore pixel coordinates, the ones PIL draws in

    def world_sensor(sensor_id, timestamp_us):
        """T_world_sensor at one time, from the stored rig poses."""
        return loader.pose_graph.evaluate_poses(sensor_id, "world", np.array([timestamp_us], dtype=np.uint64))[0]

    overlay_dir.mkdir(parents=True, exist_ok=True)
    colour_map = matplotlib.colormaps["turbo"]
    log_near, log_far = np.log(OVERLAY_DEPTH_RANGE_M)
    written = []
    for wanted_us in camera_timestamps_us:
        camera_index = int(np.abs(camera_times - wanted_us).argmin())
        lidar_index = int(np.abs(lidar_times - camera_times[camera_index]).argmin())
        points = lidar.get_frame_point_cloud(lidar_index, motion_compensation=True, with_start_points=False).xyz_m_end
        camera_from_lidar = (np.linalg.inv(world_sensor(CAMERA_ID, camera_times[camera_index]))
                             @ world_sensor(LIDAR_ID, lidar_times[lidar_index]))
        image = camera.get_frame_image(camera_index).convert("RGB")
        pixels, point_indices = project_lidar_to_image(points, camera_from_lidar, projection, image.size)
        depth = np.linalg.norm(points[point_indices], axis=1)
        colours = colour_map(np.clip((np.log(depth) - log_near) / (log_far - log_near), 0, 1), bytes=True)
        draw = ImageDraw.Draw(image)
        for (column, row), colour in zip(pixels, colours):
            draw.ellipse([column - OVERLAY_DOT_RADIUS_PX, row - OVERLAY_DOT_RADIUS_PX,
                          column + OVERLAY_DOT_RADIUS_PX, row + OVERLAY_DOT_RADIUS_PX], fill=tuple(colour[:3]))
        output_path = overlay_dir / f"{Path(manifest_path).stem}_{camera_times[camera_index]}.png"
        image.reduce(OVERLAY_DOWNSCALE).save(output_path)
        written.append(output_path)
    return written


def check_sensor_coverage(sensor, timestamps_us, start_us, end_us, max_gap_s) -> None:
    """Raise ValueError when a stretch of [start_us, end_us] longer than max_gap_s has no sample of the sensor."""
    edges_us = np.concatenate([[start_us], np.sort(timestamps_us), [end_us]])
    longest_gap_s = np.diff(edges_us).max() / MICROSECONDS_PER_SECOND
    if longest_gap_s > max_gap_s:
        raise ValueError(f"incomplete {sensor} data: longest gap {longest_gap_s:.3f} s, allowed {max_gap_s} s")


def rig_transforms(boreas_root, sequence_id, data_prep_config):
    """(camera_ego, rig_ego, rig_camera, rig_lidar, calib) of one drive; the rig origin is on the road."""
    from boreas_cosmos_diffusion import boreas_io  # deferred: keeps the pure functions pyboreas-free
    from boreas_cosmos_diffusion.visual_check import aligned_camera_to_ego

    preprocess = data_prep_config["preprocess"]
    camera_ego, _ = aligned_camera_to_ego(boreas_root, sequence_id, data_prep_config["visual_check"],
                                          preprocess["num_future_waypoints"], preprocess["trajectory_step_s"],
                                          preprocess["target_hz"])
    rig_ego = np.eye(4)
    rig_ego[2, 3] = data_prep_config["visual_check"]["ego_origin_height_above_road_m"]
    calib = boreas_io.Calib(str(boreas_root / sequence_id / "calib"))
    rig_camera = rig_ego @ np.linalg.inv(camera_ego)
    return camera_ego, rig_ego, rig_camera, rig_camera @ calib.T_camera_lidar, calib


def load_clip(recording, start_us, boreas_root: Path, ncore_config, splits_config, segments_config, segments_json: Path,
              data_prep_config, caller=CONVERTER_CALLER) -> ClipData:
    """Read one clip from the raw root. The role check runs on the poses, before any image or lidar file is read."""
    from boreas_cosmos_diffusion import boreas_io  # deferred: keeps the pure functions pyboreas-free

    sequence_id = SEQUENCE_PREFIX + recording
    end_us = start_us + int(ncore_config["clip_duration_s"] * MICROSECONDS_PER_SECOND)
    track = boreas_io.load_camera_track(boreas_root, sequence_id)
    in_clip = check_clip(recording, track, start_us, end_us, splits_config, segments_config, segments_json, caller)

    # Before anything is written. Camera paths come from the pose CSV, so keep only the PNGs on disk.
    camera_frames = [(timestamp_us, path) for timestamp_us, path
                     in boreas_io.camera_image_paths(boreas_root, sequence_id, start_us, end_us) if path.is_file()]
    for sensor, timestamps_us in (
            ("camera", [timestamp_us for timestamp_us, _ in camera_frames]),
            ("lidar", boreas_io.lidar_scan_timestamps_us(boreas_root, sequence_id, start_us, end_us))):
        check_sensor_coverage(sensor, timestamps_us, start_us, end_us, ncore_config["max_sensor_gap_s"])

    camera_ego, rig_ego, rig_camera, rig_lidar, calib = rig_transforms(boreas_root, sequence_id, data_prep_config)

    in_poses = np.flatnonzero((track.timestamps_us >= start_us - POSE_MARGIN_US)
                              & (track.timestamps_us < end_us + POSE_MARGIN_US))
    enu_rig = track.poses_enu[in_poses] @ camera_ego @ np.linalg.inv(rig_ego)
    world_origin = enu_rig[in_poses.searchsorted(in_clip[0]), :3, 3].copy()
    world_rig = enu_rig.copy()
    world_rig[:, :3, 3] -= world_origin  # float64 subtraction: only the small local result is stored

    with Image.open(camera_frames[0][1]) as first_image:
        hood_mask = Image.new("L", first_image.size, 0)
    ImageDraw.Draw(hood_mask).polygon([tuple(vertex) for vertex in ncore_config["hood_mask_polygon"]],
                                      fill=MASKED_VALUE)

    def filtered_scans():
        """Each scan of the clip without the own car and the snow clutter."""
        for points in boreas_io.iter_lidar_scans(boreas_root, sequence_id, start_us, end_us):
            xyz, intensity = points[:, :3], points[:, 3]
            distance = np.linalg.norm(xyz, axis=1)
            keep = (distance > 0) & lidar_keep_mask(xyz @ rig_lidar[:3, :3].T + rig_lidar[:3, 3], distance, intensity,
                                                    ncore_config)
            print(f"scan {int(points[:, 5].mean() * MICROSECONDS_PER_SECOND)}: kept {keep.sum()} of {len(keep)}")
            yield (np.rint(points[keep, 5] * MICROSECONDS_PER_SECOND).astype(np.int64), xyz[keep], intensity[keep])

    return ClipData(name=f"{recording}_{start_us}", pose_timestamps_us=track.timestamps_us[in_poses],
                    world_rig=world_rig, world_origin=world_origin, rig_camera=rig_camera, rig_lidar=rig_lidar,
                    projection=calib.P0, camera_frames=camera_frames, lidar_scans=filtered_scans(),
                    hood_mask=hood_mask)


def main(argv=None, caller=CONVERTER_CALLER) -> None:
    """CLI: convert one val clip to NCore, optionally with lidar-on-camera overlays."""
    parser = argparse.ArgumentParser(description="Convert one Boreas clip to an NCore v4 dataset")
    parser.add_argument("--recording", required=True)
    parser.add_argument("--start-us", type=int, required=True)
    parser.add_argument("--boreas-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/closed_loop.yaml"))
    parser.add_argument("--segments-json", type=Path, default=Path("data/processed/segments.json"))
    parser.add_argument("--segments-config", type=Path, default=Path("configs/segments.yaml"))
    parser.add_argument("--splits-config", type=Path, default=Path("configs/splits.yaml"))
    parser.add_argument("--data-prep-config", type=Path, default=Path("configs/data_prep.yaml"))
    parser.add_argument("--overlay-dir", type=Path, help="also draw lidar on camera frames into this folder")
    parser.add_argument("--overlay-timestamps-us", type=int, nargs="*", help="camera frames to draw (nearest)")
    parser.add_argument("--vehicles", choices=("keep", "remove", "tracks"), default="keep",
                        help="remove: leave everything that can move out of the scene; "
                             "tracks: keep the tracked cars as moving boxes, remove the rest")
    parser.add_argument("--tracks", type=Path, help="vehicle_tracks.py's JSON of this clip")
    parser.add_argument("--labels-dir", type=Path, help="the label files of an earlier conversion of this clip")
    args = parser.parse_args(argv)
    masks_vehicles = args.vehicles != "keep"
    if masks_vehicles != (args.labels_dir is not None):
        parser.error("--labels-dir is required with --vehicles remove or tracks and refused without them")
    if (args.vehicles == "tracks") != (args.tracks is not None):
        parser.error("--tracks is required with --vehicles tracks and refused without it")

    config = yaml.safe_load(args.config.read_text())
    ncore_config = config.get("ncore")
    if ncore_config is None:
        raise SystemExit(f"{args.config} has no `ncore` section")
    if masks_vehicles:
        growth_px = config["vehicle_removal"]["extra_mask_growth_px"]
        if type(growth_px) is not int or growth_px < 0:  # type(), so that a yaml bool is refused
            raise SystemExit(f"vehicle_removal.extra_mask_growth_px must be an integer >= 0, got {growth_px!r}")
    clip = load_clip(args.recording, args.start_us, args.boreas_root, ncore_config,
                     yaml.safe_load(args.splits_config.read_text()), yaml.safe_load(args.segments_config.read_text()),
                     args.segments_json, yaml.safe_load(args.data_prep_config.read_text()), caller)
    if masks_vehicles:
        clip.camera_movable, clip.lidar_removed = load_label_masks(
            args.labels_dir, clip.name, config["vehicle_removal"]["movable_classes"])
        clip.camera_mask_growth_px = growth_px
    if args.vehicles == "tracks":
        tracked_clip_name, clip.tracks = load_tracks(args.tracks)
        if tracked_clip_name != clip.name:
            raise ValueError(f"{args.tracks} holds the tracks of {tracked_clip_name}, the clip is {clip.name}")
        clip.track_class_names = config["car_tracks"]["ncore_class_names"]
        clip.track_pixel_padding_m = config["vehicle_removal"]["track_pixel_padding_m"]
        clip.track_point_padding_m = config["vehicle_removal"]["track_point_padding_m"]
    manifest_path = write_ncore(clip, args.output_dir)
    print(f"manifest: {manifest_path}")
    if args.overlay_dir:
        for output_path in render_overlays(manifest_path, args.overlay_dir, args.overlay_timestamps_us):
            print(f"overlay: {output_path}")


if __name__ == "__main__":
    main()
