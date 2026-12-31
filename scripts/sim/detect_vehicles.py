"""Find vehicles in Boreas lidar with a pretrained nuScenes CenterPoint detector (torch-pointcloud 0.0.23).

Used only to build simulator scenes; lidar is never a policy input. Two modes:
  --download  fetch the raw files one clip needs (CPU node, anonymous `aws s3 sync`);
  default     run the detector on every scan of the clip and write one flat table of boxes to --output (GPU).
torch, torch_pointcloud, spconv and pyboreas are imported inside functions, so the geometry is testable without them.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

MICROSECONDS_PER_SECOND = 1_000_000
# Height of the nuScenes top lidar above the road, the z origin the detector was trained with. Approximate (about
# 1.84 m); box z inherits this error.
NUSCENES_LIDAR_HEIGHT_M = 1.84
MAX_POINTS_PER_VOXEL = 10  # the registered transform of the voxel0075 model
DECODE_TOP_K = 500  # max_per_img of mmdet3d's CenterPoint nuScenes test config
# The hand-labelled 2020-09-01 drive (s3://boreas/boreas-objects-v1). The only recording that may skip the converter's
# role check; it is not one of the study's recordings.
LABELLED_RECORDING = "objects-v1"
BOX_COLUMNS = 7  # x, y, z (centre), length, width, height, yaw


def detector_from_rig(rig_lidar):
    """4x4 transform from the rig frame (x forward, y left, z up, origin on the road) to the detector's nuScenes
    lidar axes (x right, y forward, z up): same ground position as our lidar, origin at the nuScenes lidar height."""
    rig_from_detector = np.eye(4)
    rig_from_detector[:3, :3] = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    rig_from_detector[:3, 3] = [rig_lidar[0, 3], rig_lidar[1, 3], NUSCENES_LIDAR_HEIGHT_M]
    return np.linalg.inv(rig_from_detector)


def boxes_to_frame(boxes, frame_from_box):
    """Move (K, 7) boxes into another z-up frame: centres are transformed, yaw follows the rotated heading vector."""
    moved = np.array(boxes, dtype=np.float64).reshape(-1, BOX_COLUMNS)
    rotation = frame_from_box[:3, :3]
    heading = np.stack([np.cos(moved[:, 6]), np.sin(moved[:, 6]), np.zeros(len(moved))], axis=1) @ rotation.T
    moved[:, :3] = moved[:, :3] @ rotation.T + frame_from_box[:3, 3]
    moved[:, 6] = np.arctan2(heading[:, 1], heading[:, 0])
    return moved


def interpolate_poses(pose_timestamps_us, world_rig, query_times_us, max_gap_s):
    """(N, 4, 4) rig poses at the query times: linear position, spherical-linear rotation. Raises instead of
    extrapolating or bridging a pose gap longer than max_gap_s."""
    query_times_us = np.asarray(query_times_us, dtype=np.int64)
    if query_times_us.min() < pose_timestamps_us[0] or query_times_us.max() > pose_timestamps_us[-1]:
        raise ValueError("lidar times outside the recorded poses")
    next_pose_index = np.clip(np.searchsorted(pose_timestamps_us, query_times_us), 1, len(pose_timestamps_us) - 1)
    pose_gaps_us = pose_timestamps_us[next_pose_index] - pose_timestamps_us[next_pose_index - 1]
    if np.max(pose_gaps_us) > max_gap_s * MICROSECONDS_PER_SECOND:
        raise ValueError(f"pose gap longer than {max_gap_s} s under a lidar scan")
    # Seconds since the first pose keep the interpolation parameter small (exact in float64).
    pose_seconds = (pose_timestamps_us - pose_timestamps_us[0]) / MICROSECONDS_PER_SECOND
    query_seconds = (query_times_us - pose_timestamps_us[0]) / MICROSECONDS_PER_SECOND
    poses = np.tile(np.eye(4), (len(query_times_us), 1, 1))
    poses[:, :3, :3] = Slerp(pose_seconds, Rotation.from_matrix(world_rig[:, :3, :3]))(query_seconds).as_matrix()
    for axis in range(3):
        poses[:, axis, 3] = np.interp(query_seconds, pose_seconds, world_rig[:, axis, 3])
    return poses


def points_to_detector(xyz_lidar, point_times_us, pose_timestamps_us, world_rig, rig_lidar, world_from_detector,
                       max_gap_s):
    """Motion correction: each point goes from the lidar frame at its own measure time, through the world, into the
    detector frame of the current scan (`world_from_detector`). float64 throughout."""
    unique_times_us, time_index = np.unique(point_times_us, return_inverse=True)  # one pose per firing time
    world_lidar = interpolate_poses(pose_timestamps_us, world_rig, unique_times_us, max_gap_s) @ rig_lidar
    detector_lidar = np.linalg.inv(world_from_detector) @ world_lidar
    rotations, translations = detector_lidar[time_index, :3, :3], detector_lidar[time_index, :3, 3]
    return np.einsum("nij,nj->ni", rotations, xyz_lidar) + translations


def check_recording_allowed(recording, splits_config, caller):
    """The converter's role check by drive (the clip's segment is checked from its poses); the labelled drive passes."""
    if recording != LABELLED_RECORDING:
        import boreas_to_ncore

        boreas_to_ncore.require_drive(recording, splits_config, caller)


def scan_stems_in_csv(lidar_poses_csv, start_us, end_us):
    """Scan file stems (µs) listed in lidar_poses.csv inside [start_us, end_us)."""
    with lidar_poses_csv.open() as poses_file:
        rows = csv.reader(poses_file)
        next(rows)  # header
        return [int(row[0]) for row in rows if start_us <= int(row[0]) < end_us]


def download_clip(recording, start_us, end_us, boreas_root, configs, segments_json, caller):
    """Fetch poses, calib, the lidar scans (with history) and, for a val clip, the camera frames load_clip needs."""
    from boreas_cosmos_diffusion import boreas_io
    from boreas_cosmos_diffusion.data_prep import SEQUENCE_PREFIX
    from boreas_cosmos_diffusion.download import build_sync_command, subprocess_run

    sequence_id = SEQUENCE_PREFIX + recording
    data_prep_config = configs["data_prep"]
    sweep_seconds = configs["closed_loop"]["car_detection"]["sweep_seconds"]
    download_config = data_prep_config["download"]
    subprocess_run(build_sync_command(
        sequence_id, boreas_root, [*download_config["poses_and_calib_patterns"], "applanix/lidar_poses.csv"],
        download_config))
    if recording != LABELLED_RECORDING:  # before any lidar or image: the window and its history, on the poses
        import boreas_to_ncore

        boreas_to_ncore.check_clip(
            recording, boreas_io.load_camera_track(boreas_root, sequence_id),
            start_us - int(sweep_seconds * MICROSECONDS_PER_SECOND), end_us, configs["splits"], configs["segments"],
            segments_json, caller)
    stems = scan_stems_in_csv(boreas_root / sequence_id / "applanix" / "lidar_poses.csv",
                              start_us - int(sweep_seconds * MICROSECONDS_PER_SECOND), end_us)
    if not stems:
        raise SystemExit(f"no lidar scan of {recording} listed before {end_us}")
    subprocess_run(build_sync_command(sequence_id, boreas_root, [f"{stem}.bin" for stem in stems],
                                      download_config, subfolder="lidar"))
    if recording != LABELLED_RECORDING:
        camera_times_us = boreas_io.load_camera_track(boreas_root, sequence_id).timestamps_us
        frames = camera_times_us[(camera_times_us >= start_us) & (camera_times_us < end_us)]
        subprocess_run(build_sync_command(sequence_id, boreas_root, [f"{stamp}.png" for stamp in frames],
                                          download_config, subfolder="camera"))
    print(f"downloaded {len(stems)} lidar scans of {recording}")


def load_drive(recording, start_us, boreas_root, configs, segments_json, caller):
    """(clip name, rig_lidar, pose times, world_rig) over the whole drive.

    Val clips go through the converter's load_clip, which refuses every recording and segment but val; its local world
    frame is reused. The labelled drive builds the same frame here."""
    from boreas_cosmos_diffusion import boreas_io
    from boreas_cosmos_diffusion.data_prep import SEQUENCE_PREFIX

    sequence_id = SEQUENCE_PREFIX + recording
    track = boreas_io.load_camera_track(boreas_root, sequence_id)
    data_prep_config = configs["data_prep"]
    if recording != LABELLED_RECORDING:
        import boreas_to_ncore

        clip = boreas_to_ncore.load_clip(recording, start_us, boreas_root, configs["closed_loop"]["ncore"],
                                         configs["splits"], configs["segments"], segments_json, data_prep_config, caller)
        name, rig_camera, rig_lidar, world_origin = clip.name, clip.rig_camera, clip.rig_lidar, clip.world_origin
    else:
        import boreas_to_ncore

        _, _, rig_camera, rig_lidar, _ = boreas_to_ncore.rig_transforms(boreas_root, sequence_id, data_prep_config)
        first_pose = np.searchsorted(track.timestamps_us, start_us)
        world_origin = (track.poses_enu[first_pose] @ np.linalg.inv(rig_camera))[:3, 3]
        name = f"{recording}_{start_us}"
    world_rig = track.poses_enu @ np.linalg.inv(rig_camera)
    world_rig[:, :3, 3] -= world_origin  # float64 subtraction: only the small local result is used
    return name, rig_lidar, track.timestamps_us, world_rig


def load_scans(recording, boreas_root, start_us, end_us, rig_lidar, ncore_config):
    """{stem µs: (point times µs, xyz in the lidar frame, raw intensity)} without own-car returns and snow clutter."""
    import boreas_to_ncore

    from boreas_cosmos_diffusion import boreas_io
    from boreas_cosmos_diffusion.data_prep import SEQUENCE_PREFIX

    sequence_id = SEQUENCE_PREFIX + recording
    stems = boreas_io.lidar_scan_timestamps_us(boreas_root, sequence_id, start_us, end_us)
    boreas_to_ncore.check_sensor_coverage("lidar", stems, start_us, end_us, ncore_config["max_sensor_gap_s"])
    scans = {}
    for stem, points in zip(stems, boreas_io.iter_lidar_scans(boreas_root, sequence_id, start_us, end_us),
                            strict=True):
        xyz, intensity = points[:, :3].astype(np.float64), points[:, 3]
        distance = np.linalg.norm(xyz, axis=1)
        keep = (distance > 0) & boreas_to_ncore.lidar_keep_mask(
            xyz @ rig_lidar[:3, :3].T + rig_lidar[:3, 3], distance, intensity, ncore_config)
        point_times_us = np.rint(points[keep, 5] * MICROSECONDS_PER_SECOND).astype(np.int64)
        scans[stem] = (point_times_us, xyz[keep], intensity[keep])
    return scans


def build_detector(detection_config, weights_path):
    """(model on the GPU, voxelizing transform) with the config's cell limit instead of the registry's."""
    import torch_pointcloud.transforms as transforms
    from torch_pointcloud import create_model
    from torch_pointcloud.utils.data import DataKeys

    model, info = create_model(detection_config["model"], checkpoint_path=weights_path, return_info=True)
    if detection_config["weights_revision"] not in info["weights"]["url"]:
        raise SystemExit("config weights_revision differs from the package's registered weights")
    voxelize = transforms.Compose([
        transforms.Cat(keys=[DataKeys.INTENSITY, DataKeys.TIMESTAMP], dst_key=DataKeys.X, dim=1),
        transforms.HardVoxelize(pos_key=DataKeys.POS, feature_key=DataKeys.X, voxel_size=model.voxel_size,
                                point_cloud_range=model.point_cloud_range, max_num_points=MAX_POINTS_PER_VOXEL,
                                max_num_voxels=detection_config["max_num_voxels"]),
    ])
    return model.cuda().eval(), voxelize


def detect_scan(model, voxelize, points, intensity, seconds_old, detection_config):
    """Run the detector on one accumulated cloud; vehicle boxes above the low score, duplicates removed."""
    import torch
    from torch_pointcloud.datasets.nuscenes import NUSCENES_DETECTION_CLASSES
    from torch_pointcloud.ops.box3d import nms3d
    from torch_pointcloud.utils.data import DataKeys

    sample = voxelize({DataKeys.POS: torch.from_numpy(points.astype(np.float32)),
                       DataKeys.INTENSITY: torch.from_numpy(intensity.astype(np.float32))[:, None],
                       DataKeys.TIMESTAMP: torch.from_numpy(seconds_old.astype(np.float32))[:, None]})
    voxels = sample[DataKeys.VOXEL]
    print(f"  cells used: {len(voxels)} of {detection_config['max_num_voxels']}")
    if len(voxels) >= detection_config["max_num_voxels"]:
        raise SystemExit("the cell limit is reached, points are being dropped: raise car_detection.max_num_voxels")
    with torch.no_grad():
        output = model(voxels.cuda(), sample[DataKeys.POS_VOXEL].cuda(), sample[DataKeys.VOXEL_NUM_POINTS].cuda(),
                       torch.zeros(len(voxels), dtype=torch.long, device="cuda"))
        found = model.decode(output, top_k=DECODE_TOP_K)
    class_names = np.array(NUSCENES_DETECTION_CLASSES)[found["labels"].cpu().numpy()]
    keep = (np.isin(class_names, detection_config["vehicle_classes"])
            & (found["scores"].cpu().numpy() >= detection_config["low_score_threshold"]))
    keep_index = torch.from_numpy(np.flatnonzero(keep)).to(found["boxes"].device)
    kept = keep_index[nms3d(found["boxes"][keep_index], found["scores"][keep_index],
                            detection_config["duplicate_iou_threshold"], rotated=True)]
    return (found["boxes"][kept].cpu().numpy().astype(np.float64), found["scores"][kept].cpu().numpy(),
            class_names[kept.cpu().numpy()], found["velocity"][kept].cpu().numpy().astype(np.float64))


def detect_clip(recording, start_us, end_us, boreas_root, configs, segments_json, weights_path, caller):
    """Table (dict of arrays, one row per box) for every scan of [start_us, end_us)."""
    detection_config = configs["closed_loop"]["car_detection"]
    ncore_config = configs["closed_loop"]["ncore"]
    name, rig_lidar, pose_times_us, world_rig = load_drive(recording, start_us, boreas_root, configs,
                                                           segments_json, caller)
    sweep_us = int(detection_config["sweep_seconds"] * MICROSECONDS_PER_SECOND)
    scans = load_scans(recording, boreas_root, start_us - sweep_us, end_us, rig_lidar, ncore_config)
    model, voxelize = build_detector(detection_config, weights_path)
    rig_to_detector = detector_from_rig(rig_lidar)
    max_gap_s = ncore_config["max_sensor_gap_s"]
    columns = {key: [] for key in ("scan_time_us", "box", "box_lidar", "score", "class_name", "velocity")}
    current_stems = [stem for stem in sorted(scans) if stem >= start_us]
    for stem in current_stems:
        world_rig_now = interpolate_poses(pose_times_us, world_rig, [stem], max_gap_s)[0]
        world_from_detector = world_rig_now @ np.linalg.inv(rig_to_detector)
        # Current scan first, then older ones, as in the detector's training data.
        history = sorted((other for other in scans if stem - sweep_us < other <= stem), reverse=True)
        points = np.concatenate([points_to_detector(scans[other][1], scans[other][0], pose_times_us, world_rig,
                                                    rig_lidar, world_from_detector, max_gap_s) for other in history])
        intensity = np.concatenate([scans[other][2] for other in history]) * detection_config["intensity_scale"]
        seconds_old = np.concatenate([np.full(len(scans[other][0]), (stem - other) / MICROSECONDS_PER_SECOND)
                                      for other in history])
        boxes, scores, class_names, velocity = detect_scan(model, voxelize, points, intensity, seconds_old,
                                                           detection_config)
        lidar_from_detector = np.linalg.inv(rig_to_detector @ rig_lidar)
        columns["scan_time_us"].append(np.full(len(boxes), stem, dtype=np.int64))
        columns["box"].append(boxes_to_frame(boxes, world_from_detector))
        columns["box_lidar"].append(boxes_to_frame(boxes, lidar_from_detector))
        columns["score"].append(scores)
        columns["class_name"].append(class_names)
        # The detector predicts velocity over ground, so it is only rotated into the world.
        columns["velocity"].append((np.c_[velocity, np.zeros(len(velocity))] @ world_from_detector[:3, :3].T)[:, :2])
        print(f"scan {stem}: {len(boxes)} vehicle boxes from {len(history)} sweeps")
    table = {key: np.concatenate(values) for key, values in columns.items()}
    return {"clip": np.array(name), "processed_scan_times_us": np.array(current_stems, dtype=np.int64), **table}


def main(argv=None, caller=None):  # None: a command line, never allowed a test drive
    """CLI: download one clip's raw files, or detect vehicles in it."""
    parser = argparse.ArgumentParser(description="CenterPoint vehicle detection on Boreas lidar")
    parser.add_argument("--recording", required=True)
    parser.add_argument("--start-us", type=int, required=True)
    parser.add_argument("--duration-s", type=float, help="labelled drive only; val clips are ncore.clip_duration_s")
    parser.add_argument("--boreas-root", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="fetch the raw files instead of detecting")
    parser.add_argument("--output", type=Path, help="detections .npz")
    parser.add_argument("--weights", type=Path, help="local model.safetensors of the config revision")
    parser.add_argument("--config", type=Path, default=Path("configs/closed_loop.yaml"))
    parser.add_argument("--segments-json", type=Path, default=Path("data/processed/segments.json"))
    parser.add_argument("--segments-config", type=Path, default=Path("configs/segments.yaml"))
    parser.add_argument("--splits-config", type=Path, default=Path("configs/splits.yaml"))
    parser.add_argument("--data-prep-config", type=Path, default=Path("configs/data_prep.yaml"))
    args = parser.parse_args(argv)
    if not args.download and (args.output is None or args.weights is None):
        parser.error("--output and --weights are required to detect")

    configs = {key: yaml.safe_load(path.read_text()) for key, path in (
        ("closed_loop", args.config), ("segments", args.segments_config), ("splits", args.splits_config),
        ("data_prep", args.data_prep_config))}
    ncore_config = configs["closed_loop"]["ncore"]
    check_recording_allowed(args.recording, configs["splits"], caller)
    if args.duration_s and args.recording != LABELLED_RECORDING:  # load_clip covers exactly the config duration
        parser.error("--duration-s applies to the labelled drive only")
    duration_s = args.duration_s or ncore_config["clip_duration_s"]
    end_us = args.start_us + int(duration_s * MICROSECONDS_PER_SECOND)
    if args.download:
        download_clip(args.recording, args.start_us, end_us, args.boreas_root, configs, args.segments_json, caller)
        return
    table = detect_clip(args.recording, args.start_us, end_us, args.boreas_root, configs, args.segments_json,
                        args.weights, caller)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **table)
    print(f"wrote {len(table['score'])} boxes from {len(table['processed_scan_times_us'])} scans to {args.output}")


if __name__ == "__main__":
    main()
