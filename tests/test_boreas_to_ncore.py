"""Tests for the Boreas -> NCore converter (scripts/sim/boreas_to_ncore.py)."""

import dataclasses
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "sim"))
import boreas_to_ncore  # noqa: E402
from vehicle_tracks import VehicleTrack  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
CLIP_CONFIG = {"clip_duration_s": 2.0, "clutter_max_range_m": 10.0, "clutter_max_intensity": 2,
               "clutter_min_height_above_road_m": 0.5, "ego_box_half_length_m": 2.6, "ego_box_half_width_m": 1.1}


def test_lidar_filter_drops_near_faint_airborne_points_and_the_own_car():
    points_rig = np.array([
        [6.0, 0.0, 1.5],    # near, faint, in the air: a flake
        [6.0, 0.0, 0.1],    # near, faint, on the road
        [6.0, 0.0, 1.5],    # near, bright, in the air: a sign
        [40.0, 0.0, 1.5],   # far, faint, in the air
        [2.3, 0.0, 1.0],    # the own car's hood
        [2.3, 3.0, 1.0],    # beside the car
    ])
    range_m = np.linalg.norm(points_rig, axis=1)
    intensity = np.array([1.0, 1.0, 30.0, 1.0, 30.0, 30.0])
    keep = boreas_to_ncore.lidar_keep_mask(points_rig, range_m, intensity, CLIP_CONFIG)
    assert keep.tolist() == [False, True, True, True, False, True]


def test_written_dataset_reads_back_through_the_ncore_reader(tmp_path):
    pytest.importorskip("ncore.impl.data.v4.components", reason="nvidia-ncore==19.8.0 is installed on the GPU machine only")
    ncore_sensors, torch = pytest.importorskip("ncore.sensors"), pytest.importorskip("torch")
    pose_timestamps_us = np.array([1_000_000, 1_100_000, 1_200_000], dtype=np.int64)
    world_rig = np.tile(np.eye(4), (3, 1, 1))
    world_rig[:, 0, 3] = [0.0, 1.0, 2.0]
    rig_camera = np.eye(4)
    rig_camera[:3, 3] = [1.0, 0.0, 2.0]
    projection = np.array([[100.0, 0, 32.0, 0], [0, 110.0, 24.0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    image_path = tmp_path / "frame.png"
    Image.new("RGB", (64, 48)).save(image_path)
    directions = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    clip = boreas_to_ncore.ClipData(
        name="fixture", pose_timestamps_us=pose_timestamps_us, world_rig=world_rig, world_origin=np.array([5.0, 6.0, 7.0]),
        rig_camera=rig_camera, rig_lidar=np.eye(4), projection=projection,
        camera_frames=[(1_100_000, image_path)],
        lidar_scans=[(np.array([1_050_000, 1_150_000]), directions * 4.0, np.array([0.0, 255.0]))],
        hood_mask=Image.new("L", (64, 48)))

    manifest_path = boreas_to_ncore.write_ncore(clip, tmp_path / "out")
    loader = boreas_to_ncore.open_ncore(manifest_path)
    camera = loader.get_camera_sensor(boreas_to_ncore.CAMERA_ID)
    lidar = loader.get_lidar_sensor(boreas_to_ncore.LIDAR_ID)
    assert camera.frames_timestamps_us.shape[0] == 1
    frame_start_us, frame_end_us = camera.frames_timestamps_us[0]
    assert frame_end_us == 1_100_000 and frame_start_us < frame_end_us  # readers take the end as the image time
    np.testing.assert_allclose(camera.model_parameters.focal_length, [100.0, 110.0])
    np.testing.assert_allclose(camera.model_parameters.principal_point, [32.5, 24.5])  # NCore pixel corner origin
    # NuRec refuses NCore's ideal-pinhole type; the stored model must project like our pinhole, half a pixel apart
    assert camera.model_parameters.type() == "opencv-pinhole" and camera.model_parameters.is_distortion_free
    camera_points = np.array([[0.0, 0.0, 5.0], [1.0, -0.5, 4.0], [-1.5, 1.0, 6.0]])
    ours, kept = boreas_to_ncore.project_lidar_to_image(camera_points, np.eye(4), projection, (64, 48))
    model = ncore_sensors.camera_model_from_parameters(camera.model_parameters, device="cpu", dtype=torch.float32)
    theirs = model.camera_rays_to_image_points(torch.tensor(camera_points, dtype=torch.float32)).image_points.numpy()
    assert len(kept) == len(camera_points)
    np.testing.assert_allclose(theirs, ours + 0.5, atol=1e-3)
    np.testing.assert_allclose(camera.T_sensor_rig, rig_camera, atol=1e-6)
    np.testing.assert_allclose(
        loader.pose_graph.evaluate_poses("rig", "world", pose_timestamps_us.astype(np.uint64)), world_rig, atol=1e-6)
    # NuRec multiplies float32 points by the served poses, and reads the world origin as float64
    assert camera.get_frames_T_sensor_target("world", 0).dtype == np.float32
    assert loader.pose_graph.get_edge("world", "world_global").T_source_target.dtype == np.float64
    points = lidar.get_frame_point_cloud(0, motion_compensation=False, with_start_points=False).xyz_m_end
    np.testing.assert_allclose(points, directions * 4.0, atol=1e-5)


def write_straight_drive(tmp_path, recording, start_us, num_poses=40):
    """A raw root with calib and a straight eastbound drive in the train segment (no sensor files), and its segments.json."""
    sequence_root = tmp_path / "raw" / f"boreas-{recording}"
    (sequence_root / "applanix").mkdir(parents=True)
    (sequence_root / "calib").mkdir()  # no camera/ or lidar/ folder: reading a sensor file would fail differently
    for name in ("P_camera", "T_applanix_lidar", "T_camera_lidar", "T_radar_lidar"):
        np.savetxt(sequence_root / "calib" / f"{name}.txt", np.eye(4))
    header = ("GPSTime,easting,northing,altitude,vel_east,vel_north,vel_up,roll,pitch,heading,"
              "angvel_z,angvel_y,angvel_x")
    # driving east at 10 m/s from arc 200 m, far from the held-out arc: the train segment
    rows = [f"{start_us + frame * 100_000},{200.0 + frame},0,0,10,0,0,0,0,0,0,0,0" for frame in range(num_poses)]
    (sequence_root / "applanix" / "camera_poses.csv").write_text("\n".join([header, *rows]) + "\n")

    segments_config = yaml.safe_load((REPO_ROOT / "configs" / "segments.yaml").read_text())
    reference_xy = [[float(east), 0.0] for east in range(0, 8001)]  # longer than the held-out arc, as the real loop is
    segments_json = tmp_path / "segments.json"
    segments_json.write_text(json.dumps({
        "reference_xy_local_m": reference_xy, "origin_enu_m": [0.0, 0.0], "segment_buffer_m": 100.0,
        "heldout_segment_arc_m": segments_config["heldout_segment_arc_m"], "train_segment_intervals_m": []}))
    return sequence_root, segments_json, segments_config


def test_cli_refuses_the_real_snow_training_segment_before_any_sensor_file(tmp_path):
    recording, start_us = "2021-01-26-11-22", 1_611_678_000_000_000
    _, segments_json, _ = write_straight_drive(tmp_path, recording, start_us)
    config_path = tmp_path / "closed_loop.yaml"
    config_path.write_text(yaml.safe_dump({"ncore": CLIP_CONFIG}))

    with pytest.raises(ValueError, match="may not reconstruct .* train_segment"):
        boreas_to_ncore.main([
            "--recording", recording, "--start-us", str(start_us), "--boreas-root", str(tmp_path / "raw"),
            "--output-dir", str(tmp_path / "out"), "--config", str(config_path), "--segments-json", str(segments_json),
            "--splits-config", str(REPO_ROOT / "configs" / "splits.yaml"),
            "--segments-config", str(REPO_ROOT / "configs" / "segments.yaml"),
            "--data-prep-config", str(REPO_ROOT / "configs" / "data_prep.yaml")])
    assert not (tmp_path / "out").exists()


def test_a_clip_with_a_missing_stretch_of_one_sensor_is_refused():
    start_us, end_us = 1_000_000, 3_000_000
    complete = np.arange(start_us, end_us, 100_000)
    boreas_to_ncore.check_sensor_coverage("lidar", complete, start_us, end_us, 0.25)
    missing_tail = complete[complete < 2_500_000]
    missing_middle = complete[(complete < 1_800_000) | (complete > 2_200_000)]
    for timestamps_us in (missing_tail, missing_middle, complete[:0]):
        with pytest.raises(ValueError, match="lidar.*longest gap"):
            boreas_to_ncore.check_sensor_coverage("lidar", timestamps_us, start_us, end_us, 0.25)


def test_one_missing_camera_png_is_skipped(tmp_path):
    recording, start_us = "2021-11-02-11-16", 1_635_866_000_000_000  # a clear_val recording
    # 20 s of poses: the yaw calibration needs 6.4 s of future
    sequence_root, segments_json, segments_config = write_straight_drive(tmp_path, recording, start_us, 200)
    (sequence_root / "camera").mkdir()
    (sequence_root / "lidar").mkdir()
    pose_csv = (sequence_root / "applanix" / "camera_poses.csv").read_text()
    (sequence_root / "applanix" / "lidar_poses.csv").write_text(pose_csv)
    frame_times_us = [start_us + frame * 100_000 for frame in range(20)]
    for timestamp_us in frame_times_us:
        Image.new("RGB", (64, 48)).save(sequence_root / "camera" / f"{timestamp_us}.png")
        (sequence_root / "lidar" / f"{timestamp_us}.bin").touch()  # listed for coverage, never opened here
    configs = {name: yaml.safe_load((REPO_ROOT / "configs" / f"{name}.yaml").read_text())
               for name in ("closed_loop", "splits", "data_prep")}
    ncore_config = {**configs["closed_loop"]["ncore"], "clip_duration_s": CLIP_CONFIG["clip_duration_s"]}

    def load():
        return boreas_to_ncore.load_clip(recording, start_us, tmp_path / "raw", ncore_config, configs["splits"],
                                         segments_config, segments_json, configs["data_prep"])

    (sequence_root / "camera" / f"{frame_times_us[0]}.png").unlink()  # the first: it also sizes the hood mask
    assert [timestamp_us for timestamp_us, _ in load().camera_frames] == frame_times_us[1:]

    for timestamp_us in frame_times_us[5:7]:  # two in a row, mid-clip: a 0.3 s gap
        (sequence_root / "camera" / f"{timestamp_us}.png").unlink()
    with pytest.raises(ValueError, match="camera.*longest gap"):
        load()


def test_a_listed_but_missing_scan_is_skipped(tmp_path):
    from boreas_cosmos_diffusion import boreas_io

    recording, start_us = "2021-11-02-11-16", 1_635_866_000_000_000
    sequence_root, _, _ = write_straight_drive(tmp_path, recording, start_us)
    (sequence_root / "lidar").mkdir()
    (sequence_root / "applanix" / "lidar_poses.csv").write_text(
        (sequence_root / "applanix" / "camera_poses.csv").read_text())
    for timestamp_us in (start_us, start_us + 200_000):  # the scan at +100 ms is listed but not on disk
        np.zeros((1, 6), dtype=np.float32).tofile(sequence_root / "lidar" / f"{timestamp_us}.bin")

    scans = list(boreas_io.iter_lidar_scans(tmp_path / "raw", f"boreas-{recording}", start_us, start_us + 300_000))
    assert len(scans) == 2


LABEL_CLASSES = ["road", "car", "person", "vegetation"]
MOVABLE_CLASSES = ["car", "person"]
UNLABELLED = 255
LABEL_CLIP_NAME = "fixture"
FRAME_END_US = 1_100_000
SCAN_TIMES_US = np.array([1_050_000, 1_080_000, 1_120_000, 1_150_000])  # the last point, which sets the key, is dropped


def labelled_camera_image():
    """(48, 64) class indices: road, with a car block, a person block and a vegetation block."""
    labels = np.zeros((48, 64), dtype=np.uint8)
    labels[10:20, 5:25], labels[20:40, 40:45], labels[0:8, :] = 1, 2, 3
    return labels


def write_label_files(labels_dir, camera_labels, point_labels, frame_end_us=FRAME_END_US):
    """The label tool's two zarr stores (one PNG per frame or scan, keyed by its end time)."""
    import zarr
    from ncore.impl.data.stores import IndexedTarStore

    labels_dir.mkdir()
    sensors = (("sseg", "semantic_segmentation", boreas_to_ncore.CAMERA_ID, frame_end_us, camera_labels, {}),
               ("lidar-sseg", "lidar_semantic_segmentation", boreas_to_ncore.LIDAR_ID, int(SCAN_TIMES_US.max()),
                point_labels[None], {"ignore_label": UNLABELLED}))
    for suffix, group_name, sensor_id, timestamp_us, labels, attributes in sensors:
        store = IndexedTarStore(labels_dir / f"{LABEL_CLIP_NAME}.aux.{suffix}.zarr.itar", mode="w")
        group = zarr.group(store=store).require_group("aux").require_group(group_name).require_group(sensor_id)
        group.attrs.update({"stuff_classes": LABEL_CLASSES, **attributes})
        png = io.BytesIO()
        Image.fromarray(labels).save(png, format="png")
        group.create_dataset(str(timestamp_us), data=np.asarray(png.getvalue()), compressor=None).attrs["format"] = "png"
        store.close()


def labelled_clip(tmp_path, camera_labels, point_labels, **label_options):
    """A one-frame, one-scan clip that removes vehicles according to freshly written label files."""
    write_label_files(tmp_path / "labels", camera_labels, point_labels, **label_options)
    camera_movable, lidar_removed = boreas_to_ncore.load_label_masks(tmp_path / "labels", LABEL_CLIP_NAME,
                                                                     MOVABLE_CLASSES)
    image_path = tmp_path / "frame.png"
    Image.new("RGB", (64, 48)).save(image_path)
    return boreas_to_ncore.ClipData(
        name=LABEL_CLIP_NAME, pose_timestamps_us=np.array([1_000_000, 1_100_000, 1_200_000]),
        world_rig=np.tile(np.eye(4), (3, 1, 1)), world_origin=np.zeros(3), rig_camera=np.eye(4), rig_lidar=np.eye(4),
        projection=np.array([[100.0, 0, 32.0, 0], [0, 100.0, 24.0, 0], [0, 0, 1, 0]]),
        camera_frames=[(FRAME_END_US, image_path)],
        lidar_scans=[(SCAN_TIMES_US, np.eye(4, 3) + 1.0, np.zeros(4))],
        hood_mask=Image.new("L", (64, 48)), camera_movable=camera_movable, lidar_removed=lidar_removed)


def test_vehicle_pixels_and_points_are_removed(tmp_path):
    pytest.importorskip("ncore.impl.data.v4.components", reason="nvidia-ncore==19.8.0 is installed on the GPU machine only")
    camera_labels = labelled_camera_image()
    point_labels = np.array([0, 3, 1, UNLABELLED], dtype=np.uint8)  # road, vegetation, car, outside the view
    clip = labelled_clip(tmp_path, camera_labels, point_labels)
    clip.camera_mask_growth_px = 2

    loader = boreas_to_ncore.open_ncore(boreas_to_ncore.write_ncore(clip, tmp_path / "out"))
    camera = loader.get_camera_sensor(boreas_to_ncore.CAMERA_ID)
    valid = camera.get_frame_generic_data(0, boreas_to_ncore.VALID_PIXEL_MASK_KEY)
    assert valid.dtype == bool
    movable = np.isin(camera_labels, [1, 2])  # car block: rows 10..19, columns 5..24
    assert not valid[movable].any()
    assert not valid[8, 10] and valid[7, 10]  # grown by exactly 2 px above the car
    assert valid[8, 3]  # cross-shaped growth: the diagonal corner 2 up and 2 left stays usable
    assert clip.camera_movable(FRAME_END_US).sum() == movable.sum()  # the label reader itself does not grow
    clip.camera_mask_growth_px = 0
    ungrown = boreas_to_ncore.open_ncore(boreas_to_ncore.write_ncore(clip, tmp_path / "ungrown"))
    np.testing.assert_array_equal(
        ungrown.get_camera_sensor(boreas_to_ncore.CAMERA_ID).get_frame_generic_data(
            0, boreas_to_ncore.VALID_PIXEL_MASK_KEY), ~movable)
    lidar = loader.get_lidar_sensor(boreas_to_ncore.LIDAR_ID)
    points = lidar.get_frame_point_cloud(0, motion_compensation=False, with_start_points=False).xyz_m_end
    np.testing.assert_allclose(points, (np.eye(4, 3) + 1.0)[:2], atol=1e-5)
    assert lidar.frames_timestamps_us[0].tolist() == [SCAN_TIMES_US.min(), SCAN_TIMES_US.max()]  # the scan keeps its time


def test_label_count_mismatch_is_refused(tmp_path):
    pytest.importorskip("ncore.impl.data.v4.components", reason="nvidia-ncore==19.8.0 is installed on the GPU machine only")
    good_image, good_points = labelled_camera_image(), np.zeros(4, dtype=np.uint8)
    scan_end_us = int(SCAN_TIMES_US.max())
    cases = {  # label files that do not fit the clip -> the timestamp the error must name
        "short_scan": (dict(point_labels=good_points[:3]), scan_end_us),
        "small_image": (dict(camera_labels=good_image[:24]), FRAME_END_US),
        "no_frame_label": (dict(frame_end_us=FRAME_END_US + 1), FRAME_END_US),
    }
    for case_name, (changes, timestamp_us) in cases.items():
        case_dir = tmp_path / case_name
        case_dir.mkdir()
        clip = labelled_clip(case_dir, **{"camera_labels": good_image, "point_labels": good_points, **changes})
        with pytest.raises(ValueError, match=str(timestamp_us)):
            boreas_to_ncore.write_ncore(clip, case_dir / "out")


def test_tracks_are_written_and_untracked_vehicles_masked(tmp_path):
    pytest.importorskip("ncore.impl.data.v4.components", reason="nvidia-ncore==19.8.0 is installed on the GPU machine only")
    pose_timestamps_us = np.arange(1_000_000, 1_500_000, 100_000)
    world_rig = np.tile(np.eye(4), (len(pose_timestamps_us), 1, 1))
    world_rig[:, 0, 3] = (pose_timestamps_us - 1_000_000) * 1e-5  # our car drives east at 10 m/s
    rig_camera = np.eye(4)
    rig_camera[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]  # camera z = forward, x = right, y = down
    rig_camera[:3, 3] = [0.0, 0.0, 1.5]
    rig_lidar = np.eye(4)
    rig_lidar[2, 3] = 2.0
    # an oncoming car at 20 m/s, turned by 90 degrees; its last sample lies outside the clip's stored time range
    track = VehicleTrack(track_id="car_000", class_id="car",
                         timestamps_us=np.array([1_000_000, 1_100_000, 1_200_000, 1_500_000]),
                         centers=np.array([[22.0, 3, 1], [20.0, 3, 1], [18.0, 3, 1], [12.0, 3, 1]]),
                         size=np.array([4.0, 2.0, 1.5]), yaw=np.full(4, np.pi / 2))

    movable = np.zeros((48, 64), dtype=bool)
    movable[25:28, 20:28] = True  # on the tracked car
    movable[22:31, 34:42] = True  # an untracked car beside it, close enough for its growth to reach the tracked one
    image_path = tmp_path / "frame.png"
    Image.new("RGB", (64, 48)).save(image_path)

    points = [  # (time us, world xyz, label says remove, kept)
        (1_050_000, [22.1, 3.0, 1.0], True, True),    # inside the box only at its own time, not at the scan end
        (1_100_000, [20.0, 5.1, 1.0], True, True),    # along the length (the box is turned)
        (1_100_000, [20.0, 5.4, 1.0], True, False),   # beyond half the padding on that side
        (1_100_000, [30.0, -5.0, 1.0], True, False),  # an untracked car
        (1_100_000, [10.0, 0.0, 0.0], False, True),   # the road
        (1_290_000, [18.0, 3.0, 1.0], True, False),   # after the track ended
    ]
    point_times_us = np.array([point[0] for point in points])
    world_points = np.array([point[1] for point in points])
    lidar_points = world_points - np.array([[(time_us - 1_000_000) * 1e-5, 0.0, 2.0] for time_us in point_times_us])
    config = yaml.safe_load((REPO_ROOT / "configs" / "closed_loop.yaml").read_text())
    clip = boreas_to_ncore.ClipData(
        name="fixture", pose_timestamps_us=pose_timestamps_us, world_rig=world_rig,
        world_origin=np.array([500_000.0, 4_800_000.0, 100.0]), rig_camera=rig_camera, rig_lidar=rig_lidar,
        projection=np.array([[50.0, 0, 32.0, 0], [0, 50.0, 24.0, 0], [0, 0, 1, 0]]),
        camera_frames=[(1_100_000, image_path), (1_300_000, image_path)],
        lidar_scans=[(point_times_us, lidar_points, np.zeros(len(points)))],
        hood_mask=Image.new("L", (64, 48)), camera_movable=lambda _: movable.copy(),
        lidar_removed=lambda _: np.array([point[2] for point in points]), camera_mask_growth_px=4, tracks=[track],
        track_class_names=config["car_tracks"]["ncore_class_names"],
        track_pixel_padding_m=config["vehicle_removal"]["track_pixel_padding_m"],
        track_point_padding_m=config["vehicle_removal"]["track_point_padding_m"])

    loader = boreas_to_ncore.open_ncore(boreas_to_ncore.write_ncore(clip, tmp_path / "out"))

    observations = sorted(loader.get_cuboid_track_observations(), key=lambda observation: observation.timestamp_us)
    assert [observation.timestamp_us for observation in observations] == [1_000_000, 1_100_000, 1_200_000]
    for observation, center in zip(observations, track.centers):
        assert (observation.track_id, observation.class_id) == ("car_000", "automobile")
        assert observation.reference_frame_timestamp_us == observation.timestamp_us
        np.testing.assert_allclose(observation.bbox3.dim, track.size)
        np.testing.assert_allclose(observation.bbox3.rot, [0.0, 0.0, np.pi / 2])
        # the lookup NuRec makes: the box's frame -> "world", the frame of the stored rig poses
        world_from_box = loader.pose_graph.evaluate_poses(
            observation.reference_frame_id, "world", np.array(observation.timestamp_us, dtype=np.uint64))
        np.testing.assert_allclose(world_from_box[:3, :3] @ observation.bbox3.centroid + world_from_box[:3, 3], center)

    camera = loader.get_camera_sensor(boreas_to_ncore.CAMERA_ID)
    covered_frame, late_frame = (camera.get_frame_generic_data(frame_index, boreas_to_ncore.VALID_PIXEL_MASK_KEY)
                                 for frame_index in (0, 1))
    assert covered_frame[25:28, 20:28].all()  # the tracked car stays
    assert not covered_frame[22:31, 34:42].any() and not covered_frame[26, 32] and not covered_frame[19, 37]
    assert covered_frame[26, 30]  # within 4 px of the untracked car, but the growth stops at the tracked one
    assert not late_frame[25:28, 20:28].any()  # past the track's end the car is not covered any more

    stored = loader.get_lidar_sensor(boreas_to_ncore.LIDAR_ID).get_frame_point_cloud(
        0, motion_compensation=False, with_start_points=False).xyz_m_end
    np.testing.assert_allclose(stored, lidar_points[[point[3] for point in points]], atol=1e-5)

    clip.tracks = [dataclasses.replace(track, class_id="tram")]
    with pytest.raises(ValueError, match="tram"):
        boreas_to_ncore.write_ncore(clip, tmp_path / "unknown_class")
    assert not (tmp_path / "unknown_class").exists()
