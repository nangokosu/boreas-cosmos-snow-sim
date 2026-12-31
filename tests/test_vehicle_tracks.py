"""Tests for the vehicle tracks and their camera check (scripts/sim/vehicle_tracks.py)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "sim"))
import vehicle_tracks  # noqa: E402

SCAN_PERIOD_US = 100_000
TRACK_CONFIG = {"link_distance_m": 2.0, "max_gap_s": 0.5, "min_detections": 5, "min_moving_displacement_m": 1.0,
                "smoothing_window_s": 0.5, "min_heading_speed_mps": 2.0}
CAMERA_CONFIG = {"score_threshold": 0.3, "low_score_threshold": 0.1, "min_vehicle_pixel_fraction": 0.3,
                 "min_in_image_share": 0.5, "min_hidden_lidar_share": 0.5, "min_missed_blob_share": 0.001}


def make_detections(rows, scan_times_us):
    """detect_vehicles.py's table from rows of (scan_time_us, box[7], score, class_name, velocity[2])."""
    return {"clip": np.array("fixture"), "processed_scan_times_us": np.array(scan_times_us, dtype=np.int64),
            "scan_time_us": np.array([row[0] for row in rows], dtype=np.int64),
            "box": np.array([row[1] for row in rows], dtype=np.float64),
            "score": np.array([row[2] for row in rows]), "class_name": np.array([row[3] for row in rows]),
            "velocity": np.array([row[4] for row in rows], dtype=np.float64)}


def test_two_oncoming_cars_keep_their_identity():
    scan_times_us = np.arange(20) * SCAN_PERIOD_US
    seconds = scan_times_us / 1e6
    # 2.5 m per scan, more than the link distance, and only 1 m apart sideways where they pass
    eastbound = np.column_stack([-23.75 + 25 * seconds, np.zeros(20)])
    westbound = np.column_stack([23.75 - 25 * seconds, np.ones(20)])
    jitter = np.column_stack([np.zeros(20), 0.2 * (-1.0) ** np.arange(20)])  # box noise the path has to smooth out
    rows = []
    for scan_index, scan_time_us in enumerate(scan_times_us):
        noisy_east, noisy_west = eastbound[scan_index] + jitter[scan_index], westbound[scan_index] + jitter[scan_index]
        if scan_index != 10:  # the eastbound car is missed once, right where the two pass
            rows.append((scan_time_us, [*noisy_east, 1.0, 4, 2, 1.5, 0.0], 0.9, "car", [25.0, 0.0]))
        rows.append((scan_time_us, [*noisy_west, 1.0, 4, 2, 1.5, np.pi], 0.8, "truck", [-25.0, 0.0]))

    tracks = vehicle_tracks.build_tracks(make_detections(rows, scan_times_us), TRACK_CONFIG)

    assert len(tracks) == 2 and len({track.track_id for track in tracks}) == 2
    by_class = {track.class_id: track for track in tracks}
    for class_id, path, yaw in (("car", eastbound, 0.0), ("truck", westbound, np.pi)):
        track = by_class[class_id]
        assert track.timestamps_us.tolist() == scan_times_us.tolist()
        # inside the 0.2 m jitter: smoothed, and the ends are not pulled towards the middle
        np.testing.assert_allclose(track.centers[:, :2], path, atol=0.15)
        np.testing.assert_allclose(np.cos(track.yaw - yaw), 1.0, atol=1e-3)
        np.testing.assert_allclose(track.size, [4, 2, 1.5])


def test_camera_check():
    # camera at the world origin looking along world +x (camera x = -world y, camera y = -world z)
    world_camera = np.eye(4)
    world_camera[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    projection = vehicle_tracks.CameraView(
        intrinsics=np.array([[100.0, 0, 100], [0, 100, 50], [0, 0, 1]]), frame_times_us=np.array([50_000]),
        world_camera=world_camera[None], image_size=(200, 100))
    mask = np.zeros((100, 200), dtype=bool)
    mask[40:60, 88:113] = True     # the car straight ahead
    mask[80:90, 150:170] = True    # vehicle pixels no box explains
    standing = [0.0, 0.0]
    rows = [
        # weak; at its scan time it is 4 m to the left and only its velocity brings it onto the pixels
        (0, [10, 4, 0, 4, 2, 1.5, 0], 0.2, "car", [0.0, -80.0]),
        (0, [10, 5, 0, 4, 2, 1.5, 0], 0.9, "car", standing),    # empty road, not hidden
        (0, [-10, 0, 0, 4, 2, 1.5, 0], 0.9, "car", standing),   # behind the camera, strong
        (0, [-10, 5, 0, 4, 2, 1.5, 0], 0.2, "car", standing),   # behind the camera, weak
        (0, [10, -5, 0, 4, 2, 1.5, 0], 0.9, "car", standing),   # no vehicle pixels but hidden
    ]
    # lidar returns behind the empty-road box, and in front of the last one on its line of sight
    points = np.array([[15.0, 7.5, 0.0]] * 3 + [[5.0, -2.5, 0.0]] * 3)
    detections = make_detections(rows, [0])
    is_hidden = vehicle_tracks.hidden_by_lidar(detections, projection, lambda scan_time_us: points, CAMERA_CONFIG)

    kept = vehicle_tracks.confirm_with_camera(detections, {50_000: mask}, projection, CAMERA_CONFIG, is_hidden)

    assert kept["box"][:, :2].tolist() == [[10, 4], [-10, 0], [10, -5]]
    assert kept["processed_scan_times_us"].tolist() == [0]

    # after tracking only a track's box explains pixels: a car the tracker dropped counts as missed again
    ahead = vehicle_tracks.VehicleTrack("car_000", "car", np.array([0]), np.array([[10.0, 0.0, 0.0]]),
                                        np.array([4.0, 2.0, 1.5]), np.array([0.0]))
    for tracks, blob_boxes in (([ahead], [[150, 80, 170, 90]]), ([], [[88, 40, 113, 60], [150, 80, 170, 90]])):
        blobs = vehicle_tracks.missed_by_tracks(tracks, np.array([0]), {50_000: mask}, projection, CAMERA_CONFIG)
        assert [blob["pixel_box"] for blob in blobs] == blob_boxes
    assert blobs[-1] == {"frame_time_us": 50_000, "pixel_box": [150, 80, 170, 90], "pixel_count": 200}

    # outlines cut at the left, top and bottom borders, where rounding can leave a vertex just outside the image
    for border_box in ([10, 7.9, 0, 4, 2, 1.5, 0], [10, 0, 3.8, 4, 2, 1.5, 0], [2.3, 0.1, -0.5, 2, 1, 1.9, 0.1]):
        detections = make_detections([(0, border_box, 0.9, "car", standing)], [0])
        kept = vehicle_tracks.confirm_with_camera(detections, {50_000: np.zeros_like(mask)}, projection, CAMERA_CONFIG)
        assert not len(kept["score"])  # judged by the camera: no vehicle pixels


def test_parked_car_stays_fixed():
    scan_times_us = np.arange(12) * SCAN_PERIOD_US
    noise = np.random.default_rng(seed=0).normal(0, 0.1, size=(12, 2))
    yaws = 0.3 + np.tile([0.02, -0.02], 6)
    yaws[4] += np.pi  # the detector sometimes swaps front and back
    rows = [(scan_time_us, [5 + noise[scan_index, 0], 3 + noise[scan_index, 1], 1.0, 4, 2, 1.5, yaws[scan_index]],
             0.7, "car", [0.1, 0.0]) for scan_index, scan_time_us in enumerate(scan_times_us)]

    (track,) = vehicle_tracks.build_tracks(make_detections(rows, scan_times_us), TRACK_CONFIG)

    assert np.ptp(track.centers, axis=0).max() == 0 and np.ptp(track.yaw) == 0
    np.testing.assert_allclose(track.centers[0, :2], [5, 3], atol=0.1)
    np.testing.assert_allclose(track.yaw[0], 0.3, atol=0.01)
