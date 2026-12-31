"""Tests for the lidar car detector's geometry (scripts/sim/detect_vehicles.py)."""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "sim"))
import detect_vehicles  # noqa: E402

CAR_START_XY_M = (30.0, -12.0)
CAR_HEADING_RAD = 0.7


def rigid(yaw_rad, translation_m):
    """4x4 transform: rotation about +z followed by a translation."""
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("z", yaw_rad).as_matrix()
    transform[:3, 3] = translation_m
    return transform


# Lidar above and behind the rig origin, slightly turned, as on a real car roof.
RIG_LIDAR = rigid(-0.75 * np.pi, [-0.3, 0.1, 2.1])


def test_axes_round_trip():
    world_rig = rigid(CAR_HEADING_RAD, [*CAR_START_XY_M, 0.4])
    box_rig = np.array([[12.0, 3.0, 0.8, 4.5, 1.9, 1.6, 0.2]])  # ahead (+x) and left (+y) of the car
    box_world = detect_vehicles.boxes_to_frame(box_rig, world_rig)
    world_detector = world_rig @ np.linalg.inv(detect_vehicles.detector_from_rig(RIG_LIDAR))

    box_detector = detect_vehicles.boxes_to_frame(box_world, np.linalg.inv(world_detector))

    # Detector axes are x right, y forward, centred on the lidar in the plane, origin at the nuScenes lidar height.
    np.testing.assert_allclose(box_detector[0], [-(3.0 - 0.1), 12.0 - (-0.3),
                                                 0.8 - detect_vehicles.NUSCENES_LIDAR_HEIGHT_M,
                                                 4.5, 1.9, 1.6, 0.2 + np.pi / 2], atol=1e-9)
    np.testing.assert_allclose(detect_vehicles.boxes_to_frame(box_detector, world_detector), box_world, atol=1e-9)


def test_static_object_stays_put():
    # Constant speed and turn rate, poses every 0.1 s.
    pose_times_us = np.arange(11) * 100_000
    world_rig = np.stack([rigid(CAR_HEADING_RAD + 0.4 * time_us / 1e6,
                                [CAR_START_XY_M[0] + 12.0 * time_us / 1e6, CAR_START_XY_M[1], 0.0])
                          for time_us in pose_times_us])
    object_world = np.array([[45.0, -2.0, 1.0], [47.0, -3.0, 0.5]])
    world_detector = world_rig[-1] @ np.linalg.inv(detect_vehicles.detector_from_rig(RIG_LIDAR))
    expected = (object_world - world_detector[:3, 3]) @ world_detector[:3, :3]

    for point_times_us in (np.array([120_000, 170_000]), np.array([930_000, 1_000_000])):
        lidar_points = []
        for point, time_us in zip(object_world, point_times_us):
            rig_at_time = rigid(CAR_HEADING_RAD + 0.4 * time_us / 1e6,
                                [CAR_START_XY_M[0] + 12.0 * time_us / 1e6, CAR_START_XY_M[1], 0.0])
            world_lidar = rig_at_time @ RIG_LIDAR
            lidar_points.append((point - world_lidar[:3, 3]) @ world_lidar[:3, :3])

        moved = detect_vehicles.points_to_detector(np.array(lidar_points), point_times_us, pose_times_us, world_rig,
                                                   RIG_LIDAR, world_detector, max_gap_s=0.25)

        np.testing.assert_allclose(moved, expected, atol=1e-6)
