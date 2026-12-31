"""Collisions in the closed-loop variant with cars: which contact ends the route, and where."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "sim"))
import closed_loop_metrics
import plant_car

MICROSECONDS = 1_000_000
AT_FAULT_CONTACTS = ["front", "lateral"]
DEPARTURE_LIMIT_M = 4.0
SPEED_MPS = 10.0
# A straight 100 m drive sampled every 0.1 s; the policy takes over at 2 s, so its route is 80 m long.
TIMES_US = np.arange(101, dtype=np.int64) * (MICROSECONDS // 10)
ROUTE_XY = np.stack([SPEED_MPS * TIMES_US / MICROSECONDS, np.zeros(len(TIMES_US))], axis=1)
POLICY_START_US = 2 * MICROSECONDS


def drive_metrics(**collision):
    """route_metrics of a car that replays the human on the straight route."""
    return closed_loop_metrics.route_metrics(ROUTE_XY, TIMES_US, ROUTE_XY, TIMES_US, POLICY_START_US,
                                             DEPARTURE_LIMIT_M, **collision)


@pytest.mark.parametrize("kind", AT_FAULT_CONTACTS)
def test_front_or_side_hit_ends_the_route(kind):
    contacts = [(7 * MICROSECONDS, "parked", kind), (6 * MICROSECONDS, "parked", kind)]  # any order
    collision_us = closed_loop_metrics.first_at_fault_collision_us(contacts, AT_FAULT_CONTACTS, POLICY_START_US)
    assert collision_us == 6 * MICROSECONDS
    result = drive_metrics(collision_us=collision_us)
    assert result["collided"] and not result["departed"]
    assert result["route_completed"] == pytest.approx(0.5)  # 40 m of the 80 m route
    assert result["pace_ratio"] == pytest.approx(1.0)
    # before the policy drove, the hit is not its own
    assert drive_metrics(collision_us=MICROSECONDS) == drive_metrics() | {"collided": False}
    with pytest.raises(ValueError):
        drive_metrics(collision_us=TIMES_US[-1] + 1)


def test_car_driving_through_from_behind_is_not_our_fault():
    contacts = [(5 * MICROSECONDS, "follower", "rear"), (6 * MICROSECONDS, "follower", "lateral"),
                (7 * MICROSECONDS, "follower", "front")]
    assert closed_loop_metrics.first_at_fault_collision_us(contacts, AT_FAULT_CONTACTS, POLICY_START_US) is None
    other_hit = [(8 * MICROSECONDS, "parked", "front")]  # the ignored follower does not hide another car's hit
    assert closed_loop_metrics.first_at_fault_collision_us(
        contacts + other_hit, AT_FAULT_CONTACTS, POLICY_START_US) == 8 * MICROSECONDS
    # a car already touching us before the policy drove stays ignored
    touching = [(MICROSECONDS, "parked", "front"), (3 * MICROSECONDS, "parked", "front")]
    assert closed_loop_metrics.first_at_fault_collision_us(touching, AT_FAULT_CONTACTS, POLICY_START_US) is None
    assert "collided" not in drive_metrics()
    assert drive_metrics()["route_completed"] == pytest.approx(1.0)


def planted_x_m(label="automobile", **placement):
    """x of a 4 m car planted on the straight drive, one per pose time; the ego's front is 4 m ahead of its origin."""
    poses = np.tile(np.eye(4), (len(TIMES_US), 1, 1))
    poses[:, :2, 3] = ROUTE_XY
    rig = {"rig_trajectories": [{"T_rig_worlds": poses.tolist(), "T_rig_world_timestamps_us": TIMES_US.tolist(),
                                  "cameras_frame_timestamps_us": {"front": [[int(TIMES_US[0]) - 1, int(TIMES_US[0])]]}}]}
    tracks = {"chunk": {"tracks_data": {"tracks_id": ["7"], "tracks_label_class": [label],
                                        "tracks_poses": [[]], "tracks_timestamps_us": [[]]},
                        "cuboidtracks_data": {"cuboids_dims": [[4.0, 2.0, 1.5]]}}}
    planted = plant_car.plant_track(tracks, rig, "7", policy_start_s=POLICY_START_US / MICROSECONDS,
                                    ego_length_m=5.0, ego_x_offset_m=-1.0, **placement)
    return np.array(planted["chunk"]["tracks_data"]["tracks_poses"][0])[:, 0]


def test_planted_car_is_measured_from_the_ego_at_handover():
    # the ego is at 20 m when the policy takes over, so a slow car 10 m ahead is at 30 m then and 28 m at the start
    car_x_m = planted_x_m(distance_ahead_m=10.0, speed_mps=1.0)
    assert car_x_m[20] == pytest.approx(30.0) and car_x_m[0] == pytest.approx(28.0)
    with pytest.raises(ValueError, match="clear"):
        planted_x_m(distance_ahead_m=6.0, speed_mps=0.0)  # its rear end touches the ego's front at handover
    with pytest.raises(ValueError, match="pedestrian"):
        planted_x_m(label="pedestrian", distance_ahead_m=10.0, speed_mps=0.0)
