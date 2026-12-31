"""Contract tests for the hazard scenes of scripts/sim/plant_car.py."""

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "sim"))
import plant_car

MICROSECONDS = 1_000_000
TIMES_US = np.arange(201) * 100_000  # 20 s at 10 Hz
RENDER_START_US = 200_000  # the converter keeps poses before the clip: the first camera frame ends here
TIMES_S = (TIMES_US - RENDER_START_US) / MICROSECONDS  # seconds after AlpaSim's render start
SPEED_MPS = 10.0
HANDOVER_S = 2.2
EGO_LENGTH_M, EGO_X_OFFSET_M = 5.0, -1.0  # the ego's front is 4 m ahead of its origin
EGO_FRONT_M = EGO_X_OFFSET_M + EGO_LENGTH_M
CAR_LENGTH_M, CAR_WIDTH_M = 4.0, 2.0
STANDSTILL_GAP_M = 2.0


def straight_rig() -> dict:
    """The recording car drives +x at SPEED_MPS."""
    poses = np.tile(np.eye(4), (len(TIMES_US), 1, 1))
    poses[:, 0, 3] = SPEED_MPS * TIMES_US / MICROSECONDS
    frames_us = [[end_us - 1, end_us] for end_us in range(RENDER_START_US, int(TIMES_US[-1]), 100_000)]
    return {"rig_trajectories": [{"T_rig_worlds": poses.tolist(), "T_rig_world_timestamps_us": TIMES_US.tolist(),
                                  "cameras_frame_timestamps_us": {"front": frames_us}}]}


def scene_tracks(*cars) -> dict:
    """sequence_tracks.json of standing cars given as (id, x, y, yaw, flags, number of pose times)."""
    data = {key: [] for key in ("tracks_id", "tracks_label_class", "tracks_flags", "tracks_poses",
                                "tracks_timestamps_us")}
    for track_id, x_m, y_m, yaw_rad, flags, num_times in cars:
        pose = [x_m, y_m, 0.75, 0.0, 0.0, float(np.sin(yaw_rad / 2)), float(np.cos(yaw_rad / 2))]
        for key, value in zip(data, (track_id, "automobile", flags, [pose] * num_times,
                                     TIMES_US[:num_times].tolist())):
            data[key].append(value)
    dims = [[CAR_LENGTH_M, CAR_WIDTH_M, 1.5]] * len(cars)
    return {"chunk": {"tracks_data": data, "cuboidtracks_data": {"cuboids_dims": dims}}}


def test_stopped_car_needs_exactly_the_stated_braking():
    for braking_mps2 in (2.0, 4.0, 6.0):
        distance_m = plant_car.stopped_car_distance_m(SPEED_MPS, braking_mps2, STANDSTILL_GAP_M, EGO_FRONT_M,
                                                      CAR_LENGTH_M)
        free_m = distance_m - EGO_FRONT_M - CAR_LENGTH_M / 2 - STANDSTILL_GAP_M
        assert SPEED_MPS ** 2 / (2 * free_m) == pytest.approx(braking_mps2)


def test_lead_car_keeps_speed_then_stops_at_the_stated_rate():
    braking_mps2, hold_s, offset_m = 4.0, 2.0, 21.0
    car_arc_m = plant_car.lead_car_arc_m(TIMES_S, SPEED_MPS * TIMES_S, HANDOVER_S, SPEED_MPS, braking_mps2, hold_s,
                                         offset_m)
    warm_up = TIMES_S <= HANDOVER_S
    np.testing.assert_allclose(car_arc_m[warm_up], SPEED_MPS * TIMES_S[warm_up] + offset_m)
    speeds = np.diff(car_arc_m) / np.diff(TIMES_S)
    brake_from_s = HANDOVER_S + hold_s
    stop_s = brake_from_s + SPEED_MPS / braking_mps2
    np.testing.assert_allclose(speeds[TIMES_S[1:] <= brake_from_s], SPEED_MPS)
    braking = (TIMES_S[:-1] >= brake_from_s) & (TIMES_S[1:] <= stop_s)
    np.testing.assert_allclose(np.diff(speeds[braking]) / 0.1, -braking_mps2)
    np.testing.assert_allclose(speeds[TIMES_S[:-1] >= stop_s], 0.0, atol=1e-9)
    total_m = SPEED_MPS * brake_from_s + offset_m + SPEED_MPS ** 2 / (2 * braking_mps2)
    assert car_arc_m[-1] == pytest.approx(total_m)


def test_unavoidable_or_overlapping_hazard(tmp_path):
    # stopped car at 2 m/s2: centre = 22 (ego at handover) + 25 + 2 + 4 + 2 = 55 m along the straight drive
    handover_x_m = SPEED_MPS * (RENDER_START_US / MICROSECONDS + HANDOVER_S)
    planted_x_m = handover_x_m + SPEED_MPS ** 2 / 4 + STANDSTILL_GAP_M + EGO_FRONT_M + CAR_LENGTH_M / 2
    moving = "DYNAMIC|CONTROLLABLE"
    tracks = scene_tracks(("donor_car", 9000.0, 9000.0, 0.0, "DYNAMIC", 2),  # as the bake leaves it: static, far away
                          ("moving_in_the_way", planted_x_m + 1.0, 0.5, 0.0, moving, 50),
                          ("parked_in_the_way", planted_x_m - 1.0, -0.5, 0.0, "NONE", 50),
                          ("beside", planted_x_m, CAR_WIDTH_M + 0.1, 0.0, moving, 50))
    source, output = tmp_path / "source", tmp_path / "hazard"
    source.mkdir()
    with zipfile.ZipFile(source / "scene.usdz", "x") as scene:
        scene.writestr(plant_car.TRACKS_NAME, json.dumps(tracks))
        scene.writestr(plant_car.RIG_NAME, json.dumps(straight_rig()))
    arguments = [str(source), str(output), "--hazard", "stopped_car", "--level", "2.0",
                 "--policy-start-s", str(HANDOVER_S), "--ego-length-m", str(EGO_LENGTH_M),
                 "--ego-x-offset-m", str(EGO_X_OFFSET_M)]
    for refused in (["--level", "4.0", "--road-grip", "snow"], ["--level", "9.5"]):  # 0.35 g = 3.43; car limit 9
        with pytest.raises(ValueError, match="braking"):
            plant_car.main(arguments + refused)
    with pytest.raises(ValueError, match="beside the source"):  # its hazard.json would describe the source scene too
        plant_car.main([str(source / "scene.usdz"), str(source / "copy.usdz"), *arguments[2:]])
    plant_car.main(arguments)
    unbaked = tmp_path / "unbaked.usdz"
    with zipfile.ZipFile(unbaked, "x") as scene:
        scene.writestr(plant_car.TRACKS_NAME, json.dumps(scene_tracks()))
        scene.writestr(plant_car.RIG_NAME, json.dumps(straight_rig()))
    with pytest.raises(ValueError, match="bake"):
        plant_car.main([str(unbaked), str(tmp_path / "other" / "scene.usdz"), *arguments[2:]])

    record = json.loads((output / "hazard.json").read_text())
    assert record == {"hazard": "stopped_car", "level": 2.0, "planted_track_id": "donor_car", "road_grip": None,
                      "removed_track_ids": ["moving_in_the_way", "parked_in_the_way"],
                      "handover_speed_mps": pytest.approx(SPEED_MPS), "bumper_gap_m": pytest.approx(27.0)}
    with zipfile.ZipFile(output / "scene.usdz") as scene:
        data = json.loads(scene.read(plant_car.TRACKS_NAME))["chunk"]["tracks_data"]
    poses = {track_id: np.array(track_poses) for track_id, track_poses in zip(data["tracks_id"], data["tracks_poses"])}
    np.testing.assert_allclose(poses["donor_car"][:, 0], planted_x_m)
    donor_index = data["tracks_id"].index("donor_car")
    assert "CONTROLLABLE" in data["tracks_flags"][donor_index]  # else AlpaSim never sends it to the renderer
    np.testing.assert_array_equal(np.diff(data["tracks_timestamps_us"][donor_index]), 10_000)
    assert "parked_in_the_way" not in poses  # baked into the background: only its collision box can go
    # a moving car left out of the list would be drawn at its recorded pose, so it stays listed, far off the road
    assert np.linalg.norm(poses["moving_in_the_way"][:, :2], axis=1).min() > 1000.0
    assert len(data["tracks_flags"]) == len(data["tracks_id"]) == len(poses) == 3


def test_braking_car_holds_its_speed_for_hold_s_after_the_render_start_handover():
    settings = {"donor_car": {"track_id": "donor_car"}, "road_grip": {}, "max_braking_mps2": 9.0,
                "standstill_gap_m": STANDSTILL_GAP_M, "following_time_s": 1.5, "lead_hold_s": 2.0}
    tracks = scene_tracks(("donor_car", 9000.0, 9000.0, 0.0, "DYNAMIC", 2))
    planted, record = plant_car.build_hazard(tracks, straight_rig(), "braking_car", 4.0, None, settings,
                                             HANDOVER_S, EGO_LENGTH_M, EGO_X_OFFSET_M)
    (sequence,) = planted.values()
    times_us = np.array(sequence["tracks_data"]["tracks_timestamps_us"][0])
    car_x_m = np.array(sequence["tracks_data"]["tracks_poses"][0])[:, 0]
    handover_us = RENDER_START_US + round(HANDOVER_S * MICROSECONDS)
    speeds_mps = np.diff(car_x_m) / (np.diff(times_us) / MICROSECONDS)
    first_braking_us = times_us[:-1][speeds_mps < SPEED_MPS - 1e-6][0]
    assert first_braking_us == handover_us + round(settings["lead_hold_s"] * MICROSECONDS)
    ego_front_x_m = SPEED_MPS * handover_us / MICROSECONDS + EGO_FRONT_M
    gap_m = np.interp(handover_us, times_us, car_x_m) - CAR_LENGTH_M / 2 - ego_front_x_m
    assert record["bumper_gap_m"] == pytest.approx(gap_m) == pytest.approx(SPEED_MPS * settings["following_time_s"])


def test_donor_ply_is_undone_by_the_renderers_axis_rotation():
    """The renderer turns a .ply from Y-up to Z-up (nurec ply_gaussians.py); that must give back the trained car."""
    generator = np.random.default_rng(0)
    positions = generator.normal(size=(4, 3))
    rotations = generator.normal(size=(4, 4))
    rotations /= np.linalg.norm(rotations, axis=1, keepdims=True)
    specular = generator.normal(size=(4, 45))
    columns = plant_car.ply_columns(positions, rotations, positions, positions[:, :1], positions, specular)

    def matrix(quat_wxyz):
        quat_w, quat_x, quat_y, quat_z = quat_wxyz
        return np.array(
            [[1 - 2 * (quat_y ** 2 + quat_z ** 2), 2 * (quat_x * quat_y - quat_w * quat_z),
              2 * (quat_x * quat_z + quat_w * quat_y)],
             [2 * (quat_x * quat_y + quat_w * quat_z), 1 - 2 * (quat_x ** 2 + quat_z ** 2),
              2 * (quat_y * quat_z - quat_w * quat_x)],
             [2 * (quat_x * quat_z - quat_w * quat_y), 2 * (quat_y * quat_z + quat_w * quat_x),
              1 - 2 * (quat_x ** 2 + quat_y ** 2)]])

    zup_from_yup = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    file_positions = np.stack([columns[name] for name in ("x", "y", "z")], axis=1)
    np.testing.assert_allclose(file_positions @ zup_from_yup.T, positions, atol=1e-6)
    for row_index in range(4):
        file_quat = [columns[f"rot_{part}"][row_index] for part in range(4)]
        np.testing.assert_allclose(zup_from_yup @ matrix(file_quat), matrix(rotations[row_index]), atol=1e-6)
    # the file holds colour channels one after the other; the renderer wants them coefficient by coefficient
    file_specular = np.stack([columns[f"f_rest_{index}"] for index in range(45)], axis=1)
    np.testing.assert_allclose(file_specular.reshape(4, 3, 15).transpose(0, 2, 1).reshape(4, 45), specular, atol=1e-6)
