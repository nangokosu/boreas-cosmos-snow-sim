"""Scoring finished closed-loop rollouts: the shortened route, and where a collision ends it."""

import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "sim"))
import score_rollouts

MICROSECONDS = 1_000_000
MIN_PACE = 0.5
DEPARTURE_LIMIT_M = 4.0
AT_FAULT_CONTACTS = ["front", "lateral"]
# 20 s of recording sampled every 0.1 s; the policy takes over at 2 s, so at half pace the route ends at 11 s.
TIMES_US = np.arange(201, dtype=np.int64) * (MICROSECONDS // 10)
TIMES_S = TIMES_US / MICROSECONDS
POLICY_START_S = 2.0
SCORED_END_S = 11.0
POLICY_START_US = int(POLICY_START_S * MICROSECONDS)
# AlpaSim session metadata of the checked runs
RENDER_START_US = 150_000
SIM_STEPS = 200
CONTROL_STEP_US = 100_000
ALPASIM_DEFAULT_MIN_TRAFFIC_US = 3_000_000
SHOW_ALL_US = 0  # configs/closed_loop.yaml collision.min_traffic_duration_us


def straight_xy(distances_m):
    """Positions on the x axis at the given distances."""
    return np.stack([distances_m, np.zeros(len(distances_m))], axis=1)


def score(ego_xy, human_xy, contacts=(), min_pace=MIN_PACE):
    """score_route of one car against one human drive sampled at TIMES_US."""
    rollout = {"ego_xy": ego_xy, "ego_timestamps_us": TIMES_US, "human_xy": human_xy,
               "human_timestamps_us": TIMES_US, "policy_start_us": POLICY_START_US,
               "simulation_end_us": int(TIMES_US[-1])}
    return score_rollouts.score_route(rollout, list(contacts), DEPARTURE_LIMIT_M, AT_FAULT_CONTACTS, min_pace)


def test_slow_perfect_drive_completes_the_scored_route():
    # speed between 5 and 15 m/s
    human_m = 10.0 * TIMES_S + 5.0 * 7.0 / (2 * np.pi) * (1 - np.cos(2 * np.pi * TIMES_S / 7.0))
    # "at minimum pace" = the same drive replayed in slower time from the policy start
    car_s = np.where(TIMES_S <= POLICY_START_S, TIMES_S,
                     POLICY_START_S + MIN_PACE * (TIMES_S - POLICY_START_S))
    car_xy = straight_xy(np.interp(car_s, TIMES_S, human_m))
    result = score(car_xy, straight_xy(human_m))
    assert result["route_completed"] == pytest.approx(1.0) and not result["departed"]
    end_m, start_m = np.interp([SCORED_END_S, POLICY_START_S], TIMES_S, human_m)
    assert result["scored_route_m"] == pytest.approx(end_m - start_m)
    assert result["pace_human_m"] == pytest.approx(end_m - start_m)
    # route_metrics hands out the two distances itself, so nothing has to reach into the module
    assert {"pace_car_m", "pace_human_m"} <= set(score_rollouts.closed_loop_metrics.route_metrics(
        *[[[0.0, 0.0], [10.0, 0.0]], [0, 1_000_000]] * 2, 0, 4.0))  # summed over clips by the report
    # pace_ratio compares equal times, up to the human's arrival at 11 s, when the slow car is where the human was at
    # 6.5 s. With a varying speed that is not exactly the time-scaling factor; with a constant speed it is.
    car_m = np.interp(6.5, TIMES_S, human_m) - start_m
    assert result["pace_ratio"] == pytest.approx(car_m / (end_m - start_m))
    steady_m = 10.0 * TIMES_S
    steady = score(straight_xy(10.0 * car_s), straight_xy(steady_m))
    assert steady["route_completed"] == pytest.approx(1.0)
    assert steady["pace_ratio"] == pytest.approx(MIN_PACE)
    # the same car on the full route does not finish
    assert score(car_xy, straight_xy(human_m), min_pace=1.0)["route_completed"] < 1.0


def test_collision_shortens_the_scored_route():
    drive_xy = straight_xy(10.0 * TIMES_S)  # the car replays the human; the scored route is 20 m to 110 m
    hit = score(drive_xy, drive_xy, [(6 * MICROSECONDS, "parked", "front"), (7 * MICROSECONDS, "parked", "lateral")])
    assert hit["collided"] and not hit["departed"]
    assert hit["route_completed"] == pytest.approx(40.0 / 90.0)
    assert (hit["front_contact_cars"], hit["side_contact_cars"], hit["rear_contact_cars"]) == (1, 0, 0)
    early = score(drive_xy, drive_xy, [(1 * MICROSECONDS, "parked", "front")])
    assert not early["collided"] and early["route_completed"] == pytest.approx(1.0)
    assert early["front_contact_cars"] == 1  # counted over the whole rollout, whoever is at fault
    # a touch before the policy drove must not hide another car's later hit
    both = score(drive_xy, drive_xy, [(1 * MICROSECONDS, "touching", "front"), (6 * MICROSECONDS, "parked", "front")])
    assert both["collided"] and both["route_completed"] == pytest.approx(40.0 / 90.0)


def test_closest_car_ignores_steps_before_the_policy_drives():
    step_gaps = [(POLICY_START_US - 1, 0.1), (POLICY_START_US, 3.0), (POLICY_START_US + 1, 5.0)]
    assert score_rollouts.smallest_gap_m(step_gaps, POLICY_START_US) == 3.0


def test_scored_route_is_cut_from_the_simulation_end_and_an_early_stop_raises():
    # the recorded track runs 0.2 s past the last simulated step
    human_us = np.arange(203, dtype=np.int64) * (MICROSECONDS // 10)
    car_s = np.where(TIMES_S <= POLICY_START_S, TIMES_S, POLICY_START_S + MIN_PACE * (TIMES_S - POLICY_START_S))
    rollout = {"ego_xy": straight_xy(10.0 * car_s), "ego_timestamps_us": TIMES_US,
               "human_xy": straight_xy(10.0 * human_us / MICROSECONDS), "human_timestamps_us": human_us,
               "policy_start_us": POLICY_START_US, "simulation_end_us": int(TIMES_US[-1])}
    arguments = ([], DEPARTURE_LIMIT_M, AT_FAULT_CONTACTS, MIN_PACE)
    assert score_rollouts.score_route(rollout, *arguments)["route_completed"] == pytest.approx(1.0)
    stopped = {**rollout, "ego_xy": rollout["ego_xy"][:-1], "ego_timestamps_us": TIMES_US[:-1]}
    with pytest.raises(ValueError, match="stopped early"):
        score_rollouts.score_route(stopped, *arguments)


def test_replay_policy_start_counts_from_the_render_start(tmp_path, monkeypatch):
    identity = SimpleNamespace(quat=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
                               vec=SimpleNamespace(x=0.0, y=0.0, z=0.0))
    session = SimpleNamespace(render_start_timestamp_us=RENDER_START_US, n_sim_steps=SIM_STEPS,
                              control_timestep_us=CONTROL_STEP_US,
                              scene=SimpleNamespace(source=SimpleNamespace(clip=SimpleNamespace(clip_id="clip"))))
    metadata = SimpleNamespace(session_metadata=session, transform_ego_coords_rig_to_aabb=identity,
                               ego_rig_recorded_ground_truth_trajectory=SimpleNamespace(
                                   poses=[SimpleNamespace(timestamp_us=0, pose=identity)]))

    async def fake_read_log(log_path):  # AlpaSim is not installed here
        return metadata, {0: np.eye(4)}

    monkeypatch.setattr(score_rollouts, "read_log", fake_read_log)
    rollout = score_rollouts.load_rollout(tmp_path, tmp_path / "rollout.asl", POLICY_START_S)
    assert rollout["policy_start_us"] == RENDER_START_US + POLICY_START_US
    assert rollout["simulation_end_us"] == RENDER_START_US + SIM_STEPS * CONTROL_STEP_US


def test_with_cars_run_that_hides_short_tracks_is_refused(tmp_path):
    def run_folder(name, track_ids, min_duration_us):
        folder = tmp_path / name
        (folder / "scene").mkdir(parents=True)
        with zipfile.ZipFile(folder / "scene" / "clip.usdz", "w") as archive:
            archive.writestr("sequence_tracks.json", json.dumps({"0": {"tracks_data": {"tracks_id": track_ids}}}))
        (folder / "wizard-config.yaml").write_text(yaml.safe_dump(
            {"scenes": {"local_usdz_dir": str(folder / "scene")},
             "runtime": {"simulation_config": {"min_traffic_duration_us": min_duration_us}}}))
        return folder

    with pytest.raises(ValueError, match=f"hidden_run.*{ALPASIM_DEFAULT_MIN_TRAFFIC_US}.* {SHOW_ALL_US}"):
        score_rollouts.refuse_hidden_cars(run_folder("hidden_run", ["1"], ALPASIM_DEFAULT_MIN_TRAFFIC_US), SHOW_ALL_US)
    score_rollouts.refuse_hidden_cars(run_folder("shown_run", ["1"], SHOW_ALL_US), SHOW_ALL_US)
    score_rollouts.refuse_hidden_cars(run_folder("empty_road_run", [], ALPASIM_DEFAULT_MIN_TRAFFIC_US), SHOW_ALL_US)


def box(centre_x, centre_y=0.0, length_m=4.0, width_m=2.0):
    """Corner points of a car footprint aligned with the x axis."""
    half_length, half_width = length_m / 2, width_m / 2
    return np.array([[centre_x - half_length, centre_y - half_width], [centre_x + half_length, centre_y - half_width],
                     [centre_x + half_length, centre_y + half_width], [centre_x - half_length, centre_y + half_width]])


def footprint_steps(ego_x, car_x=None, car_y=0.0):
    """{timestamp_us: (our footprint, {car id: footprint})} at TIMES_US; no car when car_x is None."""
    return {int(time_us): (box(ego_x[row]), {} if car_x is None else {"planted": box(car_x[row], car_y)})
            for row, time_us in enumerate(TIMES_US)}


def human_stopping_at(stop_x, stand_s):
    """Human positions: 10 m/s, standing stand_s at stop_x, then 10 m/s again."""
    arrival_s = stop_x / 10.0
    return straight_xy(np.interp(TIMES_S, [0.0, arrival_s, arrival_s + stand_s, 20.0 + stand_s],
                                 [0.0, stop_x, stop_x, stop_x + 10.0 * (20.0 - arrival_s)]))


def standing_seconds(ego_x, human_xy, car_x=None, car_y=0.0):
    """(needless, excused) standing seconds of one drive along the x axis, a car standing at (car_x, car_y)."""
    cars = None if car_x is None else np.full(len(TIMES_US), car_x)
    result = score_rollouts.closed_loop_metrics.stop_seconds(
        straight_xy(ego_x), TIMES_US, human_xy, TIMES_US, POLICY_START_US, int(TIMES_US[-1]), 0.5,
        footprint_steps(ego_x, cars, car_y))
    return result["needless_stop_s"], result["excused_stop_s"]


def test_stop_behind_a_car_is_not_needless():
    human_xy = straight_xy(10.0 * TIMES_S)  # the human drives on at 10 m/s everywhere
    ego_x = np.minimum(10.0 * TIMES_S, 60.0)  # our car stops at 60 m after 6 s and stands for 14 s

    def standing(car_x=None, car_y=0.0, human=human_xy):
        return standing_seconds(ego_x, human, car_x, car_y)

    assert standing() == pytest.approx((14.0, 0.0))  # (needless, excused)
    # 10 m/s needs 27 m to stop: a car 10 m ahead explains the stop, one far ahead or in the next lane does not
    assert standing(car_x=70.0) == pytest.approx((0.0, 14.0))
    assert standing(car_x=150.0) == pytest.approx((14.0, 0.0))
    assert standing(car_x=70.0, car_y=3.5) == pytest.approx((14.0, 0.0))

    # stopping a little short of where the human stopped is not needless while the human stands (until 9.5 s);
    # long before it is
    assert standing(human=human_stopping_at(65.0, 3.0)) == pytest.approx((10.4, 3.6))
    assert standing(human=human_stopping_at(150.0, 3.0)) == pytest.approx((14.0, 0.0))


def test_a_short_human_pause_excuses_us_only_until_the_human_moves_off():
    # we stand at 60 m from 6 s to 16 s; the human pauses just ahead from 6.5 s to 6.7 s
    ego_x = np.interp(TIMES_S, [0.0, 6.0, 16.0, 20.0], [0.0, 60.0, 60.0, 100.0])
    needless_s, excused_s = standing_seconds(ego_x, human_stopping_at(65.0, 0.2))
    assert (needless_s, excused_s) == pytest.approx((9.2, 0.8))
    assert needless_s + excused_s == pytest.approx(10.0)


def test_planted_car_hit_follows_the_first_contact_rule():
    def columns(contacts, planted_id="planted"):
        return score_rollouts.planted_car_columns(contacts, planted_id, AT_FAULT_CONTACTS, POLICY_START_US)

    front = [(3 * MICROSECONDS, "planted", "front")]
    assert columns(front) == {"hit_planted_car": True, "route_completed": ""}
    # a car that first hit our rear drives through us: its later side contact is not our hit
    rear_then_side = [(3 * MICROSECONDS, "planted", "rear"), (4 * MICROSECONDS, "planted", "lateral")]
    assert not columns(rear_then_side)["hit_planted_car"]
    assert not columns([(3 * MICROSECONDS, "other", "front")])["hit_planted_car"]
    assert columns(front, planted_id=None) == {}


def test_impact_speed_is_the_closing_speed():
    ego_x, car_x = 10.0 * TIMES_S, 20.0 + 4.0 * TIMES_S  # we close at 6 m/s
    contacts = [(3 * MICROSECONDS, "planted", "front")]
    speed = score_rollouts.closed_loop_metrics.impact_speed_mps
    steps = footprint_steps(ego_x, car_x)
    assert speed(contacts, steps, AT_FAULT_CONTACTS, POLICY_START_US) == pytest.approx(6.0)
    assert speed([(3 * MICROSECONDS, "planted", "rear")], steps, AT_FAULT_CONTACTS, POLICY_START_US) is None


def test_hazard_columns_follow_the_scene_and_refuse_a_grip_mismatch(tmp_path, monkeypatch):
    def joint_check(rollouts):  # stands in for a comparison that fails as soon as two runs are checked together
        if len(rollouts) > 1:
            raise ValueError("compared")

    def run_folder(name, road_grip):  # one scene folder, its own grip
        folder = tmp_path / "grip" / name
        folder.mkdir(parents=True)
        (folder / "wizard-config.yaml").write_text(yaml.safe_dump({"scenes": {"local_usdz_dir": "scenes/with_cars"}}))
        (folder / "controller-config.yaml").write_text(yaml.safe_dump({"road_grip": road_grip}))
        return folder

    monkeypatch.setattr(score_rollouts.rollout_checks, "validate_rollouts", joint_check)
    normal, slippery = run_folder("normal", None), run_folder("slippery", 0.35)
    assert score_rollouts.validity_by_run([(normal, {}), (slippery, {})]) == ["ACCEPTED", "ACCEPTED"]
    assert score_rollouts.validity_by_run([(normal, {}), (normal, {})]) == ["REFUSED: compared"] * 2

    def columns(name, scene_hazard, road_grip):
        run_dir, scene_dir = tmp_path / name, tmp_path / name / "scene"
        scene_dir.mkdir(parents=True)
        if scene_hazard:
            (scene_dir / "hazard.json").write_text(json.dumps(scene_hazard))
        (run_dir / "controller-config.yaml").write_text(yaml.safe_dump({"road_grip": road_grip}))
        return score_rollouts.hazard_columns(run_dir, scene_dir)

    assert columns("normal", None, None) == ({"hazard": "", "hazard_level": ""}, None)
    assert columns("slippery", None, 0.2) == ({"hazard": "slippery_road", "hazard_level": 0.2}, None)
    planted = {"hazard": "stopped_car", "level": 4.0, "planted_track_id": "7", "road_grip": None}
    assert columns("stopped", planted, None) == ({"hazard": "stopped_car", "hazard_level": 4.0}, "7")
    with pytest.raises(ValueError, match="road_grip"):
        columns("mismatch", planted, 0.2)
