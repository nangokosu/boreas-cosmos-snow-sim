"""Grouping of closed-loop runs into side-by-side videos (scripts/sim/side_by_side.py)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "sim"))

import side_by_side  # noqa: E402

MODELS = [("shared/stage1/s1000", "val_clear"), ("snow/sim-adj/s1000", "val_sim")]


def policy_row(clip, row, model, repeat="0"):
    run_key, selection = model
    return {"run_id": f"{clip}|{row}|{selection}|{repeat}", "clip": clip, "row": row, "repeat": repeat,
            "run_key": run_key, "selection": selection}


def test_each_run_lands_under_its_model_and_a_missing_one_is_none():
    stage1 = policy_row("clip_a", "normal", MODELS[0])
    sim_adj = policy_row("clip_a", "normal", MODELS[1])
    alone = policy_row("clip_b", "normal", MODELS[1])
    replay = policy_row("clip_a", "normal", ("recorded_drive", ""))
    groups = side_by_side.group_runs([sim_adj, replay, stage1, alone], MODELS)
    assert groups == {("normal", "clip_a", "0"): [stage1, sim_adj], ("normal", "clip_b", "0"): [None, alone]}


def test_other_clip_scenario_or_repeat_is_never_joined():
    runs = [policy_row("clip_a", "normal", MODELS[0]), policy_row("clip_b", "normal", MODELS[1]),
            policy_row("clip_a", "slippery_snow", MODELS[1]), policy_row("clip_a", "normal", MODELS[1], repeat="1")]
    groups = side_by_side.group_runs(runs, MODELS)
    assert len(groups) == len(runs)
    assert all(sum(run is not None for run in panel_runs) == 1 for panel_runs in groups.values())


def test_hit_planted_car_line_appears_only_for_a_scene_with_a_planted_car():
    run = {"status": "ok", "route_completed": "1.0", "pace_ratio": "1.0", "collided": "False", "departed": "False",
           "hazard": "slippery_road", "hit_planted_car": "", "impact_speed_mps": "", "needless_stop_s": ""}
    assert not any("hit planted car" in line for line in side_by_side.header_lines(run))
    planted = {**run, "hazard": "stopped_car", "route_completed": "", "hit_planted_car": "False"}
    lines = side_by_side.header_lines(planted)
    assert "hit planted car: no" in lines
    assert lines[0].startswith("route completed: not scored")
