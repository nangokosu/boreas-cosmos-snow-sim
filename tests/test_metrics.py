"""Acceptance tests for metrics.py: per-formula hand-computed values, seeded joint bootstrap."""
import sys
from pathlib import Path

import numpy as np
import pytest

from boreas_cosmos_diffusion import metrics

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import score_val_predictions  # noqa: E402

TARGET_HZ = 5.0
STEP_COUNT = 10


def test_ade_fde_horizons_and_components():
    """Hand case: error of 3-4-5 at every step gives ADE=FDE=5; the 0.5 s horizon averages steps 2 and 3."""
    target = np.zeros((1, STEP_COUNT, 2))
    prediction = target + np.array([3.0, 4.0])
    errors = metrics.step_errors(prediction, target)
    assert metrics.ade(errors) == pytest.approx(5.0)
    assert metrics.fde(errors) == pytest.approx(5.0)
    assert metrics.error_at_horizon(errors, 0.5, TARGET_HZ) == pytest.approx(5.0)
    assert metrics.ade_longitudinal(prediction, target) == pytest.approx(3.0)
    assert metrics.ade_lateral(prediction, target) == pytest.approx(4.0)
    ramp_errors = np.arange(1, STEP_COUNT + 1, dtype=float)[None, :]  # error at step k is k
    assert metrics.error_at_horizon(ramp_errors, 0.5, TARGET_HZ) == pytest.approx(2.5)  # mean of steps 2, 3
    assert metrics.error_at_horizon(ramp_errors, 2.0, TARGET_HZ) == pytest.approx(10.0)
    cv = metrics.constant_velocity(np.array([2.0]), TARGET_HZ, STEP_COUNT)
    assert cv[0, 4, 0] == pytest.approx(2.0 * 5 / TARGET_HZ) and cv[0, 4, 1] == 0.0


def test_formulas_hand_computed():
    """Every metric formula on one hand-computed set of ADEs."""
    assert metrics.gap(adverse_ade=3.0, clear_ade=1.0) == pytest.approx(2.0)
    assert metrics.segment_penalty(5.0, 3.5) == pytest.approx(1.5)
    # (3 - 4) - (2.5 - 2) = -1.5
    assert metrics.snow_specific_gain(3.0, 4.0, 2.5, 2.0) == pytest.approx(-1.5)
    assert metrics.clear_regression(2.5, 2.0) == pytest.approx(0.5)
    assert metrics.place_reliance_gap(3.0, 2.0) == pytest.approx(1.0)
    assert metrics.first_significant_dose([5, 10, 25], [-0.1, 0.2, 0.4]) == 10
    assert metrics.first_significant_dose([5, 10], [-0.1, 0.0]) is None


def test_derangement_has_no_fixed_point_and_is_seeded():
    permutation = metrics.derangement(7, seed=3)
    assert sorted(permutation) == list(range(7)) and not np.any(permutation == np.arange(7))
    np.testing.assert_array_equal(permutation, metrics.derangement(7, seed=3))
    with pytest.raises(ValueError):
        metrics.derangement(1, seed=0)


def test_waypoint_metrics_hand_case():
    """Primary error 3-4-5 on sample 0 and 0 on sample 1; full (N,64,2) error 5 then 0 -> every ADE is 2.5."""
    primary_target = np.zeros((2, STEP_COUNT, 2))
    primary_prediction = primary_target.copy()
    primary_prediction[0] += np.array([3.0, 4.0])
    full_target = np.zeros((2, 64, 2))
    full_prediction = full_target.copy()
    full_prediction[0] += np.array([3.0, 4.0])
    row = metrics.waypoint_metrics(primary_prediction, primary_target, full_prediction, full_target, TARGET_HZ)
    assert list(row) == ["ADE", "FDE", "ADE_0.5s", "ADE_1s", "ADE_2s", "ADE_lateral", "ADE_longitudinal", "ADE_6.4s", "FDE_6.4s",
                         "path_error", "pace_ratio", "path_error_6.4s", "pace_ratio_6.4s", "num_path_frames"]
    expected = {"ADE": 2.5, "FDE": 2.5, "ADE_0.5s": 2.5, "ADE_1s": 2.5, "ADE_2s": 2.5, "ADE_lateral": 2.0,
                "ADE_longitudinal": 1.5, "ADE_6.4s": 2.5, "FDE_6.4s": 2.5}
    # the all-zero target never moves: no frame has a path, so NaN (never 0) and a count of 0
    expected.update(dict.fromkeys(("path_error", "pace_ratio", "path_error_6.4s", "pace_ratio_6.4s"), np.nan),
                    num_path_frames=0)
    assert row == pytest.approx(expected, nan_ok=True)


def _cells(shift_between_arms):
    episode_ids = np.repeat(np.arange(6), 4)
    rng = np.random.default_rng(1)
    base = rng.uniform(1, 2, size=episode_ids.size)
    return {"a": (episode_ids, base), "b": (episode_ids, base - shift_between_arms)}


def test_joint_bootstrap_reproducible_and_paired():
    """Same seed -> identical draws; arms on shared episodes stay paired."""
    cells = _cells(0.5)
    first = metrics.bootstrap_cell_means(cells, resamples=200, seed=7)
    second = metrics.bootstrap_cell_means(cells, resamples=200, seed=7)
    np.testing.assert_array_equal(first["a"], second["a"])
    np.testing.assert_allclose(first["a"] - first["b"], 0.5)  # paired resample: constant shift survives
    points = {name: float(values.mean()) for name, (_, values) in cells.items()}

    def difference(values):
        return values["a"] - values["b"]

    defined = metrics.summarize_formula(first, points, difference, ci_level=0.95)
    assert defined["defined"] and defined["ci_low"] == pytest.approx(0.5)


def test_standstill_jitter_does_not_steer_the_path():
    """A car that stops with a backwards millimetre step: a plan that drives further stays on the path."""
    road = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [1.999, 0.001]])
    np.testing.assert_array_equal(metrics.drop_short_steps(road, 0.1), road[:3])
    plan = np.array([[[5.0, 0.0]]])
    errors = metrics.path_frame_errors(plan, road[None, 1:], road[None, 2:3], 1.0, 0.1)
    assert errors["path_error"][0] == pytest.approx(0.0) and errors["plan_progress"][0] == pytest.approx(5.0)
    parked = np.tile([[0.01, 0.0], [0.0, 0.0]], (32, 1))[None]  # summed noise 0.64 m, never a road
    assert np.isnan(metrics.path_frame_errors(plan, parked, parked[:, :1], 0.5, 0.1)["path_error"][0])


def test_score_script_difference_is_paired_to_the_first_label():
    """Errors vary by episode but the gap between the two plans does not: a paired CI has zero width."""
    episode_index = np.repeat(np.arange(4), 3)
    times_s = 0.1 * np.arange(1, 65)
    targets = np.zeros((len(episode_index), 64, 3))
    targets[:, :, 0] = 8.0 * times_s
    offsets_m = 1.0 + episode_index  # spread between episodes, so marginal CIs are wide
    sets = {}
    for label, extra_m in (("base", 0.0), ("worse", 0.5)):
        predictions = targets.copy()
        predictions[:, :, 1] = (offsets_m + extra_m)[:, None]
        sets[label] = {"predictions": predictions, "targets": targets, "episode_index": episode_index,
                       "speed_mps": np.full(len(episode_index), 8.0), "run_key": label, "adapter_sha256": label,
                       "checkpoint_step": 1}
    config = metrics.load_eval_config()
    rows = score_val_predictions.score(sets, config, {"trajectory_step_s": 0.1, "target_hz": TARGET_HZ})
    worse = rows[1]
    assert worse["path_error_ci_high"] - worse["path_error_ci_low"] > 0.5
    for column in score_val_predictions.DIFFERENCE_COLUMNS:
        assert worse[column] == pytest.approx(0.5), column
    assert rows[0][score_val_predictions.DIFFERENCE_NAME] == ""


def test_score_script_ade_interval_uses_every_frame():
    """One parked frame per episode (no path) carries all of base's error: ADE and its CI still count it."""
    episode_index = np.repeat(np.arange(4), 3)
    parked = np.arange(len(episode_index)) % 3 == 0
    targets = np.zeros((len(episode_index), 64, 3))
    targets[~parked, :, 0] = 8.0 * 0.1 * np.arange(1, 65)
    sets = {}
    for label, extra_m in (("base", 0.0), ("worse", 0.5)):
        predictions = targets.copy()
        predictions[:, :, 0] += (3.0 * parked + extra_m)[:, None]  # forward offset in metres
        sets[label] = {"predictions": predictions, "targets": targets, "episode_index": episode_index,
                       "speed_mps": np.full(len(episode_index), 8.0), "run_key": label, "adapter_sha256": label,
                       "checkpoint_step": 1}
    rows = score_val_predictions.score(sets, metrics.load_eval_config(),
                                       {"trajectory_step_s": 0.1, "target_hz": TARGET_HZ})
    base, worse = rows[0], rows[1]
    assert [base[name] for name in ("ADE", "ADE_ci_low", "ADE_ci_high")] == pytest.approx([1.0, 1.0, 1.0])
    difference_columns = ("ADE_diff_to_first", "ADE_diff_to_first_ci_low", "ADE_diff_to_first_ci_high")
    assert [worse[name] for name in difference_columns] == pytest.approx([0.5, 0.5, 0.5])
    assert [base[name] for name in difference_columns] == ["", "", ""]
