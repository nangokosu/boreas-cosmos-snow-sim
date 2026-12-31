"""Hand-computed derived-metric rows on a tiny fake metrics.csv + eval_frames npz (never reads real outputs/)."""
import numpy as np
import pandas as pd
import pytest

from boreas_cosmos_diffusion import derived_metrics, metrics

CLEAR_RUN = "clear-1"
SNOW_RUN = "snow-1"
# (train clear, train snow, held-out clear, held-out snow) mean total error per model; episodes spread around it.
MODELS = {
    ("shared/stage1/s1000", "val_clear"): (2.0, 4.0, 3.0, 7.0),
    ("snow/sim-adj/s1000", "val_real"): (2.5, 3.0, 3.0, 6.0),
    ("snow/sim-adj/s1000", "val_sim"): (2.5, 2.0, 3.0, 6.0),
    ("snow/sim/s1000", "val_real"): (2.5, 5.0, 3.0, 6.0),
    ("snow/sim-adj-real5/s1000", "val_real"): (2.5, 3.0, 3.0, 6.0),
    ("snow/sim-adj-real10/s1000", "val_real"): (2.5, 2.0, 3.0, 6.0),
}
CELLS = (("test_train_segment", "clear", CLEAR_RUN), ("test_train_segment", "snow", SNOW_RUN),
         ("test_heldout_segment", "clear", CLEAR_RUN), ("test_heldout_segment", "snow", SNOW_RUN))
LATERAL_SCALE, LONGITUDINAL_SCALE = 0.5, 0.25


EPISODE_OFFSETS = (-0.4, -0.3, -0.2, -0.1, 0.1, 0.2, 0.3, 0.4)  # mean-zero spread so CIs are narrow but not degenerate
EPISODES_PER_CELL_BLOCK = 100  # episode ids are unique per (segment, recording) cell, like the real episodes.csv


def write_fake(tmp_path, models=MODELS, episode_offsets=EPISODE_OFFSETS, extra_offsets=None, drop_episode_of=None):
    """Write metrics.csv + npz files; return (metrics_csv, frames_dir)."""
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    rows = []
    for (run_key, selection), means in models.items():
        arrays = {key: [] for key in ("episode_index", "test_segment", "test_run", "error_l2")}
        for cell_index, ((segment, weather, test_run), mean) in enumerate(zip(CELLS, means)):
            if mean is None:  # this model is not tested on this cell
                continue
            for episode_index, offset in enumerate(episode_offsets):
                if drop_episode_of == (run_key, selection) and cell_index == 1 and episode_index == 0:
                    continue  # this model lacks one episode of one cell
                for _ in range(2):  # two frames per episode
                    arrays["episode_index"].append(cell_index * EPISODES_PER_CELL_BLOCK + episode_index)
                    arrays["test_segment"].append(segment)
                    arrays["test_run"].append(test_run)
                    arrays["error_l2"].append(mean + offset + (extra_offsets or {}).get((run_key, selection), (0.0,) * 8)[episode_index])
            dose = run_key.rsplit("real", 1)[1].split("/")[0] if "-real" in run_key else None
            rows.append({"run_key": run_key, "selection": selection, "test_segment": segment, "test_weather": weather,
                         "test_run": test_run, "model": "policy", "setting": "snow", "experiment": run_key.split("/")[1],
                         "real_dose_percent": float(dose) if dose else np.nan})
        error_l2 = np.array(arrays["error_l2"])
        np.savez(frames_dir / f"{run_key.replace('/', '_')}__{selection}.npz",
                 episode_index=np.array(arrays["episode_index"]), test_segment=np.array(arrays["test_segment"]),
                 test_run=np.array(arrays["test_run"]), error_l2=error_l2,
                 error_lateral=error_l2 * LATERAL_SCALE, error_longitudinal=error_l2 * LONGITUDINAL_SCALE,
                 error_path=error_l2, plan_progress=np.ones_like(error_l2), human_progress=np.ones_like(error_l2))
    metrics_csv = tmp_path / "metrics.csv"
    pd.DataFrame(rows).to_csv(metrics_csv, index=False)
    return metrics_csv, frames_dir


def compute(tmp_path, models=MODELS, **kwargs):
    metrics_csv, frames_dir = write_fake(tmp_path, models, **kwargs)
    config = {"bootstrap_resamples": 200, "bootstrap_seed": 0, "ci_level": 0.95, "pace_ratio_min_credible": 0.5,
              "comparison_experiments": {"baseline": "stage1", "headline": "sim-adj", "unadjusted": "sim"}}
    return derived_metrics.compute_derived_metrics(metrics_csv, frames_dir, config)


def row(table, metric, axis, segment, variant):
    match = table[(table.metric == metric) & (table.error_axis == axis) & (table.test_segment == segment)
                  & (table.variant == variant)]
    assert len(match) == 1, (metric, axis, segment, variant, len(match))
    return match.iloc[0]


def test_per_model_formulas_hand_computed(tmp_path):
    table = compute(tmp_path)
    assert list(table.columns) == derived_metrics.DERIVED_COLUMNS
    train, heldout = "test_train_segment", "test_heldout_segment"
    adj = f"sim-adj/val_real/{SNOW_RUN}"
    assert row(table, "gap", "total", train, f"stage1/val_clear/{SNOW_RUN}").value == pytest.approx(2.0)
    assert row(table, "gap", "lateral", train, f"stage1/val_clear/{SNOW_RUN}").value == pytest.approx(1.0)
    # snow gain = baseline snow 4 - model snow 3 (lateral scales by LATERAL_SCALE); always defined
    snow_gain = row(table, "snow_gain", "total", train, adj)
    assert snow_gain.value == pytest.approx(1.0) and snow_gain.defined and snow_gain.test_weather == "snow"
    assert row(table, "snow_gain", "lateral", train, adj).value == pytest.approx(1.0 * LATERAL_SCALE)
    # (3 - 4) - (2.5 - 2)
    assert row(table, "snow_specific_gain", "total", train, adj).value == pytest.approx(-1.5)
    regression = row(table, "clear_regression", "total", train, f"sim-adj/val_real/{CLEAR_RUN}")
    assert regression.value == pytest.approx(0.5) and regression.test_weather == "clear"
    assert (table.setting == "snow").all()
    # held-out snow 6 minus train snow 3
    assert row(table, "segment_penalty", "total", heldout, adj).value == pytest.approx(3.0)
    assert row(table, "sim_vs_sim_adj", "total", train, f"val_real/{SNOW_RUN}").value == pytest.approx(2.0)
    assert row(table, "simval_vs_realval", "total", train, f"sim-adj/{SNOW_RUN}").value == pytest.approx(-1.0)


def test_first_significant_dose_is_the_first_whose_gain_ci_excludes_zero(tmp_path):
    table = compute(tmp_path)
    train = "test_train_segment"
    # real5 equals sim-adj (gain 0, CI [0, 0] not > 0); real10 gains 3 - 2 = 1
    assert row(table, "dose_gain", "total", train, f"sim-adj-real5/val_real/{SNOW_RUN}").value == pytest.approx(0.0)
    assert row(table, "dose_gain", "total", train, f"sim-adj-real10/val_real/{SNOW_RUN}").value == pytest.approx(1.0)
    first = row(table, "first_significant_dose", "total", train, f"sim-adj/val_real/{SNOW_RUN}")
    assert first.value == 10.0 and np.isnan(first.ci_low) and np.isnan(first.ci_high)
    # pairing: identical per-episode errors across models make every paired difference CI collapse to a point
    for metric, variant in (("dose_gain", f"sim-adj-real10/val_real/{SNOW_RUN}"), ("sim_vs_sim_adj", f"val_real/{SNOW_RUN}")):
        paired = row(table, metric, "total", train, variant)
        assert paired.ci_low == pytest.approx(paired.ci_high)


def test_pairing_narrows_ci_and_mismatched_episode_sets_raise(tmp_path):
    jitter = (0.05, -0.05, 0.05, -0.05, 0.05, -0.05, 0.05, -0.05)
    table = compute(tmp_path, extra_offsets={("snow/sim/s1000", "val_real"): jitter})
    paired = row(table, "sim_vs_sim_adj", "total", "test_train_segment", f"val_real/{SNOW_RUN}")
    # independent reference: the same two cells resampled with unrelated episode sets
    frames_dir = tmp_path / "frames"
    adj = np.load(frames_dir / "snow_sim-adj_s1000__val_real.npz")
    sim = np.load(frames_dir / "snow_sim_s1000__val_real.npz")
    keep = adj["test_run"] == SNOW_RUN
    keep &= adj["test_segment"] == "test_train_segment"
    draws = metrics.bootstrap_cell_means({"a": (adj["episode_index"][keep], adj["error_l2"][keep]),
                                          "b": (sim["episode_index"][keep] + 10_000, sim["error_l2"][keep])}, 200, 0)
    independent_width = np.ptp(np.percentile(draws["b"] - draws["a"], [2.5, 97.5]))
    assert paired.ci_high - paired.ci_low < 0.25 * independent_width
    (tmp_path / "mismatch").mkdir()
    with pytest.raises(ValueError, match="episode set differs"):
        compute(tmp_path / "mismatch", drop_episode_of=("snow/sim/s1000", "val_real"))


def test_snow_gain_survives_a_segment_without_a_clear_recording_and_warns(tmp_path, monkeypatch):
    # Drop the train-segment clear cell (means are zipped in order, only existence matters here).
    monkeypatch.setitem(globals(), "CELLS", CELLS[1:])
    train = "test_train_segment"
    with pytest.warns(UserWarning, match=f"{train}.*0 clear"):
        table = compute(tmp_path)
    assert len(table[(table.metric == "snow_gain") & (table.test_segment == train)]) > 0
    assert len(table[(table.metric == "gap") & (table.test_segment == train)]) == 0


def test_a_too_slow_dose_is_never_the_first_significant_dose(tmp_path):
    """real10 gains on path error but stands still, so it must not be reported as the first dose that improves."""
    metrics_csv, frames_dir = write_fake(tmp_path)
    frames_path = frames_dir / "snow_sim-adj-real10_s1000__val_real.npz"
    with np.load(frames_path) as saved:
        arrays = dict(saved)
    np.savez(frames_path, **{**arrays, "plan_progress": np.zeros_like(arrays["plan_progress"])})
    config = {"bootstrap_resamples": 200, "bootstrap_seed": 0, "ci_level": 0.95, "pace_ratio_min_credible": 0.5,
              "comparison_experiments": {"baseline": "stage1", "headline": "sim-adj", "unadjusted": "sim"}}
    table = derived_metrics.compute_derived_metrics(metrics_csv, frames_dir, config)
    variant = f"sim-adj/val_real/{SNOW_RUN}"
    assert not row(table, "first_significant_dose", "path", "test_train_segment", variant).defined
    assert row(table, "first_significant_dose", "total", "test_train_segment", variant).value == 10.0


def test_dose_gain_refers_to_the_headline_val_sim_pick_when_it_has_no_val_real_pick(tmp_path):
    models = {("shared/stage1/s1000", "val_clear"): (2.0, 4.0, 3.0, 7.0),
              ("snow/sim-adj/s1000", "val_sim"): (2.5, 3.0, 3.0, 6.0),
              ("snow/sim-adj-real10/s1000", "val_real"): (2.5, 2.0, 3.0, 6.0)}
    table = compute(tmp_path, models)
    train = "test_train_segment"
    assert row(table, "dose_gain", "total", train, f"sim-adj-real10/val_real/{SNOW_RUN}").value == pytest.approx(1.0)
    assert row(table, "first_significant_dose", "total", train, f"sim-adj/val_sim/{SNOW_RUN}").value == 10.0


def test_snow_only_model_gets_no_row_needing_its_own_clear_cell(tmp_path):
    """A model tested on snow only still gets snow_gain, and no row that needs its own clear cell."""
    models = {("shared/stage1/s1000", "val_clear"): (2.0, 4.0, 3.0, 7.0),
              ("snow/sim-adj/s1000", "val_sim"): (None, 3.0, None, 6.0)}
    table = compute(tmp_path, models)
    variant = f"sim-adj/val_sim/{SNOW_RUN}"
    assert row(table, "snow_gain", "total", "test_train_segment", variant).value == pytest.approx(4 - 3)
    needs_own_clear = table[table.metric.isin(["gap", "snow_specific_gain", "clear_regression"])]
    assert not needs_own_clear.variant.str.startswith("sim-adj").any()
