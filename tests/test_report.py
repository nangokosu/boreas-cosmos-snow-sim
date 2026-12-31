"""Tests for report.py: matrix completeness, falsification verdict and the results.md smoke run (fake CSVs only)."""
import pandas as pd
import pytest

from boreas_cosmos_diffusion import derived_metrics, report
from tests import test_derived_metrics as fixtures

TRAIN, HELDOUT = "test_train_segment", "test_heldout_segment"
EXPECTED_RUNS = [("shared/stage1/s1000", "val_clear"), ("snow/sim-adj/s1000", "val_real")]
CONFIG = {"comparison_experiments": {"baseline": "stage1", "headline": "sim-adj", "unadjusted": "sim"},
          "pace_ratio_min_credible": 0.5,
          "test_models": [["snow/sim-adj/s1000", "val_sim"], ["snow/sim-adj/s1000", "val_real"]]}
# (segment, test_run, weather) cells: snow-run on both segments, heldout-snow only on the held-out segment (separate row).
CELLS = [(TRAIN, "clear-run", "clear"), (HELDOUT, "clear-run", "clear"), (TRAIN, "snow-run", "snow"),
         (HELDOUT, "snow-run", "snow"), (HELDOUT, "heldout-snow", "snow")]


def fake_metrics_table():
    """One policy row per expected model and cell, plus constant-velocity rows per cell."""
    rows = [{"run_key": run_key, "selection": selection, "test_segment": segment, "test_run": test_run,
             "test_weather": weather, "tags": "snowing", "ADE": 1.0, "ADE_lateral": 0.5, "ADE_longitudinal": 0.8,
             "experiment": run_key.split("/")[-2] if "/" in run_key else "", "path_error": 0.4, "pace_ratio": 1.0,
             "num_path_frames": 2,
             "real_dose_percent": float("nan"), "model": "constant_velocity" if run_key == "constant_velocity" else "policy"}
            for run_key, selection in [*EXPECTED_RUNS, ("constant_velocity", "")] for segment, test_run, weather in CELLS]
    return pd.DataFrame(rows)


def expected_triples(metrics_table, models):
    return [(*model, test_run) for model in models for test_run in metrics_table["test_run"].unique()]


def fake_derived_table(ci_low_by_cell, ci_high=0.9, selections=("val_sim", "val_real")):
    """Path-error snow_gain rows of the headline arm, per pick, for the given {(segment, run): ci_low} cells."""
    rows = [{"metric": "snow_gain", "error_axis": "path", "setting": "snow", "test_segment": segment,
             "test_weather": "snow", "variant": f"sim-adj/{selection}/{test_run}", "value": 0.5, "ci_low": ci_low,
             "ci_high": ci_high, "defined": True, "num_seeds": 1}
            for selection in selections for (segment, test_run), ci_low in ci_low_by_cell.items()]
    return pd.DataFrame(rows)


def test_matrix_complete_needs_every_listed_model_and_drive_only():
    table = fake_metrics_table()
    baseline, headline = EXPECTED_RUNS
    expected = [(*baseline, "clear-run"), (*baseline, "snow-run"), (*headline, "snow-run")]
    unlisted = (table["model"] == "policy") & ((table["test_run"] == "heldout-snow")
                                               | ((table["run_key"] == headline[0]) & (table["test_run"] == "clear-run")))
    listed_only = table[~unlisted]
    assert report.test_matrix_complete(listed_only, expected)
    for run_key, drive in ((headline[0], "snow-run"), (baseline[0], "clear-run")):
        missing = (listed_only["run_key"] == run_key) & (listed_only["test_run"] == drive)
        assert not report.test_matrix_complete(listed_only[~missing], expected)
    one_cell = (listed_only["run_key"] == baseline[0]) & (listed_only["test_run"] == "snow-run") & (listed_only["test_segment"] == TRAIN)
    assert one_cell.any() and not report.test_matrix_complete(listed_only[~one_cell], expected)
    assert not report.test_matrix_complete(listed_only, [*expected, (*baseline, "absent-run")])
    with pytest.raises(ValueError):
        report.test_matrix_complete(table, [])


PASSING = {(TRAIN, "snow-run"): 0.2, (HELDOUT, "snow-run"): 0.2, (HELDOUT, "heldout-snow"): -0.3}


@pytest.mark.parametrize("ci_low_by_cell, expected", [
    (PASSING, "NOT FALSIFIED"),
    ({**PASSING, (HELDOUT, "snow-run"): -0.1}, "FALSIFIED"),  # train-only gain
    ({key: value for key, value in PASSING.items() if key != (HELDOUT, "snow-run")}, "cannot be evaluated"),
])
def test_falsification_verdict_ignores_heldout_only_recording(ci_low_by_cell, expected):
    verdict = report.falsification_verdict(fake_derived_table(ci_low_by_cell), fake_metrics_table(), CONFIG)
    assert verdict.count("): " + expected) == 2  # one verdict per pick; "): " stops FALSIFIED matching NOT FALSIFIED
    assert "heldout-snow (held-out segment only, separate row, outside the verdict, val_real pick)" in verdict


def test_verdict_prints_both_picks_and_separates_worse_from_inconclusive():
    derived = fake_derived_table({(TRAIN, "snow-run"): 0.2, (HELDOUT, "snow-run"): 0.2})
    worse = fake_derived_table({(TRAIN, "snow-run"): -0.5, (HELDOUT, "snow-run"): -0.2}, ci_high=-0.1, selections=("val_real",))
    verdict = report.falsification_verdict(pd.concat([derived[derived["variant"].str.contains("val_sim")], worse]),
                                           fake_metrics_table(), CONFIG)
    sim_line, real_line = [line for line in verdict.split("\n\n") if line.startswith("Verdict")]
    assert sim_line.startswith("Verdict (val_sim pick, zero real snow): NOT FALSIFIED") and "beats baseline" in sim_line
    assert real_line.startswith("Verdict (val_real pick): FALSIFIED") and "worse than baseline" in real_line
    inconclusive = report.falsification_verdict(fake_derived_table({(TRAIN, "snow-run"): -0.1, (HELDOUT, "snow-run"): 0.2}),
                                                fake_metrics_table(), CONFIG)
    assert "inconclusive vs baseline" in inconclusive and "worse than baseline" not in inconclusive


def test_end_to_end_report_from_real_derived_metrics_output(tmp_path):
    """derived_metrics.compute_derived_metrics output (all metrics, mixed variant formats) renders without crashing."""
    metrics_csv, frames_dir = fixtures.write_fake(tmp_path)
    table = pd.read_csv(metrics_csv)
    table["tags"] = "snowing"
    table["ADE"], table["ADE_lateral"], table["ADE_longitudinal"] = 1.0, 0.5, 0.8
    table["path_error"], table["pace_ratio"], table["num_path_frames"] = 0.4, 1.0, 2
    constant = table.drop_duplicates(["test_segment", "test_run"]).assign(
        run_key="constant_velocity", selection="", model="constant_velocity")
    pd.concat([table, constant], ignore_index=True).to_csv(metrics_csv, index=False)
    config = {**CONFIG, "bootstrap_resamples": 200, "bootstrap_seed": 0, "ci_level": 0.95}
    derived_csv = tmp_path / "derived_metrics.csv"
    derived_metrics.compute_derived_metrics(metrics_csv, frames_dir, config).to_csv(derived_csv, index=False)
    text = report.write_report(metrics_csv, derived_csv, config, tmp_path / "out", expected_triples(table, fixtures.MODELS)).read_text()
    assert "Verdict (val_sim pick" in text and "Verdict (val_real pick)" in text
    assert "## sim vs sim-adj" in text and "## simval vs realval" in text
    assert "| constant_velocity (reference) |" in text  # the headline metric keeps its reference rows
    assert "| ? |" not in text  # every table row found its recording's tags


def test_one_dose_arm_gets_no_dose_curve_and_two_do(tmp_path):
    """One tested dose is not a curve, so no first-significant-dose pick, note or figure."""
    config = {**CONFIG, "bootstrap_resamples": 200, "bootstrap_seed": 0, "ci_level": 0.95}
    two_dose_models = fixtures.MODELS
    one_dose_models = {key: means for key, means in two_dose_models.items() if "-real5/" not in key[0]}
    for folder, models, has_curve in (("one", one_dose_models, False), ("two", two_dose_models, True)):
        run_dir = tmp_path / folder
        run_dir.mkdir()
        metrics_csv, frames_dir = fixtures.write_fake(run_dir, models)
        table = pd.read_csv(metrics_csv).assign(tags="snowing", ADE=1.0, ADE_lateral=0.5, ADE_longitudinal=0.8,
                                                path_error=0.4, pace_ratio=1.0, num_path_frames=2)
        table.to_csv(metrics_csv, index=False)
        derived_csv = run_dir / "derived_metrics.csv"
        derived_metrics.compute_derived_metrics(metrics_csv, frames_dir, config).to_csv(derived_csv, index=False)
        text = report.write_report(metrics_csv, derived_csv, config, run_dir / "out", expected_triples(table, models)).read_text()
        dose_section = text.split("## Dose response")[1].split("## Embedding probe")[0]
        assert "sim-adj-real10/val_real" in dose_section  # the dose_gain table stays either way
        assert ("sim-adj/val_real/" in dose_section) == has_curve  # first_significant_dose rows name the reference arm
        assert (report.DOSE_MULTIPLICITY_NOTE in dose_section) == has_curve
        assert ("![dose response]" in dose_section) == has_curve
        assert (run_dir / "out" / "dose_response.png").exists() == has_curve
        assert ("Only one dose was tested" in dose_section) != has_curve


# The only snow drive is tested on the held-out segment; the clear drive by the baseline only.
NEW_MATRIX_MODELS = {("shared/stage1/s1000", "val_clear"): (2.0, None, 3.0, 7.0),
                     ("snow/sim-adj/s1000", "val_sim"): (None, None, None, 6.0),
                     ("snow/sim-adj-real10/s1000", "val_real"): (None, None, None, 6.0)}
EPISODE_COUNT = 3


def test_heldout_only_snow_drive_gets_a_flagged_verdict():
    table = fake_metrics_table()
    table = table[table["test_run"] != "snow-run"].assign(num_episodes=EPISODE_COUNT)
    for ci_low, word in ((0.2, "NOT FALSIFIED"), (-0.3, "FALSIFIED")):
        verdict = report.falsification_verdict(fake_derived_table({(HELDOUT, "heldout-snow"): ci_low}), table, CONFIG)
        assert verdict.count("): " + word) == 2  # one per pick
        assert verdict.count(f"not conclusive, true only for these pieces ({EPISODE_COUNT} episodes") == 2
        assert "outside the verdict" not in verdict


def test_end_to_end_report_of_the_heldout_only_matrix(tmp_path):
    config = {**CONFIG, "bootstrap_resamples": 200, "bootstrap_seed": 0, "ci_level": 0.95,
              "test_models": [list(model) for model in NEW_MATRIX_MODELS][1:]}
    metrics_csv, frames_dir = fixtures.write_fake(tmp_path, NEW_MATRIX_MODELS, episode_offsets=(-0.1, 0.0, 0.1))
    table = pd.read_csv(metrics_csv).assign(tags="snowing", ADE=1.0, ADE_lateral=0.5, ADE_longitudinal=0.8,
                                            path_error=0.4, pace_ratio=1.0, num_path_frames=2,
                                            num_episodes=EPISODE_COUNT)
    constant = table.drop_duplicates(["test_segment", "test_run"]).assign(
        run_key="constant_velocity", selection="", model="constant_velocity", real_dose_percent=float("nan"))
    table = pd.concat([table, constant], ignore_index=True)
    table.to_csv(metrics_csv, index=False)
    counts = table.groupby(["test_weather", "model"]).size().to_dict()
    assert counts == {("snow", "policy"): 3, ("snow", "constant_velocity"): 1,
                      ("clear", "policy"): 2, ("clear", "constant_velocity"): 2}
    derived_csv = tmp_path / "derived_metrics.csv"
    derived_metrics.compute_derived_metrics(metrics_csv, frames_dir, config).to_csv(derived_csv, index=False)
    expected = [(*model, run) for model, means in NEW_MATRIX_MODELS.items()
                for run, mean in ((fixtures.CLEAR_RUN, means[0]), (fixtures.SNOW_RUN, means[3])) if mean is not None]
    text = report.write_report(metrics_csv, derived_csv, config, tmp_path / "out", expected).read_text()
    assert "Test matrix complete: True" in text
    assert "Verdict (val_sim pick, zero real snow): NOT FALSIFIED" in text and "not conclusive" in text
    assert "Not computed" in text.split("## Segment penalty")[1].split("\n## ")[0]
    assert "snow/sim-adj-real10/s1000 trained on" in text
    # the drive change is stated once, above the verdict
    above_verdict = text.split("## Falsification rule (pre-committed)")[1].split("Verdict (")[0]
    assert report.DRIVE_CHANGE_NOTE in above_verdict and report.RULE_FIXED_NOTE in above_verdict
    assert text.count(report.DRIVE_CHANGE_NOTE) == 1
    # every table holding a real-dose row has the same-day line above it, and no other table does
    blocks = text.split("\n\n")
    with_line = {index for index, block in enumerate(blocks) if block.strip() == report.SAME_DAY_LINE}
    dose_tables = {index for index, block in enumerate(blocks) if block.startswith("|") and "real10" in block}
    assert len(dose_tables) == 3 and with_line == {index - 1 for index in dose_tables}  # snow gain, cells, dose gain
    assert "no snow-on-road recording" not in text and "was judged against" not in text
    assert "saw this recording" not in text
    assert "reported separately" not in text
