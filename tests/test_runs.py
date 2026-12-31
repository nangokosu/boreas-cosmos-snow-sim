"""Acceptance tests for the run-matrix expander."""
from pathlib import Path

import pytest
import yaml

from boreas_cosmos_diffusion.runs import expand_runs, filter_runs, load_experiments_config

EXPERIMENTS_YAML_PATH = Path(__file__).resolve().parents[1] / "configs" / "experiments.yaml"

SEED = 1000
EXPECTED_RUN_KEYS = [
    f"shared/stage1/s{SEED}",
    f"snow/sim-adj/s{SEED}",
    f"snow/sim/s{SEED}",
    f"snow/sim-adj-real5/s{SEED}",
    f"snow/sim-adj-real10/s{SEED}",
]
EXTENSION_RUN_KEYS = [f"snow/sim-adj-real{dose}/s{SEED}" for dose in (25, 50, 100)]


def test_committed_config_expands_to_the_five_v5_runs():
    """The committed yaml gives exactly the 5 run keys, with val sets, init_from, doses and glob filtering."""
    config = load_experiments_config(EXPERIMENTS_YAML_PATH)
    run_specs = expand_runs(config)
    assert [spec.run_key for spec in run_specs] == EXPECTED_RUN_KEYS
    spec_by_key = {spec.run_key: spec for spec in run_specs}
    assert spec_by_key[f"shared/stage1/s{SEED}"].init_from == "base"
    assert spec_by_key[f"snow/sim-adj/s{SEED}"].init_from == f"shared/stage1/s{SEED}"
    assert spec_by_key[f"snow/sim-adj/s{SEED}"].val_sets == ("val_sim_snow", "val_real_snow")
    dose_spec = spec_by_key[f"snow/sim-adj-real10/s{SEED}"]
    assert dose_spec.real_dose_percent == 10 and dose_spec.trajectory_mode == "weather_adjusted"
    assert spec_by_key[f"snow/sim-adj-real5/s{SEED}"].train_set_key != dose_spec.train_set_key
    assert spec_by_key[f"snow/sim/s{SEED}"].real_dose_percent is None
    assert [spec.run_key for spec in filter_runs(run_specs, "snow/sim-adj-real*")] == EXPECTED_RUN_KEYS[3:]


def test_extension_doses_add_only_their_run_keys():
    """Adding real_doses_extension entries to real_doses adds only the -real25/50/100 keys."""
    config = load_experiments_config(EXPERIMENTS_YAML_PATH)
    config["real_doses"] = config["real_doses"] + config["real_doses_extension"]
    assert [spec.run_key for spec in expand_runs(config)] == EXPECTED_RUN_KEYS + EXTENSION_RUN_KEYS


def test_bad_init_from_or_prompt_mix_raises(tmp_path):
    """An unknown init_from, or a prompt_mix naming a missing prompt, is rejected at load."""
    experiments = yaml.safe_load(EXPERIMENTS_YAML_PATH.read_text())
    experiments["experiments"]["sim"]["init_from"] = "nope"
    bad_path = tmp_path / "experiments.yaml"
    bad_path.write_text(yaml.safe_dump(experiments))
    with pytest.raises(ValueError, match="init_from"):
        load_experiments_config(bad_path)
    experiments["experiments"]["sim"]["init_from"] = "stage1"
    experiments["experiments"]["sim"]["dose_expansion"] = True  # dose flag without the dose source
    bad_path.write_text(yaml.safe_dump(experiments))
    with pytest.raises(ValueError, match="dose_expansion"):
        load_experiments_config(bad_path)
    synthetic_path = tmp_path / "synthetic.yaml"
    synthetic_path.write_text(yaml.safe_dump({"prompts": {}, "prompt_mix": {"snow": {"ghost": 1}}}))
    with pytest.raises(ValueError, match="ghost"):
        load_experiments_config(EXPERIMENTS_YAML_PATH, synthetic_path)
