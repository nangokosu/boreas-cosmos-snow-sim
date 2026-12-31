"""Expand configs/experiments.yaml into the list of training runs.

No function here branches on a setting or experiment name: everything comes from the config.
"""
from dataclasses import dataclass, replace
from fnmatch import fnmatch
from itertools import product
from pathlib import Path

import yaml

# Allowed vocabularies; anything else in the yaml is a typo and is rejected.
ALLOWED_SOURCES = frozenset({"clear", "synthetic_adverse", "real_adverse_dose"})
ALLOWED_SELECTIONS = frozenset({"val_clear", "val_real", "val_sim"})
ALLOWED_TRAJECTORY_MODES = frozenset({"original", "weather_adjusted"})
REQUIRED_TOP_LEVEL_KEYS = ("settings", "experiments", "real_doses")
REQUIRED_EXPERIMENT_KEYS = ("sources", "selections", "trajectory_modes", "seeds", "shared_across_settings", "init_from")

SHARED_SETTING_NAME = "shared"  # setting used in run_key / train_set_key of shared experiments
BASE_INIT = "base"  # init_from value meaning the original Alpamayo 2 Edge weights
DOSE_SOURCE = "real_adverse_dose"  # a source of this kind requires `dose_expansion: true` (and vice versa); the flag expands over `real_doses`
# Selections that name a per-setting val set get the setting appended ("val_real" -> "val_real_snow");
# val_clear is setting independent. Defined by this set, not by experiment name.
PER_SETTING_SELECTIONS = frozenset({"val_real", "val_sim"})
# The experiment name carries the "-real" stem and the dose is appended: sim-adj-real + 5 -> sim-adj-real5.
RUN_KEY_FORMAT = "{setting}/{experiment}{dose}/s{seed}"
TRAIN_SET_KEY_FORMAT = "{setting}__{sources}__{trajectory_mode}"
DOSE_TRAIN_SET_KEY_SUFFIX = "__real{dose}"  # nested doses are different train sets
REQUIRED_SYNTHETIC_KEYS = ("prompts", "prompt_mix")
SYNTHETIC_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "synthetic.yaml"
TRAJECTORY_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "trajectory.yaml"
SOURCE_JOINER = "+"
# Headline pick the dose arms are compared with: the first of these in the matrix (dose arms are picked on val_real).
DOSE_REFERENCE_SELECTIONS = ("val_real", "val_sim")
TEST_DRIVE_KEYS = ("models", "closed_loop")  # keys of one eval.yaml test_drives entry


@dataclass(frozen=True)
class RunSpec:
    """One training run: what data it trains on, how its checkpoints are selected, and its seed."""

    run_key: str
    setting: str
    weathers: tuple[str, ...]
    sources: tuple[str, ...]
    val_sets: tuple[str, ...]
    selections: tuple[str, ...]
    trajectory_mode: str
    seed: int
    train_set_key: str
    init_from: str  # BASE_INIT or the run_key of the run whose selected adapter is merged and frozen first
    real_dose_percent: int | None = None


def load_experiments_config(path, synthetic_config_path=SYNTHETIC_CONFIG_PATH, trajectory_config_path=None) -> dict:
    """Read experiments.yaml, validate keys and vocabularies, and check prompt_mix against synthetic.yaml and trajectory.yaml (boundary check)."""
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict):
        raise ValueError(f"{path}: expected a mapping at top level, got {type(config).__name__}")
    for top_key in REQUIRED_TOP_LEVEL_KEYS:
        if top_key not in config:
            raise ValueError(f"{path}: missing top-level key '{top_key}'")
    if SHARED_SETTING_NAME in config["settings"]:
        raise ValueError(f"{path}: setting name '{SHARED_SETTING_NAME}' is reserved for shared experiments")
    for setting_name, weathers in config["settings"].items():
        if not isinstance(weathers, list):
            raise ValueError(f"setting '{setting_name}': weathers must be a list")
    experiments = config["experiments"]
    for experiment_name, experiment in experiments.items():
        missing_keys = [key for key in REQUIRED_EXPERIMENT_KEYS if key not in experiment]
        if missing_keys:
            raise ValueError(f"experiment '{experiment_name}': missing keys {missing_keys}")
        if not isinstance(experiment["seeds"], list) or not experiment["seeds"]:
            raise ValueError(f"experiment '{experiment_name}': seeds must be a non-empty list")
        if experiment["init_from"] != BASE_INIT and experiment["init_from"] not in experiments:
            raise ValueError(f"experiment '{experiment_name}': init_from {experiment['init_from']!r} is neither "
                             f"'{BASE_INIT}' nor an experiment")
        if bool(experiment.get("dose_expansion")) != (DOSE_SOURCE in experiment["sources"]):
            raise ValueError(f"experiment '{experiment_name}': source '{DOSE_SOURCE}' and dose_expansion: true "
                             "must go together")
        for field_name, allowed_values in (
            ("sources", ALLOWED_SOURCES),
            ("selections", ALLOWED_SELECTIONS),
            ("trajectory_modes", ALLOWED_TRAJECTORY_MODES),
        ):
            unknown_values = set(experiment[field_name]) - allowed_values
            if unknown_values:
                raise ValueError(f"experiment '{experiment_name}': unknown {field_name} {sorted(unknown_values)}")
    _validate_prompt_mix(config, synthetic_config_path, trajectory_config_path or TRAJECTORY_CONFIG_PATH)
    return config


def _validate_prompt_mix(config: dict, synthetic_config_path, trajectory_config_path) -> None:
    """Check prompt_mix: every weather in use is covered, every mixed prompt exists with that weather and a valid alpha range.

    A valid range is named in trajectory.yaml `alpha_ranges` with 0 < alpha_min <= alpha_max <= 1.
    """
    synthetic = yaml.safe_load(Path(synthetic_config_path).read_text()) or {}
    for required_key in REQUIRED_SYNTHETIC_KEYS:
        if required_key not in synthetic:
            raise ValueError(f"{synthetic_config_path}: missing key '{required_key}'")
    prompts, prompt_mix = (synthetic[key] for key in REQUIRED_SYNTHETIC_KEYS)
    alpha_ranges = (yaml.safe_load(Path(trajectory_config_path).read_text()) or {}).get("alpha_ranges")
    if not alpha_ranges:
        raise ValueError(f"{trajectory_config_path}: missing key 'alpha_ranges'")
    for weather, weight_by_prompt in prompt_mix.items():
        for prompt_key in weight_by_prompt:
            if prompt_key not in prompts or prompts[prompt_key].get("weather") != weather:
                raise ValueError(f"prompt_mix '{weather}': no valid '{weather}' prompt (got {prompt_key!r})")
            range_name = prompts[prompt_key].get("alpha_range")
            bounds = alpha_ranges.get(range_name)
            if bounds is None or not 0 < bounds["alpha_min"] <= bounds["alpha_max"] <= 1:
                raise ValueError(f"prompt '{prompt_key}': alpha_range {range_name!r} missing from alpha_ranges "
                                 "or violates 0 < alpha_min <= alpha_max <= 1")
    weathers_in_use = {weather for weathers in config["settings"].values() for weather in weathers}
    missing_weathers = weathers_in_use - set(prompt_mix)
    if missing_weathers:
        raise ValueError(f"prompt_mix lacks weathers {sorted(missing_weathers)}")


def _val_set_names(selections, setting) -> tuple[str, ...]:
    """Map each selection to its val-set name, e.g. val_sim + combined -> val_sim_combined."""
    return tuple(
        f"{selection}_{setting}" if selection in PER_SETTING_SELECTIONS else selection
        for selection in selections
    )


def _init_run_key(experiment, setting, seed, config) -> str:
    """Run_key of the run this experiment starts from (same seed), or BASE_INIT."""
    init_name = experiment["init_from"]
    if init_name == BASE_INIT:
        return BASE_INIT
    init_setting = SHARED_SETTING_NAME if config["experiments"][init_name]["shared_across_settings"] else setting
    return RUN_KEY_FORMAT.format(setting=init_setting, experiment=init_name, dose="", seed=seed)


def _expand_setting(experiment_name, experiment, setting, weathers, config) -> list[RunSpec]:
    """Build the RunSpecs of one experiment for one setting (doses x modes x seeds, config order)."""
    run_specs = []
    sources = tuple(experiment["sources"])
    # a dose-expanded experiment gives one run per configured dose; any other gives one run
    doses = config["real_doses"] if experiment.get("dose_expansion") else [None]
    for dose, trajectory_mode, seed in product(doses, experiment["trajectory_modes"], experiment["seeds"]):
        train_set_key = TRAIN_SET_KEY_FORMAT.format(
            setting=setting, sources=SOURCE_JOINER.join(sources), trajectory_mode=trajectory_mode)
        if dose is not None:
            train_set_key += DOSE_TRAIN_SET_KEY_SUFFIX.format(dose=dose)
        run_specs.append(RunSpec(
            run_key=RUN_KEY_FORMAT.format(setting=setting, experiment=experiment_name,
                                          dose="" if dose is None else dose, seed=seed),
            setting=setting,
            weathers=tuple(weathers),
            sources=sources,
            val_sets=_val_set_names(experiment["selections"], setting),
            selections=tuple(experiment["selections"]),
            trajectory_mode=trajectory_mode,
            seed=seed,
            train_set_key=train_set_key,
            init_from=_init_run_key(experiment, setting, seed, config),
            real_dose_percent=dose,
        ))
    return run_specs


def expand_runs(config: dict) -> list[RunSpec]:
    """Expand the parsed experiments config into RunSpecs (pure, deterministic order).

    Experiments in yaml order; a shared experiment is emitted once (setting `shared`, no weathers), any other
    once per setting in yaml order. Every run is returned, shared/stage1 included (it is the clear-only baseline).
    """
    run_specs = []
    for experiment_name, experiment in config["experiments"].items():
        if experiment["shared_across_settings"]:
            run_specs += _expand_setting(experiment_name, experiment, SHARED_SETTING_NAME, (), config)
        else:
            for setting, weathers in config["settings"].items():
                run_specs += _expand_setting(experiment_name, experiment, setting, weathers, config)
    run_keys = [run_spec.run_key for run_spec in run_specs]
    duplicate_keys = sorted({run_key for run_key in run_keys if run_keys.count(run_key) > 1})
    if duplicate_keys:
        raise ValueError(f"duplicate run_keys (duplicate seeds?): {duplicate_keys}")
    return run_specs


def filter_runs(runs, glob) -> list[RunSpec]:
    """Keep the runs whose run_key matches the fnmatch glob, preserving input order."""
    return [run for run in runs if fnmatch(run.run_key, glob)]


def limit_to_test_models(run_specs, test_models) -> list[RunSpec]:
    """Keep the runs named in test_models ([run_key, selection] pairs), with only the listed selections (and val sets)."""
    pairs = [tuple(pair) for pair in test_models]
    available = {(run.run_key, selection) for run in run_specs for selection in run.selections}
    if not pairs or len(set(pairs)) != len(pairs) or set(pairs) - available:
        raise ValueError("tested models must be a non-empty list of distinct [run_key, selection] pairs of "
                         f"experiments.yaml: {pairs}, unknown {sorted(set(pairs) - available)}")
    limited = []
    for run in run_specs:
        kept = [pick for pick in zip(run.selections, run.val_sets) if (run.run_key, pick[0]) in pairs]
        if kept:
            selections, val_sets = zip(*kept)
            limited.append(replace(run, selections=selections, val_sets=val_sets))
    return limited


def test_drive_models(test_drives, test_models, test_role_drives) -> dict[str, list[tuple[str, str]]]:
    """{drive: [(run_key, selection), ...]} of eval.yaml test_drives, in config order; `models` left out = test_models."""
    if not isinstance(test_drives, dict) or not test_drives:
        raise ValueError("test_drives (configs/eval.yaml) is missing or empty")
    every_pair = [tuple(pair) for pair in test_models]
    drive_models = {}
    for drive, entry in test_drives.items():
        if drive not in test_role_drives:
            raise ValueError(f"test_drives: {drive} is not in drives.test of configs/splits.yaml")
        if not isinstance(entry, dict) or set(entry) - set(TEST_DRIVE_KEYS):
            raise ValueError(f"test_drives: {drive} allows only the keys {TEST_DRIVE_KEYS}, got {entry}")
        if not isinstance(entry.get("closed_loop"), bool):
            raise ValueError(f"test_drives: {drive} needs closed_loop true or false")
        if "models" not in entry:
            drive_models[drive] = every_pair
            continue
        if entry["closed_loop"]:
            raise ValueError(f"test_drives: {drive}: closed_loop drives run every test_models pair; remove `models`")
        pairs = [tuple(pair) for pair in entry["models"] or []]
        if not pairs or len(set(pairs)) != len(pairs) or set(pairs) - set(every_pair):
            raise ValueError(f"test_drives: {drive}: models must be a non-empty list of distinct test_models pairs: {pairs}")
        drive_models[drive] = pairs
    return drive_models


def dose_reference_selection(headline_selections) -> str | None:
    """The headline pick the dose arms are compared with, or None without a headline pick."""
    return next((selection for selection in DOSE_REFERENCE_SELECTIONS if selection in headline_selections), None)


def dose_reference_note(dose_percents, reference_selection) -> str:
    """The sentence that goes with every dose arm minus headline number: what else differs besides the real snow."""
    doses = " / ".join(f"{dose:g} %" for dose in sorted(dose_percents))
    difference = (f"differ in the {doses} real snow; both checkpoints were picked on real snow validation"
                  if reference_selection == DOSE_REFERENCE_SELECTIONS[0]
                  else f"differ in the {doses} real snow AND in how the checkpoint was picked")
    return f"Reference: the headline's {reference_selection} pick. The dose arm and the headline {difference}."
