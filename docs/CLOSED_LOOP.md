# Run the closed loop

Back to the [README](../README.md). Training comes first: see [REPRODUCING](REPRODUCING.md).

## Requirements

- Linux x86_64 with an NVIDIA GPU. The minimum GPU memory was not measured.
- `uv`, `git`, `git-lfs`, `curl`, `bwrap`, `tar`, `sha256sum` and a C compiler. Docker is not needed.
- A work folder given as an absolute path. A scene-building GPU step is refused when its disk has less than 30 GiB free ([config](../configs/closed_loop.yaml)).

## Install

From the repository root:

```bash
export BOREAS_CL_ROOT=/path/to/work   # absolute
bash scripts/setup/alpasim_env.sh     # AlpaSim, NuRec, road-grip patch
bash scripts/setup/ncore_env.sh
bash scripts/setup/detector_env.sh
HF_HOME="$BOREAS_CL_ROOT/cache/hf" bash scripts/setup/policy_env.sh "$BOREAS_CL_ROOT"
bash scripts/setup/driver_env.sh
```

`alpasim_env.sh` downloads NVIDIA's NuRec images; their licence terms apply to you.

## Inputs

1. `data/processed/segments.json`: steps 1 and 2 of [REPRODUCING](REPRODUCING.md).
2. Your trained models. Adapters are not published, so copy your own:

   ```bash
   mkdir -p "$BOREAS_CL_ROOT/models"
   cp -R outputs/train/. "$BOREAS_CL_ROOT/models/"
   ```

   Each `models/<run_key>/` needs `selected.json` and the checkpoints it names.
3. For the planted-car scenes, a donor car in `$BOREAS_CL_ROOT/donor_car/` (see below). Mine is not published.

## Build one scene

A validation drive, without the planted-car scenes:

```bash
bash scripts/sim/host/build_scene.sh --recording 2021-11-02-11-16 --start-us 1635866499499365 --name clear_val --stop-after with_cars_export
```

Add `--dry-run` to list the steps. Scenes are written to `$BOREAS_CL_ROOT/builds/clear_val/scenes/{no_cars,with_cars}/`.

## Cut your own donor car

Pick a track id by the rule in the comment above `hazards.donor_car` in [closed_loop.yaml](../configs/closed_loop.yaml).

```bash
$BOREAS_CL_ROOT/venv_alpasim/bin/python scripts/sim/plant_car.py $BOREAS_CL_ROOT/builds/clear_val/scenes/with_cars $BOREAS_CL_ROOT/donor_car --export-donor <TRACK_ID>
sha256sum $BOREAS_CL_ROOT/donor_car/donor.ply
```

Put that hash in `hazards.donor_car.sha256` in `configs/closed_loop.yaml`. Then run `sha256sum configs/closed_loop.yaml` and put the result under `"closed_loop.yaml"` in [frozen_settings.json](../configs/frozen_settings.json), and commit:

```bash
git add configs/closed_loop.yaml configs/frozen_settings.json && git commit -m "Use my own donor car"
```

Build the scene again without `--stop-after`. Planted-car results with your own donor car will not match the published rows bit for bit.

## Run one policy

```bash
bash scripts/sim/host/policy_sim.sh $BOREAS_CL_ROOT/builds/clear_val/scenes/with_cars first_run policy.yaml
```

`policy.yaml` has `checkpoint_dir`, `run_key`, `selection`, `rig_from_ego` and an optional `session_seed`. `rig_from_ego` is a 4x4 identity matrix whose third row ends in `visual_check.ego_origin_height_above_road_m` from [data_prep.yaml](../configs/data_prep.yaml) (1.92). Output goes to `$BOREAS_CL_ROOT/runs/first_run`.

## Run the campaign

```bash
. scripts/sim/host/env.sh
PYTHONPATH=src $BOREAS_CL_ROOT/venv_ncore/bin/python -B scripts/sim/closed_loop_eval.py --mode test --root $BOREAS_CL_ROOT --dry-run
PYTHONPATH=src $BOREAS_CL_ROOT/venv_ncore/bin/python -B scripts/sim/closed_loop_eval.py --mode test --root $BOREAS_CL_ROOT --videos
```

Read the dry run first. For a validation drive instead, use `--mode rehearsal --recording <recording> --start-us <microseconds>`.

Test mode needs a clean git checkout and a `frozen_settings.json` that matches the configs. Do not edit, pull or commit while it runs. If it stops, run the same command again.

## Build the report

```bash
PYTHONPATH=src $BOREAS_CL_ROOT/venv_ncore/bin/python -B scripts/sim/closed_loop_report.py \
  --results $BOREAS_CL_ROOT/closed_loop_test/results/results.csv --output-dir $BOREAS_CL_ROOT/closed_loop_test/report
```

Published copies are in [results/closed_loop](../results/closed_loop/report.md). `--config-dir` reads the settings from another folder.

For the normal drive with 10 seeds per model and clip, see [CLOSED_LOOP_RUNS](CLOSED_LOOP_RUNS.md).
