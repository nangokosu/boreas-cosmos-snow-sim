# Reproduce training and open-loop results

Back to the [README](../README.md). Closed loop has its own [guide](CLOSED_LOOP.md).

## Requirements

- Python 3.11 and [uv](https://docs.astral.sh/uv/); `aws` CLI on `PATH` (downloads are anonymous).
- Steps 7, 11 and 13 need Linux x86_64 with an NVIDIA GPU. Their setup scripts also need `bash`, `curl`, `git`, `tar` and `sha256sum`. A training smoke run peaked at 19465 MiB of GPU memory ([note](../configs/train.yaml)); the need of the other GPU steps was not measured.
- Disk: camera images are streamed in batches, resized and deleted. Estimated raw camera size per recording is in [sequence_weather.csv](../data/sequence_weather.csv). The total disk need of the whole chain was not measured.

```bash
git clone https://github.com/nangokosu/boreas-comsos-snow-sim.git
cd boreas-comsos-snow-sim
uv venv -p python3.11 && uv sync --extra dev
source .venv/bin/activate
export PYTHONPATH=src
```

Run everything from the repository root. Recording roles are in [splits.yaml](../configs/splits.yaml).

## Data

**1. Poses and calibration** (writes `data/raw/boreas/`). Step 2 reads every recording listed in `splits.yaml`, so fetch them all:

```bash
python -m boreas_cosmos_diffusion.download --poses-and-calib \
  2021-04-08-12-44 2021-05-06-13-19 2021-05-13-16-11 2021-06-03-16-00 2021-06-17-17-52 2021-09-07-09-35 \
  2021-11-02-11-16 2021-10-15-12-35 2021-10-22-11-36 2021-11-23-14-27 2021-01-26-11-22 2020-12-01-13-26 \
  2021-09-02-11-42 2021-02-02-14-07 2021-04-29-15-55 2021-07-20-17-33
```

**2. Road segments** (writes `data/processed/segments.json`):

```bash
python -m boreas_cosmos_diffusion.segments
```

**3. Labels** (writes `episodes.csv`, `labels.npz` and `frame_lists/` in `data/processed/`):

```bash
python -m boreas_cosmos_diffusion.data_prep --stage labels --roles clear_train clear_val snow_synth_source snow_train snow_val
```

**4. Camera frames** (writes `data/processed/frames/`; the synthesis sources are fetched by step 7):

```bash
for recording in 2021-04-08-12-44 2021-05-06-13-19 2021-05-13-16-11 2021-06-03-16-00 2021-06-17-17-52 2021-09-07-09-35 \
  2021-11-02-11-16 2021-01-26-11-22 2020-12-01-13-26; do
  python -m boreas_cosmos_diffusion.download --stream-frames "$recording" --timestamps-file "data/processed/frame_lists/$recording.npy"
done
```

**5. Check the labels** (axis checks, top-down waypoint plots and a segment map in `outputs/visual_check/`):

```bash
python -m boreas_cosmos_diffusion.visual_check
```

## Synthetic snow

**6. Plan the clips** (writes `data/processed/synthetic/plan.json`):

```bash
python -m boreas_cosmos_diffusion.synthesize plan --processed-root data/processed
```

**7. Render with Cosmos3-Nano** (GPU):

```bash
bash scripts/setup/cosmos3_env.sh
python -m boreas_cosmos_diffusion.transfer_client run --plan data/processed/synthetic/plan.json \
  --synthesis-root data/processed/synthetic --generator-python .envs/cosmos3-env/bin/python
```

**8. Assemble the training data** (writes `trainval/`, `synthetic/frames/` and `episodes_all.csv`):

```bash
python -m boreas_cosmos_diffusion.data_prep --stage assemble
```

**9. Optional: scan for the bonnet artefact.** The 73 rejected clips are already listed in [synthetic.yaml](../configs/synthetic.yaml). If you change that list, run step 8 again.

```bash
python scripts/hood_artifact_scan.py
python scripts/hood_review_sheets.py
python scripts/hood_rejected_clips.py --clips data/processed/synthetic/clips.csv
```

**10. Splits** (writes `outputs/splits.json` and `outputs/test_sets.json`):

```bash
python -m boreas_cosmos_diffusion.splits
```

## Training

**11. Train and select checkpoints** (GPU; writes `outputs/train/<run_key>/` and `outputs/val_scores.csv`):

```bash
bash scripts/setup/policy_env.sh
CUDA_HOME=<path printed by policy_env.sh> .envs/alpamayo-env/bin/python -m boreas_cosmos_diffusion.run --runs '*'
```

Training resumes from the newest complete checkpoint. Add `--dry-run` to list the commands first.

## Test set and results

**12. Build the test set in its own folder**, after step 10. `data/processed/test` must be a link or not exist: move a real directory there away first.

```bash
mkdir -p data/test_build && cp data/processed/segments.json data/test_build/
python -m boreas_cosmos_diffusion.data_prep --stage labels --roles test --recordings 2021-09-02-11-42 2021-01-26-11-22 --processed-root data/test_build
for recording in 2021-09-02-11-42 2021-01-26-11-22; do
  python -m boreas_cosmos_diffusion.download --stream-frames "$recording" --timestamps-file "data/test_build/frame_lists/$recording.npy" --frames-root data/test_build/frames
done
python -m boreas_cosmos_diffusion.data_prep --stage assemble --real-only --processed-root data/test_build
ln -sfn ../test_build/test data/processed/test
python -m boreas_cosmos_diffusion.splits --test-sets-only --episodes-csv data/test_build/episodes.csv --output-dir outputs
```

Running step 10 again overwrites `test_sets.json` with no test episodes. If you do, run the last command above again.

**13. Evaluate** (GPU; writes `outputs/metrics.csv` and `outputs/eval_frames/`):

```bash
.envs/alpamayo-env/bin/python -m boreas_cosmos_diffusion.eval --runs '*'
```

**14. Intervals and differences:**

```bash
python -m boreas_cosmos_diffusion.derived_metrics
```

**15. Report** (writes `outputs/report/`):

```bash
python -m boreas_cosmos_diffusion.report --splits-json outputs/splits.json --episodes-csv data/processed/episodes_all.csv
```

Published copies are in [results/open_loop](../results/open_loop/results.md). The [first-test-drive results](../results/open_loop/bare_road_test/results.md) need a different `test_drives` setting in [eval.yaml](../configs/eval.yaml).
