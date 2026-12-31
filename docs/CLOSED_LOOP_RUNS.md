# Ten runs of the normal closed-loop drive

Back to the [README](../README.md). How to run the closed loop: [CLOSED_LOOP](CLOSED_LOOP.md).

A closed-loop run depends on the random seed of the model's sampling. So I ran the normal snow drive 10 times per model and clip, each run with its own seed. All three models use the same ten seeds. The scores are the three in the README:

- **Progress** (AlpaSim's score): the share of the human's full route covered when scoring ended.
- **Route completed †** (my own score, [code](../scripts/sim/closed_loop_metrics.py)): Did the car get through the first part safely? Share of a shorter route covered before it left the path or had a front or side collision. The finish line is where the human was halfway through the time after the model takes over, so a car at half the human's pace can still reach it.
- **Distance to path** (AlpaSim's score): the furthest the car got from the human's path.

† marks my own score. The margins of error are my calculation for all three.

## TL;DR

- On clip 1, mean progress is 97 % ± 4 % for No-snow, 61 % ± 9 % for sim2real and 31 % ± 5 % for sim2real + real snow.
- On clip 1, mean route completed † is 100 % ± 0 % for No-snow, 96 % ± 9 % for sim2real and 74 % ± 13 % for sim2real + real snow; on clip 2 every run is at 100 %.
- On clip 2, the mean progress of all three models rounds to 100 %, with margins of error of at most 1 %.
- On clip 1, by AlpaSim's scoring, No-snow reached 4 m from the path early in 0 of 10 runs, sim2real in 1 of 10 and sim2real + real snow in 10 of 10.
- These runs cover two clips of one drive, so they do not show which model is better in general.

## Figure

![Six panels of dots, one per run: progress, route completed † and distance to path for three models on two clips, with each mean and its 95 % margin of error. On clip 1, progress is highest for No-snow, lower for sim2real and lowest for sim2real + real snow. On clip 1, route completed † is 100 % in every No-snow run and all but one sim2real run, and is lowest and most spread out for sim2real + real snow. On clip 2, all runs are at 100 % route completed † and at or near 100 % progress, and the sim2real distances are widely spread.](media/closed_loop_runs.png)

## Per clip and model

For progress and distance to path, "Reached 4 m early" counts runs that got 4 m from the path before covering the full route, where AlpaSim's scoring stops, and "Ended by a contact" counts runs cut short by contact with another car before that. For route completed †, the same two columns count runs that left the path (more than 4 m) or had a front or side collision before the finish line.

| Clip | Model | Score | Mean ± margin of error | Median | Min to max | Reached 4 m early | Ended by a contact |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | No-snow | Progress | 97 % ± 4 % | 100 % | 82 % to 100 % | 0 of 10 | 3 of 10 |
| 1 | No-snow | Route completed † | 100 % ± 0 % | 100 % | 100 % to 100 % | 0 of 10 | 0 of 10 |
| 1 | No-snow | Distance to path | 4.1 m ± 0.5 m | 4.4 m | 2.8 m to 4.6 m | 0 of 10 | 3 of 10 |
| 1 | sim2real | Progress | 61 % ± 9 % | 64 % | 26 % to 76 % | 1 of 10 | 0 of 10 |
| 1 | sim2real | Route completed † | 96 % ± 9 % | 100 % | 62 % to 100 % | 1 of 10 | 0 of 10 |
| 1 | sim2real | Distance to path | 3.5 m ± 0.3 m | 3.5 m | 2.6 m to 4.0 m | 1 of 10 | 0 of 10 |
| 1 | sim2real + real snow | Progress | 31 % ± 5 % | 30 % | 22 % to 42 % | 10 of 10 | 0 of 10 |
| 1 | sim2real + real snow | Route completed † | 74 % ± 13 % | 72 % | 49 % to 100 % | 8 of 10 | 0 of 10 |
| 1 | sim2real + real snow | Distance to path | 4.0 m ± <0.1 m | 4.0 m | 4.0 m to 4.0 m | 10 of 10 | 0 of 10 |
| 2 | No-snow | Progress | 100 % ± 0 % | 100 % | 100 % to 100 % | 0 of 10 | 0 of 10 |
| 2 | No-snow | Route completed † | 100 % ± 0 % | 100 % | 100 % to 100 % | 0 of 10 | 0 of 10 |
| 2 | No-snow | Distance to path | 4.2 m ± 0.1 m | 4.2 m | 4.0 m to 4.4 m | 0 of 10 | 0 of 10 |
| 2 | sim2real | Progress | 100 % ± 1 % | 100 % | 98 % to 100 % | 0 of 10 | 0 of 10 |
| 2 | sim2real | Route completed † | 100 % ± 0 % | 100 % | 100 % to 100 % | 0 of 10 | 0 of 10 |
| 2 | sim2real | Distance to path | 3.1 m ± 1.1 m | 4.0 m | 0.1 m to 4.2 m | 0 of 10 | 0 of 10 |
| 2 | sim2real + real snow | Progress | 100 % ± 0 % | 100 % | 100 % to 100 % | 0 of 10 | 0 of 10 |
| 2 | sim2real + real snow | Route completed † | 100 % ± 0 % | 100 % | 100 % to 100 % | 0 of 10 | 0 of 10 |
| 2 | sim2real + real snow | Distance to path | 4.1 m ± 0.1 m | 4.1 m | 4.0 m to 4.3 m | 0 of 10 | 0 of 10 |

## All 60 runs

Each cell is progress, route completed †, then distance to path. **left early** and **contact** follow AlpaSim's rules, as in the progress and distance rows above, not the rules of route completed †. The raw rows are in [normal_drive_runs.csv](../results/closed_loop/normal_drive_runs.csv).

### Clip 1

| Run | Seed | No-snow | sim2real | sim2real + real snow |
| --- | --- | --- | --- | --- |
| 0 | 0 | 100.0 %, 100.0 %, 4.32 m | 59.6 %, 100.0 %, 3.32 m | 30.4 %, 72.1 %, 4.02 m (**left early**) |
| 1 | 200 | 100.0 %, 100.0 %, 4.41 m | 63.4 %, 100.0 %, 2.64 m | 41.7 %, 100.0 %, 4.01 m (**left early**) |
| 2 | 400 | 100.0 %, 100.0 %, 4.59 m | 60.4 %, 100.0 %, 3.21 m | 35.0 %, 86.3 %, 4.00 m (**left early**) |
| 3 | 600 | 100.0 %, 100.0 %, 4.48 m | 76.2 %, 100.0 %, 3.95 m | 26.7 %, 63.4 %, 4.02 m (**left early**) |
| 4 | 800 | 94.4 %, 100.0 %, 2.83 m (**contact**) | 69.0 %, 100.0 %, 3.57 m | 24.3 %, 56.6 %, 4.02 m (**left early**) |
| 5 | 1000 | 92.2 %, 100.0 %, 3.06 m (**contact**) | 62.6 %, 100.0 %, 3.77 m | 29.7 %, 71.5 %, 4.01 m (**left early**) |
| 6 | 1200 | 100.0 %, 100.0 %, 4.40 m | 64.2 %, 100.0 %, 3.44 m | 42.0 %, 100.0 %, 4.00 m (**left early**) |
| 7 | 1400 | 100.0 %, 100.0 %, 4.28 m | 66.3 %, 100.0 %, 3.25 m | 26.1 %, 60.1 %, 4.05 m (**left early**) |
| 8 | 1600 | 100.0 %, 100.0 %, 4.52 m | 64.1 %, 100.0 %, 3.99 m | 32.3 %, 78.8 %, 4.01 m (**left early**) |
| 9 | 1800 | 82.3 %, 100.0 %, 3.90 m (**contact**) | 26.3 %, 61.7 %, 4.02 m (**left early**) | 21.8 %, 49.3 %, 4.01 m (**left early**) |

### Clip 2

| Run | Seed | No-snow | sim2real | sim2real + real snow |
| --- | --- | --- | --- | --- |
| 0 | 0 | 100.0 %, 100.0 %, 4.16 m | 98.5 %, 100.0 %, 0.11 m | 100.0 %, 100.0 %, 4.05 m |
| 1 | 200 | 100.0 %, 100.0 %, 4.26 m | 100.0 %, 100.0 %, 4.16 m | 100.0 %, 100.0 %, 4.08 m |
| 2 | 400 | 100.0 %, 100.0 %, 4.03 m | 100.0 %, 100.0 %, 4.14 m | 100.0 %, 100.0 %, 4.04 m |
| 3 | 600 | 100.0 %, 100.0 %, 4.01 m | 100.0 %, 100.0 %, 4.15 m | 100.0 %, 100.0 %, 4.32 m |
| 4 | 800 | 100.0 %, 100.0 %, 4.03 m | 100.0 %, 100.0 %, 2.71 m | 100.0 %, 100.0 %, 4.19 m |
| 5 | 1000 | 100.0 %, 100.0 %, 4.04 m | 98.1 %, 100.0 %, 1.09 m | 100.0 %, 100.0 %, 4.13 m |
| 6 | 1200 | 100.0 %, 100.0 %, 4.32 m | 100.0 %, 100.0 %, 2.01 m | 100.0 %, 100.0 %, 4.07 m |
| 7 | 1400 | 100.0 %, 100.0 %, 4.37 m | 100.0 %, 100.0 %, 4.10 m | 100.0 %, 100.0 %, 4.02 m |
| 8 | 1600 | 100.0 %, 100.0 %, 4.19 m | 100.0 %, 100.0 %, 4.02 m | 100.0 %, 100.0 %, 4.16 m |
| 9 | 1800 | 100.0 %, 100.0 %, 4.36 m | 100.0 %, 100.0 %, 4.06 m | 100.0 %, 100.0 %, 4.08 m |

## How the margin of error is calculated

The margin of error (MOE) is half the width of the 95 % Student t interval of the mean:

MOE = t × SD / √n

SD is the sample standard deviation of the runs, n is the number of runs, and t = 2.262 for n = 10 at 95 %. One cell, worked through (the script computes it from unrounded values):

sim2real, clip 1, progress: mean = 61.220 %, SD = 13.173 %, n = 10, t = 2.262, MOE = t × SD / √n = 9.424 %

Limits of this number:

- It covers seed-to-seed variation on these two clips only. It says nothing about other roads, other days or other training seeds.
- It assumes a roughly bell-shaped spread. The sim2real distances on clip 2 are not: six runs lie between 4.02 and 4.16 m, and four are spread between 0.11 and 2.71 m. Read the median and the range there.
- The 96 % ± 9 % route completed † of sim2real on clip 1 comes from one run at 61.7 % and nine at 100 %. Read the median and the range there.
- Every clip 2 run is at 100 % route completed †, so there this score cannot separate the models.
- Route completed † does not show mistakes made after the finish line. On clip 1, runs 1 and 6 of sim2real + real snow score 100 % although they are marked **left early**. No-snow run 4 had a front contact and still scores 100 %; runs 5 and 9 were contacts from behind, which this score never counts.
- A mean plus its MOE can pass 100 % progress or route completed †, although no run can.
- ± 0 % does not mean certainty. Here, for progress and route completed †, it means all ten runs gave the same value, 100 %, the highest a run can get.
- Distance to path is squeezed near 4 m, because scoring stops once the car is that far from the path.
- A distance above 4 m with 100 % progress means the car drove on past the end of the recorded path.
- AlpaSim's scoring, behind progress and distance to path, also stops at any contact with another car, being hit from behind included. The other cars replay their recorded paths and do not react. A run that had already reached 4 m is counted under "Reached 4 m early", not under contact. Route completed † does not count being hit from behind.

## Which run is in the videos

Run 0 (seed 0) of each model and clip is the run in the videos. It has the same progress, route completed † and distance as the `normal` row in [results.csv](../results/closed_loop/results.csv). Only the normal drive has 10 runs; the other scenarios have one.

## Rebuild

The table and figure, from the published runs, in the Python environment of [REPRODUCING](REPRODUCING.md):

```bash
.venv/bin/python scripts/plot_closed_loop_runs.py
```

It rewrites `docs/media/closed_loop_runs.png` and prints the tables of this page.

The runs themselves need the built scenes and the trained adapters. Neither is published, so you have to make your own:

1. Run the [closed-loop campaign](CLOSED_LOOP.md#run-the-campaign) first. The repeats reuse its scenes.
2. In `configs/repeat_runs.yaml`, set `published_results` to the absolute path of your own `$BOREAS_CL_ROOT/closed_loop_test/results/results.csv`. The script stops when a seed-0 run does not give the values in that file, and your own models are not expected to give mine.
3. Run the repeats and summarise them:

```bash
. scripts/sim/host/env.sh
PYTHONPATH=src $BOREAS_CL_ROOT/venv_ncore/bin/python -B scripts/sim/repeat_runs.py --root $BOREAS_CL_ROOT --dry-run
PYTHONPATH=src $BOREAS_CL_ROOT/venv_ncore/bin/python -B scripts/sim/repeat_runs.py --root $BOREAS_CL_ROOT
PYTHONPATH=src $BOREAS_CL_ROOT/venv_ncore/bin/python -B scripts/sim/repeat_summary.py --root $BOREAS_CL_ROOT
```

If the run stops, the same command resumes it. To draw your own runs:

```bash
.venv/bin/python scripts/plot_closed_loop_runs.py --runs-csv $BOREAS_CL_ROOT/repeat_runs/results/results.csv --output my_runs.png
```
