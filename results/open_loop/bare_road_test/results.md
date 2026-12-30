# Results

This was the first snow test. The snow test drive was changed after the open-loop scores of 2021-02-02-14-07 were seen, because its road is bare. The later test, on 2021-01-26-11-22, is in [../results.md](../results.md); both results are published.

Test matrix complete: True. One training seed per model: training-seed variance is not measured.

Baseline = `stage1`, headline = `sim-adj`, unadjusted = `sim` (configs/eval.yaml). Every snow row carries its recording's tags (snowing is not snow on ground).

## Falsification rule (pre-committed)

Verdict (val_sim pick, zero real snow): FALSIFIED (2021-02-02-14-07 test_heldout_segment: inconclusive vs baseline, 2021-02-02-14-07 test_train_segment: inconclusive vs baseline; snow path error).

## Snow gain (falsification basis)

| error axis | test segment | variant (experiment/selection/test run) | tags | value [95% CI] | pace ratio (path rows) |
|---|---|---|---|---|---|
| path | test_heldout_segment | sim-adj-real10/val_real/2021-02-02-14-07 | Overcast;Snow;Loop | -0.003 [-0.017, 0.011] | 0.977 |
| path | test_heldout_segment | sim-adj/val_sim/2021-02-02-14-07 | Overcast;Snow;Loop | -0.001 [-0.002, 0.001] | 0.974 |
| path | test_train_segment | sim-adj-real10/val_real/2021-02-02-14-07 | Overcast;Snow;Loop | 0.004 [-0.001, 0.010] | 0.972 |
| path | test_train_segment | sim-adj/val_sim/2021-02-02-14-07 | Overcast;Snow;Loop | 0.004 [-0.001, 0.009] | 0.969 |
| total | test_heldout_segment | sim-adj-real10/val_real/2021-02-02-14-07 | Overcast;Snow;Loop | -0.025 [-0.036, -0.010] |  |
| total | test_heldout_segment | sim-adj/val_sim/2021-02-02-14-07 | Overcast;Snow;Loop | -0.026 [-0.053, -0.003] |  |
| total | test_train_segment | sim-adj-real10/val_real/2021-02-02-14-07 | Overcast;Snow;Loop | -0.028 [-0.041, -0.015] |  |
| total | test_train_segment | sim-adj/val_sim/2021-02-02-14-07 | Overcast;Snow;Loop | -0.042 [-0.057, -0.026] |  |
| lateral | test_heldout_segment | sim-adj-real10/val_real/2021-02-02-14-07 | Overcast;Snow;Loop | -0.002 [-0.012, 0.007] |  |
| lateral | test_heldout_segment | sim-adj/val_sim/2021-02-02-14-07 | Overcast;Snow;Loop | -0.001 [-0.003, -0.000] |  |
| lateral | test_train_segment | sim-adj-real10/val_real/2021-02-02-14-07 | Overcast;Snow;Loop | 0.001 [-0.002, 0.004] |  |
| lateral | test_train_segment | sim-adj/val_sim/2021-02-02-14-07 | Overcast;Snow;Loop | 0.000 [-0.002, 0.003] |  |
| longitudinal | test_heldout_segment | sim-adj-real10/val_real/2021-02-02-14-07 | Overcast;Snow;Loop | -0.024 [-0.035, -0.009] |  |
| longitudinal | test_heldout_segment | sim-adj/val_sim/2021-02-02-14-07 | Overcast;Snow;Loop | -0.027 [-0.055, -0.003] |  |
| longitudinal | test_train_segment | sim-adj-real10/val_real/2021-02-02-14-07 | Overcast;Snow;Loop | -0.030 [-0.043, -0.017] |  |
| longitudinal | test_train_segment | sim-adj/val_sim/2021-02-02-14-07 | Overcast;Snow;Loop | -0.044 [-0.060, -0.029] |  |

_`test_heldout_segment` is mostly the train segment's streets driven the opposite way: a direction/viewpoint test, not an unseen place._

_One training seed per model: training-seed variance is not measured._


## Path error, pace ratio and ADE per test cell

| run_key / selection | test segment | test run | weather | tags | path_error | pace_ratio | path frames | ADE | lateral | longitudinal | ADE / ADE_cv |
|---|---|---|---|---|---|---|---|---|---|---|---|
| shared/stage1/s1000 / val_clear | test_heldout_segment | 2021-02-02-14-07 | snow | Overcast;Snow;Loop | 0.046 | 0.983 | 262 | 0.150 | 0.028 | 0.142 | 0.408 |
| snow/sim-adj-real10/s1000 / val_real | test_heldout_segment | 2021-02-02-14-07 | snow | Overcast;Snow;Loop | 0.049 | 0.977 | 262 | 0.175 | 0.031 | 0.166 | 0.475 |
| snow/sim-adj/s1000 / val_sim | test_heldout_segment | 2021-02-02-14-07 | snow | Overcast;Snow;Loop | 0.046 | 0.974 | 262 | 0.176 | 0.029 | 0.169 | 0.480 |
| shared/stage1/s1000 / val_clear | test_heldout_segment | 2021-09-02-11-42 | clear | Sun;Loop | 0.014 | 0.967 | 30 | 0.272 | 0.015 | 0.270 | 0.462 |
| shared/stage1/s1000 / val_clear | test_train_segment | 2021-02-02-14-07 | snow | Overcast;Snow;Loop | 0.058 | 0.981 | 2410 | 0.190 | 0.054 | 0.167 | 0.331 |
| snow/sim-adj-real10/s1000 / val_real | test_train_segment | 2021-02-02-14-07 | snow | Overcast;Snow;Loop | 0.054 | 0.972 | 2410 | 0.218 | 0.054 | 0.197 | 0.379 |
| snow/sim-adj/s1000 / val_sim | test_train_segment | 2021-02-02-14-07 | snow | Overcast;Snow;Loop | 0.054 | 0.969 | 2410 | 0.232 | 0.054 | 0.212 | 0.404 |
| shared/stage1/s1000 / val_clear | test_train_segment | 2021-09-02-11-42 | clear | Sun;Loop | 0.064 | 0.988 | 1333 | 0.207 | 0.070 | 0.173 | 0.278 |
| constant_velocity (reference) | test_heldout_segment | 2021-02-02-14-07 | snow | Overcast;Snow;Loop | 0.100 | 1.033 | 262 | 0.367 | 0.057 | 0.347 | 1.000 |
| constant_velocity (reference) | test_heldout_segment | 2021-09-02-11-42 | clear | Sun;Loop | 0.021 | 0.902 | 30 | 0.589 | 0.023 | 0.588 | 1.000 |
| constant_velocity (reference) | test_train_segment | 2021-02-02-14-07 | snow | Overcast;Snow;Loop | 0.313 | 0.993 | 2410 | 0.575 | 0.268 | 0.396 | 1.000 |
| constant_velocity (reference) | test_train_segment | 2021-09-02-11-42 | clear | Sun;Loop | 0.307 | 0.997 | 1333 | 0.744 | 0.301 | 0.553 | 1.000 |


## Forgetting and snow-specific gain

Clear regression (clear-cell ADE minus baseline):

Not in the test matrix (configs/eval.yaml test_models, test_drives).

Snow-specific gain:

Not in the test matrix (configs/eval.yaml test_models, test_drives).

## Segment penalty

| error axis | test segment | variant (experiment/selection/test run) | tags | value [95% CI] | pace ratio (path rows) |
|---|---|---|---|---|---|
| path | test_heldout_segment | sim-adj-real10/val_real/2021-02-02-14-07 | Overcast;Snow;Loop | -0.005 [-0.036, 0.019] | test_heldout_segment 0.977, test_train_segment 0.972 |
| path | test_heldout_segment | sim-adj/val_sim/2021-02-02-14-07 | Overcast;Snow;Loop | -0.007 [-0.038, 0.008] | test_heldout_segment 0.974, test_train_segment 0.969 |
| path | test_heldout_segment | stage1/val_clear/2021-02-02-14-07 | Overcast;Snow;Loop | -0.012 [-0.043, 0.004] | test_heldout_segment 0.983, test_train_segment 0.981 |
| total | test_heldout_segment | sim-adj-real10/val_real/2021-02-02-14-07 | Overcast;Snow;Loop | -0.044 [-0.170, 0.098] |  |
| total | test_heldout_segment | sim-adj/val_sim/2021-02-02-14-07 | Overcast;Snow;Loop | -0.056 [-0.191, 0.095] |  |
| total | test_heldout_segment | stage1/val_clear/2021-02-02-14-07 | Overcast;Snow;Loop | -0.041 [-0.155, 0.090] |  |
| lateral | test_heldout_segment | sim-adj-real10/val_real/2021-02-02-14-07 | Overcast;Snow;Loop | -0.023 [-0.053, 0.010] |  |
| lateral | test_heldout_segment | sim-adj/val_sim/2021-02-02-14-07 | Overcast;Snow;Loop | -0.025 [-0.054, 0.005] |  |
| lateral | test_heldout_segment | stage1/val_clear/2021-02-02-14-07 | Overcast;Snow;Loop | -0.026 [-0.054, 0.003] |  |
| longitudinal | test_heldout_segment | sim-adj-real10/val_real/2021-02-02-14-07 | Overcast;Snow;Loop | -0.031 [-0.151, 0.108] |  |
| longitudinal | test_heldout_segment | sim-adj/val_sim/2021-02-02-14-07 | Overcast;Snow;Loop | -0.043 [-0.171, 0.106] |  |
| longitudinal | test_heldout_segment | stage1/val_clear/2021-02-02-14-07 | Overcast;Snow;Loop | -0.025 [-0.132, 0.107] |  |

_`test_heldout_segment` is mostly the train segment's streets driven the opposite way: a direction/viewpoint test, not an unseen place._

_One training seed per model: training-seed variance is not measured._


## sim vs sim-adj

Not in the test matrix (configs/eval.yaml test_models, test_drives).

## simval vs realval (val_sim pick minus val_real pick)

Not in the test matrix (configs/eval.yaml test_models, test_drives).

## Dose response

Reference: the headline's val_sim pick. The dose arm and the headline differ in the 10 % real snow AND in how the checkpoint was picked.

| error axis | test segment | variant (experiment/selection/test run) | tags | value [95% CI] | pace ratio (path rows) |
|---|---|---|---|---|---|
| path | test_heldout_segment | sim-adj-real10/val_real/2021-02-02-14-07 | Overcast;Snow;Loop | -0.002 [-0.014, 0.010] | 0.977 |
| path | test_train_segment | sim-adj-real10/val_real/2021-02-02-14-07 | Overcast;Snow;Loop | -0.000 [-0.003, 0.002] | 0.972 |
| total | test_heldout_segment | sim-adj-real10/val_real/2021-02-02-14-07 | Overcast;Snow;Loop | 0.002 [-0.016, 0.016] |  |
| total | test_train_segment | sim-adj-real10/val_real/2021-02-02-14-07 | Overcast;Snow;Loop | 0.014 [0.005, 0.022] |  |
| lateral | test_heldout_segment | sim-adj-real10/val_real/2021-02-02-14-07 | Overcast;Snow;Loop | -0.001 [-0.010, 0.008] |  |
| lateral | test_train_segment | sim-adj-real10/val_real/2021-02-02-14-07 | Overcast;Snow;Loop | 0.001 [-0.002, 0.003] |  |
| longitudinal | test_heldout_segment | sim-adj-real10/val_real/2021-02-02-14-07 | Overcast;Snow;Loop | 0.003 [-0.016, 0.021] |  |
| longitudinal | test_train_segment | sim-adj-real10/val_real/2021-02-02-14-07 | Overcast;Snow;Loop | 0.014 [0.005, 0.023] |  |

_`test_heldout_segment` is mostly the train segment's streets driven the opposite way: a direction/viewpoint test, not an unseen place._

_One training seed per model: training-seed variance is not measured._


Only one dose was tested, so there is no dose curve.

## Embedding probe

No data yet.

## Caveats

- `test_heldout_segment` is mostly the train segment's streets driven in the opposite direction (out-and-back route): it tests direction/viewpoint transfer, not an unseen place. This applies to every `test_heldout_segment` number.
- No real-only arm: the dose arms show real data on top of synthetic only; dose is confounded with sampling share.
- All results are open-loop and camera-only.
- 2021-01-26-11-22 is not tested in this evaluation: no snow recording has a held-out-segment row only.
- Thin real snow: `snow_train` = 1 recording, `snow_val` = 1, snow test = 1; the snow test has no snow-on-road recording (2021-02-02-14-07 has snow beside the road and none on it).
- Stage 2 has no clear replay: forgetting is neither measured on test nor prevented.
