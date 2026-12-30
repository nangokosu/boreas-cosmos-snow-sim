# Results

Test matrix complete: True. One training seed per model: training-seed variance is not measured.

Baseline = `stage1`, headline = `sim-adj`, unadjusted = `sim` (configs/eval.yaml). Every snow row carries its recording's tags (snowing is not snow on ground).

## Falsification rule (pre-committed)

The snow test drive was changed after the open-loop scores of 2021-02-02-14-07 were seen, because its road is bare. The rule for the held-out segment alone was fixed after those scores were seen and before any score on this drive existed.

Verdict (val_sim pick, zero real snow): FALSIFIED (2021-01-26-11-22 test_heldout_segment: inconclusive vs baseline; snow path error). Flag: not conclusive, true only for these pieces (3 episodes).

## Snow gain (falsification basis)

Same-day: the real-dose arms trained on the train segment of the snow test recording.

| error axis | test segment | variant (experiment/selection/test run) | tags | value [95% CI] | pace ratio (path rows) |
|---|---|---|---|---|---|
| path | test_heldout_segment | sim-adj-real10/val_real/2021-01-26-11-22 | Overcast;Snow;Snowing;Loop | -0.003 [-0.006, 0.002] | 0.982 |
| path | test_heldout_segment | sim-adj/val_sim/2021-01-26-11-22 | Overcast;Snow;Snowing;Loop | 0.004 [-0.001, 0.013] | 0.982 |
| total | test_heldout_segment | sim-adj-real10/val_real/2021-01-26-11-22 | Overcast;Snow;Snowing;Loop | -0.003 [-0.022, 0.030] |  |
| total | test_heldout_segment | sim-adj/val_sim/2021-01-26-11-22 | Overcast;Snow;Snowing;Loop | -0.005 [-0.073, 0.047] |  |
| lateral | test_heldout_segment | sim-adj-real10/val_real/2021-01-26-11-22 | Overcast;Snow;Snowing;Loop | -0.003 [-0.005, -0.000] |  |
| lateral | test_heldout_segment | sim-adj/val_sim/2021-01-26-11-22 | Overcast;Snow;Snowing;Loop | 0.002 [-0.003, 0.013] |  |
| longitudinal | test_heldout_segment | sim-adj-real10/val_real/2021-01-26-11-22 | Overcast;Snow;Snowing;Loop | -0.002 [-0.022, 0.034] |  |
| longitudinal | test_heldout_segment | sim-adj/val_sim/2021-01-26-11-22 | Overcast;Snow;Snowing;Loop | -0.006 [-0.076, 0.045] |  |

_`test_heldout_segment` is mostly the train segment's streets driven the opposite way: a direction/viewpoint test, not an unseen place._

_One training seed per model: training-seed variance is not measured._


## Path error, pace ratio and ADE per test cell

Same-day: the real-dose arms trained on the train segment of the snow test recording.

| run_key / selection | test segment | test run | weather | tags | path_error | pace_ratio | path frames | ADE | lateral | longitudinal | ADE / ADE_cv |
|---|---|---|---|---|---|---|---|---|---|---|---|
| shared/stage1/s1000 / val_clear | test_heldout_segment | 2021-01-26-11-22 | snow | Overcast;Snow;Snowing;Loop | 0.044 | 0.985 | 305 | 0.213 | 0.047 | 0.202 | 0.544 |
| snow/sim-adj-real10/s1000 / val_real | test_heldout_segment | 2021-01-26-11-22 | snow | Overcast;Snow;Snowing;Loop | 0.047 | 0.982 | 305 | 0.216 | 0.050 | 0.203 | 0.551 |
| snow/sim-adj/s1000 / val_sim | test_heldout_segment | 2021-01-26-11-22 | snow | Overcast;Snow;Snowing;Loop | 0.040 | 0.982 | 305 | 0.218 | 0.044 | 0.207 | 0.555 |
| shared/stage1/s1000 / val_clear | test_heldout_segment | 2021-09-02-11-42 | clear | Sun;Loop | 0.014 | 0.967 | 30 | 0.272 | 0.015 | 0.270 | 0.462 |
| shared/stage1/s1000 / val_clear | test_train_segment | 2021-09-02-11-42 | clear | Sun;Loop | 0.064 | 0.988 | 1333 | 0.207 | 0.070 | 0.173 | 0.278 |
| constant_velocity (reference) | test_heldout_segment | 2021-01-26-11-22 | snow | Overcast;Snow;Snowing;Loop | 0.114 | 0.997 | 305 | 0.392 | 0.129 | 0.338 | 1.000 |
| constant_velocity (reference) | test_heldout_segment | 2021-09-02-11-42 | clear | Sun;Loop | 0.021 | 0.902 | 30 | 0.589 | 0.023 | 0.588 | 1.000 |
| constant_velocity (reference) | test_train_segment | 2021-09-02-11-42 | clear | Sun;Loop | 0.307 | 0.997 | 1333 | 0.744 | 0.301 | 0.553 | 1.000 |


## Forgetting and snow-specific gain

Clear regression (clear-cell ADE minus baseline):

Not in the test matrix (configs/eval.yaml test_models, test_drives).

Snow-specific gain:

Not in the test matrix (configs/eval.yaml test_models, test_drives).

## Segment penalty

Not computed: no snow drive is tested on both segments.

## sim vs sim-adj

Not in the test matrix (configs/eval.yaml test_models, test_drives).

## simval vs realval (val_sim pick minus val_real pick)

Not in the test matrix (configs/eval.yaml test_models, test_drives).

## Dose response

Reference: the headline's val_sim pick. The dose arm and the headline differ in the 10 % real snow AND in how the checkpoint was picked.

Same-day: the real-dose arms trained on the train segment of the snow test recording.

| error axis | test segment | variant (experiment/selection/test run) | tags | value [95% CI] | pace ratio (path rows) |
|---|---|---|---|---|---|
| path | test_heldout_segment | sim-adj-real10/val_real/2021-01-26-11-22 | Overcast;Snow;Snowing;Loop | -0.007 [-0.018, 0.003] | 0.982 |
| total | test_heldout_segment | sim-adj-real10/val_real/2021-01-26-11-22 | Overcast;Snow;Snowing;Loop | 0.002 [-0.043, 0.063] |  |
| lateral | test_heldout_segment | sim-adj-real10/val_real/2021-01-26-11-22 | Overcast;Snow;Snowing;Loop | -0.005 [-0.018, 0.001] |  |
| longitudinal | test_heldout_segment | sim-adj-real10/val_real/2021-01-26-11-22 | Overcast;Snow;Snowing;Loop | 0.004 [-0.046, 0.066] |  |

_`test_heldout_segment` is mostly the train segment's streets driven the opposite way: a direction/viewpoint test, not an unseen place._

_One training seed per model: training-seed variance is not measured._


Only one dose was tested, so there is no dose curve.

## Embedding probe

No data yet.

## Caveats

- `test_heldout_segment` is mostly the train segment's streets driven in the opposite direction (out-and-back route): it tests direction/viewpoint transfer, not an unseen place. This applies to every `test_heldout_segment` number.
- No real-only arm: the dose arms show real data on top of synthetic only; dose is confounded with sampling share.
- All results are open-loop and camera-only.
- The 2021-01-26-11-22 held-out-segment row is the only snow test and the basis of the verdict; snow/sim-adj-real10/s1000 trained on the train segment of the same recording, the same day (`snow_train`). The snow_ind prompts in use were written without seeing this recording.
- Thin real snow: `snow_train` = 1 recording, `snow_val` = 1, snow test = 1.
- Stage 2 has no clear replay: forgetting is neither measured on test nor prevented.
