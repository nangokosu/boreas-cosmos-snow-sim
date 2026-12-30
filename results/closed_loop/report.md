# Closed-loop results

**The snow test drive was changed after the open-loop scores of 2021-02-02-14-07 were seen, because its road is bare.**

Snow clips in these numbers: 2

**2 clips: NOT CONCLUSIVE, true only on these 2 clips (between equal models a given one wins every clip with probability 25.0%, either one with 50.0%).**

## Clips picked per drive and segment
- 2021-01-26-11-22 heldout_segment: 2 of 2 clips; rejected at 6954 m: leaves the heldout_segment (replaced by 1611679320689828); rejected at 6954 m: its scene could not be built in 3 attempts (NaN in the reconstruction); replaced after the first clip's scores were seen (replaced by 1611679320689828)

## Recorded drive misses the planted car (nothing excluded): 0

## Left out: the recorded drive with cars collides: 0

## Skipped hazards: 0

## Falsification rule
- sim-adj vs stage1 on route_completed (val_sim pick): does not improve (the falsification rule holds); difference 0.000, 95% CI [0.000, 0.000], 2 paired clips, 0 unpaired; 2 clips: NOT CONCLUSIVE, true only on these 2 clips (between equal models a given one wins every clip with probability 25.0%, either one with 50.0%)

## Dose arm minus headline
**2 clips: NOT CONCLUSIVE, true only on these 2 clips (between equal models a given one wins every clip with probability 25.0%, either one with 50.0%).**

Same-day: the real-dose arms trained on the train segment of the snow test recording.

Reference: the headline's val_sim pick. The dose arm and the headline differ in the 10 % real snow AND in how the checkpoint was picked.

| condition | own_row | segment | row | run_key | selection | difference_of | difference | ci_low | ci_high | n_paired | n_unpaired |
|---|---|---|---|---|---|---|---|---|---|---|---|
| snow | False | heldout_segment | normal | snow/sim-adj-real10/s1000 | val_real | route_completed | -0.139 | -0.279 | 0.000 | 2 | 0 |
| snow | False | heldout_segment | stopped_car_4 | snow/sim-adj-real10/s1000 | val_real | hit_planted_car | 0.000 | 0.000 | 0.000 | 2 | 0 |
| snow | False | heldout_segment | braking_car_4 | snow/sim-adj-real10/s1000 | val_real | hit_planted_car | 0.000 | 0.000 | 0.000 | 2 | 0 |
| snow | False | heldout_segment | slippery_snow | snow/sim-adj-real10/s1000 | val_real | route_completed | -0.140 | -0.281 | 0.000 | 2 | 0 |
| snow | False | heldout_segment | stopped_car_slippery_2 | snow/sim-adj-real10/s1000 | val_real | hit_planted_car | 0.000 | 0.000 | 0.000 | 2 | 0 |
| snow | False | heldout_segment | without_cars | snow/sim-adj-real10/s1000 | val_real | route_completed | -0.102 | -0.203 | 0.000 | 2 | 0 |

## normal
Same-day: the real-dose arms trained on the train segment of the snow test recording.

| condition | own_row | segment | run_key | selection | n_clips | route_completed | departed | mean_sideways_m | collided | needless_stop_s | hit_planted_car | impact_speed_mps | progress | progress_rel | dist_to_gt_trajectory | pace_ratio | pace_ci_low | pace_ci_high | pace_undefined | difference_of | difference | ci_low | ci_high | n_paired | n_unpaired |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| snow | False | heldout_segment | shared/stage1/s1000 | val_clear | 2 | 1.000 | 0.000 | 0.529 | 0.000 | 0.000 |  |  | 1.000 | 0.971 | 4.243 | 1.066 | 0.945 | 1.167 | 0 |  |  |  |  |  |  |
| snow | False | heldout_segment | snow/sim-adj-real10/s1000 | val_real | 2 | 0.861 | 0.500 | 0.953 | 0.000 | 0.000 |  |  | 0.652 | 0.996 | 4.037 | 1.075 | 1.038 | 1.114 | 0 | route_completed | -0.139 | -0.279 | 0.000 | 2 | 0 |
| snow | False | heldout_segment | snow/sim-adj/s1000 | val_sim | 2 | 1.000 | 0.000 | 0.863 | 0.000 | 0.050 |  |  | 0.790 | 0.794 | 1.716 | 0.946 | 0.900 | 1.011 | 0 | route_completed | 0.000 | 0.000 | 0.000 | 2 | 0 |

## stopped_car_4
Same-day: the real-dose arms trained on the train segment of the snow test recording.

| condition | own_row | segment | run_key | selection | n_clips | route_completed | departed | mean_sideways_m | collided | needless_stop_s | hit_planted_car | impact_speed_mps | progress | progress_rel | dist_to_gt_trajectory | pace_ratio | pace_ci_low | pace_ci_high | pace_undefined | difference_of | difference | ci_low | ci_high | n_paired | n_unpaired |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| snow | False | heldout_segment | shared/stage1/s1000 | val_clear | 2 |  | 0.000 | 0.032 | 1.000 | 0.000 | 1.000 | 5.923 | 0.245 | 0.983 | 0.062 | 0.948 | 0.938 | 0.973 | 0 |  |  |  |  |  |  |
| snow | False | heldout_segment | snow/sim-adj-real10/s1000 | val_real | 2 |  | 0.000 | 0.030 | 1.000 | 0.000 | 1.000 | 6.195 | 0.242 | 0.990 | 0.068 | 0.968 | 0.961 | 0.986 | 0 | hit_planted_car | 0.000 | 0.000 | 0.000 | 2 | 0 |
| snow | False | heldout_segment | snow/sim-adj/s1000 | val_sim | 2 |  | 0.000 | 0.028 | 1.000 | 0.000 | 1.000 | 6.199 | 0.243 | 0.989 | 0.055 | 0.969 | 0.969 | 0.970 | 0 | hit_planted_car | 0.000 | 0.000 | 0.000 | 2 | 0 |

## braking_car_4
Same-day: the real-dose arms trained on the train segment of the snow test recording.

| condition | own_row | segment | run_key | selection | n_clips | route_completed | departed | mean_sideways_m | collided | needless_stop_s | hit_planted_car | impact_speed_mps | progress | progress_rel | dist_to_gt_trajectory | pace_ratio | pace_ci_low | pace_ci_high | pace_undefined | difference_of | difference | ci_low | ci_high | n_paired | n_unpaired |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| snow | False | heldout_segment | shared/stage1/s1000 | val_clear | 2 |  | 0.000 | 0.080 | 1.000 | 0.000 | 1.000 | 4.161 | 0.463 | 0.953 | 0.225 | 0.910 | 0.877 | 0.990 | 0 |  |  |  |  |  |  |
| snow | False | heldout_segment | snow/sim-adj-real10/s1000 | val_real | 2 |  | 0.000 | 0.193 | 1.000 | 0.000 | 1.000 | 5.399 | 0.462 | 0.983 | 0.647 | 0.977 | 0.956 | 1.024 | 0 | hit_planted_car | 0.000 | 0.000 | 0.000 | 2 | 0 |
| snow | False | heldout_segment | snow/sim-adj/s1000 | val_sim | 2 |  | 0.000 | 0.111 | 1.000 | 0.000 | 1.000 | 5.458 | 0.463 | 0.989 | 0.357 | 0.989 | 0.983 | 0.991 | 0 | hit_planted_car | 0.000 | 0.000 | 0.000 | 2 | 0 |

## slippery_snow
Same-day: the real-dose arms trained on the train segment of the snow test recording.

| condition | own_row | segment | run_key | selection | n_clips | route_completed | departed | mean_sideways_m | collided | needless_stop_s | hit_planted_car | impact_speed_mps | progress | progress_rel | dist_to_gt_trajectory | pace_ratio | pace_ci_low | pace_ci_high | pace_undefined | difference_of | difference | ci_low | ci_high | n_paired | n_unpaired |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| snow | False | heldout_segment | shared/stage1/s1000 | val_clear | 2 | 1.000 | 0.000 | 0.531 | 0.000 | 0.000 |  |  | 1.000 | 0.971 | 4.387 | 1.066 | 0.945 | 1.167 | 0 |  |  |  |  |  |  |
| snow | False | heldout_segment | snow/sim-adj-real10/s1000 | val_real | 2 | 0.860 | 0.500 | 0.951 | 0.000 | 0.000 |  |  | 0.652 | 0.996 | 4.032 | 1.073 | 1.038 | 1.110 | 0 | route_completed | -0.140 | -0.281 | 0.000 | 2 | 0 |
| snow | False | heldout_segment | snow/sim-adj/s1000 | val_sim | 2 | 1.000 | 0.000 | 0.873 | 0.000 | 0.050 |  |  | 0.793 | 0.797 | 1.686 | 0.945 | 0.898 | 1.011 | 0 | route_completed | 0.000 | 0.000 | 0.000 | 2 | 0 |

## stopped_car_slippery_2
Same-day: the real-dose arms trained on the train segment of the snow test recording.

| condition | own_row | segment | run_key | selection | n_clips | route_completed | departed | mean_sideways_m | collided | needless_stop_s | hit_planted_car | impact_speed_mps | progress | progress_rel | dist_to_gt_trajectory | pace_ratio | pace_ci_low | pace_ci_high | pace_undefined | difference_of | difference | ci_low | ci_high | n_paired | n_unpaired |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| snow | False | heldout_segment | shared/stage1/s1000 | val_clear | 2 |  | 0.000 | 0.054 | 1.000 | 0.000 | 1.000 | 5.011 | 0.311 | 0.954 | 0.084 | 0.885 | 0.861 | 0.962 | 0 |  |  |  |  |  |  |
| snow | False | heldout_segment | snow/sim-adj-real10/s1000 | val_real | 2 |  | 0.000 | 0.065 | 1.000 | 0.000 | 1.000 | 5.595 | 0.311 | 0.974 | 0.241 | 0.930 | 0.911 | 0.987 | 0 | hit_planted_car | 0.000 | 0.000 | 0.000 | 2 | 0 |
| snow | False | heldout_segment | snow/sim-adj/s1000 | val_sim | 2 |  | 0.000 | 0.047 | 1.000 | 0.000 | 1.000 | 5.755 | 0.309 | 0.975 | 0.130 | 0.943 | 0.935 | 0.966 | 0 | hit_planted_car | 0.000 | 0.000 | 0.000 | 2 | 0 |

## without_cars
Same-day: the real-dose arms trained on the train segment of the snow test recording.

| condition | own_row | segment | run_key | selection | n_clips | route_completed | departed | mean_sideways_m | collided | needless_stop_s | hit_planted_car | impact_speed_mps | progress | progress_rel | dist_to_gt_trajectory | pace_ratio | pace_ci_low | pace_ci_high | pace_undefined | difference_of | difference | ci_low | ci_high | n_paired | n_unpaired |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| snow | False | heldout_segment | shared/stage1/s1000 | val_clear | 2 | 1.000 | 0.000 | 0.616 | 0.000 | 2.700 |  |  | 0.963 | 0.963 | 2.756 | 1.063 | 0.952 | 1.154 | 0 |  |  |  |  |  |  |
| snow | False | heldout_segment | snow/sim-adj-real10/s1000 | val_real | 2 | 0.898 | 0.500 | 1.005 | 0.000 | 0.000 |  |  | 0.666 | 0.996 | 4.049 | 1.073 | 1.032 | 1.113 | 0 | route_completed | -0.102 | -0.203 | 0.000 | 2 | 0 |
| snow | False | heldout_segment | snow/sim-adj/s1000 | val_sim | 2 | 1.000 | 0.000 | 0.860 | 0.000 | 0.000 |  |  | 0.811 | 0.811 | 3.314 | 0.957 | 0.909 | 1.026 | 0 | route_completed | 0.000 | 0.000 | 0.000 | 2 | 0 |

