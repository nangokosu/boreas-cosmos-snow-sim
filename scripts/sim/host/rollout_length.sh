#!/bin/bash
# AlpaSim overrides for the rollout length, read from configs/closed_loop.yaml: closed_loop_eval counts the driver's
# queries (its seed spacing) from the same two keys.
# usage: rollout_length.sh PYTHON CLOSED_LOOP_YAML
"$1" -B -c '
import sys, yaml
config = yaml.safe_load(open(sys.argv[1]))
step_s = config["closed_loop_eval"]["control_step_s"]
# 1000000: microseconds per second
print("runtime.simulation_config.n_sim_steps=%d runtime.simulation_config.control_timestep_us=%d"
      % (round(config["ncore"]["clip_duration_s"] / step_s), round(step_s * 1000000)))
' "$2"
