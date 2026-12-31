#!/bin/bash
# Run AlpaSim on one reconstructed scene with our policy (driver=boreas_edge) driving after the preset's 2.2 s warm-up.
# usage: policy_sim.sh SCENE_DIR RUN_NAME POLICY_YAML [extra wizard overrides]   (SCENE_DIR holds one .usdz; COMPOSE_ONLY=1 stops after the configs)
# +vehicle=custom: AlpaSim's own example car, because our scenes carry no vehicle box.
# scene_score off: AlpaSim's overall score needs a road map, which our scenes do not have.
set -uo pipefail
HOST_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
. "$HOST_DIR/env_alpasim.sh"
SCENES=$1 RUN=$ROOT/runs/$2 POLICY=$(readlink -f "$3")
export DRIVER_PYTHON=$ROOT/venv_driver/bin/python HF_HUB_OFFLINE=1
# one rollout per run folder: the driver refuses a used record, and failing here saves the model load
[ -e $RUN/driver_out/queries.npz ] && { echo "$RUN/driver_out holds an earlier rollout; use a new RUN_NAME" >&2; exit 1; }
mkdir -p $RUN
# the driver reads this per-run copy: the given policy settings plus this run's output_dir
{ cat "$POLICY" && echo "output_dir: $RUN/driver_out"; } > $RUN/policy.yaml || exit 1
LENGTH=$(bash "$HOST_DIR/rollout_length.sh" $ROOT/venv_alpasim/bin/python "$HOST_DIR/../../../configs/closed_loop.yaml") || exit 1
cd $ROOT/alpasim
# the wizard runs in the driver env: only that env has our plugin (and it includes venv_alpasim's packages).
# recorded route: our scenes have no road map. No retries: one driver server serves one rollout.
CODE=$(cd "$HOST_DIR/../../.." && pwd)
PYTHONPATH=$CODE/scripts/sim/boreas_edge_driver:$CODE/scripts/sim:$CODE/src SDL_VIDEODRIVER=dummy $DRIVER_PYTHON -m alpasim_wizard deploy=local topology=1gpu driver=boreas_edge driver.model.checkpoint_path=$RUN/policy.yaml \
  wizard.log_dir=$RUN wizard.run_method=NONE wizard.debug_flags.use_localhost=True wizard.external_services=null \
  wizard.validate_mount_points=false scenes.local_usdz_dir=$SCENES runtime.max_rollout_retries=0 \
  +vehicle=custom eval.scene_score.enabled=false runtime.simulation_config.route_generator_type=RECORDED \
  $LENGTH "${@:4}" || exit 1
sed -i 's/ego_mask_rig_config_id: .*/ego_mask_rig_config_id: null/' $RUN/generated-user-config-0.yaml
[ -n "${COMPOSE_ONLY:-}" ] && exit 0
bash "$HOST_DIR/sim_run.sh" $RUN $SCENES
