#!/bin/bash
# Run AlpaSim on one reconstructed Boreas scene with the simulated car forced along the recorded drive for the whole clip.
# usage: replay_sim.sh SCENE_DIR RUN_NAME [extra wizard overrides]   (SCENE_DIR holds one .usdz)
# +vehicle=custom: AlpaSim's own example car, because our scenes carry no vehicle box.
# scene_score off: AlpaSim's overall score needs a road map, which our scenes do not have.
set -uo pipefail
HOST_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
. "$HOST_DIR/env_alpasim.sh"
SCENES=$1 RUN=$ROOT/runs/$2
LENGTH=$(bash "$HOST_DIR/rollout_length.sh" $ROOT/venv_alpasim/bin/python "$HOST_DIR/../../../configs/closed_loop.yaml") || exit 1
cd $ROOT/alpasim
# recorded route: our scenes have no road map. AlpaSim's own exp/sim/force_gt preset names a controller this version lacks, so its duration is set directly.
SDL_VIDEODRIVER=dummy $ROOT/venv_alpasim/bin/alpasim_wizard deploy=local topology=1gpu driver=manual wizard.log_dir=$RUN wizard.run_method=NONE \
  wizard.debug_flags.use_localhost=True wizard.external_services=null wizard.validate_mount_points=false scenes.local_usdz_dir=$SCENES \
  +cameras=1cam_1080 +vehicle=custom eval.scene_score.enabled=false runtime.simulation_config.route_generator_type=RECORDED runtime.simulation_config.force_gt_duration_us=20000000 \
  $LENGTH "${@:3}" || exit 1
sed -i 's/ego_mask_rig_config_id: .*/ego_mask_rig_config_id: null/' $RUN/generated-user-config-0.yaml
bash "$HOST_DIR/sim_run.sh" $RUN $SCENES
