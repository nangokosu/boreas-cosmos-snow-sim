#!/bin/bash
# Reconstruct one converted clip with NuRec, no Docker, no online logger.
# usage: recon.sh CLIP_NAME RUN_NAME [extra hydra overrides]; output renderer/tmp/RUN_NAME, log runs/RUN_NAME/train.log
# needs the clip's .aux.* label files beside its manifest (ncore-aux-data)
# env RECON_CONFIG overrides the NuRec config name (default apps/AV/NV/3dgut_static.yaml); env RECON_VALID_METHOD overrides valid_measurements_method (default EGO); env RECON_NCORE_DIR overrides the folder holding the converted clips (default $ROOT/ncore).
# firing_patterns off: Boreas stores only returning lidar beams, so NuRec cannot recover the pattern; it is only needed to simulate a lidar, which our camera-only policy never uses.
set -uo pipefail
ROOT=${BOREAS_CL_ROOT:?set BOREAS_CL_ROOT to the closed-loop work folder}
HOST_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
CLIP=$1 NAME=$2; shift 2
RUN=$ROOT/runs/$NAME; mkdir -p $RUN
(while sleep 5; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done > $RUN/gpu_mib.txt) & sampler=$!
trap 'kill $sampler 2>/dev/null' EXIT
start=$(date +%s)
SCENES=${RECON_NCORE_DIR:-$ROOT/ncore} bash "$HOST_DIR/renderer.sh" --config-name=${RECON_CONFIG:-apps/AV/NV/3dgut_static.yaml} logger=dummy \
  dataset.path=/mnt/nre-data/$CLIP/$CLIP.json out_dir=/tmp/$NAME \
  dataset.lidar_ray_mode=unstructured dataset.use_real_lidar_rays=true \
  "dataset.lidar_unstructured_fov_vert_deg=[-25.0,15.0]" dataset.valid_measurements_method=${RECON_VALID_METHOD:-EGO} \
  model.renderer.lidar_unstructured=true \
  checkpoint.artifact.enabled=true checkpoint.artifact.mesh.generic.enabled=true checkpoint.artifact.mesh.ground.enabled=true \
  +checkpoint.artifact.firing_patterns.enabled=false \
  "$@" > $RUN/train.log 2>&1 < /dev/null
code=$?
echo "RECON_EXIT $code elapsed_s $(( $(date +%s) - start )) peak_gpu_mib $(sort -n $RUN/gpu_mib.txt | tail -1)" | tee $RUN/exit.txt
exit $code
