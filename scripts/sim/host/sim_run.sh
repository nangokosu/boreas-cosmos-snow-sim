#!/bin/bash
# Run one AlpaSim simulation without Docker from the configs the wizard generated.
# usage: sim_run.sh RUN_DIR SCENE_DIR   (env: DRIVER_PYTHON = python of the driver's env, default the AlpaSim env)
# Services listen on 127.0.0.1 only and are all stopped when the runtime ends.
set -uo pipefail
HOST_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
. "$HOST_DIR/env_alpasim.sh"
RUN=$1 SCENES=$2; export SCENES
PY=$ROOT/venv_alpasim/bin/python; DRIVER_PYTHON=${DRIVER_PYTHON:-$PY}
export SDL_VIDEODRIVER=dummy WARP_CACHE_PATH=$ROOT/cache/warp OMP_NUM_THREADS=4
# the driver runs the code of this copy, not the one installed in its env (env.sh clears PYTHONPATH, so set it here)
CODE=$(cd "$HOST_DIR/../../.." && pwd)
DRIVER_PYTHONPATH=$CODE/scripts/sim/boreas_edge_driver:$CODE/scripts/sim:$CODE/src
mkdir -p $RUN/logs $RUN/controller $WARP_CACHE_PATH $ROOT/cache/route
port() { awk -v s="$1:" '$0==s{f=1} f&&/address/{sub(/.*:/,"");print;exit}' $RUN/generated-network-config.yaml; }
# the same paths the containers see, in a private view of /mnt
view=(bwrap --dev-bind / / --die-with-parent --tmpfs /mnt --ro-bind $SCENES /mnt/nre-data --bind $RUN /mnt/log_dir --bind $RUN /mnt/output
      --bind $RUN /mnt/array_job_dir --bind $RUN /mnt/config --bind $ROOT/cache/route /mnt/route --bind $WARP_CACHE_PATH /mnt/warp)
pids=()
start() { local name=$1; shift; "$@" > $RUN/logs/$name.log 2>&1 < /dev/null & pids+=($!); }
trap 'kill "${pids[@]}" 2>/dev/null; wait' EXIT
trap 'exit 143' TERM INT
cd $ROOT/alpasim
start renderer bash "$HOST_DIR/renderer.sh" serve-grpc --port=$(port renderer) --host=127.0.0.1 --egocar-hood-dir=/mnt/ego-hoods \
  --download-cache-dir /tmp/nre-cache-dir --cache-size=2 --max-workers=2 --enable-editing-actors
start driver "${view[@]}" env PYTHONPATH=$DRIVER_PYTHONPATH $DRIVER_PYTHON -m alpasim_driver.main --config-path=/mnt/output --config-name=driver-config.yaml host=127.0.0.1 port=$(port driver)
start physics "${view[@]}" $ROOT/venv_alpasim/bin/physics_server --host=127.0.0.1 --port=$(port physics) --use-ground-mesh=true --cache-size=2 --log-level=INFO
start controller "${view[@]}" $PY -m alpasim_controller.server --host=127.0.0.1 --port=$(port controller) --log_dir=/mnt/output/controller --log-level=INFO --config=/mnt/config/controller-config.yaml
(while sleep 2; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done > $RUN/logs/gpu_mib.txt) & pids+=($!)
"${view[@]}" $PY -m alpasim_runtime.simulate --user-config=/mnt/log_dir/generated-user-config-0.yaml \
  --network-config=/mnt/log_dir/generated-network-config.yaml --log-dir=/mnt/log_dir --log-level=INFO \
  --array-job-dir=/mnt/array_job_dir --eval-config=/mnt/log_dir/eval-config.yaml > $RUN/logs/runtime.log 2>&1 < /dev/null
code=$?; echo "SIM_EXIT $code peak_gpu_mib $(sort -n $RUN/logs/gpu_mib.txt | tail -1)" | tee $RUN/logs/exit.txt; exit $code
