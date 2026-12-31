#!/bin/bash
# Build all scenes of one validation clip. usage: BOREAS_CL_ROOT=<work folder> build_scene.sh --recording R --start-us T --name NAME [build_scene.py options]
set -euo pipefail
HOST_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
. "$HOST_DIR/env.sh"
CODE=$(cd "$HOST_DIR/../../.." && pwd)
export PYTHONPATH=$CODE/src:$CODE/scripts/sim:$HOST_DIR PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec "$ROOT/venv_ncore/bin/python" "$CODE/scripts/sim/build_scene.py" --root "$ROOT" "$@"
