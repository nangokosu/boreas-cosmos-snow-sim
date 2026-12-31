#!/usr/bin/env bash
# Build venv_ncore: Boreas-to-NCore conversion, scene building and the closed-loop campaign itself. Safe to run again.
#   BOREAS_CL_ROOT=<work folder> bash scripts/setup/ncore_env.sh
# Linux x86_64; needs uv. The NCore package is nvidia-ncore (the PyPI name "ncore" is an unrelated project).
set -euo pipefail

SETUP_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPO_DIR=$(cd "$SETUP_DIR/../.." && pwd)
. "$REPO_DIR/scripts/sim/host/env.sh"
PYTHON_VERSION=3.12.12

VENV=$ROOT/venv_ncore
[ -x "$VENV/bin/python" ] || uv venv --no-config --python "$PYTHON_VERSION" "$VENV"
uv pip install --no-config --python "$VENV/bin/python" --no-deps -r "$REPO_DIR/env/ncore-requirements.txt"
"$VENV/bin/python" -c "import ncore, pyboreas, av, cv2, yaml; print('IMPORTS OK')"
echo "Done: $VENV"
