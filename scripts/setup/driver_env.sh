#!/usr/bin/env bash
# Build venv_driver, the environment our policy drives from: the AlpaSim and policy environments laid over each other
# plus our driver plugin, and download the base model for offline use. Run alpasim_env.sh and policy_env.sh first:
#   HF_HOME="$BOREAS_CL_ROOT/cache/hf" bash scripts/setup/policy_env.sh "$BOREAS_CL_ROOT"
#   BOREAS_CL_ROOT=<work folder> bash scripts/setup/driver_env.sh
# Run it again after moving the repository: the environment points at its src/.
set -euo pipefail

SETUP_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPO_DIR=$(cd "$SETUP_DIR/../.." && pwd)
. "$REPO_DIR/scripts/sim/host/env.sh"
PYTHON_VERSION=3.12.12

# policy_env.sh names the policy environment alpamayo-env; the closed-loop scripts call it venv
[ -e "$ROOT/venv" ] || [ ! -d "$ROOT/alpamayo-env" ] || ln -s alpamayo-env "$ROOT/venv"
ALPASIM_PACKAGES=$ROOT/venv_alpasim/lib/python3.12/site-packages
POLICY_PACKAGES=$ROOT/venv/lib/python3.12/site-packages
for folder in "$ALPASIM_PACKAGES" "$POLICY_PACKAGES"; do
  [ -d "$folder" ] || { echo "ERROR: $folder is missing: run alpasim_env.sh and policy_env.sh first" >&2; exit 1; }
done

VENV=$ROOT/venv_driver
[ -x "$VENV/bin/python" ] || uv venv --no-config --python "$PYTHON_VERSION" "$VENV"
uv pip install --no-config --python "$VENV/bin/python" --no-deps -e "$REPO_DIR/scripts/sim/boreas_edge_driver"
# order matters: where both environments hold a package, AlpaSim's version wins
printf "import site; site.addsitedir('%s')\n" "$ALPASIM_PACKAGES" "$POLICY_PACKAGES" > "$VENV/lib/python3.12/site-packages/zz_overlay.pth"
echo "$REPO_DIR/src" >> "$VENV/lib/python3.12/site-packages/zz_overlay.pth"

"$VENV/bin/python" "$SETUP_DIR/download_model.py"  # policy runs are offline (HF_HUB_OFFLINE=1)
echo "Done: $VENV"
