#!/usr/bin/env bash
# Install the closed-loop simulator without Docker: AlpaSim at a pinned commit (with our road-grip patch) in
# venv_alpasim, and the NuRec renderer and tools images. Everything goes into BOREAS_CL_ROOT; safe to run again.
#   BOREAS_CL_ROOT=<work folder> bash scripts/setup/alpasim_env.sh
# Linux x86_64 with an NVIDIA GPU; needs bash, curl, git (with git-lfs for AlpaSim's data files), uv, bwrap, tar and a
# C compiler. The two images are about 8 and 15 GiB compressed.
set -euo pipefail

SETUP_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPO_DIR=$(cd "$SETUP_DIR/../.." && pwd)
. "$REPO_DIR/scripts/sim/host/env_alpasim.sh"

ALPASIM_REPO=https://github.com/NVlabs/alpasim
ALPASIM_COMMIT=8f5b8941db56cf3aaaa6bfdb5f5a565ed35fc90d
NUREC_TAG=26.10.00
PYTHON_VERSION=3.12.12
RUST_VERSION=1.101.0
USER_AGENT=boreas-cosmos-diffusion/0.1  # generic: no personal information in requests
ALPASIM_MEMBERS=(controller driver eval frame_quality grpc physics plugins runtime tools trafficsim utils utils_rs wizard)

for tool in curl git uv bwrap tar cc; do
  command -v "$tool" > /dev/null || { echo "ERROR: $tool is not on PATH" >&2; exit 1; }
done
# AlpaSim keeps data files in git-lfs; without it the clone holds only pointer files
git lfs version > /dev/null 2>&1 || { echo "ERROR: git-lfs is not installed (AlpaSim's clone needs it)" >&2; exit 1; }

# ---- AlpaSim at the pinned commit, with the road-grip patch ----
[ -d "$ROOT/alpasim/.git" ] || git clone --quiet "$ALPASIM_REPO" "$ROOT/alpasim"
git -C "$ROOT/alpasim" checkout --quiet "$ALPASIM_COMMIT"
# without the filters configured the checkout holds pointer files; both commands are safe to repeat
git -C "$ROOT/alpasim" lfs install --local
git -C "$ROOT/alpasim" lfs pull
PATCH=$REPO_DIR/scripts/sim/alpasim_patches/road_grip.patch
# a patch that reverses cleanly is already applied
git -C "$ROOT/alpasim" apply --reverse --check "$PATCH" 2> /dev/null || git -C "$ROOT/alpasim" apply "$PATCH"

# ---- Rust, for utils_rs ----
if [ ! -x "$CARGO_HOME/bin/cargo" ]; then
  curl --proto '=https' --tlsv1.2 -sSf -A "$USER_AGENT" https://sh.rustup.rs -o "$TMPDIR/rustup-init.sh"
  sh "$TMPDIR/rustup-init.sh" -y --no-modify-path --profile minimal --default-toolchain "$RUST_VERSION"
fi
"$CARGO_HOME/bin/rustup" toolchain install "$RUST_VERSION" --profile minimal
export RUSTUP_TOOLCHAIN=$RUST_VERSION

# ---- venv_alpasim: the pinned packages, then AlpaSim itself (it ships no lock file) ----
VENV=$ROOT/venv_alpasim
[ -x "$VENV/bin/python" ] || uv venv --no-config --python "$PYTHON_VERSION" "$VENV"
uv pip install --no-config --python "$VENV/bin/python" --no-deps -r "$REPO_DIR/env/alpasim-requirements.txt"
editables=()
for member in "${ALPASIM_MEMBERS[@]}"; do editables+=(-e "$ROOT/alpasim/src/$member"); done
uv pip install --no-config --python "$VENV/bin/python" --no-deps "${editables[@]}"
(cd "$ROOT/alpasim/src/grpc" && "$VENV/bin/compile-protos")
"$VENV/bin/python" -c "import alpasim_runtime, alpasim_grpc, alpasim_eval, alpasim_controller, alpasim_physics, \
alpasim_driver, alpasim_wizard, utils_rs, torch; print('IMPORTS OK', torch.__version__, torch.cuda.is_available())"

# ---- NuRec images, unpacked into plain folders ----
unpack() {  # unpack REPOSITORY FOLDER; the marker is written only after a complete unpack
  [ -f "$2/.unpacked-$NUREC_TAG" ] && return 0
  if [ -d "$2/rootfs" ]; then chmod -R u+w "$2/rootfs"; rm -rf "$2/rootfs"; fi  # half unpacked: start again
  uv run --no-config --no-project --python "$PYTHON_VERSION" python "$SETUP_DIR/unpack_image.py" "$1" "$NUREC_TAG" "$2"
  touch "$2/.unpacked-$NUREC_TAG"
}
unpack nvidia/nre/nurec-ga "$ROOT/renderer"
unpack nvidia/nre/nurec-tools-ga "$ROOT/nurec_tools"
echo "Done: $VENV, $ROOT/renderer, $ROOT/nurec_tools"
