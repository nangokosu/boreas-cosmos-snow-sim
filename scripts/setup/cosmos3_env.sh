#!/usr/bin/env bash
# Build the generator env (Cosmos3-Nano control transfer), separate from the repo and policy envs.
# Linux x86_64 with an NVIDIA GPU; needs bash, curl, git, tar, sha256sum.
#   bash scripts/setup/cosmos3_env.sh [prefix]     (default prefix: <repo>/.envs)
# Result: <prefix>/cosmos3-env and <prefix>/cosmos3-env-freeze.txt. Pass <prefix>/cosmos3-env/bin/python as
# --generator-python to `python -m boreas_cosmos_diffusion.transfer_client run`.
set -euo pipefail

UV_VERSION=0.12.4
UV_SHA256=c8c60f47e6f88d18dbf6f33d7279fb1fbf7ae76631768152cf5578c3d65729b4
PYTHON_VERSION=3.11
# diffusers commit that contains Cosmos3OmniModularPipeline.
DIFFUSERS_SHA=12d5c7a53a7c7673c07f834d7f4149973fe94455
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
# Versions recorded in the clip.json files of the generator preview renders; pyyaml was not recorded, so it takes the uv.lock version.
TORCH_PACKAGES=(torch==2.11.0 torchvision==0.26.0)
PACKAGES=(transformers==5.25.1 accelerate==1.16.0 av==18.1.1 imageio==2.38.2 imageio-ffmpeg==0.8.2
          huggingface_hub==2.5.0 numpy==2.4.6 pillow==13.0.0 pyyaml==6.0.3)
USER_AGENT=boreas-cosmos-diffusion/0.1   # generic: no personal information in requests

[[ "$(uname -s)-$(uname -m)" == "Linux-x86_64" ]] || { echo "ERROR: Linux x86_64 only (pinned static binary)" >&2; exit 1; }
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PREFIX_ARGUMENT="${1:-$REPO_ROOT/.envs}"
mkdir -p "$PREFIX_ARGUMENT"
PREFIX="$(cd "$PREFIX_ARGUMENT" && pwd)"
ENV_PREFIX="$PREFIX/cosmos3-env"
mkdir -p "$PREFIX/bin"

# ---- uv, checksum-verified ----
UV_DIR="$PREFIX/bin/uv-$UV_VERSION"
UV="$UV_DIR/uv"
if [[ ! -x "$UV" ]]; then
    UV_ARCHIVE="uv-x86_64-unknown-linux-gnu.tar.gz"
    mkdir -p "$UV_DIR"
    curl -fsSL -A "$USER_AGENT" -o "$UV_DIR/$UV_ARCHIVE" \
        "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$UV_ARCHIVE"
    echo "$UV_SHA256  $UV_DIR/$UV_ARCHIVE" | sha256sum -c -
    tar -xzf "$UV_DIR/$UV_ARCHIVE" -C "$UV_DIR" --strip-components=1
    rm "${UV_DIR:?}/${UV_ARCHIVE:?}"
fi
export UV_CACHE_DIR="$PREFIX/cache/uv"
export UV_PYTHON_INSTALL_DIR="$PREFIX/python"
export UV_PYTHON_PREFERENCE=only-managed
export UV_LINK_MODE=copy

# ---- venv + packages ----
"$UV" venv --clear --python "$PYTHON_VERSION" "$ENV_PREFIX"
PIP=("$UV" pip install --python "$ENV_PREFIX/bin/python")
"${PIP[@]}" "${TORCH_PACKAGES[@]}" --index-url "$TORCH_INDEX_URL"
"${PIP[@]}" "git+https://github.com/huggingface/diffusers@$DIFFUSERS_SHA" "${PACKAGES[@]}"

# ---- import check and package list ----
"$ENV_PREFIX/bin/python" - <<'PYEOF'
import accelerate, av, diffusers, torch, transformers
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu available", torch.cuda.is_available())
print("diffusers", diffusers.__version__, "transformers", transformers.__version__, "accelerate", accelerate.__version__,
      "av", av.__version__)
from diffusers import Cosmos3OmniModularPipeline  # fails here if the pinned commit lacks the class
PYEOF
"$UV" pip freeze --python "$ENV_PREFIX/bin/python" > "$PREFIX/cosmos3-env-freeze.txt"
echo "diffusers_sha=$DIFFUSERS_SHA" >> "$PREFIX/cosmos3-env-freeze.txt"
echo "Done. Generator Python: $ENV_PREFIX/bin/python"
