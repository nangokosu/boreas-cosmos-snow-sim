#!/usr/bin/env bash
# Build the policy env (training, selection, evaluation) and download the base checkpoint.
# Linux x86_64 with an NVIDIA GPU; needs bash, curl, git, tar, sha256sum.
#   bash scripts/setup/policy_env.sh [prefix]     (default prefix: <repo>/.envs)
# Result: <prefix>/alpamayo-env (Python 3.12 with the recipe's locked torch 2.8.0 / transformers 5.17.0 / deepspeed 0.19.1),
# the recipe checkout in <prefix>/alpamayo-recipes, and a package list in <prefix>/alpamayo-env-freeze.txt.
# The checkpoint goes to the Hugging Face cache ($HF_HOME, or its default). INSTALL_FLASH=1 also builds flash-attn.
set -euo pipefail

UV_VERSION=0.12.4
UV_SHA256=c8c60f47e6f88d18dbf6f33d7279fb1fbf7ae76631768152cf5578c3d65729b4
PYTHON_VERSION=3.12                 # recipe pyproject: requires-python ==3.12.*
RECIPES_REPO_URL=https://github.com/NVlabs/alpamayo-recipes
RECIPES_SHA=f8528d43ed1433b9a4d09d547facfe371f1ed527
RECIPE_SUBDIR=recipes/alpamayo2edge_sft
MODEL_REPO=nvidia/Alpamayo2-Edge
MODEL_REVISION=b92b6aa326bd3e2235db28f248ad5a30b5890e64
INSTALL_FLASH=${INSTALL_FLASH:-0}   # flash-attn builds from source (slow); without it the model runs on sdpa
# A system CUDA 12.8 toolkit is used if present (deepspeed needs nvcc); otherwise conda-forge via a pinned micromamba.
SYSTEM_CUDA_CANDIDATES=(/usr/local/cuda-12.8 /usr/local/cuda)
MICROMAMBA_VERSION=2.10.0-0
MICROMAMBA_SHA256=701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd
CUDA_TOOLKIT_SPECS=("cuda-version=12.8" "cuda-nvcc=12.8" "cuda-cudart-dev=12.8")
USER_AGENT=boreas-cosmos-diffusion/0.1   # generic: no personal information in requests

[[ "$(uname -s)-$(uname -m)" == "Linux-x86_64" ]] || { echo "ERROR: Linux x86_64 only (pinned static binaries)" >&2; exit 1; }
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PREFIX_ARGUMENT="${1:-$REPO_ROOT/.envs}"
mkdir -p "$PREFIX_ARGUMENT"
PREFIX="$(cd "$PREFIX_ARGUMENT" && pwd)"
ENV_PREFIX="$PREFIX/alpamayo-env"
RECIPES_DIR="$PREFIX/alpamayo-recipes"
REQUIREMENTS_FILE="$REPO_ROOT/env/alpamayo-requirements.txt"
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
export HF_HUB_USER_AGENT_ORIGIN="$USER_AGENT"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN   # the checkpoint is not gated: download anonymously

# ---- recipe checkout at the pinned commit ----
[[ -d "$RECIPES_DIR/.git" ]] || git clone --quiet "$RECIPES_REPO_URL" "$RECIPES_DIR"
git -C "$RECIPES_DIR" fetch --quiet origin "$RECIPES_SHA" || true
git -C "$RECIPES_DIR" checkout --quiet "$RECIPES_SHA"
test "$(git -C "$RECIPES_DIR" rev-parse HEAD)" = "$RECIPES_SHA"

# ---- env from the recipe's uv.lock ----
export UV_PROJECT_ENVIRONMENT="$ENV_PREFIX"
"$UV" venv --clear --python "$PYTHON_VERSION" "$ENV_PREFIX"
cd "$RECIPES_DIR/$RECIPE_SUBDIR"
"$UV" sync --locked
"$UV" pip install --python "$ENV_PREFIX/bin/python" -r "$REQUIREMENTS_FILE"

# ---- CUDA 12.8 toolkit for deepspeed (CUDA_HOME) ----
CUDA_HOME_FOUND=""
for cuda_candidate in "${SYSTEM_CUDA_CANDIDATES[@]}"; do
    if [[ -x "$cuda_candidate/bin/nvcc" && "$("$cuda_candidate/bin/nvcc" --version)" == *"release 12.8"* ]]; then
        CUDA_HOME_FOUND="$cuda_candidate"; break
    fi
done
if [[ -z "$CUDA_HOME_FOUND" ]]; then
    CUDA_PREFIX="$PREFIX/boreas-cuda-12.8"   # own name: removed below, so never a system toolkit folder
    CUDA_MARKER="$CUDA_PREFIX/.toolkit-ready"
    if [[ ! -f "$CUDA_MARKER" ]]; then
        MICROMAMBA="$PREFIX/bin/micromamba-$MICROMAMBA_VERSION"
        if [[ ! -x "$MICROMAMBA" ]]; then
            curl -fsSL -A "$USER_AGENT" -o "$MICROMAMBA.partial" \
                "https://github.com/mamba-org/micromamba-releases/releases/download/$MICROMAMBA_VERSION/micromamba-linux-64"
            echo "$MICROMAMBA_SHA256  $MICROMAMBA.partial" | sha256sum -c -
            chmod +x "$MICROMAMBA.partial"; mv "$MICROMAMBA.partial" "$MICROMAMBA"
        fi
        export MAMBA_ROOT_PREFIX="$PREFIX/cache/micromamba"
        rm -rf "${CUDA_PREFIX:?}"   # a half-built toolkit left by an interrupted run
        "$MICROMAMBA" create --yes --quiet --prefix "$CUDA_PREFIX" --channel conda-forge --override-channels \
            "${CUDA_TOOLKIT_SPECS[@]}"
        # conda-forge keeps headers/libs under targets/x86_64-linux; deepspeed expects $CUDA_HOME/{include,lib64}.
        # Link the children into the (possibly existing) dirs; never `ln -sfn` over a directory (it would nest inside it).
        mkdir -p "$CUDA_PREFIX/include" "$CUDA_PREFIX/lib64"
        cp -asn "$CUDA_PREFIX/targets/x86_64-linux/include/." "$CUDA_PREFIX/include/"
        cp -asn "$CUDA_PREFIX/targets/x86_64-linux/lib/." "$CUDA_PREFIX/lib64/"
        # Fail before the marker is written if the files deepspeed needs are missing.
        [[ -e "$CUDA_PREFIX/include/cuda_runtime.h" ]] || { echo "ERROR: cuda_runtime.h missing under $CUDA_PREFIX" >&2; exit 1; }
        [[ -e "$CUDA_PREFIX/lib64/libcudart.so" ]] || { echo "ERROR: libcudart.so missing under $CUDA_PREFIX" >&2; exit 1; }
        touch "$CUDA_MARKER"
    fi
    CUDA_HOME_FOUND="$CUDA_PREFIX"
fi
export CUDA_HOME="$CUDA_HOME_FOUND"
export PATH="$CUDA_HOME/bin:$PATH"
nvcc_banner="$(nvcc --version)"
[[ "$nvcc_banner" == *"release 12.8"* ]] || { echo "ERROR: nvcc under $CUDA_HOME is not CUDA 12.8" >&2; exit 1; }

if [[ "$INSTALL_FLASH" == "1" ]]; then
    "$UV" sync --locked --inexact --extra flash || echo "WARNING: flash-attn install failed; the model falls back to sdpa"
fi

# ---- checkpoint at the pinned revision ----
"$ENV_PREFIX/bin/python" -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$MODEL_REPO', revision='$MODEL_REVISION'))
"

# ---- import check ----
"$ENV_PREFIX/bin/python" - <<'PYEOF'
import torch, transformers, deepspeed
import alpamayo2_edge, alpamayo2edge_sft
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu available", torch.cuda.is_available(),
      "transformers", transformers.__version__, "deepspeed", deepspeed.__version__)
PYEOF
"$UV" pip freeze --python "$ENV_PREFIX/bin/python" > "$PREFIX/alpamayo-env-freeze.txt"
printf 'recipes_sha=%s\nmodel_revision=%s\n' "$RECIPES_SHA" "$MODEL_REVISION" >> "$PREFIX/alpamayo-env-freeze.txt"

echo "Done. Run the pipeline stages with: PYTHONPATH=$REPO_ROOT/src CUDA_HOME=$CUDA_HOME $ENV_PREFIX/bin/python -m boreas_cosmos_diffusion.run --runs '*'"
