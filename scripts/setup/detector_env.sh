#!/usr/bin/env bash
# Build venv_detect (CenterPoint car detection on lidar) and download its pinned weights. Safe to run again.
#   BOREAS_CL_ROOT=<work folder> bash scripts/setup/detector_env.sh
# Linux x86_64 with an NVIDIA GPU; needs curl, sha256sum and uv. The smoke test at the end uses the GPU.
set -euo pipefail

SETUP_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
REPO_DIR=$(cd "$SETUP_DIR/../.." && pwd)
. "$REPO_DIR/scripts/sim/host/env.sh"
export TRITON_HOME=$ROOT/cache

PYTHON_VERSION=3.11
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
# must equal car_detection.weights_revision in configs/closed_loop.yaml (detect_vehicles.py checks it)
WEIGHTS_REVISION=9562be6b9543edf831e9a96c30ea5027d4a8918a
WEIGHTS_SHA256=fc0760c7a81bf1f231945236d78514dcfa9c4fc2f6e6a4d0d9e68c22b6c06df3
WEIGHTS_URL=https://huggingface.co/torch-pointcloud/centerpoint-voxel0075.nuscenes.mmdet3d/resolve/$WEIGHTS_REVISION/model.safetensors
USER_AGENT=boreas-cosmos-diffusion/0.1  # generic: no personal information in requests

VENV=$ROOT/venv_detect
[ -x "$VENV/bin/python" ] || uv venv --no-config --python "$PYTHON_VERSION" "$VENV"
uv pip install --no-config --python "$VENV/bin/python" --no-deps --index-url "$TORCH_INDEX_URL" \
  --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match -r "$REPO_DIR/env/detector-requirements.txt"

WEIGHTS=$ROOT/cache/centerpoint/$WEIGHTS_REVISION/model.safetensors  # where build_scene.py looks for them
if [ ! -f "$WEIGHTS" ]; then
  mkdir -p "$(dirname "$WEIGHTS")"
  curl -fsSL -A "$USER_AGENT" -o "$WEIGHTS.partial" "$WEIGHTS_URL"
  # checked before it gets its final name, so a bad download is fetched again on the next run
  echo "$WEIGHTS_SHA256  $WEIGHTS.partial" | sha256sum -c -
  mv "$WEIGHTS.partial" "$WEIGHTS"
fi
echo "$WEIGHTS_SHA256  $WEIGHTS" | sha256sum -c -

# sparse convolutions on the GPU must run; the difference from the CPU result is printed to be read
"$VENV/bin/python" - <<'PYEOF'
import torch, spconv.pytorch as spconv

print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_arch_list())
torch.manual_seed(0)
coords = torch.unique(torch.randint(0, 32, (5000, 3)), dim=0).int()
coords = torch.cat([torch.zeros(len(coords), 1).int(), coords], 1)
feats = torch.randn(len(coords), 8)
net = torch.nn.ModuleList([spconv.SubMConv3d(8, 16, 3, padding=1), spconv.SparseConv3d(16, 16, 3, stride=2, padding=1)])


def run(device):
    """The two sparse layers on one device, as a dense CPU tensor."""
    net.to(device)
    tensor = spconv.SparseConvTensor(feats.to(device), coords.to(device), [32, 32, 32], 1)
    for layer in net:
        tensor = layer(tensor)
    return tensor.dense().detach().cpu()


gpu, cpu = run("cuda"), run("cpu")
print("GPU vs CPU max difference", (gpu - cpu).abs().max().item(), "largest value", cpu.abs().max().item())
PYEOF
echo "Done: $VENV, $WEIGHTS"
