# Keeps every cache, temp and python install inside BOREAS_CL_ROOT.
ROOT=${BOREAS_CL_ROOT:?set BOREAS_CL_ROOT to the closed-loop work folder}
# a relative path breaks after `cd`; the :? stops the calling script the same way as an unset variable
case $ROOT in /*) ;; *) unset absolute; : "${absolute:?BOREAS_CL_ROOT must be an absolute path, got $ROOT}" ;; esac
export UV_CACHE_DIR=$ROOT/cache/uv UV_PYTHON_INSTALL_DIR=$ROOT/python UV_PYTHON_BIN_DIR=$ROOT/bin UV_PYTHON_INSTALL_BIN=0
export UV_PYTHON_PREFERENCE=only-managed UV_PROJECT_ENVIRONMENT=$ROOT/venv
export HF_HOME=$ROOT/cache/hf HF_HUB_USER_AGENT_ORIGIN=boreas-cosmos-diffusion/0.1 HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1
export TMPDIR=$ROOT/tmp XDG_CACHE_HOME=$ROOT/cache/xdg XDG_DATA_HOME=$ROOT/cache/xdg-data XDG_CONFIG_HOME=$ROOT/cache/xdg-config
export TORCH_HOME=$ROOT/cache/torch CUDA_CACHE_PATH=$ROOT/cache/nv MPLCONFIGDIR=$ROOT/cache/mpl PYTHONNOUSERSITE=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN PYTHONPATH LD_LIBRARY_PATH_EXTRA
mkdir -p "$TMPDIR"
