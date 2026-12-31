#!/bin/bash
# Run the NuRec renderer image without Docker. usage: renderer.sh [args for /app/run]
# ROOTFS and ENTRY pick another unpacked image and its program (default: the renderer).
# Only BOREAS_CL_ROOT is writable; the image sees the GPU and this machine's NVIDIA driver libraries.
set -euo pipefail
ROOT=${BOREAS_CL_ROOT:?set BOREAS_CL_ROOT to the closed-loop work folder}
ROOTFS=${ROOTFS:-$ROOT/renderer/rootfs}
ENTRY=${ENTRY:-/app/run}
mkdir -p $ROOT/renderer/tmp $ROOT/scenes $ROOTFS/mnt/nre-data $ROOTFS/mnt/ego-hoods $ROOTFS/opt/nvidia-host
gpu_args=()
for device in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia-modeset /dev/dri; do
  [ -e $device ] && gpu_args+=(--dev-bind $device $device)
done
for library in $(ldconfig -p | awk '/x86-64/ && $1 ~ /^lib(nvidia-|cuda\.so|nvcuvid|nvoptix|EGL_nvidia|GLX_nvidia|nvidia)/ {print $NF}'); do
  gpu_args+=(--ro-bind "$(readlink -f $library)" /opt/nvidia-host/$(basename $library))
done
[ -d /usr/share/nvidia ] && mkdir -p $ROOTFS/usr/share/nvidia && gpu_args+=(--ro-bind /usr/share/nvidia /usr/share/nvidia)
exec bwrap --unshare-pid --die-with-parent --clearenv --bind $ROOTFS / --proc /proc --dev /dev --tmpfs /dev/shm "${gpu_args[@]}" \
  --bind $ROOT/renderer/tmp /tmp --ro-bind ${SCENES:-$ROOT/scenes} /mnt/nre-data --ro-bind /etc/resolv.conf /etc/resolv.conf \
  --setenv PATH /usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin --setenv HOME /tmp --setenv USER nurec \
  --setenv XDG_CACHE_HOME /tmp/.cache --setenv TORCHINDUCTOR_CACHE_DIR /tmp/torchinductor --setenv OMP_NUM_THREADS 1 \
  --setenv LD_LIBRARY_PATH /opt/nvidia-host --setenv NVIDIA_DRIVER_CAPABILITIES all \
  --chdir $ENTRY.runfiles/_main $ENTRY "$@"
