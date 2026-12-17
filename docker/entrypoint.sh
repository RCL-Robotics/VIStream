#!/usr/bin/env bash
# Container entry point: ROS and the built workspace in the environment, then the given command (default: bash).
#
# Optional, at container start:
#   MODEL_PIP_INSTALL=1   pip-install HorizonStream's requirements.txt (from the mounted HORIZONSTREAM_SOURCE_PATH)
#                         into the horizonstream environment; see docker/README.md for keeping them in an image.
#                         The pre-rename HS_PIP_INSTALL=1 is accepted when MODEL_PIP_INSTALL is unset.
set -eo pipefail

# HOME must be writable: ROS logs and the GPU kernels HorizonStream compiles on its first run are cached there.
if [ -z "${HOME:-}" ] || ! [ -w "${HOME}" ]; then
  export HOME=/tmp/vistream-home
  mkdir -p "$HOME"
fi
mkdir -p "${ROS_HOME:-$HOME/.ros}"

# shellcheck disable=SC1091
source /opt/ros/noetic/setup.bash
if [ -f "${VISTREAM_WS:-/opt/vistream/ws}/devel/setup.bash" ]; then
  # shellcheck disable=SC1091
  source "${VISTREAM_WS:-/opt/vistream/ws}/devel/setup.bash"
fi

MODEL_PIP_INSTALL=${MODEL_PIP_INSTALL:-${HS_PIP_INSTALL:-0}}
if [ "$MODEL_PIP_INSTALL" = "1" ]; then
  hs_source=${HORIZONSTREAM_SOURCE_PATH:-/opt/HorizonStream}
  if [ -f "${hs_source}/requirements.txt" ]; then
    echo "[vistream-docker] installing ${hs_source}/requirements.txt into the horizonstream environment" >&2
    /opt/conda/envs/horizonstream/bin/pip install --no-cache-dir -r "${hs_source}/requirements.txt"
  else
    echo "[vistream-docker] MODEL_PIP_INSTALL=1 but ${hs_source}/requirements.txt does not exist; skipped" >&2
  fi
fi

exec "$@"
