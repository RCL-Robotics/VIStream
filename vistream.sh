#!/usr/bin/env bash
# One command for one sequence: build, run, evaluate and display (with the offline refinement of the map).
#
#   ./vistream.sh DATASET BAG [--gt FILE] [--name NAME] [--skip STAGE...] [--no-offline | --offline-appearance] [...]
#   ./vistream.sh --check          check ROS, catkin, HorizonStream, the checkpoint and the Python environments
#   ./vistream.sh --help           every option, with examples (odometry and mapping, mapping only)
#
# DATASET is oxford, uma-vi or kitti360 (the paper benchmark profiles), or tumvi or scarf (indoor reconstruction
# profiles). Machine-specific paths come from vistream.env beside this script (copy vistream.env.example) or from
# the file named by VISTREAM_ENV; variables already set in the environment win.
# The stages are in ov_eval/scripts/vistream_oneclick.py.
set -Eeuo pipefail

REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ENV_FILE=${VISTREAM_ENV:-${REPO_ROOT}/vistream.env}
has_option() {   # has_option OPTION ARGS...: whether OPTION is among ARGS
  local option=$1 argument
  shift
  for argument in "$@"; do [ "$argument" = "$option" ] && return 0; done
  return 1
}
HELP=0
CHECK=0
{ has_option --help "$@" || has_option -h "$@"; } && HELP=1
has_option --check "$@" && CHECK=1

# Pre-rename variable names (vistream_names.LEGACY_ENVIRONMENT) are accepted when the new name is unset.
LEGACY_NAMES=(MODEL_PYTHON=HS_PYTHON LD_PRELOAD_MODEL=LD_PRELOAD_HS MODEL_PIP_INSTALL=HS_PIP_INSTALL
              VISTREAM_LAPACK_LIBRARY=OV_MARGIN_LAPACK_LIBRARY VISTREAM_LAPACK_BACKEND=OV_MARGIN_LAPACK_BACKEND)
adopt_legacy_names() {
  local pair name legacy
  for pair in "${LEGACY_NAMES[@]}"; do
    name=${pair%%=*}
    legacy=${pair#*=}
    if [ -z "${!name:-}" ] && [ -n "${!legacy:-}" ]; then
      export "$name=${!legacy}"
    fi
  done
}
adopt_legacy_names   # exported legacy names win over the file, like every exported variable

if [ -f "$ENV_FILE" ]; then
  # Read KEY=VALUE lines without letting the file override what the caller exported.
  while IFS= read -r line || [ -n "$line" ]; do
    line=${line%%#*}
    [[ "$line" =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    key=${BASH_REMATCH[1]}
    value=${BASH_REMATCH[2]}
    value=${value%"${value##*[![:space:]]}"}
    [[ "$value" =~ ^\"(.*)\"$ || "$value" =~ ^\'(.*)\'$ ]] && value=${BASH_REMATCH[1]}
    [[ "$value" == "~"* ]] && value=${HOME}${value:1}
    value=$(eval "printf '%s' \"$value\"")   # expands $HOME and other variables
    [ -n "${!key:-}" ] || export "$key=$value"
  done <"$ENV_FILE"
  adopt_legacy_names   # an older vistream.env with the legacy names
elif [ "$HELP" = 0 ] && [ "$CHECK" = 0 ]; then
  echo "[vistream] no environment file $ENV_FILE; copy vistream.env.example to vistream.env and fill it in" >&2
  exit 2
fi
export VISTREAM_ENV_FILE=$ENV_FILE   # --check reports a missing file

# ROS Noetic and catkin need the system Python and CMake; a conda environment on PATH breaks both.
PATH=$(printf '%s' "$PATH" | tr ':' '\n' | grep -v -E '(ana|mini)conda[0-9]*/' | paste -sd: -)
export PATH
unset PYTHONHOME CONDA_PREFIX CONDA_DEFAULT_ENV
ARGS=("$@")
set --    # setup.bash reads the positional parameters ("--help" would reach it)
set +u
if [ -f /opt/ros/noetic/setup.bash ]; then
  # shellcheck disable=SC1091
  source /opt/ros/noetic/setup.bash
elif [ "$HELP" = 0 ] && [ "$CHECK" = 0 ]; then
  echo "[vistream] ROS Noetic not found (/opt/ros/noetic/setup.bash); install ros-noetic-desktop-full on" \
    "Ubuntu 20.04 or use the Docker image; ./vistream.sh --check lists everything that is missing" >&2
  exit 2
fi
if [ -n "${VISTREAM_WS:-}" ] && [ -f "${VISTREAM_WS}/devel/setup.bash" ]; then
  # shellcheck disable=SC1090
  source "${VISTREAM_WS}/devel/setup.bash"
fi
set -u

PYTHON=${VISTREAM_PYTHON:-/usr/bin/python3}
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  if [ "$HELP" = 1 ] || [ "$CHECK" = 1 ]; then
    PYTHON=$(command -v python3 || true)   # enough to print the help or the checks
  fi
  if [ -z "$PYTHON" ] || ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "[vistream] VISTREAM_PYTHON is not an executable: ${VISTREAM_PYTHON:-/usr/bin/python3}; set it in" \
      "vistream.env to Python 3.8 (the ROS Noetic one)" >&2
    exit 2
  fi
fi
exec "$PYTHON" "${REPO_ROOT}/ov_eval/scripts/vistream_oneclick.py" "${ARGS[@]}"
