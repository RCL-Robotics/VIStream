#!/usr/bin/env bash
# UMA-VI uEye cam2 + Xsens profile of the VIStream runner.
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "${SCRIPT_DIR}/../.." && pwd)
CATKIN_WS=${CATKIN_WS:-$(cd -- "${REPO_ROOT}/../.." && pwd)}
UMA_VI_ROOT=${UMA_VI_ROOT:?set UMA_VI_ROOT to the UMA-VI dataset root (holding bags/ and sequences/)}
UMA_VI_SEQUENCE=${UMA_VI_SEQUENCE:-hall1-rev-eng_2019-02-07-13-44-32_Indoor}

CONFIG=${CONFIG:-${REPO_ROOT}/config/uma_vi/estimator_config.yaml}
BAG=${BAG:-${UMA_VI_ROOT}/bags/${UMA_VI_SEQUENCE}_cam2.bag}
BAG_START=${BAG_START:-0}
BAG_DURATION=${BAG_DURATION:--1}
BAG_REALTIME_FACTOR=${BAG_REALTIME_FACTOR:-1.0}
EXPERIMENT_PROFILE=${EXPERIMENT_PROFILE:-uma-vi}
EXPERIMENT_LABEL=${EXPERIMENT_LABEL:-UMA-VI ${UMA_VI_SEQUENCE} VIStream}
OUTPUT_ROOT=${OUTPUT_ROOT:-${CATKIN_WS}/output/vistream/uma_vi}
RUN_NAME_PREFIX=${RUN_NAME_PREFIX:-uma_vi_${UMA_VI_SEQUENCE}}

BIAS_PRIORS=${BIAS_PRIORS:-${UMA_VI_ROOT}/sequences/${UMA_VI_SEQUENCE}/imu0/bias_priors.csv}
if [ -f "$BIAS_PRIORS" ] && [ -z "${INIT_BIAS_G_OVERRIDE:-}" ] && [ -z "${INIT_BIAS_A_OVERRIDE:-}" ]; then
  bias_values=$(awk -F, '!/^#/ && NF >= 6 { print; exit }' "$BIAS_PRIORS")
  [ -n "$bias_values" ] || {
    echo "[uma-vi-run] ERROR: no six-value bias prior found in $BIAS_PRIORS" >&2
    exit 1
  }
  IFS=, read -r bg_x bg_y bg_z ba_x ba_y ba_z <<<"$bias_values"
  INIT_BIAS_G_OVERRIDE="[${bg_x},${bg_y},${bg_z}]"
  INIT_BIAS_A_OVERRIDE="[${ba_x},${ba_y},${ba_z}]"
fi

# Exact intrinsics after the shared radtan undistort, square-pixel resize,
# and 518-pixel model resize used by makeFF3DPreprocessPlan().
MODEL_FX=${MODEL_FX:-423.294647063}
MODEL_FY=${MODEL_FY:-419.975683289}
MODEL_CX=${MODEL_CX:-259.0}
MODEL_CY=${MODEL_CY:-161.0}

export CATKIN_WS UMA_VI_ROOT UMA_VI_SEQUENCE
export CONFIG BAG BAG_START BAG_DURATION BAG_REALTIME_FACTOR
export EXPERIMENT_PROFILE EXPERIMENT_LABEL OUTPUT_ROOT RUN_NAME_PREFIX
export MODEL_FX MODEL_FY MODEL_CX MODEL_CY
export BIAS_PRIORS INIT_BIAS_G_OVERRIDE INIT_BIAS_A_OVERRIDE

exec "${SCRIPT_DIR}/run_stream.sh"
