#!/usr/bin/env bash
# Run one isolated Oxford Spires VIStream experiment and record model output.
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "${SCRIPT_DIR}/../.." && pwd)

CATKIN_WS=${CATKIN_WS:-$(cd -- "${REPO_ROOT}/../.." && pwd)}
FF3D_ROS_ROOT=${FF3D_ROS_ROOT:-${REPO_ROOT}/ff3d_ros}
MODEL_PYTHON=${MODEL_PYTHON:-${HS_PYTHON:-python3}}   # the HorizonStream environment's interpreter
MODEL_CONFIG=${MODEL_CONFIG:-${FF3D_ROS_ROOT}/config/horizonstream_params.yaml}
MODEL_NODE=${MODEL_NODE:-${FF3D_ROS_ROOT}/ros/inference_node.py}
# Optional library preloaded into the HorizonStream node (e.g. libffi.so.7 for a conda env beside ROS Noetic).
LD_PRELOAD_MODEL=${LD_PRELOAD_MODEL:-${LD_PRELOAD_HS:-}}
# Estimator LAPACK selection; the pre-rename OV_MARGIN_LAPACK_* names are accepted when the new ones are unset.
[ -n "${VISTREAM_LAPACK_LIBRARY:-}" ] || [ -z "${OV_MARGIN_LAPACK_LIBRARY:-}" ] || \
  export VISTREAM_LAPACK_LIBRARY=$OV_MARGIN_LAPACK_LIBRARY
[ -n "${VISTREAM_LAPACK_BACKEND:-}" ] || [ -z "${OV_MARGIN_LAPACK_BACKEND:-}" ] || \
  export VISTREAM_LAPACK_BACKEND=$OV_MARGIN_LAPACK_BACKEND
# ROS namespaces of the 3D model topics and of the estimator node.
FF3D_TOPIC_NS=/ff3d
ESTIMATOR_NS=/vistream_estimator
CUDA_DEVICE=${CUDA_DEVICE:-0}

CONFIG=${CONFIG:-${REPO_ROOT}/config/oxford_spires/estimator_config.yaml}
BAG=${BAG:-}   # required: the sequence bag
BAG_START=${BAG_START:-15}
BAG_DURATION=${BAG_DURATION:-30}
BAG_REALTIME_FACTOR=${BAG_REALTIME_FACTOR:-1.0}
EXPERIMENT_PROFILE=${EXPERIMENT_PROFILE:-oxford}
OUTPUT_ROOT=${OUTPUT_ROOT:-${CATKIN_WS}/output/vistream/${EXPERIMENT_PROFILE}}
RUN_NAME_PREFIX=${RUN_NAME_PREFIX:-${EXPERIMENT_PROFILE}}
RUN_NAME=${RUN_NAME:-${RUN_NAME_PREFIX}_start${BAG_START}_dur${BAG_DURATION}_$(date -u +%Y%m%dT%H%M%SZ)}
RUN_DIR=${RUN_DIR:-${OUTPUT_ROOT}/${RUN_NAME}}
ROS_MASTER_PORT=${ROS_MASTER_PORT:-11329}
MODEL_READY_TIMEOUT=${MODEL_READY_TIMEOUT:-300}
VERBOSITY=${VERBOSITY:-INFO}
DRY_RUN=${DRY_RUN:-0}
VISTREAM_OUTPUT_PYTHON=${VISTREAM_OUTPUT_PYTHON:-python3}
VISTREAM_PACKAGER=${VISTREAM_PACKAGER:-${SCRIPT_DIR}/package_vistream_run.py}
ASYNC_LOG_PYTHON=${ASYNC_LOG_PYTHON:-python3}
ASYNC_LOG_VALIDATOR=${ASYNC_LOG_VALIDATOR:-${SCRIPT_DIR}/validate_async_inference_log.py}
RUN_MANIFEST_STARTED=false

ASYNC_DEFAULT_MAX_LAG_FRAMES=4
ASYNC_DEFAULT_MAX_LAG_SECONDS=0.5
ASYNC_MIN_COMPLETION_LAG_FRAMES=2

ESTIMATOR_BIN=${ESTIMATOR_BIN:-${CATKIN_WS}/devel/lib/ov_msckf/vistream_estimator}
MODEL_FX=${MODEL_FX:-283.284244320}
MODEL_FY=${MODEL_FY:-285.977825299}
MODEL_CX=${MODEL_CX:-259.0}
MODEL_CY=${MODEL_CY:-196.0}

fail() {
  if [ "$RUN_MANIFEST_STARTED" = true ] && [ -f "$RUN_DIR/run_manifest.env" ]; then
    {
      echo "status=failed"
      echo "utc_finish=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    } >>"$RUN_DIR/run_manifest.env"
  fi
  echo "[vistream-run] ERROR: $*" >&2
  exit 1
}

require_file() {
  [ -f "$1" ] || fail "required file not found: $1"
}

require_executable() {
  [ -x "$1" ] || fail "required executable not found: $1"
}

count_config_key() {
  local config_file=$1
  local key=$2
  awk -v key="$key" '
    $0 ~ "^[[:space:]]*" key ":[[:space:]]*" { count++ }
    END { print count + 0 }
  ' "$config_file"
}

load_config_scalar() {
  local config_file=$1
  local key=$2
  local fallback=$3
  local file_source=$4
  local count
  local value

  count=$(count_config_key "$config_file" "$key")
  [ "$count" -le 1 ] || fail "configuration contains ${count} ${key} keys: ${config_file}"
  if [ "$count" -eq 0 ]; then
    CONFIG_SCALAR_VALUE=$fallback
    CONFIG_SCALAR_SOURCE=compiled_default
    return 0
  fi

  value=$(awk -v key="$key" '
    $0 ~ "^[[:space:]]*" key ":[[:space:]]*" {
      sub("^[[:space:]]*" key ":[[:space:]]*", "")
      sub(/[[:space:]]+#.*$/, "")
      sub(/^[[:space:]]+/, "")
      sub(/[[:space:]]+$/, "")
      print
    }
  ' "$config_file")
  case "$value" in
    \"*\") value=${value#\"}; value=${value%\"} ;;
    \'*\') value=${value#\'}; value=${value%\'} ;;
  esac
  [ -n "$value" ] || fail "configuration has an empty ${key} value: ${config_file}"
  CONFIG_SCALAR_VALUE=$value
  CONFIG_SCALAR_SOURCE=$file_source
}

snapshot_relative_config_dependency() {
  local key=$1
  local count
  local dependency
  local source_path
  local target_path
  local normalized_target

  count=$(count_config_key "$CONFIG" "$key")
  [ "$count" -le 1 ] || fail "configuration contains ${count} ${key} keys: ${CONFIG}"
  [ "$count" -eq 1 ] || return 0
  load_config_scalar "$CONFIG" "$key" unused input_config
  dependency=$CONFIG_SCALAR_VALUE
  case "$dependency" in
    /*)
      fail "${key} must be relative to the primary config: ${dependency}"
      ;;
  esac

  source_path="$(dirname "$CONFIG")/$dependency"
  require_file "$source_path"
  target_path="$RUN_DIR/$dependency"
  normalized_target=$(realpath -m "$target_path")
  case "$normalized_target" in
    "$RUN_DIR"/*) ;;
    *) fail "relative config dependency escapes the run directory: ${key}=${dependency}" ;;
  esac
  mkdir -p "$(dirname "$normalized_target")"
  cp "$source_path" "$normalized_target"
}

load_model_protocol_settings() {
  local config_file=$1
  local file_source=$2

  load_config_scalar "$config_file" init_num_pose 5 "$file_source"
  INIT_NUM_POSE=$CONFIG_SCALAR_VALUE
  load_config_scalar "$config_file" init_ff3d_stream_warmup_frames 0 "$file_source"
  INIT_MODEL_WARMUP_FRAMES=$CONFIG_SCALAR_VALUE
}

validate_model_protocol() {
  [[ "$INIT_NUM_POSE" =~ ^[1-9][0-9]*$ ]] && \
    [[ "$INIT_MODEL_WARMUP_FRAMES" =~ ^[1-9][0-9]*$ ]] && \
    [ "$INIT_NUM_POSE" -ge 4 ] && \
    [ "$INIT_NUM_POSE" -eq "$INIT_MODEL_WARMUP_FRAMES" ] || \
    fail "stream initialization requires init_num_pose == init_ff3d_stream_warmup_frames >= 4; no continuation frame"
}

validate_async_freshness() {
  [ "$ASYNC_MAX_LAG_FRAMES" -gt 0 ] || \
    fail "async inference requires opt_pc_async_inference_max_lag_frames > 0"
  awk -v value="$ASYNC_MAX_LAG_SECONDS" 'BEGIN { exit !(value > 0.0) }' || \
    fail "async inference requires opt_pc_async_inference_max_lag_seconds > 0"
}

load_async_settings() {
  local config_file=$1
  local file_source=$2

  load_config_scalar "$config_file" opt_pc_async_inference_max_lag_frames \
    "$ASYNC_DEFAULT_MAX_LAG_FRAMES" "$file_source"
  ASYNC_MAX_LAG_FRAMES=$CONFIG_SCALAR_VALUE
  ASYNC_MAX_LAG_FRAMES_SOURCE=$CONFIG_SCALAR_SOURCE
  [[ "$ASYNC_MAX_LAG_FRAMES" =~ ^[0-9]+$ ]] || \
    fail "opt_pc_async_inference_max_lag_frames must be a non-negative integer"
  awk -v value="$ASYNC_MAX_LAG_FRAMES" 'BEGIN { exit !(value <= 2147483647) }' || \
    fail "opt_pc_async_inference_max_lag_frames exceeds the C++ int range"

  load_config_scalar "$config_file" opt_pc_async_inference_max_lag_seconds \
    "$ASYNC_DEFAULT_MAX_LAG_SECONDS" "$file_source"
  ASYNC_MAX_LAG_SECONDS=$CONFIG_SCALAR_VALUE
  ASYNC_MAX_LAG_SECONDS_SOURCE=$CONFIG_SCALAR_SOURCE
  [[ "$ASYNC_MAX_LAG_SECONDS" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ]] || \
    fail "opt_pc_async_inference_max_lag_seconds must be finite and non-negative"

  validate_async_freshness
}

# Optional source provenance: a Git checkout records its commit and local changes in the run;
# a release archive outside Git records nothing.
snapshot_git_scope() {
  local git_root=$1
  local git_scope=$2
  local output_prefix=$3

  git -C "$git_root" status --short --branch -- "$git_scope" >"${output_prefix}_status.txt" 2>/dev/null || true
  git -C "$git_root" diff --no-ext-diff --binary -- "$git_scope" >"${output_prefix}.patch" 2>/dev/null || true
}

git_manifest() {
  if [ -n "$REPO_GIT_ROOT" ]; then
    echo "commit=$(git -C "$REPO_GIT_ROOT" rev-parse HEAD 2>/dev/null || echo unavailable)"
    echo "branch=$(git -C "$REPO_GIT_ROOT" branch --show-current 2>/dev/null || true)"
    echo "repository_dirty=$([ -n "$(git -C "$REPO_GIT_ROOT" status --porcelain 2>/dev/null)" ] && echo true || echo false)"
  else
    echo "commit=unavailable"
  fi
  if [ -n "$FF3D_ROS_GIT_ROOT" ]; then
    echo "ff3d_ros_commit=$(git -C "$FF3D_ROS_GIT_ROOT" rev-parse HEAD 2>/dev/null || echo unavailable)"
    echo "ff3d_ros_dirty=$([ -n "$(git -C "$FF3D_ROS_GIT_ROOT" status --porcelain -- "$FF3D_ROS_GIT_SCOPE" 2>/dev/null)" ] && echo true || echo false)"
  fi
}

require_recorded_topic() {
  local topic=$1
  local info_file=$2
  awk -v topic="$topic" \
    '($1 == topic && ($2 + 0) > 0) || ($1 == "topics:" && $2 == topic && ($3 + 0) > 0) { found = 1 } END { exit !found }' \
    "$info_file" || \
    fail "recording contains no messages for ${topic}"
}

package_vistream_output() {
  "$VISTREAM_OUTPUT_PYTHON" "$VISTREAM_PACKAGER" --run-dir "$RUN_DIR" || \
    fail "failed to create canonical VIStream output"
  [ -s "$RUN_DIR/run.vistream.h5" ] || fail "canonical VIStream output is empty"
}

wait_for_master() {
  local attempt
  for attempt in $(seq 1 120); do
    if rosparam list >/dev/null 2>&1; then
      return 0
    fi
    kill -0 "$ROSCORE_PID" 2>/dev/null || fail "roscore exited; see ${RUN_DIR}/roscore.log"
    sleep 0.25
  done
  fail "timed out waiting for roscore"
}

wait_for_model() {
  local elapsed=0
  while [ "$elapsed" -lt "$MODEL_READY_TIMEOUT" ]; do
    if grep -Fq "inference node ready" "$RUN_DIR/horizonstream.log" 2>/dev/null || \
      grep -FRq "inference node ready" "$RUN_DIR/ros_log" 2>/dev/null; then
      return 0
    fi
    kill -0 "$MODEL_PID" 2>/dev/null || fail "HorizonStream exited; see ${RUN_DIR}/horizonstream.log"
    sleep 1
    elapsed=$((elapsed + 1))
  done
  fail "timed out waiting ${MODEL_READY_TIMEOUT}s for HorizonStream"
}

stop_process() {
  local pid=${1:-}
  local signal=${2:-INT}
  local attempt
  [ -n "$pid" ] || return 0
  kill -0 "$pid" 2>/dev/null || return 0
  kill -"$signal" "$pid" 2>/dev/null || true
  for attempt in $(seq 1 50); do
    if ! kill -0 "$pid" 2>/dev/null; then
      wait "$pid" 2>/dev/null || true
      return 0
    fi
    sleep 0.1
  done
  kill -TERM "$pid" 2>/dev/null || true
  for attempt in $(seq 1 20); do
    if ! kill -0 "$pid" 2>/dev/null; then
      wait "$pid" 2>/dev/null || true
      return 0
    fi
    sleep 0.1
  done
  kill -KILL "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
}

ROSCORE_PID=""
MODEL_PID=""
RECORDER_PID=""
ESTIMATOR_PID=""

cleanup() {
  set +e
  stop_process "$ESTIMATOR_PID" INT
  stop_process "$RECORDER_PID" INT
  stop_process "$MODEL_PID" INT
  stop_process "$ROSCORE_PID" INT
}
trap cleanup EXIT
trap 'exit 130' INT TERM

case "$DRY_RUN" in
  0|1) ;;
  *) fail "DRY_RUN must be 0 or 1" ;;
esac
[[ "$ROS_MASTER_PORT" =~ ^[0-9]+$ ]] || fail "ROS_MASTER_PORT must be an integer"
[[ "$MODEL_READY_TIMEOUT" =~ ^[1-9][0-9]*$ ]] || fail "MODEL_READY_TIMEOUT must be a positive integer"
[[ "$BAG_DURATION" =~ ^-?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ]] || \
  fail "BAG_DURATION must be numeric"
if awk -v value="$BAG_DURATION" 'BEGIN { exit !(value < 0.0) }'; then
  BAG_PROCESSING_SCOPE=full_sequence
else
  BAG_PROCESSING_SCOPE=bounded_window
fi

require_file /opt/ros/noetic/setup.bash
require_file "${CATKIN_WS}/devel/setup.bash"
require_file "$CONFIG"
[ -n "$BAG" ] || fail "BAG is required: the sequence bag to play"
require_file "$BAG"
require_file "$MODEL_CONFIG"
require_file "$MODEL_NODE"
require_file "$VISTREAM_PACKAGER"
require_file "$ASYNC_LOG_VALIDATOR"
require_executable "$MODEL_PYTHON"
require_executable "$ESTIMATOR_BIN"
load_async_settings "$CONFIG" input_config
load_model_protocol_settings "$CONFIG" input_config
validate_model_protocol
if [ -n "$LD_PRELOAD_MODEL" ] && [ ! -f "$LD_PRELOAD_MODEL" ]; then
  echo "[vistream-run] WARNING: LD_PRELOAD_MODEL not found, not preloaded: $LD_PRELOAD_MODEL" >&2
  LD_PRELOAD_MODEL=""
fi

# shellcheck disable=SC1091
source /opt/ros/noetic/setup.bash
# shellcheck disable=SC1090
source "${CATKIN_WS}/devel/setup.bash"
command -v roscore >/dev/null 2>&1 || fail "roscore not found"
command -v rosbag >/dev/null 2>&1 || fail "rosbag not found"
command -v rosparam >/dev/null 2>&1 || fail "rosparam not found"
command -v rostopic >/dev/null 2>&1 || fail "rostopic not found"
command -v sha256sum >/dev/null 2>&1 || fail "sha256sum not found"
command -v realpath >/dev/null 2>&1 || fail "realpath not found"
command -v "$VISTREAM_OUTPUT_PYTHON" >/dev/null 2>&1 || \
  fail "VIStream output Python not found: $VISTREAM_OUTPUT_PYTHON"
"$VISTREAM_OUTPUT_PYTHON" -c 'import h5py, numpy, rosbag' >/dev/null 2>&1 || \
  fail "VIStream output Python requires h5py, numpy, and ROS 1 rosbag"
command -v "$ASYNC_LOG_PYTHON" >/dev/null 2>&1 || \
  fail "async log validator Python not found: $ASYNC_LOG_PYTHON"
"$ASYNC_LOG_PYTHON" "$ASYNC_LOG_VALIDATOR" --help >/dev/null 2>&1 || \
  fail "async log validator failed its import/syntax preflight: $ASYNC_LOG_VALIDATOR"

REPO_GIT_ROOT=""
FF3D_ROS_GIT_ROOT=""
FF3D_ROS_GIT_SCOPE=""
if command -v git >/dev/null 2>&1; then
  REPO_GIT_ROOT=$(git -C "$REPO_ROOT" rev-parse --show-toplevel 2>/dev/null) || REPO_GIT_ROOT=""
  FF3D_ROS_GIT_ROOT=$(git -C "$FF3D_ROS_ROOT" rev-parse --show-toplevel 2>/dev/null) || FF3D_ROS_GIT_ROOT=""
  [ -z "$FF3D_ROS_GIT_ROOT" ] || \
    FF3D_ROS_GIT_SCOPE=$(realpath --relative-to="$FF3D_ROS_GIT_ROOT" "$FF3D_ROS_ROOT")
fi

MASTER_URI="http://127.0.0.1:${ROS_MASTER_PORT}"
if ROS_MASTER_URI="$MASTER_URI" ROS_HOSTNAME=127.0.0.1 rosparam list >/dev/null 2>&1; then
  fail "ROS master already responds on port ${ROS_MASTER_PORT}; choose another ROS_MASTER_PORT"
fi

if [ "$DRY_RUN" = 1 ]; then
  echo "Oxford VIStream preflight passed"
  echo "  initialization: exactly ${INIT_NUM_POSE} frames in one warm-up request"
  echo "  config: $CONFIG"
  echo "  bag: $BAG"
  echo "  window: start=${BAG_START}s duration=${BAG_DURATION}s"
  echo "  output: $RUN_DIR"
  echo "  ROS master: $MASTER_URI"
  echo "  async freshness: max ${ASYNC_MAX_LAG_FRAMES} optimizer frames / ${ASYNC_MAX_LAG_SECONDS}s"
  echo "  model protocol: strict reset ACK + terminal"
  echo "  estimator GT input: not provided"
  echo "  model output: depth + tracking + scale -> run.vistream.h5"
  exit 0
fi

[ ! -e "$RUN_DIR" ] || fail "run directory already exists: $RUN_DIR"
mkdir -p "$RUN_DIR" "$RUN_DIR/ros_home" "$RUN_DIR/ros_log"
RUN_DIR=$(realpath "$RUN_DIR")

export ROS_MASTER_URI="$MASTER_URI"
export ROS_HOSTNAME=127.0.0.1
export ROS_HOME="$RUN_DIR/ros_home"
export ROS_LOG_DIR="$RUN_DIR/ros_log"
unset ROS_IP

EFFECTIVE_CONFIG="$RUN_DIR/estimator_config.yaml"
cp "$CONFIG" "$EFFECTIVE_CONFIG"
# The OpenVINS parser resolves calibration includes relative to the primary
# config file. Preserve that relationship in the run directory instead of
# leaving the effective snapshot unable to start.
snapshot_relative_config_dependency relative_config_imu
snapshot_relative_config_dependency relative_config_imucam
load_async_settings "$EFFECTIVE_CONFIG" effective_config
load_model_protocol_settings "$EFFECTIVE_CONFIG" effective_config
validate_model_protocol
[ -z "$REPO_GIT_ROOT" ] || snapshot_git_scope "$REPO_GIT_ROOT" . "$RUN_DIR/repository"
[ -z "$FF3D_ROS_GIT_ROOT" ] || snapshot_git_scope "$FF3D_ROS_GIT_ROOT" "$FF3D_ROS_GIT_SCOPE" "$RUN_DIR/ff3d_ros"

roscore -p "$ROS_MASTER_PORT" >"$RUN_DIR/roscore.log" 2>&1 &
ROSCORE_PID=$!
wait_for_master

rosparam load "$MODEL_CONFIG" /inference_node
rosparam set /inference_node/camera_topics "['${ESTIMATOR_NS}/camera_raw/cam0']"
rosparam set /inference_node/camera_intrinsics \
  "[{fx: ${MODEL_FX}, fy: ${MODEL_FY}, cx: ${MODEL_CX}, cy: ${MODEL_CY}}]"
rosparam get /inference_node >"$RUN_DIR/horizonstream_params.yaml"

MODEL_ENV=(CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" PYTHONUNBUFFERED=1)
[ -z "$LD_PRELOAD_MODEL" ] || MODEL_ENV+=(LD_PRELOAD="$LD_PRELOAD_MODEL")
env "${MODEL_ENV[@]}" "$MODEL_PYTHON" "$MODEL_NODE" __name:=inference_node >"$RUN_DIR/horizonstream.log" 2>&1 &
MODEL_PID=$!
wait_for_model

rosbag record --lz4 --buffsize=1024 -O "$RUN_DIR/capture.bag" \
  ${FF3D_TOPIC_NS}/request_timestamps \
  ${FF3D_TOPIC_NS}/request_terminal \
  ${FF3D_TOPIC_NS}/reset_epoch \
  ${FF3D_TOPIC_NS}/reset_ack_epoch \
  ${FF3D_TOPIC_NS}/depth \
  ${FF3D_TOPIC_NS}/poses \
  ${ESTIMATOR_NS}/vistream_output_state \
  ${ESTIMATOR_NS}/vistream_pose_depth_scale \
  ${ESTIMATOR_NS}/vistream_depth_scale \
  ${ESTIMATOR_NS}/pose_imu >"$RUN_DIR/capture_record.log" 2>&1 &
RECORDER_PID=$!
sleep 1

# Clear the whole private namespace. In particular, never provide path_gt:
# the estimator uses that parameter to initialize directly from GT.
rosparam delete ${ESTIMATOR_NS} >/dev/null 2>&1 || true
if rosparam list | grep -Fxq ${ESTIMATOR_NS}/path_gt; then
  fail "refusing to run with ${ESTIMATOR_NS}/path_gt set"
fi

{
  echo "status=started"
  echo "utc_start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "repository=${REPO_ROOT}"
  echo "experiment_profile=${EXPERIMENT_PROFILE}"
  git_manifest
  echo "model_node_sha256=$(sha256sum "$MODEL_NODE" | awk '{print $1}')"
  echo "model_config_sha256=$(sha256sum "$MODEL_CONFIG" | awk '{print $1}')"
  echo "model_base_node_sha256=$(sha256sum "$FF3D_ROS_ROOT/ros/inference/base_node.py" | awk '{print $1}')"
  echo "model_adapter_sha256=$(sha256sum "$FF3D_ROS_ROOT/ros/inference/adapter_horizonstream.py" | awk '{print $1}')"
  echo "config=${CONFIG}"
  echo "config_sha256=$(sha256sum "$CONFIG" | awk '{print $1}')"
  echo "effective_config=${EFFECTIVE_CONFIG}"
  echo "effective_config_sha256=$(sha256sum "$EFFECTIVE_CONFIG" | awk '{print $1}')"
  echo "opt_pc_async_inference_max_lag_frames=${ASYNC_MAX_LAG_FRAMES}"
  echo "opt_pc_async_inference_max_lag_frames_source=${ASYNC_MAX_LAG_FRAMES_SOURCE}"
  echo "opt_pc_async_inference_max_lag_seconds=${ASYNC_MAX_LAG_SECONDS}"
  echo "opt_pc_async_inference_max_lag_seconds_source=${ASYNC_MAX_LAG_SECONDS_SOURCE}"
  echo "opt_pc_async_inference_min_completion_lag_frames=${ASYNC_MIN_COMPLETION_LAG_FRAMES}"
  echo "init_num_pose=${INIT_NUM_POSE}"
  echo "init_stream_warmup_frames=${INIT_MODEL_WARMUP_FRAMES}"
  echo "async_log_validator=${ASYNC_LOG_VALIDATOR}"
  echo "async_log_validator_sha256=$(sha256sum "$ASYNC_LOG_VALIDATOR" | awk '{print $1}')"
  echo "async_log_validation_json=${RUN_DIR}/async_inference_validation.json"
  echo "bag=${BAG}"
  echo "bag_bytes=$(stat -c %s "$BAG")"
  echo "bag_start=${BAG_START}"
  echo "bag_duration=${BAG_DURATION}"
  echo "bag_processing_scope=${BAG_PROCESSING_SCOPE}"
  echo "bag_realtime_factor=${BAG_REALTIME_FACTOR}"
  echo "model_intrinsics=${MODEL_FX},${MODEL_FY},${MODEL_CX},${MODEL_CY}"
  echo "cuda_device=${CUDA_DEVICE}"
  echo "ros_master_uri=${ROS_MASTER_URI}"
  echo "gt_used_by_estimator=false"
  echo "trajectory_topic=${ESTIMATOR_NS}/pose_imu"
  echo "trajectory_message_type=geometry_msgs/PoseStamped"
  echo "covariance=unavailable"
  echo "recorded_topics=${FF3D_TOPIC_NS}/request_timestamps,${FF3D_TOPIC_NS}/request_terminal,${FF3D_TOPIC_NS}/reset_epoch,${FF3D_TOPIC_NS}/reset_ack_epoch,${FF3D_TOPIC_NS}/depth,${FF3D_TOPIC_NS}/poses,${ESTIMATOR_NS}/vistream_output_state,${ESTIMATOR_NS}/vistream_pose_depth_scale,${ESTIMATOR_NS}/vistream_depth_scale,${ESTIMATOR_NS}/pose_imu"
} >"$RUN_DIR/run_manifest.env"
RUN_MANIFEST_STARTED=true

(
  cd "$RUN_DIR"
  exec "$ESTIMATOR_BIN" "$EFFECTIVE_CONFIG" __name:=vistream_estimator \
    _path_bag:="$BAG" \
    _bag_start:="$BAG_START" \
    _bag_durr:="$BAG_DURATION" \
    _bag_realtime_factor:="$BAG_REALTIME_FACTOR" \
    _verbosity:="$VERBOSITY" \
    _filepath_est:="$RUN_DIR/estimate.txt"
) &
ESTIMATOR_PID=$!

sleep 2
if rosparam list | grep -Fxq ${ESTIMATOR_NS}/path_gt; then
  fail "estimator node unexpectedly exposes path_gt; stopping before evaluation contamination"
fi
rosparam get ${ESTIMATOR_NS} >"$RUN_DIR/estimator_params.yaml" 2>/dev/null || true

set +e
wait "$ESTIMATOR_PID"
ESTIMATOR_STATUS=$?
set -e
ESTIMATOR_PID=""

kill -0 "$ROSCORE_PID" 2>/dev/null || fail "roscore exited before the estimator completed"
kill -0 "$MODEL_PID" 2>/dev/null || fail "HorizonStream exited before the estimator completed"
kill -0 "$RECORDER_PID" 2>/dev/null || fail "algorithm-output recorder exited before the estimator completed"
stop_process "$RECORDER_PID" INT
RECORDER_PID=""
[ "$ESTIMATOR_STATUS" -eq 0 ] || fail "estimator exited with status ${ESTIMATOR_STATUS}; see ${RUN_DIR}/output/vio_log.ans"
[ -s "$RUN_DIR/estimate.txt" ] || fail "estimator produced no trajectory"
[ -s "$RUN_DIR/capture.bag" ] || fail "algorithm-output recorder produced no bag"
ODOM_SUMMARY=$(awk '
  /^# Est Traj/ { count = 0; keep = 1; next }
  /^#/ { keep = 0; next }
  keep && NF >= 8 && $1 ~ /^[0-9]/ {
    if (count == 0) first = $1
    last = $1
    count++
  }
  END { printf "%d %.9f", count + 0, (count > 1 ? last - first : 0.0) }
' "$RUN_DIR/estimate.txt")
read -r ODOM_ROWS ODOM_SPAN <<<"$ODOM_SUMMARY"
[ "$ODOM_ROWS" -ge 2 ] || fail "estimator produced fewer than two odometry rows after # Est Traj"
awk -v span="$ODOM_SPAN" 'BEGIN { exit !(span > 0.0) }' || fail "estimator odometry has zero time span"
VIO_LOG="$RUN_DIR/output/vio_log.ans"
[ -f "$VIO_LOG" ] || fail "estimator log not found: $VIO_LOG"
ASYNC_EVENT_COUNT=$(grep -Fc '[OPT-PC-ASYNC]' "$VIO_LOG" || true)
ASYNC_VALIDATION_JSON="$RUN_DIR/async_inference_validation.json"
if ! "$ASYNC_LOG_PYTHON" "$ASYNC_LOG_VALIDATOR" \
  --log "$VIO_LOG" \
  --max-lag-frames "$ASYNC_MAX_LAG_FRAMES" \
  --max-lag-seconds "$ASYNC_MAX_LAG_SECONDS" \
  --min-completion-lag-frames "$ASYNC_MIN_COMPLETION_LAG_FRAMES" \
  --output "$ASYNC_VALIDATION_JSON"; then
  fail "asynchronous inference log validation failed; see ${ASYNC_VALIDATION_JSON}"
fi
[ -s "$ASYNC_VALIDATION_JSON" ] || fail "async inference validator produced no JSON summary"
# [OPT-FACTORS] (PRINT_INFO) summarizes the factor families of every optimizer solve.
OPTIMIZER_SUCCESSFUL_UPDATES=$(grep -Ec \
  '\[OPT-FACTORS\].*klt=[1-9][0-9]*.*dense=[1-9][0-9]*.*usable=1' \
  "$VIO_LOG" || true)
[ "$OPTIMIZER_SUCCESSFUL_UPDATES" -gt 0 ] || \
  fail "no usable model update contained the expected factor families"
MARGINALIZATION_FAILURES=$(grep -Ec \
  '\[OPT\]: marginalization failed|\[OPT\]: marginalization prior' "$VIO_LOG" || true)
[ "$MARGINALIZATION_FAILURES" -eq 0 ] || fail "optimizer marginalization failed ${MARGINALIZATION_FAILURES} times"
GRAPH_RESETS=$(grep -Ec \
  '\[OPT\]: graph reset required|\[OPT\]: controlled reset after graph failure' "$VIO_LOG" || true)
[ "$GRAPH_RESETS" -eq 0 ] || fail "optimizer requested a graph reset ${GRAPH_RESETS} times"
rosbag info "$RUN_DIR/capture.bag" >"$RUN_DIR/capture.info.txt"
require_recorded_topic ${FF3D_TOPIC_NS}/request_timestamps "$RUN_DIR/capture.info.txt"
require_recorded_topic ${FF3D_TOPIC_NS}/request_terminal "$RUN_DIR/capture.info.txt"
require_recorded_topic ${FF3D_TOPIC_NS}/reset_epoch "$RUN_DIR/capture.info.txt"
require_recorded_topic ${FF3D_TOPIC_NS}/reset_ack_epoch "$RUN_DIR/capture.info.txt"
require_recorded_topic ${FF3D_TOPIC_NS}/depth "$RUN_DIR/capture.info.txt"
require_recorded_topic ${FF3D_TOPIC_NS}/poses "$RUN_DIR/capture.info.txt"
require_recorded_topic ${ESTIMATOR_NS}/vistream_output_state "$RUN_DIR/capture.info.txt"
require_recorded_topic ${ESTIMATOR_NS}/pose_imu "$RUN_DIR/capture.info.txt"

{
  echo "status=complete"
  echo "utc_finish=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "serial_exit_code=0"
  echo "serial_completed=true"
  echo "estimate_rows=${ODOM_ROWS}"
  echo "estimate_span=${ODOM_SPAN}"
  echo "async_event_count=${ASYNC_EVENT_COUNT}"
  echo "async_log_validation=passed"
  echo "optimizer_successful_updates=${OPTIMIZER_SUCCESSFUL_UPDATES}"
  echo "marginalization_failures=${MARGINALIZATION_FAILURES}"
  echo "graph_resets=${GRAPH_RESETS}"
  echo "capture_bag_bytes=$(stat -c %s "$RUN_DIR/capture.bag")"
} >>"$RUN_DIR/run_manifest.env"
package_vistream_output
echo "vistream_output_bytes=$(stat -c %s "$RUN_DIR/run.vistream.h5")" >>"$RUN_DIR/run_manifest.env"
touch "$RUN_DIR/completed.marker"

echo "Oxford VIStream run complete: $RUN_DIR"
echo "Evaluate with: ${SCRIPT_DIR}/vistream_pipeline.py evaluate ${EXPERIMENT_PROFILE} --run-dir '$RUN_DIR'"
