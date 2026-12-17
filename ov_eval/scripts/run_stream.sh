#!/usr/bin/env bash
# Run one isolated VIStream experiment on a sequence bag and record the model output.
# The TUM-VI profile is the default; run_uma_vi_stream.sh and vistream_oneclick.py set other profiles
# (EXPERIMENT_PROFILE names the output directory and the label).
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
MODEL_CHECKPOINT=${MODEL_CHECKPOINT:-}
MODEL_ADAPTER=${MODEL_ADAPTER:-${FF3D_ROS_ROOT}/ros/inference/adapter_horizonstream.py}
# Optional initializer bias priors, both or neither, e.g. "[0.0,0.0,0.0]" (set by run_uma_vi_stream.sh).
INIT_BIAS_G_OVERRIDE=${INIT_BIAS_G_OVERRIDE:-}
INIT_BIAS_A_OVERRIDE=${INIT_BIAS_A_OVERRIDE:-}

CONFIG=${CONFIG:-${REPO_ROOT}/config/tum_vi/estimator_config.yaml}
BAG=${BAG:-}   # required: the sequence bag
BAG_START=${BAG_START:-4}
BAG_DURATION=${BAG_DURATION:-30}
BAG_REALTIME_FACTOR=${BAG_REALTIME_FACTOR:-1.0}
EXPERIMENT_PROFILE=${EXPERIMENT_PROFILE:-tumvi}
OUTPUT_ROOT=${OUTPUT_ROOT:-${CATKIN_WS}/output/vistream/${EXPERIMENT_PROFILE}}
RUN_NAME_PREFIX=${RUN_NAME_PREFIX:-${EXPERIMENT_PROFILE}}
RUN_NAME=${RUN_NAME:-${RUN_NAME_PREFIX}_start${BAG_START}_dur${BAG_DURATION}_$(date -u +%Y%m%dT%H%M%SZ)}
RUN_DIR=${RUN_DIR:-${OUTPUT_ROOT}/${RUN_NAME}}
ROS_MASTER_PORT=${ROS_MASTER_PORT:-11328}
MODEL_READY_TIMEOUT=${MODEL_READY_TIMEOUT:-300}
VERBOSITY=${VERBOSITY:-INFO}
DRY_RUN=${DRY_RUN:-0}
VISTREAM_OUTPUT_PYTHON=${VISTREAM_OUTPUT_PYTHON:-python3}
VISTREAM_PACKAGER=${VISTREAM_PACKAGER:-${SCRIPT_DIR}/package_vistream_run.py}
ASYNC_LOG_PYTHON=${ASYNC_LOG_PYTHON:-python3}
ASYNC_LOG_VALIDATOR=${ASYNC_LOG_VALIDATOR:-${SCRIPT_DIR}/validate_async_inference_log.py}
ASYNC_MIN_COMPLETION_LAG_FRAMES=2
EXPERIMENT_LABEL=${EXPERIMENT_LABEL:-"${EXPERIMENT_PROFILE} VIStream"}

ESTIMATOR_BIN=${ESTIMATOR_BIN:-${CATKIN_WS}/devel/lib/ov_msckf/vistream_estimator}
# Model-input intrinsics of the TUM-VI profile: 512x512 cam0 rectified to 518x518 (centred principal point).
MODEL_FX=${MODEL_FX:-312.729963064}
MODEL_FY=${MODEL_FY:-312.721496953}
MODEL_CX=${MODEL_CX:-259.0}
MODEL_CY=${MODEL_CY:-259.0}

fail() {
  echo "[vistream-run] ERROR: $*" >&2
  exit 1
}

require_file() {
  [ -f "$1" ] || fail "required file not found: $1"
}

require_executable() {
  [ -x "$1" ] || fail "required executable not found: $1"
}

yaml_scalar() {
  local file=$1
  local key=$2
  awk -v key="$key" '
    $0 ~ "^[[:space:]]*" key "[[:space:]]*:" {
      value = $0
      pattern = "^[[:space:]]*" key "[[:space:]]*:[[:space:]]*"
      sub(pattern, "", value)
      sub(/[[:space:]]*#.*/, "", value)
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", value)
      gsub(/\047|\"/, "", value)
      print value
      exit
    }
  ' "$file"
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
    kill -0 "$pid" 2>/dev/null || {
      wait "$pid" 2>/dev/null || true
      return 0
    }
    sleep 0.1
  done
  kill -TERM "$pid" 2>/dev/null || true
  for attempt in $(seq 1 20); do
    kill -0 "$pid" 2>/dev/null || {
      wait "$pid" 2>/dev/null || true
      return 0
    }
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
  *) fail "DRY_RUN must be 0 or 1"
esac
[[ "$ROS_MASTER_PORT" =~ ^[0-9]+$ ]] || fail "ROS_MASTER_PORT must be an integer"
[[ "$MODEL_READY_TIMEOUT" =~ ^[1-9][0-9]*$ ]] || fail "MODEL_READY_TIMEOUT must be a positive integer"

require_file /opt/ros/noetic/setup.bash
require_file "${CATKIN_WS}/devel/setup.bash"
require_file "$CONFIG"
[ -n "$BAG" ] || fail "BAG is required: the sequence bag to play"
require_file "$BAG"
require_file "$MODEL_CONFIG"
require_file "$MODEL_NODE"
require_file "$MODEL_ADAPTER"
require_file "$VISTREAM_PACKAGER"
require_file "$ASYNC_LOG_VALIDATOR"
[ -z "$MODEL_CHECKPOINT" ] || require_file "$MODEL_CHECKPOINT"
require_executable "$MODEL_PYTHON"
require_executable "$ESTIMATOR_BIN"

INIT_NUM_POSE=$(awk '/^[[:space:]]*init_num_pose:/ { print $2; exit }' "$CONFIG")
INIT_MODEL_WARMUP_FRAMES=$(awk '/^[[:space:]]*init_ff3d_stream_warmup_frames:/ { print $2; exit }' "$CONFIG")
[[ "$INIT_NUM_POSE" =~ ^[1-9][0-9]*$ ]] || fail "invalid or missing init_num_pose in $CONFIG"
if [ -z "$INIT_MODEL_WARMUP_FRAMES" ]; then
  INIT_MODEL_WARMUP_FRAMES=0
fi
[[ "$INIT_MODEL_WARMUP_FRAMES" =~ ^[0-9]+$ ]] || fail "invalid init_ff3d_stream_warmup_frames in $CONFIG"
[ "$INIT_MODEL_WARMUP_FRAMES" -ge 4 ] && [ "$INIT_MODEL_WARMUP_FRAMES" -eq "$INIT_NUM_POSE" ] || \
  fail "stream initialization requires init_num_pose == init_ff3d_stream_warmup_frames >= 4; no continuation frame"
if [ -n "$INIT_BIAS_G_OVERRIDE" ] || [ -n "$INIT_BIAS_A_OVERRIDE" ]; then
  [ -n "$INIT_BIAS_G_OVERRIDE" ] && [ -n "$INIT_BIAS_A_OVERRIDE" ] || \
    fail "INIT_BIAS_G_OVERRIDE and INIT_BIAS_A_OVERRIDE must be supplied together"
fi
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
  echo "${EXPERIMENT_LABEL} preflight passed"
  echo "  config: $CONFIG"
  echo "  bag: $BAG"
  echo "  window: start=${BAG_START}s duration=${BAG_DURATION}s"
  echo "  output: $RUN_DIR"
  echo "  ROS master: $MASTER_URI"
  echo "  model K: ${MODEL_FX},${MODEL_FY},${MODEL_CX},${MODEL_CY}"
  echo "  initializer model requests: ${INIT_NUM_POSE} frames, warm-up chunk ${INIT_MODEL_WARMUP_FRAMES}"
  echo "  initializer bias override: gyro=${INIT_BIAS_G_OVERRIDE:-config}, accel=${INIT_BIAS_A_OVERRIDE:-config}"
  echo "  estimator GT input: not provided"
  echo "  model output: depth + tracking + scale -> run.vistream.h5"
  exit 0
fi

[ ! -e "$RUN_DIR" ] || fail "run directory already exists: $RUN_DIR"
mkdir -p "$RUN_DIR" "$RUN_DIR/ros_home" "$RUN_DIR/ros_log"

export ROS_MASTER_URI="$MASTER_URI"
export ROS_HOSTNAME=127.0.0.1
export ROS_HOME="$RUN_DIR/ros_home"
export ROS_LOG_DIR="$RUN_DIR/ros_log"
unset ROS_IP

cp "$CONFIG" "$RUN_DIR/estimator_config.yaml"
[ -z "$REPO_GIT_ROOT" ] || snapshot_git_scope "$REPO_GIT_ROOT" . "$RUN_DIR/repository"
[ -z "$FF3D_ROS_GIT_ROOT" ] || snapshot_git_scope "$FF3D_ROS_GIT_ROOT" "$FF3D_ROS_GIT_SCOPE" "$RUN_DIR/ff3d_ros"

roscore -p "$ROS_MASTER_PORT" >"$RUN_DIR/roscore.log" 2>&1 &
ROSCORE_PID=$!
wait_for_master

rosparam load "$MODEL_CONFIG" /inference_node
rosparam set /inference_node/camera_topics "['${ESTIMATOR_NS}/camera_raw/cam0']"
rosparam set /inference_node/camera_intrinsics \
  "[{fx: ${MODEL_FX}, fy: ${MODEL_FY}, cx: ${MODEL_CX}, cy: ${MODEL_CY}}]"
[ -z "$MODEL_CHECKPOINT" ] || rosparam set /inference_node/checkpoint_path "$MODEL_CHECKPOINT"
rosparam get /inference_node >"$RUN_DIR/horizonstream_params.yaml"

MODEL_ENV=(CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" PYTHONUNBUFFERED=1)
[ -z "$LD_PRELOAD_MODEL" ] || MODEL_ENV+=(LD_PRELOAD="$LD_PRELOAD_MODEL")
env "${MODEL_ENV[@]}" "$MODEL_PYTHON" "$MODEL_NODE" __name:=inference_node >"$RUN_DIR/horizonstream.log" 2>&1 &
MODEL_PID=$!
wait_for_model

rosbag record --lz4 --buffsize=1024 -O "$RUN_DIR/capture.bag" \
  ${FF3D_TOPIC_NS}/depth \
  ${FF3D_TOPIC_NS}/poses \
  ${ESTIMATOR_NS}/vistream_output_state \
  ${ESTIMATOR_NS}/vistream_pose_depth_scale \
  ${ESTIMATOR_NS}/vistream_depth_scale \
  ${ESTIMATOR_NS}/pose_imu >"$RUN_DIR/capture_record.log" 2>&1 &
RECORDER_PID=$!
sleep 1

# Never expose path_gt to the estimator: GT is reserved for offline scoring.
rosparam delete ${ESTIMATOR_NS} >/dev/null 2>&1 || true
if rosparam list | grep -Fxq ${ESTIMATOR_NS}/path_gt; then
  fail "refusing to run with ${ESTIMATOR_NS}/path_gt set"
fi
if [ -n "$INIT_BIAS_G_OVERRIDE" ]; then
  # ROS command-line private parameters encode vectors as strings. Populate the
  # parameter server directly so YamlParser receives XmlRpc arrays instead.
  rosparam set ${ESTIMATOR_NS}/init_bias_g "$INIT_BIAS_G_OVERRIDE"
  rosparam set ${ESTIMATOR_NS}/init_bias_a "$INIT_BIAS_A_OVERRIDE"
fi

{
  echo "status=started"
  echo "utc_start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "repository=${REPO_ROOT}"
  echo "experiment_profile=${EXPERIMENT_PROFILE}"
  git_manifest
  echo "estimator_bin_sha256=$(sha256sum "$ESTIMATOR_BIN" | awk '{print $1}')"
  echo "model_node_sha256=$(sha256sum "$MODEL_NODE" | awk '{print $1}')"
  echo "model_config_sha256=$(sha256sum "$MODEL_CONFIG" | awk '{print $1}')"
  echo "model_base_node_sha256=$(sha256sum "$FF3D_ROS_ROOT/ros/inference/base_node.py" | awk '{print $1}')"
  echo "model_adapter=${MODEL_ADAPTER}"
  echo "model_adapter_sha256=$(sha256sum "$MODEL_ADAPTER" | awk '{print $1}')"
  echo "config=${CONFIG}"
  echo "config_sha256=$(sha256sum "$CONFIG" | awk '{print $1}')"
  echo "bag=${BAG}"
  echo "bag_bytes=$(stat -c %s "$BAG")"
  echo "bag_start=${BAG_START}"
  echo "bag_duration=${BAG_DURATION}"
  echo "bag_realtime_factor=${BAG_REALTIME_FACTOR}"
  echo "model_intrinsics=${MODEL_FX},${MODEL_FY},${MODEL_CX},${MODEL_CY}"
  echo "init_num_pose=${INIT_NUM_POSE}"
  echo "init_stream_warmup_frames=${INIT_MODEL_WARMUP_FRAMES}"
  echo "init_bias_g_override=${INIT_BIAS_G_OVERRIDE:-none}"
  echo "init_bias_a_override=${INIT_BIAS_A_OVERRIDE:-none}"
  echo "cuda_device=${CUDA_DEVICE}"
  echo "ros_master_uri=${ROS_MASTER_URI}"
  echo "gt_used_by_estimator=false"
  echo "trajectory_topic=${ESTIMATOR_NS}/pose_imu"
  echo "trajectory_message_type=geometry_msgs/PoseStamped"
  echo "covariance=unavailable"
  echo "recorded_topics=${FF3D_TOPIC_NS}/depth,${FF3D_TOPIC_NS}/poses,${ESTIMATOR_NS}/vistream_output_state,${ESTIMATOR_NS}/vistream_pose_depth_scale,${ESTIMATOR_NS}/vistream_depth_scale,${ESTIMATOR_NS}/pose_imu"
} >"$RUN_DIR/run_manifest.env"

(
  cd "$RUN_DIR"
  exec "$ESTIMATOR_BIN" "$CONFIG" __name:=vistream_estimator \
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
  fail "estimator node unexpectedly exposes path_gt; stopping before GT contamination"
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
[ -s "$RUN_DIR/estimate.txt" ] || fail "estimator produced no trajectory file"

ESTIMATE_SUMMARY=$(awk '
  /^# Est Traj/ { count = 0; keep = 1; next }
  /^#/ { keep = 0; next }
  keep && NF >= 8 && $1 ~ /^[0-9]/ {
    if (count == 0) first = $1
    last = $1
    count++
  }
  END { printf "%d %.9f", count + 0, (count > 1 ? last - first : 0.0) }
' "$RUN_DIR/estimate.txt")
read -r ESTIMATE_ROWS ESTIMATE_SPAN <<<"$ESTIMATE_SUMMARY"
[ "$ESTIMATE_ROWS" -ge 2 ] || fail "estimator produced fewer than two odometry rows"
awk -v span="$ESTIMATE_SPAN" 'BEGIN { exit !(span > 0.0) }' || fail "estimator odometry has zero time span"
VIO_LOG="$RUN_DIR/output/vio_log.ans"
[ -f "$VIO_LOG" ] || fail "estimator log not found: $VIO_LOG"
if [ -n "$INIT_BIAS_G_OVERRIDE" ]; then
  grep -Eq 'overriding node .*init_bias_g.* with value from ROS' "$VIO_LOG" || \
    fail "estimator log does not confirm the gyro-bias prior override"
  grep -Eq 'overriding node .*init_bias_a.* with value from ROS' "$VIO_LOG" || \
    fail "estimator log does not confirm the accelerometer-bias prior override"
fi
grep -Fq "optimization backend enabled (sliding-window BA" "$VIO_LOG" || \
  fail "estimator log does not confirm the optimization backend"
MODEL_SINGLE_FRAME_CALLS=$(grep -Ec "\\[HS-TIME\\] S=1([[:space:]]|$)" "$RUN_DIR/horizonstream.log" || true)
MODEL_BATCH_CALLS=$(grep -Ec "\\[HS-TIME\\] S=([2-9]|[1-9][0-9]+)([[:space:]]|$)" "$RUN_DIR/horizonstream.log" || true)
MODEL_REQUESTED_FRAMES=$(awk -v marker="[HS-TIME]" '
  index($0, marker) {
    for (field = 1; field <= NF; ++field) {
      if ($field ~ /^S=[0-9]+$/) {
        sub(/^S=/, "", $field)
        total += $field
      }
    }
  }
  END { print total + 0 }
' "$RUN_DIR/horizonstream.log")
# [OPT-FACTORS] (PRINT_INFO) summarizes the factor families of every optimizer solve.
OPTIMIZER_SUCCESSFUL_UPDATES=$(grep -Ec \
  '\[OPT-FACTORS\].*klt=[1-9][0-9]*.*dense=[1-9][0-9]*.*usable=1' \
  "$VIO_LOG" || true)
[ "$OPTIMIZER_SUCCESSFUL_UPDATES" -gt 0 ] || \
  fail "no usable model update contained the expected factor families"
MARGINALIZATION_FAILURES=$(grep -Ec \
  '\[OPT\]: .*marginalization failed|\[OPT\]: marginalization prior' "$VIO_LOG" || true)
[ "$MARGINALIZATION_FAILURES" -eq 0 ] || fail "optimizer marginalization failed ${MARGINALIZATION_FAILURES} times"
GRAPH_RESETS=$(grep -Ec \
  '\[OPT\]: graph reset required|\[OPT\]: controlled reset after graph failure' "$VIO_LOG" || true)
[ "$GRAPH_RESETS" -eq 0 ] || fail "optimizer requested a graph reset ${GRAPH_RESETS} times"
# The same bounded-lag check of the asynchronous model stream as the Oxford runner; the pose extractor of the
# display flow accepts only runs that passed it.
ASYNC_MAX_LAG_FRAMES=$(yaml_scalar "$CONFIG" opt_pc_async_inference_max_lag_frames)
ASYNC_MAX_LAG_SECONDS=$(yaml_scalar "$CONFIG" opt_pc_async_inference_max_lag_seconds)
ASYNC_EVENT_COUNT=$(grep -Fc '[OPT-PC-ASYNC]' "$VIO_LOG" || true)
ASYNC_VALIDATION_JSON="$RUN_DIR/async_inference_validation.json"
"$ASYNC_LOG_PYTHON" "$ASYNC_LOG_VALIDATOR" \
  --log "$VIO_LOG" \
  --max-lag-frames "${ASYNC_MAX_LAG_FRAMES:-4}" \
  --max-lag-seconds "${ASYNC_MAX_LAG_SECONDS:-0.5}" \
  --min-completion-lag-frames "$ASYNC_MIN_COMPLETION_LAG_FRAMES" \
  --output "$ASYNC_VALIDATION_JSON" || \
  fail "asynchronous inference log validation failed; see ${ASYNC_VALIDATION_JSON}"
[ -s "$ASYNC_VALIDATION_JSON" ] || fail "async inference validator produced no JSON summary"
[ -s "$RUN_DIR/capture.bag" ] || fail "algorithm-output recorder produced no bag"
rosbag info "$RUN_DIR/capture.bag" >"$RUN_DIR/capture.info.txt"
require_recorded_topic ${FF3D_TOPIC_NS}/depth "$RUN_DIR/capture.info.txt"
require_recorded_topic ${FF3D_TOPIC_NS}/poses "$RUN_DIR/capture.info.txt"
require_recorded_topic ${ESTIMATOR_NS}/vistream_output_state "$RUN_DIR/capture.info.txt"
require_recorded_topic ${ESTIMATOR_NS}/pose_imu "$RUN_DIR/capture.info.txt"

{
  echo "status=complete"
  echo "utc_finish=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "serial_exit_code=0"
  echo "serial_completed=true"
  echo "async_event_count=${ASYNC_EVENT_COUNT}"
  echo "async_log_validation=passed"
  echo "estimate_rows=${ESTIMATE_ROWS}"
  echo "estimate_span=${ESTIMATE_SPAN}"
  echo "optimizer_successful_updates=${OPTIMIZER_SUCCESSFUL_UPDATES}"
  echo "model_single_frame_calls=${MODEL_SINGLE_FRAME_CALLS}"
  echo "model_batch_calls=${MODEL_BATCH_CALLS}"
  echo "model_requested_frames=${MODEL_REQUESTED_FRAMES}"
  echo "marginalization_failures=${MARGINALIZATION_FAILURES}"
  echo "graph_resets=${GRAPH_RESETS}"
  echo "capture_bag_bytes=$(stat -c %s "$RUN_DIR/capture.bag")"
} >>"$RUN_DIR/run_manifest.env"
package_vistream_output
echo "vistream_output_bytes=$(stat -c %s "$RUN_DIR/run.vistream.h5")" >>"$RUN_DIR/run_manifest.env"
touch "$RUN_DIR/completed.marker"

echo "${EXPERIMENT_LABEL} run complete: $RUN_DIR"
echo "Evaluate with: ${SCRIPT_DIR}/vistream_pipeline.py evaluate ${EXPERIMENT_PROFILE} --run-dir '$RUN_DIR'"
