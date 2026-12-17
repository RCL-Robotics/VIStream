#!/usr/bin/env bash
# Score one odometry estimate against ground truth with error_singlerun
# (ATE + segment RPE) and report how much of the GT timeline it covers.
#
# Usage:
#   eval_odom.sh <est_path> <gt_path> [align_mode]
#
# est_path is an estimate.txt (the rows after its "# Est Traj" marker), or a run
# directory: its estimate.txt, or ov_estimate.txt in a run recorded before the rename.
# gt_path may also be given as GT=<path>. align_mode is
# passed to error_singlerun (default posyaw). Set OUT=<file> to keep the raw
# error_singlerun output.
#
# Example:
#   eval_odom.sh run_dir/estimate.txt ov_data/tum_vi/dataset-room1_512_16.txt
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "${SCRIPT_DIR}/../.." && pwd)
WORKSPACE_ROOT=${CATKIN_WS:-$(cd -- "${REPO_ROOT}/../.." && pwd)}
EVAL_BIN="${EVAL_BIN:-${WORKSPACE_ROOT}/devel/lib/ov_eval/error_singlerun}"

err() { echo "[eval_odom] ERROR: $*" >&2; }
info() { echo "[eval_odom] $*"; }

if [ $# -lt 1 ]; then
  err "Usage: $0 <est_path> <gt_path> [align_mode]"
  err "  align_mode is passed to error_singlerun, default posyaw"
  exit 2
fi

EST="$1"
GT="${2:-${GT:-}}"
ALIGN="${3:-posyaw}"

if [ -d "$EST" ]; then
  if [ -f "$EST/estimate.txt" ] || [ ! -f "$EST/ov_estimate.txt" ]; then
    EST="$EST/estimate.txt"
  else
    EST="$EST/ov_estimate.txt"   # run directory recorded before the rename
  fi
fi

if [ ! -f "$EST" ]; then
  err "estimate file not found: $EST"
  exit 1
fi
if [ ! -x "$EVAL_BIN" ]; then
  err "error_singlerun binary not found at $EVAL_BIN"
  err "did you build ov_eval? (catkin build ov_eval)"
  exit 1
fi

if [ -z "${GT}" ]; then
  err "ground truth path missing: $0 <est> <gt> [align_mode]"
  exit 2
fi
if [ ! -f "$GT" ]; then
  err "ground truth file not found: $GT"
  exit 1
fi

# The odometry rows follow the "# Est Traj" marker of estimate.txt.
EST_ODOM=$(mktemp -t eval_odom_XXXXXX.txt)
trap 'rm -f "$EST_ODOM"' EXIT
awk '
  BEGIN { keep = 0 }
  /^# Est Traj/ { keep = 1; count = 0; next }
  /^#/          { keep = 0; next }
  keep && NF >= 8 { rows[++count] = $0 }
  END { for (row_index = 1; row_index <= count; row_index++) print rows[row_index] }
' "$EST" > "$EST_ODOM"

ODOM_N=$(wc -l < "$EST_ODOM")
if [ "$ODOM_N" -lt 2 ]; then
  err "fewer than two odometry rows in $EST (did the run initialize?)"
  exit 1
fi

# Add a TUM header so error_singlerun's loader is happy on its own.
TMP_WITH_HDR=$(mktemp -t eval_odom_hdr_XXXXXX.txt)
trap 'rm -f "$EST_ODOM" "$TMP_WITH_HDR"' EXIT
printf '# timestamp(s) tx ty tz qx qy qz qw\n' > "$TMP_WITH_HDR"
cat "$EST_ODOM" >> "$TMP_WITH_HDR"

# ------------------------------------------------------------------
# Coverage report — what slice of GT did the odom-only trajectory cover?
# ------------------------------------------------------------------
COV_REPORT=$(awk -v gt="$GT" -v est="$EST_ODOM" '
  FILENAME == est && /^[0-9]/ && NF >= 8 {
    if (!est_first) est_first = $1;
    est_last = $1; est_n++;
  }
  FILENAME == gt && /^[0-9]/ && NF >= 8 {
    if (!gt_first) gt_first = $1;
    gt_last = $1; gt_n++;
  }
  END {
    if (!est_n)            { print "EST_EMPTY"; exit }
    if (!gt_n)             { print "GT_EMPTY"; exit }
    est_span = est_last - est_first;
    gt_span  = gt_last  - gt_first;
    overlap_first = (est_first > gt_first) ? est_first : gt_first;
    overlap_last  = (est_last  < gt_last)  ? est_last  : gt_last;
    overlap_span  = (overlap_last > overlap_first) ? overlap_last - overlap_first : 0;
    printf "odom_n=%d  est_span=%.1fs  gt_span=%.1fs  overlap=%.1fs  bag_covered=%.1f%%\n",
      est_n, est_span, gt_span, overlap_span, 100*overlap_span/gt_span;
  }
' "$EST_ODOM" "$GT")

# ------------------------------------------------------------------
# Run error_singlerun (no DISPLAY → matplotlib falls back to non-GUI agg)
# ------------------------------------------------------------------
set +e
RAW=$(DISPLAY="" "$EVAL_BIN" "$ALIGN" "$GT" "$TMP_WITH_HDR" 2>&1)
EVAL_STATUS=$?
set -e
if [ -n "${OUT:-}" ]; then
  echo "$RAW" > "$OUT"
fi
if [ "$EVAL_STATUS" -ne 0 ]; then
  err "error_singlerun exited with status $EVAL_STATUS"
  echo "$RAW" >&2
  exit "$EVAL_STATUS"
fi

# ------------------------------------------------------------------
# Summarize
# ------------------------------------------------------------------
echo "=========================================="
echo " Odometry evaluation"
echo "=========================================="
echo "  Estimate : $EST"
echo "  GroundTr.: $GT"
echo "  Align    : $ALIGN"
echo
echo "Coverage  : $COV_REPORT"
echo
echo "$RAW" | awk '
  /Trajectory is a bad ratio/    { print "Warning   : " $0; next }
  /Absolute Trajectory Error/    { in_ate=1; next }
  /Relative Pose Error/          { in_ate=0; in_rpe=1; next }
  /Normalized Estimation Error/  { in_rpe=0; next }
  in_ate && /rmse_|mean_|min_|max_|std_/  { print "ATE       : " $0 }
  in_rpe && /seg /                        { print "RPE       : " $0 }
'

echo
echo "(use OUT=/path/to/log.txt to keep the raw eval output)"
