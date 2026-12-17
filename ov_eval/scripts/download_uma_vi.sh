#!/usr/bin/env bash
# Resumably download and verify every file in the official UMA-VI Zenodo record.
set -Eeuo pipefail

DESTINATION=${1:?usage: download_uma_vi.sh DESTINATION_DIR}
JOBS=${JOBS:-4}
RECORD_ID=${UMA_VI_ZENODO_RECORD_ID:-7809282}
API_URL="https://zenodo.org/api/records/${RECORD_ID}"

fail() {
  echo "[download-uma-vi] ERROR: $*" >&2
  exit 1
}

[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || fail "JOBS must be a positive integer"
command -v curl >/dev/null 2>&1 || fail "curl is required"
command -v jq >/dev/null 2>&1 || fail "jq is required"
command -v md5sum >/dev/null 2>&1 || fail "md5sum is required"
mkdir -p "$DESTINATION"
DESTINATION=$(realpath "$DESTINATION")

metadata=$(mktemp)
computed_checksums=$(mktemp)
trap 'rm -f "$metadata" "$computed_checksums"' EXIT
curl -fsSL --retry 8 --retry-delay 3 "$API_URL" -o "$metadata"
jq -e --argjson record "$RECORD_ID" '.id == $record and (.files | length > 0)' "$metadata" >/dev/null || \
  fail "unexpected Zenodo metadata"
cp "$metadata" "$DESTINATION/zenodo-record-${RECORD_ID}.json"

echo "Downloading UMA-VI record ${RECORD_ID} with ${JOBS} workers into ${DESTINATION}"
jq -r '.files[] | [.key, .links.self, (.size | tostring)] | @tsv' "$metadata" | \
  xargs -P "$JOBS" -n 3 bash -c '
    set -Eeuo pipefail
    destination=$1
    name=$2
    url=$3
    expected=$4
    output=${destination}/${name}
    current=0
    [ ! -f "$output" ] || current=$(stat -c %s "$output")
    if [ "$current" -eq "$expected" ]; then
      echo "SKIP ${name} (${current} bytes)"
      exit 0
    fi
    echo "START ${name} (${current}/${expected} bytes)"
    curl -fsSL --retry 8 --retry-delay 3 -C - -o "$output" "$url"
    actual=$(stat -c %s "$output")
    [ "$actual" -eq "$expected" ] || {
      echo "SIZE MISMATCH ${name}: ${actual} != ${expected}" >&2
      exit 1
    }
    echo "DONE ${name} (${actual} bytes)"
  ' _ "$DESTINATION"

while IFS=$'\t' read -r name expected; do
  actual=$(stat -c %s "$DESTINATION/$name")
  [ "$actual" -eq "$expected" ] || fail "size mismatch after download: $name"
done < <(jq -r '.files[] | [.key, (.size | tostring)] | @tsv' "$metadata")

echo "Computing each downloaded file once and checking its Zenodo MD5"
while IFS=$'\t' read -r name checksum; do
  case "$checksum" in
    md5:*) expected=${checksum#md5:} ;;
    *) fail "unsupported Zenodo checksum for ${name}: ${checksum}" ;;
  esac
  actual=$(md5sum "$DESTINATION/$name" | awk '{print $1}')
  [ "$actual" = "$expected" ] || fail "Zenodo MD5 mismatch: $name"
  printf '%s\t%s\n' "$name" "$actual" >>"$computed_checksums"
  echo "MD5 $name OK"
done < <(jq -r '.files[] | [.key, .checksum] | @tsv' "$metadata")

echo "Cross-checking the dataset's checksum.md5 without rereading the archives"
while read -r expected path; do
  name=${path#./}
  actual=$(awk -F '\t' -v name="$name" '$1 == name { print $2; exit }' "$computed_checksums")
  [ -n "$actual" ] || fail "official checksum references an unknown file: $name"
  [ "$actual" = "$expected" ] || fail "official MD5 mismatch: $name"
done <"$DESTINATION/checksum.md5"
echo "UMA-VI full-record download and all checksum verification complete"
