#!/usr/bin/env bash
# Run one Phase 7 Stage 3 challenge arm on the bounded GDELT slice.
#
# Required env:
#   BNM_AB_DATA_DIR       scratch bins dir containing gdelt.tsv (slice 2765..2969)
#   BNM_AB_CHALLENGE_DIR  scratch output workspace (outside the repo)
# Optional env:
#   BNM_DIR               bayesian-news-model checkout (default user path)
#   JOLT_WORKERS          explicit worker count for this arm (default 4)
#
# Usage: scripts/bnm-ab/run-challenge.sh <arm>
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
EXPECTED_SHA="26093e77b65f7ae0e187db5d0d2da469650ca4729bbfd0f9c9a195eddc6e6499"
ARM="${1:-}"

case "$ARM" in
  baseline)        EXTRA='{}' ;;
  cusum-on)        EXTRA='{:cusum-enabled true}' ;;
  disp-adaptive)   EXTRA='{:disp-update :adaptive-rate :disp-rate 0.2}' ;;
  alpha-l1-0.1)    EXTRA='{:alpha-l1 0.1}' ;;
  alpha-l1-1.0)    EXTRA='{:alpha-l1 1.0}' ;;
  prior-kind)      EXTRA='{:prior-normalize :kind}' ;;
  per-channel-cal) EXTRA='{:forecast-mode :per-channel :calib? true :coverage? true}' ;;
  per-channel-raw) EXTRA='{:forecast-mode :per-channel :calib? false :coverage? false}' ;;
  *) echo "usage: $0 {baseline|cusum-on|disp-adaptive|alpha-l1-0.1|alpha-l1-1.0|prior-kind|per-channel-cal|per-channel-raw}" >&2; exit 2 ;;
esac

: "${BNM_AB_DATA_DIR:?set BNM_AB_DATA_DIR to the scratch bins dir containing gdelt.tsv}"
: "${BNM_AB_CHALLENGE_DIR:?set BNM_AB_CHALLENGE_DIR to a scratch workspace outside the repo}"
SLICE="$BNM_AB_DATA_DIR/gdelt.tsv"
[ -f "$SLICE" ] || { echo "missing slice $SLICE" >&2; exit 2; }
SHA="$(shasum -a 256 "$SLICE" | cut -d' ' -f1)"
if [ "$SHA" != "$EXPECTED_SHA" ]; then
  echo "slice sha256 mismatch: got $SHA expected $EXPECTED_SHA" >&2
  exit 3
fi

DIR="$BNM_AB_CHALLENGE_DIR/arms/$ARM"
mkdir -p "$DIR"
SUMMARY="$DIR/summary.edn"
LOG="$DIR/run.log"
WORKERS="${JOLT_WORKERS:-4}"
export BNM_DIR="${BNM_DIR:-/Users/yogthos/src/bayesian-news-model}"
export JOLT_WORKERS="$WORKERS"
printf 'arm %s\noverride %s\nslice-sha256 %s\nworkers %s\nsummary %s\n' \
  "$ARM" "$EXTRA" "$SHA" "$WORKERS" "$SUMMARY" > "$DIR/meta.txt"

BNM_AB_DATA_DIR="$BNM_AB_DATA_DIR" \
BNM_AB_STAGE3_FROM=2023 \
BNM_AB_STAGE3_EVAL_FROM=2024 \
BNM_AB_STAGE3_EVAL_TO=2026 \
BNM_AB_STAGE3_SIMS=100 \
BNM_AB_STAGE3_HOLD_SCORED=0 \
BNM_AB_STAGE3_TAG="challenge-$ARM" \
BNM_AB_STAGE3_OUT="$SUMMARY" \
BNM_AB_STAGE3_SLICE_SHA="$SHA" \
BNM_AB_STAGE3_ARCHIVE_DIR="$DIR" \
BNM_AB_STAGE3_HOLON_EXTRA="$EXTRA" \
  "$HERE/run.sh" stage3-real > "$LOG" 2>&1

echo "arm $ARM done: $SUMMARY (slice $SHA, workers $WORKERS)"
grep -E '^(slice sha256|holon (dev|confirm|all))' "$LOG" | tail -8 || true
