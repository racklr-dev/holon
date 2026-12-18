#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BNM_DIR="${BNM_DIR:-/Users/yogthos/src/bayesian-news-model}"
BNM_AB_WORK="${BNM_AB_WORK:-$HERE/stage1b-work}"
export BNM_DIR BNM_AB_WORK

if [ ! -d "$BNM_DIR/src/bnm" ]; then
  echo "bnm source not found under BNM_DIR=$BNM_DIR (set BNM_DIR to the bayesian-news-model checkout)" >&2
  exit 2
fi

MODE="${1:-}"
case "$MODE" in
  stage0|stage1a|stage1a-mw|stage1b-filter|stage1b-prep|stage1b|stage2d-horizon|stage2d-live|stage2d-adapter|stage2d-eval|stage3-real|stage3-real-test|stage3-report|stage3-diag|stage3-parity|phase7-test|phase7-b1|phase7-b2|phase7-newsroom|phase7-stage3-report|phase7-b1b2-report|report|report-mw|report-1b) ;;
  *) echo "usage: BNM_DIR=... $0 {stage0|stage1a|stage1a-mw|stage1b-filter|stage1b-prep|stage1b|stage2d-horizon|stage2d-live|stage2d-adapter|stage2d-eval|stage3-real|stage3-real-test|stage3-report|stage3-diag|stage3-parity|phase7-test|phase7-b1|phase7-b2|phase7-newsroom|phase7-stage3-report|phase7-b1b2-report|report|report-mw|report-1b} [result-file]" >&2; exit 2 ;;
esac

if [ "$MODE" = "stage1b-filter" ]; then
  mkdir -p "$BNM_AB_WORK"
  awk -F'\t' '$1>768{exit} $1>=469' "$BNM_DIR/data/bins/gdelt.tsv" > "$BNM_AB_WORK/gdelt-469-768.tsv"
  wc -l "$BNM_AB_WORK/gdelt-469-768.tsv"
  shasum -a 256 "$BNM_AB_WORK/gdelt-469-768.tsv" | cut -d' ' -f1
  exit 0
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/bnm-ab.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

cat > "$WORK/deps.edn" <<EOF2
{:jolt/min-version "0.8.35"
 :paths ["$HERE/src" "$ROOT/src" "$ROOT/resources"
         "$BNM_DIR/src" "$BNM_DIR/resources" "$BNM_DIR/tools"]
 :deps {io.github.jlt-commons/augur
        {:git/url "https://github.com/jlt-commons/augur"
         :git/tag "v0.30.0"
         :git/sha "3a9eb99f6bd25b0c98b6e337fec43ffbd6eb0b64"}
        io.github.jlt-commons/dodeca
        {:git/url "https://github.com/jlt-commons/dodeca"
         :git/tag "v0.1.4"
         :git/sha "ef23763cd1f59437cbe26c2a628ebcba89842b14"}}}
EOF2

case "$MODE" in
  report)
    RESULT="${2:-$HERE/results/stage1a.edn}"
    RESULT="$(cd "$(dirname "$RESULT")" && pwd)/$(basename "$RESULT")"
    (cd "$WORK" && BNM_AB_STAGE1A="$RESULT" jolt -e "(require 'bnm-ab.report)")
    ;;
  report-mw)
    RESULT="${2:-$HERE/results/stage1a-multiworld.edn}"
    RESULT="$(cd "$(dirname "$RESULT")" && pwd)/$(basename "$RESULT")"
    (cd "$WORK" && BNM_AB_MW="$RESULT" jolt -m bnm-ab.report-mw)
    ;;
  report-1b)
    RESULT="${2:-$HERE/results/stage1b.edn}"
    RESULT="$(cd "$(dirname "$RESULT")" && pwd)/$(basename "$RESULT")"
    (cd "$WORK" && BNM_AB_STAGE1B="$RESULT" jolt -m bnm-ab.report-1b)
    ;;
  stage1a-mw)
    (cd "$WORK" && env ${BNM_AB_REFERENCE:+BNM_AB_REFERENCE=$BNM_AB_REFERENCE} ${BNM_AB_WORLDS:+BNM_AB_WORLDS=$BNM_AB_WORLDS} jolt -m bnm-ab.stage1a-mw)
    ;;
  stage1b)
    (cd "$WORK" && env BNM_AB_UNITS="${BNM_AB_UNITS:-raw}" BNM_AB_MC_SEEDS="${BNM_AB_MC_SEEDS:-1}" jolt -m bnm-ab.stage1b)
    ;;
  stage2d-horizon)
    (cd "$WORK" && env BNM_AB_HORIZON_MODE="${BNM_AB_HORIZON_MODE:-synthetic}" ${BNM_AB_WORLDS:+BNM_AB_WORLDS=$BNM_AB_WORLDS} jolt -m bnm-ab.stage2d-horizon)
    ;;
  stage2d-adapter)
    (cd "$WORK" && jolt -m bnm-ab.lattice-adapter-test)
    ;;
  stage2d-eval)
    (cd "$WORK" && env BNM_AB_EVAL_MODE="${BNM_AB_EVAL_MODE:-parity}" ${BNM_AB_WORLDS:+BNM_AB_WORLDS=$BNM_AB_WORLDS} jolt -m bnm-ab.stage2d-eval)
    ;;
  stage3-real)
    (cd "$WORK" && env BNM_AB_DATA_DIR="${BNM_AB_DATA_DIR:-$BNM_DIR/data/bins}" ${BNM_AB_STAGE3_CONFIG:+BNM_AB_STAGE3_CONFIG=$BNM_AB_STAGE3_CONFIG} ${BNM_AB_STAGE3_FROM:+BNM_AB_STAGE3_FROM=$BNM_AB_STAGE3_FROM} ${BNM_AB_STAGE3_EVAL_FROM:+BNM_AB_STAGE3_EVAL_FROM=$BNM_AB_STAGE3_EVAL_FROM} ${BNM_AB_STAGE3_EVAL_TO:+BNM_AB_STAGE3_EVAL_TO=$BNM_AB_STAGE3_EVAL_TO} ${BNM_AB_STAGE3_SIMS:+BNM_AB_STAGE3_SIMS=$BNM_AB_STAGE3_SIMS} ${BNM_AB_STAGE3_HOLD_SCORED:+BNM_AB_STAGE3_HOLD_SCORED=$BNM_AB_STAGE3_HOLD_SCORED} ${BNM_AB_STAGE3_TAG:+BNM_AB_STAGE3_TAG=$BNM_AB_STAGE3_TAG} ${BNM_AB_STAGE3_OUT:+BNM_AB_STAGE3_OUT=$BNM_AB_STAGE3_OUT} ${BNM_AB_STAGE3_SEED_OFFSET:+BNM_AB_STAGE3_SEED_OFFSET=$BNM_AB_STAGE3_SEED_OFFSET} ${BNM_AB_STAGE3_SLICE_SHA:+BNM_AB_STAGE3_SLICE_SHA=$BNM_AB_STAGE3_SLICE_SHA} ${BNM_AB_STAGE3_ARCHIVE_DIR:+BNM_AB_STAGE3_ARCHIVE_DIR=$BNM_AB_STAGE3_ARCHIVE_DIR} BNM_AB_STAGE3_HOLON_EXTRA="${BNM_AB_STAGE3_HOLON_EXTRA:-}" jolt -m bnm-ab.stage3-real)
    ;;
  stage3-real-test)
    (cd "$WORK" && jolt -m bnm-ab.stage3-real-test)
    ;;
  stage3-report)
    (cd "$WORK" && env BNM_AB_STAGE3_SUMMARY="${BNM_AB_STAGE3_SUMMARY:-/tmp/stage3-holon.edn}" ${BNM_AB_STAGE3_BNM_RUN:+BNM_AB_STAGE3_BNM_RUN=$BNM_AB_STAGE3_BNM_RUN} ${BNM_AB_STAGE3_REPORT_OUT:+BNM_AB_STAGE3_REPORT_OUT=$BNM_AB_STAGE3_REPORT_OUT} jolt -m bnm-ab.stage3-report)
    ;;
  stage3-diag)
    (cd "$WORK" && env BNM_AB_STAGE3_HOLON_DIAGS="${BNM_AB_STAGE3_HOLON_DIAGS:-baseline=/tmp/stage3-holon.edn}" ${BNM_AB_STAGE3_BNM_RUN:+BNM_AB_STAGE3_BNM_RUN=$BNM_AB_STAGE3_BNM_RUN} ${BNM_AB_STAGE3_DIAG_OUT:+BNM_AB_STAGE3_DIAG_OUT=$BNM_AB_STAGE3_DIAG_OUT} jolt -m bnm-ab.stage3-diag)
    ;;
  stage3-parity)
    (cd "$WORK" && env BNM_AB_PARITY_MODE="${BNM_AB_PARITY_MODE:-synthetic}" BNM_AB_PARITY_BINS="${BNM_AB_PARITY_BINS:-20}" BNM_AB_PARITY_SEED="${BNM_AB_PARITY_SEED:-42}" ${BNM_AB_DATA_DIR:+BNM_AB_DATA_DIR=$BNM_AB_DATA_DIR} jolt -m bnm-ab.stage3-parity)
    ;;
  phase7-test)
    (cd "$WORK" && jolt -m bnm-ab.phase7-test)
    ;;
  phase7-newsroom)
    (cd "$WORK" && env BNM_AB_NEWSROOM_OUT="${BNM_AB_NEWSROOM_OUT:-/tmp/newsroom-stream.edn}" jolt -m bnm-ab.phase7-run --mode newsroom)
    ;;
  phase7-b1)
    (cd "$WORK" && env BNM_AB_PHASE7_MODE="${BNM_AB_PHASE7_MODE:-all}" ${BNM_AB_PHASE7_OUT:+BNM_AB_PHASE7_OUT=$BNM_AB_PHASE7_OUT} ${BNM_AB_PHASE7_WORK:+BNM_AB_PHASE7_WORK=$BNM_AB_PHASE7_WORK} ${BNM_AB_CHALLENGE_DIR:+BNM_AB_CHALLENGE_DIR=$BNM_AB_CHALLENGE_DIR} ${BNM_AB_STAGE1B_WORK:+BNM_AB_STAGE1B_WORK=$BNM_AB_STAGE1B_WORK} ${BNM_AB_STAGE3_BASELINE_DIR:+BNM_AB_STAGE3_BASELINE_DIR=$BNM_AB_STAGE3_BASELINE_DIR} jolt -m bnm-ab.phase7-run --mode b1)
    ;;
  phase7-b2)
    (cd "$WORK" && env BNM_AB_PHASE7_MODE="${BNM_AB_PHASE7_MODE:-all}" ${BNM_AB_PHASE7_OUT:+BNM_AB_PHASE7_OUT=$BNM_AB_PHASE7_OUT} ${BNM_AB_PHASE7_WORK:+BNM_AB_PHASE7_WORK=$BNM_AB_PHASE7_WORK} ${BNM_AB_CHALLENGE_DIR:+BNM_AB_CHALLENGE_DIR=$BNM_AB_CHALLENGE_DIR} ${BNM_AB_STAGE1B_WORK:+BNM_AB_STAGE1B_WORK=$BNM_AB_STAGE1B_WORK} ${BNM_AB_STAGE3_BASELINE_DIR:+BNM_AB_STAGE3_BASELINE_DIR=$BNM_AB_STAGE3_BASELINE_DIR} jolt -m bnm-ab.phase7-run --mode b2)
    ;;
  phase7-stage3-report)
    (cd "$WORK" && env BNM_AB_CHALLENGE_DIR="${BNM_AB_CHALLENGE_DIR:-/tmp/stage3-challenge}" ${BNM_AB_PHASE7_STAGE3_REPORT_EDN:+BNM_AB_PHASE7_STAGE3_REPORT_EDN=$BNM_AB_PHASE7_STAGE3_REPORT_EDN} ${BNM_AB_PHASE7_STAGE3_REPORT_TXT:+BNM_AB_PHASE7_STAGE3_REPORT_TXT=$BNM_AB_PHASE7_STAGE3_REPORT_TXT} jolt -m bnm-ab.phase7-run --mode stage3-report)
    ;;
  phase7-b1b2-report)
    (cd "$WORK" && env ${BNM_AB_B1_EDN:+BNM_AB_B1_EDN=$BNM_AB_B1_EDN} ${BNM_AB_B2_EDN:+BNM_AB_B2_EDN=$BNM_AB_B2_EDN} ${BNM_AB_B1_TXT:+BNM_AB_B1_TXT=$BNM_AB_B1_TXT} ${BNM_AB_B2_TXT:+BNM_AB_B2_TXT=$BNM_AB_B2_TXT} jolt -m bnm-ab.phase7-b1b2-report)
    ;;
  *)
    (cd "$WORK" && jolt -m "bnm-ab.$MODE")
    ;;
esac
