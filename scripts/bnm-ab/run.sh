#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BNM_DIR="${BNM_DIR:-/Users/yogthos/src/bayesian-news-model}"

if [ ! -d "$BNM_DIR/src/bnm" ]; then
  echo "bnm source not found under BNM_DIR=$BNM_DIR (set BNM_DIR to the bayesian-news-model checkout)" >&2
  exit 2
fi

case "${1:-}" in
  stage0|stage1a|report) MODE="$1" ;;
  *) echo "usage: BNM_DIR=/path/to/bayesian-news-model $0 {stage0|stage1a|report}" >&2; exit 2 ;;
esac

WORK="$(mktemp -d "${TMPDIR:-/tmp}/bnm-ab.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

cat > "$WORK/deps.edn" <<EOF2
{:jolt/min-version "0.8.35"
 :paths ["$HERE/src" "$ROOT/src" "$ROOT/resources"
         "$BNM_DIR/src" "$BNM_DIR/resources"]
 :deps {io.github.jlt-commons/augur
        {:git/url "https://github.com/jlt-commons/augur"
         :git/tag "v0.30.0"
         :git/sha "3a9eb99f6bd25b0c98b6e337fec43ffbd6eb0b64"}
        io.github.jlt-commons/dodeca
        {:git/url "https://github.com/jlt-commons/dodeca"
         :git/tag "v0.1.4"
         :git/sha "ef23763cd1f59437cbe26c2a628ebcba89842b14"}}}
EOF2

if [ "$MODE" = "report" ]; then
  RESULT="${2:-$HERE/results/stage1a.edn}"
  RESULT="$(cd "$(dirname "$RESULT")" && pwd)/$(basename "$RESULT")"
  (cd "$WORK" && BNM_AB_STAGE1A="$RESULT" jolt -e "(require 'bnm-ab.report)")
else
  (cd "$WORK" && jolt -m "bnm-ab.$MODE")
fi
