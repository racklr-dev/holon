#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PROJECT="$(cd "$HERE/.." && pwd)"
BNM_DIR="${BNM_DIR:-/Users/yogthos/src/bayesian-news-model}"

if [ ! -d "$BNM_DIR/src/bnm" ]; then
  echo "bnm source not found under BNM_DIR=$BNM_DIR (set BNM_DIR to the bayesian-news-model checkout)" >&2
  exit 2
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/bnm-oracle.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

cat > "$WORK/deps.edn" <<EOF2
{:jolt/min-version "0.8.35"
 :paths ["$PROJECT/scenarios/src" "$PROJECT/oracle/src"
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

cd "$WORK"
MODE="${1:-synthetic}"
OUT="${2:-}"
case "$MODE" in
  synthetic)
    OUT="${OUT:-$PROJECT/fixtures/synthetic-parity.edn}"
    OUT="$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
    jolt -m bnm-oracle.runner synthetic "$OUT"
    ;;
  slice)
    OUT="${OUT:-$PROJECT/fixtures/slice-parity.edn}"
    OUT="$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
    jolt -m bnm-oracle.runner slice "$OUT"
    ;;
  snapshot)
    OUT="${2:-$PROJECT/fixtures/synthetic-seed.bnm}"
    OUT2="${3:-$PROJECT/fixtures/synthetic-seed-expected.edn}"
    OUT="$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
    OUT2="$(cd "$(dirname "$OUT2")" && pwd)/$(basename "$OUT2")"
    if [ "$OUT" = "$OUT2" ]; then
      echo "snapshot needs distinct seed (.bnm) and expected (.edn) output paths" >&2
      exit 2
    fi
    jolt -m bnm-oracle.runner snapshot "$OUT" "$OUT2"
    ;;
  *)
    echo "usage: $0 {synthetic|slice} [out.edn] | snapshot [out.bnm expected.edn]" >&2
    exit 2
    ;;
esac
