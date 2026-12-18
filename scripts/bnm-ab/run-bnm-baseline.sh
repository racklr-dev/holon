#!/usr/bin/env bash
# Run the bnm baseline lane of the Stage 3 bounded backtest without touching
# the bnm checkout. Work dir defaults to /tmp/stage3-bnm-work; the resulting
# run directory is data/runs/<BNM_AB_STAGE3_NAME> inside it.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BNM_DIR="${BNM_DIR:-/Users/yogthos/src/bayesian-news-model}"
SLICE="${BNM_AB_DATA_DIR:-/tmp/stage3-subset/bins}"
WORK="${BNM_AB_BNM_WORK:-/tmp/stage3-bnm-work}"

if [ ! -d "$BNM_DIR/src/bnm" ]; then
  echo "bnm source not found under BNM_DIR=$BNM_DIR" >&2; exit 2
fi
if [ ! -f "$SLICE/gdelt.tsv" ]; then
  echo "slice not found: $SLICE/gdelt.tsv" >&2; exit 2
fi
mkdir -p "$WORK/data/runs"
ln -sfn "$SLICE" "$WORK/data/bins"
cat > "$WORK/deps.edn" <<EOF2
{:jolt/min-version "0.8.35"
 :paths ["$BNM_DIR/src" "$BNM_DIR/resources" "$BNM_DIR/tools"]
 :deps {io.github.jlt-commons/augur
        {:git/url "https://github.com/jlt-commons/augur"
         :git/tag "v0.30.0"
         :git/sha "3a9eb99f6bd25b0c98b6e337fec43ffbd6eb0b64"}
        io.github.jlt-commons/dodeca
        {:git/url "https://github.com/jlt-commons/dodeca"
         :git/tag "v0.1.4"
         :git/sha "ef23763cd1f59437cbe26c2a628ebcba89842b14"}}}
EOF2
(cd "$WORK" && jolt -e "(load-file \"$HERE/stage3_bnm_baseline.clj\")")
echo "bnm run dir: $WORK/data/runs/${BNM_AB_STAGE3_NAME:-q-subset}"
