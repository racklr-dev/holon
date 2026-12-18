#!/bin/sh
# Run the real-text LM comparisons documented in docs/LM-RESULTS.md.
# Usage: bench/scripts/run-lm-bench.sh [small|large|long|all]
# Needs data slices from bench/scripts/fetch-lm-data.sh and uv for the torch baselines.
set -eu
mode="${1:-small}"
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"

for f in data/tinystories_valid_200k.txt data/enwik8_200k.txt \
         data/tinystories_valid_1m.txt data/enwik8_1m.txt; do
  [ -f "$f" ] || { echo "missing $f; run bench/scripts/fetch-lm-data.sh" >&2; exit 1; }
done

run_jolt() {
  jolt -A:bench -e "(require '[holon.bench.lm-suite :as suite]) (suite/-main \"$1\")"
}

case "$mode" in
  small)
    run_jolt small
    for f in data/tinystories_valid_200k.txt data/enwik8_200k.txt; do
      for seed in 1 2 3; do
        uv run --python 3.12 --with torch python bench/baselines_torch.py \
          "$f" 2000 0.01 "$seed" small 256
      done
    done
    ;;
  large)
    run_jolt large
    for f in data/tinystories_valid_1m.txt data/enwik8_1m.txt; do
      for seed in 1 2 3; do
        uv run --python 3.12 --with torch python bench/baselines_torch.py \
          "$f" 2000 0.01 "$seed" large 256
      done
    done
    ;;
  long)
    run_jolt long
    ;;
  all)
    "$0" small
    "$0" large
    "$0" long
    ;;
  *)
    echo "usage: $0 [small|large|long|all]" >&2
    exit 2
    ;;
esac
