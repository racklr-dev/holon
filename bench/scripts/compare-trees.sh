#!/usr/bin/env bash
# Interleaved old-vs-new performance comparison from clean git archives.
# Usage: bench/scripts/compare-trees.sh OLD_REV NEW_REV [PAIRS=3]
# Exports both revisions with git archive, ensures both have holon.bench.lattice
# (copying it from NEW when OLD predates the scale bench), runs PAIRS
# interleaved old/new holon.bench.perf pairs plus one holon.bench.lattice pass
# per tree, and prints side-by-side min-of-runs tables.
set -euo pipefail
OLD="${1:?usage: compare-trees.sh OLD_REV NEW_REV [PAIRS]}"
NEW="${2:?usage: compare-trees.sh OLD_REV NEW_REV [PAIRS]}"
PAIRS="${3:-3}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
git rev-parse --verify "$OLD^{commit}" >/dev/null
git rev-parse --verify "$NEW^{commit}" >/dev/null
TMP="$(mktemp -d "${TMPDIR:-/tmp}/holon-perf-compare.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/old" "$TMP/new"
git archive "$OLD" | tar -x -C "$TMP/old"
git archive "$NEW" | tar -x -C "$TMP/new"
bench_dir() { if [ -d "$1/bench/src/holon/bench" ]; then echo "$1/bench/src/holon/bench"; else echo "$1/src/holon/bench"; fi; }
alias_for() { if [ -d "$1/bench/src/holon/bench" ]; then echo "-A:bench"; else echo "-A:test"; fi; }
OLD_BENCH="$(bench_dir "$TMP/old")"
NEW_BENCH="$(bench_dir "$TMP/new")"
OLD_ALIAS="$(alias_for "$TMP/old")"
NEW_ALIAS="$(alias_for "$TMP/new")"
if [ ! -f "$NEW_BENCH/lattice.clj" ]; then
  echo "new revision $NEW has no holon.bench.lattice" >&2; exit 2
fi
if [ ! -f "$OLD_BENCH/lattice.clj" ]; then
  cp "$NEW_BENCH/lattice.clj" "$OLD_BENCH/lattice.clj"
  echo "note: copied holon.bench.lattice from $NEW into $OLD (old revision predates the scale bench)"
fi
run() {
  tree="$1"; alias="$2"; ns="$3"; out="$4"
  (cd "$tree" && jolt "$alias" -m "$ns") > "$out" 2>&1 || { cat "$out" >&2; exit 1; }
}
uptime > "$TMP/load-start.txt"
for i in $(seq 1 "$PAIRS"); do
  run "$TMP/old" "$OLD_ALIAS" holon.bench.perf "$TMP/perf-old-$i.txt"
  run "$TMP/new" "$NEW_ALIAS" holon.bench.perf "$TMP/perf-new-$i.txt"
done
run "$TMP/old" "$OLD_ALIAS" holon.bench.lattice "$TMP/scale-old.txt"
run "$TMP/new" "$NEW_ALIAS" holon.bench.lattice "$TMP/scale-new.txt"
uptime > "$TMP/load-end.txt"
extract() {
  awk '/ min / {
    i=index($0," min "); label=substr($0,1,i-1); sub(/[[:space:]]+$/,"",label);
    rest=substr($0,i+5); split(rest,a," "); v=a[1]+0;
    if (!(label in best) || v < best[label]) { best[label]=v }
    if (!(label in seen)) { order[++n]=label; seen[label]=1 }
  } END { for (j=1;j<=n;j++) printf "%s\t%.4f\n", order[j], best[order[j]] }' "$@"
}
extract "$TMP"/perf-old-*.txt > "$TMP/perf-old.tsv"
extract "$TMP"/perf-new-*.txt > "$TMP/perf-new.tsv"
extract "$TMP/scale-old.txt" > "$TMP/scale-old.tsv"
extract "$TMP/scale-new.txt" > "$TMP/scale-new.tsv"
echo "old $OLD vs new $NEW: $PAIRS interleaved holon.bench.perf pairs + one holon.bench.lattice pass each"
echo "load start: $(cat "$TMP/load-start.txt")"
echo "load end:   $(cat "$TMP/load-end.txt")"
table() {
  old_tsv="$1"; new_tsv="$2"; title="$3"; unit="$4"
  echo "== $title (min $unit, old vs new) =="
  awk -F'\t' '
    NR==FNR { old[$1]=$2; order[++n]=$1; next }
    { new[$1]=$2 }
    END {
      printf "%-62s %12s %12s %10s\n", "row", "old", "new", "new/old"
      for (i=1;i<=n;i++) {
        k=order[i]; o=old[k]; nv=(k in new) ? new[k] : 0;
        ratio=(o>0 && (k in new)) ? sprintf("%.3f", nv/o) : "-";
        printf "%-62s %12.3f %12.3f %10s\n", k, o, nv, ratio
      }
    }' "$old_tsv" "$new_tsv"
}
table "$TMP/perf-old.tsv" "$TMP/perf-new.tsv" "holon.bench.perf" "us"
table "$TMP/scale-old.tsv" "$TMP/scale-new.tsv" "holon.bench.lattice" "ms"
