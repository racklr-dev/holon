# Quality baseline review (schema 2)

Baseline refreshed from a clean archive of commit `27cc713` (the commit before
this baseline-only change) using `jolt -M:quality baseline` with the pinned
jolt-metrics v0.9.0 implementation and the deterministic static profile
(`:git false :abstractions false`). No dirty/parked files were involved and no
source code was changed to make the gate pass.

## Provenance and deltas (pre-refresh gate vs schema-1 baseline `06f15ac`)

- Clean analysis at `27cc713`: files=255, unreadable=0, functions=3721,
  loc=82107, maintainability-avg=55.448, queue=800 (301 critical / 499
  warning), lints=76, duplicate families=129, duplicate-top-level-defs=0.
- Queue delta vs `06f15ac` baseline: fixed=23, improved=37, worse=107,
  new=193, unchanged=463. The new/worse entries are the C0/benchmark fixtures
  and audit/perf helper functions added since the initial baseline (top new
  critical entries include `pnb-run-chunk!`, `phase-split`, `touch-pairs`,
  `placement-candidate-info`, `segments-in-inactive-columns`, `split-compute`,
  `uniform-touch-active`, `fast-touch-active`, `process-due`,
  `phase-merge-slow`, `stream-mix-region`, `stream-out-region`). Existing
  monoliths were reduced (for example lattice `observe!` cognitive 181->9,
  `forecast-multistep` 233->55; region commit hot paths lowered; see
  `docs/PERFORMANCE-EVIDENCE.md`).
- Lint delta: **new-or-worse warning/error = 0**; new-info=3; fixed=28. All
  5 remaining warning/error lints are in parked S1b-2 files
  (`bench/src/holon/bench/spatial_e6.clj`, `src/holon/spatial/online.clj`);
  non-parked warning/error lints are zero.
- Duplicate-family ratchet (baseline schema 2): 129 canonical families are
  recorded as the grandfather baseline; duplicate-top-level-defs=0. The
  inventory and intentional-family rationale are in
  `docs/DUPLICATION-NOTES.md` (down from 199 observed at `476f350`; 63->4 in
  demos/doom; 7 canonical/schema pairs removed; pure/native parity twins and
  frozen fixtures intentionally kept).

## Review disposition

- Schema-1 baseline lacked `:duplicates`, so schema 2 requires this explicit
  refresh; future changes fail on any new duplicate family or duplicate
  top-level definition, any new/worse warning/error lint, and any new/worse
  queue entry relative to this reviewed baseline.
- Remaining complexity debt is static analysis of working, tested C0/benchmark
  and hot-path code. It is recorded here as intentionally accepted baseline
  debt rather than hidden: the gate reports deltas on every run, and the
  refactoring queue remains the guide for future reductions.
- Verification after committing this baseline: clean-archive `jolt quality`
  exits 0, `jolt -M:quality selftest` passes (15 tests/76 assertions), and
  full `jolt metrics-report` (git+abstractions) on a clean clone at `39b90c5`
  exits 0 with the same core counts plus abstractions=50: files=255, lints=76,
  queue=800 (301 critical/499 warning), duplicates=129, duplicate-defs=0,
  maintainability-avg=55.448, functions=3721, loc=82107.
