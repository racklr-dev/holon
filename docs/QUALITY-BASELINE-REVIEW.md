# Quality baseline review (schema 2)

Baseline refreshed from a clean archive of commit `0698b40` (the commit before
this baseline-only change) using `jolt metrics-baseline` with the pinned
jolt-metrics v0.9.0 implementation and the deterministic static profile
(`:git false :abstractions false`). No dirty/uncommitted files were involved
and no source code was changed to make the gate pass.

## Provenance and deltas (pre-refresh gate vs previous schema-2 baseline `18e2366` / source `27cc713`)

- Clean analysis at `0698b40`: files=255, unreadable=0, functions=3756,
  loc=83094, maintainability-avg=55.431, queue=805 (301 critical / 504
  warning), lints=77 (72 info / 5 warning / 0 error), duplicate families=129,
  duplicate-top-level-defs=0.
- Queue delta vs previous schema-2 baseline: fixed=2, improved=1, worse=81,
  new=7, unchanged=716, not-analyzed=0. The new entries are the landed
  S1b-2 stopped baseline (`adoption-criteria-for-arm`, `allowed-add-edges`,
  `frozen-deficit-check`, `run-full!`, `run-preflight!`) plus GLA workspace
  thread-safety/plain-mix split (`stream-advance*`,
  `stream-mix-plain-region`). The notable worse critical entries are
  `bench/spatial_e6 run-dataset-arm` 11.14->15.27, `run-e6` 11.50->13.62,
  `spatial/online step` 17.53->18.86, `make-map` 15.27->16.24 and
  `repulsion-work-clj!` 15.96->16.72. Most of the remaining `worse` entries
  are small reach/fan-out score shifts across existing spatial/GLA/online
  functions caused by the new helper/function graph (e.g. spatial_e6 landed
  functions and GLA `stream-mix-plain-region` increasing reach), not new
  defects or rewritten existing functions.
- Lint delta: **new-or-worse warning/error = 0**; new-info=1; fixed=0. The new
  info lint is a redundant nested `*` expression in
  `stream-mix-plain-region` shared structurally with `stream-mix-region`
  (kept separate for the native SWA specialization; info-level only). The 5
  remaining warning lints are all in the landed opt-in S1b-2 files
  (`spatial_e6.clj` single-logical-operand; `spatial/online.clj` 3x
  missing-else + redundant-let); zero errors, and no non-S1b-2 warnings.
- Duplicate-family ratchet: 129 canonical families unchanged;
  duplicate-top-level-defs=0. The landed S1b-2 baseline's shadowed
  `adoption-criteria` duplicate was removed and the
  `arm-end-row`/`find-bootstrap` family was resolved in `aad3d95`; source
  hygiene now scans all files with no parked-S1b-2 exclusions. The inventory
  and intentional-family rationale are in `docs/DUPLICATION-NOTES.md`.

## Review disposition

- The landed S1b-2 files are the stopped preflight baseline (`04333ce`,
  preflight FAIL 15/15, not adopted, defaults unchanged; scope-change
  amendment `0698b40` pauses P-S1b2 and marks `spatial.online`
  opt-in/unvalidated). The GLA and online changes are correctness/perf/
  thread-safety fixes covered by new regression tests. Accepted queue debt is
  recorded here rather than hidden; the gate reports deltas on every run and
  the refactoring queue remains the guide for future reductions.
- Future changes fail on any new duplicate family or duplicate top-level
  definition, any new/worse warning/error lint, and any new/worse queue entry
  relative to this reviewed baseline.
- Verification after committing this baseline-only change: clean-archive
  `jolt quality` exits 0 with zero deltas, and `jolt -M:quality selftest`
  passes (15 tests / 76 assertions); clean-archive full metrics report
  (`jolt metrics-report`) exits 0 with the same core counts plus
  abstractions, and `docs/S1C-C0-RESULTS.md` records the clean-archive
  suites and C0 runner verification at `0698b40` source.
