# Duplication inventory and decisions (holon-3sh.22 / holon-3sh.24)

Snapshot source: clean archive scan with `jolt -M:quality report --fast`
(jolt-metrics v0.9.0) at commit `476f350` (253 files, 3,479 functions).
Before/after history:

- clean `06f15ac` baseline: 174 duplicate pairs, 630 queue entries, 118 lints.
- clean `a40210b` (after C0 + audit additions, before lint/dedup cleanup):
  196 duplicate pairs, 743 queue entries, 124 lints, 10 new-or-worse
  warning/error lint groups.
- clean `476f350` (after lint cleanup + canonical/arrays/scope/store/script
  helpers): 199 duplicate pairs, 753 queue entries, 96 lints (22
  warning/error remaining, all in active follow-up files or parked S1b-2),
  `duplicate-defs=0`. The pair count rose because new generic helpers
  (`holon.canonical` vs pending region schema dedup) and interpreted/native
  twins were added while the large demo/bench families remain in flight.

## Consolidated in this pass

- `scripts/bnm-ab`: `report.clj`, `report_mw.clj`, `report_1b.clj`-style
  report helpers and `b1.clj`/`b2.clj`/`phase7_report.clj` now share
  `bnm-ab.report-util` (`mean`, `sd`, `fmt`, `load-result`, `quantile-of`,
  `period-series`). 5 duplicate pairs removed.
- `holon.store`: plain and typed slow decoders share `decode-blob-slow`
  preserving error checks and private slow-path behavior.
- `holon.scope.discover`: `observe!` and `force-observe!` share
  `finish-observe`.
- `holon.arrays`: one deep-copy helper replaces scope's private clone; GLA
  adoption is pending `holon-c1t.2`.
- `holon.canonical`: quality runner uses shared canonical EDN/SHA-256; region
  schema dedup is pending active region work.

## Pending consolidation (tracked)

- Demos/doom duplicate families (reward traces vs round2, effectiveness
  v2-v5/run parse-args/action-counts/threshold helpers, tracker/e4 stats):
  active dedup pass; must preserve accepted Doom numbers and CLI flags.
- Region schema vs `holon.canonical` (pending region batch).
- Lattice model/track pool codec duplicates, lattice pure/native twins, agent
  policy/q argmax/softmax duplicates, memory GLA/pure math helpers, columns
  connections/TM sorted helpers, store decode wrappers: evaluate after active
  correctness/perf work; factor shared inner helpers where safe or document
  intentional parallel twins below.
- Parked S1b-2 (`bench/src/holon/bench/spatial_e6.clj`,
  `demos/doom/src/doom/spatial_e6.clj`, `src/holon/spatial/online.clj`, and
  their tests) are excluded until S1b-2 lands.

## Intentional parallel implementations

- Pure/native twins required for differential parity and `:kernels
  :interpreted` / pure reference tests (e.g. `holon.memory.gla` +
  `gla.pure`, `holon.lattice.kernels` pure/native pairs,
  `holon.spatial` interpreted/native embedding/SOM kernels,
  `holon.agent.policy` pure/native trace/softmax kernels,
  `holon.columns.spatial_pooler` kernels) are kept side by side where
  factoring would force boxing or remove the differential reference. They
  must stay semantically equivalent and are covered by parity tests.
- Demo/bench report scripts that are standalone command-line programs may keep
  thin wrappers over shared helpers so each script remains directly runnable
  without cross-script namespace coupling.
- `bench/src/holon/bench/s1c_c0_fixtures.clj` repeated fixture shapes are
  frozen pre-registration fixtures: consolidate only if exact fixture outputs
  and hashes/artifacts remain byte-identical.

## Gate and workflow

- `holon.quality` baseline schema 2 records canonical duplicate families
  (line/distance/endpoint-order independent) and the duplicate-top-level-def
  gate uses `holon.source-hygiene` (catching duplicate `def`/`defn`/
  `defmacro`/`defonce`/`deftest` etc., ignoring `declare`/`defmethod`, with
  parked S1b-2 exclusions).
- Before/after duplicate/lint evidence is required per fix group; helper reuse
  rules and canonical examples are in `docs/HELPER-REUSE-CHECKLIST.md`.
