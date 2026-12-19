# Duplication inventory and decisions (holon-3sh.22 / holon-3sh.24)

Snapshot source: clean archive scan with `jolt -M:quality report --fast`
(jolt-metrics v0.9.0) at commit `6c9fb56` (255 files, 3,710 functions).
Before/after history:

- clean `06f15ac` baseline: 174 duplicate pairs, 630 queue entries, 118 lints.
- clean `a40210b` (after C0 + audit additions, before lint/dedup cleanup):
  196 duplicate pairs, 743 queue entries, 124 lints, 10 new-or-worse
  warning/error lint groups.
- clean `476f350` (after first lint cleanup + canonical/arrays/scope/store/
  script helpers): 199 duplicate pairs, 753 queue entries, 96 lints (22
  warning/error remaining); duplicates rose while new helpers/interpreted
  twins landed ahead of the demo/agent/region dedup passes.
- clean `18e2366` (after doom dedup, agent primitive traces, TM/lattice/GLA/
  region perf batches, canonical dedup, lint cleanup, and reviewed schema-2
  baseline refresh): **129 duplicate families** (199 -> 129, -35%), 800 queue
  entries, 76 lints with only 5 warning/error lints in spatial_e6/online
  files (then parked S1b-2; non-S1b-2 warning/error lints = 0),
  `duplicate-defs=0`, quality gate PASS against the reviewed baseline
  (`docs/QUALITY-BASELINE-REVIEW.md`).
- clean `0698b40` (after landing stopped S1b-2 WIP baseline `04333ce`,
  removing hygiene exclusions, deleting dead shadowed `adoption-criteria`,
  resolving `arm-end-row`/`find-bootstrap`, online/GLA/region/loop/lattice
  fixes, and timing cleanup; reviewed schema-2 baseline refresh): **129
  duplicate families** unchanged, 805 queue entries (7 new + 81 small
  reach/fan-out worse entries reviewed in
  `docs/QUALITY-BASELINE-REVIEW.md`), 77 lints (72 info / 5 warning / 0
  error; new-or-worse warning/error = 0, new-info = 1), `duplicate-defs=0`,
  quality gate PASS against the refreshed baseline.

## Consolidated in this pass

- `demos/doom`: duplicate families 63 -> 4 intentional pairs. Shared stats/
  bootstrap, CLI/actions, JSONL/fixture IO, reward analysis and demo Q helpers
  moved into `doom.shared-util`; accepted numeric/CLI output preserved.
- `scripts/bnm-ab`: report/stat/actual helpers and period/quantile helpers
  moved into `bnm-ab.report-util`; `report`, `report_mw`, `report_1b`,
  `b1`, `b2`, `phase7_report`, `stage2d_eval`, `stage3_real` reuse them.
- `holon.canonical`: shared canonical EDN/SHA-256 used by quality runner and
  `holon.region.schema` (public wrappers/digest values preserved); removed 7
  canonical/schema duplicate pairs.
- `holon.arrays`: shared deep-copy and sorted-array search helpers used by
  scope snapshots, GLA snapshots, temporal-memory/connections.
- `holon.agent`: shared `holon.numeric/argmax`; primitive sparse trace tables
  and closed-form arbiter forgetting; q/value/policy trace read/reference
  tests renamed/added; legacy v1 migration avoids duplicate compatibility
  helpers.
- `holon.lattice`: phase decomposition and native flat posterior-NB kernel
  replaced boxed loops and removed dead locals/lints; lattice model/track
  shape codecs and pure/native kernels remain intentionally separate.
- `holon.memory.gla`: flat forward path removes per-timestep cache slices;
  shared softmax/argmax/snapshot helpers reduce duplicate wrappers; non-SWA
  streaming uses a plain native mix region with empty shared SWA dummies and
  synchronized shared workspace holders.
- `holon.spatial.online`: canonical add-affinity/evict cleanup, primitive
  occupancy array and per-thread BFS scratch, exclude-pair filtered batch
  affinity, and complete snapshot/restore state (opt-in/unvalidated, no
  adoption/default change).
- `holon.columns`/`spatial`/`store`: shared lower-bound/sorted-member,
  sparse affinity/hierarchy/SOM optimization, plain/typed decoder sharing,
  dead-helper cleanup, active-columns/winner-cells independent-array contracts.
- `holon.scope.discover`: `observe!`/`force-observe!` share `finish-observe`.
- Lint cleanup: all non-parked warning/error lints eliminated (27 nested-let/
  do/else/single-operand groups plus migration/region/lattice/GLA fixes).

## Reviewed remaining families

- S1b-2 (`bench/src/holon/bench/spatial_e6.clj`,
  `demos/doom/src/doom/spatial_e6.clj`, `src/holon/spatial/online.clj`, and
  their tests) was landed as the stopped preflight baseline (`04333ce`, not
  adopted, no default change; P-S1b2 paused/unvalidated per scope-change
  amendment `0698b40`) and is scanned like all other files: no hygiene
  exclusions remain. Its duplicate top-level definition
  (`adoption-criteria`) was deleted, `arm-end-row`/`find-bootstrap` was
  resolved, and its lints/queue entries are included in the reviewed
  `0698b40` baseline; no new duplicate family was introduced.
- Pure/native twins required for differential parity (`policy` 16, lattice
  `kernels` 16, `spatial` interpreted/native 7, `gla`/`pure` 2) are kept.
- Frozen pre-registration fixtures (`s1c_c0_fixtures.clj`, 7 similar fixture
  shapes) stay byte-exact rather than refactoring hashes/artifacts.
- Small shape/codec helpers whose key layouts or types differ (`agent.q` vs
  `value`/`policy` trace tables; lattice `model :shares` vs `track :hist`;
  columns/lattice checkpoint save/load wrappers; store memory/file wrappers;
  bench `spatial_eval` vs demo `shared-util` standalone report stats; demos
  v3/v4 arm-scenario/-main; bnm stage3 diagnostics) are documented as
  intentionally separate boundaries rather than forced through cross-layer
  coupling.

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
  `defmacro`/`defonce`/`deftest` etc., ignoring `declare`/`defmethod`, across
  all source roots with no exclusions).
- Before/after duplicate/lint evidence is required per fix group; helper reuse
  rules and canonical examples are in `docs/HELPER-REUSE-CHECKLIST.md`.
