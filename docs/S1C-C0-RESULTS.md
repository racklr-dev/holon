# S1c C0 results (Revision 3 accepted; post-acceptance remediation final clean archive)

Status: **C0 PASS under pre-registration Revision 3 (`8559b9b`, user-approved
Option 1 scaling schedule) on a clean archive at source `0698b40`; all 20
computed checks true and deterministic artifacts byte-identical. Quality gate
PASS against the reviewed schema-2 baseline refreshed from `0698b40`.** The
final post-acceptance review fixes (`holon-1l7.7`) and scope-change amendment
(`holon-1l7.8`) are included. S1b-2 landed as a stopped preflight baseline
(`04333ce`; preflight FAIL 15/15, not adopted, no defaults changed) and
P-S1b2 is paused with `spatial.online` opt-in/unvalidated for spatial-layout
superiority.

- Clean-archive C0 runner at source `0698b40`: exit 0 (28s-scale run),
  `summary.edn` `:status :pass`, `:c0-prereg-revision 3`, all 20 computed
  checks true including all six scaling cases; `summary.edn`, `rows.edn`, and
  `calibration.edn` are byte-identical to the committed `ef23bc9` artifacts.
  Standalone clean-run performance: singleton median **0.100 ms** / p99
  **0.250 ms** (targets <=0.1 / <=0.5 PASS; timing varies), epoch median
  **0.265 ms** / p99 **0.550 ms** (<=0.5 / <=2.0 PASS), checkpoint
  **96,806 B / 13.939 ms** median (p99 18.977 ms; <=5 MB / <=50 ms PASS). An
  earlier C0 invocation overlapping concurrent full-suite CPU load saw only
  singleton timing fail (median 0.102 ms) with deterministic files still
  byte-identical; the standalone clean invocation passed all checks.
- Pre-registration Revision 3 freezes accepted Option 1 scaling schedule:
  for `R>25`, active regions per event are
  `{(t-1) mod R, ((t-1)+128) mod R}` deduplicated (revisit gap <=128 < death
  patience 200); `R<=25` unchanged. R=256 warmup100+timed200 preserves exact
  columns=2048, regions=256, edges=8192, slots=272, epochs 0 and empty ledger.
  No frozen dimensions/edges/channels/candidates or targets changed.
- Artifacts committed at `bench/results/s1c-c0/{summary,rows,calibration,perf}.edn`;
  exact §5.4 schemas; deterministic replay true; rows/calibration/summary
  byte-identical across independent clean revisions/archives; only perf timing
  values vary.
- Quality (clean archive at `0698b40`, reviewed baseline refreshed from that
  same clean source): files=255, unreadable=0, functions=3756, loc=83094,
  maintainability-avg=55.431, queue=805 (301 critical / 504 warning), lints=77
  (72 info / 5 warning / 0 error; new-or-worse warning/error=0, new-info=1),
  duplicates=129, duplicate-defs=0. Clean `jolt quality` PASS with zero
  deltas; `jolt -M:quality selftest` 15/76 green. Provenance, new GLA/S1b-2
  queue entries, 81 small reach/fan-out score shifts, and lint disposition
  are recorded in `docs/QUALITY-BASELINE-REVIEW.md`; duplicate inventory is
  in `docs/DUPLICATION-NOTES.md`.
- Clean-archive suites at final source (every test namespace runs; all
  wall-clock assertions are opt-in under `HOLON_PERF_ASSERT=1`, no CI test
  deferral): engine **577 tests / 200,026 assertions**, bench **37 tests /
  2,806 assertions**, doom unit without sidecar **71 tests / 3,502
  assertions**, doom full with sidecar **80 tests / 3,538 assertions**
  (**80 / 3,542** with `HOLON_PERF_ASSERT=1`), `jolt -M:quality selftest`
  **15 tests / 76 assertions**; 0 failures/errors. Local
  `HOLON_PERF_ASSERT=1` spot checks for the relocated timing assertions pass
  on a quiet host (E6 singleton mean ~0.060 ms / median ~0.054 ms;
  spatial-online singleton mean ~0.084 ms / median ~0.078 ms; doom sidecar
  end-to-end median ~1.04 ms / p99 ~1.99 ms). GitHub Actions `ci`/`lint`
  workflows were green on the prior accepted HEAD `93850b5` (runs
  `50495271095` / `50495271060`); the remediation commits are pushed with
  normal CI gates before final closeout.
- Split-run checkpoint equivalence tests cover region/state, temporal-memory/
  pooler, lattice store, scope/runtime, GLA stream state, and spatial/online
  map including complete `occ-version`/`raw-valid`/`need-*` snapshot/restore
  and post-sleep continuation (`test/holon/replay_equivalence_test.clj`);
  spatial/online also covers displaced-feature trap recovery, concurrent
  maps/scratch isolation, occupancy invariants, exclude-pair filtering, seed
  streams, and split-run continuation (`test/holon/spatial_online_test.clj`).
- S1b-2/scope-change closeout: stopped S1b-2 WIP/preflight artifact landed at
  `04333ce` (preflight **FAIL 15/15** recorded at
  `demos/doom/results/spatial-s1b2/e6-preflight.edn`; full E6 not started,
  recovery not scored/reported, not adopted, defaults unchanged).
  `docs/S1C-SCOPE-AMENDMENT-S1B2-PAUSED.md` records the 2026-12-19
  scope-change amendment (direct-affinity regions active for C1/C2; P-S1b2
  paused with reopening criteria; `spatial.online` opt-in/unvalidated;
  S1b-2 arms bench-only; root-cause analysis and redesign directions).
- Stale hygiene exclusions/parked wording were removed: source hygiene scans
  all files, the shadowed `adoption-criteria` duplicate and
  `arm-end-row`/`find-bootstrap` duplicate family were fixed, and
  `HOLON_CI_DEFER_PARKED_TIMING` `ns-unmap` deferral was removed from CI and
  both test runners (`83055d8`); all former blocked remediation items
  (`85q.7/.8/.16/.36`, `c1t.5`, `3sh.27`, plus `1l7.7`/`1l7.8`) are covered
  by clean-archive verification.
