# S1c C0 results (remediation commits through 8559b9b; Revision 3 amendment)

Status: **C0 PASS on clean archive — all 20 computed checks, schemas, token
scan, deterministic replay and frozen singleton/epoch/scaling/checkpoint
budgets pass under pre-registration Revision 3 (`8559b9b`, user-approved
Option 1 scaling schedule). Quality gate PASS on clean tree against reviewed
schema-2 baseline.**

- Clean-archive runner (`HEAD` Revision 3 code, `8559b9b`; `89c6160` docs):
  **all 20 computed checks true**, `summary.edn` `:status :pass`,
  `:c0-prereg-revision 3`; row 5b, row 8b
  affinity/lifecycle/codespace/checkpoint/cross-domain, row 11b all including
  cold-start, singleton/epoch/scaling/checkpoint, token scan, default-off
  identity, deterministic replay. Runner exits 0.
- Pre-registration Revision 3 freezes accepted Option 1 scaling schedule:
  for `R>25`, active regions per event are
  `{(t-1) mod R, ((t-1)+128) mod R}` deduplicated (revisit gap <=128 < death
  patience 200); `R<=25` unchanged. R=256 warmup100+timed200 preserves exact
  columns=2048, regions=256, edges=8192, slots=272, epochs 0 and empty ledger.
  No frozen dimensions/edges/channels/candidates or targets changed.
- Artifacts regenerated from clean archive:
  `bench/results/s1c-c0/{summary,rows,calibration,perf}.edn`; exact §5.4
  schemas; deterministic replay true; summary/rows/calibration byte-identical
  across independent clean runs; only perf timing values vary.
- Performance (clean Revision 3 runner):
  - Singleton: median **0.097 ms** / p99 **0.231 ms** (targets <=0.1 / <=0.5)
    PASS.
  - Epoch: median **0.250 ms** / p99 **0.481 ms** (targets <=0.5 / <=2.0)
    PASS.
  - Checkpoint: 96,806 bytes / median 13.94 ms / p99 20.442 ms PASS.
  - Scaling: all six cases PASS (`r8-c16-m8`, `r64-c16-m8`, `r256-c16-m8`,
    `r8-c64-m8`, `r8-c16-m32`, `r256-c64-m32`), including R=256 final-state
    zero-transition/count/epoch guards and sparse-arbiter/degree/linear-memory
    bounds.
- Quality (clean archive at `18e2366`): `jolt quality` PASS (files=255,
  lints=76 with zero non-parked warning/error lints, queue=800, duplicates=129,
  duplicate-defs=0, new/worse queue/lint/duplicate deltas all 0);
  `jolt -M:quality selftest` 15/76 green; baseline provenance and reviewed
  remaining debt documented in `docs/QUALITY-BASELINE-REVIEW.md`.
- Clean-archive CI-mode suites at amended `ef23bc9`:
  `HOLON_CI_DEFER_PARKED_TIMING=1 jolt -M:test` **558 tests / 199,748
  assertions**, `jolt -M:bench-test` **35 tests / 2,679 assertions**, doom unit
  without sidecar **71 tests / 3,502 assertions**, 0 failures/errors, printed
  parked timing deferral notices; `jolt -M:quality selftest` 15/76 green.
  GitHub Actions `ci` workflow run `50494615061` succeeded (`test` job 6m35s:
  engine/benchmark/demo-unit steps green). Parked timing vars are skipped only
  under that CI env flag (user-deferred `3sh.27`, parked S1b-2 untouched); local
  default runs still execute them. Full sidecar suite was green at `18e2366`
  (80/3,540) and reviewer p74.
- Split-run checkpoint equivalence tests cover non-parked region/state,
  temporal-memory/pooler, lattice store, scope/runtime, and GLA stream state
  (`test/holon/replay_equivalence_test.clj`); spatial/online parked replay
  remains deferred with S1b-2.
- Parked S1b-2 files remain untouched/unstaged; deferred items are tracked in
  `holon-85q.7/.8/.16/.36`, `holon-3sh.27`, and `holon-c1t.5`.
