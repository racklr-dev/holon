# S1c C0 results (remediation commits through 27cc713)

Status: **C0 computed checks, schemas, token scan, deterministic replay and
frozen singleton/epoch latency budgets PASS. Row-21b-scaling remains honestly
FAIL for R=256 pending explicit pre-registration amendment review
(`docs/S1C-C0-SCALING-AMENDMENT-PROPOSAL.md`); R=8/64 scaling rows pass.
Quality gate PASS on clean tree against reviewed schema-2 baseline.**

- Clean-archive runner (`27cc713`, code unchanged source from `7e66daa`): all
  computed non-scaling checks true (row 5b, row 8b
  affinity/lifecycle/codespace/checkpoint/cross-domain, row 11b all including
  cold-start, token scan, default-off identity, deterministic replay);
  checkpoint PASS (~96,806 bytes, median ~13.7 ms). `summary.edn` status is
  `:fail` solely because `row-21b-scaling` is false for R=256 structural death
  (frozen revisit gap 256 > death patience 200: after 300 events regions/columns
  die and epochs advance; R=8/64 rows pass). No frozen target was relaxed and
  no PASS was hardcoded.
- Artifacts regenerated from clean archive:
  `bench/results/s1c-c0/{summary,rows,calibration,perf}.edn`; exact §5.4
  schemas; deterministic replay true; summary/rows/calibration byte-identical
  across independent clean runs; only perf timing values vary.
- Performance (clean archive):
  - Singleton: median **0.097 ms** / p99 **0.219 ms** (targets <=0.1 / <=0.5)
    PASS.
  - Epoch: median **0.243 ms** / p99 **0.465 ms** (targets <=0.5 / <=2.0)
    PASS.
  - Checkpoint: 96,806 bytes / median 13.657 ms / p99 26.347 ms PASS.
  - Scaling: R=8/64 rows pass sparse-arbiter/degree/linear-memory/final-state
    guards; R=256 rows honestly fail final-state zero-transition check due
    frozen schedule contradiction; amendment proposal committed for review.
- Quality (clean archive at `18e2366`): `jolt quality` PASS (files=255,
  lints=76 with zero non-parked warning/error lints, queue=800, duplicates=129,
  duplicate-defs=0, new/worse queue/lint/duplicate deltas all 0);
  `jolt -M:quality selftest` 15/76 green; baseline provenance and reviewed
  remaining debt documented in `docs/QUALITY-BASELINE-REVIEW.md`.
- Full clean-archive suites at `18e2366` (source identical to `39b90c5`;
  docs-only delta): engine **559 tests / 199,756 assertions**, bench
  **35 tests / 2,683 assertions**, doom full **80 tests / 3,540 assertions**
  (sidecar configured), all 0 failures/errors; `jolt -M:quality selftest`
  15/76 green.
- Split-run checkpoint equivalence tests cover non-parked region/state,
  temporal-memory/pooler, lattice store, scope/runtime, and GLA stream state
  (`test/holon/replay_equivalence_test.clj`); spatial/online parked replay
  remains deferred with S1b-2.
- Parked S1b-2 files remain untouched/unstaged; deferred items are tracked in
  `holon-85q.7/.8/.16/.36`, `holon-3sh.27`, and `holon-c1t.5`.
