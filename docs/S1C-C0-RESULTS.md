# S1c C0 results (prereg 81fb630, implementation 329864c/6f081a0)

Status: **C0 contract/fixture/calibration/tests PASS; performance budgets FAIL
for singleton and structural epoch templates.**

- Engine suite: `jolt -M:test` 355 tests / 22491 assertions, 0 failures
  (includes 13 new `holon.region.*-test` namespaces; parked S1b-2 test delta
  included in live tree; clean accepted baseline plus registered C0 tests).
- Bench suite: `jolt -M:bench-test` 31 tests / 2666 assertions, 0 failures.
- Demo suite: sidecar counts unchanged from accepted baseline (79/3511).
- Runner: `jolt -M:bench -m holon.bench.s1c-c0` wrote
  `bench/results/s1c-c0/{summary,rows,calibration,perf}.edn`; exit 1 because
  two frozen perf checks fail.
- Fixtures/calibration: all row-5b/8b/11b checks pass in runner and design
  probes match frozen values (predicted ECE .01184-.01948, burst .01297-.01897,
  readout flat/top <=.05 coverage ±.05, anomaly FPR within .0002 and detection
  .904/.922/.906, interval coverage/PIT/precision .543794, CUSUM first alarm
  2504). Engine token scan clean; default-off bridge identity passes.
- Checkpoint: 91,542 canonical EDN bytes, median 10.25 ms, p99 23.29 ms
  (targets <=5 MB/<=50 ms PASS).
- Performance failures: singleton median 1.985 ms / p99 2.369 ms vs targets
  <=0.1/<=0.5 ms; epoch median 17.6 ms / p99 18.812 ms vs targets <=0.5/<=2.0
  ms. Scaling cases pass informational checks; max fixture median 174 ms.
  These are implementation-budget failures (map-heavy generic commit path),
  not frozen fixture/calibration inconsistencies; no frozen tolerance/value was
  changed. Follow-up optimization is required before C0 acceptance can claim
  performance pass.
- Artifacts were generated with the live parked S1b-2 worktree present; C0
  engine code itself is independent of parked files. Same-seed numeric replay
  of summary/rows/calibration (timing excluded) is deterministic.
