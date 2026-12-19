# S1c C0 results (remediation commit dfc0322/90a560e/29ca44f)

Status: **C0 checks, tests, schemas, token scan and deterministic replay PASS;
frozen singleton/epoch performance budgets FAIL; quality gate FAIL (new C0
complexity debt and lints).**

- Clean-archive runner: all computed non-perf checks true (row 5b, row 8b
  affinity/lifecycle/codespace/checkpoint/cross-domain, row 11b all including
  cold-start, token scan, default-off identity, deterministic replay); scaling
  and checkpoint pass; singleton and epoch fail frozen timing targets.
- Artifacts regenerated from clean archive of HEAD:
  `bench/results/s1c-c0/{summary,rows,calibration,perf}.edn`; exact §5.4
  schemas; deterministic replay true; no timing keys in summary/rows/calibration.
- Performance (clean archive): singleton median ~2.27 ms / p99 ~2.65 ms vs
  targets <=0.1/<=0.5 ms; epoch median ~2.07 ms / p99 ~5.05 ms vs targets
  <=0.5/<=2.0 ms; checkpoint ~90,738 bytes / median ~19.5 ms PASS; scaling
  curves reported with state bytes and linear/degree checks PASS.
- Suites (live tree; clean archive differs only by parked S1b-2 test deltas
  +1/30 engine, +1/116 bench): engine 439 tests/138,272 assertions 0 failures;
  bench 35/2,795 0 failures; demo 79/3,511 0 failures. Clean equivalents:
  engine 438/138,242; bench 34/2,679; demo unit 70/3,473 and full 79/3,511.
- Engine token scan/import whitelist clean; §6.1 region matrix expanded (73
  tests/115,841 assertions); frozen fixture/calibration probes match design
  values; 85q region/state overlap bugs fixed.
- Known remaining blockers: frozen perf budgets need engine hot-path
  optimization (map-heavy commit path); scaling R=256 revisit gap > death
  patience in frozen fixture needs explicit contract resolution; quality gate
  clean requires refactor/lint handling; remaining holon-3sh/holon-85q issues
  remain open.
