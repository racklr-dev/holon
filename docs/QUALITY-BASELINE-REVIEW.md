# Quality baseline review (schema 2)

## Current baseline: refreshed from clean commit `d886012` (2026-12-19)

Refreshed from a clean archive of commit `d886012` (telemetry/quantile/
capacity/sweep/v5 aggregation fixes on top of the prior baseline source
`1f8315f`) using `jolt metrics-baseline` with pinned jolt-metrics v0.9.0 and
the deterministic static profile (`:git false :abstractions false`). No dirty
or uncommitted files were involved and no source code was changed for the
baseline refresh.

- Clean analysis at `d886012`: files=265, unreadable=0, functions=3908,
  loc=86998, maintainability-avg=55.262, queue=858 (312 critical / 546
  warning), lints=77 (new-or-worse warning/error=0), duplicate families=129,
  duplicate-top-level-defs=0.
- Queue delta vs previous baseline `d53c306` / source `1f8315f`: fixed=2,
  improved=3, worse=115, new=8, unchanged=732, not-analyzed=0.
- New queue entries (8): `v5-report-runs` and `v5-telemetry-shard-summary`
  (critical) plus `aggregate-v5-telemetry`, `health-assessment`,
  `q-occupancy-bars`, `run-task-sweep`, `step-telemetry-record`,
  `write-v5-telemetry-report!` (warning). They are the committed v5 telemetry
  aggregation/report producer, health-assessment helper, Q-bar helper and
  synthetic sweep shared runner added to make telemetry artifacts
  reproducible and health checks meaningful.
- Worse existing entries (115) include the larger refactors:
  `capacity-indicators` 9.12->16.89 (explicit SP/TM/RL pressure-vs-headroom
  semantics), `summarize-sweep` 2.78->8.53 (best-config selection reference),
  `-main` 4.0->6.0 (example/v5-aggregate commands), `html-report`
  10.79->11.37 (Q occupancy/module rendering and honest absent-state display)
  and `summary-stats` (nearest-rank quantile fix/rank calculation). These are
  intentional correctness changes, not hidden debt; the gate reports them on
  every run.
- Lint delta: **new-or-worse warning/error = 0**, new-info=0, fixed=0.
  Duplicate-family delta: **new=0**, fixed=0, unchanged=129;
  duplicate-top-level-defs=0 (shared sweep helper removed the one temporary
  duplicate family before refresh).

Review disposition:

- Telemetry-only fixes: nearest-rank quantiles, corrected capacity semantics
  and health rejection, real agent-step/state-byte telemetry, reproducible v5
  aggregation CLI + curve flag parity, memory totals, persisted sweep episode
  summaries, capacity-limited synthetic sequence task and honest smoke label
  for association, regenerated artifacts/docs with updated provenance.
- Clean-archive verification at `d886012`: engine **594 tests / 200,247
  assertions**, bench **41 / 2,827**, Doom unit **82 / 3,606**, Doom+sidecar
  **91 / 3,642** — all green; C0 PASS (Revision 3, all 20 checks true;
  `summary.edn`, `rows.edn`, `calibration.edn` byte-identical; `perf.edn`
  timing varies); accepted `effectiveness-v5/` untouched; v5 aggregate rerun
  and example data (excluding timing fields) reproducible.
- Future changes fail on any new duplicate family or duplicate top-level
  definition, any new/worse warning/error lint, and any new/worse queue entry
  relative to this reviewed baseline.

## Previous baseline: refreshed from clean commit `1f8315f` (2026-12-19)

Refreshed from a clean archive of commit `1f8315f` (the docs-only commit after
the telemetry/Doom size-sweep/post-remediation-v5 feature batches, base
remediation `a0b251e`) using `jolt metrics-baseline` with pinned jolt-metrics
v0.9.0 and the deterministic static profile (`:git false :abstractions false`).
No dirty/uncommitted files were involved and no source code was changed to
make the gate pass.

Provenance and deltas (pre-refresh gate vs previous schema-2 baseline
`d82f65f` / source `0698b40`):

- Clean analysis at `1f8315f`: files=265, unreadable=0, functions=3876,
  loc=86070, maintainability-avg=55.271, queue=852 (311 critical / 541
  warning), lints=77 (new-or-worse warning/error=0), duplicate families=129,
  duplicate-top-level-defs=0.
- Queue delta: fixed=0, improved=0, worse=103, new=47, unchanged=702,
  not-analyzed=0. The 47 new entries are the opt-in telemetry/report/sweep
  feature functions (`src/holon/telemetry.clj`, `src/holon/telemetry/report.clj`,
  `src/holon/sweep.clj`, `bench/src/holon/bench/size_sweep.clj`,
  `demos/doom/src/doom/telemetry.clj`, `demos/doom/src/doom/size_sweep.clj`).
  The 8 new critical entries are `connection-summary`, `temporal-activity`,
  `temporal-memory-snapshot`, `spatial-pooler-snapshot`, `capacity-indicators`,
  `snapshot-section`, `html-report`, and synthetic `sequence-trial`, all
  read-only inspection/reporting helpers; the rest are warning-level helpers
  (`-main`, `trace-stats`, `run-summary-row`, `per-config-entry`,
  `summarize-sweep`, etc.). The 103 `worse` entries are existing
  reach/fan-out score shifts in the metric graph from the new namespaces
  requiring/using engine functions, not changed runtime logic (the only engine
  edits are read-only additions; Doom edits are default-off options/hooks).
- Lint delta: **new-or-worse warning/error = 0**, new-info=0, fixed=0; the
  pre-existing warning set is unchanged. Duplicate-family delta: **new=0**,
  fixed=0, unchanged=129; duplicate-top-level-defs=0. The new line-stream
  helpers share private `write-lines!`/`read-lines`, probability summaries
  share `probs-summary`, and the sweep summary was split into helpers to avoid
  new duplicate families and redundant-let warnings.

## Review disposition

- The new telemetry/report/sweep code is opt-in and default-off: snapshots
  are read-only and never called from default paths; Doom `:tm-size`,
  `:telemetry-fn`, and v5 `--telemetry-out/--telemetry-jsonl` leave default
  behavior/artifacts unchanged. Tests cover schema/values, deterministic
  repeats, read-only/no-mutation, event streams, capacity indicators, HTML
  report generation, synthetic/Doom sweep summaries, and off-mode bit
  identity. `holon.layout-test` keeps `src/holon` domain-free.
- Clean-archive verification at `1f8315f`: engine **588 tests / 200,160
  assertions**, bench **40 / 2,822**, Doom unit **76 / 3,545**, Doom+sidecar
  **85 / 3,581** — all green; C0 runner PASS (Revision 3, all 20 checks true;
  `summary.edn`, `rows.edn`, `calibration.edn` byte-identical to committed
  artifacts, `perf.edn` timing varies); accepted
  `demos/doom/results/effectiveness-v5/` untouched; post-remediation retest
  artifacts committed under
  `demos/doom/results/effectiveness-v5-post-remediation/` with provenance and
  documented in `docs/DOOM-RESULTS.md`.
- Accepted queue debt is recorded here rather than hidden; the gate reports
  deltas on every run and the refactoring queue remains the guide for future
  reductions. Future changes fail on any new duplicate family or duplicate
  top-level definition, any new/worse warning/error lint, and any new/worse
  queue entry relative to this reviewed baseline.
- Post-refresh clean-archive verification (baseline commit `d53c306`):
  `jolt quality` exits 0 with zero queue/lint/duplicate deltas,
  `jolt -M:quality selftest` passes 15 tests / 76 assertions, and
  `jolt metrics-report` exits 0 with the same core counts
  (files=265, unreadable=0, functions=3876, loc=86070, queue=852
  [311 critical/541 warning], lints=77, duplicate families=129,
  duplicate-top-level-defs=0).

## Previous baseline: refreshed from clean commit `0698b40` (2026-12-19)

Refreshed from a clean archive of commit `0698b40` (the commit before that
baseline-only change) using `jolt metrics-baseline`.

- Clean analysis at `0698b40`: files=255, unreadable=0, functions=3756,
  loc=83094, maintainability-avg=55.431, queue=805 (301 critical / 504
  warning), lints=77 (72 info / 5 warning / 0 error), duplicate families=129,
  duplicate-top-level-defs=0.
- Queue delta vs previous schema-2 baseline `18e2366` / source `27cc713`:
  fixed=2, improved=1, worse=81, new=7, unchanged=716, not-analyzed=0. New
  entries were the stopped S1b-2 baseline plus GLA workspace thread-safety/
  plain-mix split; the notable worse critical entries were
  `bench/spatial_e6 run-dataset-arm` 11.14->15.27, `run-e6` 11.50->13.62,
  `spatial/online step` 17.53->18.86, `make-map` 15.27->16.24 and
  `repulsion-work-clj!` 15.96->16.72.
- Lint delta: new-or-worse warning/error = 0; new-info=1 (redundant nested `*`
  in `stream-mix-plain-region`); the 5 warnings were in opt-in S1b-2 files.
  Duplicate-family ratchet unchanged at 129, duplicate-top-level-defs=0.
- The S1b-2 files are the stopped preflight baseline (`04333ce`, preflight
  FAIL 15/15, not adopted, defaults unchanged; scope-change amendment
  `0698b40` pauses P-S1b2 and marks `spatial.online` opt-in/unvalidated).
