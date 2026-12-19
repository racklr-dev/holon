# Inspectability, telemetry, reports and size sweeps

Generic, domain-free telemetry lives in `src/holon/telemetry.clj` and
`src/holon/sweep.clj`; the self-contained HTML/SVG report is in
`src/holon/telemetry/report.clj`. Doom adapter helpers are in
`demos/doom/src/doom/telemetry.clj` and `demos/doom/src/doom/size_sweep.clj`;
synthetic sequence/association sweeps are in
`bench/src/holon/bench/size_sweep.clj`.

## Default-off guarantees

All telemetry is opt-in and read-only:

- Snapshot functions never mutate the objects they inspect and never consume
  RNG state. No engine default path calls them.
- `doom.agent/make-agent` accepts optional `:tm-state` and `:tm-size`; without
  those options the feature space (627 bits), TM configuration (64 columns x
  4 cells = 256 cells), context SDR and behavior are unchanged.
- `doom.run/run-agent` accepts optional `:telemetry-fn`; when omitted no
  callback is registered and no telemetry work is done.
- `doom.effectiveness-v5` accepts optional `:telemetry-fn` (CLI
  `--telemetry-out` / `--telemetry-jsonl`); default v5 artifacts and code paths
  are unchanged when the flag is absent.
- Tests in `test/holon/telemetry_test.clj` verify schema/values,
  read-only/no-mutation behavior, deterministic repeats, event-stream
  round-trips, and bit-identical agent state/actions/rewards when snapshots
  are taken between steps vs off. `holon.layout-test` keeps `src/holon`
  domain-free.

## Schema (version 1)

Every snapshot has `:schema-version 1` and a `:kind` tag. Primitive arrays are
summarized to numbers/vectors, so snapshots are EDN- and JSON-safe.

| Snapshot / function | Kind | Main content |
|---|---|---|
| `tel/connection-summary` | `:connections` | segment/synapse capacities, live counts, free-slot reuse, posting-list heads, per-cell/per-segment counts, saturation caps, permanence histogram/connected fraction |
| `tel/temporal-activity`, `tel/temporal-memory-snapshot` | `:temporal-memory` | active/winner/predicted/predicted-active cells, burst/prediction/misprediction rates, active/matching segments, column-load entropy, dead/unused cells, basal/apical connections, state bytes |
| `tel/temporal-step-telemetry`, `tel/temporal-aggregate` | `:temporal-memory-step` / `-aggregate` | per-step TM record and aggregate stats over steps |
| `tel/spatial-pooler-snapshot` | `:spatial-pooler` | columns/input/activation level/target, boosts, active/overlap duty cycles + histograms, never-active/stalled/always-active counts, proximal connections and synapse-cap columns, state bytes |
| `tel/spatial-step-telemetry`, `tel/spatial-aggregate` | `:spatial-pooler-step` / `-aggregate` | per-step active columns/fraction, overlap/boost stats, entropy, distinct patterns/collision rate/saturation step rate |
| `tel/policy-snapshot` | `:policy` | group trace entries, cap hits, trace occupancy, weight summary, hyperparameters, advantage flags |
| `tel/value-snapshot` | `:value` | critic weights, trace count/occupancy/norm, visit scaling |
| `tel/q-snapshot` | `:q-actor` | per-group trace entries/occupancy/cap hits, dense weight summary |
| `tel/attention-snapshot` | `:attention` | focus, item count, STI/LTI/salience/learned/observed/novelty stats, links/associations |
| `tel/arbiter-snapshot` | `:arbiter` | active/archived ids, feature width/clock/explore/tau/forget, per-candidate mu/var/precision vectors + summaries |
| `tel/agent-snapshot` | `:agent` | step, feature width, needs/values/rewards, nested policy/critic/q/attention/modulators/credit/arbiter |
| `tel/agent-step-telemetry`, `tel/agent-aggregate` | `:agent-step` / `-aggregate` | actions, action entropy/confidence, focus/phi counts, reward/goal/env/feedback, delta/advantage/v-s, credit/critic/group stats |
| `tel/region-state-snapshot` | `:state-snapshot` | structural counts, epochs, codespace slots/owners/tombstones, state bytes |
| `tel/lattice-model-snapshot` | `:lattice-model` | node/order counts, channels, decays, bottom-up set, unit, state bytes |
| `tel/gla-model-snapshot` | `:gla-model` | dimensions, parameter array sizes/count, step, state bytes |
| `tel/capacity-indicators` | `:capacity-indicators` | informational under/over-capacity flags derived from SP/TM/policy/RL/agent/attention snapshots |

Helper stats: `summary-stats` (`:n :min :max :mean :sd :p50 :p90 :p99`),
`histogram`, `binary-entropy`, `distribution-entropy`, `array-bytes`, `timed`.

### Event streams and aggregates

- `tel/write-edn-lines!` / `tel/read-edn-lines` write/read one EDN map per line.
- `tel/write-jsonl!` / `tel/read-jsonl` write/read one JSON object per line
  (`json-safe` converts keyword keys/values and non-keyword map keys such as
  Doom action-count `[group action]` keys to strings).
- `tel/aggregate-records` groups heterogeneous records by `:kind` and builds
  spatial/temporal/agent aggregates.

### Doom adapter telemetry

`doom.telemetry` provides:

- `linear-q-snapshot`: dense linear-Q heads (weights stats, trace nonzero
  count/occupancy/norm/max).
- `modular-learner-snapshot`: v5 modular learner (per-module linear-Q,
  aggregate trace occupancy/norm, exploration schedule, arbiter snapshot).
  `compact-learner-snapshot` is the reduced event-stream form.
- `agent-episode-telemetry`: default Doom agent episode record with
  policy/value/attention/agent snapshots, TM context snapshot from the given
  `tm-state` atom, capacity indicators, config, state bytes and action entropy.
- `run-agent-telemetry`: opt-in wrapper over `doom.run/run-agent` collecting
  per-step and per-episode telemetry.
- `write-telemetry-artifacts!`: writes an EDN line stream + JSONL file.
- `render-report` / CLI `report`: writes self-contained HTML/SVG reports.

## Visualization/report workflow

`holon.telemetry.report/html-report` takes
`{:title :runs [{:label :scenario :seed :summary :episodes :snapshots
:indicators :latency-ms :state-bytes :config}] :notes}` and emits one HTML
document with inline CSS/SVG and no external/network references:

- run summary table (mean reward, reached/n, state bytes, latency p50/p99,
  SP/TM under/over flags, grid);
- learning-curve polyline charts (reward and reached over episodes);
- utilization charts: SP active-duty histogram, TM basal permanence histogram,
  trace occupancy bars (policy/critic/Q/agent), per-module Q occupancy, and
  arbiter summary;
- size/config comparison table with capacity indicators.

Example artifacts (default agent, 2 episodes on `basic`, seed 1) are committed
under `demos/doom/results/telemetry-example/`:
`default-agent-basic-seed1.edn`, `.jsonl`, `run.edn`, `report.html`. They were
generated with `doom.telemetry/run-agent-telemetry`, `write-telemetry-artifacts!`
and `render-report`.

Commands:

```sh
# engine and bench checks
jolt -M:test
jolt -M:bench-test
cd demos/doom && env -u DOOM_PYTHON jolt -M:test

# render any runs.edn (vector or {:kind :runs :runs [...]}) to HTML
cd demos/doom
jolt -M:doom -m doom.telemetry report --runs results/size-sweep/basic/runs.edn \
  --out results/size-sweep/basic/report.html --title "Doom size sweep"

# v5 arm with telemetry streams (default-off)
DOOM_PYTHON=... jolt -M:doom -m doom.effectiveness-v5 arm --scenario basic \
  --arm arbiter-needs-env --seed 1 --episodes 60 --out shard.edn \
  --telemetry-out telemetry.edn --telemetry-jsonl telemetry.jsonl
```

## Metrics interpretation

- **SP under-capacity**: `never-active`/`stalled` columns > 0 (activation
  level/boost/threshold too restrictive). **SP over-capacity**: always-active
  columns >= 20% or columns at synapse cap (competition/saturation pressure).
- **TM/TM connection**: dead cells/unused cells indicate headroom;
  saturated segment/synapse caps, high burst rate, low prediction accuracy and
  high collision/overwrite indicate capacity pressure or misconfiguration.
  Unused cells alone are not failure: sparse TM use is expected on small
  patterns.
- **RL traces**: trace occupancy near `1.0` or `cap-hit-groups > 0` means the
  sparse trace table is capacity-constrained; low occupancy means capacity is
  not the bottleneck. `trace-norm` shows eligibility mass.
- **Arbiter**: posterior variance near `prior-var` means little evidence;
  lower variance/mu spread with non-degenerate module-choice fractions
  indicates learning/selection is active.
- **Capacity sweep recommendation**: `holon.sweep` holds seeds/task/budget
  fixed across configs and computes paired-seed bootstrap intervals against
  the baseline config. A candidate is selected only if it is non-inferior
  (CI lower bound >= `-margin`) and healthy; ties choose the smallest size.
  Results are informational and never change defaults automatically.

## Size sweep tooling and results

Generic runner (`holon.sweep`): `grid-configs`, `run-sweep`,
`summarize-sweep`, `select-smallest-tied`, `capacity-recommendation`,
`sweep->report-runs`. `run-sweep` accepts `:configs` or a `:grid` map plus a
`:run-fn [config seed]`; `summarize-sweep` supports `:healthy-fn` (config) or
`:entry-healthy-fn` (per-config summary with snapshots/metrics) for
utilization/headroom gates.

### Synthetic sequence and association tasks

`bench/src/holon/bench/size_sweep.clj` runs fixed seeded sequence learning
(TM, 6-symbol codes, 5 sequences, 12 epochs) and spatial association/pattern
separation (SP, 8 patterns, 6 epochs) over size grids. Committed outputs:
`bench/results/size-sweep/{synthetic-summary.edn,sequence-sweep.edn,association-sweep.edn}`.

```sh
jolt -M:bench -m holon.bench.size-sweep --out-dir bench/results/size-sweep \
  --seeds 1,2,3 --epochs 12
```

Findings (3 seeds, fixed task/budget):

- Sequence sweep (32/64/128 columns x 4/8 cells, 128..1024 cells): all six
  configs reached **accuracy 1.0**, burst rate 0.0, live synapses 272-288,
  used cells 52; unused cells rose from 76 (32x4) to 972 (128x8). Smallest
  healthy config recommended: **32 columns x 4 cells = 128 cells**.
- Association sweep (32/64/128 columns, 0.2 activation level): all three
  produced 8/8 distinct patterns, collision rate 0.0, entropy 2.079 nats,
  0 never-active/stalled columns. Smallest tied config recommended: **32
  columns**.

### Doom TM size sweep

`doom.size-sweep` sweeps TM columns x cells per column on the default Doom
agent path via optional `:tm-size` (fixes item/scalar/event blocks, scenario
config, seeds and episode budget; only the TM context block width and feature
block grow). Committed outputs under
`demos/doom/results/size-sweep/{basic,defend_the_center}/` (summary.edn,
sweep.edn, runs.edn, telemetry.edn/jsonl, report.html).

```sh
cd demos/doom
DOOM_PYTHON=<venv>/bin/python jolt -M:doom -m doom.size-sweep \
  --scenarios basic,defend_the_center --seeds 1,2,3 --episodes 12 \
  --out-dir results/size-sweep
```

Results (3 seeds x 12 episodes, mean reward; baseline = 64x4 = 256 cells,
feature width 627):

| Config (columns x cells, total) | basic mean | basic TM used/unused | basic burst / pred acc | defend mean | defend TM used/unused | defend burst / pred acc |
|---|---:|---|---|---:|---|---|
| 64x4 (256, baseline) | **-23.58** | 35.4 / 220.6 | 0.372 / 0.430 | **3.03** | 53.3 / 202.8 | 0.025 / 0.920 |
| 64x8 (512) | -29.69 | 41.0 / 471.0 | 0.422 / 0.286 | 2.19 | 59.0 / 453.0 | 0.035 / 0.818 |
| 128x4 (512) | -41.28 | 38.0 / 474.0 | 0.394 / 0.427 | 1.92 | 55.3 / 456.7 | 0.048 / 0.856 |
| 128x8 (1024) | -26.17 | 43.1 / 980.9 | 0.393 / 0.310 | 2.22 | 55.8 / 968.2 | 0.057 / 0.748 |
| 256x4 (1024) | -87.25 | 43.9 / 980.1 | 0.391 / 0.471 | 1.94 | 70.2 / 953.8 | 0.076 / 0.779 |
| 256x8 (2048) | -13.19 | 48.1 / 1999.9 | 0.437 / 0.258 | 2.81 | 82.9 / 1965.1 | 0.061 / 0.704 |

None of the larger configs was statistically superior or non-inferior to
64x4 under the paired-seed bootstrap (margin 0); all configs were healthy on
the dead/saturated-cell checks, and the baseline was selected as the smallest
healthy tied config. On defend, every larger size had lower mean reward and
lower TM prediction accuracy with much higher unused-cell counts; on basic,
only 256x8 had a numerically higher mean (-13.19 vs -23.58) but its CI
included negative differences and it uses 8x the cells with 98% unused. The
current evidence does **not** support the hypothesis that Doom's 64x4 TM is
undersized; none of the tested wider grids improves performance or
utilization enough to justify a default change. Accepted defaults are
unchanged pending review.

## Environment

Example/verification commands used a Python 3.11 + ViZDoom 1.3.3 sidecar
(`DOOM_PYTHON`). Reports and telemetry do not require the sidecar to render.
