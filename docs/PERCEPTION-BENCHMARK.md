# Hierarchical perception benchmark (`holon-qdz.2`, Stage 1)

Perception-only deterministic benchmark over synthetic four-state graphs with
36-bit sparse observations, no RNG. Run:

```sh
jolt -A:bench -m holon.bench.perception
```

The runner writes canonical `bench/results/perception/summary.edn` and tests in
`bench/test/holon/bench/perception_test.clj` verify determinism and the
comparisons below. Four 80-step labelled warmup steps train sparse emission
counts (per-state Bernoulli/Beta) and centroid baselines; 60 evaluation steps
run online posterior updates with a transition model and synthetic two-basin
top-down context. Novel observations (bits `[33 34 35]`) are injected every 12
steps and excluded from accuracy/calibration. Metrics are accuracy, Brier
score, expected calibration error (ECE), novelty separation (mean novelty
posterior on novel steps minus known steps), ambiguous-step accuracy where
applicable, and post-drift accuracy for the drift scenario.

Arms:

- `inference`: exact tree BP over sparse emissions + action-model transition
  prior + top-down context coupling with partition-seeded coupling counts.
- `inference-broken-coupling`: uniform (uninformative) coupling rows.
- `inference-shuffled-coupling`: cyclically shifted parent rows (wrong
  top-down context).
- `grounding`: nearest-centroid embedding lookup through
  `holon.agent.grounding/nearest-state` (one-hot posterior).
- `scope-soft`: runtime-style mean-active-bit centroid similarity normalized
  into a soft posterior.

Recorded results (`bench/results/perception/summary.edn`):

| Scenario | Arm | Accuracy | Brier | ECE | Novelty sep. | Extra |
|---|---|---|---:|---:|---:|---:|
| multi-room | inference | 1.000 | 0.000 | 0.001 | 0.422 | |
| multi-room | grounding | 1.000 | 0.000 | 0.000 | 0.667 | |
| multi-room | scope-soft | 1.000 | 0.021 | 0.125 | 0.667 | |
| aliased-room | inference | 1.000 | 0.049 | 0.116 | 0.550 | amb 1.000 |
| aliased-room | broken coupling | 0.727 | 0.273 | 0.003 | 0.550 | amb 0.500 |
| aliased-room | shuffled coupling | 0.455 | 0.705 | 0.454 | 0.540 | amb 0.000 |
| aliased-room | grounding | 0.727 | 0.545 | 0.273 | 0.667 | amb 0.500 |
| aliased-room | scope-soft | 0.727 | 0.283 | 0.069 | 0.667 | amb 0.500 |
| sensory-dropout | inference | 1.000 | 0.002 | 0.008 | 0.393 | |
| sensory-dropout | shuffled coupling | 0.564 | 0.667 | 0.247 | 0.380 | |
| sensory-dropout | grounding | 0.545 | 0.909 | 0.455 | 0.667 | |
| sensory-dropout | scope-soft | 0.545 | 0.371 | 0.108 | 0.667 | |
| drift | inference | 1.000 | 0.001 | 0.005 | 0.124 | post 1.000 |
| drift | broken coupling | 1.000 | 0.002 | 0.013 | 0.124 | post 1.000 |
| drift | shuffled coupling | 0.382 | 1.213 | 0.616 | 0.121 | post 0.081 |
| drift | grounding | 0.509 | 0.982 | 0.491 | 0.218 | post 0.270 |
| drift | scope-soft | 0.509 | 0.511 | 0.055 | 0.218 | post 0.270 |

Notes: on aliased-room states the transition prior is deliberately ambiguous
(shared predecessors for the two aliased states), so only top-down context
resolves them; breaking or shuffling couplings drops ambiguous accuracy from
1.0 to 0.5 / 0.0. Dropout and drift use online emission updates with
forgetting (0.98 / 0.85); static centroid baselines cannot adapt to post-drift
signatures. Baselines were trained on the same labelled warmup with
oracle-aligned centroids, and their distance-based novelty score is reported
without recalibration; novelty separation is positive for every arm, with the
inference arms calibrating it as a posterior over a virtual prior-rate novelty
state.
