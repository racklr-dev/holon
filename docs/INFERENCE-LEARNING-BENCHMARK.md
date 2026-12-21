# Online inference learning benchmark (`holon-qdz.4`, Stage 3)

Deterministic Stage-3 benchmark over coupling-count/precision learning, shock
safety, partition transfer and free-energy-driven hierarchy growth. Run:

```sh
jolt -A:bench -m holon.bench.inference-learning
```

The runner writes canonical `bench/results/inference-learning/summary.edn`
(latency fields are host-specific wall-clock measurements; all other fields
are deterministic, verified by `bench/test/holon/bench/inference_learning_test.clj`).

## Mechanisms

- **Online empirical prior and precision learning
  (`holon.agent.inference-learning`):** each `observe-step` computes exact tree
  BP on `:log-psi`, updates sparse coupling counts with per-parent
  responsibility-scaled decay `factor_p = 1 - w_t*q_{l+1}(p)*(1-rho_G)` and
  `w_t*q_l(c,p)` increments using `inference/update-coupling-counts` with
  innovation weight `w_t = 1.0` on state change/boundary crossings and
  `h` (`:dwell-innovation`, default 0.25) while dwelling, resynchronizes
  `log G_l(c|p)` from counts via `inference/coupling-log-G` with symmetric
  prior, and runs bounded precision sweeps via
  `inference/update-precisions` (default one sweep). Partition seeding and
  seam merge (`seed-counts`) build counts with
  `inference-perception/seed-coupling-counts`; `transfer-across-partition`
  redistributes top-edge counts through
  `hierarchy-transfer/partition-transfer-map` split/merge descriptors and
  preserves total mass.
- **Shock safety:** `inference-control/assess-threat` merges region calibration
  regimes/CUSUM, hierarchy interrupt detector alarms, explicit CUSUM residuals
  (advanced by `region/calibration/cusum-step`), damage events, floor
  proximity and negative recovery velocity into `g_safe`/Pi attenuation.
  Damage scales severity toward zero precision; region/CUSUM shocks drop to
  the configured shock gate (default 0.05); hard floor/urgency/surprise vetoes
  remain.
- **Free-energy growth:** tree BP free energy is exposed in learner metrics and
  accepted by `hierarchy-consolidation/record-residual` through
  `:tree-free-energy`/`:free-energy`; residual samples use positive excess
  above a slowly adapting free-energy baseline so healthy constant free energy
  does not trigger spawn while unexplained increases do; sustained-residual
  evidence triggers metastable splits/spawns.

## Recorded results (`bench/results/inference-learning/summary.edn`)

- Nonstationary switch (120 phase-A steps, 160 phase-B probes): recovers at
  step 2, final frozen-minus-adaptive free-energy gap **0.934** (initial
  0.057), learned `log-G` differs from phase-A, calibration map recorded.
- 10k-step run: precision range **[1.010, 1.656]** within [0.05, 5.0], **0**
  bound violations, cumulative finite metrics; example wall-clock **~0.9 s**
  total (**~90 µs/step** on this host).
- Split/merge transfer: mass error **0.0**, split parent cardinality 2->3,
  merge cardinality 2->1, transfer map recorded.
- Shock safety: base Pi_ctrl **1.0**; damage **0.0**; region calibration shock
  **0.05**; CUSUM residual alarm **0.05**.
- Free-energy growth: a calm baseline step (`tree-free-energy=0.0`) followed by
  four spikes (`1.0`) produces positive calibrated excess evidence
  `[1.0 0.98 0.9604 0.941192]` and spawns level 2 (`:spawned`); zero free
  energy is rejected (`:rejected`, 2 levels).
