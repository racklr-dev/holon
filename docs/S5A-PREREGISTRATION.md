# Stage 5a pre-registration: ablation matrix and promotion gate (`holon-qdz.6`)

Status: historical pre-registered protocol (written before running the held-out
matrix; no runtime defaults were changed by Stage 5a). The gate has since
passed and Stage 5b (`holon-qdz.7`) removed `:inference-mode`, the legacy
comparator arms and the Stage 5a runner; the canonical artifact at
`bench/results/inference-promotion/summary.edn` is frozen historical evidence.
Current single-path ablation runs use `holon.bench.hierarchical-inference`.

## Evaluation protocol

- Runner: `jolt -A:bench -m holon.bench.inference-promotion [out-dir]`.
- Artifact: canonical `bench/results/inference-promotion/summary.edn`.
- Held-out seeds: `[21 22 23 24 25 26 27 28]` (distinct from Stage 4 seeds
  `[11 12 13 14 15]`), two episodes per seed.
- Scenarios: deterministic pure-Jolt offline Doom-shaped `:basic`,
  `:health_gathering`, `:defend_the_center`; sparse-reward
  `:wide_multiroom` (6 rooms) and `:multi_room_sparse` (4 rooms, sticky
  transition). The external ViZDoom sidecar is not invoked or claimed.
- Metrics: mean reward, success rate, mean steps, policy complexity,
  inference free energy, novelty mass, per-arm step latency and state bytes,
  capacity indicators/pressure/saturation, capacity-cap checks, learning
  diagnostics, per-seed means.
- Inference: paired-seed bootstrap 95% intervals (`paired-ci`, 10,000
  resamples, seed 20261217), hierarchical minus comparator; per-scenario and
  aggregate contrasts; `holon.sweep` summary summaries recorded alongside.

## Matrix arms

Core/control arms: `:hierarchical`, `:legacy-hierarchy` (heuristic top-down
only), `:legacy-noskill`, `:legacy-scope-soft` (scope-soft belief),
`:frozen-hierarchical` (`:learn? false`), `:random-exploration`.

Mechanism ablations/placebos, all through nested `:hierarchical-inference`
options:

| Arm | Option/mechanism |
|---|---|
| `:fixed-G` | `:ablate {:learn-coupling? false}` (seeded/fixed `G_l`, emission still learns) |
| `:fixed-Pi` | `:ablate {:precision? false}` (fixed `Pi_l = 1`, no precision sweeps) |
| `:top-down-only` | `:ablate {:tree-bp? false}` (top-down-only marginals instead of exact tree BP) |
| `:no-emission` | `:ablate {:emission? false}` (uniform emission potential; Bernoulli emission off) |
| `:no-habit-prior` | `:hinf {:combine {:log-habitual-weight 0.0 :log-habitual-warmup 0.0}}` |
| `:no-F-growth` | `:ablate {:free-energy-growth? false}` (no tree free energy routed to hierarchy residual window) |
| `:shuffled-coupling` | `:ablate {:shuffle-coupling? true}` (rotated coupling rows, frozen count sync) |
| `:zero-Pi` | `:ablate {:control? false}` (zero control precision / no goal bias) |
| `:no-coupling` | `:ablate {:coupling? false}` (uniform coupling matrix) |

Placebo/control diagnostics include shuffled coupling, zero control precision,
random exploration, scope-soft belief, legacy hierarchy top-down path and the
frozen inference learner.

## Promotion gate (defined before run)

All checks must pass for a `:promote` decision to Stage 5b single-path
cutover; defaults remain unchanged during Stage 5a.

1. **Non-inferiority:** per scenario, paired-seed 95% CI lower bound for
   hierarchical minus `legacy-hierarchy` and `legacy-noskill` mean reward is
   `>= -0.05`.
2. **Credible held-out gain:** at least one scenario's paired-seed CI lower
   bound is `> 0.0` against `legacy-hierarchy` or `legacy-noskill`, or the
   aggregate across scenarios has a positive CI lower bound against either.
3. **Capacity:** every scenario capacity-cap check
   (`coupling-entries-within-cap?`, `emission-bits-within-cap?`,
   `outer-sweeps-bounded?`) is true and hierarchical pressure/saturation
   counts are zero (not greater than legacy).
4. **Latency:** per scenario hierarchical mean step latency is `<= 1.5x`
   legacy-hierarchy mean and `<= 25 ms`.
5. **Timeout/progress:** per scenario hierarchical success rate is not below
   legacy-hierarchy, and mean steps are `<= legacy mean steps + 2.0`.

If the gate fails initially, diagnose root causes (tree BP/brute-force
equivalence, precision updates/signs, emission calibration/novelty,
semi-Markov hazards, `G_l`/goal separation, log-linear terms, learning rates
and caps, ablations) and fix implementation issues before concluding.

## Diagnostics required in artifact

All paired contrasts, per-seed means, ablation contrasts (per scenario and
aggregate), bootstrap intervals, latency/capacity/learning diagnostics,
scenario gate checks, aggregate gate checks and the final promotion decision
must be recorded in `bench/results/inference-promotion/summary.edn` and
documented in `docs/INFERENCE-PROMOTION-GATE.md`.
