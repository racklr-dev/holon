# Hierarchical active-inference runtime integration

Status: **single promoted runtime path since Stage 5b (`holon-qdz.7`)**.
Stages 4/5a originally introduced this engine as opt-in (`:inference-mode
:hierarchical`) and evaluated it against legacy comparators; the pre-registered
Stage 5a gate passed (`:promote`). Stage 5b then removed `:inference-mode` and
the legacy seams, so every `holon.sensorimotor.runtime` now constructs the
`:inference` state and runs this engine. The pre-cutover Stage 4/5a artifacts
below remain frozen historical evidence.

```clojure
{:hierarchical-inference {...}   ; optional nested overrides
 :hierarchy {...}}                ; optional event-driven hierarchy stage
```

There is no runtime path without inference and no linear decision path.

## Runtime wiring

Namespaces:

- `holon.agent.hierarchical-inference-model`: config validation, chain/model
  sync, sparse emission/coupling caps, Level-0/Level-1+ log potentials and
  novelty mass.
- `holon.agent.hierarchical-inference-control`: separated control channel
  (active option lookup, perceptual prior `G_l`, `V0` subgoal seed from
  `inference-control`, bounded Bellman-max diffusion over action-model rows,
  `Pi_ctrl` state-prior projection), inference-derived attention maps, learning
  gain and the log-linear policy combine config.
- `holon.agent.hierarchical-inference`: per-step orchestration, post-step
  shock/damage pending signals and inference telemetry summary.
- `holon.agent.hierarchy-runtime`: runtime wiring helpers (`attach-inference`,
  `finalize-inference`, `decision-efe-opts`, `refine-decision`,
  `attention-opts`, `learning-gain`, `telemetry-extras`) plus optional
  hierarchy coordinator/telemetry integration.

On each decision tick:

1. **Perception (`inference-model`)** — `emission` sparse Bernoulli model
   scores the shared sparse feature SDR bits for grounded state IDs; Level-0
   `log psi_0` combines emission likelihood, the action-model transition prior
   (`prev-q` from the previous tree-BP marginal, previous action) and exact
   conjugate region channel predictive probabilities (previous runtime region
   channel nodes, discrete outcomes only). Level `l>=1` `log psi_l` uses exact
   `inference-perception/semimarkov-log-prior` Gamma-Poisson sojourn hazards
   and Dirichlet exit rows from the hierarchy level semi-Markov model.
2. **Inference (`inference-learning/observe-step`)** — exact single-pass tree
   BP over the level chain, sparse coupling counts `N_l` updated from pairwise
   joints with innovation weighting/forgetting and resynchronized `log G_l`,
   bounded precision sweeps (`Pi_l`), and CUSUM/shock control-precision safety
   using pending environment damage/shock signals.
3. **Emission update** — sparse `c_{s,j}` counts updated from Level-0
   responsibilities with forgetting/pruning and caps; novelty mass comes from
   the pre-update emission likelihoods with a virtual novelty state.
4. **Control channel** — active hierarchy option gives `G_l(c|p)` from
   learned coupling counts and partition membership; `V0` from
   `inference-control/subgoal-seed`, diffused over action-model empirical
   transition rows with bounded Bellman-max backup; `Pi_ctrl` from
   `control-precision` (per-level `Pi_l`, planning uncertainty, floor/drive/
   urgency/surprise safety gates via `goals/attenuate-top-down-precision`,
   shock attenuation and negative-recovery-velocity velocity gates). The
   hierarchical planner's persisted `:top-down` potential/refresh remains
   internal to the hierarchy stage's own option planning; runtime decisions no
   longer use the removed heuristic `hierarchy-runtime/decision-opts` merge.
5. **Decision** — soft inferred `q_0` tree-BP belief is the only state-belief
   path (scope-soft centroid helpers removed); the control channel provides
   `:state-prior`/`:state-prior-precision`; the unified `inference-policy`
   log-linear posterior (habitual warmup prior, EFE likelihood, arbiter raw
   precision relative to `prior-var`, spread-scaled skill, counterfactual TM)
   is the only combination path (linear `:weights-high`/`:weights-low` removed)
   and exposes `:policy-complexity`. Attention maps use inference `Pi_ctrl`
   precision and novelty mass via `precision-salience?` (the scalar
   `holon.sensorimotor.precision-attention` module and `:precision-gain?` path
   were removed); optional learning-rate gain uses
   `hierarchical-inference-control/gain-factor` under `:inference-gain?`.
6. **Preserved components** — `goals/attenuate-top-down-precision` as the
   canonical safety gate; Bellman-max diffusion; anti-dwell/settle and
   sojourn/escape shaping; hierarchy failure/damage risk penalties;
   deterministic greedy/min-continuation EFE and option search; CUSUM `g_safe`
   shock/damage attenuation; exact conjugate region filters; Gamma-Poisson
   semi-Markov timing; sparse caps and EDN purity; habitual/arbiter/credit/
   agenda and existing hierarchy/meta-stable/transfer mechanics.

### Sparse caps and bounded latency

`:hierarchical-inference` defaults bound every per-tick loop:

- emission: `:emission :max-bits-per-state` (256), active observation bits
  `:max-observe-bits` (64), sparse count pruning/support thresholds;
- coupling: `:max-coupling-entries` (256) global sparse `N_l(p,c)` cap with
  log-G resynchronization after pruning; chain edges follow hierarchy levels;
- precision: `:learner :precision-sweeps` (1) and `:max-sweeps` (<=8),
  `Pi_l` in `[min-pi, max-pi]` (default `[0.05, 5.0]`);
- control: `:diffusion-steps` (8, <=64), `:diffusion-decay` (0.85).

`:hierarchical-inference` nested ablation switches (`:ablate`) are real config
paths: `:emission?`, `:coupling?`, `:precision?`, `:goal?`,
`:shuffle-goal?`, `:control?`, `:learn-coupling?`, `:tree-bp?`,
`:shuffle-coupling?`, `:free-energy-growth?`, plus `:learn? false` for frozen
inference controls. Optional runtime features (`:tm-motor-proposal?`,
`:inference-gain?`, `:anti-dwell-*`, `:settle-weight`, `:habitual-distill-*`)
remain opt-in.

### State, snapshots and telemetry

Every runtime has the validated `:inference` integrated state block
(`holon.sensorimotor/validate-state`), carried through snapshot/restore/reset
and EDN round-trips. `holon.sensorimotor.runtime/derive-telemetry` exposes
`:inference`:

- `:free-energy` / `:tree-free-energy` (`F_t`), `:precisions` /
  `:per-level-precision` (`Pi_l`), `:novelty-mass`;
- `:outer-sweeps`, `:converged?`, `:stalled?`, `:gradient-norm`;
- `:shock?`, `:shock-sources`, `:pi-control`, `:g-safe`;
- `:coupling-entries`, `:emission-bits`, `:active-level`, `:goal-support`,
  `:state-belief`.

`:policy-complexity` is exposed top-level and inside `:inference`.

## Held-out sweep evaluation

### Current single-path ablation runner

```sh
jolt -A:bench -m holon.bench.hierarchical-inference
```

The current runner writes canonical
`bench/results/hierarchical-inference-single-path/summary.edn` (latency fields
are host-specific; deterministic fields are verified by
`bench/test/holon/bench/hierarchical_inference_test.clj`). Default protocol:
held-out seeds `[11 12 13 14 15]`, two episodes/seed, deterministic pure-Jolt
scenarios `:basic`, `:health_gathering`, `:defend_the_center`,
`:wide_multiroom` and `:multi_room_sparse`. **These are offline Doom-shaped
task stand-ins; the external ViZDoom sidecar is not invoked and these are not
ViZDoom simulator results.** Current arms: `:hierarchical`,
`:frozen-hierarchical` (`:learn? false`), `:random-exploration`, and nested
ablations `:fixed-G`, `:fixed-Pi`, `:top-down-only`, `:no-emission`,
`:no-habit-prior`, `:no-F-growth`, `:shuffled-coupling`, `:zero-Pi`,
`:no-coupling`, `:shuffled-goal`. No legacy inference-mode comparator arms
remain runnable.

### Frozen pre-cutover Stage 4/5a evidence

The Stage 4 (`bench/results/hierarchical-inference/summary.edn`) and Stage 5a
(`bench/results/inference-promotion/summary.edn`) artifacts were produced
before the cutover with the then-available `:legacy` comparator modes. They
are retained unchanged as historical gate evidence and are guarded by
`holon.bench.hierarchical-inference-test` and
`holon.bench.inference-promotion-test`; the Stage 5a runner was retired with
the legacy modes. See
[INFERENCE-PROMOTION-GATE.md](INFERENCE-PROMOTION-GATE.md) and
[S5A-PREREGISTRATION.md](S5A-PREREGISTRATION.md) for the pre-registered
protocol, gate decision `:promote`, contrasts and limitations.

Pre-cutover Stage 4 recorded mean reward / success rate
(`bench/results/hierarchical-inference/summary.edn`, historical):

| Scenario | hierarchical | legacy-hierarchy | legacy-noskill | frozen-hierarchical | random-control |
|---|---:|---:|---:|---:|---:|
| basic | 0.044 / 0.60 | -0.038 / 0.30 | -0.038 / 0.30 | 0.044 / 0.60 | -0.050 / 0.50 |
| health_gathering | 2.350 / 0.50 | -0.200 / 0.00 | -0.200 / 0.00 | 2.350 / 0.50 | 1.840 / 1.00 |
| defend_the_center | 0.599 / 0.20 | -0.912 / 0.00 | -0.912 / 0.00 | 0.599 / 0.20 | -0.610 / 0.30 |
| wide_multiroom | 0.898 / 1.00 | 0.658 / 0.80 | 0.658 / 0.80 | 0.898 / 1.00 | 0.228 / 0.40 |

Paired-seed hierarchical minus legacy-hierarchy reward contrasts in that
artifact: health_gathering `+2.550 [2.550, 2.550]`, defend_the_center
`+1.511 [0.000, 4.331]`, wide_multiroom `+0.240 [0.040, 0.440]`, basic
`+0.082 [-0.042, 0.230]`. Capacity checks were all true with zero
pressure/saturation flags and latency stayed within the 25 ms budget.
