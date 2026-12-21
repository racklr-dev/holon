# Hierarchical inference-mode runtime integration (`holon-qdz.5`, Stage 4)

Opt-in whole-loop integration of the unified hierarchical active-inference
engine into `holon.sensorimotor.runtime`. Defaults are unchanged:
`:inference-mode` defaults to `:legacy` and the legacy path has no
`:inference` state block, no inference telemetry and bit-identical runtime
snapshots/telemetry. Hierarchical mode is enabled with:

```clojure
{:inference-mode :hierarchical
 :hierarchical-inference {...}   ; optional nested overrides
 :hierarchy {...}}                ; existing opt-in hierarchy stage
```

No default changes and no promotion happen here; cutover is gated by
`holon-qdz.6` (Stage 5a) and `holon-qdz.7` (Stage 5b).

## Runtime wiring

New namespaces:

- `holon.agent.hierarchical-inference-model`: config validation, chain/model
  sync, sparse emission/coupling caps, Level-0/Level-1+ log potentials and
  novelty mass.
- `holon.agent.hierarchical-inference-control`: separated control channel
  (active option lookup, perceptual prior `G_l`, `V0` subgoal seed from
  `inference-control`, bounded Bellman-max diffusion over action-model rows,
  `Pi_ctrl` state-prior projection), inference attention maps, learning gain
  and log-linear policy combine config.
- `holon.agent.hierarchical-inference`: per-step orchestration, post-step
  shock/damage pending signals and inference telemetry summary.
- `holon.agent.hierarchy-runtime` owns the sensorimotor wiring helpers
  (`attach-inference`, `finalize-inference`, `decision-efe-opts`,
  `refine-decision`, `attention-opts`, `learning-gain`, `telemetry-extras`).

In `:hierarchical` mode, on each decision tick:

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
   learned coupling counts and partition membership, `V0` from
   `inference-control/subgoal-seed`, diffused over action-model empirical
   transition rows; `Pi_ctrl` from `control-precision` (per-level `Pi_l`,
   planning uncertainty, floor/drive/urgency/surprise safety gates, shock
   attenuation and negative recovery velocity). This replaces the heuristic
   top-down `V`/portal-only projection and `attenuate-top-down-precision`
   integration in the runtime decision path.
5. **Decision** — soft inferred `q_0` belief replaces scope-soft centroid
   heuristics; the control channel provides `:state-prior` /
   `:state-prior-precision`; scalar precision-attention is not resolved or
   used (attention maps and learning-rate gain come from inference `Pi_ctrl`,
   novelty mass); the unified `inference-policy` log-linear posterior
   (habitual, EFE, arbiter raw precision, skill spread, counterfactual TM)
   replaces scalar linear weighting and exposes `:policy-complexity`.
6. **Preserved components** — exact conjugate region channel filters,
   semi-Markov models, action-model EFE, habitual/arbiter/credit/agenda and
   existing hierarchy/meta-stable/transfer mechanics are reused unchanged.

### Sparse caps and bounded latency

`:hierarchical-inference` defaults bound every per-tick loop:

- emission: `:emission :max-bits-per-state` (256), active observation bits
  `:max-observe-bits` (64), sparse count pruning/support thresholds;
- coupling: `:max-coupling-entries` (256) global sparse `N_l(p,c)` cap with
  log-G resynchronization after pruning; chain edges follow hierarchy levels;
- precision: `:learner :precision-sweeps` (1) and `:max-sweeps` (<=8),
  `Pi_l` in `[min-pi, max-pi]` (default `[0.05, 5.0]`);
- control: `:diffusion-steps` (8, <=64), `:diffusion-decay` (0.85).

`:hierarchical-inference` nested ablation switches (`:ablate`) are real
config paths: `:emission?`, `:coupling?`, `:precision?`, `:goal?`,
`:shuffle-goal?`, `:control?`, plus `:learn? false` for frozen inference
controls.

### State, snapshots and telemetry

Hierarchical mode adds an optional `:inference` integrated state block
(validated by `holon.sensorimotor/validate-state`), carried through
snapshot/restore/reset and EDN round-trips. It is absent in legacy mode.

`holon.sensorimotor.runtime/derive-telemetry` exposes `:inference` when
present:

- `:free-energy` / `:tree-free-energy` (`F_t`), `:precisions` /
  `:per-level-precision` (`Pi_l`), `:novelty-mass`;
- `:outer-sweeps`, `:converged?`, `:stalled?`, `:gradient-norm`;
- `:shock?`, `:shock-sources`, `:pi-control`, `:g-safe`;
- `:coupling-entries`, `:emission-bits`, `:active-level`, `:goal-support`,
  `:state-belief`.

`:policy-complexity` is exposed top-level and inside `:inference` in
hierarchical mode (log-linear selection); legacy linear selection telemetry
remains unchanged.

## Held-out sweep evaluation

Run:

```sh
jolt -A:bench -m holon.bench.hierarchical-inference
```

The runner writes canonical `bench/results/hierarchical-inference/summary.edn`
(latency fields are host-specific wall-clock measurements; deterministic
fields are verified by `bench/test/holon/bench/hierarchical_inference_test.clj`).
The evaluation uses `holon.sweep` over held-out seeds `[11 12 13 14 15]`,
two episodes per seed and deterministic pure-Jolt scenarios with the Doom
scenario ids/needs/action groups (`:basic`, `:health_gathering`,
`:defend_the_center`) plus synthetic wide multi-room navigation
(`:wide_multiroom`). **These are offline Doom-shaped task stand-ins; the
external ViZDoom sidecar is not required and these are not ViZDoom simulator
results.** Arms: `:hierarchical`, `:legacy-hierarchy`, `:legacy-noskill`,
`:frozen-hierarchical` (`:learn? false`), `:random-control`, and nested
ablations `:hierarchical-no-coupling`, `:hierarchical-no-emission`,
`:hierarchical-zero-control`, `:hierarchical-shuffled-goal`,
`:hierarchical-no-precision`. Paired-seed bootstrap intervals
(`holon.bench.spatial-eval/paired-ci`, 10,000 resamples, seed 20261217) are
recorded against the hierarchical arm, along with `holon.sweep` summaries,
per-arm latency/state-byte statistics, capacity indicators, learning
diagnostics and capacity-cap checks.

Recorded mean reward / success rate / step latency (`bench/results/hierarchical-inference/summary.edn`):

| Scenario | hierarchical | legacy-hierarchy | legacy-noskill | frozen-hierarchical | random-control |
|---|---:|---:|---:|---:|---:|
| basic | 0.044 / 0.60 | -0.038 / 0.30 | -0.038 / 0.30 | 0.044 / 0.60 | -0.050 / 0.50 |
| health_gathering | 2.350 / 0.50 | -0.200 / 0.00 | -0.200 / 0.00 | 2.350 / 0.50 | 1.840 / 1.00 |
| defend_the_center | 0.599 / 0.20 | -0.912 / 0.00 | -0.912 / 0.00 | 0.599 / 0.20 | -0.610 / 0.30 |
| wide_multiroom | 0.898 / 1.00 | 0.658 / 0.80 | 0.658 / 0.80 | 0.898 / 1.00 | 0.228 / 0.40 |

Paired-seed hierarchical minus legacy-hierarchy reward contrasts:
health_gathering `+2.550 [2.550, 2.550]`, defend_the_center
`+1.511 [0.000, 4.331]`, wide_multiroom `+0.240 [0.040, 0.440]`,
basic `+0.082 [-0.042, 0.230]`. Against random control:
health_gathering `+0.510 [0.510, 0.510]`, wide_multiroom
`+0.670 [0.196, 1.144]`, defend_the_center `+1.209 [-0.303, 3.930]`,
basic `+0.094 [-0.144, 0.332]`. Frozen/ablation arms tie the hierarchical arm
on these short horizons except wide_multiroom shuffled-goal/zero-control
(`-0.008 [-0.016, 0.000]` difference); this is reported honestly. Capacity
checks (`coupling-entries-within-cap?`, `emission-bits-within-cap?`,
`outer-sweeps-bounded?`) are all true and pressure/saturation flags are zero;
step latency stays within the 25 ms budget check and is recorded per arm.
