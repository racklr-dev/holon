# Doom learning diagnosis (post-review-6, 2026-12-20)

Evidence-backed diagnosis of why the unified post-review-6 runtime fails to
learn the three Doom scenarios, combining learning-r2 telemetry, the
pre-registered model-size sweep, local research materials under
`~/src/neural-net-ideas`, and targeted online research. This document is
diagnostic input for `holon-4cf.4`; no default, adoption or accepted-artifact
change is implied.

## 1. What the new evaluation established

Source evidence: `demos/doom/results/learning-r2/` (protocol
`demos/doom/LEARNING-R2-PREREGISTRATION.md`, source commit `98eebba`),
summary in `docs/DOOM-RESULTS.md`. Matched persistent-runtime arms
`sensorimotor-flat` and `sensorimotor-hierarchy` (seeds 1-5, 60 episodes,
12-episode blocks, identical config except hierarchy stage/goal blocks/apical
width) both fail to learn Doom to the frozen v5 standard:

| Scenario | Flat mean / reached | Hierarchy mean / reached | Frozen v5 best |
|---|---:|---:|---:|
| basic | -212.13 / 106/300 | -212.13 / 106/300 | scripted 57.03 |
| health_gathering | 349.69 / 42/300 | 353.37 / 40/300 | linear-q 516.27 |
| defend_the_center | -0.967 / 0/300 | -0.980 / 0/300 | linear-q 5.873 |

The hierarchy - flat matched contrast is zero on basic (identical outcomes),
slightly negative on defend (-0.013, 95% CI -0.037..0.007) and +3.68 on
health (CI -44.23..55.87). Persistent flat also trails the earlier fresh
runtime rfn arm on health/defend (rfn health 430.55, defend 0.310). No arm
beats any frozen control/baseline; on health all arms also trail random
(396.63).

## 2. What telemetry rules in and out

### 2.1 Sequence memory / TM capacity is not the visible bottleneck

Per-step accumulated TM activity (amended learning-r2 diagnostics; flat arm;
hierarchy nearly identical):

- prediction accuracy: basic 0.799, defend 0.982, health 0.978;
  burst rate: basic 0.201, defend 0.0176, health 0.0223;
- TM used fraction: basic 0.254, defend 0.255, health 0.510; TM capacity flags
  report over-capacity/headroom, never under-capacity.

Caveat: high prediction accuracy can reflect predictable/stale views (the
policy mostly turns/stops and rarely changes the scene meaningfully), not
task competence. Still, TM is not failing to predict its inputs or saturating
its learned capacity. Any fix that only increases TM size is unlikely by
itself to solve the tasks; the model-size sweep tests scaling trends directly.

### 2.2 Spatial pooling and representation

SP capacity reports sustained `pressure` in basic and defend (1.0 rate) and
0.33-0.50 in health, with both `spatial-pooler-pressure` and
`spatial-pooler-headroom` reasons (some columns always active, others never
active) on the 16-column baseline. The baseline visual feature path is a
4x4 classified frame through a `[2 2]` grid, 4 buckets, 2 active bits (48
sensory bits), SP 16 columns, TM 16x1. This is far smaller than the 627-bit
feature space the frozen v5 agent/linear-Q controls use on the same scenario
observations (item SDR 256, scalar/bearing/event blocks, TM 256 cells), and
much smaller than typical HTM research configurations (Section 3).

### 2.3 Policy, decision and credit are the strongest bottleneck signals

- All decisions in all scenarios/arms are `:deliberative` (planning-mode
  fraction 1.0; planning uncertainty ~0.55-0.63 > 0.35 threshold), so the
  combined decision uses the deliberative weights (`:efe` 0.7 / `:habitual`
  0.2 / `:arbiter` 0.1 plus skill weight, normalized) rather than the fast
  habitual/arbiter mixture.
- EFE fallback rate is essentially zero (0.002/0.0002/0.0002), skill
  proposal is present on 100% of steps, and habitual selection weight is
  constant 0.160. Habitual selectivity/agreement is low on basic
  (0.274/0.113), moderate on defend (0.290/0.558 hierarchy) and high on
  health (0.835/0.862) without translating into reward.
- Behavioral action marginals from group-action fractions:
  - basic: near-uniform turn (left/still/right ~0.35/0.29/0.35) and fire-on
    ~0.704; reward is essentially random-level (106/300 reached vs random
    108/300, mean -212 vs random -142.7);
  - defend: fire-on only 0.0085 (flat) / 0.0023 (hierarchy) of steps and 0/300
    threshold hits; almost all mass is turn-left/turn-right/still with almost
    no firing -> zero kills over 300 episodes;
  - health: mostly turn-still + move-forward/still with no upward trend over
    12-episode blocks.
- Training progress diagnostics are flat or noisy-declining: basic
  `peaked-declining`/capacity `pressure`/`reduce-or-regularize` (both arms);
  defend `improving`/`pressure`/`increase-capacity` (a tiny ~0.03 reward
  movement on a -0.98 scale, not task learning); health flat
  `plateaued`/`headroom` and hierarchy `plateaued`/`pressure`.
- Persistent-runtime flat is worse than fresh-runtime rfn on health
  (349.69 vs 430.55) and defend (-0.967 vs 0.310) while basic changes little
  (-212.13 vs -210.57): carrying all runtime state across episodes is
  associated with degradation, not beneficial accumulation. This needs a
  reset-state diagnosis/fix candidate (Section 6).

### 2.4 Exploratory decision probe (excluded from scored artifacts)

A 40-step diagnostic probe on `defend_the_center` seed 1 with the flat
learning-r2 runtime (not an evaluation shard) showed the proposal mechanics:

- At step 0 all proposals are uniform (1/6 per joint action); combined
  weights are EFE 0.56 / habitual 0.16 / arbiter 0.08 / skill 0.20.
- From about step 10 the short-term skill proposal becomes sharply
  one-hot-like on a single turn action (`:skill` probability
  0.999999999995 on action 2, later action 4, fire always off), so the
  combined score is dominated by `0.20 * 1.0` plus the near-uniform others;
  the chosen action locks onto that skill action while EFE/habitual/arbiter
  distributions stay near-uniform (~0.14-0.20 per action). Planning
  uncertainty is near 1.0 initially and remains above the 0.35 deliberative
  threshold.
- This is consistent with the learned skill tables (`skill/arbitrate` with
  epsilon 0 returns a one-hot distribution on any positive spread, even
  tiny, after `:minimum 1` cues become eligible) and the observed defend
  fire-off collapse. Once skill locks onto a non-firing action, the policy
  never discovers kill outcomes and the Q/arbiter proposals cannot compete.
- Even without skill dominance, early EFE and habitual/arbiter distributions
  are nearly uniform, so proposal temperature/weight calibration and
  outcome preferences (Section 5, H1/H3) matter as much as capacity.

### 2.5 Hierarchy diagnostics

Level 1 emerges in 1/5 basic seeds (other basic seeds stay in a single
grounded `:combat` state, so no partitioner graph exists) and 5/5
health/defend seeds, always with 2 basins and 4 options (2 stay + 2 reach).
Level count maxes at 2; level-2+ step fraction is 0 everywhere. Spawn
rejections are dominated by `diameter-within-horizon` (37 basic / 322 defend
/ 521 health) plus `no-relational-level` (193 basic), `flat` (348 health),
`low-timescale-separation` (347 health), `no-sustained-residual` (230 health
/ 86 defend) and `insufficient-evidence` (14/40/72). Relabels are 0
everywhere; interrupts occur (2/268/15; shock 1/178/5, timeout 1/90/10),
failures 1.55/170.38/12.61, damage 0.

Top-down precision explains why hierarchy cannot help basic and is too weak
to matter on the others: raw/effective/gate/positive-fraction is
basic 0.093/0.000/0.000/0.000 (gate zeroes hierarchy influence; hence
identical flat outcomes), defend 0.560/0.140/0.225/0.279, health
0.622/0.280/0.427/0.549. Goal blocks are active during episodes (step-mean
levels/SDR bits 0.19/0.78 basic, 0.97/3.89 defend, 0.99/3.96 health; peak
1 level/4 bits on health/defend; goal-level step fractions
0.158/0.973/0.991), so the review-6 goal-SDR/terminal fixes work but do not
create reward-relevant abstractions.

Interpretation: the lower-level policy/credit failure dominates. Tuning
hierarchy capacity/spawn rules before fixing lower-level learning is unlikely
to produce reward gains; hierarchy remains a useful separate research track
once the flat runtime can at least approach the stronger frozen controls.

## 3. Local materials synthesis (`~/src/neural-net-ideas`)

### holon docs and results

- `docs/DOOM-RESULTS.md`: frozen v5 controls on the same scenarios/seeds
  achieve basic scripted 57.03, health linear-Q 516.27, defend linear-Q 5.87.
  The v5 agent/linear-Q feature space is 627 bits (item SDR 256, scalar,
  bearing, event/phase, TM context) with explicit attention, whereas the
  unified runtime maps the same classified observations to a 48-bit visual
  feature space plus 16-column SP/TM. The frozen controls succeed with the
  same episode budget, so budget alone is not the full explanation.
- `demos/doom/results/tuning-r1/README.md`: default-agent TM sizing sweep
  (256-2048 cells) found no reliable sizing gain and capacity headroom; TM
  size scaling was already questioned on this domain.
- `demos/doom/results/rfn/report.md` and
  `demos/doom/results/hierarchy/report.md`: earlier fresh-runtime rfn and
  hierarchy runs similarly trail controls; persistent hierarchy (including
  review-6 fixes) reproduces the same qualitative failure.
- `docs/SENSORIMOTOR-ARCHITECTURE.md`, `docs/HIERARCHICAL-PLANNING.md` and
  `docs/TELEMETRY.md`: document the shared descriptor, proposal combination,
  grounding outcome schema/preferences, hierarchy option lifecycle and
  telemetry semantics used above.

### HTM papers and research code

- `htmresearch/docs/HTM_whitepaper/HTM_CorticalLearningAlgorithms.pdf`,
  `neco_a_00893.pdf` (Cui, Ahmad, Hawkins 2016, *Continuous Online Sequence
  Learning with an Unsupervised Neural Network Model*, Neural Computation
  28(11):2474-2504, doi:10.1162/NECO_a_00893): HTM sequence memory learns
  high-order/branching sequences online, but with high-dimensional sparse
  column/cell populations and activation thresholds; our 16-column x1-cell
  setup is an extremely reduced version.
- `htmpapers/frontiers/why_neurons_have_thousands_of_synapses/README.md`
  (Hawkins & Ahmad 2016, Front. Neural Circuits 10:23) and
  `htmpapers/frontiers/the_htm_spatial_pooler_.../README.md`: SP/TM
  sequence learning works through many-column sparse codes; SP is evaluated
  on entropy, stability, noise robustness and continuous learning rather
  than tiny fixed-column codes.
- `htmpapers/arxiv/how_can_we_be_so_dense/README.md`: sparse representations
  need sufficient dimensionality to gain robustness/generalization; a
  low-dimensional 48-bit/16-column code limits separability of Doom phases
  and action outcomes.
- `nupic.core-legacy/src/nupic/algorithms/TemporalMemory.hpp`: reference C++
  TM defaults are `columnDimensions {2048}`, `cellsPerColumn 32`,
  `activationThreshold 13`, `initialPermanence 0.21`, permanence increment/
  decrement 0.10, `maxSegmentsPerCell 255`, `maxSynapsesPerSegment 255`.
  The Doom runtime uses 16 columns x1 cell, threshold 4, permanence +0.10/
  -0.02. HTM's predictive robustness depends on multi-cell columns and
  larger populations; our single-cell columns cannot represent multiple
  contexts per column.
- `comportex/src/org/nfrac/comportex/layer/params.cljc` and
  `comportex/src/org/nfrac/comportex/demos/q_learning_1d.cljc`: comportex
  defaults use distal `max-segments 5`, `max-synapse-count 22`,
  `new-synapse-count 12`, `stimulus-threshold 9`, `learn-threshold 7`,
  `perm-inc 0.05`, `perm-dec 0.01`, `perm-init 0.16`; its Q-learning demo
  uses 500 sensor columns / 30 action columns, Q estimates from active
  proximal permanences, `q-alpha 0.2`, `q-discount 0.8` and explicit reward
  scaling. Our runtime has far fewer columns/synapses and mixes EFE,
  habitual, arbiter and skill rather than a direct stable Q estimator.
- `htmresearch/projects/feedback/README.md` and
  `htmresearch-core/src/nupic/experimental/ApicalTiebreakTemporalMemory.cpp`:
  apical feedback/top-down context helps disambiguate ambiguous inputs and
  retain higher-order context; our hierarchy top-down precision is gated off
  on basic and weak/attenuated on health/defend, so the intended feedback
  path is not reaching lower-level decisions.
- `htmresearch/htmresearch/frameworks/rl/dqn.py` and
  `htmresearch/projects/sparse_rl/sparse_dqn.py`: reference DQN uses
  `gamma 0.99`, learning rate 1e-4, target update 1000, batch 32,
  `min_steps 10000`, replay 10000; sparse Atari experiments run 1e6 steps
  with k-sparse CNN/linear layers (k=40, weight sparsity 0.3). These point
  to replay/target stability and sample budget as standard companions to
  sparse representation; our online loop has no replay/target network and
  only ~15-34k steps per scenario arm.
- `SpikingBrain-7B/README.md` / `SpikingBrain_Report_Eng.pdf`: hybrid
  spiking/attention/MoE large models demonstrate efficient sparse inference
  at large scale; not direct evidence for a small HTM RL controller, but
  reinforces that sparse spiking systems rely on architecture/scale rather
  than raw spiking alone. Treat as context, not a tuning recipe.

## 4. Online research synthesis

- Struye et al., *HTMRL: Biologically Plausible Reinforcement Learning with
  Hierarchical Temporal Memory* (2019/2020): strictly SP-based HTM RL with
  default 2048-bit SDRs / 40 active bits (~2% sparsity), boosting for
  exploration and reward-scaled synapse growth; scales to large state/action
  spaces and adapts when tasks shuffle. URL:
  <https://arxiv.org/html/2009.08880v1> and
  <https://ceur-ws.org/Vol-2491/abstract15.pdf>. Implication: our 16-column
  x1-cell/48-bit code is far outside the regime where HTMRL-style
  exploration/stability is demonstrated; active-bit sparsity/boosting and
  reward scaling deserve explicit experiments.
- Ahmad & Hawkins, *Properties of Sparse Distributed Representations and
  their Application to Hierarchical Temporal Memory* (2015),
  <https://arxiv.org/abs/1503.07469>: capacity/overlap of SDRs depends
  exponentially on dimensionality; tiny SDR populations saturate/alias
  quickly. This aligns with the SP pressure/coarse phase observations and
  the model-size sweep.
- ViZDoom DRL literature (e.g., Wydmuch/Kempka/Jaskowski ViZDoom
  competitions; PPO/DQN ViZDoom benchmarks such as
  <https://vfast.org/journals/index.php/VTSE/article/download/2348/1832> and
  <https://ieeexplore.ieee.org/document/9668479>): standard agents use
  stacked 84x84x4 frames, PPO/DQN with replay/target networks or recurrent
  memory, and 500k-2M environment steps; they handle partial observability
  through frame stacking/recurrence and rely on reward/advantage
  normalization. Our classified observations already give a stronger
  symbolic prior than raw pixels (and scripted/linear-Q prove that prior is
  exploitable within the same budget), but our controller has no replay/
  target stabilization, uses a 4-state grounded action model, and its
  deliberative EFE preference does not directly consume the scenario
  reward/event shaping that the frozen controls learn from.
- Active inference/options references collected in
  `docs/HIERARCHICAL-PLANNING.md` (Sutton/Precup/Singh options, option
  critic, hierarchical active inference) support the hierarchy machinery in
  principle, but the same literature notes option utility depends on
  correct lower-level reward/value estimation; our hierarchy cannot rescue
  a lower-level policy that does not value kill/hit/pickup outcomes.

## 5. Prioritized hypotheses

1. **H1 (primary, proposal/decision mismatch):** The short-term skill
   proposal becomes one-hot on a single action after a few steps and, at its
   combined weight (~0.20), locks the combined argmax onto a non-firing
   action on defend (direct probe: skill probability 0.999999999995 on one
   turn action from step 10; baseline defend reward -1/3 fires/68 steps vs
   noskill probe +2/87 fires and habit-major +3/54 fires on seed 1).
   Deliberative EFE also occupies ~0.56 of the base proposal weight in every
   step (100% `:deliberative`; planning uncertainty 0.55-0.63 > 0.35), and
   its preferences derive only from homeostatic need bins
   (`grounding/preferences-from-needs`): event outcomes (hit/kill, pickups,
   damage-taken) carry zero utility in `outcome-utilities`, and ammo/aim
   homeostatic preferences can actively discourage firing on defend.
   Habitual Q receives the composed credited reward/shaping but its ~0.16
   selection weight cannot override a sharp skill/EFE distribution; an
   untrained uniform skill proposal adds a constant across actions and does
   not change argmax until cues become discriminative, after which the
   unsoftened deterministic distribution dominates.
   *Evidence:* defend fire-on <1% and 0 kills, basic at random, all
   deliberative, habitual agreement low basic; health high habitual
   agreement yet reward plateau; hierarchy arm no better.
   *Signature to test:* per-step EFE vs habitual/arbiter score/weight
   diagnostics; provide event/outcome utilities or lower deliberative
   dominance/raise habitual/arbiter/explore weight and observe defend
   fire-on/kills and basic/health reward changes. *Risk:* overfitting
   scenario reward shaping; keep all mapping/weights under `demos/doom` or a
   generic configurable outcome-utility API.

2. **H2 (representation/scale):** 48-bit visual code / 16 SP-TM columns lose
   item/event/bearing information that the v5 627-bit controls exploit
   (`doom.agent` features and linear-Q). Model-size sweep tests whether
   larger visual grid/buckets/columns/cells improve metrics; if scaling
   does not help, the encoder/feature interface (not raw size) is the
   limit; a richer generic structured-observation adapter is then indicated.
   *Evidence:* TM prediction accuracy is high but policy blind; SP pressure;
   v5/linear-Q advantage; local HTM scale references. *Signature:* larger
   sizes improve TM/SP metrics and/or reward curves; or flat response
   across sizes isolates algorithm/credit as cause.

3. **H3 (exploration/credit/stability):** Habitual `epsilon 0.05` is not
   used in `decide` (`habitual/propose` defaults explore? false), no replay/
   target stabilization, and sparse reward updates; skill proposal is
   uniform before cues are eligible (which adds the same constant to every
   action and therefore does not change argmax, though it consumes weight
   mass until trained). Persistent-runtime degradation versus fresh rfn
   suggests cross-episode state/belief/habitual carryover or terminal reset
   semantics need diagnosis. *Signature:* action entropy/fire rates and
   gradual reward climb with exploration/replay/reset ablations; compare
   fresh vs persistent state subsets.

4. **H4 (hierarchy not yet effective):** Level 1 forms in structured
   scenarios but Level 2+ is blocked by `diameter-within-horizon` and
   coarse 3-state phase grounding; relabels 0; top-down precision is zeroed
   on basic and attenuated on others; hierarchy config changes alone are
   unlikely to help until H1/H2/H3 improve the lower-level policy.
   *Signature:* hierarchy gains only after lower-level action/reward curves
   rise; then test option horizon/spawn/grounding enrichment.

5. **H5 (sample budget/domain priors):** 60 episodes/seed is far below DRL
   budgets (Section 4), but frozen scripted/linear-Q reach strong scores in
   the same budget; sample budget is a constraint on any fix, not the sole
   diagnosis. Evidence would be learning curves that keep rising past 60
   episodes under fixes; report limits honestly.

## 6. Concrete candidate fixes and experiments

### Adapter-level (stay under `demos/doom`)

- **Doom outcome preferences / reward shaping bridge:** supply a
  Doom-side `:preferences-fn` (or generic outcome-utility config) combining
  homeostatic need utilities with scenario event/shaping utilities
  (`:event-rewards`/raw reward terms), so EFE values hit/kill/pickup/
  damage correctly. Expected signature: defend fire-on/kills and basic
  episode reward rise; health pickup/death timing improves; no engine layout
  change. Risks: shaping bias; keep mapping/config in `demos/doom` and
  pre-register/amend protocol for evaluation.
- **Doom structured observation encoder:** add generic sensory blocks for
  item categories/sector/distance, scalars (health/ammo/threat/aim),
  bearings and events (reusing Doom-side classification data) in addition
  to the 4x4 frame, rather than only increasing frame grid. Expected
  signature: better action discrimination and TM/SP utilization; check via
  model-size sweep first to see whether naive scaling is enough.
- **Adapter config tuning (separate arm, not default):** exploration and
  proposal weights (habitual/arbiter/EFE weights, planning uncertainty
  threshold, planning temperature/horizon/beam, habitual epsilon/alpha/eta,
  skill epsilon/disable on untrained), and persistent vs fresh reset
  protocol; pre-register new protocol/amendment and evaluate alongside
  existing arms.

### Generic engine-level (tests-first, default-off/identity)

- **Configurable outcome utilities:** extend grounding outcome schema/
  preferences to accept generic per-outcome or per-event utilities supplied
  by an adapter/config (or a preference-fn hook with tests), keeping default
  behavior bit-identical.
- **Decision diagnostics & exploration correctness:** expose per-step chosen
  proposal source/weights/action scores in opt-in telemetry (read-only);
  verify whether `habitual` epsilon is reachable in `decide` and whether
  `skill` should return no proposal when all action estimates are
  non-informative (uniform distribution currently contributes weight without
  discrimination); add regression tests.
- **Persistent runtime terminal-state audit:** test which transient state
  (grounding current-id, beliefs/action model, curiosity/agenda pending,
  habitual-pending, attention, skill pending) should be reset or decayed at
  episode boundaries; verify persistent flat recovers/rivals fresh-rfn on
  health/defend without changing default off behavior.
- **Hierarchy follow-ups after lower-level fixes:** only if level-1 options
  show value, revisit spawn criteria/`diameter-within-horizon`/grounding
  states and top-down precision attenuation on basic.

### Expected measurable signatures (summary)

| Candidate | Expected primary signature | Guardrail |
|---|---|---|
| Event/outcome preference bridge | defend fire-on & kills > 0; basic reward < 0 baseline; health trend | no default change; held-out seeds; no domain tokens in src/holon |
| Structured observation blocks | higher action discrimination/health & defend curves; TM/SP metrics | quality/duplicate/layout guard; deterministic |
| Exploration/weight/epsilon fix | action entropy/explore reach changes; reward rises if H1/H3 | bounded, pre-registered; avoid seed overfit |
| Persistent reset audit | persistent flat ≈/better than fresh rfn on health/defend | default identity tests; snapshot/reset determinism |
| Hierarchy tuning | only after lower-level learning; level-2+ emergence useful | keep opt-in, no silent adoption |

## 7. Model-size sweep findings

Pre-registered in `demos/doom/MODEL-SIZE-SWEEP-PREREGISTRATION.md`; artifacts
in `demos/doom/results/model-size-sweep/` (screening) and
`demos/doom/results/model-size-sweep/validation/` (held-out seeds 4,5).
Screening used seeds 1-3, 24 episodes/seed, all three scenarios, flat and
hierarchy arms (1,728 episodes) for variants:

- `small`: grid [1 1], buckets 4, active-bits 2, 16 columns x1 cell, SP
  activation 0.25;
- `medium`: learning-r2 baseline (grid [2 2], buckets 4, active-bits 2,
  16 columns x1 cell, activation 0.25);
- `large`: grid [4 4], buckets 4, active-bits 2, 32 columns x1 cell,
  activation 0.25;
- `xlarge`: grid [4 4], buckets 8, active-bits 2, 64 columns x2 cells,
  activation 0.1875.

Screening pooled means (reached/72 per arm/scenario):

| Variant | Arm | basic | health_gathering | defend_the_center |
|---|---|---:|---:|---:|
| small | flat | -204.49 (25) | 352.28 (10) | -0.986 (0) |
| small | hierarchy | -204.49 (25) | 347.33 (10) | -0.958 (0) |
| medium | flat | -204.49 (25) | 352.28 (10) | -0.986 (0) |
| medium | hierarchy | -204.49 (25) | 347.33 (10) | -0.986 (0) |
| large | flat | -203.44 (25) | 361.61 (10) | -1.000 (0) |
| large | hierarchy | -203.44 (25) | 396.00 (18) | -0.986 (0) |
| xlarge | flat | -164.74 (32) | 375.44 (12) | -0.972 (0) |
| xlarge | hierarchy | -165.01 (32) | 377.78 (15) | -1.000 (0) |

Screening ranking score (mean standardized paired-seed delta vs medium
across scenarios/arms): xlarge 0.1535 > large 0.0828 > small 0.0393;
xlarge and medium were promoted to held-out seeds 4-5 x 60 episodes
validation. Scaling trends: small and medium produce almost identical
outcomes; larger variants improve basic (~+40 reward, 32 vs 25 reached/72)
and health (~+23 to +49 reward, 12-18 vs 10 reached/72) modestly while
defend stays at zero kills/reached in every variant; all variants report
`plateaued` progress and TM/SP headroom (TM prediction accuracy ~0.76-0.80
basic / 0.98 defend / health; burst rate ~0.20 basic / 0.02 defend-health),
and screening latency rises modestly (medium-flat ~7.7 ms mean step,
xlarge-hierarchy ~10.3 ms mean / 17.8 ms p99 on defend seed 1). Thus model
size provides a small capacity/representation gain on basic/health but no
sweet spot that learns defend or closes the gap to frozen controls; this
supports H1/H3 (policy/credit/skill dominance) over pure capacity as the
primary bottleneck.

Held-out validation (seeds 4-5 x60; medium and xlarge only; 1,440 episodes):
`xlarge` vs `medium` paired deltas were basic +0.333 [0.000, 0.667]
(reached 52/120 both arms/variants), defend flat +0.033 [0.000, 0.067] /
hierarchy -0.008 [-0.017, 0.000] (0/120 reached everywhere), health flat
-56.97 [-115.0, +1.07] (0 vs 15/120 reached) and hierarchy +20.70
[+15.33, +26.07] (30 vs 23/120 reached). The screening xlarge advantage did
not confirm as a general improvement: basic gains vanished to near-noise,
health depended on arm (flat worsened, hierarchy improved, both still far
below frozen linear-Q 516.27), defend stayed at zero kills/reached, and
absolute performance remained far below controls. There is no sweet spot
that solves the tasks; the small capacity effect is scenario/arm-dependent
and secondary to the policy/proposal problems in H1/H3. Full results and
provenance are in `docs/DOOM-RESULTS.md` and
`demos/doom/results/model-size-sweep/validation/`.

## 8. Diagnosis-r1 result (implemented and held-out validated)

The diagnosis-r1 protocol (Section 6 adapter candidates) tested the
short-term skill dominance directly via Doom-side `:combine` weights (no
engine changes/default changes): flat arm, `medium` baseline vs `noskill`
(skill weight 0 in both deliberative/fast mixtures) vs `habit-major` (fast
EFE/habitual/arbiter mixture in both phases, skill weight 0). Screening
(seeds 1-3 x24; 648 episodes): `noskill` basic -3.90 (46/72 reached; +200.58
over medium), defend 5.792 (63/72; +6.78), health 376.28 (18/72; +24.00);
`habit-major` basic -37.25 (41; +167.24), defend 6.403 (62; +7.39), health
313.11 (6; -39.17); medium was `-204.49/-0.986/352.28` with 0 defend
reached. Held-out validation (seeds 4-5 x60; 1,080 episodes): `noskill`
basic -0.875 (77/120; +191.30 [168.55, 214.05] vs medium -192.175), defend
7.267 (116/120; +8.25 [8.02, 8.48] vs -0.983), health 403.70 (31/120;
+60.60 [19.07, 102.13] vs 343.10); `habit-major` basic 14.325 (81/120;
+206.50 [180.60, 232.40]), defend 6.217 (105/120; +7.20 [5.85, 8.55]),
health 328.33 (14/120; -14.77 [-75.73, 46.20]). Progress diagnostics moved
from `plateaued` (medium all scenarios) to `improving` on all three for
`noskill` (and basic/defend for `habit-major`, with peaked-declining health);
defend fire-on fraction rose from 0.008 to 0.742/0.713 with TM accuracy
unchanged. This confirms H1's skill-lock component as a major fixable
bottleneck; `noskill` held-out defend exceeds frozen linear-Q 5.873 while
basic/health still trail the strongest frozen controls, so next steps are
Event/outcome EFE preferences (H1 second part), structured observation
features (H2), and skill confidence smoothing/generic exploration (H3),
subject to joint review before any default/adoption change.
