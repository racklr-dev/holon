# Unified HTM Active-Inference Remediation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Holon one learned HTM-informed active-inference agent that preserves evidence across rooms, assigns credit beyond the primitive rollout horizon, and demonstrates emergent behavior before further Doom tuning.

**Architecture:** SP columns and interoceptive channels anchor coarse latent states; TM predictions remain priors/prediction-error signals, while stable TM context is used only for evidence-gated alias splitting. Exact tree-BP, recursive EFE, semi-Markov options, and a sampled EFE-plus-habit posterior form the canonical controller. Per-visit evidence caps preserve unvisited rooms, and all state-indexed models merge/recycle slots atomically.

**Tech Stack:** Jolt/Clojure on Chez Scheme, existing `holon.columns`, `holon.agent.inference`, `holon.agent.efe`, `holon.region.belief`, `clojure.test`, and ViZDoom only after offline capability gates pass.

**Spec:** `docs/SENSORIMOTOR-ARCHITECTURE.md`, `docs/HIERARCHICAL-INFERENCE-MODE.md`, and Karl Friston, *The free-energy principle: a unified brain theory?* (2010), especially Boxes 1–2 and the attention/value sections.

## Global Constraints

- Use Jolt `>= 0.8.35`; do not introduce JVM libraries or Java-only behavior.
- Keep engine code domain-generic under `src/holon`; Doom-specific mappings and preferences remain under `demos/doom`.
- The canonical controller is EFE plus a distilled habitual prior. Do not reintroduce TD bootstrapping, arbiter/skill voting, or habitual epsilon exploration to solve delayed reward.
- TM predicted cells are prior/prediction-error signals, never fresh emission evidence. Do not cluster states directly on raw active/winner cells.
- Unvisited states and parent rows retain evidence. Non-stationarity is handled by targeted CUSUM/shock discounting, not global wall-clock decay.
- All random action selection uses persistent RNG state and remains deterministic under snapshot/restore.
- Every state-slot merge/recycle updates the action model, emission model, coupling counts, registry, and prepared caches as one value-level transaction.
- Preserve accepted benchmark artifacts. New experiments require separate output directories and a pre-registered protocol.
- Already-fixed behavior is regression-only: factored semi-Markov outcomes, inactive Level-0 slot masking, external-ID slot preservation, baseline-excess free energy, empirical-only goal diffusion, active-option hazards, and inferred-`q_l` option planning.

## Review Focus

- A room unvisited for 200 ticks must retain its emission and coupling evidence, while a state visited only twice must remain uncertain (Task 2).
- Predicted cells and winner-cell trajectory codes must not inflate likelihood evidence or cause uncontrolled state birth (Task 3).
- A reward 12 primitive steps away must influence the first action when primitive EFE horizon is 3, without TD (Task 6).
- An expected-but-absent bit must change both attention and the Level-0 posterior, not only telemetry (Task 4).
- Repeated merge/reallocate cycles beyond capacity must leave every model and cache referencing the same live slot (Task 8).
- Learning-enabled and frozen inference must differ for a mechanistic reason on a planted non-stationary canary; equal scores must be explained before new sweeps (Task 1).

---

### Task 1: Establish a trustworthy baseline and learning canary

**Files:**
- Modify: `deps.edn`
- Modify: `test/holon/test_runner.clj`
- Create: `test/holon/slow_test_runner.clj`
- Modify: `bench/src/holon/bench/hierarchical_inference.clj`
- Test: `test/holon/agent/hierarchical_inference_test.clj`
- Test: `test/holon/agent/inference_learning_test.clj`
- Test: `test/holon/agent/inference_perception_test.clj`
- Test: `test/holon/agent/inference_control_test.clj`

**Interfaces:**
- Consumes: existing `jolt test`, `jolt test-all`, and offline hierarchical-inference runner.
- Produces: `jolt test` for the fast engine suite, `jolt test-slow` for GLA/slow tests, and a learning-canary artifact containing per-seed model/action deltas rather than only equal aggregate scores.

- [ ] **Step 1: Run the current suites and record the failure baseline**

Run: `jolt test`, `jolt bench-test`, and the focused regression namespaces with `jolt -A:test -e`.
Expected: all runnable results recorded. Do not treat a timeout as a pass or rewrite a failing assertion to match current behavior.

- [ ] **Step 2: Add the fast/slow runner split and frozen-learning canary assertions**

Move slow GLA namespaces into `slow_test_runner`. Keep `jolt test-all` responsible for fast + slow + bench. Add a planted changed-context canary that asserts learning changes `log-G`, emission counts, and subsequent action/outcome predictions relative to `:learn? false`.

- [ ] **Step 3: Verify the new canary and runner boundaries**

Run: `jolt test`, `jolt test-slow`, and `jolt bench-test`.
Expected: fast suite completes without GLA timeouts; slow and bench suites pass. If the canary ties, capture `q_0`, `log-G`, emissions, selected actions, and update counters to locate the disconnected path before proceeding.

- [ ] **Step 4: Run fixed-bug regression tests**

Run the tests covering inactive slot masking, external-ID remapping, baseline-excess free energy, empirical transition diffusion, active-option hazards, factored outcomes, and inferred-belief option rollout.
Expected: all pass with no reimplementation of those fixes.

- [ ] **Step 5: Commit**

```bash
git add deps.edn test/holon/test_runner.clj test/holon/slow_test_runner.clj bench/src/holon/bench/hierarchical_inference.clj
 git commit -m "test: split slow suite and add learning canary"
```

### Task 2: Replace responsibility-scaled decay with per-visit ESS caps

**Files:**
- Modify: `src/holon/agent/emission.clj`
- Modify: `src/holon/agent/inference_model.clj`
- Modify: `src/holon/agent/hierarchical_inference_config.clj`
- Test: `test/holon/agent/emission_test.clj`
- Test: `test/holon/agent/inference_learning_test.clj`

**Interfaces:**
- Consumes: responsibilities `q_s`, pairwise joints `q_{p,c}`, and targeted shock signals.
- Produces: emission option `:max-effective-count` (default `50.0`) and coupling-row option `:max-effective-count` (default `100.0`). Updates accumulate on visited rows only and rescale only when the relevant ESS cap is exceeded.

- [ ] **Step 1: Write failing evidence-preservation tests**

Cover: constant `q=1` versus `q=0.1` yielding different ESS; two visits yielding ESS near 2; Room B unchanged after 200 Room-A ticks; row cap rescaling; and targeted shock discounting. Assert that untouched states/rows are not scanned or modified.

- [ ] **Step 2: Run the tests to verify current decay fails them**

Run: `jolt -A:test -e` for emission and inference-learning tests.
Expected: failures demonstrating fuzzy-mass confidence inflation and unvisited-room decay risks.

- [ ] **Step 3: Implement cumulative-responsibility updates with caps**

For emissions, accumulate `n_s += q_s` and touched bit counts, then scale that state's `n` and counts by `cap/n` only when `n > cap`. For each coupling parent row, accumulate `N_{p,c} += w*q_{p,c}` and rescale that row only when its total exceeds its cap. Preserve targeted CUSUM/shock discounts and sparse update behavior.

- [ ] **Step 4: Run the focused tests and multi-room canary**

Run: emission/inference tests plus the Task-1 canary.
Expected: all pass; Room-B evidence is retained; low-responsibility states remain uncertain; updates remain proportional to touched rows.

- [ ] **Step 5: Commit**

```bash
git add src/holon/agent/emission.clj src/holon/agent/inference_model.clj src/holon/agent/hierarchical_inference_config.clj test/holon/agent/emission_test.clj test/holon/agent/inference_learning_test.clj
 git commit -m "fix: preserve visit-clock evidence with ESS caps"
```

### Task 3: Separate SP observations, TM predictions, and context-gated state splitting

**Files:**
- Modify: `src/holon/agent/hierarchical_inference_observation.clj`
- Modify: `src/holon/agent/inference_perception.clj`
- Modify: `src/holon/sensorimotor/runtime.clj`
- Modify: `src/holon/scope/runtime.clj`
- Create: `src/holon/agent/state_discovery.clj`
- Test: `test/holon/agent/hierarchical_inference_test.clj`
- Test: `test/holon/agent/state_discovery_test.clj`
- Test: `test/holon/sensorimotor/runtime_test.clj`

**Interfaces:**
- Consumes: SP active columns, TM predicted cells/columns, TM burst rate, stable winner-cell context, and interoceptive channels.
- Produces: `observation-packet` with `:emission-bits`, `:predicted-columns`, `:context-bits`, and `:burst-rate`; `state-discovery/consider-alias` returns a bounded split proposal only after persistent prediction error and a stable low-burst context cluster.

- [ ] **Step 1: Write failing representation-contract tests**

Assert that predicted cells never enter `P(o|s)`, repeated paths into one room do not allocate states by default, bursting columns do not multiply Bernoulli evidence, and persistent aliasing can produce only a bounded context split.

- [ ] **Step 2: Run the tests to verify raw-feature/TM wiring fails**

Run: hierarchical-inference, state-discovery, and runtime tests.
Expected: failure or missing contract functions.

- [ ] **Step 3: Implement the observation and alias contracts**

Prefer `:spatial-columns` for emissions and scope, with raw features only as a fallback. Route TM predictions to prior/prediction-error inputs. Keep winner-cell context out of base scope/emissions; require sustained high burst followed by a stable low-burst context cluster before proposing a split.

- [ ] **Step 4: Run representation and deterministic replay tests**

Run: state-discovery, hierarchical-inference, scope/runtime, snapshot/restore tests.
Expected: no double-counted predictions, no trajectory-driven state explosion, deterministic bounded alias splitting.

- [ ] **Step 5: Commit**

```bash
git add src/holon/agent/hierarchical_inference_observation.clj src/holon/agent/inference_perception.clj src/holon/agent/state_discovery.clj src/holon/sensorimotor/runtime.clj src/holon/scope/runtime.clj test/holon/agent/hierarchical_inference_test.clj test/holon/agent/state_discovery_test.clj test/holon/sensorimotor/runtime_test.clj
 git commit -m "feat: separate SP evidence from TM context and predictions"
```

### Task 4: Make sparse expected-absence precision affect inference

**Files:**
- Modify: `src/holon/agent/emission.clj`
- Modify: `src/holon/agent/hierarchical_inference_observation.clj`
- Modify: `src/holon/agent/inference_perception.clj`
- Test: `test/holon/agent/emission_test.clj`
- Test: `test/holon/agent/hierarchical_inference_test.clj`

**Interfaces:**
- Consumes: observed active bits, sparse touched bits of top-supported states, cached `Z_s`, and TM predicted-but-inactive columns.
- Produces: `emission/block-log-likelihoods` and per-block precision weights consumed by `level0-log-psi`, not only attention telemetry.

- [ ] **Step 1: Write failing false-activation and missing-expectation tests**

Train a state to expect a bit, remove it, and assert increased block surprisal and a changed posterior. Include a false active bit and a TM predicted-but-inactive column. Assert no full-width scan and no predicted-cell emission update.

- [ ] **Step 2: Run the tests to verify fixed empty-block behavior fails**

Run: emission and hierarchical-inference tests.
Expected: current fixed empty-block precision/surprise fails.

- [ ] **Step 3: Implement sparse block likelihood and precision propagation**

Use cached full-width baselines for exact total Bernoulli NLL and observed ∪ touched ∪ TM-predicted candidate sets for per-block decomposition. Feed the resulting precision into each block's Level-0 log-likelihood weight.

- [ ] **Step 4: Run attention, inference, and calibration tests**

Run: emission, hierarchical-inference, inference-perception, and snapshot tests.
Expected: both missing and false bits affect posterior inference; calculations are `O(active + touched)` plus cached-baseline reads.

- [ ] **Step 5: Commit**

```bash
git add src/holon/agent/emission.clj src/holon/agent/hierarchical_inference_observation.clj src/holon/agent/inference_perception.clj test/holon/agent/emission_test.clj test/holon/agent/hierarchical_inference_test.clj
 git commit -m "fix: propagate expected-absence precision into inference"
```

### Task 5: Complete generic reward outcomes through the factored stack

**Files:**
- Modify: `src/holon/agent/grounding.clj`
- Modify: `src/holon/region/belief_action_model.clj`
- Modify: `src/holon/agent/efe_math.clj`
- Modify: `src/holon/agent/semimarkov.clj`
- Modify: `src/holon/agent/hierarchy_option_planning.clj`
- Modify: `src/holon/agent/hierarchy_runtime.clj`
- Test: `test/holon/agent/factored_modalities_test.clj`
- Test: `test/holon/agent/unified_factored_core_test.clj`

**Interfaces:**
- Consumes: `{:need-deltas ... :events ... :reward x}` and schema-v2 modalities.
- Produces: `grounding/encode-observation-outcome`, returning every modality including a signed, configurable binned `:reward/external` categorical modality with log-preferences. Existing `encode-outcome` remains as a compatibility wrapper.

- [ ] **Step 1: Write failing signed-reward round-trip tests**

Cover negative/neutral/positive reward bins, outcome-count updates, EFE preference reversal, semi-Markov updates, hierarchy transfer/merge, and snapshot restore. Assert no flat `0` fallback and no Doom-specific keys in engine code.

- [ ] **Step 2: Run the factored tests to locate unsupported reward paths**

Run: factored-modalities and unified-factored-core tests.
Expected: missing reward modality/encoding support; existing binary/count tests remain green.

- [ ] **Step 3: Implement generic binned reward observation encoding**

Extend schema construction and consumers for categorical reward bins while preserving existing flat/v1 behavior. Reuse the already-landed factored semi-Markov and inferred-`q_l` paths rather than creating a parallel reward model.

- [ ] **Step 4: Run the complete factored and preference tests**

Run: grounding, belief, EFE, semi-Markov, hierarchy planner/runtime, and snapshot tests.
Expected: signed reward reaches both primitive and option EFE and survives all updates/transfers.

- [ ] **Step 5: Commit**

```bash
git add src/holon/agent/grounding.clj src/holon/region/belief_action_model.clj src/holon/agent/efe_math.clj src/holon/agent/semimarkov.clj src/holon/agent/hierarchy_option_planning.clj src/holon/agent/hierarchy_runtime.clj test/holon/agent/factored_modalities_test.clj test/holon/agent/unified_factored_core_test.clj
 git commit -m "feat: carry signed rewards through factored active inference"
```

### Task 6: Prove beyond-horizon credit assignment through options and goal diffusion

**Files:**
- Create: `bench/src/holon/bench/beyond_horizon.clj`
- Modify: `src/holon/agent/hierarchy_option_planning.clj`
- Modify: `src/holon/agent/inference_control.clj`
- Test: `bench/test/holon/bench/beyond_horizon_test.clj`
- Test: `test/holon/agent/hierarchy_planner_test.clj`
- Test: `test/holon/agent/hierarchical_inference_test.clj`

**Interfaces:**
- Consumes: Task-5 reward outcomes, inferred `q_l`, empirical-only transition rows, and Level-1+ semi-Markov options.
- Produces: a 12-step sparse-reward navigation canary with primitive EFE horizon 3 and option-level Bellman-max goal projection. No TD leaf/value backup is added.

- [ ] **Step 1: Write the beyond-horizon failing gate**

Define a 12-step deterministic corridor with reward only at the goal. Assert primitive horizon-3 EFE cannot propagate the reward to step 0, while the hierarchical option path selects the correct initial direction after learning.

- [ ] **Step 2: Run the gate to establish the primitive-horizon limitation**

Run: `jolt -A:bench -m holon.bench.beyond-horizon`.
Expected: flat control fails the gate; record whether hierarchy fails through `q_l`, options, or diffusion.

- [ ] **Step 3: Repair only the broken option/goal path**

Use inferred soft `q_l`, real option transitions/durations, and empirical-count Bellman-max diffusion. Do not average uniform untried rows, extend primitive horizon to hide the defect, or add TD.

- [ ] **Step 4: Run learning, frozen, and placebo controls**

Run: beyond-horizon plus hierarchy planner/control tests.
Expected: learning-enabled hierarchy passes; frozen and shuffled-transition controls fail; primitive-only behavior documents the horizon boundary.

- [ ] **Step 5: Commit**

```bash
git add bench/src/holon/bench/beyond_horizon.clj bench/test/holon/bench/beyond_horizon_test.clj src/holon/agent/hierarchy_option_planning.clj src/holon/agent/inference_control.clj test/holon/agent/hierarchy_planner_test.clj test/holon/agent/hierarchical_inference_test.clj
 git commit -m "feat: solve sparse rewards beyond primitive EFE horizon"
```

### Task 7: Sample the canonical posterior and remove dead exploration

**Files:**
- Modify: `src/holon/agent/decision.clj`
- Modify: `src/holon/agent/hierarchical_inference_config.clj`
- Modify: `src/holon/agent/habitual.clj`
- Modify: `src/holon/sensorimotor/runtime.clj`
- Test: `test/holon/agent/inference_policy_test.clj`
- Test: `test/holon/sensorimotor/runtime_test.clj`

**Interfaces:**
- Consumes: unified EFE-plus-habit posterior and persistent `:action-rng-state`.
- Produces: canonical `:selection-mode :sample`; explicit `:argmax` remains an evaluation option. Habitual epsilon is removed from the canonical runtime configuration.

- [ ] **Step 1: Write failing full-decision exploration and replay tests**

Assert action frequencies respond to posterior mass, no hidden habitual epsilon path remains, identical seeds replay identically, and snapshot/restore continues the same RNG stream.

- [ ] **Step 2: Run decision/runtime tests to verify argmax discards exploration**

Run: inference-policy and runtime tests.
Expected: the current unused-proposal-action behavior is demonstrated.

- [ ] **Step 3: Implement final-posterior sampling**

Sample once after all policy terms are combined, persist the advanced RNG state, and remove canonical habitual-epsilon plumbing. EFE information gain and Dirichlet parameter novelty remain the epistemic exploration mechanisms.

- [ ] **Step 4: Run distribution and deterministic replay tests**

Run: inference-policy, decision, runtime snapshot/restore, and benchmark tests.
Expected: sampled behavior matches posterior mass within test tolerance; replay remains bit-exact.

- [ ] **Step 5: Commit**

```bash
git add src/holon/agent/decision.clj src/holon/agent/hierarchical_inference_config.clj src/holon/agent/habitual.clj src/holon/sensorimotor/runtime.clj test/holon/agent/inference_policy_test.clj test/holon/sensorimotor/runtime_test.clj
 git commit -m "feat: sample unified policy with persistent RNG"
```

### Task 8: Atomically merge and recycle state slots

**Files:**
- Modify: `src/holon/agent/grounding.clj`
- Modify: `src/holon/agent/emission.clj`
- Modify: `src/holon/agent/inference_model.clj`
- Modify: `src/holon/agent/state_discovery.clj`
- Modify: `src/holon/sensorimotor/runtime.clj`
- Test: `test/holon/agent/grounding_test.clj`
- Test: `test/holon/agent/state_discovery_test.clj`
- Test: `test/holon/sensorimotor/runtime_test.clj`

**Interfaces:**
- Consumes: a merge proposal and all state-indexed model values.
- Produces: `grounding/merge-and-recycle`, returning `{:action-model :registry :emission :inference-model}` plus cache invalidation metadata; `ensure-state` consumes a free slot before increasing `next-index`.

- [ ] **Step 1: Write failing beyond-capacity and cross-model consistency tests**

Fill capacity, merge two states, allocate a replacement, and assert slot reuse, merged evidence, no stale external IDs, valid prepared caches, and identical results after snapshot/restore. Repeat at least 20 merge/reallocate cycles.

- [ ] **Step 2: Run the tests to verify monotonic indices still exhaust capacity**

Run: grounding, state-discovery, and runtime tests.
Expected: `ensure-state` exhausts capacity or a cross-model merge function is absent.

- [ ] **Step 3: Implement atomic merge/recycle**

Maintain a deterministic free-slot list. Merge action-model rows/columns, emission sufficient statistics, and coupling parent/child entries; invalidate prepared caches; then expose the freed slot. Return one complete value so partial updates cannot escape.

- [ ] **Step 4: Run lifecycle, replay, and beyond-capacity tests**

Run: grounding, emission, inference, state-discovery, and runtime tests.
Expected: no capacity crash, stale slot, lost evidence, or replay divergence.

- [ ] **Step 5: Commit**

```bash
git add src/holon/agent/grounding.clj src/holon/agent/emission.clj src/holon/agent/inference_model.clj src/holon/agent/state_discovery.clj src/holon/sensorimotor/runtime.clj test/holon/agent/grounding_test.clj test/holon/agent/state_discovery_test.clj test/holon/sensorimotor/runtime_test.clj
 git commit -m "feat: recycle merged latent-state slots atomically"
```

### Task 9: Remove duplicate policy/EFE paths and realign contracts

**Files:**
- Modify: `src/holon/agent/decision.clj`
- Modify: `src/holon/agent/inference_policy.clj`
- Modify: `src/holon/agent/hierarchy_runtime.clj`
- Modify: `src/holon/agent/efe_math.clj`
- Modify: `src/holon/sensorimotor/runtime.clj`
- Modify: `docs/SENSORIMOTOR-ARCHITECTURE.md`
- Modify: `docs/HIERARCHICAL-INFERENCE-MODE.md`
- Test: `test/holon/agent/inference_policy_test.clj`
- Test: `test/holon/agent/efe_test.clj`

**Interfaces:**
- Consumes: canonical `decision/decide` and one prepared predictive-row representation.
- Produces: one runtime policy path and shared flat/factored/dense/option preference resolution. Unused refinement wrappers and stale credit/skill contracts are removed.

- [ ] **Step 1: Add single-entry and predictive-equivalence tests**

Instrument policy combination to prove one call per decision. Assert equivalent flat/factored rows produce equivalent EFE terms and dynamic preference depths.

- [ ] **Step 2: Run duplication and EFE tests**

Run: inference-policy and EFE tests.
Expected: duplicate call/path or inconsistent prepared-row behavior is exposed.

- [ ] **Step 3: Consolidate policy and predictive-row code**

Keep `decision/decide` as the runtime entry point, remove or migrate `refine-decision`/duplicate policy-step callers, and share predictive-row preference/scoring code. Update architecture documents and telemetry names to the actual loop.

- [ ] **Step 4: Run policy, EFE, layout, and source-hygiene tests**

Run: inference-policy, EFE, layout, and source-hygiene tests.
Expected: all pass with no parallel canonical controller or stale documented stage ownership.

- [ ] **Step 5: Commit**

```bash
git add src/holon/agent/decision.clj src/holon/agent/inference_policy.clj src/holon/agent/hierarchy_runtime.clj src/holon/agent/efe_math.clj src/holon/sensorimotor/runtime.clj docs/SENSORIMOTOR-ARCHITECTURE.md docs/HIERARCHICAL-INFERENCE-MODE.md test/holon/agent/inference_policy_test.clj test/holon/agent/efe_test.clj
 git commit -m "refactor: unify policy and predictive-row contracts"
```

### Task 10: Execute the capability ladder before any new Doom tuning

**Files:**
- Create: `bench/src/holon/bench/capability.clj`
- Create: `bench/test/holon/bench/capability_test.clj`
- Create: `demos/doom/ACTIVE-INFERENCE-PREREGISTRATION.md`
- Modify: `demos/doom/src/doom/sensorimotor.clj`
- Modify: `docs/DOOM-RESULTS.md`

**Interfaces:**
- Consumes: all preceding task interfaces and the Task-1 learning canary.
- Produces: ordered offline gates and, only after they pass, a separate pre-registered ViZDoom evaluation using raw simulator reward and held-out seeds.

- [ ] **Step 1: Implement offline capability gates**

Cover: (1) SP-anchored aliased-state learning, (2) action-transition/outcome calibration, (3) delayed outcome preferences, (4) the 12-step horizon-3 gate, (5) expected-absence precision, and (6) repeated beyond-capacity lifecycle behavior. Require learning-enabled versus frozen and placebo contrasts.

- [ ] **Step 2: Run all offline gates before authorizing Doom**

Run: `jolt test`, `jolt test-slow`, `jolt bench-test`, and `jolt -A:bench -m holon.bench.capability`.
Expected: every gate passes for a documented mechanistic reason. Stop on the first failure; do not compensate with Doom tuning.

- [ ] **Step 3: Remove adapter-state dependence and pre-register Doom**

Use SP/HTM/context grounding instead of phase `state-fn` IDs. Pre-register structured-observation and pixel-only arms, learning/frozen/random/linear-Q controls, held-out seeds, raw reward, learning curves, and separate result directories.

- [ ] **Step 4: Run Doom only after offline approval, then verify all deliverables**

Run: the pre-registered ViZDoom protocol and the complete fast/slow/bench suites.
Expected: reproducible artifacts and honest comparisons. Report capability limitations without changing gates post hoc.

- [ ] **Step 5: Commit**

```bash
git add bench/src/holon/bench/capability.clj bench/test/holon/bench/capability_test.clj demos/doom/ACTIVE-INFERENCE-PREREGISTRATION.md demos/doom/src/doom/sensorimotor.clj docs/DOOM-RESULTS.md
 git commit -m "test: validate emergent active inference before Doom"
```
