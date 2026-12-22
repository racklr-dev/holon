# Transition Novelty and Observation-Reactive EFE Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add transition-parameter information gain and default observation-reactive policy trees to the existing EFE planner.

**Architecture:** Cache transition Dirichlet novelty beside existing outcome rows, condition continuation beliefs through a focused reactive-math namespace, and use bounded expectimax in `efe/rollout`. Preserve open-loop rollout as an explicit option and existing primary-path result fields.

**Tech Stack:** Jolt/Clojure on Chez Scheme, existing Dirichlet action models, prepared EFE caches, and clojure.test.

**Spec:** `docs/superpowers/specs/2026-12-22-reactive-efe-design.md`

## Global Constraints

- Use Jolt >= 0.8.35 and no JVM libraries or Java-only behavior.
- Reactive planning is opt-in with `:reactive? true` until issue #24 is fixed; open-loop is the default.
- Exact one-step risk/ambiguity identities and deterministic outputs remain unchanged.
- Default `:observation-beam-width` is 32; retained probabilities are renormalized and retained mass is reported.
- No sampled beliefs, new dependencies, or unbounded observation-enumeration contract.

## Review Focus

- Flat and joint-factored zero-probability observations: Task 2 proves they are excluded without producing NaNs.
- Observation products larger than the beam: Task 2 proves deterministic pruning, mass reporting, and renormalization.
- Different observations requiring different continuation actions: Task 3 proves branch-local policies rather than averaged actions.
- Cold-start and deterministic transition rows: Task 1 proves finite positive exploration pressure and decreasing novelty with evidence.
- Runtime callers silently remaining open-loop: Task 4 proves default runtime decisions expose reactive policy traces.

---

### Task 1: Add Transition Novelty to Prepared and Predictive EFE

**Files:**
- Modify: `src/holon/region/belief_action_model.clj`
- Modify: `src/holon/agent/efe_math.clj`
- Modify: `src/holon/agent/efe.clj`
- Modify: `src/holon/agent/hierarchy_option_planning.clj`
- Test: `test/holon/agent/efe_test.clj`
- Test: `test/holon/agent/hierarchy_planner_test.clj`

**Interfaces:**
- Produces: `belief/transition-row-alphas [model action state] -> vector of positive doubles`.
- Produces: `efe-math/transition-dirichlet-row-novelty [model action state] -> double`.
- Produces: prepared `:transition-novelty` rows and step terms `:outcome-novelty`, `:transition-novelty`, and aggregate `:parameter-novelty`.
- Consumes: existing `dirichlet-novelty-value`, prepared-cache row updates, and sparse option rows.

- [ ] **Step 1: Write failing transition-novelty tests**

Add `transition-dirichlet-novelty-matches-brute-force`, comparing two-category rows against numerical Beta-posterior entropy integration within `1e-4`. Add `transition-novelty-drives-cold-start-learning-and-decays`, asserting an untried transition row wins under equal payoff, then has lower novelty after repeated evidence. Assert finite values for zero-evidence and deterministic rows and that `:parameter-novelty` equals outcome plus transition novelty.

- [ ] **Step 2: Run the tests to verify the new API and terms are absent**

Run the three test vars with `jolt -A:test -e`.
Expected: missing `transition-row-alphas` / `transition-dirichlet-row-novelty` or missing trace fields.

- [ ] **Step 3: Implement row novelty and prepared-cache propagation**

Add the alpha accessor and novelty function using the existing digamma path. Cache `[action][source-state]` transition novelty in `efe/prepare-model` and refresh it in `update-common-row`. Add default `:transition-novelty-weight 1.0`; weight outcome and transition novelty independently in `step-total` while preserving latent `:efe`. Add explicit raw terms and the aggregate to flat, factored, and sparse predictive results and trace projections. Add transition novelty to sparse option rows using their dense source-state transition counts, and forward the new weight through hierarchy option planning configuration.

- [ ] **Step 4: Run EFE and hierarchy-planner tests**

Run both namespaces with `jolt -A:test -e "(require '[clojure.test :as t] ...) (t/run-tests ...)"`.
Expected: all tests pass with transition novelty visible in dense and option traces.

- [ ] **Step 5: Commit**

```bash
git add src/holon/region/belief_action_model.clj src/holon/agent/efe_math.clj src/holon/agent/efe.clj src/holon/agent/hierarchy_option_planning.clj test/holon/agent/efe_test.clj test/holon/agent/hierarchy_planner_test.clj
git commit -m "feat: value transition-parameter information gain"
```

### Task 2: Implement Exact Observation Conditioning

**Files:**
- Create: `src/holon/agent/efe_reactive.clj`
- Create: `test/holon/agent/efe_reactive_test.clj`
- Modify: `test/holon/test_runner.clj` only if the runner enumerates namespaces explicitly.

**Interfaces:**
- Produces: `efe-reactive/observation-branches [prep action b-next opts] -> {:branches [{:observation value :probability double :state-belief vector}] :mass double}`.
- Consumes: prepared flat `:outcome-likelihoods` or factored `:modality-outcome-likelihoods`, plus `:observation-beam-width`.

- [ ] **Step 1: Write failing flat, factored, and degenerate-branch tests**

For `b-next [0.5 0.5]` and state outcome rows `[[0.9 0.1] [0.2 0.8]]`, assert observation 0 has probability `0.55` and posterior `[9/11 2/11]`; observation 1 has probability `0.45` and posterior `[1/9 8/9]`. Add a two-modality joint-outcome case with exact product likelihoods, zero-probability exclusion, a deterministic row with one branch, and a limit-two case whose retained probabilities sum to one and whose `:mass` is below one.

- [ ] **Step 2: Run the tests to verify the namespace is absent**

Run `jolt -A:test -e "(require 'holon.agent.efe-reactive-test)"`.
Expected: namespace-not-found.

- [ ] **Step 3: Implement observation enumeration and Bayes conditioning**

For each flat outcome or joint-factored outcome map, compute per-next-state likelihoods, numerator `b-next * likelihood`, branch probability, and normalized posterior. Drop zero-mass branches. Sort by descending probability with deterministic printed-observation ties, retain `:observation-beam-width` (default 32), renormalize retained probabilities, and return original retained mass.

- [ ] **Step 4: Run reactive-math and existing EFE tests**

Run both namespaces.
Expected: exact posteriors and branch probabilities pass without changing existing EFE behavior.

- [ ] **Step 5: Commit**

```bash
git add src/holon/agent/efe_reactive.clj test/holon/agent/efe_reactive_test.clj test/holon/test_runner.clj
git commit -m "feat: condition EFE beliefs on predicted observations"
```

### Task 3: Add Default Reactive Expectimax Rollout

**Files:**
- Modify: `src/holon/agent/efe.clj`
- Modify: `test/holon/agent/efe_test.clj`

**Interfaces:**
- Consumes: `efe-reactive/observation-branches` and the existing prepared model, continuation actions, gamma/duration discounts, and beam options.
- Produces: default `:reactive-efe-rollout` results with recursive `:policy` branches; existing `:continuation` and `:trace` remain the maximum-probability primary path.

- [ ] **Step 1: Write failing reactive-policy tests**

Add `efe-reactive-policy-selects-different-continuations-after-different-observations`: a root action reaches a two-state posterior whose observations favor different states and whose best continuation differs by state. Assert branch actions differ, branch posteriors are exact, and root value is observation-probability weighted. Add deterministic repeat equality, retained-mass/policy-trace assertions, bounded evaluation counts, and `:reactive? false` compatibility with the existing open-loop method and result shape.

- [ ] **Step 2: Run the tests to verify rollout is still open-loop**

Run the new test vars.
Expected: missing reactive policy branches and identical continuation behavior after different observations.

- [ ] **Step 3: Implement bounded expectimax in `efe.clj`**

At each continuation node, evaluate legal action steps, retain the deterministic `:beam-width` best immediate candidates, condition each on `observation-branches`, and recursively choose each branch's continuation. Combine immediate cost and discounted probability-weighted continuation value using existing gamma/duration rules. Preserve maximum-probability primary traces, attach recursive policy branches and retained mass, and keep the current open-loop path behind `:reactive? false`.

- [ ] **Step 4: Run the complete EFE and reactive-math tests**

Run all three EFE-related namespaces.
Expected: reactive and open-loop modes pass, with deterministic values and bounded work.

- [ ] **Step 5: Commit**

```bash
git add src/holon/agent/efe.clj test/holon/agent/efe_test.clj
git commit -m "feat: plan observation-reactive EFE policies"
```

### Task 4: Verify Runtime Integration and Hierarchical Benchmarks

**Files:**
- Modify: `test/holon/sensorimotor/runtime_test.clj`
- Modify: `docs/superpowers/specs/2026-12-22-reactive-efe-design.md` only to record demonstrated implementation deviations.

**Interfaces:**
- Consumes: default reactive `efe/select-action` used by runtime standard decision and the explicit novelty traces from Task 1.
- Produces: an end-to-end regression proving the runtime actually uses the new planner.

- [ ] **Step 1: Write the failing runtime canary**

Add `runtime-default-decision-uses-reactive-policy` using `integration-opts`: after one real runtime step, assert `:reactive-efe-rollout`, a nonempty candidate `:policy`, and finite outcome/transition novelty terms. Exercise snapshot/restore continuation for deterministic parity.

- [ ] **Step 2: Run the canary before wiring fixes**

Run the new runtime test var.
Expected: failure if standard decision is open-loop or reactive policy data is lost.

- [ ] **Step 3: Repair only demonstrated integration defects**

Make the smallest runtime or trace-projection corrections needed; do not add another decision path.

- [ ] **Step 4: Run canary, full suite, and hierarchical benchmarks**

Run `jolt test` and `jolt bench-test`.
Expected: zero failures/errors in both suites and successful deterministic hierarchical-inference benchmarks.

- [ ] **Step 5: Commit**

```bash
git add test/holon/sensorimotor/runtime_test.clj docs/superpowers/specs/2026-12-22-reactive-efe-design.md
git commit -m "test: verify reactive EFE runtime integration"
```
