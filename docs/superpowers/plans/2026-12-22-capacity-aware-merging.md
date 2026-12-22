# Capacity-Aware Latent-State Merging Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Merge a deterministic low-utility latent state before allocation can fail, preserving every state-indexed model and continuing runtime decisions.

**Architecture:** Add `grounding/ensure-state-with-capacity` around the existing atomic merge primitive, then thread its complete model map through runtime grounding updates. Merge after decision and before realized-transition commit, never through the metastable basin registry.

**Tech Stack:** Jolt/Clojure on Chez Scheme, existing grounding, action/emission/coupling models, hierarchical inference, and clojure.test.

**Spec:** `docs/superpowers/specs/2026-12-22-capacity-aware-merging-design.md`

## Global Constraints

- Use Jolt >= 0.8.35 and no JVM libraries or Java-only behavior.
- Keep merge selection domain generic and deterministic.
- Use `grounding/merge-and-recycle`; do not create a parallel merge implementation.
- Preserve prequential inference and deterministic snapshot/restore.
- Never silently drop a valid merge or erase unvisited evidence through global decay.

## Review Focus

- Allocation beyond capacity: Task 1 asserts no exception and deterministic slot reuse.
- Complete model-map preservation: Task 1 checks action, emission, coupling, alias, and cache state.
- Runtime integration: Task 2 proves region, belief, and inference consume the merged map.
- Combinatorial growth: Task 3 proves bounded decision-making and snapshot parity.
- Invalid/no-survivor cases: Task 1 retains the descriptive capacity error without corruption.

---

### Task 1: Implement Atomic Merge-and-Allocate

**Files:**
- Modify: `src/holon/agent/grounding.clj`
- Test: `test/holon/agent/grounding_test.clj`

**Interfaces:**
- Consumes: Existing registry/action/emission/coupling/alias state and `merge-and-recycle`.
- Produces: `grounding/ensure-state-with-capacity [current id]` returning the complete model map and allocated index.

- [ ] **Step 1: Add failing merge/allocate and repeated-cycle tests**

Cover available capacity, forced merging, deterministic survivor/retired selection, twenty merge/reallocate cycles, evidence preservation, cache invalidation, and no-survivor errors.

- [ ] **Step 2: Run tests to verify the API and behavior are absent**

Run the new grounding tests.
Expected: missing API or allocation-capacity exception.

- [ ] **Step 3: Implement deterministic merge selection and allocation**

Use embedding similarity when present, otherwise learned transition connectivity and evidence/recency with external-ID tie-breaking. Call `merge-and-recycle` once before allocating the requested ID. Preserve all model values and return the allocated index.

- [ ] **Step 4: Run grounding tests to verify they pass**

Run the new grounding tests.
Expected: bounded repeated allocation with consistent complete model maps and deterministic tie-breaking.

- [ ] **Step 5: Commit**

```bash
git add src/holon/agent/grounding.clj test/holon/agent/grounding_test.clj
git commit -m "feat: merge latent states before capacity exhaustion"
```

### Task 2: Integrate Merged Models into Runtime Grounding

**Files:**
- Modify: `src/holon/agent/grounding.clj`
- Modify: `src/holon/sensorimotor/runtime.clj`
- Test: `test/holon/sensorimotor/runtime_test.clj`

**Interfaces:**
- Consumes: Task 1's complete model map from `ensure-state-with-capacity`.
- Produces: `grounding-update-state` returning that map with the registry, used by region, belief, and inference state.

- [ ] **Step 1: Add failing runtime model-propagation tests**

Force a merge and assert the returned region and belief action models, inference emission/coupling state, and registry agree. Include terminal and deferred paths.

- [ ] **Step 2: Run tests to verify merged values do not propagate**

Run the new runtime tests.
Expected: merged registry exists but model values are stale or inconsistent.

- [ ] **Step 3: Thread the complete map through runtime updates**

Pass current model state into `grounding-update-state`, use its action model for region/belief, and update inference emission/coupling/alias state before the next observation step. Preserve the post-decision commit ordering.

- [ ] **Step 4: Run runtime tests to verify they pass**

Run the new runtime tests.
Expected: all model owners reference consistent merged state on ordinary, deferred, and terminal paths.

- [ ] **Step 5: Commit**

```bash
git add src/holon/agent/grounding.clj src/holon/sensorimotor/runtime.clj test/holon/sensorimotor/runtime_test.clj
git commit -m "feat: propagate merged state through runtime"
```

### Task 3: Prove Cohesive Capacity-Limited Operation

**Files:**
- Test: `test/holon/sensorimotor/runtime_test.clj`
- Test: `test/holon/agent/grounding_test.clj`

**Interfaces:**
- Consumes: Tasks 1–2 merge API and runtime integration.
- Produces: A combinatorial canary with bounded state growth, continued decisions, and deterministic snapshot continuation.

- [ ] **Step 1: Add the capacity-limited integration canary**

Drive more distinct observations than the configured active-state capacity, including deferred and terminal transitions. Assert continued action selection, live-slot consistency, and snapshot/restore parity.

- [ ] **Step 2: Run the canary to identify integration failures**

Run the new canary.
Expected: FAIL on capacity, stale state, or restore divergence.

- [ ] **Step 3: Repair only demonstrated integration defects**

Make the smallest corrections needed for the merge path to cooperate with decision, learning, and consolidation.

- [ ] **Step 4: Run canary and full-suite verification**

Run the canary and `jolt test`.
Expected: the canary passes and the full suite reports zero failures and zero errors.

- [ ] **Step 5: Commit**

```bash
git add test/holon/sensorimotor/runtime_test.clj test/holon/agent/grounding_test.clj
git commit -m "test: verify capacity-limited runtime integration"
```
