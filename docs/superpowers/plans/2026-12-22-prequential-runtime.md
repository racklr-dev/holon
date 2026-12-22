# Prequential Runtime Commits Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ensure inference consumes only pre-transition evidence and every ordinary, deferred, or terminal transition commits exactly once after its outcome is known.

**Architecture:** Reorder runtime ownership so hierarchical inference and decision use the pre-update action model, then commit realized outcomes before learning and consolidation. Use one commit contract for ordinary, deferred, and terminal paths without cloning or retrospectively adjusting model counts.

**Tech Stack:** Jolt/Clojure on Chez Scheme, existing sensorimotor runtime, region belief models, hierarchical inference, and clojure.test.

**Spec:** `docs/superpowers/specs/2026-12-22-prequential-runtime-design.md`

## Global Constraints

- Use Jolt >= 0.8.35 and no JVM libraries or Java-only behavior.
- Keep changes domain generic under `src/holon`; do not add Doom-specific rules.
- Preserve public runtime value contracts and deterministic snapshot/restore.
- Commit each transition exactly once and invalidate prepared caches through existing model APIs.
- Do not redesign policy fusion, state discovery, or region representation in this PR.

## Review Focus

- Current transition withheld during `attach-inference`: Task 1 asserts pre-update counts.
- Ordinary and deferred grounding equivalence: Task 2 compares their committed outcomes.
- Terminal/death commit exactly once: Task 2 asserts final action/outcome counts and consolidation availability.
- Duplicate commits across owners: Task 2 checks region, belief, and grounding counts agree.
- Snapshot at the commit boundary: Task 2 requires bit-exact continuation.

---

### Task 1: Withhold the Current Transition from Inference

**Files:**
- Modify: `src/holon/sensorimotor/runtime.clj`
- Modify: `src/holon/agent/hierarchy_runtime.clj`
- Test: `test/holon/sensorimotor/runtime_test.clj`

**Interfaces:**
- Consumes: Existing `step`, `standard-regions`, `hierarchy-runtime/attach-inference`, and `decision/decide` values.
- Produces: A runtime step whose decision consumes the pre-update action model and whose returned region/belief models contain the realized transition once.

- [ ] **Step 1: Write the failing pre-update-model test**

Add a runtime test with an instrumented `attach-inference` that snapshots transition/outcome counts. Assert those counts exclude the action transition being evaluated, then assert the completed step includes it exactly once.

- [ ] **Step 2: Run the focused test to verify it fails**

Run: `jolt -A:test -e "(require '[clojure.test :as t] 'holon.sensorimotor.runtime-test) (t/test-vars [#'holon.sensorimotor.runtime-test/inference-uses-pre-transition-model])"`
Expected: FAIL because the current transition is committed before inference.

- [ ] **Step 3: Reorder model commit after inference and outcome resolution**

Change runtime ownership so region commit occurs after inference, action execution, and realized-outcome resolution. Preserve current grounded state selection and prepared-cache invalidation. Do not clone the model or subtract counts.

- [ ] **Step 4: Run the focused test to verify it passes**

Run the command in Step 2.
Expected: PASS with the pre-update model visible during inference and the realized transition committed once afterward.

- [ ] **Step 5: Commit**

```bash
git add src/holon/sensorimotor/runtime.clj src/holon/agent/hierarchy_runtime.clj test/holon/sensorimotor/runtime_test.clj
git commit -m "fix: evaluate inference before region commit"
```

### Task 2: Unify Deferred and Terminal Commit Behavior

**Files:**
- Modify: `src/holon/sensorimotor/runtime.clj`
- Modify: `docs/superpowers/specs/2026-12-22-prequential-runtime-design.md`
- Test: `test/holon/sensorimotor/runtime_test.clj`

**Interfaces:**
- Consumes: Task 1's pre-update inference ordering and existing deferred pending-transition representation.
- Produces: One post-outcome commit path for ordinary, deferred, and terminal transitions with deterministic snapshot continuation.

- [ ] **Step 1: Add deferred, terminal, duplicate-owner, and snapshot tests**

Cover ordinary/deferred equivalence, terminal/death action and outcome counts exactly once, agreement between region and belief models, availability to consolidation, and bit-exact snapshot/restore continuation.

- [ ] **Step 2: Run the new tests to verify current ordering fails**

Run the focused runtime test vars added in Step 1.
Expected: at least one failure demonstrating the remaining commit-path mismatch.

- [ ] **Step 3: Apply the single post-outcome commit contract**

Route ordinary, deferred, and terminal outcomes through the same commit boundary. Preserve deferred destination resolution and commit terminal outcomes immediately without waiting for another step. Update the design document only if implementation clarifies an ownership detail.

- [ ] **Step 4: Run focused and full verification**

Run the new focused tests, then `jolt test`.
Expected: all focused tests pass and the full suite reports zero failures and zero errors.

- [ ] **Step 5: Commit**

```bash
git add src/holon/sensorimotor/runtime.clj docs/superpowers/specs/2026-12-22-prequential-runtime-design.md test/holon/sensorimotor/runtime_test.clj
git commit -m "fix: unify deferred and terminal transition commits"
```
