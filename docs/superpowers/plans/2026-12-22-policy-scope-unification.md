# Auxiliary Policy and Scope Unification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give every enabled auxiliary module one closed perception/action/learning loop through the canonical EFE-plus-habit posterior while preserving the existing default path.

**Architecture:** Add pure lifecycle adapters around existing auxiliary APIs, with optional state initialization, normalized decision proposals, signed post-outcome learning, and deterministic reset/snapshot behavior. Scope alarms enter inference shock channels; there is no second action-selection path.

**Tech Stack:** Jolt/Clojure on Chez Scheme, existing `credit`, `curiosity`, `skill`, `arbiter`, `attention`, `inference-policy`, scope runtime, and clojure.test.

**Spec:** `docs/superpowers/specs/2026-12-22-policy-scope-unification-design.md`

## Global Constraints

- Use Jolt >= 0.8.35 and no JVM libraries or Java-only behavior.
- Keep all engine behavior domain generic and all auxiliary modules opt-in.
- Preserve exactly one EFE evaluation and one policy fusion call per decision.
- Do not clamp signed reward or add a second selected-action path.
- Preserve deterministic snapshot/restore and the prequential commit ordering from PR #11.
- Disabled auxiliary config adds no meaningful per-tick work.

## Review Focus

- Negative reward remains signed through scope and learning: Task 1.
- Optional proposals normalize and fuse once: Task 2.
- Scope alarms affect shock/control precision: Task 3.
- Enabled modules update once from realized outcomes: Task 4 integration.
- Deferred, terminal, and restored continuations remain coherent: Task 4 integration and full suite.

---

### Task 1: Compose Signed Credit and Curiosity into Online Learning

**Files:**
- Create: `src/holon/agent/auxiliary.clj`
- Modify: `src/holon/sensorimotor/runtime.clj`
- Test: `test/holon/sensorimotor/runtime_test.clj`
- Test: `test/holon/agent/auxiliary_test.clj`

**Interfaces:**
- Consumes: `credit/compose`, curiosity observation/bonus functions, realized environment outcome, drive reduction, and `habitual/learn`.
- Produces: `auxiliary/compose-credit` returning updated credit/curiosity state and one bounded signed learning scalar.

- [ ] **Step 1: Add failing signed-credit tests**

Cover negative environment reward, bounded curiosity, critical-drive suppression, and use of the composed scalar by online habitual learning. Include a scope observation test proving negative reward is not clamped.

- [ ] **Step 2: Run tests to verify current behavior fails**

Run the new auxiliary and focused runtime tests.
Expected: negative reward is clamped in scope or the composed scalar never reaches online learning.

- [ ] **Step 3: Implement pure credit composition and runtime wiring**

Implement `auxiliary/compose-credit [state signals]` using existing credit and curiosity APIs. Call it once after the environment result and pass its scalar to `habitual/learn` without changing the pre-outcome decision ordering.

- [ ] **Step 4: Run focused tests to verify they pass**

Run the same auxiliary and focused runtime tests.
Expected: signed bounded credit reaches the habitual update and scope preserves negative values.

- [ ] **Step 5: Commit**

```bash
git add src/holon/agent/auxiliary.clj src/holon/sensorimotor/runtime.clj test/holon/agent/auxiliary_test.clj test/holon/sensorimotor/runtime_test.clj
git commit -m "feat: compose signed credit and curiosity online"
```

### Task 2: Normalize Optional Arbiter and Skill Proposals

**Files:**
- Modify: `src/holon/agent/auxiliary.clj`
- Modify: `src/holon/sensorimotor/runtime.clj`
- Modify: `src/holon/agent/inference_policy.clj`
- Test: `test/holon/agent/auxiliary_test.clj`
- Test: `test/holon/sensorimotor/runtime_test.clj`

**Interfaces:**
- Consumes: Optional arbiter/skill state, joint SDR features, `habitual/arbiter-proposal`, `skill/predict`, and `inference-policy` normalization.
- Produces: Normalized proposals passed once through `decision/decide`, plus one post-outcome arbiter/skill update per action.

- [ ] **Step 1: Add failing proposal lifecycle tests**

Assert optional states initialize, custom prior variance survives, one fusion call consumes normalized arbiter/skill proposals, and realized signed reward updates each learner once.

- [ ] **Step 2: Run tests to verify current wiring fails**

Run the new focused tests.
Expected: auxiliary states are absent, unfused, or not updated after the realized outcome.

- [ ] **Step 3: Implement optional proposal and outcome adapters**

Build normalized arbiter and skill proposals before `decision/decide`, then observe the composed signed reward exactly once after execution. Preserve the existing arbiter selection-state history and short-term skill terminal flush behavior.

- [ ] **Step 4: Run focused tests to verify they pass**

Run the same focused tests.
Expected: optional proposals affect only the canonical posterior and each learner updates once.

- [ ] **Step 5: Commit**

```bash
git add src/holon/agent/auxiliary.clj src/holon/sensorimotor/runtime.clj src/holon/agent/inference_policy.clj test/holon/agent/auxiliary_test.clj test/holon/sensorimotor/runtime_test.clj
git commit -m "feat: fuse auxiliary proposals through one posterior"
```

### Task 3: Complete Attention and Scope Alarm Channels

**Files:**
- Modify: `src/holon/agent/auxiliary.clj`
- Modify: `src/holon/sensorimotor/runtime.clj`
- Modify: `src/holon/scope/runtime.clj`
- Modify: `src/holon/agent/hierarchical_inference.clj`
- Test: `test/holon/agent/auxiliary_test.clj`
- Test: `test/holon/sensorimotor/runtime_test.clj`

**Interfaces:**
- Consumes: Optional ECAN attention, inference precision/surprise, composed signed reward, and scope surprise/CUSUM state.
- Produces: One attention cycle and scope shock/residual signals consumed by hierarchical control precision.

- [ ] **Step 1: Add failing attention and scope alarm tests**

Verify one attention cycle per enabled step, focus participates in precision gating, scope alarms become inference pending shock/residual signals, and disabled config performs no auxiliary cycle.

- [ ] **Step 2: Run tests to verify current channels are absent**

Run the focused tests.
Expected: attention is not stepped or scope alarms do not affect inference control.

- [ ] **Step 3: Implement optional attention and scope shock adapters**

Run ECAN attention with inference precision/surprise and signed reward. Expose scope alarm values and forward them through the existing pending shock/residual path used by hierarchical control precision, preserving prequential ordering.

- [ ] **Step 4: Run focused tests to verify they pass**

Run the same focused tests.
Expected: enabled attention and scope alarms close their documented channels and disabled modules remain inert.

- [ ] **Step 5: Commit**

```bash
git add src/holon/agent/auxiliary.clj src/holon/sensorimotor/runtime.clj src/holon/scope/runtime.clj src/holon/agent/hierarchical_inference.clj test/holon/agent/auxiliary_test.clj test/holon/sensorimotor/runtime_test.clj
git commit -m "feat: close attention and scope alarm channels"
```

### Task 4: Verify the Enabled Stack End to End

**Files:**
- Modify: `src/holon/sensorimotor/runtime.clj`
- Test: `test/holon/sensorimotor/runtime_test.clj`

**Interfaces:**
- Consumes: Tasks 1–3 adapters and the prequential runtime contract.
- Produces: One enabled-stack integration scenario proving fused action, signed learning, terminal cleanup, and deterministic restoration.

- [ ] **Step 1: Add the enabled-stack integration test**

Enable credit, curiosity, arbiter, skill, attention, and scope alarms together. Exercise perception, one fusion call, action, signed learning, terminal flush, and snapshot/restore continuation. Include deferred grounding in the same scenario.

- [ ] **Step 2: Run the integration test to identify any disconnected channel**

Run the new integration test.
Expected: FAIL if any enabled subsystem is uninitialized, duplicated, unsigned, or lost on restore.

- [ ] **Step 3: Repair only demonstrated integration breaks**

Make the smallest changes needed for all enabled modules to cooperate without altering their individual math or adding another controller.

- [ ] **Step 4: Run integration and full-suite verification**

Run the integration test and `jolt test`.
Expected: integration passes and the full suite reports zero failures and zero errors.

- [ ] **Step 5: Commit**

```bash
git add src/holon/sensorimotor/runtime.clj test/holon/sensorimotor/runtime_test.clj
git commit -m "test: verify the enabled policy stack end to end"
```
