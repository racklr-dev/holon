# HTM Action-SDR F1 Scoring Implementation Plan

> **Superseded scoring rule.** F1 divides by the goal set, which pools every state seen under a goal, so it shrinks correct matches as experience grows. The implementation uses `|predicted∩goal| / (|predicted| + k)`, with `k` the number of currently active columns.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Score HTM action SDR predictions with F1 so one-cell matches cannot tie larger correct matches.

**Architecture:** Replace only the precision-only overlap ratio in `action-score` with an F1 ratio. Preserve all runtime wiring and existing APIs.

**Tech Stack:** Jolt/Clojure on Chez Scheme and clojure.test.

**Spec:** `docs/superpowers/specs/2026-12-22-htm-overlap-f1-design.md`

## Global Constraints

- Use Jolt >= 0.8.35, no new dependencies, and no domain-specific rules.
- Empty predictions or goal sets score zero; complete matches score one.

## Review Focus

- Empty predictions and goal sets: the task tests finite zero scores.
- One-cell versus multi-cell matches: the task proves the smaller hit scores lower.
- Over-broad predictions: the task proves precision penalties remain.
- Determinism and compatibility: the task runs the complete temporal-memory and engine suites.

---

### Task 1: Replace precision-only overlap with F1

**Files:**
- Modify: `src/holon/columns/temporal_memory.clj`
- Test: `test/holon/columns/temporal_memory_test.clj`

**Interfaces:**
- Consumes: existing `action-score` predicted and apical goal cell sets.
- Produces: `2|intersection| / (|predicted| + |goal|)` with empty-denominator fallback zero.

- [ ] **Step 1: Add failing overlap tests**

Add `action-sdrs-use-f1-overlap`: construct TM state where one candidate has one matching goal cell and another has multiple matches. Assert the multi-cell match scores higher, complete matches score one, empty inputs score zero, and over-broad predictions score below precise matches.

- [ ] **Step 2: Verify the test fails on current behavior**

Run the new test var with `jolt -A:test -e`.
Expected: one-cell and multi-cell matches tie under the precision-only ratio.

- [ ] **Step 3: Implement the F1 ratio**

Change only `action-score` in `temporal_memory.clj` to `2*overlap/(predicted+goal)` with a zero-denominator guard. Update the public docstring to describe F1.

- [ ] **Step 4: Run focused and full verification**

Run `holon.columns.temporal-memory-test`, then `jolt test`.
Expected: zero failures and zero errors.

- [ ] **Step 5: Commit**

```bash
git add src/holon/columns/temporal_memory.clj test/holon/columns/temporal_memory_test.clj
git commit -m "fix: score HTM action predictions with F1"
```
