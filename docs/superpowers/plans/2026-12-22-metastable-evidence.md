# Calibrated Metastable Evidence Implementation Plan

**Status: superseded after validation failure. Do not implement.** Published directed ICL and alternative models did not pass generic validation without tuning. The experimental implementation was reverted and the working baseline retained.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace modularity-derived pseudo-Bayesian partition scores with directed Dirichlet-block BIC evidence and normalized candidate posteriors while preserving isolated valid basins.

**Architecture:** Add pure evidence and log-sum-exp helpers to `metastable-discovery`, then record every valid greedy candidate and compute selected metrics from that set. Keep modularity diagnostic and isolated states outside active merging but inside every scored partition.

**Tech Stack:** Jolt/Clojure on Chez Scheme, existing `augur.math/log-gamma`, canonical EDN utilities, and clojure.test.

**Spec:** `docs/superpowers/specs/2026-12-22-metastable-evidence-design.md`

## Global Constraints

- Use Jolt >= 0.8.35 and no new dependencies or JVM-only behavior.
- BIC values and log-evidence gains are in nats; BIC is documented as an approximation.
- Posteriors normalize over exactly the deduplicated valid greedy candidates plus flat.
- Modularity, dwell, and flux never enter Bayesian probabilities.
- Isolated singleton basins are allowed when `min-basin-size > 1`; zero-edge input still returns flat/no-partition.

## Review Focus

- Zero-row and zero-edge likelihoods: Task 1 proves finite zero values rather than NaNs.
- Empty and tied candidate sets: Task 1 proves deterministic normalization and tie handling.
- Isolated states with a larger minimum basin size: Task 2 proves existing non-isolated basins survive.
- Selected-versus-flat comparisons: Task 2 proves Bayes factors are exponentiated nats, not modularity exponentials.
- Consolidation/snapshot compatibility: Task 2 runs the complete metastable and full engine suites.

---

### Task 1: Implement Directed Dirichlet-Block Evidence

**Files:**
- Modify: `src/holon/agent/metastable_discovery.clj`
- Modify: `test/holon/agent/metastable_test.clj`

**Interfaces:**
- Produces: `partition-evidence [counts clusters opts] -> {:log-marginal-likelihood double :bic-penalty double :log-prior-penalty double :log-evidence double}`.
- Produces: `compare-partition-candidates [counts candidates opts] -> vector of evidence maps augmented with :clusters and :log-posterior`.

- [ ] **Step 1: Write failing hand-computed evidence tests**

Add `partition-evidence-matches-hand-computed-dirichlet-bic`: two singleton basins with one directed edge in each direction have fitted planted-partition log likelihood `-4` at `alpha=beta=1`; with four ordered pairs, BIC is `2*ln(4)` and the log prior penalty is zero when `:structure-penalty` is zero. Assert exact approximate log evidence. Add zero-row/zero-edge, invalid-prior, empty-candidate, deterministic-tie, and posterior-normalization cases; the planted posterior fixture has strong internal edges and absent cross-basin edges.

- [ ] **Step 2: Run tests to verify the evidence APIs are absent**

Run the new test vars with `jolt -A:test -e`.
Expected: missing `partition-evidence` or `compare-partition-candidates`.

- [ ] **Step 3: Implement the pure evidence model**

Aggregate weighted transition counts by source/target basin. Compute fitted degree-corrected planted-partition likelihood `n_in*log(n_in/P_in)-P_in + n_out*log(n_out/P_out)-P_out`, subtract `2*log(max(1,M))` for the two-rate BIC where `M` is total transition mass, and expose `:structure-penalty` as an explicit log-prior penalty. Validate positive finite alpha/beta and deterministic cluster inputs. Normalize candidates with a max-shifted log-sum-exp, returning an empty vector unchanged and equal log posteriors for exact ties.

- [ ] **Step 4: Run the metastable tests**

Run `holon.agent.metastable-test`.
Expected: hand-computed values and all existing tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/holon/agent/metastable_discovery.clj test/holon/agent/metastable_test.clj
git commit -m "feat: add directed metastable evidence model"
```

### Task 2: Normalize Greedy Candidates and Preserve Isolated Basins

**Files:**
- Modify: `src/holon/agent/metastable_discovery.clj`
- Modify: `test/holon/agent/metastable_test.clj`

**Interfaces:**
- Consumes: Task 1 evidence and candidate-normalization functions.
- Produces: selected metrics `:log-evidence-gain`, `:bayes-factor`, `:model-posterior`, and `:candidate-posteriors`, plus explicit likelihood/BIC/prior metrics.

- [ ] **Step 1: Write failing discovery and isolated-state tests**

Add `discovered-posteriors-normalize-over-actual-candidates`: assert the candidate map sums to one, contains the flat candidate, and satisfies `bayes-factor = exp(log-evidence-gain)` within tolerance. Assert planted structure beats merged and over-split alternatives under the documented prior. Add `isolated-singleton-does-not-reset-valid-basins`: two strong two-state basins plus an isolated state still partition with `min-basin-size=2`, and the isolated state remains a singleton. Retain the zero-edge flat expectation.

- [ ] **Step 2: Run tests to verify current pseudo-posteriors and global reset**

Run the new vars.
Expected: two-candidate logistic posteriors or flat fallback when an isolated state is present.

- [ ] **Step 3: Integrate evidence into greedy discovery**

Record and deduplicate every valid encountered partition, include isolated singleton clusters in each score, and include flat in final comparison. Select by approximate log evidence with deterministic ties. Compute Bayes factors from selected-minus-flat log evidence and posteriors from Task 1 normalization. Keep modularity and block-null gain as separate diagnostics. Remove both isolated-state global fallback conditions without changing zero-edge behavior.

- [ ] **Step 4: Run metastable and full-suite verification**

Run `holon.agent.metastable-test` and `jolt test`.
Expected: all metastable lifecycle tests and the full engine suite pass.

- [ ] **Step 5: Commit**

```bash
git add src/holon/agent/metastable_discovery.clj test/holon/agent/metastable_test.clj
git commit -m "feat: calibrate metastable partition posteriors"
```
