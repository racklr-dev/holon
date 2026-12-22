# Calibrated Metastable Partition Evidence

## Intent

Issue #7 replaces the modularity-derived pseudo-Bayesian score with a directed generative transition model whose likelihood, complexity penalty, Bayes factor, and posterior have explicit units and normalization. It also prevents one isolated microstate from resetting an otherwise valid partition.

## Goals

- Score partitions with a directed block model and an explicit likelihood approximation in nats.
- Compute selected-versus-flat Bayes factors from log-evidence differences.
- Normalize model posteriors over the actual valid candidate set encountered by deterministic greedy search, including the flat model.
- Keep Newman modularity and dwell/flux diagnostics separate from Bayesian quantities.
- Allow isolated singleton basins when `min-basin-size > 1`, without invalidating non-singleton basins.
- Remain deterministic, EDN-safe, and compatible with consolidation hysteresis and snapshots.

## Non-goals

- No full degree-corrected stochastic-block-model inference, spectral estimation, MCMC, or new dependency.
- No conversion of dwell ratio, boundary flux, or modularity into probabilities.
- No claim that BIC is exact integrated evidence; names and documentation identify the approximation.

## Approaches considered

1. **Directed beta-Bernoulli adjacency block model with BIC (selected after falsifying the categorical alternative).** Model each ordered node pair's edge presence by its source/target basin, integrate each block probability with a beta prior, and penalize the block parameter count with BIC. This is a directed generative graph model with tractable marginal likelihood and clear units. A source-basin categorical model was evaluated first, but its flat `K=1` likelihood is always one, so it cannot select planted structure; the user approved this correction.
2. Full degree-corrected SBM. This more closely matches the old configuration null but requires substantially more estimation and numerical validation; rejected for this PR.
3. Keep modularity as an explicitly non-Bayesian heuristic. This would remove misleading names but would not provide the requested calibrated model comparison; rejected.

The user selected the directed Dirichlet-block BIC model.

## Evidence model

For a partition with `K` basins and `N` total microstates, aggregate edge presence into a `K x K` matrix. Every ordered node pair is a Bernoulli trial. Positive transition weight marks presence; zero weight or a missing entry marks absence. Self-transitions are excluded from the discovery input's off-diagonal graph, preserving the existing interpretation while all ordered pairs remain explicit in the likelihood.

For block `(r,s)`, let `P_rs = |r| |s|` be possible ordered pairs and `x_rs` be observed edges. With beta prior parameters `alpha = beta = 1.0` (configurable positive finite values):

`log p(x_rs | partition) = logBeta(x_rs + alpha, P_rs - x_rs + beta) - logBeta(alpha, beta)`

Use the existing `augur.math/log-beta` dependency. Zero-edge blocks and empty graphs remain finite; an empty partition has zero log likelihood.

The BIC approximation subtracts `0.5 * K^2 * log(max(1, N^2))`, with one independent edge probability per ordered basin pair. The optional `:structure-penalty` remains as an explicitly named log-prior penalty with the same `0.5 * K^2 * log(1 + N^2)` form, not as an unnamed likelihood correction. Its default remains compatible with current configuration. A uniform prior is obtained by setting it to zero.

Expose pure `partition-evidence` and candidate-normalization helpers so small models can be checked independently of discovery. Evidence maps include log marginal likelihood, BIC penalty, log prior penalty, approximate log evidence, and the existing modularity value as `:modularity` only.

## Candidates and probabilities

Greedy agglomeration records every valid partition it evaluates, deduplicated by canonical membership, and includes the flat partition in the comparison set. Normalize log posteriors with a stable log-sum-exp over precisely those candidates.

For the selected partition:

- `:log-evidence-gain` is selected approximate log evidence minus flat approximate log evidence, in nats.
- `:bayes-factor` is `exp(log-evidence-gain)` with bounded exponent only to avoid floating overflow.
- `:model-posterior` is the normalized selected posterior over the actual candidate set, not a two-candidate logistic.
- `:candidate-posteriors` exposes canonical candidate keys and normalized probabilities for verification and diagnostics.

`:log-marginal-likelihood`, `:bic-penalty`, and `:log-prior-penalty` are explicit metrics. Modularity and block-null gain remain heuristic diagnostics and are never exponentiated.

## Isolated states and validity

An isolated state has no positive off-diagonal transition. Include it as a singleton basin in every candidate rather than rejecting the candidate when `min-basin-size > 1`. The minimum size applies to non-isolated clusters. Empty/zero-edge input retains the current flat/no-partition behavior, so this exception cannot create structure from no evidence.

Remove both global fallback conditions that reject all partitions merely because isolated states exist. Dwell/flux acceptance still applies after evidence selection and does not feed the posterior.

## Verification

- Hand-computed Dirichlet-multinomial likelihood and BIC values for tiny partitions, including zero rows and zero edges.
- Planted two- and three-basin graphs rank above merged and over-split alternatives with the documented prior.
- Posteriors sum to one over exactly the deduplicated greedy candidates plus flat; Bayes factors equal exponentiated log-evidence differences.
- Deterministic ties, singleton basins, isolated states with `min-basin-size > 1`, empty candidate sets, and invalid prior inputs.
- Existing consolidation, hysteresis, registry transfer, and snapshot tests.
- `jolt test` passes.

## Builder check

The implementation must not include isolated states in the active-cluster merge process, merge them away during scoring, or drop them from the returned partition. Candidate posterior normalization must not silently include every theoretically possible partition or only selected-versus-flat. No open design questions remain.
