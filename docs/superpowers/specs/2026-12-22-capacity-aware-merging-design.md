# Capacity-Aware Latent-State Merging

## Intent

Prevent allocation-capacity crashes by merging a deterministic low-utility latent state into a compatible survivor before allocating a new state. Preserve action, emission, coupling, registry, alias, and prepared-cache consistency through one value-level transaction.

Issue: #5.

## Goals and non-goals

- Never throw an allocation-capacity exception during ordinary runtime growth.
- Preserve evidence by folding it into survivors and recycling retired slots deterministically.
- Keep primitive state merges separate from basin/partition transfers.
- Make merge selection generic, deterministic, and independent of domain ontology.
- Preserve prequential inference and deterministic snapshot/restore.
- Do not introduce unbounded aliases, global evidence decay, or an alternative merge implementation.

## Approaches considered

1. **Capacity-aware transaction around `merge-and-recycle` (selected).** Add `grounding/ensure-state-with-capacity` to select a merge only when allocation is otherwise impossible. Runtime passes all model-indexed state through the existing atomic merge, then allocates the requested ID in the freed slot.
2. Increase capacities dynamically. This postpones combinatorial growth without learning a bounded representation and is rejected.
3. Archive or drop the oldest state. This avoids the exception but destroys useful evidence and is rejected.

## Design

### Merge API

`grounding/ensure-state-with-capacity [current id]` accepts and returns the existing model map with `:registry`, optional `:action-model`, `:emission`, `:inference-model`, and `:state-discovery`.

When capacity exists, it delegates to `ensure-state`. Otherwise it selects a retired/survivor pair using deterministic, data-local criteria:

- Prefer a compatible survivor with learned embedding similarity when embeddings exist.
- Otherwise use learned transition connectivity and state evidence/recency.
- Retire the state with the lowest planning utility, breaking ties by external ID for reproducibility.
- Call `merge-and-recycle` exactly once, then ensure the requested ID in the recycled slot.

If no valid merge exists, allocation throws the existing descriptive capacity error rather than corrupting a model. Valid merges must not be silently skipped.

### Runtime integration

`grounding-update-state` carries the current model map through allocation and returns the merged map alongside the registry. Region and belief models use the returned action model. The inference state receives the returned emission, coupling, and alias state before its next observation step. Primitive state merges never read the metastable basin registry.

The merge happens after the current decision and before the realized transition commit, preserving the prequential ordering from PR #11.

### Verification

- Repeated allocation beyond capacity never throws an allocation-capacity error.
- Twenty or more merge/reallocate cycles preserve merged evidence and every live-slot reference.
- Prepared caches and inactive slots cannot address stale evidence.
- A combinatorial observation canary continues decision-making with bounded state growth.
- Level-0 state merges and basin merges remain separate.
- Snapshot/restore and terminal/deferred continuations are deterministic.
- `jolt test` passes.

## Builder check

The main risk is dropping a model value during merge/allocate. Tests will assert the complete model map after every cycle, not just registry shape. No open design questions remain.
