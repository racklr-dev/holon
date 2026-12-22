# Strictly Prequential Runtime Commits

## Intent

Make every inference and policy score use only evidence available before the current transition, then commit the realized transition exactly once. This removes the current-transition self-prior leak while preserving terminal learning, deferred grounding, deterministic replay, and quiet consolidation.

Issue: #8.

## Goals and non-goals

- Evaluate hierarchical observation likelihood and EFE against the pre-update action model.
- Commit ordinary, deferred, and terminal transitions to permanent models exactly once.
- Score working-context experts against realized outcomes before permanent updates.
- Preserve snapshot/restore determinism and existing public runtime contracts.
- Do not redesign the policy, state-discovery, or region representation in this PR.

## Approaches considered

1. **Reorder runtime ownership (selected).** Run hierarchical inference and decision before committing the current transition. Commit after the environment outcome is known. This directly enforces prequential semantics and keeps one model history.
2. Evaluate inference against a cloned pre-commit model while committing early. This is less invasive but duplicates model state and leaves two ownership paths that can diverge.
3. Recompute inference after commit and subtract the current transition. That couples inference to every update rule and risks incorrect count removal, so it is rejected.

## Design

Use this stage order:

1. Resolve previous grounding and the pre-update region/action model.
2. Retrieve working context and evaluate hierarchical inference.
3. Select and execute the action.
4. Resolve the realized outcome and score prequential experts.
5. Commit the transition to grounding, region belief, inference history, and episodic storage as appropriate.
6. Run habitual learning, efference copy, hierarchy post-step, and quiet consolidation.

The ordinary path commits a transition only after the environment step. The deferred path retains its pending transition until the next observation identifies the destination, then applies the same single-commit rule. The terminal path commits immediately after the terminal environment result and does not require another step.

Region, grounding, inference, and episodic writes retain distinct owners. Prepared caches are invalidated by model changes, not rebuilt for inference with the current transition already present.

## Verification

Add regression tests for:

- Current transition counts are unchanged during `attach-inference` and present exactly once on the next tick.
- Ordinary and deferred paths produce equivalent prequential behavior.
- Terminal/death transitions update action and outcome counts exactly once and remain available to consolidation.
- No transition is duplicated across region, belief, or grounding owners.
- Snapshot/restore remains bit-exact across the commit boundary.
- `jolt test` passes.

## Builder check

The main implementation risk is changing which model value flows into decision without losing the current grounded state. Tests must assert both the model version used by inference and the committed version returned by the step. No open design questions remain.
