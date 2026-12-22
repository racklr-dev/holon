# Unified Auxiliary Policy and Scope Integration

## Intent

Close the optional auxiliary-module loops through one canonical EFE-plus-habit policy fusion step. Every enabled module has explicit initialization, decision, learning, snapshot, and episode-reset behavior; disabled modules retain the current low-overhead default path.

Issue: #4.

## Goals and non-goals

- Preserve exactly one policy fusion call per decision.
- Compose signed environment reward, drive reduction, and curiosity through `credit/compose` for online habitual learning.
- Normalize and fuse optional arbiter and short-term skill proposals through `inference-policy`.
- Give optional ECAN attention a complete observe/focus/learn/reset lifecycle.
- Forward scope surprise/CUSUM alarms into hierarchical shock and precision channels instead of ignoring them.
- Keep the default EFE-plus-habit path deterministic and free of auxiliary-module work.
- Do not add domain-specific behavior, a second controller, or a separate policy implementation.

## Approaches considered

1. **Lifecycle adapters in the canonical runtime (selected).** Add small pure adapters around existing `credit`, `curiosity`, `skill`, `arbiter`, `attention`, and `inference-policy` APIs. This preserves the current stage machinery and keeps each module testable without duplicating its internals.
2. Move auxiliary modules into `inference-policy` wholesale. That would mix stage timing and persistence with policy math and make perception/outcome ordering harder to verify.
3. Keep the legacy agent loop as a second controller and forward its selected action. This would preserve two policy implementations and is rejected.

## Design

### Optional state and default behavior

Initialize auxiliary state only when its config block is present. Existing runtimes without those blocks keep their current states, action selection, and hot-loop cost. Snapshot/restore includes all auxiliary values and excludes host resources as before.

### Decision fusion

Build optional normalized arbiter and skill proposals before calling `decision/decide`. The decision path continues through the existing log-linear posterior, with one EFE evaluation and one fusion call. Selection output records the contributing proposals and their weights.

### Signed credit and curiosity

After the environment result, update curiosity using realized observation/action evidence. Compose its bounded bonus with signed environment reward and drive reduction through `credit/compose`, then pass the resulting scalar to online `habitual/learn`. No reward clamping is introduced. Curiosity remains subordinate to critical drive through the existing gate.

### Arbiter and skill learning

The arbiter uses joint SDR features for its proposal and observes the composed signed reward after action execution. The short-term skill table uses configured cue extraction and signal functions, observes realized outcomes once, and exposes normalized predictions through the existing `skill-term-proposal`. Custom prior variance survives normalization.

### Attention and scope alarms

When enabled, ECAN attention runs one cycle with inference precision/surprise and composed reward; its focus participates in the existing precision-gating path. Scope observation preserves signed reward. Exposed scope surprise/CUSUM alarms are converted into the inference pending shock/residual signals used by control precision, rather than becoming a second action source.

### Episode lifecycle and integration

Terminal steps flush short-term skill state, clear episode-transient attention, and preserve learned parameters as intended by each module. Snapshot/restore continues all streams deterministically. The stack test enables the auxiliary modules together and verifies perception→fusion→action→signed credit→learning→snapshot behavior, not only individual proposal values.

## Verification

- Default runtime behavior and disabled-module overhead remain unchanged.
- One fusion call per decision; no alternate selected-action path exists.
- Signed negative reward affects habitual/arbiter learning and is not clamped by scope.
- Arbiter, skill, curiosity, and attention each update once from realized outcomes and affect only their documented channels.
- Scope alarms change inference shock/control precision.
- End-to-end integration with all optional modules enabled works across ordinary, deferred, terminal, and restored continuations.
- `jolt test` passes.

## Builder check

The main risk is timing: selecting an arbiter action updates its state, while observing its reward must target the same updated candidate history. Tests will inspect both proposal and post-outcome state. No open design questions remain.
