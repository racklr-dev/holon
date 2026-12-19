# Unified sensorimotor architecture contract

Status: design guardrail for `holon-d50` (sensory layer), `holon-bwo`
(action-conditioned TM/HTM safety), `holon-hmf` (lattice/scope/unified/region
glue), `holon-tu2` (action-conditioned beliefs + recursive EFE), `holon-rfn`
(unified integration), and `holon-xlq` (contract + synthetic vertical slice).
Default-off: no existing engine defaults change. Doom tuning/evaluation is
deferred; `tuning-r1` remains a pre-fix baseline only and Doom mapping/wiring
stays under `demos/doom` in `holon-rfn`.

## 1. One shared representation

All layers consume the same descriptors and validated SDR pipeline rather
than layer-local feature maps or re-encodings.

- **Feature/block descriptor** (`holon.sensorimotor/feature-space-descriptor`):
  ordered disjoint blocks with `:id :kind (:bits|:scalar) :width :modality
  :offset`, total width `:n`, canonical `:block-order`, `:modalities` and
  `:modality-masks` bitsets over block positions. `observation-feature-descriptor`
  and `features-space->descriptor` convert canonical sensory observations and
  `holon.agent.features/make-space` spaces into the same descriptor shape.
  `holon.sensory/observation->feature-blocks` feeds `features/make-space`;
  `observation->features` validates/offsets SDR/scalar blocks with
  `features/encode-bits` / `encode-scalar` / `union`.
- **Action-space descriptor** (`holon.sensorimotor/action-space`): ordered
  action groups `{:id :actions :offset}` with total width `:n`; deterministic
  efference-copy SDR via `encode-action-sdr` (one active bit per group at
  `offset + action`) and `decode-action-sdr`. Policy, Q actor, arbiter,
  habitual actor and TM action conditioning must use these indices/bits, not
  ad-hoc action one-hots.
- **SDR pipe** (`holon.sdr`): sorted, deduplicated, bounds-validated
  long-arrays everywhere (sensory blocks, SP active columns, TM active/winner/
  context, region/codespace observations, belief/EFE features, RL traces).
- **Observation schema v1** (`holon.sensorimotor/encode-observation`,
  `validate-observation`): wraps a canonical `holon.sensory` observation
  (blocks/SDRs/scalars/events/metadata/modality masks) plus
  `:previous-action` efference copy (`{:actions :sdr :width}`),
  `:needs`/`:drives` finite scalar maps and `:attention` focus map.
- **State schema v1** (`holon.sensorimotor/validate-state`): whole-loop
  snapshot keys `:schema-version :step :observation :htm :regions :beliefs
  :decision :habitual :attention :credit :telemetry`. Each key is owned by
  exactly one stage below; stage substructures are documented where they land.

## 2. Closed-loop step path and state ownership

The canonical stage order is `holon.sensorimotor/closed-loop-stages`:

1. **Perceive** — adapter/sensory layer (`holon.sensory`): raw modality input ->
   canonical observation blocks/scalars/events/metadata/modality masks. Each
   adapter owns its state (`open`/`reset`/`close`), no hidden atoms in the
   loop path.
2. **Fuse** — `holon.sensory/make-pipeline` + `fuse-context` +
   `holon.sensorimotor/encode-observation`: sensor observations fused with
   previous-action efference copy, need/drive scalars, attention mask/focus
   and shared descriptors. One fused observation per step.
3. **Retinotopic SP** — spatial pooler over the shared feature blocks
   (active columns/minicolumn SDR, homeostatic/boost state) owns SP state; no
   duplicate sensory re-encoding.
4. **Action-conditioned TM** — `(sensory_t, previous_action_t) ->
   sensory_{t+1}` via action-conditioned basal context/pair memory; owns TM
   cells/segments/synapses, active/winner/context/predicted SDRs, surprise.
   Efference copy from stage 2 feeds the next step's prediction context.
5. **Region/codespace observation update** — mutually-exclusive/perceptual
   observation mask (observed vs inactive siblings, no zero-fill of
   unobserved regions) updates region discovery/codespace/state; owns region
   identities, codespace mapping, observation masks and split counters.
6. **Action-conditioned belief update** — per-region transition/outcome
   likelihoods `P(s',o|s,a)` with exponential forgetting and CUSUM/discounting
   of shock flags; owns stationary counts/beliefs and diagnostics.
7. **Decision** — recursive EFE rollout (2-5 steps, preference/goals +
   info-gain + risk/cost) plus habitual actor/Q/arbiter proposal, combined/
   arbitrated into one shared action-space action. Every candidate is a real
   scored option; no inert/always-empty candidate maps. Owns decision head,
   rollout traces, arbiter state.
8. **Act** — environment step using the selected action-space action; returns
   next raw observation + env reward + terminal flag.
9. **Learn** — one composed learning reward/drive-delta/terminal-loss update
   through normalized RL updates (value/Q/policy scaled by `max(1,|phi|)`),
   clipped importance traces, belief/region updates, credit/attention
   (magnitude/salience sign split; policy/value carry sign) and modulators.
10. **Efference copy** — store previous action efference copy into the next
    step's TM context and reset episode-transient attention/belief/rollout
    state at episode boundaries.

Every stage consumes the documented output of the previous stage and produces
the documented input to the next. Deterministic checkpoint/snapshot/restore
must cover the whole loop including adapter instances, SP/TM/region/belief/
decision state, RNG, efference copy and attention/credit.

## 3. Integration invariants and tests

Per-layer unit tests are necessary but not sufficient; the synthetic
non-Doom vertical slice must prove:

- full perceive -> adapter blocks -> fuse -> SP -> action-conditioned TM ->
  region/codespace observation -> belief update -> EFE/habitual decision ->
  one action -> env step -> learn -> checkpoint/replay;
- recording tests show every enabled stage is invoked and changes state
  (no inert stubs, always-empty candidate lists or hidden atoms in the active
  path);
- action-shifted inputs reduce TM bursts when action conditioning is enabled
  (efference copy actually affects predictions);
- EFE scores respond to drives/preferences, outcomes and info-gain, and
  candidate selection changes with them;
- attention pays magnitude/salience for both threats/opportunities while
  preference/policy/Q carries valence sign (k1z);
- normalized RL updates stay bounded on dense SDRs and clipped importance
  traces stay bounded on long episodes (yw9);
- region/belief updates only observed/mutually-exclusive states (no sibling
  zero-fill), belief forgetting/CUSUM shock discounting work, decision heads
  update;
- telemetry/diagnostics derive from the same state snapshot rather than
  parallel counters.

Current progress: `holon-d50` implements stages 1-2 (pluggable sensory
adapters, canonical observations, pipeline/context fusion, shared descriptors/
feature integration, validated displacement hints). `holon-xlq` has landed the
shared descriptor/schema interfaces and contract tests
(`holon.sensorimotor-test`). `holon-bwo` adds the stage-4 action-conditioned
TM/efference-copy slice: sequence memory (`compute-action` / `compute-action`
opts `:action-sdr` with `:action-input-size`) and pair memory
(`compute-pair-action`) condition basal context on action bits appended at
`:sensory-basal-input-size`, with action bits preferentially connected for new
segments; `:prev-action-input` is part of TM state/checkpoint. It also lands
TM safety defaults (nonzero predicted-segment decrement, bounded synapses per
segment, per-cell LRU segment cap/recycling via connections recency), the
grow-one out-of-range candidate bounds fix, and gentle SP homeostatic/grow
defaults. The executable synthetic non-Doom vertical slice now runs an
integrated perceive -> sensory pipeline/fuse -> shared feature-space
descriptor/columns -> action-conditioned TM (`compute-action` with shared
action-space efference-copy SDRs) -> TM checkpoint/restore/replay test
(`holon.sensorimotor-test/xlq-action-conditioned-tm-slice-perceive-fuse-tm-checkpoint`).
The remaining stages (retinotopic SP activation, region/codespace/belief,
recursive EFE/habitual arbitration, full-loop credit/attention/telemetry and
whole-loop snapshot/restore) continue in `holon-xlq` as `holon-hmf` and
`holon-tu2` land and before `holon-rfn` Doom wiring/evaluation. Contract
fields or stage APIs that conflict with implementations must be updated in
this document and the relevant beads before building disconnected pieces.
