# Agent layers: seek/avoid acceptance and persistence

Generic engine modules under `src/holon/agent/` (opt-in; core defaults unchanged):
`features`, `value`, `policy`, `credit`, `goals`, `modulators`, `curves`,
`preference`, `attention`, `env`, `loop` and `state` (EDN/ModelStore agent
persistence). Ports and licenses are recorded in `THIRD_PARTY_NOTICES.md`.

## Pre-registered seek/avoid acceptance (T1-T8)

Deterministic in-process toys (`test/holon/agent/toys.clj`), fixed seeds and
thresholds from `agent_layers_impl_plan.md`:

| Task | Check | Measured (2026-12-18) | Result |
|---|---|---|---|
| T1 contextual seek/avoid, delayed 3 steps | best > 0.9, worst < 0.1 per context | best 0.9985 / 0.9991 / 0.9990; worst 0.00094 / 0.00045 / 0.00064 | pass |
| T2 delayed credit T-maze | lambda > 0 solves, lambda = 0 fails | traced P(start=A) 0.9976; lambda 0 = 0.5 | pass |
| T3 goal switch | behavior follows need spec | health spec P(health)=0.9992; ammo spec P(ammo)=0.9996 | pass |
| T4 contingency flip | relearn within window | before 0.9967 for old best; after 0.9957 for new best | pass |
| T5 intrinsic uncertainty only | explores then stops | final uncertainty 0.0, P(reduce)=0.9239, last reward 0.0 | pass |
| T6 attention ablation | corrected env: on >= 0.9 and on >= off (no-regression) | on 1.0000 vs off 1.0000 (corrected harness; 1200 steps, seed 3) | pass; no benefit established (T6b below establishes necessity; attention stays opt-in) |
| T7 teacher feedback only | learns seek/avoid | P(best)=0.9986, P(worst)=0.0014 | pass |
| T8 cue-dependent context | accuracy above chance via TM memory | accuracy 1.0 over 30 probes | pass |

Attention benefit on T6 is NOT established: the original `t6-env` rewarded
actions against a newly drawn future context (misaligned harness; visible-
context oracle got only 10/24 +1). The corrected env rewards the acted
(visible) context then advances the seed-23 context stream; default/R1/R2 all
score off 1.0000 / on 1.0000 (1200 steps, seed 3). T6b below establishes
attention necessity (on 1.0000 vs off 0.3333); attention remains opt-in (off
by default). Modulators are wired into the loop through `:modulators` options
and state updates; the default unmodulated path is unchanged.

## T6b pre-registration: attention necessity (before running)

Status: pre-registered before implementing/running T6b; no tuning. Rationale:
corrected T6 is solved with or without attention, so it cannot establish an
attention benefit; T6b makes the context signal indistinguishable without a
focus budget.

- Task `t6b-env`: three contexts `0,1,2` and three actions; reward is
  `reward-for(ctx, a)` against the visible/acted context (`+1` best
  `a = mod(ctx,3)`, `-1` worst `a = mod(ctx+1,3)`, `0` otherwise), then draw
  the next context from RNG seed 23 and return the new observation (same
  reward-first ordering and context stream as corrected T6). Initial reset
  observation is context 0 at step 0.
- Observations: context item `:ctx<ctx>` with code `[ctx]`, salience 1.0,
  novelty 1.0; plus three distractor items `:d0 :d1 :d2` with codes `[0] [1]
  [2]` (overlapping the context codes), salience 0.1, novelty 1.0, present
  every step. Without attention, the union of item codes is always `[0 1 2]`
  and identical for all contexts, so context is not identifiable; with a
  focus budget of 1, the higher-salience context item is selected.
- Agents: same loop parameters as T6: one `:act` group with 3 actions,
  n-inputs 64, seed 3; policy `{:eta 0.1 :lambda 0.0 :gamma 0.95 :tau 1.0}`,
  critic `{:gamma 0.0 :alpha 0.02}`, credit `{:scale-rate 0.05 :scale-floor
  1.0}`; attention on = `{:budget 1 :fund 100.0 :bottom-up-rate 0.5
  :wage-rate 0.2 :rent-rate 0.01 :lti-floor 0.0}`, attention off = nil;
  1200 training steps; greedy score over contexts 0..2 on policy feature
  `[ctx]` (same scoring rule as T6).
- Mechanisms: default (none), R1 `{:advantage-baseline {:window 101}}`,
  R2 `{:reward-centering {:clip 3.0}}`; report attention on and off scores
  for all three.
- Criterion for attention acceptance: attention-on score >= 0.9 absolute AND
  attention-on >= attention-off (no-regression), not strict on > off. Report
  every arm regardless. Until T6b lands, attention acceptance remains open.

## Persistence

`holon.agent.state/agent-state` serializes every agent field to EDN-safe data
(typed primitive arrays, policy weights and sparse traces, critic weights,
attention items/links/associations, modulators, needs, values, pending
observation and RNG state), and `load-agent` restores it over a host-supplied
Env. `save-agent!`/`load-agent!` store the same state as an `:agent-state`
part in a `holon.store/ModelStore`. A mid-episode save rounded through EDN text
and a fresh environment state continues bit-exactly: actions, rewards, focus,
features and full agent state match step for step (including a pending teacher
feedback signal).

## Verification

Full engine suite: 272 tests / 19,109 assertions green (includes the agent
tests above and the new state test). Bench suite green.

## Known limitation: constant negative reward with a zero-initialized critic

Generic actor-critic loops with a zero-initialized critic under a constant
negative reward (e.g. the Doom basic raw living cost) produce negative TD
deltas for every sampled action early in training: uniform anti-reinforcement
and policy collapse (fire-on probability falls from 0.5 to ~0-0.12 within
3-20 steps before any reward event; 939/954 composed rewards negative in the
Doom basic episode-0 diagnostic). This is an engine/credit-assignment
limitation, not a Doom-specific bug; no engine default was changed.

The bounded reward-robustness round (`docs/REWARD-ROBUSTNESS.md`, 2026-12-18)
tested two opt-in mechanisms first: R1 advantage-baseline
(`:advantage-baseline {:window 101}`, median of last 101 TD errors subtracted
from the policy update only) and R2 robust reward centering
(`:reward-centering {:clip 3.0}`, clipped warm-start EMA location). Both fail
the pre-registered adoption gates and remain opt-in only:

- R1 (current-history median, superseded pre-fix diagnostic): Doom basic
  raw+shaping -170.77 / 26/60 reach / 41.97 steps / 88.16% fire-on; health
  491.13/32; defend 2.10/43; rejected on gate 1 only.
- R1 (previous-history median, corrected baseline; the baseline excludes the
  current delta, warm start advantage 0): Doom basic raw+shaping -199.08 /
  22/60 reach / 48.98 steps / 54.19% fire-on (gate 1 fails: mean < -72.63
  and reached < 27); health 398.87/19 fails gate 2 (mean < 469.73 and
  reached < 29), defend 2.48/42 passes; corrected T6 gives on 1.000 / off
  1.000 and toys T1-T8 all pass (the earlier "T6 fail" was a future-context
  harness bug; gate 3 passes). Rejected (gates 1 and 2 fail).
- R2: Doom basic raw+shaping -127.48 / 27/60 reach / 40.60 steps / 29.29%
  fire-on (gate 1 fails on mean); health 391.27/15 fails gate 2 (mean -93.46
  and reached -17 vs 484.73/32), defend 2.73/49 passes; corrected T6 gives
  on 1.000 / off 1.000 and toys T1-T8 all pass. Rejected.
- R2 objective caveat: centering zeroes constant task reward after warm start
  (`[4 4 4 4 -96 4 4] -> [0 0 0 0 -20 0.03 0.03]`, `[-4 -4 -4 103 -4 -4] ->
  [0 0 0 20 -0.028 -0.028]`), shifting the objective by
  `-c*sum_t gamma^t`; it is diagnostic-only and not a general fix.
- No engine default changed; official Doom artifacts are unchanged;
  diagnostic artifacts are under
  `demos/doom/results/diagnostic-reward-robustness/`. R3 (optional
  PopArt-lite return normalization) was not run in this bounded round; if
  pursued, its exact form must be pre-registered before running.

Candidate follow-up: spike-robust return/reward normalization or baseline
bootstrapping in `holon.agent.credit`/`value`, target = Doom basic with
raw+shaping matching shaped-only without regressing T1-T8, health_gathering
or defend_the_center. Engine tests: 287 tests / 19,243 assertions green
including pathology, sparse-event, previous-history median, option-off
bit-identity, T6 oracle/correction, R2 constant-reward erasure and state
round-trip tests; demo unit 35/264 and demo+sidecar 42/292 green.

### T6b results (after pre-registration)

Default/R1/R2 all score attention-off 0.3333 and attention-on 1.0000 on T6b
(1200 steps, seed 3), satisfying the pre-registered criterion (on >= 0.9 AND
on >= off). Attention benefit is established on T6b (attention necessity) but
not on corrected T6; attention remains opt-in (off by default). Engine suite
is now 289 tests / 19,275 assertions green including T6b, loop per-decision
diagnostics and R1 previous-history tests.
