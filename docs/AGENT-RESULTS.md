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
| T6 attention ablation | attention on scores higher (else optional) | on 0.3333 vs off 0.0 (1200 steps, seed 3) | pass; stays opt-in |
| T7 teacher feedback only | learns seek/avoid | P(best)=0.9986, P(worst)=0.0014 | pass |
| T8 cue-dependent context | accuracy above chance via TM memory | accuracy 1.0 over 30 probes | pass |

Attention is beneficial on T6 in this toy and remains an opt-in module (off by
default). Modulators are wired into the loop through `:modulators` options and
state updates; the default unmodulated path is unchanged.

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
limitation, not a Doom-specific bug; no engine code was changed for it.

Candidate follow-up (to be pre-registered separately, not implemented now):
spike-robust return/reward normalization or baseline bootstrapping in
`holon.agent.credit`/`value`. Target: Doom basic with raw+shaping matching
shaped-only without regressing T1-T8, health_gathering or defend_the_center.
