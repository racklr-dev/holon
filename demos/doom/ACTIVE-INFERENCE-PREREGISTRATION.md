# Active-inference Doom evaluation preregistration

Status: approved by the generic offline capability, episodic, consolidation, and
cross-domain gates on 2026-12-21. This evaluation is an adapter test, not an
engine-tuning protocol.

## Arms and controls

- **Structured observation:** `sensorimotor-flat` on `basic`, using classified
  entities and interoceptive scalars encoded by `doom.sensorimotor/frame-for`.
- **Pixel-only observation:** `sensorimotor-flat` on `basic_pixels`, using the
  same visual adapter without classified entity channels.
- **Frozen learning:** the committed frozen reference in
  `results/effectiveness-v5`, reported separately from the new SP/scope adapter.
- **Random and linear-Q:** committed random and linear-Q reference controls in
  `results/effectiveness-v5`, using their existing artifacts and seeds.
  No baseline artifact is edited by this evaluation.

The current and reference results remain distinguishable by result directory and
`:adapter-version`. A missing or incompatible reference is reported as such.

## Seeds and episodes

- Development smoke run: seed `1`, two episodes per arm.
- Held-out evaluation: seeds `2` and `3`, two episodes per arm.
- No seed or scenario is selected after inspecting reward.
- Each runtime persists across its two episodes. Raw simulator reward is
  recorded per episode and as a learning curve; shaped reward is diagnostic only.

This is a four-episode-per-arm smoke protocol with two held-out seeds. It is not
powered to establish Doom competence. A larger confirmatory run requires a new
preregistration.

## Output and comparisons

Write independent directories:

- `results/active-inference-r1/structured/`
- `results/active-inference-r1/pixel-only/`

Each directory contains per-seed shards, aggregate raw-reward summaries, and a
learning-curve table. The report includes random, linear-Q, and frozen reference
values where compatible, and states every missing control or limitation. There
are separate output paths for the structured and pixel-only arms.

Example shard commands (run from `demos/doom`):

```sh
jolt -M:learning shard --arm sensorimotor-flat --scenario basic --seed 1 --episodes 2 \
  --out results/active-inference-r1/structured/shards/sensorimotor-flat-basic-seed1.edn
jolt -M:learning shard --arm sensorimotor-flat --scenario basic --seed 2 --episodes 2 \
  --out results/active-inference-r1/structured/shards/sensorimotor-flat-basic-seed2.edn
jolt -M:learning shard --arm sensorimotor-flat --scenario basic --seed 3 --episodes 2 \
  --out results/active-inference-r1/structured/shards/sensorimotor-flat-basic-seed3.edn

jolt -M:learning shard --arm sensorimotor-flat --scenario basic_pixels --seed 1 --episodes 2 \
  --out results/active-inference-r1/pixel-only/shards/sensorimotor-flat-basic_pixels-seed1.edn
jolt -M:learning shard --arm sensorimotor-flat --scenario basic_pixels --seed 2 --episodes 2 \
  --out results/active-inference-r1/pixel-only/shards/sensorimotor-flat-basic_pixels-seed2.edn
jolt -M:learning shard --arm sensorimotor-flat --scenario basic_pixels --seed 3 --episodes 2 \
  --out results/active-inference-r1/pixel-only/shards/sensorimotor-flat-basic_pixels-seed3.edn
```

Aggregate each arm independently:

```sh
jolt -M:learning aggregate \
  --shards-dir results/active-inference-r1/structured/shards \
  --out-dir results/active-inference-r1/structured
jolt -M:learning aggregate \
  --shards-dir results/active-inference-r1/pixel-only/shards \
  --out-dir results/active-inference-r1/pixel-only
```

## Decision rule

Report raw-reward learning curves, held-out means, and all compatible controls.
Do not infer emergent Doom competence from a single reward increase or from the
small smoke protocol. Do not change model size, reward shaping, horizon, seeds,
or gates after seeing the results. Any failed generic gate stops the evaluation.
