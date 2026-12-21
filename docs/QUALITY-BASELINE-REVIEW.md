# Quality baseline review (schema 2)

## Current baseline: refreshed from clean commit `14428af` (2026-12-21)

Refreshed from a clean archive of commit `14428af` (post-audit runtime/math
defect fixes `holon-51n.1`–`.8` plus the calibrated free-energy growth
benchmark) using `jolt -M:quality baseline` with pinned jolt-metrics v0.9.0
and the deterministic static profile (`:git false :abstractions false`). The
baseline was generated outside the working tree and copied back unchanged; no
source code was changed for the refresh. The refreshed
`quality/metrics-baseline.edn` SHA-256 is
`e4526eab9232f77e2169f3144a751e2fcb0f7be4c1317ed8f182ab7c78952e88`.

- Clean analysis at `14428af`: files=410, unreadable=0, functions=7207,
  loc=136961, maintainability-avg=56.521, queue=925 (331 critical /
  594 warning), lints=91 (new-or-worse warning/error=0, new-info=0),
  duplicate families=128, duplicate-top-level-defs=0.
- Relative to previous baseline `42b702b2ef1840139c251352ef2315caa5cf8ebd17f85e154f7b5394cb923278`:
  queue delta fixed=0, improved=0, worse=0, new=0, unchanged=925; lint delta
  new-or-worse warning/error=0, new-info=0, fixed=0; duplicate-family delta
  new=0, fixed=0, unchanged=128.
- Clean-archive verification at `14428af`:
  - Engine: **1065 tests / 206,488 assertions**, zero failures/errors.
  - Bench: **58 tests / 3,860 assertions**, zero failures/errors.
  - Doom unit: **109 tests / 3,971 assertions**, zero failures/errors;
    sidecar skipped (`DOOM_PYTHON` not set).
  - Quality gate: **PASS** (zero queue/lint/duplicate deltas); selftest
    **15 / 76** green.
  - C0: **PASS 20/20** with `summary.edn`/`rows.edn`/`calibration.edn`
    byte-identical (`e13be9b21e956992a4dbf23ad339a5eb6a388bd1db035ed976129a5d48f3da91`,
    `5760041359eb85dc6bfe9a3d0026de5c0e454ee136c0f18eac1989beee23d807`,
    `f496e54e529c95d447ca150bc9307d1fb3689e169abc868945216bf50a2a2ff7`);
    only timing fields vary. Accepted pre-cutover Stage 4/5a artifacts and
    parked paths remain unchanged.

### Post-audit defect fixes (`holon-51n`) verified

- `.1`: refined decisions carry action-space and merged TM extra weights, never
  reuse stale first-pass action vectors/SDRs, and arbiter precision normalizes
  by active feature count and prior variance.
- `.2`: Level0 emission nodes key by allocated slot index, unallocated slots
  are masked from psi/novelty/update, novelty mass applies `sdr-precision`, and
  external-id binding remaps preserve coupling counts.
- `.3`: parent mapping uses corrected new-parent lookup and current-tick region
  channels.
- `.4`: uncertainty maps to the surprise control veto through learner step
  data; coupling decay scales per parent by responsibility so unvisited counts
  persist.
- `.5`: spawn residuals calibrate free-energy excess against a running
  baseline; control diffusion uses sparse empirical transition counts; goal
  flattening weights by learned `G_l`.
- `.6`: runtime forwards `:factored?`/`:modality-weights`; hierarchy and
  semimarkov reject factored outcome schemas explicitly instead of crashing or
  silently returning 0.
- `.7`: semimarkov hazards/priors condition on the active option; channel
  potentials use current per-state regions; observation projection preserves
  high-offset blocks; attention maps are per block; inferred `q_l` reaches
  option planning.
- `.8`: deferred pending shock includes env-observation and region-calibration
  sources; calendar lattice modes ignore child co-observation weights; lattice
  store format 3 loads legacy format-2 blobs without `:child-coobs`; frozen
  `change-hints` rebuilds masks on a copy so later repulsion honors hints.
- The inference-learning benchmark growth fixture now records a calm baseline
  followed by free-energy spikes (`[1.0 0.98 0.9604 0.941192]`), updating the
  recorded benchmark summary; intentional control/safety mechanisms and C0
  artifacts are unchanged.

## Prior baseline: refreshed from clean commit `6465e84` (2026-12-21)

Refreshed from a clean archive of commit `6465e84` (post-active-inference
cleanup `holon-k9t.1`–`.4`: perceptual child-weight forecasts, deferred-grounding
signal forwarding/gating, spatial.online skip-mask immutability, and
temporal_memory apical-growth forwarding) using `jolt -M:quality baseline` with
pinned jolt-metrics v0.9.0 and the deterministic static profile (`:git false
:abstractions false`). The baseline was generated outside the working tree and
copied back unchanged; no source code was changed for the refresh. The
refreshed `quality/metrics-baseline.edn` SHA-256 is
`42b702b2ef1840139c251352ef2315caa5cf8ebd17f85e154f7b5394cb923278`.

- Clean analysis at `6465e84`: files=409, unreadable=0, functions=7135,
  loc=135798, maintainability-avg=56.517, queue=925 (331 critical /
  594 warning), lints=91 (new-or-worse warning/error=0, new-info=0),
  duplicate families=128, duplicate-top-level-defs=0.
- Relative to previous baseline `f94c9f6a1e717a202801960fc2a14de3257e2f82fa3d4fa19ad58e44a3a8543b`:
  queue delta fixed=0, improved=0, worse=0, new=0, unchanged=925; lint delta
  new-or-worse warning/error=0, new-info=0, fixed=0; duplicate-family delta
  new=0, fixed=0, unchanged=128. The added test coverage accounts for the
  function/loc count increase; no queued function or lint changed.
- Clean-archive verification at `6465e84`:
  - Engine: **1040 tests / 206,377 assertions**, zero failures/errors,
    including layout and source-hygiene guards.
  - Bench: **58 tests / 3,858 assertions**, zero failures/errors.
  - Doom unit: **109 tests / 3,971 assertions**, zero failures/errors;
    sidecar integration tests skipped (`DOOM_PYTHON` not set; no sidecar pass
    claimed).
  - Quality gate: **PASS** against the refreshed baseline (zero queue/lint/
    duplicate/top-level-def deltas); quality selftest **15 / 76** green.
  - C0: **PASS 20/20** with `summary.edn`/`rows.edn`/`calibration.edn`
    byte-identical (`e13be9b21e956992a4dbf23ad339a5eb6a388bd1db035ed976129a5d48f3da91`,
    `5760041359eb85dc6bfe9a3d0026de5c0e454ee136c0f18eac1989beee23d807`,
    `f496e54e529c95d447ca150bc9307d1fb3689e169abc868945216bf50a2a2ff7`);
    only timing fields vary. Accepted pre-cutover Stage 4/5a artifacts and
    parked paths remain unchanged; `holon-k9t` evidence is recorded with the
    bead.

### Post-active-inference cleanup (`holon-k9t`) changes verified

- `.1`: per-parent child co-observation counts (`:child-coobs`, extended by
  `link-child!`/`add-node` and persisted in `lattice.store`) produce per-edge
  child activity weights used by `predict-rates`, posterior-NB/multistep
  forecasts, and weighted rate/pnb kernels; shared children weight per edge,
  all-same activity keeps all weights, and coarse forecasts reconcile to active
  child shares.
- `.2`: pending deferred-grounding env results forward saved shock and residual
  fields, pending hierarchy contexts strip current-step shock keys and use prior
  regions, current hierarchy execution gates on `defer-active?` so nil
  `sid-deferred` still runs, and terminal close fires once.
- `.3`: `spatial.online/change-hints` clones `:skip-masks` before rebuilding and
  leaves frozen maps hint-only without mutating caller masks.
- `.4`: `temporal_memory/compute-pair-action` forwards basal and apical growth
  overrides independently while preserving nil defaults.

## Prior baseline: refreshed from clean commit `93626e8` (2026-12-21)

Refreshed from a clean archive of commit `93626e8` (Stage 6 follow-up
`holon-qdz.10` unified posterior distillation target, retirement ablation
runner/artifact and docs) using `jolt -M:quality baseline` with pinned
jolt-metrics v0.9.0 and the deterministic static profile (`:git false
:abstractions false`). The baseline was generated outside the working tree and
copied back unchanged; no source code was changed for the refresh. The
refreshed `quality/metrics-baseline.edn` SHA-256 is
`f94c9f6a1e717a202801960fc2a14de3257e2f82fa3d4fa19ad58e44a3a8543b`.

- Clean analysis at `93626e8`: files=409, unreadable=0, functions=7121,
  loc=135217, maintainability-avg=56.518, queue=925 (331 critical /
  594 warning), lints=91 (new-or-worse warning/error=0, new-info=0),
  duplicate families=128, duplicate-top-level-defs=0.
- Relative to previous baseline `b5e19a2dbfc86d3c4e943c290ebdc9f01c5e8748e62cd580981a83211316ee80`:
  queue delta fixed=0, improved=0, worse=0, new=0, unchanged=925; lint delta
  new-or-worse warning/error=0, new-info=0, fixed=0; duplicate-family delta
  new=0, fixed=0, unchanged=128.
- Clean-archive verification at `93626e8`:
  - Engine: **1030 tests / 206,294 assertions**, zero failures/errors,
    including layout and source-hygiene guards.
  - Bench: **58 tests / 3,858 assertions**, zero failures/errors.
  - Doom unit: **109 tests / 3,971 assertions**, zero failures/errors;
    sidecar integration tests skipped (`DOOM_PYTHON` not set; no sidecar pass
    claimed).
  - Quality gate: **PASS** against the refreshed baseline (zero queue/lint/
    duplicate/top-level-def deltas); quality selftest **15 / 76** green.
  - Retirement ablation: clean-archive replay matched the deterministic
    fields of `bench/results/retirement-ablation/summary.edn` (SHA-256
    `24d38279b9c457437f0c0f97cf6048c85b54e8d3b4b0ff96caa1ed3a4df80011`;
    latency host-specific); all capacity checks true.
  - C0: **PASS 20/20** with `summary.edn`/`rows.edn`/`calibration.edn`
    byte-identical (`e13be9b21e956992a4dbf23ad339a5eb6a388bd1db035ed976129a5d48f3da91`,
    `5760041359eb85dc6bfe9a3d0026de5c0e454ee136c0f18eac1989beee23d807`,
    `f496e54e529c95d447ca150bc9307d1fb3689e169abc868945216bf50a2a2ff7`);
    only timing fields vary. Accepted pre-cutover Stage 4/5a artifacts and
    parked paths remain unchanged; `holon-qdz.10` evidence is recorded with
    the bead.

## Prior baseline: refreshed from clean commit `39e8be4` (2026-12-21)

Refreshed from a clean archive of commit `39e8be4` (Stage 6 unified
active-inference documentation and recorded single-path benchmark, after the
Stage 5b cutover and `holon-qdz.11` cleanup audit) using
`jolt -M:quality baseline` with pinned jolt-metrics v0.9.0 and the
deterministic static profile (`:git false :abstractions false`). The baseline
was generated outside the working tree and copied back unchanged; no source
code was changed for the refresh. The refreshed `quality/metrics-baseline.edn`
SHA-256 is
`b5e19a2dbfc86d3c4e943c290ebdc9f01c5e8748e62cd580981a83211316ee80`.

- Clean analysis at `39e8be4`: files=407, unreadable=0, functions=7109,
  loc=135027, maintainability-avg=56.485, queue=925 (331 critical /
  594 warning), lints=91 (new-or-worse warning/error=0, new-info=0),
  duplicate families=128, duplicate-top-level-defs=0.
- Relative to previous baseline `68c3a80e77f6868c7022597f3614434d431f35c097c4e64f71cc1e78253aac64`:
  queue delta fixed=1, improved=0, worse=0, new=0, unchanged=925; lint delta
  new-or-worse warning/error=0, new-info=0, fixed=0; duplicate-family delta
  new=0, fixed=0, unchanged=128.
- Clean-archive verification at `39e8be4`:
  - Engine: **1029 tests / 206,285 assertions**, zero failures/errors,
    including layout and source-hygiene guards.
  - Bench: **56 tests / 3,789 assertions**, zero failures/errors.
  - Doom unit: **109 tests / 3,971 assertions**, zero failures/errors;
    sidecar integration tests skipped (`DOOM_PYTHON` not set; no sidecar pass
    claimed).
  - Quality gate: **PASS** against the refreshed baseline (zero queue/lint/
    duplicate/top-level-def deltas); quality selftest **15 / 76** green.
  - Full single-path ablation benchmark: clean-archive run reproduced the
    deterministic fields of `bench/results/hierarchical-inference-single-path/summary.edn`
    (latency fields host-specific); all capacity checks true and latency
    within budget.
  - C0: **PASS 20/20** with `summary.edn`/`rows.edn`/`calibration.edn`
    byte-identical (`e13be9b21e956992a4dbf23ad339a5eb6a388bd1db035ed976129a5d48f3da91`,
    `5760041359eb85dc6bfe9a3d0026de5c0e454ee136c0f18eac1989beee23d807`,
    `f496e54e529c95d447ca150bc9307d1fb3689e169abc868945216bf50a2a2ff7`);
    only timing fields vary. Accepted pre-cutover Stage 4/5a artifacts and
    parked paths remain unchanged; `holon-qdz.8` evidence is recorded with the
    bead.

## Earlier baseline: refreshed from clean commit `2733f46` (2026-12-21)

Refreshed from a clean archive of commit `2733f46` (Stage 5b hierarchical
active-inference single-path cutover) using
`jolt -M:quality baseline` with pinned jolt-metrics v0.9.0 and the
deterministic static profile (`:git false :abstractions false`). The baseline
was generated outside the working tree and copied back unchanged; no source
code was changed for the refresh. The refreshed `quality/metrics-baseline.edn`
SHA-256 is
`68c3a80e77f6868c7022597f3614434d431f35c097c4e64f71cc1e78253aac64`.

- Clean analysis at `2733f46`: files=407, unreadable=0, functions=7117,
  loc=135092, maintainability-avg=56.493, queue=926 (331 critical /
  595 warning), lints=91 (new-or-worse warning/error=0, new-info=0),
  duplicate families=128, duplicate-top-level-defs=0.
- Relative to previous baseline `ef16553610ed21da0fdb64d2ad1eedff6a729c3f1bb2c2e08eed05afda370b36`:
  queue delta fixed=13, improved=11, worse=0, new=0, unchanged=915; lint
  delta new-or-worse warning/error=0, new-info=0, fixed=0; duplicate-family
  delta new=0, fixed=0, unchanged=128. The two removed source files are
  `src/holon/sensorimotor/precision_attention.clj` and the retired Stage 5a
  `bench/src/holon/bench/inference_promotion.clj`; no duplicate families or
  warning/error lints were introduced.
- Clean-archive verification at `2733f46`:
  - Engine: **1029 tests / 206,283 assertions**, zero failures/errors,
    including layout and source-hygiene guards.
  - Bench: **55 tests / 3,702 assertions**, zero failures/errors.
  - Quality gate: **PASS** against the refreshed baseline (zero queue/lint/
    duplicate/top-level-def deltas); quality selftest **15 / 76** green.
  - C0: **PASS 20/20** with `summary.edn`/`rows.edn`/`calibration.edn`
    byte-identical (`e13be9b21e956992a4dbf23ad339a5eb6a388bd1db035ed976129a5d48f3da91`,
    `5760041359eb85dc6bfe9a3d0026de5c0e454ee136c0f18eac1989beee23d807`,
    `f496e54e529c95d447ca150bc9307d1fb3689e169abc868945216bf50a2a2ff7`);
    only timing fields vary. Accepted pre-cutover Stage 4/5a artifacts and
    parked paths remain unchanged; `holon-qdz.7` is recorded in the bead
    evidence.

## Original baseline: refreshed from clean commit `93fdca5` (2026-12-20)

Refreshed from a clean archive of commit `93fdca5` (after the SpikingBrain
epic csr.1-csr.7 implementation, tests and docs) using
`jolt -M:quality baseline` with pinned jolt-metrics v0.9.0 and the
deterministic static profile (`:git false :abstractions false`). The baseline
was generated outside the working tree and copied back unchanged; no source
code was changed for the refresh. The refreshed `quality/metrics-baseline.edn`
SHA-256 is
`ef16553610ed21da0fdb64d2ad1eedff6a729c3f1bb2c2e08eed05afda370b36`.

- Clean analysis at `93fdca5`: files=354, unreadable=0, functions=5980,
  loc=119497, maintainability-avg=56.293, queue=939 (334 critical /
  605 warning), lints=91 (new-or-worse warning/error=0, new-info=0),
  duplicate families=128, duplicate-top-level-defs=0.
- Relative to previous baseline `baaf575`: queue delta fixed=0 improved=0
  worse=0 new=0 unchanged=939; lint delta new-or-worse warning/error=0,
  new-info=1 (information-only lint baseline); duplicate-family delta new=0,
  fixed=1 (the `force-observe!`/`observe!` family became sufficiently
  distinct when scale-preserving growth opts were added), unchanged=128.
- New opt-in options are default-off and preserve accepted C0/v5/Doom
  artifacts; clean-archive verification at the final commit is recorded in
  the `holon-csr.8` bead evidence. Older baseline details below are retained
  for history.

## Clean-archive verification: review follow-up `holon-33c.1`–`.15` (2026-12-21)

Verified from a clean `git archive 5144bd1` extraction outside the working
tree (no dirty or uncommitted files involved). Baseline unchanged at
`ef16553610ed21da0fdb64d2ad1eedff6a729c3f1bb2c2e08eed05afda370b36`; no
baseline refresh was requested.

- Engine: **987 tests / 205,658 assertions**, zero failures/errors,
  including layout and source-hygiene guards.
- Bench: **42 tests / 2,832 assertions**, zero failures.
- Doom unit: **109 tests / 3,971 assertions**, zero failures; sidecar
  integration tests skipped (`DOOM_PYTHON`/ViZDoom unavailable; no sidecar
  pass claimed).
- Quality selftest: **15 tests / 76 assertions** green.
- Quality gate: **PASS** against unchanged schema-2 baseline: files=377,
  unreadable=0, functions=6431, loc=126921, maintainability-avg=56.245,
  queue=932 (332 critical / 600 warning), lints=91, duplicates=128,
  duplicate-top-level-defs=0; queue delta fixed=7, improved=10, worse=0,
  new=0; lint new-or-worse=0, new-info=0; duplicate-family new=0, fixed=0.
- C0: **PASS 20/20** with `summary.edn`/`rows.edn`/`calibration.edn`
  byte-identical (`e13be9b21e956992a4dbf23ad339a5eb6a388bd1db035ed976129a5d48f3da91`,
  `5760041359eb85dc6bfe9a3d0026de5c0e454ee136c0f18eac1989beee23d807`,
  `f496e54e529c95d447ca150bc9307d1fb3689e169abc868945216bf50a2a2ff7`);
  only timing fields vary. Accepted `v5`/`v5-post-remediation`/`tuning-r1`/
  `rfn`/`hierarchy`/`spatial-s1b2` artifacts are unchanged.
- Accepted artifacts and parked paths unchanged from `ca04e65`: zero diff
  under `demos/doom/results/`, `bench/results/`, `demos/doom/fixtures/`,
  `bench/src/holon/bench/spatial_e6.clj`,
  `demos/doom/src/doom/spatial_e6.clj`, and
  `demos/doom/results/spatial-s1b2/`. The explicit `.7` authorization edited
  only `src/holon/spatial/online.clj` and
  `test/holon/spatial_online_test.clj` (rank-deficient polar-frame
  tolerance/Gram-Schmidt tests and fix); no other parked paths were touched.
- Child evidence: `.1`–`.3` verified already fixed in current HEAD by
  `6fbd508`/`d25baa5` with existing telemetry/sweep regression tests; `.4`
  `d65c854`/`3189164`; `.5` `4caf886`/`674d664`; `.6`
  `f316700`/`ffeba48`; `.7` `031f72c`/`19f9fa2`; `.8` `54d0a80`; `.10`
  `7937c3f`/`60ab781`/`db93f21`; `.11` `57fc9c0`/`2731db7`; `.12`
  `8e1cd42`/`7383efe`; `.13` `06702de`/`9fc6f4f`; `.14`
  `3b1821e`/`dbf8f46`; `.15` `9f29362`/`d3d81be`; quality refactor
  `5144bd1` (verified code HEAD above). `.9` docs/provenance this commit.
- Fixes and default-preservation notes are summarized in `README.md`,
  `docs/SENSORIMOTOR-ARCHITECTURE.md` (`holon-33c`), and
  `docs/HIERARCHICAL-PLANNING.md`.

## Clean-archive verification: Friston active-inference batch `holon-n4o` Stages 1-5 (2026-12-21)

Verified from a clean `git archive 42a0fc0` extraction outside the working
tree (no dirty or uncommitted files involved). Baseline unchanged at
`ef16553610ed21da0fdb64d2ad1eedff6a729c3f1bb2c2e08eed05afda370b36`; no
baseline refresh was requested.

- Engine: **973 tests / 205,505 assertions**, zero failures/errors,
  including layout and source-hygiene guards.
- Bench: **42 tests / 2,832 assertions**, zero failures.
- Doom unit: **109 tests / 3,971 assertions**, zero failures; sidecar
  integration tests skipped (`DOOM_PYTHON`/ViZDoom unavailable; no sidecar
  pass claimed).
- Quality selftest: **15 tests / 76 assertions** green.
- Quality gate: **PASS** against unchanged schema-2 baseline: files=376,
  unreadable=0, functions=6388, loc=126088, queue=934 (331 critical / 603
  warning), lints=91, duplicates=128, duplicate-top-level-defs=0; queue delta
  fixed=5, improved=9, worse=0, new=0; lint new-or-worse=0, new-info=0;
  duplicate-family new=0, fixed=0.
- C0: **PASS 20/20** with `summary.edn`/`rows.edn`/`calibration.edn`
  byte-identical (`e13be9b2...`, `57600413...`, `f496e54e...`); only timing
  fields vary. Accepted `v5`/`v5-post-remediation`/`tuning-r1`/`rfn`/
  `hierarchy`/`spatial-s1b2` artifacts are unchanged.
- Stage commits: Stage 1 `d5cc9a9`/`5bf19f5` plus review fix
  `4fb49d0`/`e1c0015`; Stage 2 `794a790`/`6b89f38`; Stage 3
  `e638f04`/`ae313d2`; Stage 4 `ea0a05a`/`b88453c`; Stage 5
  `4571222`/`cb53ebe` plus lazy-resolution fix `081fc10`/`42a0fc0`.
- Mechanisms, option keys, assumptions and the paired-seed on/off/placebo
  evaluation plan are documented in `README.md`,
  `docs/SENSORIMOTOR-ARCHITECTURE.md`, and
  `docs/HIERARCHICAL-PLANNING.md`.

## Clean-archive verification: architecture seam fixes `holon-eow.1`–`.17` (2026-12-21)

Verified from a clean `git archive 15c0585` extraction outside the working
tree (no dirty or uncommitted files involved). Baseline unchanged at
`ef16553610ed21da0fdb64d2ad1eedff6a729c3f1bb2c2e08eed05afda370b36`: no
baseline refresh was needed or requested; any refresh remains subject to user
review.

- Engine: **946 tests / 205,230 assertions**, zero
  failures/errors, including layout and domain-neutral guard tests
  (`holon.layout-test`, `holon.source-hygiene-test`).
- Bench: **42 tests / 2,832 assertions**, zero failures.
- Doom unit: **109 tests / 3,971 assertions**, zero failures;
  sidecar integration tests were skipped because `DOOM_PYTHON`/ViZDoom is not
  configured in this environment (no sidecar pass claimed).
- Quality selftest: **15 tests / 76 assertions**
  green.
- Quality gate: **PASS** against the unchanged schema-2 baseline
  (`jolt-metrics` v0.9.0, config SHA-256 unchanged): files=368,
  unreadable=0, functions=6226, loc=123720, queue=938 (333 critical /
  605 warning), lints=91, duplicates=128, duplicate-top-level-defs=0; queue
  delta fixed=1, improved=6, worse=0, new=0; lint new-or-worse=0;
  duplicate-family new=0, fixed=0.
- C0: **PASS 20/20** with `summary.edn`/`rows.edn`/`calibration.edn`
  byte-identical (`e13be9b21e956992a4dbf23ad339a5eb6a388bd1db035ed976129a5d48f3da91`,
  `5760041359eb85dc6bfe9a3d0026de5c0e454ee136c0f18eac1989beee23d807`,
  `f496e54e529c95d447ca150bc9307d1fb3689e169abc868945216bf50a2a2ff7`);
  only timing fields vary.
- Accepted artifacts unchanged from `e0ed382`: zero diff under
  `demos/doom/results/`, `bench/results/`, and `demos/doom/fixtures/`,
  including `demos/doom/results/spatial-s1b2/`. The explicit `.15`
  authorization edits only `src/holon/spatial/online.clj` and
  `test/holon/spatial_online_test.clj` (skip-mask range loop and deterministic
  Procrustes/Kabsch sleep alignment); no other parked paths were touched.
- `holon-eow.10`–`.17` fixes are summarized in
  `docs/SENSORIMOTOR-ARCHITECTURE.md`, `docs/HIERARCHICAL-PLANNING.md`,
  `README.md`, and the agent/hierarchy sections: active-state action-model
  normalization/indexing and prepared-cache lifecycle; deferred
  scope-grounded transition closure, hierarchy prep/curiosity ordering and
  current-focus attention timing; scope-soft registry mapping and span-scaled
  need-move utilities with direct arbiter calls; unseeded spawned duration
  priors with real proportional outcome evidence, terminal Level2+
  basin/sojourn bubbling and resync goal retirement; stride/block-width
  disjoint apical goal codes; Procrustes-aligned spatial sleep consolidation
  with correct skip masks; best-vs-second planning margins, TM segment-cap
  telemetry and fast/slow phase-channel evidence parity; containment-overlap
  split classification, unclipped current-step policy importance increments,
  cooldown pruning and active-only perceptual lattice loss.
- Bead evidence: `.10` clean archive at `799922c`; `.11`–`.14` clean archive
  at `8b0ee96` (engine 935/205,152, quality PASS, C0 PASS serial); `.15`–`.17`
  and final `.9` verification at `15c0585` above. Full child commit series:
  `.10` `bea7c93`/`799922c`; `.11` `d267c51`/`12803e3`/`f83c9e5`/`4a23d95`;
  `.12` `e91b694`/`73e99d2`/`d158f89`; `.13`
  `8f96e83`/`c26e2c6`/`c5464ec`/`8b0ee96`; `.14` `2bca158`/`53a7bf2`;
  `.15` `d15bc3f`/`f4e2e2e`; `.16` `980a1ae`/`d777ac9`; `.17`
  `9310a29`/`18ddbd0`; follow-up `.16` parity/perf fixes
  `28bcab0`/`759951c`/`15c0585`.

## Clean-archive verification: architecture seam fixes `holon-eow.1`–`.8` (2026-12-21)

Verified from a clean `git archive 5eac1a1` extraction outside the working
tree (no dirty or uncommitted files involved). Baseline unchanged at
`ef16553610ed21da0fdb64d2ad1eedff6a729c3f1bb2c2e08eed05afda370b36`: no
baseline refresh was needed or requested; any refresh remains subject to user
review.

- Engine: **915 tests / 204,893 assertions**, zero failures/errors, including
  layout and domain-neutral guard tests (`holon.layout-test`,
  `holon.source-hygiene-test`).
- Bench: **42 tests / 2,832 assertions**, zero failures.
- Doom unit: **109 tests / 3,971 assertions**, zero failures; sidecar
  integration tests were skipped because `DOOM_PYTHON`/ViZDoom is not
  configured in this environment (no sidecar pass claimed).
- Quality selftest: **15 tests / 76 assertions** green.
- Quality gate: **PASS** against the unchanged schema-2 baseline
  (`jolt-metrics` v0.9.0, config SHA-256 unchanged): files=362,
  unreadable=0, functions=6132, loc=121998, queue=939, lints=91,
  duplicates=128, duplicate-top-level-defs=0; queue delta fixed=0,
  improved=5, worse=0, new=0; lint new-or-worse=0; duplicate-family new=0,
  fixed=0.
- C0: **PASS 20/20** with `summary.edn`/`rows.edn`/`calibration.edn`
  byte-identical (`e13be9b21e956992a4dbf23ad339a5eb6a388bd1db035ed976129a5d48f3da91`,
  `5760041359eb85dc6bfe9a3d0026de5c0e454ee136c0f18eac1989beee23d807`,
  `f496e54e529c95d447ca150bc9307d1fb3689e169abc868945216bf50a2a2ff7`);
  only timing fields vary.
- Accepted artifacts and parked S1b-2 paths unchanged from `e0ed382`: zero
  diff under `demos/doom/results/`, `bench/results/`, `demos/doom/fixtures/`,
  `src/holon/spatial/online.clj`, `bench*spatial_e6.clj`,
  `demos/doom/src/doom/spatial_e6.clj`, `test/holon/spatial_online_test.clj`,
  and `demos/doom/results/spatial-s1b2/`. The parked
  `spatial.online/rebuild-skip-masks` `dotimes` bug is documented in
  `docs/SENSORIMOTOR-ARCHITECTURE.md` and left untouched pending user
  authorization.
- Fixes/default changes are summarized in `README.md`,
  `docs/SENSORIMOTOR-ARCHITECTURE.md` (`holon-eow.1`–`.8`),
  `docs/HIERARCHICAL-PLANNING.md`, `docs/SENSORY.md`,
  `docs/SHORT-TERM-SKILLS.md`, and `docs/AGENT-RESULTS.md`.

## Previous baseline: refreshed from clean commit `baaf575` (2026-12-20)

Refreshed from a clean archive of commit `baaf575` (post-review-6 Doom
learning evaluation, pre-registered model-size sweep, diagnosis-r1
proposal-weight evaluation and documentation; added Doom evaluation
namespaces under `demos/doom` only, no `src/holon` changes since review-6)
using `jolt -M:quality baseline` with pinned jolt-metrics v0.9.0 and the
deterministic static profile (`:git false :abstractions false`). The baseline
was generated in the clean archive (`git archive baaf575` extracted outside
the working tree) and copied back unchanged; no dirty or uncommitted files
were involved and no source code was changed for the baseline refresh. The
refreshed `quality/metrics-baseline.edn` SHA-256 is
`c28552ba034e75ff96d28ea8de3797d62ea99598c5f8b613129cf19c8bad9e1e`.

- Clean analysis at `baaf575`: files=342, unreadable=0, functions=5803,
  loc=115978, maintainability-avg=56.338, queue=939 (334 critical / 605
  warning), lints=77 (new-or-worse warning/error=0, new-info=0), duplicate
  families=129, duplicate-top-level-defs=0.
- Queue delta vs previous baseline (`7eef30f`, source `d0a7adc`): fixed=0,
  improved=2, worse=176, new=0, unchanged=761, not-analyzed=0. The two
  improved entries are `demos/doom/src/doom/sensorimotor.clj`
  `initial-states` (6.40 -> 1.71) and `initial-regions` (3.23 -> 1.72),
  refactored to map arguments for the optional model-size profile. The 176
  worse entries are existing engine/telemetry/eval functions whose
  reach/fan-in factor in the metric graph rose from the new Doom-only
  evaluation entry points (learning-r2, model-size sweep, diagnosis-r1) and
  the configurable model-profile adapter calls; per-function complexity,
  cyclomatic, cognitive and line metrics are otherwise unchanged for them.
  No new queue entries, lints or duplicate families were baselined; temporary
  duplicate eval helpers and warnings were removed before refresh.
- Lint delta: **new-or-worse warning/error = 0**, new-info=0, fixed=0.
  Duplicate-family delta: **new=0**, fixed=0, unchanged=129;
  duplicate-top-level-defs=0.
- Behavior reviewed: all changes after review-6 are Doom-side evaluation,
  model-profile config plumbing, diagnostics/protocols/artifacts and docs;
  engine `src/holon` is unchanged from `d0a7adc` and stays domain-generic.
  New evaluation arms/config variants are opt-in and default-off; Doom
  runtime defaults, accepted v5/v5-post-remediation/tuning-r1/rfn/hierarchy
  artifacts and parked S1b-2 files are untouched. Evaluation-only telemetry
  fixes (episode-step normalization, per-step TM/goal-block tracking) are
  documented in `LEARNING-R2-PREREGISTRATION.md` and `DOOM-RESULTS.md`;
  new results are in separate `learning-r2`, `model-size-sweep` and
  `diagnosis-r1` directories with `:adopted? false`.
- Verification at source `baaf575` with refreshed baseline: engine
  **848 tests / 203,186 assertions**, bench **42 / 2,832**, Doom unit
  **105 / 3,933**, Doom full+sidecar **115 / 3,975**, quality selftest
  **15 / 76**, quality gate PASS with zero deltas against the refreshed
  baseline, C0 PASS 20/20 with `summary.edn`/`rows.edn`/`calibration.edn`
  byte-identical (`e13be9b2...`, `57600413...`, `f496e54e...`); only timing
  fields vary. Reproducibility: all 171 evaluation shards (learning-r2 30,
  model-size screening 72 + validation 24, diagnosis-r1 screening 27 +
  validation 18) re-ran byte-identically from their clean archive commits,
  and aggregate artifacts matched byte-identically. Accepted artifacts and
  parked S1b-2 paths are untouched; engine layout/domain-neutral guard
  passes.

## Previous baseline: refreshed from clean commit `d0a7adc` (2026-12-20)

Refreshed from a clean archive of commit `d0a7adc` (review-6 batch
`holon-9vq`: transfer/sync model preservation and single portal remap,
option-cost context unwrap, terminal outcome/damage/sojourn learning with
confidence/visits preservation and terminal grounded state IDs, goal-SDR
refresh on repartition/option archiving, shared cumulative grounding registry
capacity, and chained Level1 initialization to uninitialized higher levels;
helper refactoring kept the queue/lint/duplicate gates clean) using
`jolt -M:quality baseline` with pinned jolt-metrics v0.9.0 and the
deterministic static profile (`:git false :abstractions false`). The baseline
was generated in the clean archive (`git archive d0a7adc` extracted outside
the working tree) and copied back unchanged; no dirty or uncommitted files
were involved and no source code was changed for the baseline refresh. The
refreshed `quality/metrics-baseline.edn` SHA-256 is
`6b78f5b7ed2f643721a198fce4c04b80785836d77ff745637a507cce49e3f121`.

- Clean analysis at `d0a7adc`: files=332, unreadable=0, functions=5689,
  loc=114489, maintainability-avg=56.198, queue=939 (335 critical / 604
  warning), lints=77 (new-or-worse warning/error=0, new-info=0), duplicate
  families=129, duplicate-top-level-defs=0.
- Queue delta vs previous baseline (`87c8c04`, source `ad6d6dd`): fixed=0,
  improved=0, worse=0, new=0, unchanged=939, not-analyzed=0. The refreshed
  baseline absorbs the review-6 helper functions (`hierarchy-interrupts`
  interrupt helpers, `hierarchy-levels` `init-chain`/`chain-next-basin`/
  `encode-outcome`, `runtime/grounding-*` helpers, etc.) and the resulting
  file/function counts (5675->5689, loc 114200->114489) with identical queued
  entry scores; review-6 helpers were factored/split to stay below queue
  thresholds and the temporary duplicate pairs (`register-level-goal` <-> 
  `sync-level-goal-sdr`, `terminal-level` <-> `termination-level`) were
  deduplicated before refresh.
- Lint delta: **new-or-worse warning/error = 0**, new-info=0, fixed=0.
  Duplicate-family delta: **new=0**, fixed=0, unchanged=129;
  duplicate-top-level-defs=0.
- Behavior reviewed: review-6 hierarchy fixes are opt-in/default-off and
  leave non-hierarchy runtime and engine/Doom defaults unchanged.
  Transfer/sync preserves learned models across membership-shift repartition
  and remaps portals once; option costs unwrap the planning context; terminal
  frames learn final reward/need deltas/events/damage, close active
  relational options with outcome/duration/failure/damage, record termination
  events and preserve confidence/visits; grounding keeps terminal
  `:last-grounded` external state IDs; repartition option archiving refreshes
  goal SDRs; shared cumulative registry capacity bounds basin IDs across
  levels; chained Level1 init initializes uninitialized higher levels. Engine
  layout guard passes; accepted v5/v5-post-remediation/tuning-r1/rfn/hierarchy
  artifacts and parked S1b-2 files are untouched.
- Verification at source `d0a7adc` with refreshed baseline: engine
  **848 tests / 203,186 assertions**, bench **42 / 2,832**, Doom unit
  **93 / 3,783**, Doom full+sidecar **103 / 3,825**, quality selftest
  **15 / 76**, quality gate PASS with zero deltas against the refreshed
  baseline, C0 PASS 20/20 with `summary.edn`/`rows.edn`/`calibration.edn`
  byte-identical (`e13be9b2...`, `57600413...`, `f496e54e...`); only timing
  fields vary. Clean-archive shards and accepted artifacts are unchanged.

## Previous baseline: refreshed from clean commit `ad6d6dd` (2026-12-20)

Refreshed from a clean archive of commit `ad6d6dd` (opt-in hierarchy Doom
adapter `0e8702c`, pre-registered separate hierarchy evaluation protocol/
runner `c4cc21d`, report fix `dc51df4`, committed results `ee3f22a`,
evaluation docs + boundary-excluded latency probe `ad6d6dd`) using
`jolt -M:quality baseline` with pinned jolt-metrics v0.9.0 and the
deterministic static profile (`:git false :abstractions false`). The baseline
was generated in the clean archive (`git archive ad6d6dd` extracted outside
the working tree) and copied back unchanged; no dirty or uncommitted files
were involved and no source code was changed for the baseline refresh. The
refreshed `quality/metrics-baseline.edn` SHA-256 is
`e1603a8baa5d5ecbef9493396f1b37f46c6fe0b3eff300d6ecfd1960ce281441`.

- Clean analysis at `ad6d6dd`: files=332, unreadable=0, functions=5675,
  loc=114200, maintainability-avg=56.203, queue=939 (335 critical / 604
  warning), lints=77 (new-or-worse warning/error=0, new-info=0), duplicate
  families=129, duplicate-top-level-defs=0.
- Queue delta vs previous baseline (`177a834`, source `6a81642`): fixed=0,
  improved=0, worse=208, new=0, unchanged=731, not-analyzed=0. The 208
  worse entries are existing queued functions whose fan-in/reach (and hence
  reach-factor score) rose because the new opt-in Doom adapter/eval
  namespaces add call-graph references to the shared sensorimotor/runtime and
  engine functions; per-function complexity/cyclomatic/cognitive/line/param
  metrics are otherwise unchanged (e.g., `runtime/make-runtime` fan-in 2->3,
  reach 6->14; `rfn-eval/compare-frozen` reach 2->8; `agenda/update-agenda`
  reach 7->16). No new queue entries, queue score-rule changes, lints or
  duplicate families were baselined; baseline refreshed to absorb the
  legitimate reach expansion from the new entry points.
- Lint delta: **new-or-worse warning/error = 0**, new-info=0, fixed=0.
  Duplicate-family delta: **new=0**, fixed=0, unchanged=129;
  duplicate-top-level-defs=0.
- Behavior reviewed: Doom adapter opt-in/default-off (`doom.sensorimotor`
  default runs have no hierarchy state/goal blocks/apical width change);
  hierarchy config only adds `:min-basin-size 1`, TM apical width 16, and
  opt-in persistent-runtime episode-reset wrapper; separate pre-registered
  900-episode evaluation artifacts committed under
  `demos/doom/results/hierarchy/` with honest frozen-v5 comparison and
  diagnostics, no tuning/default/adoption changes; engine defaults,
  domain-generic source, accepted v5/v5-post-remediation/tuning-r1/rfn and
  parked S1b-2 artifacts untouched.
- Verification at source `ad6d6dd` with refreshed baseline: engine
  **843 / 203,140**, bench **42 / 2,832**, Doom unit **93 / 3,783**, Doom
  full+sidecar **103 / 3,825**, quality selftest **15 / 76**, quality gate
  PASS with zero deltas against the refreshed baseline, C0 PASS 20/20 with
  `summary.edn`/`rows.edn`/`calibration.edn` byte-identical
  (`e13be9b2...`, `57600413...`, `f496e54e...`); all 15 hierarchy shards
  re-ran byte-identically from the clean archive and aggregate output was
  byte-identical (`e4c39ee1...`, `cda3b23f...`, `9ae3aff3...`, `cbeff57d...`,
  `0dc29a23...`, `efd3a19b...`). Only latency timing varies.

## Previous baseline: refreshed from clean commit `6a81642` (2026-12-20)

Refreshed from a clean archive of commit `6a81642` (review-5 batch
`holon-907`: option-aware sparse multi-hop hierarchy planning and failure/
damage risk, terminal episode reset and cross-episode transition skip,
runtime region-shock/top-down-config/outcome-schema fallback wiring,
top-down boundary/interrupt cascade and active top-level preservation,
Level1 split/merge higher-level resync and cache clearing, single-decay
failure/reach-only timeouts/learned-option cap, metastable registry capacity/
additive portal transfer/disconnected-component gap, and domain-neutrality
wording/guard) using `jolt -M:quality baseline` with pinned jolt-metrics
v0.9.0 and the deterministic static profile (`:git false :abstractions false`).
The baseline was generated in the clean archive (`git archive 6a81642`
extracted outside the working tree) and copied back unchanged; no dirty or
uncommitted files were involved and no source code was changed for the
baseline refresh. The refreshed `quality/metrics-baseline.edn` SHA-256 is
`3f97452e6a606ca350a580501410ea7c8b835b88fca50cb472f45ccd0792d3ec`.

- Clean analysis at `6a81642`: files=325, unreadable=0, functions=5557,
  loc=112739, maintainability-avg=56.092, queue=939 (335 critical / 604
  warning), lints=77 (new-or-worse warning/error=0, new-info=0), duplicate
  families=129, duplicate-top-level-defs=0.
- Queue delta vs previous baseline (`87a1347`): fixed=1, improved=3,
  worse=0, new=0, unchanged=936, not-analyzed=0. Review-5 helpers were split
  into focused namespaces (`hierarchy-model`, `hierarchy-option-planning`,
  `hierarchy-risk`, `hierarchy-sync`, `efe-math`, `semimarkov-failure`) and
  touched shared helpers (`runtime/update-grounding` and EFE step assembly)
  were refactored so no new queue entries, worsened scores, or duplicate
  families were baselined.
- Lint delta: **new-or-worse warning/error = 0**, new-info=0, fixed=0.
  Duplicate-family delta: **new=0**, fixed=0, unchanged=129;
  duplicate-top-level-defs=0.
- Behavior reviewed: hierarchy remains opt-in/default-off with no
  non-hierarchy runtime/EFE changes; multi-hop relational planning uses
  sparse state-dependent local options/counts/durations/novelty and bounded
  failure/damage risk penalties; terminal frames reset transient hierarchy
  state and fresh episode frames skip cross-episode partition/boundary/portal
  updates while clearing grounding `:current-id`; region shock regimes,
  coordinator top-down config, needs-schema fallback, top-down cascades,
  active top-level, partition sync, single-decay interrupts, reach timeouts,
  learned-option protection, metastable capacity/portal/gap semantics and
  domain-neutrality guard are covered. Engine defaults, Doom
  tuning/adoption artifacts, accepted v5/v5-post-remediation/tuning-r1
  results and parked S1b-2 files are untouched.
- Clean-archive verification at `6a81642` with refreshed baseline: engine
  **843 tests / 203,140 assertions**, bench **42 / 2,832**, Doom unit
  **88 / 3,672**, Doom full+sidecar **98 / 3,714**, quality selftest
  **15 / 76**, clean quality gate PASS with zero deltas, C0 PASS 20/20 with
  `summary.edn`, `rows.edn`, `calibration.edn` byte-identical (SHA-256
  `e13be9b2...`, `57600413...`, `f496e54e...`). Only `perf.edn` timing varies.

## Previous baseline: refreshed from clean commit `87a1347` (2026-12-20)

Refreshed from a clean archive of commit `87a1347` (hierarchy epic
`holon-e7h.2`–`e7h.7`: sparse semi-Markov options, metastable partitioner,
duration-aware EFE + top-down state prior, event-driven hierarchy coordinator
and opt-in runtime stage, slow-cadence spawning/consolidation transfer/
CUSUM+duration interrupts/hindsight relabeling, and goal SDR blocks into TM
apical/habitual/agenda/attention) using `jolt -M:quality baseline` with pinned
jolt-metrics v0.9.0 and the deterministic static profile
(`:git false :abstractions false`). The baseline was generated in the clean
archive (`git archive 87a1347` extracted outside the working tree) and copied
back unchanged; no dirty or uncommitted files were involved and no source code
was changed for the baseline refresh. The refreshed
`quality/metrics-baseline.edn` SHA-256 is
`3d0c3c2c899e9a7b918f33b0c2561cee8e8b29f61d13448e50c8893118864b3f`.

- Clean analysis at `87a1347`: files=317, unreadable=0, functions=5386,
  loc=110377, maintainability-avg=55.914, queue=940 (336 critical / 604
  warning), lints=77 (new-or-worse warning/error=0, new-info=0), duplicate
  families=129, duplicate-top-level-defs=0.
- Queue delta vs previous baseline (`cc16eda`/`c1284b2`): fixed=4,
  improved=3, worse=0, new=0, unchanged=937, not-analyzed=0. Hierarchy modules
  and runtime integration were kept under queue thresholds; the new helpers
  were split into dependency-light/focused namespaces (`hierarchy`,
  `hierarchy-levels`, `hierarchy-planner`, `hierarchy-stage`,
  `hierarchy-consolidation`, `hierarchy-transfer`, `hierarchy-interrupts`,
  `hierarchy-goals`, `hierarchy-telemetry`, `hierarchy-validation`,
  `hierarchy-runtime`), and touched shared helpers were split/refactored where
  needed without baselining new entries.
- Lint delta: **new-or-worse warning/error = 0**, new-info=0, fixed=0.
  Duplicate-family delta: **new=0**, fixed=0, unchanged=129;
  duplicate-top-level-defs=0.
- Behavior reviewed: hierarchy is opt-in/default-off (`:hierarchy` runtime
  config), with no new state/stage/descriptor/telemetry when disabled; enabled
  runs share grounding/belief/EFE/decision/credit/agenda/attention/TM/
  habitual state, project precision-attenuated top-down state priors without
  overriding primitive action selection, learn/consolidate/spawn/interrupt/
  relabel deterministically with bounded EDN-safe snapshots, and feed goal
  blocks into TM apical input, habitual joint SDR phi and agenda/attention.
  Engine defaults, Doom tuning/adoption artifacts, accepted
  v5/v5-post-remediation/tuning-r1 results and parked S1b-2 files are
  untouched.
- Clean-archive verification at `87a1347` with refreshed baseline: engine
  **817 tests / 202,806 assertions**, bench **42 / 2,832**, Doom unit
  **88 / 3,672**, Doom full+sidecar **98 / 3,714**, quality selftest
  **15 / 76**, clean quality gate PASS with zero deltas, C0 PASS 20/20 with
  `summary.edn`, `rows.edn`, `calibration.edn` byte-identical (SHA-256
  `e13be9b2...`, `57600413...`, `f496e54e...`). Only `perf.edn` timing varies.

## Previous baseline: refreshed from clean commit `cc16eda` (2026-12-19)

Refreshed from a clean archive of commit `cc16eda` (review-4 batch:
semi-Markov failure/damage observe decay and capped/reindexed/pruned merge,
active/pending below-floor agenda expiry with stale curiosity lifecycle,
terminal `:prev-need-values {}`, EFE continuation bonus stripping, and
incremental sparse habitual weight updates with boundary validation) using
`jolt -M:quality baseline` with pinned jolt-metrics v0.9.0 and the
deterministic static profile (`:git false :abstractions false`). The baseline
was generated in the clean archive (`git archive cc16eda` extracted outside
the working tree) and copied back unchanged; no dirty or uncommitted files
were involved and no source code was changed for the baseline refresh. The
refreshed `quality/metrics-baseline.edn` SHA-256 is
`23e1cadc578604d29169a4cb70bb89934dd10db50921a4ce40cf47a4f2739d57`.

- Clean analysis at `cc16eda`: files=297, unreadable=0, functions=4840,
  loc=104332, maintainability-avg=55.402, queue=944 (338 critical / 606
  warning), lints=77 (new-or-worse warning/error=0, new-info=0), duplicate
  families=129, duplicate-top-level-defs=0.
- Queue delta vs previous baseline (`5c3e2f0`): fixed=1, improved=0, worse=0,
  new=0, unchanged=944, not-analyzed=0. The fixed entry is
  `sensorimotor.runtime/next-agenda` after extracting its concern/resolution
  helpers. Review-4 refactors stayed under thresholds: no new critical or
  warning entries, no worsened existing scores.
- Lint delta: **new-or-worse warning/error = 0**, new-info=0, fixed=0.
  Duplicate-family delta: **new=0**, fixed=0, unchanged=129;
  duplicate-top-level-defs=0. New helpers for semi-Markov merge/lookup,
  habitual incremental weight rows and boundary validation, agenda floor
  expiry/curiosity lifecycle, and EFE beam result/order were kept small with
  no duplicate families; habitual perf/no-full-scan checks remain opt-in under
  `HOLON_PERF_ASSERT=1`.
- New behavior reviewed: `semimarkov/observe-option` decays existing
  failure/damage rows with `:forget` (`sf8.1`); `merge-models` deterministically
  unions/caps/reindexes/prunes state options and rows/portals while merging
  retained counts (`sf8.2`); agenda below-floor expiry covers pending and
  active while deferred/blocked stay protected and runtime resolves stale
  curiosity (`sf8.3`); terminal soft reset clears `:prev-need-values {}`
  (`sf8.4`); EFE continuation strips root intrinsic bonus (`sf8.5`); habitual
  learn updates only traced weight entries inline with validate/snapshot/
  restore boundaries (`sf8.6`). Engine defaults and Doom tuning/adoption
  artifacts are unchanged; accepted v5/v5-post-remediation/tuning-r1 and
  parked S1b-2 results are untouched.
- Clean-archive verification at `cc16eda` with refreshed baseline: engine
  **781 tests / 202,303 assertions**, bench **42 / 2,832**, Doom unit
  **88 / 3,672**, Doom+sidecar **98 / 3,714**, quality selftest **15 / 76**,
  clean quality gate PASS with zero deltas, C0 PASS 20/20 with
  `summary.edn`, `rows.edn`, `calibration.edn` byte-identical (SHA-256
  `e13be9b2...`, `57600413...`, `f496e54e...`). Only `perf.edn` timing
  varies.

## Previous baseline: refreshed from clean commit `5c3e2f0` (2026-12-19)

Refreshed from a clean archive of commit `5c3e2f0` (review-3 batch: agenda
aging, sparse habitual TD updates, opt-in focus gating, TM-burst curiosity
attribution timing, terminal soft reset, grounded state resolution,
grounding/curiosity/spatial-pooler edge fixes, and conjugate import-layout/
quality cleanup) using `jolt -M:quality baseline` with pinned jolt-metrics
v0.9.0 and the deterministic static profile (`:git false :abstractions false`).
The baseline was generated in the clean archive (`git archive 5c3e2f0`
extracted outside the working tree) and copied back unchanged; no dirty or
uncommitted files were involved and no source code was changed for the
baseline refresh. The refreshed `quality/metrics-baseline.edn` SHA-256 is
`a33be636c65b32737f78cd990e731af03ca5dfbcf4d0e9290647f828d591cc11`.

- Clean analysis at `5c3e2f0`: files=297, unreadable=0, functions=4808,
  loc=103846, maintainability-avg=55.388, queue=945 (338 critical / 607
  warning), lints=77 (new-or-worse warning/error=0, new-info=0), duplicate
  families=129, duplicate-top-level-defs=0.
- Queue delta vs previous baseline (`cd509cd`): fixed=1, improved=6, worse=0,
  new=0, unchanged=939, not-analyzed=0. `agent.grounding/merge-states` is
  fixed (self-merge short-circuit plus extracted state-count helpers); the
  six improvements are `agent.q` sparse-table helpers (trace-map conversion,
  cap, decay/add/update group sparse). No new critical or warning entries.
- Lint delta: **new-or-worse warning/error = 0**, new-info=0, fixed=0.
  Duplicate-family delta: **new=0**, fixed=0, unchanged=129;
  duplicate-top-level-defs=0. Shared conjugate helpers moved from
  `agent.conjugate` to `holon.canonical` (fixing region->agent import layout
  violations); semi-Markov validation/duration split and grounding/curiosity/
  habitual helpers refactored to stay under queue thresholds without
  baselining new entries or duplicates; habitual sparse index validation now
  rejects non-integer action/feature keys before coercion.
- New behavior reviewed: agenda aging only lifts pending concerns and resets
  on activation/demotion; habitual learner keeps EDN-safe sparse
  weights/traces with Watkins Q(lambda) updates and all-negative max handling;
  focus gating is opt-in and matches explicit block/namespace focus without
  filtering unrelated modalities; curiosity TM-burst error is attributed at
  activation to the previous key/action with explicit prediction errors
  preserving current-key semantics; terminal steps soft-reset TM/attention
  episode state and pending context while preserving learned state; grounded
  state resolves before EFE planning; grounding self-merge, bounded curiosity
  LRU ordering and spatial-pooler `:seg-last-used` validation are covered.
  Hierarchy remains paused after `holon-e7h.1`/`.2` pending explicit sign-off;
  engine defaults and Doom tuning/adoption artifacts are unchanged, and
  accepted v5/v5-post-remediation/tuning-r1 and parked S1b-2 results are
  untouched.
- Clean-archive verification at `5c3e2f0` with refreshed baseline: engine
  **774 tests / 202,249 assertions**, bench **42 / 2,832**, Doom unit
  **88 / 3,672**, Doom+sidecar **98 / 3,714**, quality selftest **15 / 76**,
  clean quality gate PASS with zero deltas, C0 PASS 20/20 with
  `summary.edn`, `rows.edn`, `calibration.edn` byte-identical (SHA-256
  `e13be9b2...`, `57600413...`, `f496e54e...`). Only `perf.edn` timing
  varies.

## Previous baseline: refreshed from clean commit `cd509cd` (2026-12-20)

Refreshed from a clean archive of commit `cd509cd` (review-2 batch:
closed-loop timing/integration fixes, runtime validation/canonicalization
gating, connections segment free list, docs updates and quality cleanup)
using `jolt -M:quality baseline` with pinned jolt-metrics v0.9.0 and the
deterministic static profile (`:git false :abstractions false`). The baseline
was generated in the clean archive (`git archive cd509cd` extracted outside
the working tree) and copied back unchanged; no dirty or uncommitted files
were involved and no source code was changed for the baseline refresh.

- Clean analysis at `cd509cd`: files=293, unreadable=0, functions=4656,
  loc=101806, maintainability-avg=55.281, queue=946 (338 critical / 608
  warning), lints=77 (new-or-worse warning/error=0, new-info=0), duplicate
  families=129, duplicate-top-level-defs=0.
- Queue delta vs previous baseline (`0407355`): fixed=2, improved=1,
  worse=36, new=12, unchanged=897, not-analyzed=0. All 12 new entries are
  warning-level helpers extracted for review-2 code: `agent.q`
  `decay-trace-table`, `add-active-traces`, `update-group-sparse!`,
  `trace-map->table`, `table->trace-map`; `columns.connections`
  `rebuild-cell-links!`, `destroy-linked-dead!`, `linked-cell-segments`,
  `add-linked-cell`, `destroy-cell-chain!`; `sensorimotor/encode-observation`;
  and `agent.habitual/validate-learn-args`. No new critical queue entries.
  The 36 worse entries are the expected review-2 behavior/edge growth:
  `runtime/{step,standard-decision,standard-learn}` (TM action timing,
  arbiter/drive/attention wiring, deferred habitual TD and validation/feature
  reuse), `decision/resolve-proposal-weights` (absent-proposal zero-weight
  normalization), `grounding/{merge-states,encode-outcome}` (retired
  row/column collapse and deterministic outcome encoding), plus file line
  counts for runtime/connections/TM and small reach/line metric shifts across
  TM/connections/arbiter/goals/q as those helpers gained callers.
- Quality cleanup before refresh: fixed new lint warnings (redundant lets,
  missing-paren inline deftest) and two duplicate families (`check-need-values!`
  vs `check-prev-need-values!` consolidated into one helper; runtime
  `snapshot`/`restore` share one state-cloning helper); no duplicate families
  added, no new duplicate top-level defs, and the old
  `head-confidence`/`channel-head-confidence` duplicate was fixed. The
  runtime curiosity test's missing paren was closed, which also exposed and
  fixed a reversed focus-gating subset assertion; lint CI's `type-mismatch`
  error in `grounding/nearest-state` was fixed with `compare`.
- New behavior reviewed: sensorimotor runtime TM `activate-step` pre-decision /
  `depolarize-step` post-decision via `:efference-copy`, deferred habitual TD
  with terminal flush/trace clearing and Watkins cuts, arbiter observe/drive
  reduction/attention goals wiring, agenda waiting-age preservation across
  recurring refresh plus per-id cooldowns/capacity/log fixes, grounding
  changed-need/event/stable-bin outcome mapping and registry/merge bounds,
  stable/bounded curiosity keys and TM burst error fallback, graded drive
  lanes and focus gating with need-to-drive block mapping, skill terminal
  window flush and default reward weight, EFE intrinsic weight separated from
  cost weight and region-id transition keying, TM multi-group action/sensory
  synapse budget, absent-proposal weight normalization, multi-slot region
  heads and legacy SP decode defaults, runtime validation gating/canonical
  observation reuse, and connections segment free list/per-cell links with
  checkpoint and legacy-decode support. Engine defaults and Doom
  mapping/tuning/adoption artifacts are unchanged; accepted v5,
  v5-post-remediation, tuning-r1 and parked S1b-2 files are untouched.
- Clean-archive verification at `cd509cd` with refreshed baseline: engine
  **760 tests / 202,110 assertions**, bench **42 / 2,832**, Doom unit
  **88 / 3,672**, Doom+sidecar **98 / 3,714**, quality selftest **15 / 76**,
  clean quality gate PASS with zero deltas, C0 PASS 20/20 with
  `summary.edn`, `rows.edn`, `calibration.edn` byte-identical (SHA-256
  `e13be9b2...`, `57600413...`, `f496e54e...`). Only `perf.edn` timing
  varies.

## Previous baseline: refreshed from clean commit `0407355` (2026-12-19)

Refreshed from a clean archive of commit `0407355` (holon-rfn Doom adapter,
separate rfn protocol/results, drive-feature joint SDR lane fix, scope
observation negative-reward clamp and shared EDN shard reader) using
`jolt -M:quality baseline` with pinned jolt-metrics v0.9.0 and the
deterministic static profile (`:git false :abstractions false`). No dirty or
uncommitted files were involved and no source code was changed for the
baseline refresh.

- Clean analysis at `0407355`: files=293, unreadable=0, functions=4565,
  loc=99735, maintainability-avg=55.263, queue=936 (335 critical / 601
  warning), lints=77 (new-or-worse warning/error=0, new-info=0), duplicate
  families=130, duplicate-top-level-defs=0.
- Queue delta vs previous baseline (`c4406ca`): fixed=0, improved=0, worse=216,
  new=14, unchanged=706, not-analyzed=0. The 14 new entries are the new Doom
  adapter/evaluation helpers: critical `doom.sensorimotor/env-spec`,
  `initial-states` and `doom.rfn-eval/aggregate`; warning-level
  `doom.rfn-eval/{compare-frozen, -main, accumulate-step, measure-latency,
  episode-diagnostics, aggregate-runtime-diagnostics, report-md, run-episode}`,
  `doom.sensorimotor/{initial-regions, runtime-config}` and the engine helper
  `holon.sensorimotor.runtime/drive-feature-block-bits`. The 216 worse
  entries are reach/fan-in graph metric shifts from the new Doom adapter/eval
  namespaces requiring the unified runtime/scope/lattice/region/agent graph,
  plus the two small engine bug fixes; no defaults or accepted artifacts
  changed. No new/worse warning/error lints, no new info lints, no new
  duplicate families (the temporary read-shards duplicate was consolidated
  into shared `read-edn-dir` before refresh), no duplicate top-level defs.
- New behavior reviewed: `doom.sensorimotor` maps Doom classified
  observations into the generic tiled visual adapter and unified runtime
  loop (shared multi-group action space, SP/TM/scope/regions/grounding
  decisions, agenda/curiosity/credit/skill integration) with all Doom
  mapping under `demos/doom`; `doom.rfn-eval` provides shard/aggregate/
  latency commands and compares against frozen v5 controls without modifying
  accepted v5/tuning artifacts or defaults. The pre-registered controlled
  900-episode rfn run is honestly recorded as non-adopted in
  `demos/doom/RFN-PREREGISTRATION.md`, `demos/doom/results/rfn/` and
  `docs/DOOM-RESULTS.md`. Engine fixes: drive-feature joint SDR lane
  activation precedence and clamping the default scope observation at zero
  for negative env rewards; both have regression tests. Demo tests now
  include toy-session adapter/runtime wiring and a sidecar one-episode smoke.
- Clean-archive verification at `0407355` with refreshed baseline: engine
  **722 tests / 201,873 assertions**, bench **42 / 2,832**, Doom unit
  **88 / 3,672**, Doom+sidecar **98 / 3,714**, quality selftest **15 / 76**,
  clean quality gate PASS with zero deltas, C0 PASS 20/20 with
  `summary.edn`, `rows.edn`, `calibration.edn` byte-identical (quiet rerun;
  concurrent heavy test load tripped the singleton timing row). The committed
  rfn artifacts reproduce from the committed shards and arm source at
  `fd11887`; only latency timings vary.

## Previous baseline: refreshed from clean commit `c4406ca` (2026-12-19)

Refreshed from a clean archive of commit `c4406ca` (unified sensorimotor
integration: short-term skill learner from `ad5417f` plus runtime/decision/
credit integration) using `jolt -M:quality baseline` with pinned
jolt-metrics v0.9.0 and the deterministic static profile (`:git false
:abstractions false`). No dirty/uncommitted files were involved and no
source code was changed for the baseline refresh.

- Clean analysis at `c4406ca`: files=290, unreadable=0, functions=4512,
  loc=98699, maintainability-avg=55.277, queue=922 (332 critical / 590
  warning), lints=77 (new-or-worse warning/error=0, new-info=0), duplicate
  families=130, duplicate-top-level-defs=0.
- Queue delta vs previous baseline (`f1ead8d`): fixed=0, improved=1, worse=7,
  new=4, unchanged=910, not-analyzed=0. The 4 new entries are warning-level
  helpers extracted during integration refactors (`next-agenda`,
  `update-grounding`, `compose-channel-normalized`,
  `resolve-proposal-weights`). The 7 worse entries are existing functions
  affected by new integration call edges/added logic: critical
  `standard-decision` 1.30->5.20 and `update-agenda` 10.0->13.00 (reach),
  warning `make-credit` 1.86->3.72, `decide` 1.35->2.70, `drive-features`
  2.00->2.48, `encode-outcome` 1.00->1.30 and `drive` 1.94->1.96. No
  new/worse warning/error lints, no new info lints, no new duplicate families
  (130 unchanged), no duplicate top-level defs.
- New behavior reviewed: `holon.agent.skill` pure persistent short-term
  outcome tables (cue/action/horizon/delay, calibration, arbitration,
  validated EDN snapshots) from PR #2, with PR #1 research wrappers/scripts/
  results kept out of main. Optional runtime config blocks wire
  `goals/drive-features`, `holon.agent.agenda`, `holon.agent.curiosity`,
  `holon.agent.grounding` and skill tables into one sensorimotor state/loop
  (validated optional schema keys, snapshot/restore/reset, derived telemetry).
  Curiosity novelty/learning-progress enters EFE as a bounded intrinsic term
  before selection and credit as a logged channel gated by critical total
  drive; env reward, drive reduction, feedback and curiosity channels compose
  once through `credit/compose` before habitual value learning. Decision
  proposal combination accepts a skill proposal with temperature-scaled
  softmax weights. Synthetic full-loop tests cover critical-health gating,
  ammo/curiosity promotion, noisy-TV decay/non-hijack, single snapshot/replay
  equality and skill proposal arbitration. Default-off when not configured;
  `src/holon` remains domain-generic; accepted Doom/tuning artifacts
  untouched. All non-helper changes were split into small helpers to avoid
  new critical queue entries and rebased/validated tests.
- Clean-archive verification at `c4406ca` (with refreshed baseline): engine
  **720 tests / 201,868 assertions**, bench **42 / 2,832**, Doom unit
  **85 / 3,633**, Doom+sidecar **94 / 3,669**, quality selftest **15 / 76**,
  clean quality gate PASS with zero deltas, C0 PASS 20/20 with
  `summary.edn`, `rows.edn`, `calibration.edn` byte-identical and only
  `perf.edn` timing varying.

## Previous baseline: refreshed from clean commit `f1ead8d` (2026-12-19)

Refreshed from a clean archive of commit `f1ead8d` (architecture follow-up
batch: multi-bit action SDRs, visual channel blocks/overlapping tile codes,
belief row-wise forgetting/shock scoping, decision option-value separation,
Dirichlet parameter novelty/beam EFE, temperature proposal combination,
normalized Q(lambda) habitual, agenda/drive/curiosity/grounding modules and
test registration) using `jolt -M:quality baseline` with pinned
jolt-metrics v0.9.0 and the deterministic static profile (`:git false
:abstractions false`). No dirty/uncommitted files were involved and no
source code was changed for the baseline refresh.

- Clean analysis at `f1ead8d`: files=288, unreadable=0, functions=4446,
  loc=97621, maintainability-avg=55.232, queue=918 (delta +15: 17 new, 2
  removed), lints=77 (19 aggregated baseline rule groups, new-or-worse
  warning/error=0, new-info=0), duplicate families=130 (+1), duplicate
  top-level defs=0.
- New queue entries: `visual/adapter`, `visual/observe-frame`,
  `visual/visual-blocks`, `visual/decode-tile-block`, `visual/validate-opts`,
  `sensorimotor/decode-action-sdr`, `efe/step-efe-prepared`,
  `efe/beam-best-continuation`, `efe/dirichlet-row-novelty`,
  `region.decision/observe-channel-values`, `region.decision/observe-option-value`,
  `region.belief/shock-discount-action-model-row`, `habitual/propose`,
  `goals/drive-features`, `grounding/encode-outcome`, `grounding/merge-states`,
  `agenda/update-agenda`; removed `efe/best-continuation` and
  `efe/select-action`. One new duplicate family was recorded:
  `region.decision/head-confidence` vs `channel-head-confidence`.
- New behavior reviewed: shared multi-bit action SDR blocks (default 12
  bits/action), generic channel `mean/contrast/change` visual blocks with
  sliding-window tile codes, per-row belief forgetting/shock discounting,
  separated channel/option decision values, Dirichlet parameter novelty and
  bounded beam search, temperature-scaled proposal softmax, normalized sparse
  Q(lambda) habitual learner with bounded traces/epsilon exploration and
  mixed-radix multi-group joint actions, deterministic ranked priority agenda,
  explicit homeostatic drive features, bounded count/learning-progress
  curiosity with critical-drive gating, and dynamic grounding registry/
  outcome schema/preference bridge. Clean-archive verification at this
  batch's source: engine **717 tests / 201,819 assertions**, bench
  **42 / 2,832**, Doom unit **85 / 3,633**, Doom+sidecar **94 / 3,669**,
  quality selftest **15 / 76**; accepted Doom/tuning artifacts untouched.

## Previous baseline: refreshed from clean commit `1489579` (2026-12-19)

Refreshed from a clean archive of commit `1489579` (`holon-xlq` generic
sensorimotor loop runtime wrapper batch) using `jolt -M:quality baseline` with
pinned jolt-metrics v0.9.0 and the deterministic static profile (`:git false
:abstractions false`). No dirty/uncommitted files were involved and no source
code was changed for the baseline refresh.

- Clean analysis at `1489579`: files=282, unreadable=0, functions=4369,
  loc=95967, maintainability-avg=55.326, queue=903 (330 critical / 573
  warning), lints=77 (new-or-worse warning/error=0, new-info=0), duplicate
  families=129, duplicate-top-level-defs=0.
- Queue delta vs previous baseline (`10acb21` / `5200388`): fixed=0,
  improved=0, worse=150, new=9, unchanged=744, not-analyzed=0. The 9 new
  entries are the new generic runtime file/functions (`step`, `make-runtime`,
  `standard-collaborators` critical; `derive-telemetry`, `default-region-event`,
  `encode-observation`, `standard-learn`, `standard-decision`,
  `holon.sensorimotor.runtime` file warning). The 150 worse entries are
  reach/graph metric shifts across existing engine components now called from
  the generic runtime; no changed runtime behavior there beyond the wrapper.
  No new/worse warning/error lints, no new info lints, no new duplicate
  families, no duplicate top-level defs.
- New behavior reviewed: `holon.sensorimotor.runtime` provides
  `make-runtime` (adapters/pipeline + env callbacks + shared descriptors +
  initial stage states + standard collaborator overrides), `step`/`advance`,
  whole-loop `snapshot`/`restore`/`reset`, and state-derived `telemetry`
  over schema-v1 state. Standard collaborators reuse SP/TM/scope/region/
  decision/habitual/arbiter/attention/credit; synthetic runtime tests cover
  deterministic step/advance, stage updates, overrides, snapshot/restore,
  reset isolation and error cases. Kept domain-free; no existing defaults
  change.
- Clean-archive verification at this baseline commit: engine **699 tests /
  201,679 assertions**, bench **42 / 2,832**, Doom unit **85 / 3,633**,
  Doom+sidecar **94 / 3,669**, quality selftest **15 / 76**, clean quality
  PASS zero deltas, C0 PASS 20/20 with deterministic artifacts byte-identical
  (only `perf.edn` timing varies).

## Previous baseline: refreshed from clean commit `10acb21` (2026-12-19)

Refreshed from a clean archive of commit `10acb21` (`holon-tu2`
action-conditioned belief + recursive EFE/habitual arbitration and full
sensorimotor slice batch) using `jolt -M:quality baseline` with pinned
jolt-metrics v0.9.0 and the deterministic static profile (`:git false
:abstractions false`). No dirty or uncommitted files were involved and no
source code was changed for the baseline refresh.

- Clean analysis at `10acb21`: files=280, unreadable=0, functions=4336,
  loc=95090, maintainability-avg=55.375, queue=894 (327 critical / 567
  warning), lints=77 (new-or-worse warning/error=0, new-info=0), duplicate
  families=129, duplicate-top-level-defs=0.
- Queue delta vs previous baseline (`dc2a5bb` / `68cc36d`): fixed=0,
  improved=0, worse=3, new=13, unchanged=878, not-analyzed=0. The 13 new
  entries are the opt-in EFE/habitual/belief helpers: critical
  `rollout`, `step-efe` and `combine-proposals`; warning-level
  `action-model-update`, `proposal-score-map`, `best-continuation`, `learn`,
  `make-action-model`, `select-action`, `arbiter-proposal`, `apply-efe`,
  `decide` and `make-habitual`. The 3 worse entries are existing
  arbiter/preference graph metric shifts (`holon.agent.arbiter/select` ->
  18.94, `holon.agent.preference/info-gain` -> 4.50,
  `holon.agent.arbiter/sparse-features` -> 1.74) from the new call edges;
  no runtime behavior changed there. No new/worse warning/error lints, no new
  info lints, no new duplicate families, and no duplicate top-level defs
  (action belief matrix/likelihood duplication was consolidated).
- New behavior reviewed: opt-in region action-conditioned belief model
  `P(s',o|s,a)` with forgetting and shock discounting (absent from state
  unless requested), recursive 2-5 step EFE rollout with latent-state
  risk/ambiguity/info-gain decomposition plus posterior-payoff fallback
  labels, decision-head EFE updates with real scored candidates, uncertainty-
  gated EFE/habitual/arbiter proposal combination over one shared action-space
  action, EDN-safe habitual actor-critic and joint SDR composition, whole-loop
  snapshot/restore helpers with object-array deep copy isolation, and the
  full non-Doom closed-loop slice including env act/learn/credit/attention/
  telemetry snapshot restore and deterministic reset replay. No existing
  engine defaults change; all new abstractions are domain-generic and
  default-off.
- Clean-archive verification at `5200388` (baseline refresh commit; source
  changes in `10acb21`): engine **689 tests / 201,553 assertions**, bench
  **42 / 2,832**, Doom unit **85 / 3,633**, Doom+sidecar **94 / 3,669** — all
  green; `jolt -M:quality selftest` **15 / 76**; clean quality gate PASS with
  zero deltas; C0 PASS 20/20 with `summary.edn`, `rows.edn` and
  `calibration.edn` byte-identical (only `perf.edn` timing varied: singleton
  median **0.099 ms**, p99 **0.237 ms**; epoch median **0.253 ms**, p99
  **0.494 ms**). `holon-rfn` unified Doom wiring/evaluation remains deferred
  until architecture review; tuning-r1 stays archived as the pre-fix
  baseline.

## Previous baseline: refreshed from clean commit `dc2a5bb` (2026-12-19)

Refreshed from a clean archive of commit `dc2a5bb` (`holon-hmf` lattice,
scope, unified, region belief/decision, arbiter and spatial.online glue batch)
using `jolt -M:quality baseline` with pinned jolt-metrics v0.9.0 and the
deterministic static profile (`:git false :abstractions false`). No dirty or
uncommitted files were involved and no source code was changed for the
baseline refresh.

- Clean analysis at `dc2a5bb`: files=275, unreadable=0, functions=4261,
  loc=93173, maintainability-avg=55.444, queue=881 (324 critical / 557
  warning), lints=77 (new-or-worse warning/error=0, new-info=0), duplicate
  families=129, duplicate-top-level-defs=0.
- Queue delta vs previous baseline (`6ee993e`): fixed=0, improved=2, worse=14,
  new=12, unchanged=853, not-analyzed=0. The `2` improved are existing
  functions relieved by the arbiter/region fast paths. The `14` worse entries
  are existing lattice/region/arbiter functions whose reach/fan-in graph
  metrics shifted from new call edges. The `12` new entries are the reviewed
  new helpers from this batch: `calibrate-and-update-node-legacy`,
  `calibrate-and-update-node-decayed` and `observe-values` (critical complex
  calibration/decision paths), plus warning-level `observe-predict-sparse!`,
  `observe-predict-node!`, `observe-predict!`, `observe-action-update!`,
  `action-decision-evidence`, `action-transition`, `policy-transition`,
  `forget-node` and `sparse-features`. No new/worse warning/error lints, no
  new info lints, no new duplicate families, and no duplicate top-level defs.
- New behavior reviewed: perceptual lattice observation mode (scope runtime
  no longer zero-fills sibling scopes); unified scope discovery consumes
  spatial-pooler columns and lattice forecasts default to 64 Monte Carlo
  draws per sweep (`:forecast-sims-per-sweep`); region belief exponential
  forgetting and CUSUM shock discounting (intentional state defaults
  `:belief-forget 0.99`, `:belief-shock-discount 0.25`, with explicit `1.0`
  additive opt-out preserving the v1 contract), per-region decision-head
  option-value updates from belief/action evidence, and split-counter survivor
  clearing; action-conditioned lattice transition/multiplication groundwork
  (`:action-count` default 0 off) with store round-trip; consistent lazy
  posterior-mean decay in the sparse arbiter; and copy-on-write
  `spatial.online/step` buffers with unchanged snapshot/replay semantics.
- Clean-archive verification at `68cc36d` (source changes in `dc2a5bb`): engine **682 tests / 201,433
  assertions**, bench **42 / 2,832**, Doom unit **85 / 3,633**, Doom+sidecar
  **94 / 3,669** — all green; `jolt -M:quality selftest` **15 / 76**; clean
  quality gate after baseline refresh PASS with zero deltas; C0 PASS 20/20
  with `summary.edn`, `rows.edn` and `calibration.edn` byte-identical (only
  `perf.edn` timing varied: singleton median **0.095 ms**, p99 **0.211 ms**;
  epoch median **0.249 ms**, p99 **0.490 ms**). `holon-xlq` synthetic slices
  add SP active-column activation, perceptual scope/lattice observation with
  action-conditioned transition/forecast and snapshot restore, region belief
  forgetting/shock discounting, decision-head updates and region checkpoint
  restore. Doom tuning/evaluation remains deferred.

## Current baseline: refreshed from clean commit `a17f92f` (2026-12-19)

Refreshed from a clean archive of commit `a17f92f` (holon-bwo
action-conditioned TM/efference-copy + HTM/SP safety defaults batch) using
`jolt metrics-baseline` with pinned jolt-metrics v0.9.0 and the deterministic
static profile (`:git false :abstractions false`). No dirty or uncommitted
files were involved and no source code was changed for the baseline refresh.

- Clean analysis at `a17f92f`: files=275, unreadable=0, functions=4218,
  loc=91704, maintainability-avg=55.503, queue=869 (320 critical / 549
  warning), lints=77 (new-or-worse warning/error=0), duplicate families=129,
  duplicate-top-level-defs=0.
- Queue delta vs previous baseline (`5f95418` lineage incl. d50/xlq/d53969b):
  fixed=1, improved=2, worse=33, new=0, unchanged=834, not-analyzed=0. The
  33 worse entries are existing connections/TM functions whose reach/fan-in
  graph metrics shifted from the new segment-LRU, action-conditioning and
  checkpoint call edges (plus new helper call edges); no new queue entries
  and no new/worse lints or duplicate families. The new action/TM/LRU/SP
  helpers were split into small functions and the connections file remained
  below the file-lines threshold.
- New behavior reviewed: action-conditioned sequence/pair TM APIs with
  efference-copy SDRs, nonzero gentle predicted-segment decrement (0.01),
  bounded max-synapses-per-segment (64), per-cell max-segments-per-cell LRU
  cap (64) with slot recycling, grow-one out-of-range candidate fix, and
  gentle SP homeostatic/grow defaults (boost/adjust/float 0.02, proximal
  grow? true). Default changes are intentional and covered by updated/new
  tests; Doom tuning/evaluation remains deferred (tuning-r1 is pre-fix only).
- Clean-archive verification at `a17f92f`: engine **665 tests / 201,260
  assertions**, bench **42 / 2,832**, Doom unit **85 / 3,633**, Doom+sidecar
  **94 / 3,669** — all green; `jolt quality` after refresh passes with zero
  deltas; quality selftest 15/76; C0 PASS with byte-identical
  summary/rows/calibration. `holon-xlq` synthetic slice advances alongside
  this batch (shared descriptors + action-conditioned TM stage tests).

## Previous baseline: refreshed from clean commit `5f95418` (2026-12-19)

Refreshed from a clean archive of commit `5f95418` (audit fix batch:
within-block noise floor + explicit override + finite rewards, SP/RL
capacity guards, deep nested-snapshot pooling, sweep finite/common-seed
comparisons and fallback key, report attention-local cleanup and regenerated
artifacts) using `jolt metrics-baseline` with pinned jolt-metrics v0.9.0 and
the deterministic static profile (`:git false :abstractions false`). No dirty
or uncommitted files were involved and no source code was changed for the
baseline refresh.

- Clean analysis at `5f95418`: files=265, unreadable=0, functions=3952,
  loc=88327, maintainability-avg=55.263, queue=870 (321 critical / 549
  warning), lints=77 (new-or-worse warning/error=0), duplicate families=129,
  duplicate-top-level-defs=0.
- Queue delta vs previous baseline `ff5a78f` / source `949774c`: fixed=0,
  improved=1, worse=0, new=1, unchanged=868, not-analyzed=0. The only new
  entry is `deep-pool-values` (critical; recursive nested snapshot numeric
  average / boolean OR used by `pool-episode-rows` to preserve all-seed
  capacity state). No new lint warnings or duplicate families; one prior
  entry improved.
- Lint delta: **new-or-worse warning/error = 0**, new-info=0, fixed=0.
  Duplicate-family delta: **new=0**, fixed=0, unchanged=129;
  duplicate-top-level-defs=0.

Review disposition:

- Diagnostics correctness fixes: pooled within-block standard error replaces
  self-inflating across-block noise so noiseless slopes classify improving and
  clean post-peak collapse classifies peaked-declining; explicit non-negative
  finite `:noise` override honored; NaN/Inf filtered. SP over-capacity no
  longer double-counts never-active as stalled; absent q/value RL layers no
  longer emit phantom headroom; qa-only saturation stays saturated. Deep
  pooling retains all seeds' nested snapshot saturation/pressure via numeric
  averaging + boolean OR. Sweep ignores NaN/Inf, returns nil per-seed means
  when no finite observations exist (paired comparisons use common seeds), and
  fallback snapshot keys use `(or (:kind tele) :temporal-memory)`. Report
  attention local removed.
- Clean-archive verification at `5f95418`: engine **613 tests / 200,415
  assertions**, bench **41 / 2,827**, Doom unit **84 / 3,629**, Doom+sidecar
  **93 / 3,665** — all green; C0 PASS (Revision 3, all 20 checks true;
  `summary.edn`, `rows.edn`, `calibration.edn` byte-identical; `perf.edn`
  timing varies); v5 aggregate rerun byte-identical; synthetic sweep
  deterministic ignoring timing; pdt shards/summary unchanged.
- Future changes fail on any new duplicate family or duplicate top-level
  definition, any new/worse warning/error lint, and any new/worse queue entry
  relative to this reviewed baseline.

## Previous baseline: refreshed from clean commit `949774c` (2026-12-19)

Refreshed from a clean archive of commit `949774c` (user-approved
learning-health diagnostics batch plus multi-seed episode-index pooling)
using `jolt metrics-baseline` with pinned jolt-metrics v0.9.0 and the
deterministic static profile (`:git false :abstractions false`). No dirty or
uncommitted files were involved and no source code was changed for the
baseline refresh.

- Clean analysis at `949774c`: files=265, unreadable=0, functions=3943,
  loc=88081, maintainability-avg=55.258, queue=869 (320 critical / 549
  warning), lints=77 (new-or-worse warning/error=0), duplicate families=129,
  duplicate-top-level-defs=0.
- Queue delta vs previous baseline `846b349` / source `56799cb`: fixed=0,
  improved=0, worse=5, new=11, unchanged=853, not-analyzed=0.
- New queue entries (11): the learning-health diagnostics layer
  (`progress-diagnostics`, `pool-episode-rows`, `learning-series`,
  `capacity-diagnostics`, `capacity-observation`, `learning-recommendation`,
  `indicator->observation`, `learning-diagnostics`), report rendering
  (`learning-health-charts`, `learning-health-section`) and the adapter
  telemetry file crossing the file-lines warning threshold. Worse entries
  include `v5-report-runs` (attaching diagnostics with capacity observations
  from per-shard summaries); other small shifts are reach/fan-out from the
  new helpers.
- Lint delta: **new-or-worse warning/error = 0**, new-info=0, fixed=0.
  Duplicate-family delta: **new=0**, fixed=0, unchanged=129;
  duplicate-top-level-defs=0.

Review disposition:

- Learning-health diagnostics are generic/read-only/default-off in
  `src/holon` (domain-free; layout guard green), schema-version 1 and
  EDN/JSON-safe. Progress uses noise-scaled block/rolling thresholds and
  patience; capacity uses sustained recent-window rates reusing
  capacity-indicators semantics; recommendations are informational and never
  adjust defaults. Multi-seed rows pool by episode index to align resets;
  per-trial Doom records keep per-seed diagnostics. Reports render diagnostics
  status/reasons/charts only when present (existing reports unchanged).
- Clean-archive verification at `949774c`: engine **607 tests / 200,357
  assertions**, bench **41 / 2,827**, Doom unit **84 / 3,629**, Doom+sidecar
  **93 / 3,665** — all green; C0 PASS (Revision 3, all 20 checks true;
  `summary.edn`, `rows.edn`, `calibration.edn` byte-identical; `perf.edn`
  timing varies); v5 aggregate rerun byte-identical to committed
  summary/jsonl/report; synthetic sweep deterministic ignoring timing; example
  data reproducible ignoring timing fields.
- Future changes fail on any new duplicate family or duplicate top-level
  definition, any new/worse warning/error lint, and any new/worse queue entry
  relative to this reviewed baseline.

## Previous baseline: refreshed from clean commit `56799cb` (2026-12-19)

Refreshed from a clean archive of commit `56799cb` (audit fix batch: sweep
heterogeneous metrics/seeds, engine Q occupancy bars, report guards, engine
spatial/GLA hygiene) using `jolt metrics-baseline` with pinned jolt-metrics
v0.9.0 and the deterministic static profile (`:git false :abstractions false`).
No dirty or uncommitted files were involved and no source code was changed
for the baseline refresh.

- Clean analysis at `56799cb`: files=265, unreadable=0, functions=3917,
  loc=87173, maintainability-avg=55.273, queue=858 (314 critical / 544
  warning), lints=77 (new-or-worse warning/error=0), duplicate families=129,
  duplicate-top-level-defs=0.
- Queue delta vs previous baseline `a10b6f1` / source `d886012`: fixed=0,
  improved=0, worse=3, new=0, unchanged=855, not-analyzed=0.
- Worse entries (3): `q-occupancy-bars` 1.48->7.38 (engine group capacity
  fallback and nested/module occupancy resolution), `summarize-sweep`
  8.53->11.37 (derived default seeds and empty paired-CI handling) and
  `snapshot-section` 4.35->5.80 (trace-bar data computed before rendering to
  avoid empty attention-only charts). These are explicit correctness fixes for
  reviewed audit findings; no new lint warnings or duplicate families were
  introduced (engine hygiene/spatial/GLA fixes reduced/removed dead locals and
  dummies without metric regressions).
- Lint delta: **new-or-worse warning/error = 0**, new-info=0, fixed=0.
  Duplicate-family delta: **new=0**, fixed=0, unchanged=129;
  duplicate-top-level-defs=0.

Review disposition:

- Sweep/report/telemetry fixes: numeric-only mean/sd for heterogeneous metric
  sets, deterministic seed derivation and non-vacuous paired CIs, engine
  q-snapshot per-group cap/occupancy with report capacity fallbacks, telemetry
  kind-aware fallback snapshot keying, and attention-only trace-bar guard.
- Engine hygiene/spatial/GLA fixes: unused region make-state locals removed,
  stray `^:private` metadata removed from local `B` in `materialize-cache`,
  zero-SWA workspace dummies use shared empty typed parameter arrays (no tiny
  unused ring/bias allocations), `assign-nearest-free-idx` terminates on full
  occupancy returning raw index, and online `restore` uses resolution-table
  `M` consistently for occ/state while rejecting mismatched checkpoint `:M`.
- Clean-archive verification at `56799cb`: engine **601 tests / 200,281
  assertions**, bench **41 / 2,827**, Doom unit **82 / 3,606**, Doom+sidecar
  **91 / 3,642** — all green; C0 PASS (Revision 3, all 20 checks true;
  `summary.edn`, `rows.edn`, `calibration.edn` byte-identical; `perf.edn`
  timing varies); v5 aggregate rerun byte-identical to committed
  summary/jsonl/report; synthetic sweep deterministic ignoring timing;
  example data reproducible ignoring timing fields.
- Future changes fail on any new duplicate family or duplicate top-level
  definition, any new/worse warning/error lint, and any new/worse queue entry
  relative to this reviewed baseline.

## Previous baseline: refreshed from clean commit `d886012` (2026-12-19)

Refreshed from a clean archive of commit `d886012` (telemetry/quantile/
capacity/sweep/v5 aggregation fixes on top of the prior baseline source
`1f8315f`) using `jolt metrics-baseline` with pinned jolt-metrics v0.9.0 and
the deterministic static profile (`:git false :abstractions false`). No dirty
or uncommitted files were involved and no source code was changed for the
baseline refresh.

- Clean analysis at `d886012`: files=265, unreadable=0, functions=3908,
  loc=86998, maintainability-avg=55.262, queue=858 (312 critical / 546
  warning), lints=77 (new-or-worse warning/error=0), duplicate families=129,
  duplicate-top-level-defs=0.
- Queue delta vs previous baseline `d53c306` / source `1f8315f`: fixed=2,
  improved=3, worse=115, new=8, unchanged=732, not-analyzed=0.
- New queue entries (8): `v5-report-runs` and `v5-telemetry-shard-summary`
  (critical) plus `aggregate-v5-telemetry`, `health-assessment`,
  `q-occupancy-bars`, `run-task-sweep`, `step-telemetry-record`,
  `write-v5-telemetry-report!` (warning). They are the committed v5 telemetry
  aggregation/report producer, health-assessment helper, Q-bar helper and
  synthetic sweep shared runner added to make telemetry artifacts
  reproducible and health checks meaningful.
- Worse existing entries (115) include the larger refactors:
  `capacity-indicators` 9.12->16.89 (explicit SP/TM/RL pressure-vs-headroom
  semantics), `summarize-sweep` 2.78->8.53 (best-config selection reference),
  `-main` 4.0->6.0 (example/v5-aggregate commands), `html-report`
  10.79->11.37 (Q occupancy/module rendering and honest absent-state display)
  and `summary-stats` (nearest-rank quantile fix/rank calculation). These are
  intentional correctness changes, not hidden debt; the gate reports them on
  every run.
- Lint delta: **new-or-worse warning/error = 0**, new-info=0, fixed=0.
  Duplicate-family delta: **new=0**, fixed=0, unchanged=129;
  duplicate-top-level-defs=0 (shared sweep helper removed the one temporary
  duplicate family before refresh).

Review disposition:

- Telemetry-only fixes: nearest-rank quantiles, corrected capacity semantics
  and health rejection, real agent-step/state-byte telemetry, reproducible v5
  aggregation CLI + curve flag parity, memory totals, persisted sweep episode
  summaries, capacity-limited synthetic sequence task and honest smoke label
  for association, regenerated artifacts/docs with updated provenance.
- Clean-archive verification at `d886012`: engine **594 tests / 200,247
  assertions**, bench **41 / 2,827**, Doom unit **82 / 3,606**, Doom+sidecar
  **91 / 3,642** — all green; C0 PASS (Revision 3, all 20 checks true;
  `summary.edn`, `rows.edn`, `calibration.edn` byte-identical; `perf.edn`
  timing varies); accepted `effectiveness-v5/` untouched; v5 aggregate rerun
  and example data (excluding timing fields) reproducible.
- Future changes fail on any new duplicate family or duplicate top-level
  definition, any new/worse warning/error lint, and any new/worse queue entry
  relative to this reviewed baseline.

## Previous baseline: refreshed from clean commit `1f8315f` (2026-12-19)

Refreshed from a clean archive of commit `1f8315f` (the docs-only commit after
the telemetry/Doom size-sweep/post-remediation-v5 feature batches, base
remediation `a0b251e`) using `jolt metrics-baseline` with pinned jolt-metrics
v0.9.0 and the deterministic static profile (`:git false :abstractions false`).
No dirty/uncommitted files were involved and no source code was changed to
make the gate pass.

Provenance and deltas (pre-refresh gate vs previous schema-2 baseline
`d82f65f` / source `0698b40`):

- Clean analysis at `1f8315f`: files=265, unreadable=0, functions=3876,
  loc=86070, maintainability-avg=55.271, queue=852 (311 critical / 541
  warning), lints=77 (new-or-worse warning/error=0), duplicate families=129,
  duplicate-top-level-defs=0.
- Queue delta: fixed=0, improved=0, worse=103, new=47, unchanged=702,
  not-analyzed=0. The 47 new entries are the opt-in telemetry/report/sweep
  feature functions (`src/holon/telemetry.clj`, `src/holon/telemetry/report.clj`,
  `src/holon/sweep.clj`, `bench/src/holon/bench/size_sweep.clj`,
  `demos/doom/src/doom/telemetry.clj`, `demos/doom/src/doom/size_sweep.clj`).
  The 8 new critical entries are `connection-summary`, `temporal-activity`,
  `temporal-memory-snapshot`, `spatial-pooler-snapshot`, `capacity-indicators`,
  `snapshot-section`, `html-report`, and synthetic `sequence-trial`, all
  read-only inspection/reporting helpers; the rest are warning-level helpers
  (`-main`, `trace-stats`, `run-summary-row`, `per-config-entry`,
  `summarize-sweep`, etc.). The 103 `worse` entries are existing
  reach/fan-out score shifts in the metric graph from the new namespaces
  requiring/using engine functions, not changed runtime logic (the only engine
  edits are read-only additions; Doom edits are default-off options/hooks).
- Lint delta: **new-or-worse warning/error = 0**, new-info=0, fixed=0; the
  pre-existing warning set is unchanged. Duplicate-family delta: **new=0**,
  fixed=0, unchanged=129; duplicate-top-level-defs=0. The new line-stream
  helpers share private `write-lines!`/`read-lines`, probability summaries
  share `probs-summary`, and the sweep summary was split into helpers to avoid
  new duplicate families and redundant-let warnings.

## Review disposition

- The new telemetry/report/sweep code is opt-in and default-off: snapshots
  are read-only and never called from default paths; Doom `:tm-size`,
  `:telemetry-fn`, and v5 `--telemetry-out/--telemetry-jsonl` leave default
  behavior/artifacts unchanged. Tests cover schema/values, deterministic
  repeats, read-only/no-mutation, event streams, capacity indicators, HTML
  report generation, synthetic/Doom sweep summaries, and off-mode bit
  identity. `holon.layout-test` keeps `src/holon` domain-free.
- Clean-archive verification at `1f8315f`: engine **588 tests / 200,160
  assertions**, bench **40 / 2,822**, Doom unit **76 / 3,545**, Doom+sidecar
  **85 / 3,581** — all green; C0 runner PASS (Revision 3, all 20 checks true;
  `summary.edn`, `rows.edn`, `calibration.edn` byte-identical to committed
  artifacts, `perf.edn` timing varies); accepted
  `demos/doom/results/effectiveness-v5/` untouched; post-remediation retest
  artifacts committed under
  `demos/doom/results/effectiveness-v5-post-remediation/` with provenance and
  documented in `docs/DOOM-RESULTS.md`.
- Accepted queue debt is recorded here rather than hidden; the gate reports
  deltas on every run and the refactoring queue remains the guide for future
  reductions. Future changes fail on any new duplicate family or duplicate
  top-level definition, any new/worse warning/error lint, and any new/worse
  queue entry relative to this reviewed baseline.
- Post-refresh clean-archive verification (baseline commit `d53c306`):
  `jolt quality` exits 0 with zero queue/lint/duplicate deltas,
  `jolt -M:quality selftest` passes 15 tests / 76 assertions, and
  `jolt metrics-report` exits 0 with the same core counts
  (files=265, unreadable=0, functions=3876, loc=86070, queue=852
  [311 critical/541 warning], lints=77, duplicate families=129,
  duplicate-top-level-defs=0).

## Previous baseline: refreshed from clean commit `0698b40` (2026-12-19)

Refreshed from a clean archive of commit `0698b40` (the commit before that
baseline-only change) using `jolt metrics-baseline`.

- Clean analysis at `0698b40`: files=255, unreadable=0, functions=3756,
  loc=83094, maintainability-avg=55.431, queue=805 (301 critical / 504
  warning), lints=77 (72 info / 5 warning / 0 error), duplicate families=129,
  duplicate-top-level-defs=0.
- Queue delta vs previous schema-2 baseline `18e2366` / source `27cc713`:
  fixed=2, improved=1, worse=81, new=7, unchanged=716, not-analyzed=0. New
  entries were the stopped S1b-2 baseline plus GLA workspace thread-safety/
  plain-mix split; the notable worse critical entries were
  `bench/spatial_e6 run-dataset-arm` 11.14->15.27, `run-e6` 11.50->13.62,
  `spatial/online step` 17.53->18.86, `make-map` 15.27->16.24 and
  `repulsion-work-clj!` 15.96->16.72.
- Lint delta: new-or-worse warning/error = 0; new-info=1 (redundant nested `*`
  in `stream-mix-plain-region`); the 5 warnings were in opt-in S1b-2 files.
  Duplicate-family ratchet unchanged at 129, duplicate-top-level-defs=0.
- The S1b-2 files are the stopped preflight baseline (`04333ce`, preflight
  FAIL 15/15, not adopted, defaults unchanged; scope-change amendment
  `0698b40` pauses P-S1b2 and marks `spatial.online` opt-in/unvalidated).
