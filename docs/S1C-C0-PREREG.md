# S1c C0 pre-registration amendment (components, fixtures, generators, calibration, benchmarks, tests)

Status: **docs-only C0 pre-registration amendment for review (2026-12-18)**.
It freezes the C0-scope implementation, fixture/generator parameters, seeds,
test lists/registrations, acceptance checks, and benchmark workloads required
by the frozen S1c contract (`docs/S1C-CONTRACT.md` Revision 4, `99afc52`) before
any C0 code, tests, or runs. This document is not itself implementation;
nothing in `src/holon`, `bench/src`, or test suites changes until this
amendment is reviewed and frozen. Parked S1b-2 work and accepted A1/v5
artifacts remain untouched.

Also included in this docs-only commit: **row-13 table erratum** in
`docs/S1C-CONTRACT.md` (raw `||`/`|` inside the row-13 Markdown table replaced
by `KL(Q, P_g)`, `H(P(o,s))`, `Q(o, pi)`; all 37 freeze-map rows verified to
have exactly 4 cells).

---

## 1. C0 scope, deliverables, and file map

C0 implements the **opt-in, default-off** generic S1c contract components and
their contract/calibration/fixture tests. Engine namespaces live under
`src/holon/region/`, contain **no domain tokens** (no Doom/bnm/network/repo
names or ontologies), and change no existing defaults/engine paths. Generic
and domain-specific fixtures/adapters live outside engine src under `bench/`
and `test/`. Existing suite behavior is bit-identical when C0 is not invoked.

### 1.1 Engine namespaces/files (all new, generic, opt-in)

| file | responsibility |
|---|---|
| `src/holon/region/ids.clj` | `col:`/`region:` monotonic never-reused IDs/counters/tombstones, scope<->column/region versioned mapping table (scope IDs `scope/f<id>`/`scope/c<id>` independent), epoch/counter accessors, invalid/stale mapping errors |
| `src/holon/region/input.clj` | generic input contract records/validation/normalization: entities/tokens+attributes, event timeline records, channels/outcomes, optional hints (`coordinates/relations/groups/hierarchy/affinity`), action/efference/internal channels, goals/preferences; adapter boundary; no required self token; no domain semantics |
| `src/holon/region/schema.clj` | canonical EDN ordering, SHA-256 schema digests (lattice/decision/output), full canonical schema equality checks, schema-version constants, deterministic serialization helpers |
| `src/holon/region/affinity.clj` | sparse affinity graph EMA (`alpha_co=.05`, `alpha_decay=.001`, prune `.005`, degree cap 16), bounded pair generation (`affinity_touch_cap=64` priority hints/active-adjacent/ring pairs), lazy decay and analytic monotone-decay due-event heap scheduler for hysteresis counters/active-state transitions, eviction |
| `src/holon/region/lifecycle.clj` | column pending-window birth/death; region birth (`size>=4`, mean active affinity `>=.30`, patience50), threshold-component split (`split_cut=.15`, patience100, all components>=4, no upper cap, deterministic survivor/siblings), inter-mean merge (`merge_link=.35`, patience100, descending order/transitive chain, survivor), death (200), placement (norm .25/cos .50/medoid/unique address/patience20), transfer/merge formulas, remap records |
| `src/holon/region/codespace.clj` | 4096 x 32-bit configurable sparse one-hot/block slot allocator; meta/channel/block keys; frozen slot layout; K>15 `block=floor(k/15)`/`bit=17+(k mod 15)`; declared support bins; support hysteresis `.15/.05`; metadata replication; deterministic lowest-free allocation; never reuse/tombstones; `:region-code-space-exhausted` rollback + versioned expansion/remap ledger; output epochs |
| `src/holon/region/provenance.clj` | provenance DAG links, SCC condensation and hierarchy levels (raw=0; level = `1+max(acyclic region input level)`, SCC members share level), recurrent edge set separated from hierarchy, spatial/temporal provenance join records |
| `src/holon/region/calibration.clj` | `CalibratedSignal` records + operational calibration implementations/helpers: Beta-Binomial predicted-feature calibration, 10-bin quantile Beta-smoothed burst-miss reliability, rolling-500 empirical Beta tail anomaly (canonical `:anomaly-pvalue`/`:anomaly-log-likelihood`/`:anomaly-score`), Dirichlet(1..K)+grid-temperature readout calibration, posterior intervals/PIT/`precision_norm`, CUSUM regime flags, cold-start/min-sample/hierarchical backoff/abstain fallback, metric helpers (ECE/Brier/log-score/coverage/PIT/FPR) and ledger/calibrate integration |
| `src/holon/region/belief.clj` | per-region meta node + lazy/first-observation same-epoch channel nodes; v1 channel likelihoods/priors (Gamma-Poisson Gamma(1,1), Beta-Binomial Beta(1,1), Dirichlet-Multinomial Dirichlet(1..K), binned-categorical K<=64); sufficient stats, posterior predictive/uncertainty/precision/regime/source weights, schema hash, transfer/merge/archive, forecast-ledger hooks, O(1) updates |
| `src/holon/region/decision.clj` | C0 generic **inert decision-head state container only**: schema hash, option/action weights/confidence/visit counts, transfer/merge formulas (`n_eff`-weighted average), archive, checkpoint state; **no learning/EFE/EVC/proposal logic in C0** (explicit C1 stage boundary; justified because decision learning/proposals require C1 pre-registration) |
| `src/holon/region/bridge.clj` | `BeliefSignal` schema validation + single opt-in `RegionBeliefBridge` event/channel bus for unified and agent env loops: committed-batch publication/subscription cadence, action/efference/outcome generic channel plumbing, bidirectional inert relay, default-off no-op/bit-identical behavior; no policy/arbiter decision integration in C0 (explicit C1 boundary) |
| `src/holon/region/checkpoint.clj` | checkpoint schema/encode/decode/restore for all state including IDs/counters/epochs/tombstones/scope mapping/slots/ownership/remap ledger/provenance/affinity/lattice/belief/decision state/consumer remap/RNG registry/all RNG states/schema hashes; exact restore, deterministic version/epoch mismatch errors, explicit versioned remap ledger, rollback/error semantics |
| `src/holon/region/state.clj` | `make-state` (supports deterministic `:initial-columns`/`:initial-regions`/`:initial-edges`/`:initial-channels` fixtures and checkpoint restore), atomic batch commit (`observation/stream_event_index` shared counter; region-map/output epochs; §2.1 ordering death>birth>merge>split>placement; due-event processing before lifecycle; clone rollback), public C0 API for step/commit/inspect; no defaults changed |

**Explicit C0→C1 boundaries (deferred, justified):** C0 implements generic
region/lifecycle/calibration/belief/decision-state/bridge/checkpoint
infrastructure and inert state transfer. C1 pre-registration (row 23) freezes
and implements active decision-head learning/proposals, EFE/EVC/trusted
override/proper-horizon arbiter updates, region/lattice signal integration
into policy/arbiter decisions, hierarchical message learning, and the
independent decision-performance/agency gates. C0 does not run decision
quality or Doom experiments.

### 1.2 Tests, fixtures, bench harness, and artifact map

New test namespaces (registered in `test/holon/test_runner.clj`):
`test/holon/region/input_test.clj` (`holon.region.input-test`),
`ids_test.clj` (`holon.region.ids-test`),
`state_test.clj` (`holon.region.state-test`),
`affinity_test.clj` (`holon.region.affinity-test`),
`lifecycle_test.clj` (`holon.region.lifecycle-test`),
`codespace_test.clj` (`holon.region.codespace-test`),
`provenance_test.clj` (`holon.region.provenance-test`),
`calibration_test.clj` (`holon.region.calibration-test`),
`belief_test.clj` (`holon.region.belief-test`),
`decision_test.clj` (`holon.region.decision-test`),
`bridge_test.clj` (`holon.region.bridge-test`),
`checkpoint_test.clj` (`holon.region.checkpoint-test`),
`cross_domain_test.clj` (`holon.region.cross-domain-test`).

New bench fixture/generator/runner files (outside engine src):
`bench/src/holon/bench/s1c_c0_fixtures.clj` (rows 5b/8b + domain/mixed
fixtures), `bench/src/holon/bench/s1c_c0_calibration.clj` (row 11b
generators/statistical helpers), `bench/src/holon/bench/s1c_c0_bench.clj`
(row 21b workload/scaling/checkpoint timing), `bench/src/holon/bench/s1c_c0.clj`
(runner), and `bench/test/holon/bench/s1c_c0_test.clj` registered in
`bench/test/holon/bench/test_runner.clj`. Fixtures are generic/domain data
outside engine src; engine namespaces never require them.

Runner command (from repo root):
`jolt -M:bench -m holon.bench.s1c-c0` writing
`bench/results/s1c-c0/{summary.edn,rows.edn,calibration.edn,perf.edn}`.
`summary.edn`/`rows.edn`/`calibration.edn` contain deterministic numeric
results; `perf.edn` contains timing/latency/scaling/checkpoint measurements.
Same-seed reruns must reproduce `summary.edn` (excluding timing references),
`rows.edn`, and `calibration.edn` exactly; `perf.edn` timings are excluded.

---

## 2. Row 5b: column/atom fixtures (`s1c_c0_fixtures.clj`)

C0 uses **1-based committed event indices** (`t=1` is first committed event;
`observation_epoch`/`stream_event_index` start at 0 and become `t` after commit
`t`); trailing window at `t` is `[max(1,t-19), t]`. Atom slices are sparse
single-atom feature tokens (feature indices in `[0, W_slice)`; slice width
equals atom count below).

- **`:col-window-boundary` (seed 101, 260 committed events, 5 atoms):**
  atoms `[:a0 :a1 :a2 :a3 :a4]` with slices `{:a0 [0] :a1 [1] :a2 [2] :a3 [3]
  :a4 [4]}`. Explicit observation stream: `t=1` all five atoms; `t=20`
  `[:a0 :a1 :a3]`; `t=21` `[:a2 :a4]`; `t=22` `[:a2]`; `t=23..260` empty
  observation records. Expected: at `t=20`, sorted born atoms `[:a0 :a1 :a3]`
  allocate `col:0` (`:a0`), `col:1` (`:a1`), `col:2` (`:a3`) (gap 19 from t=1
  remains in window); `:a2` at `t=21` has window `[2,21]` excluding t=1
  (count=1, no birth), at `t=22` window `[3,22]` includes t=21,t=22 ->
  `col:3` (`:a2`) at t=22; `:a4` at `t=21` has gap=20, window `[2,21]`
  excludes t=1 -> no birth; its pending entry `t=21` is evicted at `t=41`
  (window `[22,41]`), pending empty at t=41; `col:0`,`col:1`,`col:2` last
  active t=20 die at `t=220` (200 consecutive inactive events t=21..220);
  `col:3` last active t=22 dies at `t=222`; all 4 IDs tombstoned/never reused;
  active columns empty after t=222.
- **`:col-property-*` (seeds 102, 103; 500 events; 8 atoms `:b0..:b7`,
  slices `[[0]..[7]]`):** generator per event `t=1..290`: `k = 1 +
  next-int!(rng,2)`, choose `k` distinct atom indices with `next-int!(rng,8)`
  rejection on duplicate (sorted atom IDs in event record); `t=291..500`
  empty observation records. Frozen assertions (computed from generator):
  pending buffer contents exactly equal observations in `[t-19,t]`; column
  birth iff the atom's 2nd observation falls in that window, allocated in
  sorted atom order; column IDs monotone and unique; last-observation+200
  death exact for every born column; pending entries empty once their last
  observation is older than window; same-seed rerun state/IDs bit-identical;
  all invariants checked at every event for both seeds.

---

## 3. Row 8b: lifecycle/placement/topology/edge/code-space/checkpoint/domain fixtures

### 3.1 Affinity scheduler and bounded-update fixtures (seeds 201-205)

All use `alpha_co=.05`, `alpha_decay=.001`, `membership_patience=20`,
`a_enter=.30`, `a_exit=.10`, initial `last_event=1`, and empty observation
records after fixture initialization (columns stay active: <200 events).
Frozen evidence rule for selected pairs: an existing edge selected by
adjacency but having only one active endpoint and no explicit hint receives
`e=0.0` for the EMA update; both endpoints active (co-activity) or selected new
ring pair uses `e=1.0`; explicit hints use the weights in §2.3.

- **`:aff-evict` (seed 201):** columns `c0,c1`; stored edge affinity `.105`,
  active? true, evict_counter 0; 100 events. Effective crossing `a_exit=.10`
  occurs at event `t=50` (`.105*(.999)^49 <= .10`); evict counter starts
  event50, completes at event `50+19=69`; expected active true through event
  68, false from event69; no earlier/later due-event; columns still alive at
  100.
- **`:aff-promote` (seed 202):** edge affinity `.35`, active? false,
  promote_counter 0; 60 events. Condition `a>=.30` holds events1..155;
  promotion due/occurs at event `1+19=20`; expected active false through 19,
  true at 20; promote counter reaches 20 then active.
- **`:aff-promote-reset` (seed 203):** inactive edge affinity `.302`; raw
  drops below `.30` at event `t=8` (`.302*.999^7 < .30`); promote_counter=7
  at event7, resets to 0 at event8, no promotion through event50; active false.
- **`:aff-reschedule` (seed 204):** active edge `.105` as `:aff-evict`;
  explicit `:affinity` hint weight `.5` touches the pair at event55: effective
  affinity at55 `.0994...`, updated `a'=(1-.05)*a_eff+.05*.5 = .11947... >
  a_exit`, evict_counter resets to 0; stale due-event69 entry ignored;
  expected no eviction through event100; next due event rescheduled from
  post-touch `.11947...` (crossing `.10` analytically recomputed; not due
  before 100).
- **`:aff-lifecycle-graph` (seed 205):** 4 columns `c0..c3` with all 6 pair
  edges initial affinity `.35`, active? false, promote_counter 0; 80 empty
  events. All edges promote at event20 (mean internal active-edge affinity
  `.343>=.30`), region birth counter starts event20 (after due/pair processing
  in step3), persists 50 events -> `region:0` born at event69 with members
  `[col:0..col:3]`; no birth before event69; columns alive at80.

### 3.2 Lifecycle/placement/hierarchy fixtures (seeds 301-315)

Fixtures use `make-state` `:initial-columns`/`:initial-regions`/
`:initial-edges`/`:initial-channels` deterministic seams; initial columns have
`birth_event=0` and first committed event is t=1 (inactivity counts from
t=1). Empty observation records advance events. **Tie-break key (frozen):**
all sorted column-ID vectors are sorted and lexicographically compared by
canonical ID string (`pr-str`, e.g. `"col:10" < "col:4"` because `'1' < '4'`)
per contract lexicographic ordering; fixtures with >=10 columns use this exact
key.

- **`:life-birth-basic` (seed 301):** 8 columns `c0..c7`; initial active edges
  complete graph on `{c0..c3}` affinity `.9`, `c4` isolated; 60 empty events.
  Expected `region:0` born at event50 with sorted members `[col:0..col:3]`
  (mean internal affinity `.9*.999^49=.856>=.30`, size4, patience50); no
  region for `c4`.
- **`:life-birth-interrupt` (seed 302):** same columns, complete graph
  `{c0..c3}` initial affinity `.305`; mean internal affinity drops below
  `.30` at event18 (`.305*.999^17 < .30`), so birth counter resets at event18
  and never reaches 50; no region through event100.
- **`:life-split-basic` (seed 303):** precreated `region:0` with 8 columns
  `c0..c7`, meta slot0, channels ordered lex (`:ch-a`,`:ch-b`,`:ch-c` slots
  1,2,3): `:ch-a` provenance columns `{c0,c1}`, `:ch-b` `{c4,c5}`, `:ch-c`
  `{c1,c4}`; decision-head state A. Internal complete edges `{c0..c3}` and
  `{c4..c7}` affinity `.8`; all 16 cross-column pairs affinity `.10` inactive;
  120 empty events. Cross `<split_cut .15` removed -> two components size4,
  partition holds events1..100 -> split at event100. Expected: survivor
  `region:0` = `{c0..c3}` (tie lex sorted column IDs), new `region:1` =
  `{c4..c7}`; `:ch-a` survivor keeps state; `:ch-b` exclusively sibling
  receives exact copy state and new slot5; `:ch-c` spans both: survivor keeps
  joint state, sibling gets fresh prior node (`partial_channel_split=true`) in
  new slot6; decision head: survivor keeps head A, sibling fresh prior head;
  old sibling-exclusive slot2 tombstoned; survivor keeps meta0/ch-a1/ch-c3;
  sibling meta slot4 allocated first then channels lex (`:ch-b` slot5,
  `:ch-c` slot6); output epoch bumps, remap entries recorded; parent snapshot
  archived; no further transitions through 120.
- **`:life-split-k3` (seed 304):** precreated `region:0` 12 columns
  `c0..c11`, three internal cliques of size4 affinity `.8`, all cross-clique
  pairs affinity `.10`; 120 empty events -> split at100 into 3 components.
  Under the frozen canonical-string tie key: survivor `region:0` `{c0..c3}`
  (first sorted ID `"col:0"` is smallest); sibling sorted-ID vectors compare
  `{c8..c11}` (sorted canonical IDs `["col:10","col:11","col:8","col:9"]`)
  before `{c4..c7}` (`["col:4","col:5","col:6","col:7"]`) because
  `"col:10" < "col:4"`, so `region:1` = `{c8..c11}` and `region:2` =
  `{c4..c7}`, allocated in that deterministic order.
- **`:life-split-ineligible-small` (seed 305):** precreated region with
  components sizes 3 and5 separated by cross `<.15`; 150 empty events -> no
  split (one component `<4` makes candidate ineligible each event); columns
  alive at150.
- **`:life-merge-basic` (seed 306):** precreated `region:0` `{c0..c3}` and
  `region:1` `{c4..c7}`; internal edges `.8`; all 16 cross pairs `.6`
  (inter mean `.6>=.35`); channel `:ch-shared` in both regions with matching
  Gamma-Poisson schema: A counts `3`, exposure `2`; B counts `5`, exposure `4`;
  channel `:ch-incompat` in both with differing schema (K=4 vs K=5); decision
  head schema matching with weights `wA=[1,0], visits nA=10` and
  `wB=[0,1], visits nB=30`; plus one `:ch-incompat-head` with mismatched
  decision schema. 120 empty events -> inter affinity `.6*.999^99=.543>=.35`
  persists100 -> merge at event100; survivor `region:0` (size tie lower ID).
  Expected: `:ch-shared` combined sufficient stats counts8/exposure6 and
  posterior recomputed from combined stats+prior; decision head combined
  weights `w'=(10*wA+30*wB)/40 = [.25,.75]`; `:ch-incompat` survivor state
  kept, retired archived, `:incompatible_state_retained` recorded; mismatched
  decision head survivor kept/retired archived; retired slots tombstoned;
  output epoch bump; remap entries retired->survivor.
- **`:life-merge-transitive` (seed 307):** precreated regions A/B/C (4 cols
  each, IDs `region:0/1/2`), all pair inter affinities `.8,.7,.6` (all
  >=.35, all persist100), internal `.8`; 120 empty events. Eligible pairs
  descending inter: (A,B) `.8` merges first (survivor region:0, 8 cols), then
  eligible list pair involving survivor and C merges `region:2` at same
  committed event100 (inter after merge computed over all pairs >=.35);
  expected one final region `region:0` with all 12 columns, two merge remap
  entries in deterministic order in event100 ledger, IDs `region:1/2`
  tombstoned.
- **`:life-merge-ineligible` (seed 308):** two regions with cross inter
  `.34` (`<.35`, decays to `.34*.999^149=.293`); 150 empty events -> no merge.
- **`:life-death` (seed 309):** precreated `region:0` 4 columns/meta/channel
  state; 210 empty events -> columns inactivity reaches200 at event200,
  region inactivity reaches200 at event200; deterministic precedence death
  runs first, region/columns retired/archived, slots tombstoned, IDs retained
  as tombstones, no reuse through 210; `:life-death-empty` (seed 309b:
  precreated region with empty members) dies at event1.
- **`:life-precedence-conflict` (seed 310):** explicit initial state at
  event1 with 24 columns col:0..col:23 and regions region:0..region:3:
  `region:3`={col:20..23} inactivity199; ungrouped component col:16..19 with
  active edges mean .8 and birth_counter49; `region:0`={col:0..3} and
  `region:1`={col:4..7} with inter affinity .8 and merge_counter99;
  `region:2`={col:8..15} with two size4 components cross .10 and
  split_counter99; plus placement target collision between region:0 and
  region:2. Expected at event1 after due processing/pair updates and fixed
  precedence death>birth>merge>split>placement: death retires region:3 and
  cols20..23; birth allocates next ID `region:4`={col:16..19}; merge makes
  `region:0`={col:0..7} and tombstones region:1; split makes
  `region:2`={col:8..11} and allocates next ID `region:5`={col:12..15};
  placement gives lower region:0 the raw target cell and region:2 the
  deterministic nearest-free cell with collision/displacement record; epoch
  increments once to1; exact ledger entries/retained tombstones; rerun exact.
  A separate `:life-precedence-defer` variant (seed 310b) makes death remove
  one endpoint region of a merge pair; the merge transition invalidated by
  death is deferred to event2 with its counter preserved (reset only if
  condition fails) and applied deterministically at event2.
- **`:life-placement` (seed 311):** precreated `region:0` 4 cols positions
  `u0=[1,0,0]`, `u1=normalize([0.9,0.2,0])`, `u2=normalize([0.9,0,0.2])`,
  `u3=normalize([0.9,0.1,0.1])`, weights1 -> centroid norm>=.25, mean cosine
  >=.50 -> target raw cell of centroid; 25 empty events -> placement commits
  at event20 (target unchanged 20 events), not before; fixed unique cell
  recorded. `region:1` positions opposite pairs `[1,0,0],[-1,0,0],[0,1,0],
  [0,-1,0]` weights1 -> `||s||=0<.25` dispersed -> medoid column with largest
  affinity sum (fixture affinities c0-c1=.5,c0-c2=.4,c0-c3=.3,c1-c2=.2,
  c1-c3=.1,c2-c3=.1 -> medoid c0) -> placement at c0 cell. `region:2` and
  `region:3` both centroid same cell c0: at event20 lowest region ID gets raw
  cell, other gets deterministic nearest-free cell with lowest unsigned cell
  ID, displacement records exact; no changes at event21-25.
- **`:hier-chain-cycle` (seed 312):** regions R0 raw-only; R1 consumes R0;
  R2 consumes R0,R1; SCC R3->R4->R5->R3 with R2->R3; R6 consumes R3.
  Expected levels R0=0,R1=1,R2=2,R3=R4=R5=3,R6=4; recurrent edges exactly
  `{R3->R4,R4->R5,R5->R3}`; acyclic provenance edges absent from recurrent
  set; deterministic SCC ordering.
- **`:identity-churn` (seed 313):** bootstrap columns/regions from fixture;
  300 committed events with deterministic coordinate-hint/cell movement
  pattern from `holon.rng` seed313; IDs/counters/tombstones never reused;
  column/region identity set persists across layout churn; placement/address
  changes recorded, persistence1.0 for retained IDs; scope mapping stays
  independent and stale scope epoch rejected.
- **`:stationary-input` (seed 314):** 8 atoms `a0..a7`, slices0..7, groups A
  `{a0..a3}`/B `{a4..a7}`; 1000 events: even t active A, odd t active B.
  Expected: all 8 columns born deterministically by t<=4 (B at t3 sorted
  a4..a7 -> col:0..col:3; A at t4 sorted a0..a3 -> col:4..col:7); exactly two
  regions born by event<=140, one per group; zero region/column births,
  splits, merges, deaths, or placement/address changes in events 201..1000
  (false-repartition count 0, churn 0 after event200); identity persistence
  1.0; direct affinity-community reference partition equals exact groups
  `{a0..a3}`,`{a4..a7}`; same-seed rerun bit-identical.
- **`:scope-mapping` (seed 315):** create `scope/f1`->`col:0,region:0`,
  `scope/c1`->`col:1,region:0` versioned mapping epoch1; mapping updates at
  region-map epoch; stale scope epoch/ID lookup errors deterministically;
  scope ID never used as region ID/construction; checkpoint restores mapping
  exactly.

### 3.3 Code-space/schema/checkpoint/domain fixtures

- **`:code-slots` (seed 319):** precreated `region:0` channels lex
  `:ch0-k16` (K=16, categorical), `:ch1-k31` (K=31, categorical), `:ch2-k1`
  (K=1 count declared bin `[0,∞)`); meta slot0; channels allocate blocks in
  order: meta0, `:ch0-k16` blocks0/1 -> slots1/2, `:ch1-k31` blocks0/1/2 ->
  slots3/4/5, `:ch2-k1` block0 -> slot6. Expected outcome mapping:
  `k=14 -> block0 bit31`, `k=15 -> block1 bit17`, `k=30 -> block2 bit17`;
  metadata bits replicated per block; one-hot validation; support hysteresis:
  bin mass .14 unset, .16 set, .06 remains set, .04 unsets; K=31 second slot
  has only outcomes15..30; invalid/non-positive K errors.
- **`:code-exhaustion` (seed 320):** `region_code_slots=4`; precreated region
  meta/channels fill slots0..3; allocation request for new channel fails
  `:region-code-space-exhausted`, transaction rollback leaves epochs/counters/
  allocations bit-identical; explicit versioned expansion remap bumps
  code-space version, allocates new-version slots, records
  `:code-space-expand` ledger, output epoch bump, old slots tombstoned; a
  repair/remap without explicit version error fails deterministically.
- **`:schema-incompat` (seed 322):** merge regions with same channel ID but
  K=4 vs K=5 schema and different decision schema; hash/digest mismatch and
  full canonical equality check both reject combine; survivor state kept,
  retired archived, incompatibility recorded; direct helper test same SHA-256
  digest with differing canonical schema returns incompatible (full equality
  enforced); transfer tests for exclusive/shared/sibling channels and decision
  heads as §2.5.
- **`:checkpoint-*` (seeds 316,317,318):** full state checkpoints before,
  during, and after split/merge/death/remap: checkpoint schema includes all
  RNG streams (sampling/birth jitter/allocation/arbiter/calibration), schema
  digests/full schemas, epochs/counters/tombstones, scope mapping, slots/
  ownership/remap ledger, affinity due-event heap/edge states, provenance/
  recurrent edges, belief sufficient stats, decision state, consumer remap;
  exact restore reproduces snapshot bit-identically and deterministic
  continuation; version/epoch mismatch (including each RNG/schema mismatch)
  errors deterministically; explicit versioned remap accepted and recorded;
  mid-remap checkpoint exact; rollback/error fixture (injected validation/
  resource error during commit) leaves every epoch/counter/state/ledger
  bit-identical to pre-batch snapshot.

### 3.4 Cross-domain/mixed-input/direct-parity fixtures (seeds 401-405)

All fixtures are adapters translating generated data to the generic input
contract in `bench/src/holon/bench/s1c_c0_fixtures.clj`; engine src has no
domain tokens.

- **Doom-physics-like reference synthetic (seed 401, 200 events):** 16
  entities `e0..e15` occupying 4x4 grid cells `(i mod4, i div4)` with
  deterministic coordinate hints; event `t=1..200`: active entity
  `e_{(t-1) mod16}` moves one grid step deterministically (right/down cycle),
  generic action/efference channel `:act=(t mod4)`, generic hit event if
  `t mod7=0`, generic pickup event if `t mod11=0` (labels only in fixture
  namespace); variants `:full`,
  `:withheld-channel-ids`, `:withheld-modality-anchors`, `:withheld-self-label`,
  `:swapped-self-label`, `:swapped-action-efference`. Expected: valid generic
  contract; engine receives no Doom/domain tokens; construction state for
  `:withheld-self-label` equals label-free variant; swapped self-label changes
  only evaluation metadata (state identical); withheld hints/channel IDs still
  produce deterministic generic columns/regions; swapped action/efference only
  alters action/efference channel inputs (documented diff), no privileged self.
- **bnm-like world-map/event table (seed 402, 12 cities nested in 3 countries/
  2 macro-regions, 6 series channels, 300 events):** city tokens c0..c11;
  countries blocks `{c0..c3},{c4..c7},{c8..c11}`; macro-regions
  `{c0..c7},{c8..c11}` via optional hierarchy hints; optional city coordinate
  hints on a `3x4` grid; at event t active city `c_{(t-1) mod12}`; six series
  channel values deterministic `sin(2*pi*(t+m)/37)` for m=0..5 plus a channel
  update at `t mod13=0`; supply event at `t mod29=0`; variants as above plus
  `:shuffled-anchors`; expected generic contract/determinism/mixed-input runs
  work with no identity labels; direct affinity-community parity on fixed
  block affinity graph recovers exact `{c0..c3},{c4..c7},{c8..c11}` partition
  matching engine regions (same deterministic algorithm/params).
- **Network-like traffic generator (seed 403, 8 hosts h0..h7 in 2 service
  groups `{h0..h3}`/`{h4..h7}`, 300 flow events):** flow event `t=1..300`
  source `h_{(t-1) mod8}`, destination
  `h_{(t + 1 + (quot(t,5) mod3)) mod8}` (if equal to source, use
  `(dest+1) mod8`), protocol label fixture-only `(t mod2)`, size
  `100+(t*37 mod 900)`, anomalous flag true exactly at
  `t in {47,113,211,277}` (exact four deterministic anomaly events);
  optional topology/affinity hints grouping `{h0..h3},{h4..h7}`, mixed
  variants incl. withheld protocol/channel/modality labels; expected generic
  contract, deterministic events/anomalies, no domain tokens in engine,
  direct affinity parity recovers two host-service groups on fixed affinity
  graph.
- **Repo-token E3 fixture (seed 404):** adapter wraps the existing
  deterministic `ev/e3-dataset` sources via its public source list into generic
  tokens/relations/events; expected generic contract validation, deterministic
  token/edge/event counts equal to the existing E3 dataset token/edge counts
  and exact deterministic event ordering, no engine domain tokens; no new E3
  quality claim in C0.
- **Direct affinity-community parity fixture (seed 405):** fixed 12 columns,
  block affinity graph blocks `{0..3},{4..7},{8..11}` internal `.8`, cross
  `.10`; expected engine region partition/IDs = direct affinity reference
  clustering output exactly (membership sets sorted, survivor/tie rules same);
  parity tolerance 0 (exact set/ID match); hints withheld/permuted controls
  produce same or documented generic deterministic difference only where
  input relation structure differs.
- **Stationary-input false-repartition/churn control:** seed 314 metrics above
  (0 transitions after event200, churn0, identity persistence1.0); direct
  affinity parity on fixed block graph seeds 402/403/405 exact group membership.

---

## 4. Row 11b: calibration synthetic generators/seeds/statistical tests

All generators live in `bench/src/holon/bench/s1c_c0_calibration.clj` using
`holon.rng`; all statistical helper code lives there and is called by
`holon.region.calibration-test` and the C0 runner. Exact frozen tolerances from
§3 apply: 10 equal-mass-bin ECE `<=0.05`; paired-seed bootstrap (10,000
resamples seed `20261217`, percentile `floor(p*(n-1))` on sorted bootstrap
means) 95% CI lower `>0` for log-score skill; coverage each nominal
50/80/90/95 within `±0.05`; PIT 10-bin masses each in `[0.05,0.15]`; anomaly
FPR at alpha in `{.01,.05,.10}` within `±0.02` absolute.

**Frozen metric implementations:** ECE-10: sort available predictions by `p`
ascending (tie original index), split into 10 consecutive equal-count bins
(sizes `floor(N/10)`, remainder assigned to first bins), ECE
`sum_b (n_b/N)*|mean(y_b)-mean(p_b)|`. Log-score skill per seed = mean
`ln p_pred` on available trials minus mean log-score of marginal base-rate
predictor; bootstrap over the 3 per-seed differences (10k resamples seed
20261217), require CI lower>0. PIT for discrete outcomes uses mid-rank
`F(y-1)+0.5*p(y)`; equal-mass 10-bin PIT masses. Availability misses excluded
from calibration denominator and reported as abstention rate. Cold-start: no
active calibration before min-sample threshold; emitted `calibrated? false`,
`precision_norm=0`, neutral value, abstention count.

- **Predicted-cell/feature likelihood (seeds 501,502,503; 12,000 trials
  each):** per seed `t=1..12000`: context bucket `c=t mod 5`; latent true
  probability `p_true in {0.1,0.3,0.5,0.7,0.9}` by `c`; raw calibrated-input
  score `logit(p_raw)=0.6*logit(p_true)+0.4*sin(2*pi*t/97)` clamped
  `p_raw in [0.01,0.99]`; outcome `y_t=1` iff `next-double!(rng)<p_true`;
  availability miss when `t mod 20 == 0` (exactly 600 per seed; target
  excluded/reported); feature/column predictions use Beta-Binomial Beta(1,1)
  hierarchical calibration per context->channel->global (min50). Evaluate
  available trials: ECE<=.05 each seed, log-score skill bootstrap CI lo>0,
  abstention count=600; cold-start first49 per scope uncalibrated/neutral.
- **Burst-miss (seeds 504,505,506; 12,000 trials each):** raw score
  `x_t=-3+6*((t-1) mod 600)/599`; true miss probability
  `p_true=1/(1+exp(-(1.2*x_t+0.2)))`; `y_miss=1` iff
  `next-double!(rng)<p_true`; frozen calibrator: 10 equal-count rolling
  `cal_window=500` quantile bins with Beta(1,1) smoothing per bin/channel;
  cold-start first 49 observations uncalibrated/abstain; evaluate events
  501..12000 (11,500 available trials): ECE<=.05, Brier/log-score skill CI
  lo>0 across 3 seeds; exact bin-tie rule: ties assigned by original `t`
  order.
- **Anomaly rolling-500 null tail (seeds 507,508,509):** per seed generate
  `100,000` null residuals as independent standard normals via Box-Muller
  from `holon.rng` (`u1=max(next-double!,1e-12)`, `u2=next-double!`,
  `z=sqrt(-2 ln u1)*cos(2πu2)`), then `1,000` anomaly residuals `z+3.0`;
  canonical p_tail `= (count(null_window >= r)+1)/(500+2)` using preceding
  500 residuals (first 500 events cold-start/unavailable), rolling window;
  evaluate available 99,500 null events at each alpha `{.01,.05,.10}`:
  empirical FPR within `±0.02` absolute of alpha; anomaly detection rate at
  alpha=.05 on 1,000 shifted residuals `>=0.80`; canonical fields
  `anomaly-pvalue=p_tail`, `anomaly-log-likelihood=ln p_tail`,
  `anomaly-score=-ln p_tail` monotone/consistent; cold-start abstain before
  100 history samples; first 500 null events reported as abstentions.
- **Readout Dirichlet+grid-temperature (seeds 510,511,512; K=3,5,8
  respectively; 12,000 trials each):** per trial true logits: favored class
  `t mod K` gets `1.0`, other classes `0.0`; true class sampled via
  `next-double!` rng from softmax(true logits); raw posterior is
  overconfident softmax(`2.5*true_logits`); frozen calibration Dirichlet
  prior `alpha_i=1.0` + scalar temperature grid `{0.50,0.55,...,2.00}` fit by
  log-loss on rolling previous 500 held-out predictions (cold-start `T=1.0`,
  refit every 500 events); evaluate events 501..12000 (11,500): ECE<=.05,
  credible-set coverage (sorted posterior top-mass sets tie class index) at
  50/80/90/95 within ±.05, log-score skill vs uniform/marginal baseline
  bootstrap CI lo>0; cold-start/readout min100 abstain behavior tested.
- **Interval/PIT (seeds 513,514,515; 12,000 trials each):** per trial draw
  latent rate `lambda~Gamma(1,1)` (two uniforms via Marsaglia/Box-Muller
  inverse-CDF? frozen generator: use Gamma(shape1,scale1) = `-ln(u)` with
  `u=max(next-double!,1e-12)`), draw count `y~Poisson(lambda)` using Knuth
  algorithm with `next-double!` rng; predictive distribution before outcome
  is Gamma-Poisson posterior predictive Negative Binomial with prior
  Gamma(1,1) (mean1); compute central credible intervals for 50/80/90/95%
  using frozen discrete-quantile rule
  `lo=min{k: F(k)>= (1-c)/2}`, `hi=min{k: F(k)>=1-(1-c)/2}` (coverage iff
  `lo<=y<=hi`) and mid-rank PIT; evaluate all 12,000: coverage each nominal
  within ±.05,
  PIT 10-bin masses each in `[0.05,0.15]`; `precision_norm=clamp(1-H/log K)`
  range/bound tests; cold-start conservative prior tests.
- **CUSUM regime (seeds 516,517,518; 5,000 deterministic residual steps
  each):** events1..2500 alternate standardized residual `+0.4,-0.4`;
  events2501..2510 residual `+2.0`; events2511..5000 residual `0.0`.
  Frozen two-sided CUSUM `k=0.5`, `h=5.0`, reset after alarm on positive/negative
  sides. Expected first alarm exactly at event2504 (positive CUSUM:
  `1.5*4=6>=5`), detection delay 4, zero false alarms before2500; report
  delay/false-alarm diagnostics; same-seed RNG state checkpointed.
- **Cold-start/abstain/backoff tests (exact):** for each generator, scopes
  below min samples (predicted/burst/precision/regime 50, anomaly history
  100, readout 100) emit `calibrated? false`, `precision_norm=0`, neutral
  prior value, increment abstention count; backoff context->channel->global
  verified by sparse-context fixture with <50 context samples using global
  calibrated scope; decisions (C0 inert) never blocked; availability misses
  excluded and reported; exact sample counts asserted.

---

## 5. Row 21b: benchmark fixture data/seeds and workloads (`s1c_c0_bench.clj`)

All C0 measurement is standalone in a fresh process on a quiet host after the
pre-registered warmup; sorted percentile index `floor(p*(n-1))`; report
median/mean/p99; no checkpoint I/O inside timed singleton/epoch loops; exact
C0 fixture generator seeds below.

### 5.1 Reference fixture (seed 601, 64/8/256/16/8)

- **Columns/regions:** 64 columns `col:0..col:63` (slices features
  `0..63`, sparse width<=4096); 8 regions `region:0..region:7`, region r owns
  columns `8r..8r+7`; initial unit positions
  `u_i=normalize([cos(2πi/64), sin(2πi/64), 0.1])` with unique addresses via
  contract nearest-free rule; precreated regions and slots.
- **Edges (256):** within each region all 28 pairs weight `.6`, initial
  active?=true (224 edges); cross-region adjacent ring r->(r+1 mod8): 4 edges
  `col:(8r+k)` to `col:(8*((r+1) mod8)+(4+k))` for k=0..3, weight `.2`,
  initial active?=false (32 edges); total256.
- **Channels/slots (16):** per region r channels `:ch-cat-r` (K=4 Dirichlet
  Multinomial prior all1) and `:ch-count-r` (Gamma-Poisson Gamma(1,1), K=1
  declared bin `[0,∞)`); slots allocated at fixture init in contract order:
  meta slots `0..7` for region0..7, then channel slots lex region/channel:
  region0 `:ch-cat-0` slot8, `:ch-count-0` slot9, ..., region7
  `:ch-cat-7` slot22, `:ch-count-7` slot23; total24 slots; deterministic
  initial sufficient stats/counts from seed601.
- **Candidates/decision heads (8):** candidate IDs `:m0..:m7`; A1 arbiter
  width40 seed601 all active; per-candidate inert decision head state:
  option-value vector length2 and visit counts from seed601; schema hash
  `decision/v1`; candidate context psi sparse vector width40 with 4 features
  derived deterministically per event.
- **Event/workload data (seed601, t=1..3000):** active columns = region
  `(t-1) mod 8` (8 columns); 16 channel outcomes per event deterministic
  formulas from seed601 (count `outcome=(t+2r) mod 10`; categorical
  `outcome=(t+r) mod4`); candidate evidence/proposal inputs deterministic from
  seed601; no column/region/slot/membership structural transitions occur over
  3000 events (columns stay active every 8 events; internal edges refreshed;
  cross edges inactive; selected existing edges with only one active endpoint
  use frozen `e=0.0` (so cross edges decay/prune deterministically as
  affinity-only bookkeeping, not a region-map/lifecycle transition); assert
  structural/output epochs unchanged and no column/region/slot/membership
  transitions over3000 events.

### 5.2 Timed operations

- **Singleton generic update (warmup1000, timed2000 events):** one full
  committed observation batch per event on the evolving reference fixture:
  staging/validation; affinity due-event scheduler processing + bounded
  touched-pair updates (<=64) + lifecycle eligibility checks (no transition);
  belief-node + calibration updates for all 16 channels; decision-head update
  for 8 candidates; arbiter `select`; arbiter `observe` on every event
  (worst-case); emission/commit bookkeeping. Target median `<=0.1 ms`, p99
  `<=0.5 ms`.
- **Structural epoch commit (warmup200, timed1000):** four immutable prepared
  templates derived from reference fixture seed601: T0 death (region counter
  199), T1 birth (4-column component birth_counter49), T2 merge
  (merge_counter99 inter affinity `.8`), T3 split (split_counter99, two
  size4 components cross `.10`); each template uses the same 64 columns/
  256 stored edges/16 channels/8 candidates and yields 8 active regions
  after its committed transition (pre-template has the corresponding pending
  death/birth/merge/split structure). Timed loop
  cycles k mod4; fresh template clone outside timed interval; timed commit
  covers staging + event record, due-processing/pair updates, full lifecycle
  precedence/transfer/remap/slot allocation/placement/consumer-remap/belief/
  decision updates/emission with one structural epoch increment. Target
  median `<=0.5 ms`, p99 `<=2.0 ms`.
- **Scaling cases (seeds 800..805, warmup100, timed200 events each):**
  base `(regions8,channels16,candidates8,seed800)`;
  r64 `(64,16,8,801)`; r256 `(256,16,8,802)`; c64 `(8,64,8,803)`;
  m32 `(8,16,32,804)`; max `(256,64,32,805)`; 8 columns/region, region ring/
  internal edges generated deterministically from seed, channels round-robin,
  candidate features generic; report median/mean/p99/state bytes/table
  counts; assert no M^2 tables, degree caps enforced, memory fits declared
  linear complexity.
- **Checkpoint fixture (reference seed601; warmup10, timed100 save+restore):**
  canonical EDN serialization of complete checkpoint state; bytes measured as
  UTF-8 length of canonical EDN; target median save+restore `<=50 ms` and
  size `<=5 MB`; report bytes/ms; checkpoint contents verified exact restore.
- **Separate timing/numeric reporting:** `perf.edn` holds all timings/scaling/
  checkpoint measurements and is excluded from same-seed numeric equality;
  `summary.edn`/`rows.edn`/`calibration.edn` hold deterministic numeric
  results only. Runner writes artifacts to `bench/results/s1c-c0/`.

---

## 6. C0 acceptance, tests-first, and commit sequence

### 6.1 Required tests/assertions

All contract invariants from `docs/S1C-CONTRACT.md` are tested, including at
minimum:

1. **Input contract/engine-generic:** generic entities/events/channels/hints/
   action-efference/goals validation; no required self token; engine
   `src/holon/region/` token scan absent of forbidden domain tokens
   (`doom|vizdoom|health_gathering|defend_the_center|ammo|enemy|threat|pickup|
   bnm|cities|countries|market|stock|supply-chain|network|hostname|protocol|
   repo-token|treesitter` word/token regex); domain fixtures only outside
   engine src; default-off bit-identical (existing engine paths unchanged when
   C0 not invoked; bridge disabled no-op/state identical); BeliefSignal schema
   validation + inert bridge cadence/bidirectional event/action plumbing.
2. **IDs/epochs/commit/rollback:** `col:`/`region:` monotone never-reused IDs/
   counters/tombstones; scope mapping independence/stale rejection;
   `stream_event_index==observation_epoch` shared counter including empty
   observation event; no structural-only transaction; region-map/output epochs
   only on changes; precedence death>birth>merge>split>placement, deferral,
   rollback leaves epochs/counters/state/ledger bit-identical; full checkpoint
   content/RNG/schema hashes/exact restore/version-epoch mismatch/explicit
   versioned remap/mid-lifecycle checkpoint/rollback.
3. **Affinity/lifecycle/placement/transfer:** all row-8b fixtures exact
   expected events/counters; bounded pair cap64/ring/priority/touch/reschedule/
   cancel/lazy-decay exact; column birth window/gap reset/death; region birth/
   split (all k, size rule, survivor/siblings)/merge (descending/transitive/
   incompatible)/death/placement/unique-address collisions; SCC hierarchy/
   recurrent; split/merge transfer exclusive/shared/head/schema mismatch;
   SHA-256+full canonical equality collision guard; identity persistence across
   layout churn.
4. **Code space:** slot layout/one-hot validation/K>15 multi-block mapping/
   metadata replication/declared support bins/support hysteresis; deterministic
   allocation/never reuse; capacity exhaustion rollback + versioned expansion
   remap/output epochs; remap ledger schema/audit.
5. **Beliefs/calibration:** all v1 channel types/priors/lazy same-epoch attach/
   sufficient stats/predictive/uncertainty/precision/regime/forecast-ledger
   hooks/transfer/checkpoint; all §4 generators/seeds/metrics/tolerances/
   cold-start/abstain/backoff/missing-exclusion tests actual calibration
   (ECE/log-score/coverage/PIT/anomaly FPR/detection/CUSUM exact event2504).
6. **Cross-domain/mixed controls:** Doom-reference synthetic/bnm-like/network-
   like/repo E3 adapters validate generic contract; mixed-input withheld
   channel/modality/self labels; swapped self-label construction identical/
   evaluation-only; swapped action/efference generic channel behavior; direct
   affinity-community parity exact; stationary-input false-repartition/churn
   control zero transitions after event200; identity churn.
7. **Performance/artifacts:** §5 benchmark measurements meet targets
   (singleton median<=.1 ms/p99<=.5 ms; epoch median<=.5 ms/p99<=2 ms;
   checkpoint <=50 ms/<=5 MB; scaling/linear caps reported); runner writes
   `bench/results/s1c-c0/{summary.edn,rows.edn,calibration.edn,perf.edn}`;
   same-seed rerun numeric artifacts exact excluding timings.

### 6.2 Commit sequence (no C0 code before this pre-reg is reviewed/frozen)

1. Docs-only C0 pre-registration amendment `docs/S1C-C0-PREREG.md` + row-13
   table erratum in `docs/S1C-CONTRACT.md` (this commit), pushed.
2. Failing tests commit: add the 13 engine test namespaces, bench
   fixture/harness test namespace, and runner registrations (plus minimal test
   skeleton requirements) before implementation; observed failing due missing
   `holon.region.*`/C0 bench namespaces.
3. Implementation commit(s): generic engine `src/holon/region/*` modules and
   `bench/src/holon/bench/s1c_c0*.clj` fixtures/generators/bench/runner; no
   existing defaults/Doom/scenario/official artifacts changed; all C0 tests
   green; engine/bench/demo suites green.
4. Results/artifacts commit: `bench/results/s1c-c0/` numeric+perf artifacts and
   `docs/S1C-C0-RESULTS.md` reporting suite counts, all fixture/calibration
   outcomes/tolerances, latency/scaling/checkpoint measurements, deterministic
   same-seed reproduction (timing excluded), engine-token scan, default-off
   evidence, and confirmation parked S1b-2 remains untouched/uncommitted.

No C1/C2 implementation or Doom runs are part of C0. Parked S1b-2 remains
uncommitted/unstaged/untouched.
