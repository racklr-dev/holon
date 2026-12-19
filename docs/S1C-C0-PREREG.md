# S1c C0 pre-registration amendment (components, fixtures, generators, calibration, benchmarks, tests)

Status: **Revision 3 — C0 scaling fixture schedule amendment accepted
(2026-12-19)**. Revision 3 is the user-approved Option 1 amendment in
`docs/S1C-C0-SCALING-AMENDMENT-PROPOSAL.md`: for scaling fixtures with
`R>25`, each event observes the deterministically offset active-region set
`{(t-1) mod R, ((t-1)+128) mod R}` (deduplicated), keeping revisit gap
`<=128 < death patience 200` and the frozen no-structural-transition
assertion; `R<=25` cases are unchanged. Dimensions/edge/channel/candidate
formulas, seeds, targets, artifact schemas (except the revision field,
`c0-prereg-revision 3`) and all other frozen decisions are unchanged. This
freeze commit is `8559b9b` (recorded in
`docs/S1C-C0-SCALING-AMENDMENT-PROPOSAL.md`).

Revision 2 — docs-only C0 pre-registration amendment for review
(2026-12-18) resolved build-review items C1-C5 against the frozen S1c
contract (`docs/S1C-CONTRACT.md` Revision 4, `99afc52`, plus the §12
clarification errata in this docs commit). It freezes the C0-scope
implementation, fixture/generator parameters, seeds, test lists/registrations,
acceptance checks, artifact schemas, and benchmark workloads before any C0
code, tests, or runs. Nothing in `src/holon`, `bench/src`, or test suites
changes until this amendment is reviewed and frozen. Parked S1b-2 work and
accepted A1/v5 artifacts remain untouched.

Revision 1 (`21a380a`) also fixed the contract row-13 Markdown pipe erratum;
all 37 freeze-map rows have exactly 4 cells. Revision 2 adds the contract
clarification erratum for operational calibration/benchmark details in
`docs/S1C-CONTRACT.md` §3/§7.5 and a new §12 summary; no contract decision
changes apart from those docs-only clarifications.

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
| `src/holon/region/lifecycle.clj` | column pending-window birth/death; region birth (`size>=4`, mean active affinity `>=.30`, patience50), threshold-component split (`split_cut=.15`, patience100, all components>=4, no upper cap, deterministic survivor/siblings), inter-mean merge (`merge_link=.35`, patience100, descending order/transitive counter inheritance, survivor), death (200), placement (norm .25/cos .50/medoid/unique address/patience20), transfer/merge formulas, remap records, dodeca resolution-3 cell mapping |
| `src/holon/region/codespace.clj` | 4096 x 32-bit configurable sparse one-hot/block slot allocator; meta/channel/block keys; frozen slot layout; K>15 `block=floor(k/15)`/`bit=17+(k mod 15)`; declared support bins; support hysteresis `.15/.05`; metadata replication; deterministic lowest-free allocation; never reuse/tombstones; `:region-code-space-exhausted` rollback + versioned expansion/remap ledger; output epochs |
| `src/holon/region/provenance.clj` | provenance DAG links, SCC condensation and hierarchy levels (raw=0; level = `1+max(acyclic region input level)`, SCC members share level), recurrent edge set separated from hierarchy, spatial/temporal provenance join records |
| `src/holon/region/calibration.clj` | `CalibratedSignal` records + operational calibrators: raw-score-binned hierarchical Beta-Binomial predicted-feature calibration (10 equal-width bins, context->channel->global, min50), burst-miss fixed-edge 10-bin Beta reliability (rolling500 outcomes), adaptive/history-100 rolling-500 empirical Beta tail anomaly (`:anomaly-pvalue`/`:anomaly-log-likelihood`/`:anomaly-score`), readout Dirichlet(alpha=1)+grid-temperature (grid `.50..3.00` step `.05`) log-linear pooling, Gamma-Poisson exposure-scaled intervals/PIT/`precision_norm` (declared K=16 support bins), CUSUM regime flags, cold-start/min-sample/backoff/abstain fallback, metric helpers (ECE/Brier/log-score/coverage/PIT/FPR) and ledger/calibrate integration |
| `src/holon/region/belief.clj` | per-region meta node + lazy/first-observation same-epoch channel nodes; v1 channel likelihoods/priors (Gamma-Poisson Gamma(1,1), Beta-Binomial Beta(1,1), Dirichlet-Multinomial Dirichlet(1..K), binned-categorical K<=64); sufficient stats, posterior predictive/uncertainty/precision/regime/source weights, schema hash, transfer/merge/archive, forecast-ledger hooks, O(1) updates |
| `src/holon/region/decision.clj` | C0 generic **inert decision-head state container only**: schema hash, option values/confidence/visit counts/last-event bookkeeping, exact inert `advance-head` update (visits++ and confidence recompute from stored option values; no option-value/proposal learning), transfer/merge formulas (`n_eff`-weighted average), archive, checkpoint state; **no learning/EFE/EVC/proposal logic in C0** (explicit C1 boundary) |
| `src/holon/region/bridge.clj` | `BeliefSignal` schema validation + single opt-in `RegionBeliefBridge` event/channel bus for unified and agent env loops: committed-batch publication/subscription cadence, action/efference/outcome generic channel plumbing, bidirectional inert relay, default-off no-op/bit-identical behavior; no policy/arbiter decision integration in C0 (C1 boundary) |
| `src/holon/region/checkpoint.clj` | checkpoint schema/encode/decode/restore for all state including IDs/counters/epochs/tombstones/scope mapping/slots/ownership/remap ledger/provenance/affinity/lattice/belief/decision state/consumer remap/RNG registry/all RNG states/schema hashes; exact restore, deterministic version/epoch mismatch errors, explicit versioned remap ledger, rollback/error semantics |
| `src/holon/region/state.clj` | `make-state` (deterministic seams `:initial-columns`/`:initial-regions`/`:initial-edges`/`:initial-channels`/`:initial-placement`/`:initial-counts`/`:position-schedule` for fixtures/checkpoints), atomic batch commit (`observation/stream_event_index` shared counter; region-map/output epochs; §2.1 ordering death>birth>merge>split>placement; due-event processing before lifecycle; clone rollback), public C0 API for step/commit/inspect; no defaults changed |

**Explicit C0→C1 boundaries (deferred, justified):** C0 implements generic
region/lifecycle/calibration/belief/decision-state/bridge/checkpoint
infrastructure and inert state transfer. C1 pre-registration (row 23) freezes
and implements active decision-head learning/proposals, EFE/EVC/trusted
override/proper-horizon arbiter updates, region/lattice signal integration
into policy/arbiter decisions, hierarchical message learning, and the
independent decision-performance/agency gates. C0 does not implement C1
learning, EFE/EVC, hierarchy messages, or decision proposals; its benchmark
arbiter calls are only the accepted A1 generic arbiter over fixture psi
features (worst-case every-event observe per contract §7.5), and its
decision-head update is the explicit inert bookkeeping operation defined in
§5.1. C0 does not run decision-quality or Doom experiments.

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

`deps.edn` already gives `:test` extra-paths `["test" "bench/src"]`, so
`calibration_test.clj` and `cross_domain_test.clj` may require the generic
bench generators without adding paths/deps to engine or changing default
defaults; no new runtime dependency is added. Test-runner registration adds
the 13 namespaces to `holon.test-runner/test-namespaces`; default behavior of
existing engine namespaces is unchanged.

New bench fixture/generator/runner files (outside engine src):
`bench/src/holon/bench/s1c_c0_fixtures.clj` (rows 5b/8b + domain/mixed
fixtures), `bench/src/holon/bench/s1c_c0_calibration.clj` (row 11b
generators/statistical helpers), `bench/src/holon/bench/s1c_c0_bench.clj`
(row 21b workload/scaling/checkpoint timing + exact C0 inert decision/arbiter
ops), `bench/src/holon/bench/s1c_c0.clj` (runner), and
`bench/test/holon/bench/s1c_c0_test.clj` registered in
`bench/test/holon/bench/test_runner.clj`. Fixtures are generic/domain data
outside engine src; engine namespaces never require them.

Runner command (from repo root):
`jolt -M:bench -m holon.bench.s1c-c0` writing
`bench/results/s1c-c0/{summary.edn,rows.edn,calibration.edn,perf.edn}` and
exiting non-zero if any frozen `:pass?` check is false. Deterministic numeric
files are `summary.edn`, `rows.edn`, `calibration.edn`; they contain **no**
timing/host/path fields. `perf.edn` is the only timing/measurement file and is
excluded entirely from same-seed numeric equality. Same-seed reruns must
reproduce `summary.edn`, `rows.edn`, and `calibration.edn` byte-for-byte
canonical EDN.

---

## 2. Row 5b: column/atom fixtures (`s1c_c0_fixtures.clj`)

C0 uses **1-based committed event indices** (`t=1` first committed event;
`observation_epoch`/`stream_event_index` start at 0 and become `t` after commit
`t`); trailing window at `t` is `[max(1,t-19), t]`. Atom slices are sparse
single-atom feature tokens (feature indices in `[0, W_slice)`).

- **`:col-window-boundary` (seed 101, 260 events, 5 atoms):** atoms
  `[:a0 :a1 :a2 :a3 :a4]` slices `{:a0 [0] :a1 [1] :a2 [2] :a3 [3] :a4 [4]}`.
  Stream: `t=1` all five; `t=20` `[:a0 :a1 :a3]`; `t=21` `[:a2 :a4]`; `t=22`
  `[:a2]`; `t=23..260` empty. Expected: t=20 births `col:0`(:a0), `col:1`(:a1),
  `col:2`(:a3) sorted atom order; `:a2` t=21 window `[2,21]` count1 no birth,
  t=22 `[3,22]` includes21,22 -> `col:3`(:a2); `:a4` t=21 gap20 no birth,
  pending t=21 evicted at t=41 window `[22,41]` empty; `col:0..2` last active
  t=20 die t=220; `col:3` last active t=22 dies t=222; IDs tombstoned/never
  reused; active columns empty after t=222.
- **`:col-property-*` (seeds 102, 103; 500 events; 8 atoms `:b0..:b7`,
  slices `[[0]..[7]]`):** t=1..290: `k=1+next-int!(rng,2)`, choose `k`
  distinct atom indices via `next-int!(rng,8)` rejection on duplicate
  (sorted atom IDs); t=291..500 empty. Frozen assertions: pending buffer
  equals observations in `[t-19,t]`; birth iff atom's 2nd observation in
  window, allocated sorted atom order; IDs monotone/unique;
  last-observation+200 death exact; pending evictions exact; same-seed rerun
  state/IDs bit-identical; checked every event both seeds.

---

## 3. Row 8b: lifecycle/placement/topology/edge/code-space/checkpoint/domain fixtures

### 3.1 Affinity scheduler and bounded-update fixtures (seeds 201-205)

All use `alpha_co=.05`, `alpha_decay=.001`, `membership_patience=20`,
`a_enter=.30`, `a_exit=.10`, initial `last_event=1`; effective affinity at
event `t` is `a_stored*(0.999)^(t-last_event)`. Empty observation records
after fixture initialization (columns stay alive, <200 events). Frozen
evidence rule for selected pairs: existing edge selected by adjacency with
only one active endpoint and no explicit hint receives `e=0.0`; both endpoints
active (co-activity) or selected new ring pair uses `e=1.0`; explicit hints use
contract weights.

- **`:aff-evict` (seed 201):** cols c0,c1; stored `.105`, active true,
  evict_counter0; 100 events. Effective at event49
  `0.100076644172 > .10`, event50 `0.099976567528 <= .10` -> crossing event50;
  counter starts50 completes event69 (`50+19`); active true through68, false
  from69; no earlier/later due entry; columns alive100.
- **`:aff-promote` (seed 202):** stored `.35`, active false, counter0; 60
  events. Condition `a>=.30` holds events1..155 (event155
  `0.300022089350`, event156 `0.299722067260`); promotion completes event20
  (`1+19`); active false through19, true at20; counter reaches20.
- **`:aff-promote-reset` (seed 203):** stored `.302`; event7
  `0.300192523965` counter7; event8 `0.299892331441 <.30` counter resets0;
  no promotion through event50; active false.
- **`:aff-reschedule` (seed 204):** active edge `.105` as `:aff-evict`;
  explicit `:affinity` hint weight `.5` touches pair at event55: effective
  `.099477683457`; updated `a' = .95*.099477683457 + .05*.5 =
  0.119503799284 > .10`, evict_counter0, stale due69 entry ignored via
  scheduler version. Next crossing analytically event234 (event233
  `0.100008892263 > .10`, event234 `0.099908883370 <= .10`); evict counter
  starts234 completes253; active true through100, no eviction by100.
- **`:aff-lifecycle-graph` (seed 205):** 4 cols c0..c3 all 6 pair edges
  stored `.35` active false counter0; 80 events. All edges promote at event20
  (effective internal mean `0.343409512203 >= .30`); region birth counter
  starts event20 and persists events20..69 -> `region:0` born event69 with
  members `[col:0..col:3]` (mean at69 `0.326980040824 >= .30`); no earlier
  birth; columns alive80.

### 3.2 Lifecycle/placement/hierarchy fixtures (seeds 301-315)

Fixtures use `make-state` `:initial-columns`/`:initial-regions`/
`:initial-edges`/`:initial-channels`/`:initial-placement`; initial columns
`birth_event=0`, first committed event t=1. Empty observations advance events.
**Tie-break key (frozen):** sorted column-ID vectors are sorted and compared
lexicographically by canonical ID string (`pr-str`, e.g. `"col:10" < "col:4"`).
Placement columns unit vectors map to dodeca resolution-3 cell via
`holon.spatial/lon-lat->cell([180/pi*atan2(y,x), 180/pi*asin(z_clamped)],3)`;
nearest-free cell = BFS hop distance over `holon.spatial/cell-neighbors` at
resolution3, tie lowest unsigned 64-bit cell ID; a displaced placement stores
its raw target cell separately from assigned cell so it does not re-trigger.

- **`:life-birth-basic` (seed 301):** 8 cols c0..c7; active complete graph
  `{c0..c3}` affinity `.9`, c4 isolated; 60 events. `region:0` born event50
  members `[col:0..col:3]` (mean `.9*.999^49=0.856942007385 >= .30`, size4,
  patience50); no region for c4.
- **`:life-birth-interrupt` (seed 302):** same cols, complete `{c0..c3}`
  initial active affinity `.305`; event17 `0.300156429754 >= .30`, event18
  `0.299856273324 < .30` resets birth counter; no region through100.
- **`:life-split-basic` (seed 303):** precreated `region:0` 8 cols c0..c7,
  meta slot0, channels lex `:ch-a`(slot1) provenance columns `{c0,c1}`,
  `:ch-b`(slot2) `{c4,c5}`, `:ch-c`(slot3) `{c1,c4}`; decision head state A
  (schema `decision/v1`, values `[1,0]`, visits10); internal cliques
  `{c0..c3}` and `{c4..c7}` affinity `.8`, all 16 cross pairs `.10` inactive;
  120 events. Split at event100 (cross `<.15` removed; 2 comps size4 persist
  events1..100; internal effective `.724558275967`, cross
  `.090569784496`). Survivor `region:0` `{c0..c3}` (tie lex lower), new
  `region:1` `{c4..c7}`. `:ch-a` survivor keeps state/slot1; `:ch-b`
  exclusively sibling receives exact copy and new slot5, old slot2
  tombstoned; `:ch-c` spans both -> survivor keeps joint state/slot3, sibling
  fresh prior node (`partial_channel_split=true`) slot6; survivor decision
  head A, sibling fresh prior head; sibling meta slot4 allocated first then
  channels lex `:ch-b` slot5, `:ch-c` slot6; output epoch1, region-map
  epoch1, remap entries; parent snapshot archived; no further transitions
  through120.
- **`:life-split-k3` (seed 304):** precreated `region:0` 12 cols c0..c11,
  three cliques size4 affinity `.8`, all cross `.10`; 120 events -> split at
  event100 into 3 components. Canonical-string tie key: survivor `region:0`
  `{c0..c3}`; sibling sorted vectors compare `{c8..c11}` sorted
  `["col:10","col:11","col:8","col:9"]` before `{c4..c7}`
  `["col:4","col:5","col:6","col:7"]` because `"col:10" < "col:4"`, so
  `region:1`=`{c8..c11}`, `region:2`=`{c4..c7}`.
- **`:life-split-ineligible-small` (seed 305):** precreated region components
  sizes3 and5 separated cross `<.15`; 150 events -> no split; columns alive.
- **`:life-merge-basic` (seed 306):** precreated `region:0` `{c0..c3}`,
  `region:1` `{c4..c7}`; internal `.8`; all16 cross pairs `.6`; metadata/
  slots meta0/ch-shared1(region0), meta2/ch-shared3(region1). `:ch-shared`
  Gamma-Poisson matching schema: counts3/exposure2 vs counts5/exposure4
  (combined8/6, posterior recomputed from prior Gamma(1,1));
  `:ch-incompat` in both with K4 vs K5 schema; decision head matching schema
  weights `wA=[1,0], nA=10`, `wB=[0,1], nB=30` -> combined `[.25,.75]`;
  `:ch-incompat-head` mismatched decision schema. 120 events -> inter
  `.6*.999^99=0.543418706975 >= .35` persists100 -> merge event100 survivor
  `region:0` size tie lower; `:ch-incompat` and mismatched head survivor kept,
  retired archived with `:incompatible_state_retained`; retired slots
  tombstoned; output epoch1; remap retired->survivor.
- **`:life-merge-transitive` (seed 307):** regions A/B/C (`region:0/1/2`),
  each 4 cols, internal edges `.8`; initial pair inter affinities A-B `.8`,
  A-C `.7`, B-C `.6` (uniform cross-pair stored weights); at event100
  effective affinities: A-B `.8*.999^99=0.724558275967`, A-C
  `.7*.999^99=0.633988491471`, B-C `.6*.999^99=0.543418706975`; all
  merge_counter99, internal `.8`.
  120 events. Frozen transitive counter rule: at event100 eligible pairs
  descending inter `(A,B)` merges first (survivor `region:0` 8 cols);
  recomputed inter(`region:0`,C) over all cross member pairs = average of
  A-C and B-C effective affinities = `0.588703599223 >= .35`; combined
  persistence counter inherits max constituent counter 99 and reaches100 on
  the current event, so `region:2` merges same event100 into `region:0`;
  final `region:0` 12 cols, remap entries for region1 then region2, region1/2
  tombstoned. No second-event delay.
- **`:life-merge-ineligible` (seed 308):** cross inter `.34` decays to
  `.34*.999^149=0.292911661774`; 150 events -> no merge.
- **`:life-death` (seed 309):** precreated `region:0` 4 cols/meta/channel
  state; 210 events -> columns inactivity200 at event200, region inactivity200
  at event200. Frozen intra-death order: column deaths first in ascending
  canonical column ID, then region deaths in ascending canonical region ID;
  region death does not auto-kill still-active columns (they become
  ungrouped); death retires region/columns, archives state, tombstones slots,
  IDs retained tombstones, no reuse through210. `:life-death-empty` (309b:
  precreated region empty members) dies event1.
- **`:life-precedence-conflict` (seed 310):** explicit initial state event1:
  24 columns col:0..23; regions:
  `region:0`={col:0..3} meta0 + `:ch-shared` slot1 (K2 counts[2,1]);
  `region:1`={col:4..7} meta2 + `:ch-shared` slot3 (K2 counts[1,3]);
  `region:2`={col:8..15} meta4 + `:ch2` slot5 (provenance spans both
  components); `region:3`={col:20..23} meta6 + `:ch3` slot7, region
  inactivity199 and cols20..23 inactivity199; ungrouped cols16..19 complete
  active edges `.8` birth_counter49; `region:0`+`region:1` all16 cross edges
  `.8` merge_counter99; `region:2` two size4 cliques `{8..11}`,`{12..15}`
  internal `.8`/cross `.10` split_counter99; all initial placement_valid?
  false (old target invalid), exact per-column positions: cols0..7 (merged
  region0 members: initial region0 cols0..3 and region1 cols4..7) and
  cols8..11 (region2 survivor component) are `[1,0,0]`; cols12..15 (new
  sibling region5) are `[0,1,0]`; cols16..19 (new region4) are `[0,0,1]`;
  cols20..23 (dying region3) are `[0,0,-1]`; initial next counters
  region=4, column=24. Empty event record. Expected at event1 after
  due/pair processing and death>birth>merge>split>placement:
  (1) death: cols20..23 tombstoned (sorted), region:3 members empty dies;
  slots6,7 tombstoned; (2) birth: `region:4`={col:16..19}, meta slot8;
  (3) merge: pair count100 -> survivor `region:0`={col:0..7}; shared channel
  combined counts[3,4], slot1 survives; `region:1` meta2/channel3 tombstoned,
  transfer `:combine`; (4) split: `region:2` split count100 -> survivor
  `region:2`={col:8..11} keeps meta4/ch2 slot5 joint; new `region:5`=
  `{col:12..15}`, meta slot9 allocated then fresh prior `:ch2` slot10
  (`partial_channel_split=true`); (5) placement: all re-evaluated sorted
  active region IDs: `region:0` raw cell
  `5593470737194156032` (from `[1,0,0]`) gets raw cell; `region:2` same raw
  cell displaced to nearest-free hop1 lowest unsigned cell
  `5575456338684674048`; `region:4` raw cell
  `279223176896970752` (from `[0,0,1]`) assigned; `region:5` raw cell
  `-6368089873101881344` (from `[0,1,0]`) assigned. Region-map epoch 0->1,
  output epoch 0->1, observation/stream epoch 0->1 exactly once. Active
  regions after event1: `{region:0:col0..7, region:2:col8..11,
  region:4:col16..19, region:5:col12..15}`; active columns col0..19 except
  col20..23 dead; tombstones region1/region3, columns20..23, slots2,3,6,7;
  ledger order by `[phase-rank :death0 :birth1 :merge2 :split3 :placement4,
  kind, region-id, channel-id, slot, block-index]`; exact ledger entries:
  deaths (cols20..23 sorted, region3 slots6,7), birth region4 meta8,
  merge region1->region0 shared combine slot3 retired/meta2 retired, split
  region2->region5 meta9/ch2 fresh slot10, placements region0/2/4/5 with
  region2 collision displacement record. Rerun bit-identical.
  **`:life-precedence-defer` (seed 310b):** initial cols col0..4 in
  `region:0` (meta0, channel `:ch-shared` slot1 counts[2,1]), cols5..8 in
  `region:1` (meta2, channel `:ch-shared` slot3 counts[1,3]); internal edges
  `.6`; all 5x4 cross edges `region:0`-`region:1` `.6`; col4
  inactivity_count=199 (staged; last inactive 199 events before t=1); both
  regions placement_valid? true raw/cell targets: region0 cell raw([1,0,0])
  all member positions `[1,0,0]`; region1 raw([0,1,0]) all positions
  `[0,1,0]`; merge_counter99. At event1 empty record: death phase kills col4
  (tombstone), removing it from `region:0` (now cols0..3, size4 tie with
  region1, inter over remaining 4x4 pairs `.6` still >=.35). Because the
  merge endpoint `region:0` was structurally modified by death in this batch,
  merge conflicts with earlier committed transition -> deferred; merge_counter
  preserved at99 (not incremented), no merge ledger/state change; region-map
  epoch 0->1 (column death/membership), output epoch remains0 (no slot
  ownership change). Ledger event1 contains only `:death` col4 from region0
  (region0 membership update). Columns/regions otherwise active. At event2
  empty record: inter effective `.6*.999^1=0.5994 >=.35`; merge_counter
  99->100 -> `region:1` merges into survivor `region:0` (size tie lower ID);
  shared channel combined counts[3,4], retired slots2/3 and region1
  tombstoned, region-map epoch 1->2, output epoch 0->1; final
  `region:0`={col0..3,col5..8}, region1 tombstoned; event2 ledger merge
  region1->region0 + slot retires. Further events no transitions; exact
  rerun.
- **`:life-placement-*` (seed 311):** placement state fields frozen:
  `:placement-valid?`, `:placement-raw-cell` (last committed raw candidate),
  `:placement-cell` (assigned address), `:placement-stable-counter`,
  `:placement-candidate-cell`. On a batch: compute candidate raw cell from
  member positions/weights/medoid; if !valid -> commit immediately this batch
  using collision order; else if candidate == placement-raw-cell -> no change,
  counter0; else if candidate == placement-candidate-cell -> counter++;
  else set candidate=candidate, counter=1; if counter>=20 commit move (update
  raw/cell, counter0). Collision commit processes committing regions in
  ascending canonical region ID; first takes raw cell, later nearest-free
  cell; stores raw candidate separately. Subcases:
  - `:life-placement-centroid` precreated region0 cols u0=[1,0,0],
    u1=normalize([.9,.2,0]) = `[0.976187060184,0.216930457819,0.0]`,
    u2=normalize([.9,0,.2])=`[0.976187060184,0.0,0.216930457819]`, u3=normalize(
    [.9,.1,.1])=`[0.987878339907,0.109764259990,0.109764259990]`, weights1;
    centroid unit `[0.993195662944,0.082347966306,0.082347966306]`, mean
    cosine `0.991811736420 >= .50`, norm1>=.25 -> candidate cell
    `5701557128251047936`; initial valid target `placement-raw-cell=
    placement-cell=279223176896970752` (raw([0,0,1])); 25 empty events ->
    candidate unchanged events1..20 -> commits at event20 to cell
    `5701557128251047936`; no commits before20 or events21..25.
  - `:life-placement-dispersed` region1 positions opposite pairs
    `[1,0,0],[-1,0,0],[0,1,0],[0,-1,0]` weights1 -> sum norm0<.25
    dispersed; affinities c0-c1=.5,c0-c2=.4,c0-c3=.3,c1-c2=.2,c1-c3=.1,
    c2-c3=.1 -> medoid c0 -> candidate raw([1,0,0])=
    `5593470737194156032`; initial valid target raw([0,0,-1])=
    `-5179139571476070400`; commits event20 to `5593470737194156032`.
  - `:life-placement-collision` regions region2,region3 both member positions
    `[1,0,0]` -> candidate `5593470737194156032`; valid initial targets
    region2 raw([0,0,1])=`279223176896970752`, region3 raw([0,0,-1])=
    `-5179139571476070400`; event20 commits sorted IDs: region2 gets
    `5593470737194156032`, region3 gets nearest-free lowest unsigned hop1
    neighbor `5575456338684674048` (neighbors sorted unsigned; base cell
    occupied by region2; old targets not hop1 neighbors); records collision/
    displacement; both committed `placement-raw-cell=5593470737194156032`;
    no changes events21..25 (candidate matches raw cell).
  - `:life-placement-invalid-target` precreated region0 with
    `:initial-placement nil` (valid? false), same centroid positions ->
    candidate computed and committed immediately at event1 to
    `5701557128251047936` (not event20); stable thereafter.
- **`:hier-chain-cycle` (seed 312):** R0 raw-only; R1 consumes R0; R2 consumes
  R0,R1; SCC R3->R4->R5->R3 with R2->R3; R6 consumes R3. Levels
  R0=0,R1=1,R2=2,R3=R4=R5=3,R6=4; recurrent edges exactly
  `{R3->R4,R4->R5,R5->R3}`; acyclic edges excluded; deterministic SCC order.
- **`:identity-churn` (seed 313):** bootstrap 8 cols col0..7, two regions
  `region:0`={col0..3}, `region:1`={col4..7} via fixture, initial positions
  θ_i=2πi/8 `[cos θ_i,sin θ_i,.1]` normalized, valid initial placement;
  300 events alternating active groups A(col0..3) even t / B(col4..7) odd t
  (columns/regions stay alive); fixture position schedule updates member
  positions at t=50,100,150,200,250,300 (at t=50k, k=1..6: rotate positions
  by `π/3*k` about z-axis, renormalize) through deterministic fixture seam
  `:position-schedule`; exact seam ordering: scheduled position updates apply
  after event t placement check/commit and before event t+1 (so rotation at
  end of t=50 first changes candidate at t=51; counter starts1 at t=51 and
  reaches20 at t=70; rotations at t=50,100,150,200,250 commit at
  t=70,120,170,220,270; rotation at t=300 would first be seen at t=301 and
  would commit at t=320 beyond the 300-event run, so no commit occurs after
  t=270); IDs/counters/tombstones never reused; column/region identity sets
  constant; persistence1.0 retained IDs;
  address/placement change entries recorded; scope mapping stays independent
  and stale scope epoch rejected; deterministic rerun.
- **`:stationary-input` (seed 314):** 8 atoms a0..a7 slices0..7, groups A
  `{a0..a3}`/B `{a4..a7}`; 1000 events: even t active A, odd t active B.
  Columns born: t=3 active B second obs -> col:0..3 = a4..a7; t=4 active A
  second obs -> col:4..7 = a0..a3. Exactly two regions born by event<=140
  (design calculation events~85/86; IDs region:0 = {col:0..3}, region:1 =
  {col:4..7} in birth order); zero region/column births, splits, merges,
  deaths, placement/address changes in events201..1000 (false-repartition0,
  churn0); identity persistence1.0; direct affinity reference partition exact
  `{col:0..3}`,`{col:4..7}` matching `{a4..a7}`,`{a0..a3}`; same-seed rerun
  bit-identical.
- **`:scope-mapping` (seed 315):** create `scope/f1`->`col:0,region:0`,
  `scope/c1`->`col:1,region:0` versioned mapping epoch1; mapping updates at
  region-map epoch; stale scope epoch/ID lookup deterministic error; scope ID
  never used as region/column ID or construction; checkpoint restores mapping
  exactly.

### 3.3 Code-space/schema/checkpoint fixtures

- **`:code-slots` (seed 319):** precreated `region:0` channels lex
  `:ch0-k16` (K=16 categorical), `:ch1-k31` (K=31 categorical), `:ch2-k1`
  (K=1 count declared bin `[0,∞)`); meta slot0; allocation meta0,
  `:ch0-k16` blocks0/1 -> slots1/2, `:ch1-k31` blocks0/1/2 -> slots3/4/5,
  `:ch2-k1` block0 -> slot6 (7 slots total). Outcome mapping:
  `k=14 -> block0 bit31`; `k=15 -> block1 bit17`; `k=30 -> block2 bit17`.
  Block outcome ranges: slot1/block0 categories0..14; slot2/block1
  categories15 only (bit17); slot3 block0 0..14; slot4 block1 15..29
  (bits17..31); slot5 block2 category30 only (bit17). Metadata bits0-16
  replicated identically in every block slot of a channel; one-hot validation;
  support hysteresis: mass .14 unset, .16 set, .06 remains set, .04 unsets;
  invalid/non-positive K or missing support-bin schema deterministic error.
- **`:code-exhaustion` (seed 320):** `region_code_slots=4`; precreated region
  meta/channels fill slots0..3; new channel allocation fails
  `:region-code-space-exhausted`, full rollback leaves epochs/counters/state/
  allocations bit-identical; explicit versioned expansion bumps code-space
  version, allocates new-version slots, records ledger `:code-space-expand`,
  output epoch bump, old slots tombstoned; remap/repair without explicit
  version error deterministic.
- **`:schema-incompat` (seed 322):** merge regions same channel ID K4 vs K5
  and different decision schema; digest mismatch and full canonical equality
  both reject combine; survivor state kept, retired archived, incompatibility
  recorded; direct helper test with same SHA-256 digest but differing
  canonical schema returns incompatible (full equality enforced); transfer
  tests exclusive/shared/sibling channels/decision heads per §2.5.
- **`:checkpoint-*` (seeds 316,317,318):** full state checkpoints before,
  during, after split/merge/death/remap: includes all named RNG streams
  (`:sampling :birth-jitter :slot-allocation :arbiter :calibration
  :bootstrap`), schema digests/full schemas, epochs/counters/tombstones, scope
  mapping, slots/ownership/remap ledger, affinity due-event heap/edge states,
  provenance/recurrent, belief sufficient stats, decision state, consumer
  remap; exact restore bit-identical and deterministic continuation; version/
  epoch mismatch for each RNG/schema errors deterministically; explicit
  versioned remap accepted/recorded; mid-remap checkpoint exact; injected
  validation/resource error during commit leaves pre-batch snapshot
  bit-identical.

### 3.4 Cross-domain/mixed-input/direct-parity fixtures (seeds 401-405)

All fixtures are adapters outside engine src translating generated data to the
generic input contract in `bench/src/holon/bench/s1c_c0_fixtures.clj`; engine
namespaces never require them and contain no domain tokens. **Variant
definitions shared below** unless overridden:
`:full` supplies all generic observations, action/efference channels, and
optional hints; `:withheld-channel-ids` renames every channel ID to
deterministic opaque `:ch-0` through `:ch-(n-1)` in adapter declaration order (values
unchanged); `:withheld-modality-anchors` removes optional coordinate/modality
anchor metadata (event coactivity/group evidence unchanged);
`:withheld-all-hints` removes all optional hints (temporal co-activity alone);
`:withheld-self-label` omits evaluation-only self label metadata (engine
construction input identical to `:full`); `:swapped-self-label` swaps
evaluation-only self label to another entity (engine construction input and
state identical to `:full`); `:swapped-action-efference` sets new event
action value := old event efference value and new event efference value :=
old event action value (construction region/partition identical; exact
action/efference sufficient-stat difference specified in Doom fixture
below); `:shuffled-anchors`
deterministically permutes optional evaluation-only coordinate/anchor metadata
among entities (not relation/group evidence; construction input identical to
`:full` for columns/regions/hints). All variants validate the generic input
contract and are deterministic; adapter domain names live only in fixture
evaluation metadata, never in engine construction: opaque IDs are used in all
engine input; original names occur only as fixture labels not passed to engine.

- **Doom-physics-like synthetic (seed 401, 200 events):** 16 entities e0..e15
  grid cells `(i mod4, i div4)`; generic atom/entity IDs (fixture labels only);
  event t=1..200: active group `g=(t-1) mod4` = e_{4g}..e_{4g+3} (co-activity,
  all four observed), deterministic generic action channel
  `:action = :a1 if t mod3=0 else :a0` (200 events: :a1 66, :a0 134),
  efference `:efference = :e1 if t mod5=0 else :e0` (:e1 40, :e0 160),
  generic outcome flags `:hit?` t mod7=0 and `:pickup?` t mod11=0 as generic
  binary channels; full optional coordinate hints updated by grid cell; full
  supplies active-group-local `:groups` hint pairs (weight .5) which never
  exceed co-activity evidence1 (so edge schedule identical to withheld hints).
  Expected all variants: 16 cols born at t5..8 in group order
  col:0..3↔e0..e3, col:4..7↔e4..e7, col:8..11↔e8..e11,
  col:12..15↔e12..e15; exactly 4 active regions by end (design birth order
  region:0..3 for groups0..3 by event<=110; no structural transitions after
  event140); exact partition `{col:0..3},{col:4..7},{col:8..11},
  {col:12..15}`; no cross-group active edges/merges; `:withheld-self-label`
  and `:swapped-self-label` state exactly equal to `:full`;
  `:swapped-action-efference` maps each event old action -> new efference
  and old efference -> new action: full action values (`:a1` when t mod3=0
  else `:a0`; counts `{:a1 66,:a0 134}`) become new efference values, and
  full efference values (`:e1` when t mod5=0 else `:e0`; counts
  `{:e1 40,:e0 160}`) become new action values, so swapped action channel
  sufficient stats are exactly `{:e1 40,:e0 160}` and swapped efference stats
  exactly `{:a1 66,:a0 134}`; all observations/columns/regions/IDs/partition
  identical (documented action/efference channel-stat diff only); withheld
  channel IDs/channel outcomes preserve
  partition/IDs; deterministic same-seed rerun.
- **bnm-like world-map/event table (seed 402, 300 events):** 12 city tokens
  c0..c11; countries blocks `{c0..c3},{c4..c7},{c8..c11}`; macro-regions
  `{c0..c7},{c8..c11}` are evaluation metadata only, never event affinity
  evidence in any variant; optional city coordinates `(i mod4, i div4)` on
  3x4 grid. Event t=1..300: active country block `g=(t-1) mod3` cities
  4g..4g+3 all observed (co-activity); six generic series channels values
  `sin(2π*(t+m)/37)` for m=0..5 (recorded as channel outcomes all six;
  channel updates on t mod13=0 include full six-value record, else same
  deterministic values; event always carries channel values); generic supply
  event flag t mod29=0. `:full` includes active-group-local `:groups` hint
  pairs weight .5 (≤co-activity1). Expected all variants (including
  `:withheld-all-hints` and `:shuffled-anchors`): 12 cols born t4,t5,t6 in
  country order col:0..3↔c0..c3, col:4..7↔c4..c7, col:8..11↔c8..c11;
  exactly 3 regions born by event<=140 (design events93-95; no structural
  transitions after140); exact partition `{col:0..3},{col:4..7},
  {col:8..11}`; region IDs region:0..2 in that sorted order; series/supply
  channel stats deterministic; all variants same partition/IDs. Separate
  direct affinity parity on explicit fixed graph of seed405 (below), not
  asserted from event hints.
- **Network-like traffic generator (seed 403, 300 flow events):** 8 hosts
  h0..h7 in service groups `{h0..h3}`/`{h4..h7}`; event t=1..300 active group
  `g=(t-1) mod2` hosts 4g..4g+3 all observed; event contains 4 generic flow
  records for i=0..3: source h_{4g+i}, destination h_{4g+((i+1) mod4)}, protocol
  label fixture-only `(t mod2)`, size `100+(t*37 mod900)`, anomaly? true
  exactly for t in `{47,113,211,277}` (all 4 records at those events -> exact
  16 anomalous records/1200; deterministic); full includes active-group-local
  `:groups` hint pairs weight .5. Variants include full, withheld protocol
  labels, withheld channel IDs/modality anchors, withheld-all-hints,
  shuffled-anchors. Expected all variants: 8 cols born t3/t4 in group order
  col:0..3↔h0..h3, col:4..7↔h4..h7; exactly 2 regions born by event<=140
  (design ~85-86); no structural transitions after140; exact partition
  `{col:0..3},{col:4..7}`; anomaly flags exact four event indices/16 records;
  protocol labels absent from engine input when withheld, partition/IDs
  unchanged; deterministic rerun. Direct parity on seed405 fixed graph.
- **Repo-token E3 fixture (seed 404):** adapter reads existing deterministic
  `bench/fixtures/holon_567f563_src_holon.edn` via `holon.bench.spatial-eval/
  e3-dataset` (seed default1). Exact frozen counts: 43 source paths, 681
  entities/tokens `e3-t0..e3-t680` in `ids` pr-str sorted order, 1,695 call
  edges / 313 held / 1,382 non-held, 42 groups, 42 hierarchy entries, 1,382
  relation hints (translated generic pairs weight1.0), 1,313 walk steps
  (events t=1..1313; event t observes token index of walk[t-1], action/
  efference constant generic `:act-0`, slice single feature index0); optional
  groups/hierarchy hints translated to generic index sets; expected generic
  contract validation passes, exact counts/order/digest repeated deterministic,
  first walk token index for walk[0] and last index for walk[-1] match dataset
  mapping, no new E3 quality claim, engine receives opaque tokens/no repo
  names. Shared variants apply equivalently (`:withheld-self-label`,
  `:swapped-self-label`, `:swapped-action-efference`, withheld hints); no
  domain imports in engine.
- **Direct affinity-community parity fixture (seed 405):** explicit fixed
  12-column graph col:0..11, blocks `{col:0..3},{col:4..7},{col:8..11}`:
  internal all pairs stored affinity `.8` active true; all cross-block pairs
  stored `.10` active false (total66 edges); initial `last_event=1`; 100
  empty events. Lifecycle: internal active components size4 mean `.8*.999^49=
  0.761726228786 >=.30` persist events1..50 -> regions born event50:
  `region:0`={col:0..3}, `region:1`={col:4..7}, `region:2`={col:8..11}
  (sorted canonical column vectors; cross inter `.10` decays `<.35` no merges;
  no splits; stable through100). Direct reference clustering on same explicit
  graph: build graph of columns joined by edges with effective affinity at
  event1 `>= split_cut=.15` (equivalently `.8` edges; `.10` removed),
  connected components sorted lex canonical column vectors; keep size>=4;
  assign reference region labels0..2 in that order. Parity tolerance0: engine
  post-event50 region ID->member set map equals reference exactly. Control
  inputs `:full-hints` (group-local hints weight.5 for blocks) and
  `:withheld-all-hints` use same fixed graph/events -> same exact parity;
  `:shuffled-anchors` only optional metadata -> same graph -> same parity.
- **Stationary false-repartition/churn control:** seed314 metrics above
  (transitions0 after event200, churn0, identity persistence1.0) plus
  seed405/derived fixed-graph parity exact; direct affinity parity on fixed
  graph for bnm/network confirmed via seed405 fixed graph, not via
  underdetermined event hints.

---

## 4. Row 11b: calibration synthetic generators/seeds/statistical tests

All generators live in `bench/src/holon/bench/s1c_c0_calibration.clj` using
`holon.rng` SplitMix64; helpers called by `holon.region.calibration-test` and
runner. Frozen tolerances: ECE-10 `<=0.05`; paired-seed bootstrap (10,000
resamples with `holon.rng` seed `20261217`, percentile sorted index
`floor(0.025*(n_reps-1))=249` for 95% CI lower >0; upper index `floor(0.975*
(n_reps-1))` reported) for log-score skill/paired log-score differences;
coverage each nominal 50/80/90/95% within `±0.05`; PIT 10-bin masses each in
`[0.05,0.15]`; anomaly FPR each alpha `{.01,.05,.10}` within `±0.02`
absolute; detection rate at alpha.05 `>=0.80`.

**Frozen metric implementations:** `ECE-10(ps,ys)`: sort indices by `(p ascending,
original index ascending)`, split into 10 consecutive bins with sizes
`base=floor(N/10), rem=N mod 10`, first `rem` bins get `base+1`, rest
`base`; `sum_b (n_b/N)*|mean(y_b)-mean(p_b)|`.
`log-score(p,y)=ln(p)` if y=1 else `ln(1-p)`, p clipped `[1e-15,1-1e-15]`.
PIT discrete mid-rank `F(y-1)+0.5*p(y)`; PIT histogram uses 10 **fixed
equal-width probability bins** `[0,.1),[.1,.2),...,[.9,1.0]` (last includes
1.0), report counts/N. Availability misses excluded from calibration count
and metrics, reported separately; cold-start abstentions emit calibrated?
false/precision_norm0/neutral prior value and counted separately. Bootstraps
resample paired per-seed statistics vector with replacement `len(vector)`
times per rep using `(mod (bit-and (next-long! rng) 0x7fffffff) n)`.

- **Predicted-feature likelihood (seeds 501,502,503; 12,000 trials each):**
  `p_ctx=[.1,.3,.5,.7,.9]`; t=1..12000: context `c=t mod 5` (0-based index
  into p_ctx), phase `s=sin(2*pi*t/97)`, true probability
  `p_true=sigmoid(0.7*logit(p_ctx[c]) + 0.5*s)`; draw outcome y=1 iff
  `next-double!(rng) < p_true`; raw prediction
  `p_raw=clamp(sigmoid(1.8*logit(p_true)+0.7),.01,.99)`; availability miss
  `t mod 20 == 0` (600 misses). Calibrator: 10 equal-width raw probability
  bins `b=min(9,floor(p_raw*10))`; hierarchical Beta(1,1) counts per
  `(context c, bin b)` -> `(channel :default, bin b)` -> `(global, bin b)`;
  before scoring t (prequential, outcome not yet counted) choose first scope
  in order with prior `n>=50`, emit posterior mean `(successes+1)/(n+2)` and
  calibrated? true; if none, emit neutral 0.5, calibrated? false, abstain++
  (500 exact for stream). Outcome then updates all three counters if
  available; misses excluded/not counted. Context-only baseline: Beta(1,1)
  posterior mean per context c ignoring raw score, neutral until n>=50;
  marginal baseline: Beta(1,1) over all prior trials neutral until n>=50;
  raw baseline p_raw. Evaluate all 11,400 available trials (neutral included
  for abstained). Frozen targets: calibrated ECE<=.05 each seed and
  calibrated ECE < raw ECE; calibrated log-score and Brier **beat raw p_raw,
  context-only, and marginal** with paired-seed bootstrap CI lower>0 for
  differences (logscore_cal - logscore_baseline >0; brier_baseline -
  brier_cal >0); exact availability misses600 and cold-start abstentions500.
  **Design probe verification (exact SplitMix64):** calibrated ECE
  `.015905/.011840/.019480` vs raw `.127259/.124803/.130505`; log-score
  calibrated log-scores `-0.595297/-0.588850/-0.594694` (log-score skill vs
  raw lower bound `0.068941`, vs context-only `0.006394`, vs marginal
  `0.097464`); Brier improvement lower
  bounds vs raw `0.015043`, context `0.002785`, marginal `0.045576`.
- **Burst-miss (seeds 504,505,506; 12,000 trials each):** raw score
  `x_t=-3+6*((t-1) mod 600)/599`; true miss
  `p_true=1/(1+exp(-(1.2*x_t+0.2)))`; draw y_miss=1 iff
  `next-double!(rng)<p_true`. Frozen calibrator: compute fixed sorted quantile
  edges once from first `cal_window=500` raw scores `sv=sorted(x_1..x_500)`,
  internal edges `e_i=sv[floor(i*500/10)]` (0-based i=1..9) = exact values
  `[-2.499164942, -1.998329884, -1.497494825, -0.996659767, -0.495824708,
  0.005010351, 0.505845409, 1.006680468, 1.507515526]` (full doubles from
  formula); bins `b=count{j in1..9: e_j <= x}` (equal edge upper bin; ties
  resolved by original t order for edge selection). At t=501..12000, rolling
  window = previous 500 events `t-501..t-1` (always full); map each prior
  `x_j` with fixed edges, count successes/failures in current bin b; emit
  Beta-smoothed `p=(succ_b+1)/(succ_b+fail_b+2)`; outcome then rolls window.
  Evaluate t=501..12000 (11,500 available trials). Marginal baseline =
  prequential Beta(1,1) global base rate over prior events including warmup
  (`n=500` at t501; neutral before50). Cold-start separate: first49 events
  uncalibrated/abstain; events50..500 warmup. Targets: ECE<=.05 each seed;
  log-score and Brier improvements vs marginal baseline bootstrap CI lower>0.
  **Design verification:** ECE `.018968/.012968/.018415`; log-score skill
  lower bound `0.248775`; Brier improvement lower bound `0.108671`.
- **Anomaly adaptive rolling tail (seeds 507,508,509):** per seed single
  continuous `holon.rng` stream seeded seed. Box-Muller residual:
  `u1=max(next-double!,1e-12)`, `u2=next-double!`,
  `z=sqrt(-2*ln(u1))*cos(2*pi*u2)`. Phase A null FPR: generate 100,000 null
  residuals z_t; rolling FIFO window holds all prior residuals up to
  `cal_window=500`; active when prior history count `n_null>=100`, using
  **adaptive denominator** `p_tail=(count(window>=r)+1)/(n_null+2)` where
  `n_null=min(500,t-1)`; first100 null events t1..100 cold-start abstain and
  are not scored; evaluate t101..100000 = 99,900 available null events;
  FPR=(count p_tail<=alpha)/99900 at mu in `{.01,.05,.10}`. Phase B anomaly
  detection: continue same RNG state and rolling window currently holding last
  500 null residuals of Phase A; for k=1..1000: draw next anomaly residual
  `r=z+3.0`, compute p_tail against current window (size500) and record alarm
  `p_tail<=.05`; append anomaly residual to FIFO; then draw 100 fresh null
  Box-Muller residuals sequentially and append each to FIFO (window remains
  size500; prior anomalies age out deterministically; no FPR scoring during
  phase B). Detection rate=alarms/1000. Canonical fields tested:
  `:anomaly-pvalue=p_tail`, `:anomaly-log-likelihood=ln p_tail` (<=0),
  `:anomaly-score=-ln p_tail>=0`; threshold equivalence p<=alpha iff
  score>=-ln alpha; cold-start t1..100 calibrated? false neutral/abstain;
  exact initial p_tail at t101 formula. **Design verification:** FPR
  seed507/.01,.05,.10 = `.01000,.04956,.09986`; seed508
  `.00987,.04988,.09959`; seed509 `.00986,.04984,.099099`; detection
  `.904,.922,.906`.
- **Readout Dirichlet+grid-temperature (seeds 510,511,512; K=3,5,8; 12,000
  trials each):** per trial t: favored class `f=t mod K` (classes0..K-1);
  true logits `1.0` at f else0; `p_true=softmax(true logits)`; draw y by
  `u=next-double!(rng)`, scan classes0..K-1 cumulative, first cumulative > u
  (fallback K-1); raw posterior `r=softmax(2.5*true_logits)`. Calibration
  scopes: context bucket `c=(t-1) mod 7`, channel `:ch-readout`, global;
  symmetric Dirichlet prior `alpha_i=1.0` for all classes; cumulative
  outcome counts per scope; Dirichlet posterior mean
  `q_i=(count_i+1)/(count_total+K)`. Scope active when context count>=100 else
  channel/global count>=100 (global == channel single channel); first100
  events uncalibrated/abstain (`calibrated? false`, emit prior-smoothed q,
  confidence0, precision_norm0). Temperature grid
  `T in {0.50,0.55,...,3.00}` (51 values including2.5; ascending ties
  smallest). At block starts `t0=501,1001,...,11501`, fit T by minimizing
  mean negative log-loss of `p_T(i)=softmax(log(r_i)/T)` on previous500
  available events `[t0-500,t0-1]`; use that T for block `t0..t0+499`;
  events101..500 active with default T=1.0 (not evaluated). **Exact emission
  formula combining Dirichlet and temperature:** log-linear pooling
  `p_cal_i = q_i * p_T_i / sum_j(q_j * p_T_j)` (equivalently
  `softmax(log q_i + log r_i / T)`), using active scope's q from prior counts
  before scoring t. Outcome then updates scope counts. Evaluate events501..
  12000 (11,500). **ECE definitions:** primary flattened per-class ECE-10:
  each evaluated trial contributes K pairs `(p_cal_i, 1[y=i])` for i0..K-1
  pooled in trial-major/class order (N=11,500*K); top-label ECE-10 also
  computed/reported using confidence=max_i p_cal_i (tie lowest class index),
  correctness=1[argmax=y], N=11,500; both required `<=0.05`. Log-score skill
  vs uniform baseline `p_base_i=1/K` and vs raw posterior r, paired-seed
  bootstrap CI lower>0. **Credible sets/coverage (frozen):** for nominal
  `c in [.50,.80,.90,.95]` in that order, per evaluated trial sort classes by
  descending p_cal tie ascending class index; let k minimal cumulative >=c;
  include classes before k always, include boundary class k with probability
  `lambda=clamp((c-cum_before)/p_k,0,1)`, drawing `u=next-double!` from named
  coverage RNG stream `(make-rng (+ seed 9000))` for each (trial,c) in
  sequence; empirical coverage=count y in random set / 11,500 must lie in
  `[c-.05,c+.05]`. **Design verification:** flat ECE `.011979/.015204/.007892`;
  top ECE `.024101/.029543/.035600`; coverage seed510 `{.5023,.7921,.8971,
  .9482}`, seed511 `{.4926,.7859,.8935,.9458}`, seed512 `{.4808,.7772,
  .8881,.9430}`; log-score skill vs uniform bootstrap lower `.081028`, vs
  raw lower `.233358`; exact abstentions100.
- **Interval/PIT Gamma-Poisson exposure-scaled (seeds 513,514,515; 12,000
  trials each):** per trial t draw latent rate `lambda~Gamma(1,1)` via
  `u=max(next-double!,1e-12), lambda=-ln(u)`; draw count
  `y~Poisson(50*lambda)` with Knuth algorithm consuming `next-double!` draws:
  `L=exp(-50*lambda); k=0;p=1; loop k++ p*=u until p<=L -> y=k-1`.
  Predictive distribution before outcome (fresh latent per trial, exposure
  E=50, prior Gamma(1,1)): Negative Binomial `P(Y=k)=(1/51)*(50/51)^k`,
  CDF `F(k)=1-(50/51)^(k+1)`, k>=0. Frozen central discrete interval rule
  `lo=min{k:F(k)>=(1-c)/2}`, `hi=min{k:F(k)>=1-(1-c)/2}`, coverage iff
  `lo<=y<=hi`; exact quantiles/cov: 50% [14,70] cov `.512750`; 80% [5,116]
  cov `.807153`; 90% [2,151] cov `.911877`; 95% [1,186] cov `.955745`.
  PIT mid-rank per trial; 10 fixed equal-width PIT bins; all 12,000
  predictions scored (min samples check separately for cold-start below50
  interval scope). **Declared precision support schema for unbounded count:**
  K=16 declared bins `{0},{1},...,{14},{15,16,...}` (15 singleton bins +
  tail); `Q_i` = predictive NB mass of bin i; `H(Q)=-sum Q_i ln Q_i`
  (natural log); `precision_norm=clamp(1-H(Q)/ln16,0,1)`; exact prior value
  `0.543794419327` (assert within1e-9; also range/bound tests with synthetic
  point mass ->1 and uniform ->0 clamp). Targets each seed: coverage within
  ±.05 at all four nominal levels; each of 10 PIT bin masses in [.05,.15].
  **Design verification exact per-seed PIT masses (seed513..515):**
  513 `[.0894,.1052,.1089,.1008,.0983,.1015,.0988,.0957,.1010,.1005]`,
  514 `[.0902,.1001,.1072,.1048,.0979,.0963,.1067,.0935,.1031,.1003]`,
  515 `[.0894,.1038,.1025,.1042,.0994,.0984,.1020,.0983,.1009,.1011]`;
  coverage all seeds in `[.5075,.5164]` (50), `[.8110,.8124]` (80),
  `[.9134,.9138]` (90), `[.9557,.9564]` (95).
- **CUSUM regime (seeds 516,517,518; 5,000 deterministic residual steps
  each):** events1..2500 alternate residual odd t `+0.4`, even t `-0.4`;
  events2501..2510 `+2.0`; events2511..5000 `0.0`. Frozen two-sided CUSUM:
  start `cp=cn=0`; per event `cp=max(0,cp+(r-0.5))`,
  `cn=max(0,cn+(-r-0.5))`; if `cp>=5.0` alarm positive set cp=0 (retain cn);
  else if `cn>=5.0` alarm negative set cn=0 (retain cp); else no alarm.
  Expected first alarm exactly event2504 (cp path 1.5,3.0,4.5,6.0; delay4),
  zero false alarms before2500, same result all seeds; named RNG stream
  state checkpoint/restore unchanged continuation; report delay/false alarms.
- **Cold-start/abstain/backoff tests (exact):** predicted/burst/precision/
  regime min50, anomaly history100, readout100; below minimum emit
  `calibrated? false`, `precision_norm=0`, neutral prior value and increment
  abstention count; backoff context->channel->global verified by sparse-
  context fixture (<50 context samples uses global calibrated scope); exact
  sample counts asserted; availability misses excluded; C0 inert decisions
  never blocked; readout first100 abstentions verified exactly.

---

## 5. Row 21b: benchmark fixture data/seeds and workloads (`s1c_c0_bench.clj`)

All measurement standalone fresh process on quiet host after warmup; sorted
percentile index `floor(p*(n-1))`, report median/mean/p99; no checkpoint I/O
inside timed singleton/epoch loops. Timing excluded from numeric reproduction
(only `perf.edn`). Exact fixture formulas below; no unspecified seed-derived
draws except arbiter RNG.

### 5.1 Reference fixture (seed 601, 64/8/256/16/8)

- **Columns/regions:** 64 cols col:0..col:63; slices feature `[i]` width64
  sparse <=4096; 8 precreated regions region:0..7 own cols `8r..8r+7`;
  positions `u_i=normalize([cos(2*pi*i/64),sin(2*pi*i/64),0.1])`
  (norm=sqrt(1.01)); column addresses assigned sorted col IDs via resolution3
  cell mapping + nearest-free tie unsigned cell ID (same helper as fixtures).
  Regions placement_valid? true, placement_raw_cell = cell of normalized
  centroid of its 8 columns; placement_cell unique via sorted region ID
  nearest-free(collisions resolved); since columns fixed, no placement
  changes. Region weights1.
- **Edges (256 exact):** within each region r all 28 unordered pairs
  stored `.6`, active?true, promote/evict counters0,last_event1 (224 edges);
  cross ring for r=0..7, k=0..3 pair col:(8r+k) — col:((8*((r+1) mod8))+(4+k))
  stored `.2`, active?false (32 edges); total256. Initial scheduler due heap
  built analytically from these states.
- **Channels/slots (16, 24 slots exact):** region r has `:ch-cat-r` (K=4
  Dirichlet-Multinomial prior [1,1,1,1], initial counts `[1+r,2,3,4]`,
  outcomes `(mod (+ t r) 4)`) and `:ch-count-r` (Gamma-Poisson Gamma(1,1)
  prior, initial sum_counts `(+ 1 (* 2 r))`, exposure `(+ 1 r)`, declared
  K=1 bin `[0,∞)`, outcomes `(mod (+ t (* 2 r)) 10)`). Slots allocated
  contract order: meta slots0..7 region0..7; then channels sorted by
  region ID/channel lex: region0 cat8,count9; region1 cat10,count11; ...;
  region7 cat22,count23; total24. All16 channel outcomes present every event.
- **Candidates/decision heads (8):** candidate IDs `:m0..:m7`; A1 arbiter
  `make-arbiter {:feature-width 40 :prior-var .01 :sigma2 .02 :forget .999
  :explore :thompson :tau 1.0 :seed 601}`; add candidates m0..m7 in ascending
  id order (fresh zero mean, var .01). Per-candidate inert decision state:
  schema `decision/v1`; option values length2 `v0(m)=sin(2*pi*m/8)`,
  `v1(m)=-v0(m)`; visits `5+2*m`; confidence initial formula from §5.2
  inert update using initial visits (or recomputed each event); last-event0.
  No C1 proposal/value learning/evidence exists in C0. Named RNG registry
  for fixture state: `:sampling` seed601, `:birth-jitter` seed602,
  `:slot-allocation` seed603, `:arbiter` seed601 (same as arbiter RNG),
  `:calibration` seed604, `:bootstrap` seed20261217; each state checkpointed.
- **Event stream (seed601, t=1..3000 exact):** active region
  `r=(t-1) mod8`; active cols col:8r..8r+7; event record contains:
  observations for each active col `{:entity-id col:8r+k :features [8r+k]
  :value 1.0}` k0..7; all16 channel outcomes as above; action `(mod t 4)`,
  efference `(mod (+ t 1) 4)`; no optional relation/group hints.
  Candidate psi features for each m0..7 per event t (4 distinct sparse
  indices in [0,40)):
  `f0=m`, `f1=8+((t-1) mod8)`, `f2=16+((m+(mod t 4)) mod8)`,
  `f3=24+(((3*m)+(quot (t-1) 8)) mod16)`.
  Arbiter reward on chosen candidate index m: `y=0.5*sin((t+2*m)/13.0)`.
  No structural transitions over3000 events: columns active every8 events
  (<200 death), internal active edges refreshed e=1 when active, inactive
  regions internal edges decay but remain >.30/active; cross edges selected
  only when one endpoint active e=0 decay/prune affinity-only; regions active
  every8 events (<200 death), no split/merge/birth/death/placement/remap;
  assert structural/output epochs unchanged.

### 5.2 Timed operations and C0 inert updates

- **C0 inert decision-head update (frozen, no C1 learning):** for each
  candidate m at event t: `visits <- visits+1`; `margin = |v0-v1|/(1+|v0-v1|)`;
  `confidence <- margin * (visits/(visits+1))`; `last-event <- t`; option
  values unchanged; no proposals/EFE/EVC/arbiter integration. State container
  exposes schema hash/option values/confidence/visits/last-event.
- **C0 arbiter select/observe meaning:** `select` is accepted
  `holon.agent.arbiter/select` over all active candidates with the frozen psi
  feature map above (Thompson draw deterministic id order consumes arbiter
  RNG); `observe` on every event is worst-case benchmark upper bound:
  `(arb/observe arb chosen-id (get features chosen-id) y_t)` with frozen y
  formula, using the accepted A1 diagonal update; not C1 proposal/EVC/segment
  credit and not default agent behavior.
- **Channel calibration update (frozen O(1) benchmark rule):** for each of16
  channels per event: before sufficient-stat update compute posterior
  predictive (cat Dirichlet mean q; count Gamma posterior NB mean
  `mu=(sum+1)/(exposure+1)`, variance `mu*(1+1/(exposure+1))`) and residual
  `z`: cat `ell=ln q_outcome`, `z=(ell-mean_ell)/max(sd_ell,1e-6)` using
  channel EWMA mean/var initial mean=-ln4,var=1.0,alpha=.01; count
  `z=(outcome-mu)/sqrt(max(var,1e-9))`; update EWMA (cat:
  mean=(1-alpha)*mean+alpha*ell; var=(1-alpha)*var+alpha*(ell-mean_old)^2;
  count no EWMA, use z); then CUSUM cp/cn with k=.5,h=5 reset alarmed side;
  then update belief sufficient stats (cat count_outcome+1; count
  sum+=outcome, exposure+=1) and calibration `:n` +=1, last-z/regime stored.
  Deterministic O(1), no rolling sort in benchmark; operational tests in §4
  exercise full rolling calibrators separately.
- **Singleton generic update (warmup1000, timed2000 events):** one full
  committed observation batch per event on evolving reference fixture:
  staging/validation; due-event scheduler + bounded touched pairs (<=64;
  36 touched) + lifecycle checks no transition; belief+calibration updates
  all16 channels; inert decision update all8 candidates; arbiter select +
  observe every event; emission/commit. Target median `<=0.1 ms`, p99
  `<=0.5 ms`.
- **Structural epoch commit (warmup200, timed1000):** four immutable prepared
  templates T0-T3 derived from seed601 state; timed loop cycles k mod4; fresh
  template clone outside timed interval; timed commit covers staging + event
  record (empty observations, all16 channel outcomes t=1 formulas, action/
  efference t=1 formulas, candidate psi/reward t=1), due/pair processing,
  lifecycles/transfer/remap/slot allocation/placement/consumer remap/belief/
  decision/arbiter/emission with region-map epoch0->1 and output epoch0->1
  (exact template specs below). Target median `<=0.5 ms`, p99 `<=2.0 ms`.
- **Scaling cases (seeds800..805, warmup100, timed200):** dimensions
  `(regions,channels,candidates,seed)`:
  base(8,16,8,800), r64(64,16,8,801), r256(256,16,8,802),
  c64(8,64,8,803), m32(8,16,32,804), max(256,64,32,805). Generator exact:
  `R` regions, columns=8R col:0..(8R-1), region r owns8r..8r+7 positions
  `normalize([cos(2*pi*i/(8R)),sin(2*pi*i/(8R)),0.1])`; internal all28/region
  `.6` active, ring r->(r+1 modR) 4 cross edges k0..3 `col:(8r+k)`—
  `col:(8*((r+1) modR)+(4+k))` `.2` inactive (32R total edges); channels
  c0..C-1 assigned region `c mod R`, id `:ch-c`, even K4 cat prior/counts
  `[1+(c mod4),2,3,4]` outcome `(t+c) mod4`, odd K1 count sum `1+(2*(c mod8))`
  exposure `1+(c mod8)` outcome `(t+3c) mod10`; slots meta regions0..R-1 then
  channels by region ID/channel lex; candidate count M, feature width
  `W=max(40,4*M)`, IDs `:m0..:m(M-1)`, option values
  `v0=sin(2*pi*m/8)`, v1=-v0, visits `5+2*(m mod8)`, psi
  `[m, M+((t-1) mod M), 2M+((m+(mod t4)) mod M),
  3M+((3m+(quot (t-1) M)) mod (W-3M))]`, reward
  `0.5*sin((t+2*chosen)/13.0)`; events observe all 8 columns of each active
  region, where Revision 3 defines active regions for `R<=25` as
  `{(t-1) mod R}` and for `R>25` as `{(t-1) mod R, ((t-1)+128) mod R}`
  deduplicated, and carry all C outcomes; arbiter width W seed fixture seed;
  channel calibration update same O(1) rule; no structural transitions
  (revisit gap <=128 < death patience 200 for R>25, preserving final
  columns=8R, regions=R, edges=32R, slots=R+C and epochs 0). Report
  median/mean/p99/state bytes/table counts; assert no M^2 tables, degree
  caps<=16, linear memory.
- **Checkpoint fixture (reference seed601; warmup10, timed100 save+restore):**
  canonical EDN complete state (all state/RNG/schema/ledger); bytes=UTF-8
  length; target median save+restore `<=50 ms`, size `<=5 MB`; exact restore
  verified; report bytes/ms in perf only.
- **Separate reporting:** `perf.edn` only file with timing/bytes/scaling;
  `summary.edn`/`rows.edn`/`calibration.edn` deterministic no timing keys
  (scan rejects keys matching time/ms/ns/duration/elapsed/wall/bytes).
  Runner writes `bench/results/s1c-c0/`.

### 5.3 Structural epoch templates T0-T3 (exact pre/post state)

All templates have 64 columns col:0..63, 8 candidates m0..m7 with reference
decision/arbiter state, observation/stream/region-map/output epochs and
counters 0; event1 empty entity observations + all16 channel outcomes/action/
efference/candidate psi/reward t=1 formulas. Slots allocated meta first then
channels lex region/channel; all pre states valid under contract.

- **T0 death (pre: 9 active regions, 25 slots (0..24), 256 stored edges, 16
  channel nodes):** reference baseline regions0..7 (metas0..7, 16 channels
  slots8..23 using reference priors/stats/outcomes) + extra `region:8` with
  empty member set, no channels, meta slot24, placement_valid?false; edges
  baseline 256. Event1: region8 empty-member death retires
  region8, meta slot24 tombstoned; no columns/other regions change. Post:
  8 active regions0..7, active slots0..23, tombstone slot24; 16 channel nodes;
  64 cols; region-map epoch1, output epoch1; ledger one `:death` region8/
  slot24; placement none.
- **T1 birth (pre: 7 active regions0..6, 16 channel nodes, 23 slots (0..22),
  202 stored edges):** region0 cols0..7 with 4 channels `:ch-cat-0` slot7
  (cat K4 reference prior/counts), `:ch-count-0` slot8 (Gamma K1 reference),
  `:ch-extra-a-0` slot9 (K2 cat counts[1,1]), `:ch-extra-b-0` slot10 (K2 cat
  counts[1,1]); regions1..6 cols8..55 with 2 channels each
  `:ch-cat-r`/`:ch-count-r` slots11..22 in region order (r1 11/12,r2 13/14,
  r3 15/16,r4 17/18,r5 19/20,r6 21/22), reference priors/stats; metas slots
  0..6; total16 channel nodes. All columns use reference positions u_i.
  Ungrouped cols56..59 complete active graph edges `.8` active?true create
  component size4 with birth_counter49; cols60..63 isolated; edges=
  7*28+6=202. Event1 birth counter50 -> new `region:7`={col:56..59}, meta
  slot23 allocated; no channels observed -> no channel nodes;
  placement_valid?false -> immediate placement candidate from reference
  positions cols56..59 via frozen centroid/medoid/unique-cell helper against
  current region addresses. Post: 8 active regions0..7, 16 channel nodes,
  active slots0..23, edges202; cols56..59 owned region7 (cols60..63
  ungrouped); region-map1, output1; ledger birth region7 + slot-alloc meta23
  + placement region7.
- **T2 merge (pre: 9 active regions0..8, 17 channel nodes, 26 slots0..25,
  224 stored edges):** region0 cols0..3 channels `:ch-extra` slot9(K2 cat
  counts[1,1]), `:ch-shared` slot10(K2 cat counts[2,1]); region1 cols4..7
  channel `:ch-shared` slot11(K2 cat counts[1,3]); regions2..8 cols8..63
  each 8 cols with `:ch-cat-r`/`:ch-count-r` slots12..25 in region order
  (r2 12/13,r3 14/15,r4 16/17,r5 18/19,r6 20/21,r7 22/23,r8 24/25); metas
  slots0..8; edges internal region0/1 6 each + regions2..8 196 =208 plus all
  16 cross pairs region0-region1 `.8` active true =224; merge_counter99
  pair(region0,region1). Event1 count100 -> merge survivor region0 (size4
  tie lower ID); shared K2 counts combine `[3,4]`, extra survivor kept;
  region1 meta slot1 and shared slot11 tombstoned; region1 archived; no new
  slots; post 8 active regions0,2..8; active channel nodes16 (region0 extra+
  shared combined +14); active slots exact 0,2..10,12..25 (tombstones1,11);
  columns region0 owns0..7; region-map1, output1; ledger merge region1->
  region0 shared `:combine`, slot retires meta1/slot11; placement: all columns
  use reference positions u_i; pre regions0..8 placement_valid?true with
  raw/cell equal sorted-centroid helper addresses; merged region0 has valid
  old target and only one committed batch, so no placement commit occurs at
  event1 (patience20 cannot complete; if candidate unchanged no-op).
- **T3 split (pre: 7 active regions0..6, 16 channel nodes, 23 slots0..22,
  288 stored edges):** region0 cols0..15 meta0; channels `:ch-a` slot7
  provenance cols0..7 (exclusive comp0), `:ch-b` slot8 provenance cols8..15
  (exclusive comp1), `:ch-c` slot9 provenance spans both, `:ch-d` slot10
  provenance cols0..7 (all four K2 categorical prior[1,1]; initial counts
  ch-a[3,1], ch-b[1,3], ch-c[2,2], ch-d[4,1]); regions1..6 cols16..63 each
  with `:ch-cat-r`/`:ch-count-r` slots11..22 (r1 11/12,...r6 21/22),
  reference priors/stats; metas0..6; all columns reference positions u_i;
  pre regions0..6 placement_valid?true with raw/cell sorted-centroid helper
  addresses (region0 pre candidate full16 cols); edges internal cliques comp0
  cols0..7 and comp1 cols8..15 each all28 `.8` active true (56) + all64 cross
  comp pairs `.10` inactive (total120 for region0) + regions1..6 168 =288;
  split_counter99 region0. Event1 count100 -> survivor region0
  `{col:0..7}` (ties canonical sorted vector comp0 lower), new region7
  `{col:8..15}`; survivor keeps meta0, ch-a slot7, ch-c joint slot9, ch-d
  slot10; drops ch-b slot8 tombstoned; sibling meta slot23 allocated first,
  ch-b exact copy new slot24, ch-c fresh prior new slot25; region-map1,
  output1; post 8 active regions0..7, active channel nodes17 (region0 3 +
  sibling2 + regions1..6 12); active slots exact `0..7, 9..25` (slot8
  tombstone; 26 allocated slots0..25 total, 25 active); ledger split
  region0->region7, ch-b retire slot8/copy slot24, ch-c fresh slot25, meta23,
  placement region7 immediate candidate from reference positions cols8..15
  via unique-cell helper against current addresses; survivor region0 has
  valid old target and only one batch, so no placement move commits at event1
  (patience20 cannot complete; if candidate unchanged no-op).

### 5.4 Scaling/candidate and artifact schemas

`summary.edn` top-level exact keys (deterministic, no timing):
`:schema-version 1`, `:c0-prereg-revision 3`, `:contract-revision 4`,
`:contract-commit "99afc52"`, `:contract-errata-commit "04bc0a0"`, `:status`
(:pass or :fail), `:checks` map of
boolean values with keys `:row-5b :row-8b-affinity :row-8b-lifecycle
:row-8b-codespace :row-8b-checkpoint :row-8b-cross-domain :row-11b-predicted
:row-11b-burst :row-11b-anomaly :row-11b-readout :row-11b-interval
:row-11b-cusum :row-11b-cold-start :row-21b-singleton :row-21b-epoch
:row-21b-checkpoint :row-21b-scaling :engine-token-scan
:default-off-identity :deterministic-replay`, and `:counts` map with keys
`:reference-columns 64 :reference-regions 8 :reference-edges 256
:reference-channels 16 :reference-candidates 8 :reference-events 3000` plus
`:calibration-trials` map of exact per-condition trial counts from §4.
`rows.edn` top-level exact keys `:schema-version 1 :row-5b :row-8b
:row-11b-summary :row-21b-reference`. `calibration.edn` top-level exact keys
`:schema-version 1 :predicted :burst :anomaly :readout :interval :cusum`, each
a vector of per-seed deterministic metric maps with `:seed`, numeric metrics,
`:pass?`; no timing. `perf.edn` top-level exact keys `:schema-version 1
:singleton :epoch :scaling :checkpoint`; `:singleton` keys `:n 2000
:median-ms :mean-ms :p99-ms :target-median-ms 0.1 :target-p99-ms 0.5 :pass?`;
`:epoch` same keys n1000 targets .5/2.0; `:scaling` vector per case keys
`:case :seed :regions :channels :candidates :median-ms :mean-ms :p99-ms
:state-bytes :edge-count :slot-count :pass?`; `:checkpoint` keys `:bytes
:median-ms :p99-ms :target-median-ms 50 :target-max-bytes 5000000 :pass?`.
Timings/bytes only here and excluded from same-seed numeric comparison.
Runner exits nonzero if any `:pass?` false.
---

## 6. C0 acceptance, tests-first, and commit sequence

### 6.0 Frozen contract requirement to C0 implementation/test mapping

| contract requirement | C0 namespace/test | acceptance check |
|---|---|---|
| Generic input/adapters/no self token/mixed controls | `input.clj`, `bridge.clj`; `input-test`, `bridge-test`, `cross-domain-test` | input validation/withheld/swapped/deterministic adapters; no domain tokens |
| IDs/counters/tombstones/scope mapping | `ids.clj`; `ids-test` | monotone never reuse; stale scope rejection; mapping checkpoint |
| Epochs/commit/order/precedence/rollback | `state.clj`; `state-test`, `lifecycle-test` | shared event counter; death>birth>merge>split>placement; defer; rollback snapshot identity |
| Column birth/death/affinity scheduler | `affinity.clj`, `lifecycle.clj`; `affinity-test`, `lifecycle-test` | row5b exact; seeds201-205 exact due/counter/reschedule/active graph |
| Region birth/split/merge/death/placement/transfers | `lifecycle.clj`, `schema.clj`; `lifecycle-test`, `checkpoint-test` | seeds301-315 exact; transfer formulas; hash+full-equality collision guard |
| Provenance/hierarchy/recurrent | `provenance.clj`; `provenance-test` | seed312 exact levels/recurrent set |
| Sparse code space/exhaustion/expansion/remap | `codespace.clj`; `codespace-test` | seed319 mapping/K31 ranges/hysteresis; seed320 rollback/expansion ledger |
| Calibration signals/metrics/fallback | `calibration.clj`; `calibration-test` | seeds501-518 exact generators/metrics/tolerances/design probe; cold-start/backoff |
| Belief channel types/priors/lazy attach/transfer | `belief.clj`; `belief-test` | Gamma/Beta/Dirichlet/binned; same-epoch lazy attach; merge/checkpoint |
| Inert decision state/transfer | `decision.clj`; `decision-test` | inert advance/transfer/archive/schema mismatch; no C1 learning |
| Bridge BeliefSignal/cadence/default-off | `bridge.clj`; `bridge-test` | schema validation/bidirectional relay/cadence; disabled bit-identical |
| Checkpoints/RNG/schema/restore/mismatch/rollback | `checkpoint.clj`; `checkpoint-test` | seeds316-318 exact restore/mismatch/versioned remap/mid-remap/rollback |
| Cross-domain fixtures/direct parity/stationary | `bench/s1c_c0_fixtures.clj`; `cross-domain-test`, `s1c-c0-test` | seeds401-405 exact partitions/IDs/variants/parity; seed314 zero churn |
| Performance/reporting/budgets | `bench/s1c_c0_bench.clj`, runner; `s1c-c0-test` | perf targets/artifacts/same-seed numeric equality excluding perf |

No C1 decision learning/EFE/EVC/hierarchy message behavior is implemented in
C0; bridge/decision tests assert inert/C0 boundary.

### 6.1 Required tests/assertions

1. Input/engine-generic: generic entities/events/channels/hints/action-
   efference/goals validation; optional hints never construction rules; no
   required self token; engine token scan on `src/holon/region/*.clj`:
   comments/strings stripped; reader symbols/keywords tokenized; forbidden
   segments `#{doom vizdoom ammo enemy threat pickup bnm cities city country
   countries market stock supply hostname protocol repo treesitter}` and
   normalized compounds `healthgathering defendthecenter supplychain
   repotoken treesitter vizdoom` absent; requires/imports only from allowed
   generic namespaces (`clojure.*`, `holon.rng`, `holon.spatial`,
   `holon.lattice.calibrate`, `holon.lattice.ledger`, `holon.lattice.model`,
   `holon.agent.arbiter`, `holon.region.*`, `augur.*`); no
   `holon.bench`/test/doom/demo/scripts namespaces; domain fixtures outside
   engine; default-off existing paths/state bit-identical (bridge disabled
   no-op; existing engine defaults unchanged); BeliefSignal schema/inert
   bridge cadence/bidirectional event/action plumbing.
2. IDs/epochs/commit/rollback: never-reused IDs/tombstones; scope mapping
   independence/stale; shared event counter including empty observation; no
   structural-only transaction; region-map/output epochs only on changes;
   precedence/deferral/column-before-region death/rollback bit-identical.
3. Affinity/lifecycle/placement/transfer: all row-8b fixtures exact values/
   events/counters; pair cap64/hints/adjacent/ring/touch/reschedule/cancel/
   lazy decay; column birth window/gap/death; region birth/split all k/
   survivor/siblings/merge descending/transitive counter inheritance/
   incompatible/death/placement raw target visibility/medoid/collision/
   invalid target immediate; hierarchy SCC; transfer exclusive/shared/head/
   schema; SHA-256+full canonical collision guard; identity persistence.
4. Code space: layout/one-hot/K>15 multi-block mapping/K=31 ranges/metadata
   replication/declared bins/hysteresis; deterministic allocation/never
   reuse; exhaustion rollback+versioned expansion/remap/output epochs.
5. Beliefs/calibration: all v1 channel types/priors/lazy attach/sufficient
   stats/predictive/uncertainty/precision/regime/ledger/transfer/checkpoint;
   all §4 generators/seeds/metrics/tolerances/cold-start/abstain/backoff/
   missing exclusion; actual calibration checks (including prediction beat
   raw/context/marginal; readout flattened+top ECE/coverage; interval
   exposure/PIT/precision; anomaly adaptive/detection; CUSUM event2504).
6. Cross-domain/mixed controls: exact variants/partitions/IDs/counts per
   §3.4; withheld channel/modality/self/all-hints; swapped self/action;
   shuffled anchors; repo E3 exact counts/order; direct parity seed405 exact
   member/ID match; stationary zero churn; non-trivial learned structure.
7. Performance/artifacts: §5 targets; reference/template fixtures exact;
   scaling/linear caps reported; runner writes four files/exit code;
   deterministic files contain no timing keys; independent same-seed reruns
   byte-identical for summary/rows/calibration (perf excluded).

### 6.2 Commit sequence (no C0 code before this pre-reg is reviewed/frozen)

1. Docs-only C0 pre-registration amendment Revision 2 `docs/S1C-C0-PREREG.md`
   + contract clarification erratum §12/§3/§7.5 in `docs/S1C-CONTRACT.md`
   (this commit), pushed.
2. Failing tests commit: add 13 engine test namespaces, bench test namespace,
   runner registrations, minimal test skeleton requirements; observed failing
   due missing `holon.region.*`/C0 bench namespaces.
3. Implementation commit(s): generic `src/holon/region/*` and
   `bench/src/holon/bench/s1c_c0*.clj`; no defaults/Doom/scenario/official
   artifacts changed; all C0 tests green; engine/bench/demo suites green
   (existing suite counts unchanged except newly registered C0 tests).
4. Results/artifacts commit: `bench/results/s1c-c0/` numeric+perf artifacts
   and `docs/S1C-C0-RESULTS.md` reporting suite counts, all fixture/calibration
   outcomes/tolerances, latency/scaling/checkpoint, deterministic same-seed
   reproduction (timing excluded), token scan, default-off evidence, and
   parked S1b-2 untouched/uncommitted.

No C1/C2 implementation or Doom runs are part of C0. Parked S1b-2 remains
uncommitted/unstaged/untouched.
