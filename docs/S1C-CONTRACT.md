# S1c contract draft: domain-generic regions, calibrated signals, Bayesian belief nodes, and motivated decision hierarchy

Status: **Revision 4 frozen at `99afc52`, plus docs-only C0 pre-registration
clarification errata (§12) under C0 pre-reg review (2026-12-18), plus reviewed
scope-change amendment (holon-1l7.8, 2026-12-19) pausing S1b-2/P-S1b2 and
making direct-affinity regions the active S1c path (§1.3/§7.4; see
`docs/S1C-SCOPE-AMENDMENT-S1B2-PAUSED.md`).** Revision 4 resolved final
pre-freeze items 1-6 plus R1-R10/B1-B7/I1-I5. **Not implemented**; no code/
runs accompany this document's contract decisions. S1b-2 WIP was later landed
as a stopped preflight baseline (`04333ce`, not adopted, no default change);
accepted A1/v5 artifacts are unchanged. Concrete numbers are frozen at
contract freeze or assigned to a single named later pre-registration stage in
§8; C0 operational calibration/fixture details clarified in §3/§7.5/§12 are
frozen in `docs/S1C-C0-PREREG.md` Revision 2.

Inputs used: standing architecture direction and cautions in
`~/.cache/holon-research/priority-arbitration-research.md` sections 8-10, A1
accepted arbiter contract (`docs/ARBITER-DESIGN.md`), and the accepted v5
negative (Doom effectiveness round v5) for design requirements.

---

## 1. Standing constraints and generic input contract

Holon remains domain-generic. Spatial/temporal regions, belief nodes, and
decision heads emerge from input structure; no domain ontologies, hand-assigned
regions, or privileged self/player concepts are construction rules. Doom is a
physics simulation (map/enemies/items are spatial inputs; movement/shooting
events are temporal inputs; player is just one entity). bnm-like world-map/
event data (cities/countries/regions as spatial dimensions; prices/supply-chain
events as temporal channels) and network traffic (hosts/topology/flows/events/
anomalies) are instances of the same generic contract.

### 1.1 Generic input contract (adapters only translate)

- **Entities/tokens and attributes:** stable generic IDs, optional sparse or
  symbolic codes, numeric/categorical attributes, optional coordinates and
  relation edges; no required entity type/ontology.
- **Event timeline:** ordered generic event records with event index/timestamp
  and attributes/channels; temporal structure is event ordering, sequences,
  timescales (TM/scopes/lattice dynamics), not frame ticks.
- **Channels/outcomes:** per-entity/per-channel numeric/categorical outcomes
  with optional availability/confidence; generic channel IDs only.
- **Optional hints:** `:coordinates`, `:relations`, `:groups`, `:hierarchy`,
  `:affinity`/neighbor hints are data/scaffolding only, never construction
  rules. Mixed-input runs withhold channel identities, modality anchors, and
  self/player labels; controls include random/shuffled anchors and mixed-channel
  inputs with no identities.
- **Action/efference/internal channels:** generic action identifiers, efference
  copies, and internal/context channels are first-class inputs. Agency/
  controllability is learned from action-conditioned prediction/likelihood
  improvement, not from a privileged self flag.
- **Self-label availability:** the engine requires action/efference channels
  but **does not require a supplied self entity token**; the self entity/region
  is discovered from action-conditioned controllability and provenance
  (§6). An adapter may supply evaluation-only ground-truth labels for scoring
  (never used as construction features), or withhold them; swapped/permuted
  action/efference and label controls are required.
- **Goals/preferences:** supplied as deployment objectives (needs/preferences/
  outcome channels), never as region-construction rules.
- **Spatial vs temporal:** spatial = learned relational/coordinate geometry
  (physical maps, geographic nesting, graph communities, network topology are
  all instances; spectral layout + S1c connectivity/affinity clusters);
  temporal = event ordering/sequences/timescales (TM/scopes/lattice dynamics,
  not frame ticks). Spatial and temporal evidence join via provenance
  (which entity/event/channel produced which column/region/belief).

### 1.2 Cross-domain fixtures and direct affinity-community reference

1. **Doom physics map/events** (evaluation reference names only): map
   entities/items as spatial inputs; movement/hit/pickup/death events as
   temporal inputs; self as one entity with generic action/efference channels;
   no hand-assigned regions/ontologies.
2. **bnm-like world-map/event table:** cities/countries/regions as spatial
   entities with optional coordinate/hierarchy hints (also withheld/shuffled
   controls); stock prices/supply-chain/market events as temporal channels.
3. **Network-like traffic generator:** hosts/protocols/flows/events with
   injected anomalies; topology/affinity and flow events must form
   domain-appropriate host/service communities without protocol-specific rules.
4. **Repo-token E3 fixture** (existing S1 case study) retained.
5. **Direct affinity-community reference:** cluster columns directly on the
   learned affinity graph with the same generic algorithm/params and run the
   same local-model/decision interface; it is the debug/parity reference path
   (§1.3/§7).

### 1.3 Relation to S1b-2 and spatial-layout claim (scope-change amendment 2026-12-19)

S1b-2 was stopped at its preflight harness: the E6 frozen-deficit stop rule
failed for 15/15 graph-family/seed entries (frozen-layout end AUC was not
>=0.08 below batch-end; artifact
`demos/doom/results/spatial-s1b2/e6-preflight.edn`, stopped baseline commit
`04333ce`). The full E6 rerun was not started, recovery was not scored or
reported, and S1b-2 is **not adopted**; no defaults changed. Under the
reviewed scope-change amendment (`holon-1l7.8`,
`docs/S1C-SCOPE-AMENDMENT-S1B2-PAUSED.md`):

- **Direct-affinity regions are the active region-formation path for S1c
  (C1/C2).** Region formation consumes direct sparse affinity edges through
  the same generic region contract and must pass the C0 identity/lifecycle/
  transfer/code-space tests; it is no longer a parity/debug-only substitute.
- **S1c/C1/C2 are not blocked on spatial-layout superiority claims or
  learned-layout validation.** `holon.spatial.online` is explicitly
  **opt-in/unvalidated for spatial-layout superiority**; S1b-2a/2b arms are
  bench-only candidate options, no default or adoption change, and S1 remains
  the signed-off spatial default.
- **P-S1b2 is paused, not a prerequisite or blocker (§7.4).** It reopens only
  if a workload shows direct sparse affinity hits a scaling limit or carries
  genuine geometric coordinates where a learned layout is needed, followed by
  a new reviewed pre-registration amendment. No S1b-2 redesign/tuning/full E6
  run resumes while paused.
- The stopped preflight exposed likely design/baseline flaws (no decay in
  `add-affinity`, accumulated-graph batch-end oracle, spectral eigenvector/
  3D saddle and degree-cap crowding, frozen control free births, leaked
  `:exclude-pairs` in batch affinity, global AUC/partial-rewire artifacts,
  torus-to-sphere distortion, insufficient sleep/repulsion knobs); these and
  redesign directions are recorded in `docs/SPATIAL-RESULTS.md` and
  `docs/S1C-SCOPE-AMENDMENT-S1B2-PAUSED.md`.

---

## 2. Commit/epoch semantics and column/region lifecycle contract

### 2.1 Commit cadence, epochs, and atomic transactions (B1, R4)

Three epoch/event counters in v1 with exact semantics:

- **Observation batch / stream event (one shared counter):** every submitted
  adapter event record is one committed observation batch = one stream event.
  `stream_event_index` and `observation_epoch` are **the same counter** (stored
  once and exposed by both names); both increment by exactly 1 on every
  committed event batch, including a record with an empty observation set.
  There is no separate structural-only reconciliation transaction in v1:
  structural/lifecycle checks occur only inside an observation-batch commit,
  and every committed batch contributes one event to lifecycle
  patience/inactivity counters (an empty-observation record counts as a
  committed event with no activity). A batch may contain observations for
  multiple entities/tokens, actions/efference, channel outcomes, and
  lifecycle-relevant activity; these are attributes of the same event record,
  not extra events. Batch size is exactly one event record (no hidden
  micro-batches). Region-local activity = whether any member column was active
  in that event; persistence counters count global committed observation
  batches in which the condition holds.
- **Region-map epoch:** monotonic integer incremented only when a structural
  transaction commits changes to columns/regions/membership/provenance/
  placement/code-space ownership or remaps. Stable observation batches do
  **not** bump region-map epoch.
- **Output epoch:** monotonic integer incremented only when region-output
  code-space ownership, slot schema, or a code-space/consumer remap changes.
- **Consumer learning/update cadence:** belief nodes, decision heads, policy/
  critic, and downstream regions update **every committed observation batch**
  using that batch's observations/rewards at the committed observation epoch.
  They are **not** frozen during stable periods. At a batch with a
  structural/output change, the transaction applies transfer/remap atomically
  **before** that batch's learning/decision update; consumers update once at
  the new committed epoch using remapped state. Never a partial transaction;
  no mid-batch reads.

**Atomic transaction ordering within one event batch (deterministic):**

1. Stage/validate input record (observations, actions/efference, outcomes);
   no committed mutation.
2. Predict/score observations and compute reward/outcome evidence using the
   pre-batch committed state (for calibration/credit).
3. Process edge due-event hysteresis/eviction schedule entries for event `t`
   (analytic lazy evaluation, §2.3), apply the bounded touched-pair affinity
   updates for event `t`, and reschedule edge due events; then detect
   lifecycle candidates from persisted counters + staged observations using
   the updated active-edge graph. Multiple eligible lifecycle events in one
   batch are resolved in fixed precedence: **(1) death, (2) birth, (3) merge,
   (4) split, (5) placement/code-space/remap**. After each sub-phase, eligibility is recomputed on the
   updated graph; a later transition conflicting with or invalidated by an
   earlier committed transition is deferred to the next batch with its
   persistence counter preserved (or reset if its condition no longer holds).
   Tie/order rules: deterministic sorted IDs/evidence per §2.4-§2.6.
4. Apply structural/lifecycle/placement/code-space changes to a transaction
   clone; if any change, increment `region_map_epoch` once, increment
   `output_epoch` if code-space ownership/schema changed, write remap/transfer
   ledger entries.
5. Apply belief/decision/policy/critic/downstream updates from the staged
   observations/outcomes using the post-transaction remapped state; increment
   `observation_epoch` and `stream_event_index` by exactly 1 (same counter)
   once; emit committed record.
6. **Rollback/error semantics:** all phases operate on a clone/snapshot;
   validation failure, resource exhaustion, schema/epoch error, or any
   exception aborts the whole batch—no counters/epochs/state/ledger changes,
   deterministic error is recorded, prior committed state remains readable.
   No partial commits.

C0 must test: stable-period consumer updates continue every batch; structural
epochs bump only on changes; output epoch independent; event-unit counting
(global vs region-local); empty-observation event batches increment both
aliases and count for patience; `stream_event_index == observation_epoch`
always; no structural-only batch path exists; precedence/conflict cases
(death+birth+merge+split same batch, deferred retries); rollback leaves all
epochs/counters/state bit-identical.

### 2.2 IDs, counters, scope<->region separation, lineage (I1)

- **Column IDs:** `col:<uint64>`; **region IDs:** `region:<uint64>`;
  monotonically allocated at birth by a checkpointed counter, **never reused**
  within a checkpoint lineage (including after death/archive).
- **Scope IDs are distinct from region IDs:** existing scope IDs
  `scope/f<id>` / `scope/c<id>` remain scope-layer identifiers and are never
  reused as column/region IDs or used as region construction rules. A
  versioned **scope<->column/region mapping table** maps scope IDs to column/
  region IDs (many-to-many allowed if checked explicitly; default one scope ->
  one/more columns/regions via provenance); entries carry mapping epoch,
  schema version, and provenance/evidence references, and are checkpointed.
  Scope discovery is not region discovery; mapping changes commit only at
  region-map epochs (or explicit mapping epoch), and tests cover independence/
  stale-scope rejection.
- **Region lineage metadata:** `birth_epoch`, `retired_epoch`, optional
  `parent_region_id`, `member_column_ids`, lifecycle state (`active`,
  `archived`/retired), schema hashes (§2.5), code-space slots, provenance
  edges.
- **IDs never reused**; retired IDs remain tombstones in checkpoints;
  checkpoint restore reproduces counters and tombstones exactly.

### 2.3 Column birth and affinity graph definition (B3a/b)

- **Generic column backing:** columns are local predictor/model instances
  (SP+TM or generic local predictor) over generic input features/tokens/
  channels. A new column seed is a stable generic input feature/token/atom
  (adapter-declared column slice, or the engine's active generic sparse code
  atoms). **Column birth trigger (frozen):** per unowned atom, a pending
  buffer stores observation event indices within the trailing window of
  `col_birth_window = 20` committed events, covering `[t-19, t]` at event `t`.
  On each committed event `t` where the atom is observed: append `t`, evict
  all entries `< t-19`; if the remaining count reaches
  `col_birth_min_obs = 2`, allocate `col:<id>` in deterministic sorted atom
  order at that batch's commit. If eviction leaves the buffer empty, delete
  the pending entry; a gap of `>= 20` events between observations therefore
  resets the atom's pending buffer (old observations fall out of the window).
  Columns persist/learn across layout moves; inactive columns retire after
  `col_death_patience = 200` consecutive committed events with zero activity
  (archive/tombstone, same commit rules). C0 tests cover birth threshold/window
  boundaries/gap reset/ties and deterministic IDs.
- **Affinity graph:** sparse undirected weighted graph over active columns,
  adjacency capped at `column_affinity_degree_cap = 16` (when adding an edge
  exceeds cap, evict the incident edge with smallest current effective
  affinity, tie lexicographically largest neighbor column ID, from both
  endpoints; eviction recorded). Edge state `a_ij in [0,1]`, stored sparse
  (no M^2 matrix), with per-edge `last_event` for lazy decay.
- **Bounded pair generation/update (per committed observation event):**
  - At most `affinity_touch_cap = 64` pairs are touched per committed event
    (no all-pairs co-activity enumeration). Candidate pairs in priority order,
    canonical sorted pairs truncated when the cap is reached:
    1. explicit hint pairs present in the event (`:relations` weight 1.0,
       `:groups` 0.5, `:hierarchy` 0.5, `:affinity` normalized weight in
       [0,1]); canonical sorted pair order;
    2. existing edges adjacent to active columns (union of adjacency lists of
       columns active in the event, bounded by degree cap 16 per column),
       canonical sorted pair order;
    3. deterministic new co-activity pairs generated from the sorted list of
       active column IDs using ring offsets `d = 1, 2, ...`: pairs
       `(id[i], id[(i+d) mod n])` for i=0..n-1, skipping self/existing/duplicate
       canonical pairs, until the cap is filled.
  - Evidence `e in [0,1]`: explicit hint value as above; co-activity 1.0 for
    any existing edge with both endpoints active or selected new ring pair;
    if multiple sources hit one pair, use max positive evidence.
  - For each touched pair, compute effective affinity at this event
    `a_eff = a_stored * (1 - alpha_decay)^(t - last_event)`; update
    `a' = (1 - alpha_co) * a_eff + alpha_co * e` (`alpha_co = 0.05`), store
    `a_stored = a'`, `last_event = t`, clamp `[0,1]`. Untouched existing edges
    are **not** scanned; their effective affinity uses the same lazy decay
    formula on read. Touched/new edges with effective affinity `< 0.005` are
    pruned; cap eviction uses effective affinity at this event. `alpha_decay =
    0.001`.
  - Edge active-state hysteresis: edge becomes **active** when raw effective
    `a >= a_enter = 0.30`; becomes inactive when raw effective
    `a <= a_exit = 0.10`; boundary transitions require the condition to hold
    for `membership_patience = 20` consecutive committed events (promote/evict
    counters respectively; failing condition resets that counter). Edges in
    `(a_exit, a_enter)` retain previous active state.
  - **Lazy decay vs hysteresis/active-state evaluation (deterministic, R3):**
    each edge stores `active?`, `promote_counter`, `evict_counter`,
    `a_stored`, `last_event`, and a scheduler version. Untouched effective
    affinity is monotone nonincreasing:
    `a_eff(t) = a_stored * (1 - alpha_decay)^(t - last_event)`. For each edge,
    on every touch or due event, analytically compute the earliest future
    event `t_cross` (if any) where raw effective affinity crosses `a_enter`
    (for promote condition) or `a_exit` (for evict condition), and the exact
    counter start/complete event: a counter that starts at event `s` completes
    at `s + membership_patience - 1` iff the condition holds continuously
    through that event (monotone decay makes this analytically checkable from
    `a_eff`). Maintain a deterministic min-heap of `next_due_event` entries
    keyed `(due_event, canonical_pair, kind, edge_version)`; stale entries for
    an older version are discarded. At each committed event `t`, before
    lifecycle detection (§2.1 step 3), pop/process all due entries with
    `due_event <= t` in key order, updating counters/active state exactly as
    if every edge were checked every event (including resets when a condition
    fails and evictions/promotions when patience completes), then schedule the
    edge's next due event. Touched pairs at `t` then update effective affinity,
    apply evidence/counter updates for event `t`, and reschedule (cancelling
    stale entries via version). Thus by lifecycle detection the active-edge
    graph and counters are identical to full per-event evaluation; decay-only
    threshold crossings/evictions occur at their exact due events (e.g. an
    active edge whose untouched affinity crosses `a_exit` at event `s` evicts
    at `s + membership_patience - 1` if still untouched). Complexity is
    `O((touched_pairs + popped_due_entries) log E)` per event plus O(1)
    amortized scheduling per edge touch/crossing; no full edge scan per event.
    C0 tests cover: decay-only crossing of `a_exit` with exact 20-event
    eviction; decay below `a_enter` resetting promote counter with no
    promotion; touch/update rescheduling and stale-entry cancellation; and
    lifecycle birth/split/merge reading the correctly updated active graph.
- Optional hints enter only as generic evidence; no domain ontologies or
  construction rules; mixed-input runs omit them.

### 2.4 Deterministic lifecycle mechanics (B3c-f, B3g)

All persistence counters count consecutive committed observation events (global
event units) where the condition holds; a failed condition resets the relevant
counter. Ties use lowest sorted IDs / lexicographic canonical sets. In all
lifecycle formulas below, `a_ij` denotes the **effective affinity at committed
event `t`** after lazy decay (§2.3), including for untouched edges whose
due-event scheduler entries have been processed; lifecycle detection always
uses the committed active-edge graph/counters after §2.1 step 3's due-event
processing and pair updates.

- **Region birth:** active-edge graph (edges currently active per hysteresis).
  Connected components of active edges with `size >= min_region_cols = 4`
  columns and mean internal active-edge affinity
  `mean_{active edges inside component} a_ij >= region_enter = 0.30`
  (formula `sum a_ij / edge_count`, 0 if no edges). Same sorted column set must
  satisfy the condition for `birth_patience = 50` consecutive committed events;
  at commit allocate `region:<id>` in deterministic order by sorted column-ID
  vector; create metadata slot and initial belief nodes for channels observed.
- **Region split (deterministic algorithm):** Within a region, consider the
  subgraph induced by its member columns with edges whose raw affinity
  `a_ij < split_cut = 0.15` removed. Its connected components are candidate
  children. A split candidate is eligible iff there are `k >= 2` components and
  **every** candidate component has `size >= min_region_cols = 4` (there is no
  upper size cap; if any candidate component has size `< 4`, the split
  candidate is ineligible for that event). The same sorted partition must
  persist for `split_patience = 100` consecutive events. At commit:
  survivor child = component with largest active column count (tie:
  lexicographically lowest sorted column-ID vector); it keeps parent region ID;
  other components become new sibling regions allocated IDs in lexicographic
  sorted-column-set order. (If `k>2`, all become children; one survivor.)
  Parent pre-split snapshot archived; transfer rules §2.5.
- **Region merge (deterministic algorithm):** For every unordered pair of
  active regions `(A,B)` with `A < B` sorted IDs, inter-region mean affinity
  `inter(A,B) = sum_{i in A, j in B} a_ij / (|A| * |B|)`. Pair is eligible if
  `inter >= merge_link = 0.35` for `merge_patience = 100` consecutive events.
  Within a batch, eligible pairs are processed in order of descending
  `inter(A,B)` (tie lexicographic pair IDs), merging until no eligible pairs
  remain; transitive chains use the same order. Survivor = region with more
  active member columns (tie lowest region ID). Merge precedence/conflict with
  splits follows §2.1 step 3.
- **Region death:** member activity = any member column active (nonzero
  observation/evidence) in the committed event. Inactivity counter increments
  on each committed event with zero member activity, resets on activity. Death
  when member set empty OR inactivity counter reaches `death_patience = 200`
  consecutive committed events. Retired IDs/archives follow §2.5/§2.6.
- **Placement (B3f):** column/region positions are unit vectors. Region
  placement target at each committed observation batch is the normalized
  affinity-weighted centroid of member column positions: weights
  `w_i = max(0, visit_weight_i)` (column visit/activity EMA with
  `placement_alpha = 0.02`, initialized 1.0); unnormalized weighted sum `s`,
  centroid `c = s / max(1e-12, ||s||)`; **dispersed** if `||s|| <
  dispersed_norm = 0.25` or the weighted mean cosine to member positions
  `< dispersed_cos = 0.50`. If dispersed, choose deterministic medoid member
  cell: member column with largest sum of affinity to other members (tie lowest
  unsigned cell ID; then column ID). Otherwise map centroid to its raw cell.
  Unique address uses nearest-free cell rule (tie lowest unsigned cell ID).
  Placement updates commit only when candidate target cell is unchanged for
  `placement_patience = 20` consecutive committed batches (or old target
  invalid/region newly born), at region-map epoch; record moves/collisions.
  (`placement_patience` prevents jitter.)
- **Hierarchy rule (B3g):** Build the provenance graph among active regions
  (edges region A -> region B if B consumes A's outputs). Compute strongly
  connected components (SCCs) deterministically; edges inside an SCC and edges
  that close a cycle are recorded in the explicit **recurrent edge set** and
  excluded from the hierarchy DAG. Condensation DAG is acyclic. Level of a
  region with only raw-input/column inputs and no region inputs = 0. Level of
  any other region/SCC = `1 + max(level of predecessor SCCs/regions)` over
  acyclic region-provenance inputs; all regions in one SCC share that level.
  Longest acyclic path therefore determines level (resolves the "at least one
  input level r" contradiction); recurrent/feedback edges never increase
  level. Tests cover chains, mixed inputs, cycles/SCCs, recurrent reporting.

### 2.5 Explicit state transfer rules, compatibility hashes, merge formulas (B3h)

Each region/module carries two schema identifiers computed as **SHA-256**
digests (hex) over canonical EDN of sorted schema fields (checkpointed), and
state transfer/combination additionally requires **full canonical schema
equality** when digests match (collision-safe; digest equality alone never
authorizes a combine):

- `lattice_schema_hash` = SHA-256 of canonical EDN of channel IDs/types/prior
  params/K/support bins/bin edges/source schema version+feature encoding.
- `decision_schema_hash` = SHA-256 of canonical EDN of option/action/proposal
  schema/feature width/feature encoding/channel bindings/decision model
  type/version. Full canonical `lattice_schema`/`decision_schema` EDN is
  available for equality comparison and included in the checkpoint/ledger.

Transfer rules (all recorded in remap ledger §2.6 with old/new IDs, slots,
schema hashes, transfer summaries):

- **Split:** columns partition into children. Channel ownership is by
  `channel_provenance_columns` (member columns contributing observations to
  channel). For each channel `c`:
  - if `S_survivor` nonempty and `S_sibling` empty -> survivor keeps full
    channel state; sibling none.
  - if `S_survivor` empty and `S_sibling` nonempty -> sibling receives an
    **exact copy** of the channel lattice node state and corresponding
    decision-head option/action weights; survivor drops active state of that
    channel (parent snapshot archived).
  - if both nonempty -> survivor retains the joint channel state; sibling gets
    a **fresh prior** empty channel node (explicit `:partial_channel_split`
    flag recorded; no fabricated partition of sufficient stats). Decision-head
    weights are not partitionable: survivor keeps head state, sibling gets
    fresh prior head; parent snapshot archived. No silent loss.
  - Code-space slots: survivor keeps its slots (and exclusive channels'
    slots); sibling allocates new slots for its channels (lowest free,
    deterministic); output remap maps parent outputs to survivor/sibling at
    output epoch.
- **Merge:** survivor = region with more active member columns (tie lower
  region ID). For each channel:
  - only survivor has it -> keep survivor.
  - only retired has it -> transfer exact state if `lattice_schema_hash`
    matches survivor's channel schema target (or survivor creates compatible
    node); otherwise keep survivor state/empty and archive retired, recording
    incompatibility.
  - both have it and `lattice_schema_hash` matches -> combine additive
    sufficient statistics and effective sample counts:
    `n_eff' = n_eff_A + n_eff_B`; for count/binary/categorical channels
    sufficient stats (event counts, exposures/sums) add directly and posterior
    parameters are recomputed from combined stats plus prior once; for
    binned/categorical same count addition; for any EMA/running parameter
    `theta' = (n_eff_A*theta_A + n_eff_B*theta_B)/n_eff'` (if `n_eff'=0` use
    survivor; record zero-weight case). Schema mismatch -> no combine; keep
    survivor state and archive retired (`:incompatible_state_retained`).
  - Decision heads: if `decision_schema_hash` matches, combine option/action
    weights/confidences by effective-visit-weighted average
    `w' = (n_A*w_A + n_B*w_B)/(n_A+n_B)` where `n_region` = committed
    decision visits for that region; `n_A+n_B=0` keeps survivor; option
    posterior counts add when applicable. If hashes mismatch -> keep survivor
    head state, archive retired head, record incompatibility. Retired code
    slots tombstoned; output remap maps retired -> survivor at output epoch.
- **Death:** archive all channel nodes/decision heads; tombstones for IDs/slots;
  parent/sibling lineage retained; consumers drop at next committed epoch;
  state retained inspectable in checkpoints (not active).
- **Sibling/new child:** fresh prior state unless an exclusive channel moved/
  copied under split; lineage parent ID recorded; never inherits parent ID or
  slots implicitly.
- Exact transfer formulas above are contract-frozen values; combination of
  learned source weights follows the same `n_eff`-weighted average rule.

### 2.6 Sparse region-output code space, capacity, remap ledger (B2, B3i)

All output codes are **sparse binary one-hot/block codes**, not fixed-width
binary integers.

- **Capacity (frozen v1, configurable at map creation):**
  `region_code_slots = 4096` slots, `region_code_slot_width = 32` bits =>
  131,072-bit sparse region-output code space. Slots are allocated atomically
  from a free-slot bitmap; each active/tombstoned slot is owned uniquely by a
  key `[kind region-id channel-id block-index]`. No sharing/overlap. Default
  capacity covers 1 region metadata slot + per-channel output slots; if the
  pool is exhausted, allocation fails deterministically with
  `:region-code-space-exhausted`, aborting the transaction (§2.1 rollback) and
  requiring a **versioned code-space expansion amendment** (schema/version
  bump + explicit remap ledger; no silent overlap/reuse). No slot is reused
  within a code-space version; dead/merged slots remain tombstones until an
  explicit versioned reset/expansion remap.
- **Slot layout (32 bits):**
  - bit 0: presence/active bit (`1` for active slot contents; zero slot is
    valid for inactive/tombstoned outputs, never emitted).
  - bits 1-4: calibrated confidence bin one-hot over 4 bins `[<0.5, 0.5-0.7,
    0.7-0.9, >=0.9]` (one bit set; bin thresholds are frozen calibration
    bins).
  - bits 5-8: calibrated surprise/anomaly severity bin one-hot over 4 bins
    `[low, normal, elevated, tail]` indexed by calibrated tail probability/
    anomaly quantile thresholds `(0.5, 0.2, 0.05)` (one bit set).
  - bits 9-12: regime flag one-hot over 4 states `[stable, rising, falling,
    shock]` (exactly one bit set; unknown/low-evidence maps to the `stable`
    bit with the low confidence bin).
  - bits 13-16: for `:meta` slots provenance category one-hot over
    `[raw-input, lower-region, recurrent/feedback, mixed/unknown]`; for channel
    slots channel-family one-hot over `[count, binary, categorical,
    continuous/binned]`.
  - bits 17-31: outcome/posterior support block: 15 bits per block. A channel
    with `K >= 1` declared outcome bins allocates `ceil(K/15)` contiguous
    channel slots (`block-index = 0 .. ceil(K/15)-1`). Outcome bin `k`
    (0-based) maps explicitly to `block-index = floor(k/15)` and bit
    `17 + (k mod 15)` within that block's slot; metadata blocks bits 0-16 are
    replicated identically in every block slot. Declared outcome bins are part
    of channel schema: categorical Dirichlet-Multinomial has `K` declared
    categories; binary Beta-Binomial has `K = 2` declared outcomes `[0,1]`;
    count Gamma-Poisson has `K` explicitly declared count-support bins with a
    `:support-bins`/`:bin-edges` schema (no implicit binning); continuous
    binned channels have `K` declared quantile/discretized bins. A support bit
    for bin `k` is set iff its calibrated posterior predictive mass
    `>= code_mass_enter = 0.15`; it unsets after mass falls
    `<= code_mass_exit = 0.05` for a committed batch. Empty support emits only
    metadata bits. Missing/non-positive `K` or missing support-bin schema is a
    deterministic error.
- **Channel/output distribution support:** full posterior distributions/
  precisions/confidence intervals live in the calibrated `BeliefSignal`
  (§3/§4), not in bits; slots encode compact sparse support/metadata for
  feature/keying. Multiple channels per region each get their own slot(s);
  region `:meta` slot always has exactly one; a region can own up to
  remaining slots.
- **Exact sparse-block validation:** each 4-bit bin block must have exactly
  one bit set in emitted slots; outcome-support bits may be 0..15 per block
  with hysteresis; reserved/invalid layouts error deterministically; `slot`
  IDs are keyed by `(region_id, channel_id, block_index)` and checkpointed.
- **Deterministic allocation/conflict resolution:** allocation requests in a
  committed batch are sorted by `(kind-priority meta-before-channel,
  region_sort_key, channel_id lex, block_index)`; each takes lowest free slot
  index. Duplicate identical requests are deduped; conflicting ownership is
  impossible by allocator and any attempted conflicting key/ownership raises
  deterministic error (transaction rollback). Remap ledger entry schema:
  `{:ledger-version 1 :region-map-epoch n :output-epoch m :tx-id k
  :kind (:birth|:split|:merge|:death|:slot-alloc|:slot-retire|:placement|
  :schema-migrate|:code-space-expand)
  :from {:region-id .. :channel-id .. :slot .. :block-index ..}
  :to {:region-id .. :channel-id .. :slot .. :block-index ..}
  :schema-hashes {:lattice .. :decision .. :output ..}
  :state-transfer {:mode (:keep|:copy|:fresh|:combine|:archive) :summary ..}
  :code-space-version v}`; entries sorted deterministically, checkpointed and
  auditable; output epoch bumps on any slot allocation/ownership/schema/remap
  change.

### 2.7 Provenance, consumer epoch updates, checkpoints, rollback (B1, I2)

- Provenance records parent/child region/column links, source event/channel
  IDs, spatial/temporal evidence references, and recurrent edge
  classification; provenance is the join between spatial and temporal streams.
- Consumers (policy/critic/decision heads/downstream regions) update at every
  committed observation batch as defined in §2.1; structural/output remaps are
  applied atomically before that batch's updates; consumers maintain
  remap-aware maps keyed by stable IDs/epochs/slots and never read partial
  transaction state. Old-output features are dropped/mapped at the commit.
- **Checkpoints include:** stream/observation counter, region-map/output
  epochs, ID allocators/tombstones, scope<->column/region mapping table,
  column/layout state, region records/lineage/memberships, affinity graph,
  provenance + recurrent edges, code-space slots/ownership/version/remap
  ledger, belief-node states (including sufficient stats/regime state and all
  RNG states), decision-head states (values/precisions/posteriors/evidence),
  consumer remap/weight state, and schema hashes/versions.
- **All RNG streams and initializers are checkpointed:** sampling, birth
  jitter, slot allocation/tie-break, arbiter/Thompson streams, calibration
  bootstrap; each has named state/seed and version. Checkpoint schema version
  and node/head schema hashes are checked on restore. Exact restore reproduces
  bit-identical state including counters/epochs/IDs; version/epoch mismatch is
  a deterministic error unless an explicit versioned remap is supplied and
  recorded in the ledger. Tests cover checkpoints during/after
  birth/split/merge/death and mid-remap, exact continuation, mismatch errors,
  and rollback atomicity.

---

## 3. Calibrated column/region signal contract (operational, B4/R6)

Raw neural activity is never a likelihood. Each signal is a typed generic
`CalibratedSignal` record; calibration methods, parameters, targets, and
minimum-sample/fallback rules are frozen here at contract freeze; exact C0
synthetic generator seeds and statistical test implementation are frozen in
the C0 pre-registration amendment.

- **Common fields:** `:id`, `:source-kind (:column|:region|:lattice)`,
  `:channel-id`, `:source-id`, `:epoch`, `:event-index`, `:kind`, `:value`,
  `:distribution {:type :params :support}`, `:mean`, `:variance`,
  `:precision`, `:precision-norm` (in `[0,1]`), `:calibrated?`,
  `:n-samples`, `:calibration-method`, `:calibration-metrics`,
  `:regime {:flag :probability}`, `:provenance`. `:precision-norm` is defined
  below.
- **Signal-specific frozen methods/targets:**

  1. **Predicted-cell/feature likelihood.** *Trial unit:* one predicted
     cell/feature bit for one column/region on one committed event, with
     pre-event prediction probability `p in [0,1]`; target `y = 1` if the
     predicted feature/cell is active in that event, `y = 0` if the observation
     is available and the feature/cell is inactive. If the observation is
     missing/unavailable for that entity/channel/event, the trial is **not**
     counted as success or failure; it is excluded from calibration counts and
     recorded as an abstention/availability miss (reported rate). *Method:*
     Beta-Binomial posterior predictive with prior `Beta(1,1)` (`alpha0=beta0=1`),
     hierarchical backoff context -> channel -> global; `cal_min_samples=50`
     per active calibration scope. *Targets (known-truth Bernoulli/Beta-Binomial
     streams in C0):* 10 equal-mass-bin ECE `<=0.05`; log-score skill vs
     marginal base rate `>0` with paired-seed bootstrap 10k seed 20261217 95%
     CI excluding 0; at least `10,000` available predictions per C0
     calibration condition (aggregated over bins; per-bin counts reported).
     *C0 clarification:* raw score `p` maps to 10 equal-width bins
     `[0,.1),...,[.9,1]`; Beta(1,1) counts per `(context,bin) -> (channel,bin)
     -> (global,bin)` backoff with min50 per scope; prequential prediction
     means the active Beta posterior mean before counting the current outcome;
     calibrated output must beat raw `p_raw` and context-only/marginal
     baselines on ECE/Brier/log-score (CI lower>0). Exact fixture/seeds in C0
     pre-reg §4.
  2. **Burst/prediction error -> calibrated probability/log-score.**
     *Prediction target:* binary miss event `y_miss = 1` if the observed event
     contains at least one active feature/cell not present in the predicted
     set (an observed prediction error/miss), else `0` when available; missing
     observations are excluded and recorded. *Frozen method:* online 10-bin
     (`cal_bins=10`) equal-count/quantile-binned reliability calibration with
     Beta(1,1) smoothing per bin/channel over rolling `cal_window=500`
     committed events (no isotonic/Platt alternative in v1). Raw burst/error
     score maps to calibrated probability/log-score and Brier/ECE. *C0
     clarification:* quantile edges are fixed from the first `cal_window=500`
     available raw scores per channel (`e_i = sorted_x[floor(i*500/10)]`,
     i=1..9; equal edge goes upper bin via `count(e_j <= x)`); per-bin window
     counts map prior 500 outcomes to those fixed edges and apply Beta(1,1)
     smoothing; evaluate events 501..12000 (see C0 pre-reg §4).
     *Cold-start/fallback:* before `cal_min_samples=50` observations in the
     scope, backoff context -> channel -> global; if global still below
     minimum, emit `calibrated? false`, `precision_norm=0`, neutral prior
     probability and record abstention; raw activity is never a likelihood.
     *Targets:* ECE `<=0.05`, Brier/log-score skill > marginal base rate on
     known-truth C0 streams (`>=10,000` predictions per condition/bin).
  3. **Anomaly -> calibrated log-likelihood/p-value/tail calibration.**
     *Null/window:* standardized prediction-error residual against a rolling
     null window of `cal_window=500` committed events; one-sided empirical
     upper-tail p-value
     `p_tail = (count(null_residual >= r) + 1) / (n_null + 2)` with Beta(1,1)
     smoothing over the rolling null window. Frozen canonical fields/direction:
     `:anomaly-pvalue = p_tail` (smaller = more anomalous),
     `:anomaly-log-likelihood = ln p_tail` (<=0; more negative = more
     anomalous), and canonical thresholding score
     `:anomaly-score = -ln p_tail >= 0` (larger = more anomalous). Alarms at
     nominal alpha are exactly `p_tail <= alpha` iff `anomaly-score >=
     -ln(alpha)`; no alternative `1-p` field/direction is emitted/used.
     *Minimum samples/power:* `cal_tail_samples=100` history events before
     active; rolling window uses adaptive denominator
     `n_null=min(500, history_count)` with `p_tail=(count(null_window >= r)+1)/(n_null+2)`
     from 100 history events (first100 events cold-start abstain); C0
     known-truth fixture uses `>=100,000` null events per alpha calibration
     condition (at alpha .01, expected 1,000 false alarms; binomial 95%
     half-width ~0.0006 << 0.02; available null after 100 abstentions=99,900)
     plus `>=1,000` anomaly events for detection reporting (separate
     deterministic spacing stream; C0 pre-reg §4). *Targets:* empirical FPR at nominal
     `alpha in {0.01,0.05,0.10}` within `±0.02` absolute; tail calibration
     covers false-alarm rate/detection delay; insufficient history emits
     `calibrated? false`, neutral low confidence, `precision_norm=0`.
  4. **Readout posterior/confidence.** *Frozen method:* Bayesian Dirichlet
     posterior with symmetric prior `alpha_i = 1.0` for classes `i=1..K`
     (Dirichlet-Multinomial counts), plus **scalar temperature scaling `T`**
     applied to posterior probabilities `softmax(log(p)/T)`, fitted by
     minimizing log-loss on a rolling held-out calibration buffer of
     `cal_window=500` events via deterministic grid search
     `T in {0.50,0.55,...,3.00}` (step 0.05, includes `2.5`; ties choose
     smallest T); cold-start/default `T=1.0` until fitted; refit every 500
     committed events (schema-versioned). *C0 clarification:* temperature
     scales raw posterior `p_T(i)=softmax(log(r_i)/T)`; Dirichlet counts per
     scope use symmetric prior `alpha_i=1`, posterior mean
     `q_i=(count_i+1)/(N+K)`; active emission is the log-linear pool
     `p_cal_i = q_i*p_T(i)/sum_j q_j*p_T(j)` (equivalently
     `softmax(log q_i + log r_i/T)`); T is fit by mean log-loss of `p_T` on
     the previous 500 held-out pairs. ECE is frozen as flattened per-class
     ECE-10 over all K class predictions per trial (pooled trial-major);
     top-label confidence/accuracy ECE-10 is also reported and required
     `<=0.05`. Credible sets use top-mass class order (ties lowest class
     index) with randomized boundary-class inclusion probability
     `lambda=clamp((c-cum_before)/p_boundary,0,1)` from a named deterministic
     RNG stream; empirical coverage must be within `±0.05` of nominal
     50/80/90/95%. *Minimum samples:* `cal_readout_samples=100` per
     calibration scope; backoff per-context -> per-channel -> global; below
     minimum emit prior-smoothed/uniform probability, `calibrated? false`,
     confidence 0, `precision_norm=0`. *Targets:* ECE `<=0.05` both flattened
     and top-label; log-score > marginal prior/uniform baseline; credible
     coverage above; C0 fixture `>=10,000` predictions across K classes.
  5. **Uncertainty/precision/regime.** *Uncertainty/precision:* posterior
     predictive intervals from the channel likelihood
     (Gamma-Poisson/Beta-Binomial/Dirichlet-Multinomial/binned) using the same
     prior; no separate tuning parameter. `precision_norm = clamp(1 -
     H(Q)/log(K), 0.0, 1.0)` for a posterior `Q` over `K >= 2` declared outcome
     bins (natural log; `K<=1 -> 1.0`); `H(Q)` is Shannon entropy in nats.
     *Interval/posterior targets:* coverage at nominal 50/80/90/95% within
     `±0.05` (central discrete quantile rule
     `lo=min{k:F(k)>=(1-c)/2}`, `hi=min{k:F(k)>=1-(1-c)/2}`); PIT histogram
     over 10 fixed equal-width probability bins `[0,.1),...,[.9,1]` has each
     bin mass in `[0.05, 0.15]` (absolute tolerance; no alternative p-value
     test); C0 fixture `>=10,000` interval predictions. *C0 clarification:*
     Gamma-Poisson fixture uses per-channel exposure scaling `E=50` with
     Gamma(1,1) rate prior (`P(Y=k)=(1/51)(50/51)^k`); declared support schema
     for unbounded count precision is `K=16` bins `{0},...,{14},{15,...}`;
     `precision_norm` uses the entropy `Q` over those declared bins (C0
     pre-reg §4). *Regime flag:* two-sided
     CUSUM on standardized log-score residual with drift `k=0.5` sigma,
     alarm threshold `h=5.0` sigma, reset after alarm; cold-start until
     `cal_min_samples=50` -> `stable` with low confidence, precision_norm 0.
     C0/C1 known change-point fixtures report detection delay and false-alarm
     rate; targets are pre-registered in C1 (delay reporting required in C0).
- **Accumulation and abstain fallback:** calibration statistics accrue per
  `(region/channel/context bucket)` at committed batch cadence with backoff
  order context -> channel -> global; minimum samples are 50 (predicted/
  burst/precision/regime), 100 (anomaly tail history), 100 (readout). When a
  scope is below minimum, emit neutral prior/smoothed value with
  `calibrated? false`, `precision_norm=0`, and an abstention record; decision
  inputs use zero precision/neutral value and never block decisions (trusted/
  default module fallback §5). Calibration metrics/reliability/coverage/ledger
  use existing `holon.lattice.calibrate`/ledger infrastructure. C0 tests must
  exercise actual calibration on known-truth synthetic distributions (not only
  schema/type checks), including cold-start/abstain fallback and the fixture
  sample sizes above.

---

## 4. Per-region Bayesian belief nodes and channel-type contract (I3)

- **Creation/attachment resolution:** a region has a mandatory `:meta` node/
  slot and **zero or more channel nodes**. Nodes are created/attached:
  (a) at region birth for channels explicitly declared/observed in the birth
  event (initialized from prior); or (b) lazily on the first committed
  observation/outcome of a new channel routed to that region by provenance.
  Lazy attachment commits in the **same committed observation epoch** (and
  structural/output epoch if slot alloc/region-map changes), with node ID
  `region:<id>:ch:<channel-id>:v1`; inactive channels have no node. Late
  channel attachment emits a remap/ledger entry and initializes with channel
  prior; no uninitialized/placeholder nodes.
- **V1 supported channel likelihoods (frozen prior parameterization):**
  - Gamma-Poisson count: prior `Gamma(alpha0=1.0, beta0=1.0)` on rate; additive
    sufficient stats `sum_counts`, `exposure`; posterior predictive Negative
    Binomial/Poisson-Gamma; per-channel exposure scaling.
  - Beta-Binomial binary: prior `Beta(alpha0=1.0, beta0=1.0)`; additive
    successes/failures; posterior predictive Beta-Binomial with Beta prior
    smoothing.
  - Dirichlet-Multinomial categorical: prior `Dirichlet(alpha_i = 1.0 for
    i=1..K)`; additive category counts; posterior predictive Dirichlet-
    Multinomial; `K` is channel schema; support block 15 outcomes/block.
  - Continuous/binned channel: v1 supports declared quantile/discretized bins
    (`K<=64` frozen) with Dirichlet-Multinomial over bins (bins/edges in
    channel schema). Continuous Gaussian/Inverse-Gamma is explicitly deferred
    to **C1 pre-registration amendment** (not required for C0; no placeholder
    in v1).
- **Node links/state:** parent/child links from provenance DAG (recurrent
  links explicit), neighbor/affinity links from region affinity graph; learned
  source/evidence weights; state includes priors, sufficient stats, effective
  sample count, RNG states, forecast-ledger id; outputs expose posterior
  predictive distribution, uncertainty/precision, calibration/coverage,
  regime flags, source attribution. State transfer follows §2.5; schema
  hash includes likelihood family, prior params, K/bins, source/feature schema
  version; incompatible combine -> survivor kept/retired archived.
- **Predictive vs decision heads:** predictive count nodes have count/
  outcome likelihoods above; decision-head state (action/option payoffs,
  preferences/precision, posterior over goals/controllers, EFE terms) is
  separate with its own schema hash, sharing stable IDs/lifecycle/epochs/
  event-stream/transfer/checkpoint machinery.
- **Complexity:** O(1) per node update over its channel sufficient stats;
  memory O(columns + edges + regions*channels + decision_heads*options*features);
  no M^2 tables; sparse updates; latency measured (§7.3).

---

## 5. Decision hierarchy, motivated control, arbiter, and bridge (B6)

### 5.1 Separate decision heads and proposals

Each region/module has a separate decision-head record (`decision_schema_hash`,
option/action/value/precision/posterior/EFE/EVC state) sharing lifecycle/IDs/
epochs/checkpoints with its region. It consumes calibrated local signals/
beliefs, goals/preferences, and action/efference/outcomes, and proposes options
or action values plus precision/confidence and predicted outcomes. Modules
learn on their own outcome channels and update every committed batch even when
not selected; dynamic candidate registration/retirement uses A1 stable IDs/
archive/restore, no fixed K, region-agnostic sparse features.

### 5.2 Motivated control: goals, EFE, EVC, safety (concrete forms)

- **Goals/preferences:** generic deployment goal/outcome channels with
  `C_g(o) = -drive_g(o)` (goals.clj semantics). Preference mapping (frozen):
  `P_g(o) = softmax(beta_g * C_g(o))` over the declared finite outcome
  support/bins `O`, default `beta_g = 1.0`, with learned contextual goal
  precision/preference weights (hierarchical prior/context sparse features).
  The form and `beta_g` default are frozen at contract freeze; learned goal
  precision feature/learning parameters are frozen in the C1 pre-registration
  amendment.
- **Forward models / EFE (corrected decomposition, R2):** decision heads
  expose calibrated action-conditioned outcome predictive distributions
  `Q_m(o|pi)` over declared outcome bins `O` (from calibrated action-
  conditioned Beta-Binomial/Gamma-Poisson/Dirichlet-Multinomial/binned outcome
  models or region belief nodes; interface `:predictive` maps outcome bin ->
  probability), and at least one of:
  (a) a hidden-state/parameter posterior `Q_m(s|pi)` with observation model
  `P(o|s)` (`:latent-posterior` + `:observation-model`), or
  (b) an explicit model-parameter posterior/sample interface
  (`:theta-posterior` or `:posterior-samples`) for epistemic information gain.

  When (a) is available, the frozen EFE decomposition is:
  - `risk = D_KL( Q_m(o|pi) || P_g(o) )`
  - `ambiguity = E_{Q_m(s|pi)}[ H( P(o|s) ) ]`
  - `EFE_m(pi) = risk + ambiguity = -E_{Q_m(o|pi)}[ ln P_g(o) ] - I_m(s;o)`
    where `I_m(s;o) = H(Q_m(o|pi)) - E_{Q_m(s|pi)}[ H(P(o|s)) ]` is the
    expected information gain (epistemic value). This is the risk + ambiguity
    EFE with an explicit epistemic term.

  When only direct `Q_m(o|pi)` plus parameter samples/posterior (b) are
  available, the frozen formula is:
  - `G_prag = D_KL(Q_m(o|pi) || P_g(o)) + H(Q_m(o|pi)) = -E_Q[ln P_g(o)]`
    (pragmatic expected cost only; NOT labelled risk+ambiguity EFE)
  - `I_epi = E_{Q(theta|pi)}[ D_KL(Q(o|pi,theta) || Q(o|pi)) ] >= 0`
    (expected information gain / epistemic value)
  - `EFE_m(pi) = G_prag - I_epi` (method label
    `:direct-plus-theta-info-gain`; equivalently `G_prag + epistemic_cost`
    with `epistemic_cost = -I_epi`). Since EFE is minimized, positive
    information gain lowers EFE / raises preference for informative options.

  When a decision head exposes only direct `Q_m(o|pi)` with neither latent
  state nor parameter posterior/samples, `KL(Q||P_g) + H(Q)` is explicitly
  reported as `method=:pragmatic-cost` (never as risk+ambiguity or info gain);
  exploration for that head must use explicit Thompson/precision sampling
  (`method=:thompson`) rather than claiming an EFE information-gain term.
  Exploration/option selection uses posterior uncertainty/EFE epistemic term
  or Thompson sampling; no arbitrary novelty-reward module exists. **Fallback:**
  if `Q_m(o|pi)` is uncalibrated/insufficient samples or a goal has no declared
  outcome distribution, use posterior expected payoff/utility from normalized
  Q-values with `method=:posterior-payoff` and report the fallback; never
  NaN/undefined. C0/C1 tests verify: for a known latent-state model,
  `EFE == -E_Q[ln P_g] - I(s;o)` and `KL+H == pragmatic cost` numerically;
  for a known parameter-posterior model, `EFE == G_prag - I_epi`,
  `I_epi > 0`, and an informative option has strictly lower EFE (higher
  preference) than an otherwise identical uninformative option; labels/methods
  match the available interface; fallback/Thompson paths are labelled
  correctly and exploration claims match the formula.
- **EVC identity/intensity/duration/switch (R3):** per-decision normalized
  values `v_m(x) = w_hat * Q_m(x)` (normalized to [-1,1] via running EMA scale
  when needed). For candidate controller/option `m` vs previous `m_prev`:
  `EVC_m = v_m(x) - c_intensity * u_m - c_switch * 1[m != m_prev]` where
  `u_m = intensity_m / 2.0` is normalized control intensity/attention demand
  in [0,1] (so `c_intensity` multiplies normalized u_m, with default
  `c_intensity = 0.05`). Identity selection: lazy/hysteretic commit — switch
  to best `m*` only if `EVC_{m*} - EVC_{m_prev} > switch_threshold = 0.05`
  persisted for `switch_patience = 2` decisions; otherwise keep `m_prev`
  (dwell minimum `dwell_min = 1` decision). Duration continues until switch
  evidence or `max_dwell` (value frozen in C1 pre-reg; proposed 50 decisions);
  learned switching/control costs are frozen in C1 pre-reg.

  **Intensity mapping (frozen):** `precision_norm` is the calibrated quantity
  in `[0,1]` defined in §3 item 5 (`0` = uniform/no precision, `1` = point mass
  / maximum precision). For `precision_norm in [0,1]`, define monotone linear
  `intensity = clip(0.25 + 1.75 * precision_norm, 0.25, 2.0)`, whose range is
  `[0.25, 2.0]` with both bounds reachable. Expected values (test table):

  | precision_norm | 0.00 | 0.25 | 0.50 | 0.75 | 1.00 |
  |---|---:|---:|---:|---:|---:|
  | intensity | 0.25 | 0.6875 | 1.125 | 1.5625 | 2.00 |

  Intensity scales attention/policy precision/control budget; C0 tests assert
  the monotone mapping, exact bound values, and clamping for any out-of-range
  precision_norm input (clamped before mapping).
- **Trusted/default objective module and no-regression guard:** deployment
  configuration declares a generic trusted objective/outcome channel/module ID
  (`:trusted-objective-module`, no hard-coded domain) with a hierarchical prior
  favoring it; it is always active and serves as fallback. Auxiliary/region
  modules may override only when: (a) calibrated (`calibrated? true`, minimum
  samples), (b) expected improvement over trusted baseline exceeds EVC switch/
  control cost with calibrated uncertainty, and (c) a no-regression guard
  shows no performance degradation over the rolling evaluation window. The
  guard form and fallback behavior are frozen here; its numeric window and
  tolerance (proposed window 100 decisions, tolerance 0.02 normalized value)
  are frozen in the C1 pre-registration amendment. On guard failure/
  calibration loss, fall back to trusted module; override/fallback rates and
  diagnostics reported. Objective alignment: module rewards are not assumed
  additive; each head declares channel relationship; combination requires
  either an additivity test or calibrated normalized precision weights
  (per-channel A5-style normalization + prior shrinkage); tests verify
  additivity or weight calibration.
- **Proper-horizon arbiter credit (frozen R7):** evidence is computed only at
  **option/controller segment boundaries**. A segment starts at decision `t0`
  when a controller/option `m_ctrl` is committed (including trusted/default
  fallback) and ends at `T`, the next committed controller/option switch or
  episode end; segment length `T - t0 + 1 >= 1` events/steps. During the
  segment, module proposal Q/value heads update normally every committed batch
  on their own channels, the segment-scoped baseline head `Q_m^seg` updates
  with the truncated target below, and the active segment accumulates
  discounted module rewards per module `m`:
  `G_m = sum_{t=t0}^{T} gamma^(t-t0) * r_m(t)`, with `gamma = 0.95` (terminal
  step included; terminal value target zero after `T`).
  **Segment-scoped baseline semantics (R4):** `V_m = Q_m^seg(s_{t0}, a_{t0})`
  is read from a **segment/option-scoped module value head** whose target is
  the discounted module return only to segment end `T` with terminal value
  zero at/after `T` (initial `Q_m^seg = 0`; weights may persist across
  segments, but targets truncate at each segment end; continuing/proposal Q
  heads are separate and are never used directly as `V_m` without an explicit
  frozen conversion). Module segment-head updates during the segment are
  aligned with this baseline: for `t < T`,
  `delta_t = r_m(t) + gamma * Q_m^seg(s_{t+1}, a_{t+1}) - Q_m^seg(s_t, a_t)`;
  for the last step `t = T` (segment end or episode terminal), bootstrap is
  zero so target is `r_m(T)` (no reward after `T` leaks into the target).
  Then `e_m = G_m - V_m` is a proper segment advantage/return residual; for a
  correct segment baseline `E[G_m - V_m] = 0`. **Required tests:** a known
  fixed-sequence segment test verifies exact zero residual `G_m - V_m` for an
  exact segment baseline and seeded-rollout mean residual CI containing 0;
  a truncation test verifies rewards after `T` do not enter targets/evidence;
  terminal episodes flush the segment before reset.
  Evidence is normalized per module channel by a running EWMA standard
  deviation `sigma_m` (update `sigma_m <- sqrt((1-ema_rate)*sigma_m^2 +
  ema_rate*e_m^2)`, `ema_rate = 0.01`, initialized `1.0`, applied after
  normalizing this segment) with floor `scale_floor = 0.1`:
  `y_m = clip(e_m / max(scale_floor, sigma_m), -5.0, 5.0)`.
  At segment end (before starting the next segment), the arbiter updates its
  posterior only via `observe(m_ctrl, psi_at_t0, y_{m_ctrl})`, where
  `psi_at_t0` is the psi context vector recorded at the segment's first
  decision and `m_ctrl` is the module that controlled the segment (trusted
  module if fallback was active). No arbiter observe occurs mid-segment and
  no immediate per-step reward is passed to the arbiter. Other modules' own
  Q heads/calibration update from their channels as usual. Terminal episodes
  flush the current segment before reset; a zero-length/never-started segment
  emits no evidence. The interface fields are `:segment-start`,
  `:segment-end`, `:segment-controller`, `:segment-evidence` (raw `e_m` and
  normalized `y_m`); C1 tests verify mid-segment no-observe, boundary observe
  values/features, normalization/clipping, terminal flush, and that arbiter
  posterior decisions use these evidence values only.
- **Top-down / bottom-up messages and timescales (R7):** generic message
  records: top-down `{:epoch :source-level :target-level/regions :goal-prior
  P_g :precision pi_g :timescale}`; bottom-up `{:epoch :source-region/channel
  :evidence log-score/residual :prediction-error :uncertainty :calibration}`.
  **Level indexing/timescales (frozen):** level 0 (raw-input columns/regions
  and per-event belief/calibration updates) updates on **every committed
  observation batch**: `period_0 = 1`. Region/hierarchy aggregation and
  top-down/bottom-up message levels `r >= 1` update every
  `period_r = base_period * 2^(r-1)` committed events with `base_period = 20`
  (level 1 = 20, level 2 = 40, level 3 = 80, ...); their aggregation/damping
  EMA factor is `1/period_r` on that level's prior/precision aggregation.
  Top-down messages from level r -> r-1 are emitted only at committed
  level-r period boundaries and applied atomically before that batch's
  consumer update; bottom-up evidence from lower levels is summarized/returned
  at the same boundary; never mid-transaction. Parameters are clipped to
  bounded ranges (`precision_norm in [0,1]`, preferences normalized,
  `intensity in [0.25,2.0]`, level parameters clipped to declared [0,1]
  ranges for weights/precisions and signed bounds for thetas). **C1
  no-oscillation/monotonic acceptance criteria (frozen):** under constant
  input, level-r aggregation error must decrease monotonically (no overshoot
  > 0) to within 1% of the constant input within `5*period_r` committed
  events and remain within `±1e-6` thereafter; under a step input, overshoot
  `<= 20%` and settling within `5*period_r`; outputs remain within declared
  bounds with no limit cycle under constant drive. C1 tests also require
  hierarchical benefit over flat control; exact fixture data/seeds are frozen
  in the C1 pre-registration amendment.
- **Safety/lethal floors:** generic asymmetric hard-constraint/safety-channel
  representation `(safe_set/floor, violation_penalty)`; proposals whose
  predicted outcome violates a floor are masked/rejected when any safe
  proposal exists; no additive reward can trade away a floor (infinite/asymmetric
  nonlinear penalty); if all options predicted unsafe, choose minimum-risk
  deterministic option and record unavoidable violation. Tests verify
  non-linear non-trade behavior (huge reward cannot override floor).
- **Top-level decision hierarchy:** higher levels set prior preferences/
  precision for lower levels at slower timescales; lower levels return
  calibrated evidence/prediction errors/outcome updates; action/goal-level
  arbitration, never scalar reward blending.

### 5.3 Generic BeliefSignal schema and bridge (no parallel worlds)

`BeliefSignal` schema (contract-frozen base):
`{:signal-version 1 :id :source-kind (:column|:region|:lattice|:decision-head)
:source-id :epoch {:observation :region-map :output} :event-index :channel-id
:kind (:count|:binary|:categorical|:binned|:continuous|:outcome|:proposal)
:distribution {:type :params :support} :mean :variance :precision
:confidence :calibrated? :n-samples :calibration {:ece :log-score :coverage
:reliability} :regime {:flag :probability} :provenance {:parents :columns
:events :channels} :safety {:floor? :safe?}}`.

- A single generic bridge (`RegionBeliefBridge`) carries these records and
  generic action/efference/outcome channels between the unified token/stream
  loop and the agent env loop: both loops publish generic events/actions/
  efference into the same bridge/channel bus and consume BeliefSignal/proposal
  records; there are no parallel architectures. Bridge cadence: emits at
  committed observation batches/epochs; actions/efference committed in the
  same batch before policy/decision update; default-off path is bit-identical
  to existing engine/agent defaults; tests cover both directions (action/
  outcome feed belief nodes/heads; belief/proposal records enter
  policy/arbiter features) and exact disabled-path identity. Exact feature
  encodings/widths are C1 pre-reg items; schema/cadence/default-off are
  contract-frozen.

### 5.4 Design requirements folded in from the v5 negative

1. **Aligned objective decomposition/precision weights:** modules are not
   assumed to be an additive decomposition of task reward; combine only via a
   tested additivity relation (`sum_m Q_m = Q_objective`) or calibrated
   normalized precision weights (per-channel A5-style normalization +
   hierarchical shrinkage toward the trusted module).
2. **Trusted/default task module:** generic `:trusted-objective-module` config
   (deployment-supplied objective channel, no hard-coded domain), hierarchical
   prior, fallback on calibration/regression failure, reported override/
   fallback rates.
3. **Proper-horizon arbiter credit:** use the segment return residual/
   normalized advantage equation in §5.2, not myopic immediate step reward.
4. **Richer generic arbiter features:** sparse region-agnostic features include
   module Q/value advantage, uncertainty/reliability, calibration, region/
   lattice belief posteriors/regime/confidence, action/efference context, and
   generic context conjunctions.
5. **Channel scale standardization:** outcome/reward channels standardized by
   running statistics/calibrated precision before combination; no raw scale
   dominance.
6. **Exploration/EFE correctness (R2):** exploration/option selection uses the
   calibrated epistemic term defined in §5.2:
   `I_m(s;o) = H(Q_m(o|pi)) - E_{Q_m(s|pi)}[H(P(o|s))]` and
   `EFE = risk + ambiguity = -E_Q[ln P_g(o)] - I_m(s;o)` when a latent-state/
   observation model exists; or explicit parameter information gain
   `I_epi` and `G_prag` when only `Q(o|pi)` + parameter posterior/samples
   exist, with `G_prag` and explicit `I_epi` combining as
   `EFE = G_prag - I_epi` (information gain subtracts from
   expected free energy / raises preference for informative options);
   direct-only heads label `KL(Q||P_g)+H(Q)` as `:pragmatic-cost` and use
   explicit Thompson/precision sampling rather than claiming EFE info gain.
   No arbitrary novelty-reward module; C0/C1 tests assert `EFE == G_prag -
   I_epi`, `I_epi > 0` produces lower EFE for informative options, and labels
   match numerically.
7. **Calibration/switch diagnostics:** report calibration/ECE/log-score/
   coverage, precision/uncertainty, responsibility/switch/dwell counts, EVC
   costs, trusted fallback usage, and floor constraints; outcome-independent
   pre-registered evaluation only.

---

## 6. Positive self/agency learning criteria (B5)

- **No supplied self token required:** the self entity/column/region is
  discovered from action/efference-conditioned prediction/controllability and
  provenance. Adapters supply action and efference channels plus generic
  entity observations; optional ground-truth self labels are **evaluation-only
  metadata** (never construction features) and may be withheld entirely.
- **Positive C1/C2 criteria:** the form, fixture requirements, evaluation-only
  label policy, withheld/swapped controls, and reporting requirements below
  are frozen at contract freeze; the numeric gate values listed as proposed
  are frozen in the C1 pre-registration amendment (row 12b).
  1. **Action-conditioned prediction/likelihood improvement:** on a fixture
     with own vs other caused effects of similar marginal appearance but
     distinct action contingency, the action-conditioned model must beat the
     action-independent baseline on held-out log-score/likelihood with paired-
     seed bootstrap 10k seed 20261217 CI lower > 0 (proposed effect size at
     least 0.05 nats/event; freeze in C1 pre-reg).
  2. **Calibrated controllability/agency estimates:** posterior/calibrated
     probability that an entity/effect is self-caused separates self-caused vs
     other-caused effects with AUC >= 0.90 and calibration ECE <= 0.05
     (proposed; C1 pre-reg freezes exact), reporting accuracy/calibration/
     confusion/failure modes.
  3. **Self-entity/region/provenance recovery under withheld labels:**
     discovered self-associated column/region/entity/provenance set matches
     evaluation-only ground-truth self assignment with F1/accuracy >= 0.90
     (proposed; C1 freeze), evaluated with labels withheld from construction;
     deterministic/reproducible across seeds.
  4. **Swapped-agency controls:** permuting/swapping action or efference
     channels (or swapping self/other labels for evaluation) must remove/
     invert the action-conditioned advantage and controllability separation
     (e.g. advantage CI includes/under 0 or agency AUC drops to chance range;
     pre-registered threshold). Failure modes reported.
  5. **Self-model quality reporting:** C1/C2 must report action-conditioned
     prediction log-score/calibration for self-caused vs other-caused events,
     agency accuracy/ECE, recovery F1, swapped-control deltas, and provenance
     linkage. In C2 Doom, evaluation-only self labels are used **for scoring
     only**, never as input features/construction tokens; the self entity/
     representation is discovered from generic observations and action/
     efference channels, and withheld/swapped self-label and action/efference
     controls are retained.

---

## 7. Staged tests-first plan, budgets, and scope (B7, I4)

All stages are opt-in/default-off; disabled paths bit-identical to existing
defaults; engine contains no domain tokens; tests first (failing tests
committed before implementation); every stage has its own pre-registration
amendment freezing exact suites/generators/seeds/gates/tolerances before any
code/run of that stage. No stage starts before its required open decisions are
frozen (§8).

### 7.1 C0: opt-in contract/lifecycle/belief/calibration/input implementation and tests

- **Scope clarification:** C0 is **new opt-in code** implementing the generic
  region/lifecycle/belief/code-space/calibration/input-contract modules and
  instrumentation, default-off, with disabled behavior bit-identical to
  existing defaults (no behavior change on existing paths). C0 does **not**
  change defaults and does not claim spatial/decision performance.
- **Freeze prerequisite:** all contract-frozen decisions in §8 (value column
  "contract freeze") must be accepted before C0 code; C0 pre-registration
  amendment freezes any C0-specific fixture/budget/test parameters marked
  "C0 pre-reg".
- **Deliverables/fixtures/tests:** identity/scope mapping; deterministic
  event-unit counting, commit/batch rules, precedence/rollback; lifecycle
  birth/split/merge/death/hysteresis/affinity graph; transfer/schema-hash/
  merge formulas; sparse slot code-space allocation/exhaustion/expansion
  error/remap ledger; placement/centroid/medoid/unique address; provenance SCC
  hierarchy/recurrent; consumer cadence/remap; checkpoints/RNG/schema/restore/
  errors; **lazy-decay edge hysteresis/eviction scheduler tests (decay-only
  crossing of a_exit/a_enter, exact patience counters, touch reschedule/stale
  cancel, lifecycle active graph);** belief-node channel types/prior params/
  lazy attach; calibrated signal
  operational tests on known-truth synthetic distributions (ECE/log-score/
  Brier/coverage/PIT/anomaly FPR/cold-start fallback); generic input contract
  adapters/fixtures (Doom reference-only, bnm-like, network-like, repo E3) and
  mixed-input/withheld channel/modality/self-label/swapped-label controls;
  direct affinity-community parity; **capacity exhaustion/versioned expansion/
  rollback tests; schema mismatch transfer/merge incompatibility tests;
  region/column identity persistence across layout churn tests; stationary-
  input false-repartition/churn control (original S1c control);** default-off
  bit-identical; engine token scan clean; latency/memory/checkpoint
  measurements.
- **C0 acceptance (contract-frozen criteria; C0 generator seeds/statistical test code via C0 pre-reg rows 5b/8b/11b/21b):** all invariants/
  contract tests pass; zero ID/slot reuse over stress; exact checkpoint and
  deterministic stream reproduction; calibration tests meet §3 tolerances
  (ECE <=0.05, log-score skill CI lo >0, coverage ±0.05, anomaly FPR ±0.02,
  PIT 10-bin mass each in [0.05,0.15]) with cold-start fallback verified;
  no raw activity used as likelihood; self-label withheld/swapped controls show
  no privileged dependency; disabled paths bit-identical; token scan clean;
  budgets §7.3 pass standalone/quiet host.

### 7.2 C1: generic dynamic-region + decision-node testbed (pre-reg required)

- **A C1 pre-registration amendment is required before any C1 code/run**,
  freezing exact synthetic suites/generators/seeds/gates/tolerances/budgets
  and all decisions marked "C1 pre-reg" in §8. No placeholder.
- Required test dimensions: synthetic region/column event streams with
  birth/split/merge/death during runs driving decision heads with state
  transfer/no stale outputs; lattice nodes + separate decision heads lifecycle/
  checkpoints; calibrated signal generation and **calibration gates not only
  return**; proposals/arbitration with proper-horizon credit, normalized
  precision weighting, trusted/default module fallback + no-regression vs
  trusted baseline + override calibration; safety-floor non-trade tests;
  EFE/EVC switching/hysteresis/dwell and formula/label tests (including
  pragmatic-only vs risk+ambiguity+info-gain and EFE==G_prag-I_epi
  informative-option preference); proper-horizon segment-scoped baseline
  zero-residual/truncation tests; hierarchy/timescale
  slower-update/no-oscillation and hierarchical benefit vs flat control;
  positive self/agency criteria (§6) with withheld/swapped labels and
  own-vs-other contingency fixture; mixed-input/anchor and controlled-
  assignment selectivity; abstract/concrete probe controls; direct affinity-
  community reference parity tolerance; cross-domain fixtures (bnm-like,
  network-like, repo E3) forming domain-appropriate regions from input
  structure alone; **capacity exhaustion/versioned expansion/rollback tests;
  schema mismatch transfer/merge incompatibility tests; region/column
  identity persistence across layout churn; stationary-input false-
  repartition/churn control;** latency/memory/determinism/checkpoint tests.
- **Proposed C1 acceptance gates (exact numbers frozen in C1 pre-reg):**
  learned-region/decision system beats monolithic/flat and fixed-region
  controls on primary return/homeostatic metric (paired-seed bootstrap 10k
  seed 20261217 CI lower >0) on pre-registered nonstationary/adaptive suites;
  calibration gates ECE/log-score/coverage/anomaly FPR pass; trusted fallback/
  no-regression and override calibration pass; positive agency/self criteria
  listed below; swapped-self/action controls remove/invert advantage; hierarchy
  benefit vs flat control CI lower >0 with bounded/no-oscillation updates;
  dynamic lifecycle changes no stale outputs; direct affinity reference parity
  within pre-registered tolerance; mixed-input/anchor assignment selectivity
  above pre-registered chance/threshold; default-off bit-identical; budgets
  §7.3 pass; exact deterministic rerun/checkpoint restore.

### 7.3 C2: Doom learned-region integration (own frozen amendment required)

- **C2 needs its own frozen amendment/gates before any C2 code/run**; it is
  not covered automatically by C0/C1. Adapter supplies generic map entities/
  events/items, self as one entity, generic action/efference channels, with
  withheld/swapped self-label controls and no hand-assigned regions; Doom names
  are evaluation references only. Comparison to accepted baselines (default
  agent, linear-Q, scripted, random, tau-anneal, v5 arms) with pre-registered
  equal-budget v3/v4/v5-style adoption gates, per-seed/blocks/pooled 200-ep
  curves for best defender, calibration/module diagnostics, latency, official
  scenario files/reference artifacts untouched; S2/S3 unchanged/separate.
- **v5 lessons are operational C2 gates:** aligned objective decomposition/
  additivity test or calibrated normalized precision weights; trusted/default
  module fallback/no-regression vs trusted baseline; proper-horizon arbiter
  evidence; calibrated posterior (ECE/log-score/coverage) gates; no arbitrary
  novelty-reward module; channel scale normalization; per-seed/block/
  diagnostics/latency reported; no hand-assigned regions; no privileged self.

### 7.4 P-S1b2: spatial-layout redesign prerequisite (paused; not a C1/C2 gate)

- Status: **paused by the reviewed scope-change amendment (holon-1l7.8,
  2026-12-19)**. P-S1b2 is not a prerequisite for C0/C1/C2 and no S1b-2
  redesign/tuning/full E6 work is active.
- Reopening criteria: a workload must demonstrate either (a) direct sparse
  affinity hits a scaling limit (graph size/edge density/community quality/
  latency/memory/update cost), or (b) genuine geometric coordinates are
  present and require a learned layout. Reopening requires a new reviewed
  pre-registration amendment fixing the stopped preflight's root causes
  (no-decay accumulator, clean post-change oracle, spectral/saddle/degree-cap
  degeneracy, frozen-control births, exclude-pair leakage, global AUC and
  torus-sphere artifacts) and defining redesign ideas/adoption and downstream
  region gates; see `docs/SPATIAL-RESULTS.md` and
  `docs/S1C-SCOPE-AMENDMENT-S1B2-PAUSED.md`.
- Until reopened and accepted, C1/C2 use direct-affinity region formation and
  make no spatial-layout learned-region superiority claim.
  `holon.spatial.online` remains opt-in/unvalidated for superiority and S1b-2
  arms remain bench-only with no default/adoption change.

### 7.5 Budgets and measurement definitions (I4/R10)

All targets are frozen at contract freeze; measured standalone on a quiet host
in a fresh process after warmup, sorted percentile index
`floor(p*(n-1))`, reporting median/mean/p99; rerun standalone if host noise;
root-cause if exceeded. Exact C0 benchmark fixture data/seeds are frozen in
the C0 pre-registration amendment (row 21b), while the reference fixture
dimensions, operation composition, warmup/timed counts, and targets below are
frozen here.

- **Singleton generic update (C0) — exact timed composition:** one committed
  observation event batch on the reference fixture (`n_columns = 64`,
  `n_regions = 8`, `n_edges = 256`, `n_channels = 16`, `n_candidates = 8`,
  sparse feature width `<= 4096`) with **no structural/lifecycle transition**.
  The timed batch includes all of: input staging/validation; prediction and
  calibration update for all 16 channels (belief-node sufficient-stat and
  calibration-stat/regime update); C0 inert decision-head bookkeeping update
  for 8 candidates (visits/confidence/last-event; **no C1 proposal/value
  learning**); accepted generic A1 arbiter `select` over frozen fixture psi
  features; arbiter `observe` on **every timed event** as a worst-case upper
  bound (explicit benchmark-only call, not C1 segment evidence; normal
  option-boundary observation is less frequent); emission/commit bookkeeping.
  No checkpoint I/O and no lifecycle transition occur inside the timed
  singleton loop. Warmup 1000 iterations, timed 2000 iterations; target median
  `<= 0.1 ms`, p99 `<= 0.5 ms`. Exact fixture/formulas/operations are frozen
  in C0 pre-reg §5; C0 does not implement C1 decision learning/EFE/EVC.
- **Structural epoch commit (C0/C1) — exact timed composition:** one committed
  observation event batch on the reference fixture with up to 4 lifecycle
  transitions (death/birth/merge/split), state transfer for 8 regions and 16
  channels, slot allocation/retire/remap ledger write with output epoch update,
  placement/unique-cell commit, consumer remap-before-update, belief/decision
  updates for the fixture, and emission/commit; no checkpoint I/O. Warmup 200
  iterations, timed 1000 epoch commits; target median `<= 0.5 ms`, p99
  `<= 2.0 ms`. *C0 clarification:* templates T0-T3 are individually frozen in
  C0 pre-reg §5.3 (exact pre/post memberships, IDs, edges, slots, channels,
  counters, epochs, ledgers, each yielding 8 active regions; T0 pre has an
  extra empty dying region, T1 pre has 7 regions plus a qualifying ungrouped
  component, T2 pre has 9 regions merging a pair, T3 pre has 7 regions with a
  splittable region; pre/post channel-node counts are exact in §5.3, not a
  blanket "same counts" claim).
- **Scaling/complexity report:** measured curves for `n_regions in {8,64,256}`,
  `n_channels in {16,64}`, `n_candidates in {8,32}`; memory
  `O(columns + affinity_edges + regions*channels + decision_heads*options*
  features)` with no M^2 tables; caps retained
  (`column_affinity_degree_cap=16`, `lattice_source_degree_cap=8`, sparse
  active updates); checkpoint save+restore at the reference fixture (64
  columns, 8 regions, 16 channels, all RNG/schema/ledger/state) measured in
  bytes of canonical EDN and milliseconds, target median `<= 50 ms` and
  `<= 5 MB`; report bytes/ms and scaling curves (larger C1/C2 fixture
  sizes/budgets are frozen in the C1/C2 pre-registration amendments, rows
  23-24).
---

## 8. Open-decisions freeze map (I5/R9)

Every decision is listed with its resolution in Revision 4 and **exactly one**
freeze deadline: `Contract freeze` (frozen in this revision's re-review), or a
single named later pre-registration stage (`C0 pre-reg`, `C1 pre-reg`,
`C2 pre-reg`, `P-S1b2 pre-reg`) whose amendment must freeze it before that
stage's code/run. Under the 2026-12-19 scope-change amendment, `P-S1b2` is
paused and has no active stage deadline unless its reopening criteria are met. Rows are split where a form is contract-frozen and numeric
values belong to a later stage; no row mixes deadlines and no placeholder is
left without a named stage.

| # | Decision | Resolution in revision 4 | Freeze deadline |
|---|---|---|---|
| 1 | Epoch/commit cadence; observation vs structural/output epochs; consumer updates | §2.1: every adapter event record is one committed observation batch = one stream event; `stream_event_index` and `observation_epoch` are the same counter incremented once per committed batch; no structural-only transaction; consumers update every committed batch; remap-before-update atomic; structural/output epochs only on change | Contract freeze |
| 2 | Event-unit counting (global/region-local/empty records) | §2.1: global committed batch = event unit; empty-observation record still increments both aliases and contributes one event to patience/inactivity; region-local activity boolean; counters in committed events | Contract freeze |
| 3 | Simultaneous lifecycle precedence/conflicts/rollback | §2.1: death > birth > merge > split > placement; recompute after each sub-phase; defer conflicts; clone/full rollback; C0 tests | Contract freeze |
| 4 | Scope IDs vs column/region IDs mapping | §2.2: scope IDs distinct from `col:`/`region:`; versioned checkpointed mapping table; no scope-as-region construction | Contract freeze |
| 5 | Column birth/window/eviction/gap reset and column death | §2.3: pending buffer window `[t-19,t]`, 2 observations threshold, eviction `<t-19`, empty buffer deletes pending, gap >=20 resets, deterministic sorted allocation, column death patience 200 | Contract freeze |
| 5b | C0 column/atom fixture shapes and test parameterization | C0 pre-registration amendment freezes fixture atoms/column slices/tie scenarios/seeds | C0 pre-reg |
| 6 | Affinity update/EMA/caps/bounded pair generation/lazy decay/hysteresis scheduler | §2.3: `alpha_co=.05`, `alpha_decay=.001`, prune `.005`, degree cap 16, `affinity_touch_cap=64` priority (hints, active adjacent edges, deterministic ring pairs); analytic monotone-decay due-event heap for counters/active-state transitions before lifecycle detection; O((touched+due) log E)/event; decay/touch/cancel tests | Contract freeze |
| 7 | Edge/region hysteresis thresholds/patiences | §2.3/2.4: enter .30/exit .10 patience20; region birth size4/mean .30/patience50; split cut .15/patience100; merge link .35/patience100; death patience200 | Contract freeze |
| 8 | Region birth/split/merge/death algorithms and placement | §2.4: active-edge components/mean internal affinity; threshold-component split (all components size>=4, no upper cap); inter-mean merge deterministic order; placement norm .25/cos .50/medoid/patience20; hierarchy SCC rule | Contract freeze |
| 8b | C0 lifecycle/placement/topology fixture data and scenario details | C0 pre-registration amendment freezes graph/topology fixtures/seeds/boundary test scenarios | C0 pre-reg |
| 9 | Transfer rules, shared channels, decision-head transfer, merge formulas, collision-safe schema comparison | §2.5: exclusive channel move/copy; shared channel survivor keep + sibling fresh prior; head survivor keep/sibling fresh; additive sufficient stats + `n_eff`-weighted averages; SHA-256 digests + full canonical schema equality; archive/remap | Contract freeze |
| 10 | Sparse code-space schema/capacity/K>15 allocation/exhaustion/expansion/remap ledger/output epochs | §2.6: 4096x32-bit configurable sparse one-hot/block slots; meta+channel/block slots keyed; K outcomes map `block=floor(k/15)`, `bit=17+(k mod 15)`, ceil(K/15) slots, declared support bins for all channel types; deterministic allocation/no reuse/exhaustion error/versioned expansion; remap ledger/output epochs | Contract freeze |
| 11 | Calibration methods/targets/tolerances/min-samples/cold-start/fallback/metrics/fixture lower bounds | §3: frozen methods per signal (Beta-Binomial, 10-bin quantile Beta-smoothed reliability, rolling empirical Beta tail, Dirichlet+grid-temperature, posterior intervals/CUSUM), min samples 50/100/100, ECE<=.05, log-score skill CI>0, coverage ±.05, PIT-bin [.05,.15], FPR ±.02, fixture sample lower bounds, backoff/neutral fallback, actual C0 calibration tests | Contract freeze |
| 11b | C0 synthetic calibration generator seeds and statistical test code details | C0 pre-registration amendment freezes exact synthetic calibration generator seeds/streams/statistical test implementation beyond §3 lower bounds | C0 pre-reg |
| 12 | Positive self/agency criteria form/fixture/label policy/controls | §6: self discovered (no supplied token; labels evaluation-only/scores only), own-vs-other appearance-matched contingency fixture, withheld/swapped label and action/efference controls, reporting requirements | Contract freeze |
| 12b | Numeric self/agency gates | §6 lists proposed values (log-score effect/CI, AUC>=.9, ECE<=.05, recovery F1>=.9, swapped thresholds); exact gates are frozen in the C1 pre-registration amendment | C1 pre-reg |
| 13 | EFE forward-model interface/decomposition/fallback/P_g mapping | §5.2: Q(o, pi) + latent-state/posterior interface; risk=KL(Q, P_g), ambiguity=E_Q[H(P(o,s))], EFE=-E_Q[lnP_g]-I(s;o); direct+theta EFE=G_prag-I_epi with I_epi>=0 lowering EFE; direct-only KL+H labelled pragmatic-cost + Thompson; posterior-payoff fallback; P_g=softmax(beta_g*C_g), beta_g=1.0; tests assert EFE==G_prag-I_epi and informative preference | Contract freeze |
| 13b | Learned goal-precision features/learning parameters | C1 pre-registration amendment freezes feature schema/learning rates/priors for learned goal precision | C1 pre-reg |
| 14 | EVC identity/intensity/duration/switch/dwell/intensity map | §5.2: EVC=v_m - c_intensity*u_m - c_switch*1[m!=prev], c_intensity=.05; switch_threshold=.05/patience2/dwell_min1; precision_norm in [0,1], intensity=clip(.25+1.75*precision_norm,.25,2.0) with bound table | Contract freeze |
| 14b | EVC max dwell and learned switch/control cost calibration values | C1 pre-registration amendment freezes max_dwell (proposed 50) and learned cost values | C1 pre-reg |
| 15 | Trusted/default module definition/override/no-regression guard form/fallback diagnostics | §5.2: generic `:trusted-objective-module`, hierarchical prior, calibrated+EVC improvement+rolling guard override, fallback/override diagnostics | Contract freeze |
| 15b | Trusted guard numeric window/tolerance and override thresholds | C1 pre-registration amendment freezes guard window (proposed 100), tolerance (proposed .02 normalized value), calibrated override thresholds | C1 pre-reg |
| 16 | Proper-horizon arbiter credit equation/boundaries/baseline/normalization/update path | §5.2: segment t0 to switch/episode end T; `G_m=sum gamma^(t-t0) r_m(t)`; segment-scoped `Q_m^seg` baseline with truncated TD/zero terminal at T (no continuation leak); `e=G_m-V_m`; EWMA `sigma` rate .01 floor .1; `y=clip(e/max(floor,sigma),-5,5)`; `gamma=.95`; arbiter observe only `(m_ctrl, psi_at_t0, y)` at segment end; terminal flush; tests exact zero residual/seeded CI/truncation | Contract freeze |
| 17 | Top-down/bottom-up messages/timescales/bounds/no-oscillation criteria | §5.2: message schemas; level0 period 1, levels r>=1 `period_r=20*2^(r-1)`, EMA factor `1/period_r`, committed-boundary application; parameter bounds; exact constant-input monotonic/settling, step overshoot<=20%/5*period, no limit-cycle test criteria | Contract freeze |
| 18 | Safety/lethal floor generic form/non-trade tests | §5.2: generic safe-set/floor hard constraint, mask/reject unsafe when safe exists, minimum-risk fallback; non-linear non-trade tests | Contract freeze |
| 19 | BeliefSignal schema + single bridge cadence/loop integration/default-off | §5.3: schema v1, RegionBeliefBridge shared by unified+agent loops, committed-batch cadence, default-off bit-identical, bidirectional tests | Contract freeze |
| 19b | Exact bridge feature encodings/widths | C1 pre-registration amendment freezes sparse feature encoding/width specifics | C1 pre-reg |
| 20 | Belief-node channel types/priors/lazy attachment/transfer/ledger/scaling | §4: meta+zero/more nodes; lazy first-observation same-epoch attach; Gamma-Poisson Gamma(1,1), Beta-Binomial Beta(1,1), Dirichlet(1..K), binned categorical K<=64; SHA-256 schema/full transfer; O(1) update | Contract freeze |
| 20b | Gaussian continuous channel extension | C1 pre-registration amendment freezes Gaussian/Inverse-Gamma likelihood/prior/transfer if added | C1 pre-reg |
| 21 | Budget operation composition/reference fixture sizes/warmup/timed counts/percentile method/scaling/degree caps/memory/checkpoint targets | §7.5: exact singleton update composition (belief/calibration+decision+arbiter select/observe+emission, no lifecycle/checkpoint) at 64 cols/8 regions/256 edges/16 channels/8 candidates, warmup1000/timed2000, targets .1/.5 ms; epoch commit composition (4 transitions+transfer+remap+consumer+updates) warmup200/timed1000 targets .5/2 ms; scaling curves/caps/memory/checkpoint <=50ms/<=5MB; standalone quiet-host p99 floor method | Contract freeze |
| 21b | C0 benchmark fixture generator data/seeds | C0 pre-registration amendment freezes deterministic benchmark fixture data/seeds | C0 pre-reg |
| 22 | C0 scope/deliverables/prerequisite tests/default-off | §7.1: new opt-in default-off modules, contract/fixture/calibration/capacity/schema/identity/stationary-control tests, no default behavior change | Contract freeze |
| 23 | C1 suites/generators/seeds/gates/tolerances/budgets | C1 pre-registration amendment freezes exact C1 suites/generators/seeds/acceptance gates/tolerances/budgets before C1 code/run | C1 pre-reg |
| 24 | C2 integration candidates/gates/v5 operational gates/baselines | C2 pre-registration amendment freezes Doom learned-region adapter fixtures/gates/baselines/curves/calibration/latency before C2 code/run | C2 pre-reg |
| 25 | S1c spatial scope/direct-affinity path/P-S1b2 status | §1.3/§7.4 + scope-change amendment 2026-12-19 (holon-1l7.8): direct-affinity regions are the active C1/C2 path; S1c/C1/C2 not blocked on spatial-layout superiority; spatial.online opt-in/unvalidated; P-S1b2 paused with workload/reopening criteria; S1b-2 preflight FAIL15/15 recorded; no default/adoption change | Contract freeze (scope-change amendment 2026-12-19) |
| 25b | P-S1b2 redesign/validation values/change events/tests/gates | Paused: no S1b-2 redesign/tuning/full E6 run while paused; reopening requires new pre-registered amendment if direct sparse affinity scaling-limit or genuine-coordinate criterion is demonstrated | P-S1b2 pre-reg (paused until reopening) |
| 26 | Checkpoint contents/RNG/schema hashes/remap ledger/rollback/exact restore | §2.7: all RNG streams/initializers, SHA-256 schema hashes/full schemas, epochs/counters/mapping/slots/provenance/affinity/lattice/decision/consumer state, exact restore/versioned remap/errors, rollback tests | Contract freeze |

---

## 9. Review resolution summary (B1-B7, I1-I5)

- **B1 (§2.1/§2.7/§7):** observation-batch vs structural/output epochs and
  per-batch consumer updates; event-unit counting, precedence/rollback; C0
  tests (Revision 3 removes the structural-only exception and aliases the
  shared counter).
- **B2 (§2.6):** sparse one-hot/block slot code space, multi-block K>15
  outcome mapping, deterministic allocation/exhaustion/expansion/remap ledger,
  output epochs (Revision 3 fixes multi-block bit formula and declared
  support bins).
- **B3 (§2.3-§2.6):** concrete column birth/window, affinity EMA/caps/bounded
  pair updates, lifecycle algorithms, placement, SCC hierarchy, transfer/
  merge formulas, SHA-256+full schema equality, allocation/remap schema.
- **B4 (§3):** operational calibration methods/targets/cold-start/min-samples/
  caveats fixed (Revision 3 removes method alternatives and specifies trial
  units/targets/windows/fixture sample sizes).
- **B5 (§1.1/§6):** positive self/agency criteria, discovered self, evaluation-
  only labels, controls, fixture; Revision 3 clarifies C2 labels are scoring-
  only/never construction.
- **B6 (§5):** concrete EFE/EVC/trusted fallback/proper-horizon/messages/safety/
  BeliefSignal bridge forms; Revision 3 corrects EFE information-gain
  decomposition, EVC intensity reachable bounds, proper-horizon equation, and
  timescale indexing.
- **B7 (§1.3/§7):** C0 opt-in scope/prereqs, C1/C2 pre-reg requirements and
  tests, restored spatial claim with separate P-S1b2 prerequisite; revised by
  the 2026-12-19 scope-change amendment (holon-1l7.8) pausing P-S1b2 and
  making direct-affinity regions the active path without spatial-layout
  superiority gating.
- **I1 (§2.2):** scope<->column/region namespace separation/mapping table.
- **I2 (§2.7):** RNG/schema/remap checkpoints, exact restore/versioned remap,
  rollback tests.
- **I3 (§4):** lazy/explicit node attachment, v1 channel types/priors, Gaussian
  extension deferred to C1.
- **I4 (§7.5):** exact budget operation composition, fixture dimensions,
  measurement method, scaling/caps/memory/checkpoint targets.
- **I5 (§8):** single-deadline freeze map with every decision assigned.

---

## 10. Revision 3 (R1-R10) resolution summary

- **R1:** replaced the undefined split condition with the explicit rule
  'every component >=4 with no upper cap'; removed undefined/placeholder
  wording from contract text and freeze-map rows.
- **R2:** corrected EFE to `risk + ambiguity = KL(Q||P_g) +
  E_{Q(s)}[H(P(o|s))] = -E_Q[ln P_g] - I(s;o)` with explicit `I(s;o)`;
  direct `Q` + parameter posterior uses `G_prag - I_epi` (information gain lowers EFE); direct-only labels
  `KL+H` as pragmatic cost and uses explicit Thompson; updated §5.2, §5.4(6),
  freeze-map row 13 and tests.
- **R3:** defined `precision_norm in [0,1]` as `clamp(1-H(Q)/log K,0,1)` and
  explicit monotone linear `intensity = clip(0.25+1.75*precision_norm,0.25,
  2.0)` with reachable bounds and expected-value table; tests assert mapping/
  clamping.
- **R4:** removed structural-only batch exception; every committed adapter
  event record increments `stream_event_index` and `observation_epoch` once
  (same counter); empty-observation records count; updated C0 tests/freeze
  rows 1-2.
- **R5:** explicit multi-block outcome mapping `block=floor(k/15)`,
  `bit=17+(k mod 15)`, `ceil(K/15)` slots with replicated metadata; declared
  support bins for every channel type (count/binary/categorical/binned);
  SHA-256 schema digests plus full canonical schema equality before transfer/
  combine.
- **R6:** fixed calibration methods/parameters (Beta-Binomial likelihoods,
  10-bin quantile Beta-smoothed reliability, rolling empirical Beta tail
  window 500, Dirichlet + grid temperature 0.05 step over 0.5-2.0, posterior
  intervals/CUSUM), explicit trial units/missing/failure counting, count
  support bins, anomaly null/window/power and C0 sample sizes, cold-start/
  abstain rules; methods/targets contract-frozen, C0 generator/test details
  split to row 11b.
- **R7:** concrete proper-horizon evidence equation/interface/boundary observe
  path (segment G/V/e/EWMA/clip/observe `(m_ctrl, psi_at_t0, y)`, terminal
  flush); timescale indexing fixed (level0 period1; level r>=1
  `20*2^(r-1)`), bounds and monotonic/settling/overshoot/no-limit-cycle C1
  criteria; freeze rows updated.
- **R8:** bounded affinity pair generation (`affinity_touch_cap=64` priority
  hints/active adjacent/ring pairs; lazy decay), explicit column-birth
  pending-window eviction/gap reset; added C0/C1 tests for capacity
  exhaustion/versioned expansion/rollback, schema mismatch transfer/merge,
  identity persistence across layout churn, and stationary-input false-
  repartition/churn control.
- **R9:** C2 self-label wording corrected to evaluation-only scoring labels
  never construction tokens; freeze map split into single-deadline rows (no
  mixed deadlines), with row 12 form here/numeric gates C1, row 14 costs/max
  dwell C1, budgets row 21 contract-frozen + C0 fixture row 21b.
- **R10:** §7.5 exact timed singleton and structural-epoch operation
  compositions, reference fixture dimensions, warmup/timed counts, standalone
  quiet-host sorted-percentile method, scaling/caps/memory/checkpoint targets.


---

## 11. Revision 4 (final pre-freeze items 1-6) resolution summary

1. **EFE direct+parameter-posterior sign fixed:** §5.2 case (b) now uses
   `EFE_m(pi) = G_prag - I_epi` (equivalently `G_prag + epistemic_cost` with
   `epistemic_cost = -I_epi`); `I_epi >= 0` lowers EFE / raises preference for
   informative options. Updated §5.2, §5.4(6), freeze-map row 13, resolution
   summary, and tests requiring numeric `EFE == G_prag - I_epi`, `I_epi > 0`,
   and strictly lower EFE for informative options. Case (a)
   `risk+ambiguity=-E[ln P_g]-I(s;o)` retained unchanged.
2. **C0 PIT acceptance aligned:** §7.1 C0 acceptance now states the §3 frozen
   `PIT 10-bin mass each in [0.05,0.15]` criterion; stale `PIT p>0.01 or
   pre-registered tolerance` wording removed.
3. **Lazy decay/hysteresis deterministic scheduling:** §2.3 adds an analytic
   monotone-decay due-event scheduler (per-edge stored affinity/counters/
   last_event/version, deterministic min-heap keyed by due event/canonical
   pair/kind/version, due processing before touched-pair updates and lifecycle
   detection, stale-entry cancellation); §2.1 step 3 and §2.4 explicitly use
   the committed active graph/counters and effective affinity at event `t`;
   C0 tests cover decay-only `a_exit` eviction with exact 20-event counter,
   `a_enter` promote reset, touch rescheduling/stale cancel, and lifecycle
   graph correctness; complexity bounded `O((touched+due) log E)` per event.
4. **Proper-horizon baseline semantics fixed:** §5.2 defines `V_m` from a
   segment/option-scoped value head `Q_m^seg` predicting discounted module
   return only to segment end `T` with terminal zero at/after `T`, aligned
   truncated TD updates (`t<T` bootstraps within segment; `t=T` target is
   `r_m(T)`), separate proposal Q heads, zero expectation `E[G_m - V_m]=0` for
   a correct baseline, and tests for exact fixed-sequence zero residual/seeded
   CI and post-`T` truncation; freeze-map row 16 updated.
5. **Canonical anomaly score/direction fixed:** §3 item 3 defines
   `:anomaly-pvalue = p_tail` (smaller = more anomalous),
   `:anomaly-log-likelihood = ln p_tail`, and canonical
   `:anomaly-score = -ln p_tail >= 0` (larger = more anomalous); alarms at
   nominal alpha are exactly `p_tail <= alpha` iff
   `anomaly-score >= -ln(alpha)`; no `1-p` alternative emitted.
6. **JVM wording corrected:** §7.5 measurement method now says "fresh process
   after warmup" (Jolt on Chez Scheme, not a JVM).
7. **No placeholders/mixed deadlines:** freeze map retains one freeze deadline
   per row (37 rows: 24 Contract freeze, 13 named later pre-reg stages);
   undefined wording removed; parked S1b-2 and A1/v5 artifacts untouched at
   Revision 4 freeze (later scope-change amendment 2026-12-19 landed S1b-2 WIP
   as stopped preflight baseline `04333ce`; see §1.3/§7.4).

---

## 12. C0 pre-registration clarification errata (docs-only, Revision 2)

These clarifications resolve build review C1-C5 against frozen Revision 4
(`99afc52`) without changing contract decisions/gates/tolerances; exact
fixtures, generators, seeds, formulas, artifact schemas, and mappings are in
`docs/S1C-C0-PREREG.md` Revision 2.

- **E1 (§3 item1, predicted-feature):** raw-score mapping is 10 equal-width
  probability bins with hierarchical Beta(1,1) counts context-bin ->
  channel-bin -> global-bin (prequential, min50/backoff), neutral abstain
  below all minima, and required improvement over raw `p_raw`, context-only,
  and marginal baselines on ECE/Brier/log-score (bootstrap CI lower>0).
  Sample wording clarified >=10,000 available predictions per condition
  (per-bin counts reported). C0 generator has context-plus-phase true
  probability and sharpened/biased raw score so raw score is non-vacuously
  informative beyond context.
- **E2 (§3 item2, burst-miss):** equal-count quantile edges computed once
  from first `cal_window=500` raw scores and fixed per channel; per-bin
  Beta(1,1) counts use rolling previous-500 outcomes mapped to fixed edges
  (equal edge upper bin). Exact edges/design probe ECE `.01297-.01897 <= .05`
  frozen in C0 pre-reg §4, replacing infeasible rolling-edge recomputation.
- **E3 (§3 item3, anomaly):** min100 history with adaptive denominator
  `n_null=min(500,history_count)`; first100 events abstain, available null
  events99,900 per alpha; detection uses separate deterministic anomaly
  stream with fresh-null spacing so rolling window is not anomaly-saturated;
  canonical fields unchanged; exact sequence/design probe frozen in §4.
- **E4 (§3 item4, readout):** temperature grid extended to
  `{0.50,0.55,...,3.00}` including `2.5`; exact combination symmetric-prior
  Dirichlet posterior `q_i=(count_i+1)/(N+K)` log-linearly pooled with
  temperature-scaled raw posterior `p_T(i)=softmax(log r_i/T)`:
  `p_cal_i = q_i p_T(i)/sum_j q_j p_T(j)`; T fit previous-500 raw `p_T`
  log-loss block refit. Primary ECE flattened per-class ECE-10 (pooled
  trial-major across K classes); top-label ECE-10 also required `<=.05`.
  Credible sets top-mass order tie lowest class index with randomized
  boundary inclusion `lambda=clamp((c-cum_before)/p_k,0,1)` from named RNG;
  design probe coverage/ECE frozen in §4.
- **E5 (§3 item5, intervals/PIT):** PIT histogram fixed 10 equal-width
  probability bins `[0,.1),...,[.9,1]` mass in `[.05,.15]`; central discrete
  quantile rule restated; interval fixture uses Gamma-Poisson exposure `E=50`
  with Gamma(1,1) rate prior and exact negative-binomial predictive;
  declared count-support schema for `precision_norm` is `K=16` bins
  `{0},...,{14},{15,...}`; exact formula/prior value `.543794419327` in §4.
- **E6 (lifecycle/placement/death/transitive; C0 pre-reg §3):** column deaths
  ascending before region deaths ascending; region death does not auto-kill
  surviving columns; placement stores committed raw candidate cell separately
  from displaced assigned cell; invalid-placement/newly-born regions commit
  placement immediately, valid precreated regions require20 unchanged raw
  candidate batches; transitive merge pairs inherit maximum constituent
  persistence counter so chains resolve same deterministic batch; seed310b
  redesigned as column death modifying merge endpoint with still-valid inter,
  deferring merge to event2 with counter preserved99 and exact event1/event2
  state/ledger; seed311 split into centroid/dispersed/collision/invalid-
  target subcases with frozen cell IDs/initial targets; K=31 ranges corrected
  (block1 outcomes15..29, block2 outcome30 only).
- **E7 (§7.5, C0 benchmark):** C0 timed decision update explicit inert
  visit/confidence/last-event bookkeeping with unchanged option values; A1
  arbiter select/observe every event benchmark-only worst-case over frozen
  psi/reward formulas, not C1 proposal/EVC/segment logic. Seed601 formulas/
  initialization/psi/outcomes/stats/slots, T0-T3 pre/post states, scaling
  seeds800-805, checkpoint fixture, artifact schemas frozen in §5; T0-T3 each
  yields8 active regions with exact per-template counts/epochs/ledgers.
- **E8 (cross-domain clarity):** bnm/network/Doom fixtures use temporal group
  co-activity to determine exact partitions without optional hints; full
  hints group-local weight .5 never exceed co-activity evidence1; macro-
  region labels evaluation metadata only; variant partitions/IDs/state
  equivalences frozen §3.4; direct affinity parity uses explicit seed405
  fixed block graph exact engine/reference partition/ID parity tolerance0;
  repo E3 adapter counts/order frozen (681 tokens,1382 relation hints,42
  groups/hierarchy,1313 walk events exact fixture sources).
