# S1c contract draft: domain-generic regions, calibrated signals, Bayesian belief nodes, and motivated decision hierarchy

Status: **Revision 2 — docs-only design contract draft for review
(2026-12-18)**, revised to resolve review blockers B1-B7 and important items
I1-I5. **Not frozen, not implemented**; no code or runs accompany this
document. It is intended to be reviewed and folded into the S1c
pre-registration amendment before any S1c or S1b-2 code. Parked S1b-2 changes
and accepted A1/v5 artifacts are untouched. All concrete numbers below are
**proposed values for review**; the freeze map in §8 records which values must
be frozen in this contract at re-review and which are explicitly assigned to a
named later pre-registration stage (C0/C1/C2/P-S1b2). No placeholder is left
without a named freeze stage.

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

### 1.3 Relation to S1b-2 and spatial-layout claim (explicit scope)

S1b-2 remains parked. Its E6 preflight stop rule failed for 15/15 graph-family/
seed entries (frozen-layout end AUC was not >=0.08 below batch-end), so
enlarged change events still do not make the recovery criterion
discriminative. Consequences for S1c:

- The existing S1c pre-registration defines spatial regions from connectivity
  clusters on the **layout** (S1 spectral layout + online map), with the
  direct affinity-community reference as a parity/debug path.
- **C1 direct-affinity path is the debuggable parity/reference path for the
  generic decision/region contract; it is not a substitute for the S1c
  spatial-layout claim.** The spatial-layout region claim requires a
  redesigned and validated S1b-2 (or an explicit reviewed scope-change
  amendment).
- **S1b-2 redesign/validation is a separate named prerequisite stage
  (`P-S1b2`, §7.4), not folded into C0-C2 without review.** It must
  root-cause/redesign the frozen-deficit discrimination, pass its own
  pre-registered tests/gates, and be accepted before it can be a primary
  region-formation dependency or support spatial-region claims in C2.
- Region formation consumes either a validated layout/affinity path or direct
  affinity edges through the same generic region contract; both paths must
  pass the same C0 identity/lifecycle/transfer/code-space tests.
- No S1c or S1b-2 code starts until this contract is reviewed and frozen;
  no S1b-2 work resumes while parked.

---

## 2. Commit/epoch semantics and column/region lifecycle contract

### 2.1 Commit cadence, epochs, and atomic transactions (B1)

Three independent counters and one shared event counter:

- **Stream event / observation batch:** one adapter event record = one
  **stream event** = one **observation batch** (`stream_event_index` increments
  by 1 per committed batch; `observation_epoch` equals the committed batch
  count). A batch may contain observations for multiple entities/tokens,
  actions/efference, channel outcomes, and lifecycle-relevant activity; these
  are attributes of the same event record, not extra events. Region-local
  persistence/inactivity counters advance by one per committed observation
  event in which the relevant condition holds (global event units; region-local
  activity = whether any member column was active in that event). Batch size
  is exactly one event record; adapters group simultaneous observations in the
  record. (No hidden micro-batches.)
- **Region-map epoch:** monotonic integer incremented only when a structural
  transaction commits changes to columns/regions/membership/provenance/
  placement/regime-driven lifecycle/code-space ownership or remaps. Stable
  observation batches do **not** bump region-map epoch.
- **Output epoch:** monotonic integer incremented only when region-output
  code-space ownership, slot schema, or a code-space/consumer remap changes.
- **Consumer learning/update cadence (resolves B1 contradiction):**
  belief nodes, decision heads, policy/critic, and downstream regions update
  normally **every committed observation batch** using that batch's
  observations/rewards at the committed observation epoch. They are **not**
  frozen during stable periods. At a batch with a structural/output change,
  the transaction applies transfer/remap atomically **before** that batch's
  learning/decision update; consumers update once at the new committed epoch
  using remapped state. Never a partial transaction; no mid-batch reads.

**Atomic transaction ordering within one event batch (deterministic):**

1. Stage/validate input record (observations, actions/efference, outcomes);
   no committed mutation.
2. Predict/score observations and compute reward/outcome evidence using the
   pre-batch committed state (for calibration/credit).
3. Detect lifecycle candidates from persisted counters + staged observations.
   Multiple eligible lifecycle events in one batch are resolved in fixed
   precedence: **(1) death, (2) birth, (3) merge, (4) split, (5) placement/
   code-space/remap**. After each sub-phase, eligibility is recomputed on the
   updated graph; a later transition conflicting with or invalidated by an
   earlier committed transition is deferred to the next batch with its
   persistence counter preserved (or reset if its condition no longer holds).
   Tie/order rules: deterministic sorted IDs/evidence per §2.4-§2.5.
4. Apply structural/lifecycle/placement/code-space changes to a transaction
   clone; if any change, increment `region_map_epoch` once, increment
   `output_epoch` if code-space ownership/schema changed, write remap/transfer
   ledger entries.
5. Apply belief/decision/policy/critic/downstream updates from the staged
   observations/outcomes using the post-transaction remapped state; increment
   `observation_epoch`/`stream_event_index` once; emit committed record.
   If a structural-only batch has no observations/outcomes, `observation_epoch`
   is unchanged while structural/output epochs commit.
6. **Rollback/error semantics:** all phases operate on a clone/snapshot;
   validation failure, resource exhaustion, schema/epoch error, or any
   exception aborts the whole batch—no counters/epochs/state/ledger changes,
   deterministic error is recorded, prior committed state remains readable.
   No partial commits.

C0 must test: stable-period consumer updates continue every batch; structural
epochs bump only on changes; output epoch independent; event-unit counting
(global vs region-local); precedence/conflict cases (death+birth+merge+split
same batch, deferred retries); rollback leaves all epochs/counters/state
bit-identical.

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
  atoms). Column birth trigger **(proposed):** an unowned atom has
  `col_birth_min_obs = 2` observations within the trailing window
  `col_birth_window = 20` committed events (first observation buffered as
  pending; on the second within window, allocate `col:<id>` in deterministic
  sorted atom order at that batch's commit). Columns persist/learn across
  layout moves; inactive columns retire after `col_death_patience = 200`
  consecutive committed events with zero activity (archive/tombstone, same
  commit rules). C0 tests must cover birth threshold/window boundary/ties and
  deterministic IDs.
- **Affinity graph:** sparse undirected weighted graph over active columns,
  adjacency capped at `column_affinity_degree_cap = 16` (when adding an edge
  exceeds cap, evict the incident edge with smallest current affinity, tie
  lexicographically largest neighbor column ID, from both endpoints; eviction
  recorded). Edge state `a_ij in [0,1]`, stored sparse (no M^2 matrix).
- **Edge update (per committed observation event):**
  - For each pair of active columns connected by co-activity or an optional
    `:relations`/`:groups`/`:hierarchy`/`:affinity` observation in the event,
    evidence `e in [0,1]` (co-activity 1.0; relation 1.0; group 0.5;
    hierarchy 0.5; explicit affinity hint its normalized weight; if multiple
    sources, max of positive values). Update
    `a_ij <- (1 - alpha_co) * a_ij + alpha_co * e` with `alpha_co = 0.05`.
  - Existing edges with no evidence this event decay:
    `a_ij <- a_ij * (1 - alpha_decay)` with `alpha_decay = 0.001`.
  - New edges initialize `a_ij = alpha_co * e` (from 0); values clamped to
    `[0,1]`. Only edges with `a_ij >= 0.005` are retained (pruned below; cap
    eviction deterministic).
  - Edge active-state hysteresis: edge becomes **active** when raw `a_ij >=
    a_enter = 0.30`; becomes inactive when raw `a_ij <= a_exit = 0.10`;
    boundary transitions require the condition to hold for
    `membership_patience = 20` consecutive committed events (promote/evict
    counters respectively; failing condition resets that counter). Edges in
    `(a_exit, a_enter)` retain previous active state.
- Optional hints enter only as generic evidence; no domain ontologies or
  construction rules; mixed-input runs omit them.

### 2.4 Deterministic lifecycle mechanics (B3c-f, B3g)

All persistence counters count consecutive committed observation events (global
event units) where the condition holds; a failed condition resets the relevant
counter. Ties use lowest sorted IDs / lexicographic canonical sets.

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
  children. If there are `k >= 2` components each with `size >=
  min_region_cols = 4` (and no component exceeds etc), the same sorted partition
  must persist for `split_patience = 100` consecutive events. At commit:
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

Each region/module carries two schema hashes (FNV-1a 32-bit over canonical EDN
of sorted schema fields, checkpointed):

- `lattice_schema_hash` = channel IDs/types/prior params/K/bins/source schema
  version+feature encoding.
- `decision_schema_hash` = option/action/proposal schema/feature width/channel
  bindings/decision model type/version.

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

- **Capacity (proposed v1, configurable at map creation):**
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
    0.7-0.9, >=0.9]` (one bit set; bin thresholds are proposed calibration
    bins).
  - bits 5-8: calibrated surprise/anomaly severity bin one-hot over 4 bins
    `[low, normal, elevated, tail]` indexed by calibrated tail probability/
    anomaly quantile thresholds `(0.5, 0.2, 0.05)` (one bit set).
  - bits 9-12: regime flag one-hot over 4 states `[stable, rising, falling,
    shock]` (one bit set; uncertain maps to stable with confidence bin low or
    explicit `unknown` represented by zero bits? To keep exact one-hot
    requirement, states are 4 exactly, with `stable` for unknown/low-evidence
    and confidence bin reflecting low confidence).
  - bits 13-16: for `:meta` slots provenance category one-hot over
    `[raw-input, lower-region, recurrent/feedback, mixed/unknown]`; for channel
    slots channel-family one-hot over `[count, binary, categorical,
    continuous/binned]`.
  - bits 17-31: outcome/posterior support block: 15 bits per block; for
    categorical/binned channels with `K` outcomes, bit `17+(k mod 15)` is set
    for each outcome category `k` whose calibrated posterior mass exceeds
    posterior support hysteresis `code_mass_enter = 0.15` (becomes unset after
    falling below `code_mass_exit = 0.05` for a committed batch); for binary/
    count channels appropriate binned support uses this block too; channels
    with `K > 15` allocate multiple contiguous channel slots
    `block-index = 0,1,...` (up to `ceil(K/15)`), each carrying the same
    metadata blocks and 15 outcome-support bits. Empty support emits only
    metadata bits.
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

## 3. Calibrated column/region signal contract (operational, B4)

Raw neural activity is never a likelihood. Each signal is a typed generic
`CalibratedSignal` record; calibration is an operational requirement, tested
on known-truth synthetic distributions in C0/C1.

- **Common fields:** `:id`, `:source-kind (:column|:region|:lattice)`,
  `:source-id`, `:channel-id`, `:epoch`, `:event-index`, `:kind`, `:value`,
  `:distribution {:type :params :support}`, `:mean`, `:variance`, `:precision`,
  `:calibrated?`, `:n-samples`, `:calibration-method`, `:calibration-metrics`,
  `:regime {:flag :probability}`, `:provenance`.
- **Signal-specific operational definitions (proposed methods/targets):**
  1. **Predicted-cell/feature likelihood:** per predicted feature/column
     Bernoulli/Beta-Binomial probability with Laplace/Beta prior
     (`alpha0=beta0=1`); calibration target = reliability/ECE over 10 equal-mass
     bins and log-score improvement over marginal base rate; C0 known-truth
     Bernoulli/beta-binomial streams with empirical ECE `<= 0.05` and positive
     log-score skill, 95% bootstrap CI (10k seed 20261217) on log-score skill
     excluding 0.
  2. **Burst/prediction error -> calibrated probability/log-score:** raw
     burst/error maps through online binned reliability/isotonic/Platt
     calibration over `cal_window = 500` committed events (bin counts clipped/
     smoothed with Beta prior); emits calibrated probability/log-score and
     ECE/Brier; cold-start until `cal_min_samples = 50` per bin/channel emits
     `calibrated? false`/`precision 0` (raw activity is never used as
     likelihood).
  3. **Anomaly -> calibrated log-likelihood/p-value/tail calibration:**
     one-sided calibrated tail probability from residuals/score using
     empirical/Beta/split-conformal quantile calibration;
     `cal_tail_samples = 100` minimum; target empirical FPR at nominal
     `alpha in {0.01,0.05,0.10}` within `±0.02` absolute (with binomial CI);
     calibration checked by known-truth null/anomaly streams; unresolved tail
     marks `calibrated? false` (neutral low confidence, precision 0).
  4. **Readout posterior/confidence:** categorical/Dirichlet posterior with
     online/held-out temperature or Dirichlet calibration (schema versioned);
     target ECE `<= 0.05` over 10 equal-mass bins, log-score > marginal prior
     baseline, and credible-set coverage within `±0.05` of nominal for
     50/80/90/95%; minimum `cal_readout_samples = 100` per channel/context
     bucket (backoff hierarchy: per-context -> per-channel -> global; below
     minimum -> uniform/prior smoothed with `calibrated? false`, confidence 0).
  5. **Uncertainty/precision/regime:** predictive interval coverage/PIT
     calibration (nominal coverage tolerance ±0.05, PIT histogram uniformity
     test e.g. KS p>0.01 or binned chi-square with pre-registered tolerance);
     regime flag reports detection delay/false-alarm rate on known change
     points; cold-start uses conservative prior variance and `stable`/unknown
     regime with low confidence, precision 0 until `cal_min_samples`.
- **Accumulation/fallback:** calibration statistics accrue per
  `(region/channel/context bucket)` with hierarchical backoff; at committed
  batch cadence; uncalibrated/abstaining signals are replaced in decision
  inputs by neutral prior/zero precision and explicit `calibrated? false`
  flags—they never block decisions (trusted/default module fallback §5).
  Calibration metrics/reliability/coverage/ledger scored by existing
  `holon.lattice.calibrate`/ledger infrastructure; C0/C1 must test actual
  calibration (not only schema/type checks) using known-truth synthetic
  generators and report ECE/log-score/Brier/coverage/PIT/FPR with CIs and
  minimum-sample/cold-start behavior. Exact tolerance values above are
  proposed and to be frozen at contract re-review/C0 pre-reg.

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
    (`K<=64` proposed) with Dirichlet-Multinomial over bins (bins/edges in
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
  `C_g(o) = -drive_g(o)` (goals.clj semantics). Proposed preference mapping to
  finite outcome bins `O`: `P_g(o) = softmax(beta_g * C_g(o))` over declared
  outcome support/bins, default `beta_g = 1.0`, with learned contextual goal
  precision/preference weights (hierarchical prior/context sparse features;
  exact feature/learning parameters frozen in C1 pre-reg, form frozen here).
- **Forward models / EFE:** decision heads expose calibrated action-conditioned
  outcome predictive distributions `Q_m(o | pi)` over the same generic outcome
  bins (from calibrated action-conditioned Beta/Gamma/Dirichlet/binned outcome
  models or region belief nodes; interface `:predictive` maps outcome bin ->
  probability). Proposed v1 EFE:
  `EFE_m(pi) = D_KL(Q_m(o|pi) || P_g(o)) + H(Q_m(o|pi))`
  (risk + expected ambiguity; equivalent to expected free energy risk +
  ambiguity when conditional outcome model is direct). **Fallback:** if
  `Q_m(o|pi)` is uncalibrated/insufficient samples or a goal has no declared
  outcome distribution, use posterior expected payoff/utility from normalized
  Q-values (posterior-payoff fallback) with `method=:posterior-payoff` and
  report fallback; never NaN/undefined. Exploration/option selection uses
  posterior uncertainty/EFE info gain (no arbitrary novelty-reward module).
- **EVC identity/intensity/duration/switch:** proposed per-decision normalized
  values `v_m(x) = w_hat * Q_m(x)` (normalized to [-1,1] via running EMA scale
  if needed). For candidate controller/option `m` vs previous `m_prev`:
  `EVC_m = v_m(x) - c_intensity * u_m - c_switch * 1[m != m_prev]` where
  `u_m` is normalized control intensity/attention demand in [0,1].
  Identity selection: lazy/hysteretic commit — switch to best `m*` only if
  `EVC_{m*} - EVC_{m_prev} > switch_threshold = 0.05` persisted for
  `switch_patience = 2` decisions (dwell/commit hysteresis); otherwise keep
  `m_prev` (dwell minimum `dwell_min = 1` decision; `c_intensity = 0.05`
  proposed; exact learned costs calibrated in C1 pre-reg). Intensity:
  `intensity = clip(precision_norm / (1 + precision_norm), 0.25, 2.0)` scaling
  attention/policy precision/control budget; duration = committed until
  switch evidence or `max_dwell` (proposed 50 decisions in C1 pre-reg);
  switching/control costs damp oscillations and are reported.
- **Trusted/default objective module and no-regression guard:** deployment
  configuration declares a generic trusted objective/outcome channel/module ID
  (`:trusted-objective-module`, no hard-coded domain) with a hierarchical prior
  favoring it; it is always active and serves as fallback. Auxiliary/region
  modules may override only when: (a) calibrated (`calibrated? true`, minimum
  samples), (b) expected improvement over trusted baseline exceeds EVC switch/
  control cost with calibrated uncertainty, and (c) a no-regression guard
  shows no performance degradation over the rolling evaluation window
  (proposed window 100 decisions, tolerance 0.02 normalized value; frozen in
  C1 pre-reg). On guard failure/calibration loss, fall back to trusted module;
  override/fallback rates and diagnostics reported. Objective alignment:
  module rewards are not assumed additive; each head declares channel
  relationship; combination requires either an additivity test or calibrated
  normalized precision weights (per-channel A5-style normalization + prior
  shrinkage); tests verify additivity or weight calibration.
- **Proper-horizon arbiter credit:** arbiter evidence for candidate modules is
  computed over an option/episode decision horizon `H` (proposed option
  boundary = dwell/controller segment; episode boundary for terminal tasks) as
  a normalized module advantage/TD error or return residual (discount
  `gamma=0.95` proposed) or calibrated predictive log-score residual — never
  myopic immediate step reward alone. Evidence is standardized per channel
  (running mean/std/EMA scale), exposed with reliability/uncertainty; exact
  `H`, normalization/update rates and formal evidence definition frozen in
  C1 pre-registration amendment (form frozen here).
- **Top-down / bottom-up messages and timescales:** generic message records:
  top-down `{:epoch :source-level :target-level/regions :goal-prior P_g
  :precision pi_g :timescale}`; bottom-up `{:epoch :source-region/channel
  :evidence log-score/residual :prediction-error :uncertainty :calibration}`.
  Higher levels update on slower timescales: proposed level-r update period/
  EMA horizon `period_r = base_period * 2^r` with `base_period = 20` committed
  events (level 0 every event for lower-level belief updates; region-level
  aggregation level r uses EMA factor `1/period_r`), parameters clipped to
  bounded ranges; top-down messages apply only at committed batch boundaries
  (or slower boundary) and never mid-transaction. C1 tests require bounded/
  monotonic no-oscillation behavior and hierarchical benefit vs flat control.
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

`BeliefSignal` schema (proposed frozen base):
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

---

## 6. Positive self/agency learning criteria (B5)

- **No supplied self token required:** the self entity/column/region is
  discovered from action/efference-conditioned prediction/controllability and
  provenance. Adapters supply action and efference channels plus generic
  entity observations; optional ground-truth self labels are **evaluation-only
  metadata** (never construction features) and may be withheld entirely.
- **Positive C1/C2 criteria (proposed, frozen at contract review or C1
  pre-reg):**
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
     linkage; C2 Doom additionally uses evaluation-only self label as an entity
     (no privileged player ontology) with withheld/swapped-label controls.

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
  errors; belief-node channel types/prior params/lazy attach; calibrated signal
  operational tests on known-truth synthetic distributions (ECE/log-score/
  Brier/coverage/PIT/anomaly FPR/cold-start fallback); generic input contract
  adapters/fixtures (Doom reference-only, bnm-like, network-like, repo E3) and
  mixed-input/withheld channel/modality/self-label/swapped-label controls;
  direct affinity-community parity; default-off bit-identical; engine token
  scan clean; latency/memory/checkpoint measurements.
- **C0 acceptance (proposed, freeze with C0 pre-reg):** all invariants/
  contract tests pass; zero ID/slot reuse over stress; exact checkpoint and
  deterministic stream reproduction; calibration tests meet §3 tolerances
  (ECE <=0.05, log-score skill CI lo >0, coverage ±0.05, anomaly FPR ±0.02,
  PIT p>0.01 or pre-registered tolerance) with cold-start fallback verified;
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
  EFE/EVC switching/hysteresis/dwell; hierarchy/timescale slower-update/
  no-oscillation and hierarchical benefit vs flat control; positive
  self/agency criteria (§6) with withheld/swapped labels and own-vs-other
  contingency fixture; mixed-input/anchor and controlled-assignment
  selectivity; abstract/concrete probe controls; direct affinity-community
  reference parity tolerance; cross-domain fixtures (bnm-like, network-like,
  repo E3) forming domain-appropriate regions from input structure alone;
  latency/memory/determinism/checkpoint tests.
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

### 7.4 P-S1b2: spatial-layout redesign prerequisite (separate pre-reg stage)

- Given the parked S1b-2 E6 preflight failure (frozen-layout deficits all
  <0.08), the spatial-layout region claim depends on a separate named stage
  `P-S1b2`: root-cause/redesign the frozen-deficit discrimination, pre-register
  new change-event/harness tests and values, pass its own stop-rule/criteria,
  and be reviewed/accepted. It is not folded into C0-C2 and no S1b-2 work
  resumes while parked. Until P-S1b2 is accepted (or an explicit reviewed
  scope-change amendment accepts alternative spatial geometry validation), C1
  direct-affinity-community is the parity/debug path only and C2 cannot claim
  spatial-layout learned-region superiority.

### 7.5 Budgets and measurement definitions (I4)

All targets are proposed, measured standalone on a quiet host in a fresh
process after warmup, sorted percentile index `floor(p*(n-1))`, reporting
median/mean/p99; rerun standalone if host noise; root-cause if exceeded.

- **Singleton generic update (C0):** one committed observation batch with
  `n_columns <= 64`, `n_regions <= 8`, `n_edges <= 256`, `n_channels <= 16`,
  `n_candidates <= 8`, sparse feature width `<= 4096`; warmup 1000, timed 2000
  updates; target median `<= 0.1 ms`, p99 `<= 0.5 ms`.
- **Structural epoch commit (C0/C1):** one batch with up to 4 lifecycle
  transitions (birth/split/merge/death), `8` regions, `16` channels, edge cap
  as above; warmup 200, timed 1000 epoch commits; target median `<= 0.5 ms`,
  p99 `<= 2.0 ms`.
- **Scaling/complexity:** report measured curves for `n_regions in {8,64,256}`,
  channels `{16,64}`, candidates `{8,32}`; memory `O(columns + affinity_edges +
  regions*channels + decision_heads*options*features)` with no M^2 tables;
  existing caps retained (`column_affinity_degree_cap=16`,
  `lattice_source_degree_cap=8`, sparse active updates); checkpoint
  save+restore at reference fixture (64 columns, 8 regions, 16 channels) target
  median `<= 50 ms`, size `<= 5 MB` proposed; report bytes/ms and scaling
  (exact C1/C2 fixture sizes/budgets frozen in their pre-regs).

---

## 8. Open-decisions freeze map (I5)

Every decision raised in the first draft is listed with its resolution in
this revision and the named deadline by which it must be frozen. "Contract
freeze" means this revision's re-review; "C0 pre-reg" / "C1 pre-reg" / "C2
pre-reg" / "P-S1b2 pre-reg" require a named pre-registration amendment before
that stage's code/run. No undated/ambiguous placeholders remain.

| # | Decision | Proposed resolution in revision 2 | Freeze deadline |
|---|---|---|---|
| 1 | Epoch/commit cadence; observation vs structural/output epochs; update cadence | §2.1: one event record = one observation batch; consumers update every committed batch; structural/output epochs only on change; remap-before-update atomic | Contract freeze |
| 2 | Event unit counting (global/region-local) | §2.1: global committed event count = batch; region-local activity boolean; counters in committed events | Contract freeze |
| 3 | Simultaneous lifecycle precedence/conflicts/rollback | §2.1: death > birth > merge > split > placement; recompute after subphase; defer conflicts; full rollback | Contract freeze |
| 4 | Scope IDs vs column/region IDs mapping | §2.2: `scope/f|/c` distinct from `col:`/`region:`; versioned mapping table; checkpointed | Contract freeze |
| 5 | Column birth rule / window | §2.3: `col_birth_min_obs=2` within `col_birth_window=20`; deterministic sorted atoms; column death 200 | Contract freeze (C0 fixture details C0 pre-reg) |
| 6 | Affinity update/EMA/normalization/caps | §2.3: alpha_co .05, alpha_decay .001, prune .005, cap 16; relation/group/hierarchy weights | Contract freeze |
| 7 | Edge/region hysteresis thresholds/patiences | §2.3/2.4: enter .30/exit .10 patience20; birth size4/mean .30/patience50; split cut .15/patience100; merge link .35/patience100; death patience200 | Contract freeze |
| 8 | Region birth component/density formula; split/merge algorithms; tie-break; placement | §2.4: active-edge components/mean internal affinity; threshold-component split; inter-mean merge; deterministic order/tie; centroid norm .25/cos .50/dispersed medoid/placement patience20 | Contract freeze (C0 algorithm fixtures C0 pre-reg) |
| 9 | Transfer rules split/merge/death; shared channels; decision-head state; merge formula; schema hashes | §2.5: exclusive channel move/copy, shared channel survivor keep + sibling fresh; head survivor keep/sibling fresh; merge additive stats/n_eff-weighted averages; schema hashes; archive/remap | Contract freeze |
| 10 | Sparse region-output code schema/capacity/exhaustion/expansion/output epoch | §2.6: 4096 slots x 32-bit sparse one-hot blocks (metadata/channel slots, 15-bin blocks, multi-block K>15), no reuse, deterministic lowest-free allocation, exhaustion error/versioned expansion/remap ledger, output epoch on ownership/schema/remap | Contract freeze |
| 11 | Calibration methods/targets/tolerances/cold-start/min-samples/metrics/fallbacks | §3: operational per-signal methods, min samples 50/100/100, ECE<=.05, log-score skill CI>0, coverage ±.05, FPR ±.02, PIT tolerance, backoff/neutral fallback, known-truth tests | Contract freeze (synthetic generator/statistical test details C0 pre-reg) |
| 12 | Positive self/agency criteria/fixtures/label policy | §6: action-conditioned log-score improvement CI lo>0, agency AUC>=.9/ECE<=.05, recovery F1>=.9, swapped controls, own-vs-other appearance-matched fixture, labels evaluation-only; exact numbers/effect sizes C1 pre-reg | Form/pre-registered criteria here; exact numeric gates C1 pre-reg |
| 13 | EFE forward model/interface/fallback; P_g mapping from C_g=-drive_g | §5.2: Q(o|pi) calibrated action-conditioned predictive; P_g=softmax(beta_g*C_g), beta_g=1.0 proposed; EFE=KL(Q||P_g)+H(Q); fallback posterior-payoff if uncalibrated/no support; feature/training details C1 pre-reg | Form frozen contract; exact beta/learning params C1 pre-reg |
| 14 | EVC identity/intensity/duration/switch/dwell/hysteresis formulas | §5.2: EVC=v_m - c_intensity*u_m - c_switch*1[m!=prev]; switch threshold .05/patience2/dwell min1; intensity clip(precision/(1+precision),.25,2.); costs/max dwell calibrated C1 pre-reg | Form and default proposed values contract; learned costs/max-dwell C1 pre-reg |
| 15 | Trusted/default module definition/override threshold/no-regression guard/fallback diagnostics | §5.2: generic trusted objective module id config; hierarchical prior; override requires calibrated + EVC improvement + rolling no-regression (window100/tol.02 proposed); fallback rates reported; exact tuning C1 pre-reg | Form contract; numeric guard/window C1 pre-reg |
| 16 | Proper-horizon arbiter credit definition/horizon/normalization | §5.2: option/episode-horizon advantage/TD/return residual or calibrated predictive residual; gamma .95 proposed; per-channel standardization; no myopic y alone; exact H/update rates C1 pre-reg | Form contract; exact H/rates C1 pre-reg |
| 17 | Top-down/bottom-up messages/timescales/bounds/no-oscillation | §5.2: schemas, slowly updating higher levels `period_r=20*2^r`, bounded params, commit cadence; tests in C1/C2 | Form contract; exact bounds/damping C1 pre-reg |
| 18 | Safety/lethal floor generic form/non-trade tests | §5.2: generic safe-set/floor hard constraint, mask/reject unsafe when safe exists, minimum-risk fallback; nonlinear non-trade tests | Contract freeze |
| 19 | BeliefSignal schema + bridge cadence/loop integration/default-off | §5.3: schema v1, single RegionBeliefBridge shared by unified+agent loops, event/epoch cadence, default-off bit-identical, bidirectional tests | Contract freeze (exact feature encoding/widths C1 pre-reg) |
| 20 | Belief-node channel types/priors/lazy attachment/transfer/ledger/scaling | §4: meta+zero-or-more channel nodes; lazy first-observation same epoch; Gamma(1,1), Beta(1,1), Dirichlet(1..K), binned categorical; Gaussian deferred C1 pre-reg; schema hash/transfer; O(1) update | Frozen channel set/priors contract; Gaussian extension C1 pre-reg |
| 21 | Budgets/measurement definitions/scaling/checkpoint size | §7.5: exact singleton/epoch batch sizes, warmup/timed counts, percentile method, scaling/degree caps/memory/checkpoint targets | Proposed targets contract/C0 pre-reg freeze (larger C1/C2 fixtures in C1/C2 pre-reg) |
| 22 | C0 scope/deliverables | §7.1: opt-in modules default-off, new opt-in code, contract/fixture/calibration tests, prerequisite contract-freeze decisions | Contract freeze; C0 fixture/budget params C0 pre-reg |
| 23 | C1 suites/generators/seeds/gates/tolerances/budgets | §7.2: required dimensions and proposed gates listed; exact pre-registration amendment required before code/run | C1 pre-reg |
| 24 | C2 integration candidates/gates/v5 operational gates | §7.3: own frozen amendment; generic Doom adapter fixtures/self controls; v5 lesson gate list; baselines/curves/latency | C2 pre-reg |
| 25 | S1b-2/spatial layout path scope / direct-affinity parity | §1.3/§7.4: C1 direct affinity parity/debug path only; spatial claim requires separate P-S1b2 redesign/validation or reviewed scope amendment; no S1b-2 code while parked | Contract freeze; P-S1b2 own pre-reg |
| 26 | Checkpoint contents/RNG/instantiations/rollback | §2.7: all RNG streams/initializers, schema versions/hashes, remap ledger, epochs/counters, exact restore/versioned remap/errors, rollback atomicity | Contract freeze |

---

## 9. Review resolution summary (B1-B7, I1-I5)

- **B1 (§2.1/§2.7/§7):** added explicit observation-batch vs structural
  region-map epoch vs output epoch semantics; consumers update every committed
  observation batch (remap first if structural change), never frozen in stable
  periods; exact event unit/global vs region-local counters; deterministic
  lifecycle precedence and rollback; C0 tests added.
- **B2 (§2.6):** replaced fixed-field integer encoding with sparse one-hot/
  block slot schema (4096 x 32-bit slots = 131072-bit code space; meta/
  channel slots keyed by region/channel/block, 15-bit outcome-support blocks
  with multi-block K>15, one-hot confidence/anomaly/regime/provenance or
  channel-family blocks); deterministic allocation/exhaustion/versioned
  expansion and remap ledger; output epoch semantics; tests.
- **B3 (§2.3-§2.6):** defined column birth/window, affinity EMA/caps, region
  component/mean affinity/patience, threshold-component split + inter-mean
  merge algorithms/ties/precedence, death activity, placement dispersed
  thresholds/hysteresis/cadence, SCC-condensation hierarchy rule, split/merge
  transfer formulas + schema hashes, deterministic slot allocation/remap
  schema.
- **B4 (§3):** operational calibration methods/targets for each signal
  (known-truth C0 tests, cold-start/min-sample/backoff/neutral fallback,
  ECE/log-score/coverage/PIT/FPR tolerances, ledger reuse; actual calibration
  tested, not only schema).
- **B5 (§1.1/§6):** added positive self/agency criteria: no supplied self token
  required, action-conditioned prediction improvement CI, calibrated agency
  separation/AUC/ECE, self-entity/region/provenance recovery under withheld
  labels, swapped-agency inversion, appearance-matched contingency fixture,
  failure-mode reporting and C1/C2 evaluation.
- **B6 (§5):** concrete EFE forward-model interface/fallback and P_g mapping;
  EVC identity/intensity/duration/switch/dwell formula; trusted/default module
  + override/no-regression guard; proper-horizon evidence form; top-down/
  bottom-up messages/timescales/bounds; safety-floor non-linear constraint;
  BeliefSignal schema + single bridge cadence/default-off; contract vs C1
  pre-reg freeze marked in §8.
- **B7 (§1.3/§7):** clarified C0 is new opt-in default-off code with frozen
  prerequisites/deliverables; requires C1 pre-reg amendment before code/run and
  lists all missing C1 tests/acceptance; requires C2 own amendment with v5
  operational gates; restores S1c spatial-layout claim (direct-affinity is
  parity/debug path; separate P-S1b2 redesign/validation prerequisite).
- **I1 (§2.2):** explicit scope<->column/region namespace separation and
  checkpointed versioned mapping table.
- **I2 (§2.7):** all RNG streams/initializers/schema hashes/remap ledger in
  checkpoints, exact restore/versioned remap, rollback/error tests.
- **I3 (§4):** exact lazy/explicit node attachment, v1 likelihood/prior list,
  Gaussian extension deferred to named C1 pre-reg, schema/transfer/ledger/
  scaling rules.
- **I4 (§7.5):** concrete operations/batch sizes/warmup/timed counts/percentile
  method/scaling curves/degree caps/memory/checkpoint targets; standalone
  quiet-host measurement.
- **I5 (§8):** full freeze map with resolution and named freeze deadline for
  every decision; no undefined placeholders.
