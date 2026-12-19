# S1c contract draft: domain-generic regions, calibrated signals, Bayesian belief nodes, and motivated decision hierarchy

Status: **docs-only design contract draft for review (2026-12-18)**. Not frozen,
not implemented, no code or runs accompany this document. It is intended to be
reviewed and folded into the S1c pre-registration amendment before any S1c or
S1b-2 code. Parked S1b-2 changes and accepted A1/v5 artifacts are untouched.
All concrete numbers below are **proposed values for review**, not frozen
thresholds; the review should either accept, adjust, or explicitly defer each
one before implementation.

Inputs used: the standing architecture direction and cautions in
`~/.cache/holon-research/priority-arbitration-research.md` sections 8-10, the
A1 accepted arbiter contract (`docs/ARBITER-DESIGN.md`), and the accepted v5
negative (Doom effectiveness round v5) for design requirements.

---

## 1. Standing constraints and generic input contract

Holon remains domain-generic. Spatial/temporal regions, belief nodes, and
decision heads must emerge from the structure of the inputs; domain
ontologies, hand-assigned regions, and privileged self/player concepts are not
construction rules. Doom is a physics simulation whose map/enemies/items are
spatial inputs and movement/shooting events are temporal inputs; the player is
just one entity/input on the map and must not receive architectural privilege.
The same engine machinery must form domain-appropriate regions for a map
physics world, a world-map/event dataset (bnm-like: cities/countries/regions
as spatial dimensions, prices/supply-chain/markets as event channels), and
network traffic (hosts/topology/flows/events with anomalies).

### 1.1 Generic input contract (adapter boundary)

Adapters only translate raw data into this contract; the engine consumes the
generic forms and contains no domain tokens:

- **Entities/tokens and attributes:** stable generic IDs, optional sparse/
  symbolic codes, numeric/categorical attributes, optional coordinates and
  relation edges. No required entity type/ontology.
- **Event timeline:** ordered events/steps with generic timestamps/ordering
  and event attributes/channels; temporal structure is event ordering,
  sequences, and timescales (TM/scopes/lattice dynamics), not frame ticks.
- **Channels/outcomes:** per-entity/per-channel numeric or categorical
  outcomes with optional confidence/availability; channels are generic names/
  IDs, not hard-coded semantics.
- **Optional hints:** `:coordinates`, `:relations`, `:groups`, `:hierarchy`,
  and `:affinity`/neighbor hints are optional data/scaffolding only, never
  construction rules. Mixed-input runs withhold channel identities, modality
  anchors, and self/player labels.
- **Action/efference/internal channels:** generic action identifiers,
  efference copies, and internal/context channels are first-class inputs.
  Agency/controllability is learned from action-conditioned prediction
  (prediction error/likelihood improvement when conditioning on actions or
  efference), not assumed from a privileged player/self flag.
- **Self/player controls:** withheld-self-label runs (no self identifier),
  swapped-self-label controls, and generic-entity runs must be evaluable;
  architecture cannot depend on a player bit.
- **Goals/preferences:** supplied as deployment objectives (needs/preferences,
  reward/outcome channels), not as region-construction rules.
- **Spatial vs temporal:** "spatial" = learned relational/coordinate geometry
  (physical map, geographic nesting, graph communities, network topology are
  all instances; spectral layout + S1c connectivity/affinity clusters);
  "temporal" = event ordering/sequences/timescales (TM/scopes/lattice
  dynamics, not frame ticks). Spatial and temporal evidence are joined via
  provenance links (which entity/event/channel contributed to which
  column/region/belief), not fused by domain-specific rules.

### 1.2 Cross-domain fixtures and reference parity

Required fixtures for the S1c test bed (generic contract inputs; names are
evaluation references only, not engine tokens):

1. **Doom physics map/events** (reference names only): map entities/items as
   spatial inputs, movement/hit/pickup/death/game events as temporal inputs,
   self as one entity with generic action/efference channels; no hand-assigned
   regions/ontologies.
2. **bnm-like world-map/event table:** cities/countries/regions as spatial
   entities/coordinates/hierarchy hints (optional/withheld controls), stock
   prices/supply-chain/market events as temporal channels/outcomes.
3. **Network-like traffic generator:** hosts/protocols/flows/events with
   injected anomalies; topology/affinity relationships and flow events must
   form domain-appropriate host/service communities without protocol-specific
   region rules.
4. **Repo-token E3 fixture** (existing S1 case study) retained as an existing
   domain fixture.
5. **Direct affinity-community reference:** cluster columns/regions directly
   on the learned affinity graph and run the same generic local model/decision
   interface; used for parity/debugging so region/decision gains are separated
   from spatial-embedding gains.

### 1.3 Relation to S1b-2 / spatial-layout path

S1b-2 remains parked. Its E6 preflight stop rule failed on 15/15 graph-family/
seed entries (frozen-layout end AUC was not >=0.08 below batch-end), so the
enlarged change events still do not make the recovery criterion discriminative.
Consequences for S1c:

- Region formation may consume either (a) a validated spatial-layout/affinity
  path (the online S1b map or an accepted alternative) or (b) direct affinity/
  community edges from the generic input (`:relations`/learned affinity).
- **The spatial-layout path requires a redesigned and validated S1b-2 (or
  another accepted alternative) before it can be a primary region-formation
  dependency.** The direct affinity-community reference is the debuggable
  parity path available without that dependency, and both paths must pass the
  same region identity/lifecycle/decision contract tests.
- No S1c or S1b-2 code starts until this contract is reviewed and frozen into
  an amendment; S2/S3 remain separate approval paths.

---

## 2. Column/region identity and output contract

Proposed values are marked **(proposed)**. The contract is MECE over lifecycle
and consumer-visible boundaries.

### 2.1 Stable IDs, counters, and epochs

- Column IDs: `col:<uint64>`, allocated monotonically at birth; region IDs:
  `region:<uint64>`, allocated monotonically at birth. **IDs are never reused**
  within a checkpoint lineage, including after death/archive; allocator
  counters and tombstones are checkpointed. **(proposed)**
- Lineage metadata per ID: `birth_epoch`, `retired_epoch`, `parent_region_id`
  (optional), `member_column_ids` (for regions), `lineage`/version records.
- Region-map epoch: single monotonic integer incremented once per committed
  region-map transaction (birth/split/merge/death/membership/placement/remap/
  code-space ownership change). Output epoch: monotonic integer incremented
  when region-output code-space ownership or content schema changes. Column
  and region per-record versions bump on any committed mutation.
- Consumers observe only committed epochs; no reads of partial transaction
  state.

### 2.2 Deterministic lifecycle with hysteresis (proposed values)

Affinity edges are generic learned affinities (e.g. EMA of co-activity/
temporal/provenance evidence) on the column graph. All decisions are
deterministic given sorted IDs/evidence; ties use lowest unsigned ID.

- **Column birth:** when a new generic token/feature/event channel is observed
  and has stable membership evidence; columns are local models (SP+TM or
  generic local predictor) over slices; column identity persists across layout
  moves and retraining.
- **Region birth:** a connected column component of size `>= min_region_cols
  = 4` whose internal affinity connectivity persists for `birth_patience = 50`
  stream events (or `>= 2` committed epochs) and whose mean internal affinity
  `>= region_enter = 0.30`. Component tie-break by lexicographic sorted column
  IDs.
- **Edge/membership hysteresis:** edge promote `a_enter = 0.30`; evict
  `a_exit = 0.10`; region membership/edge state changes apply only after
  `membership_patience = 20` events below/above threshold. This prevents
  churn from noise.
- **Region split:** persists `split_patience = 100` events when a deterministic
  graph cut/community partition (same generic clustering for direct reference)
  yields two components each `>= min_region_cols = 4` and cross-component mean
  affinity `<= split_cut = 0.15`. Deterministic partition tie-break by sorted
  column IDs.
- **Region merge:** persists `merge_patience = 100` events when the mean
  affinity between two regions `>= merge_link = 0.35` (or the same columns
  become one connected component under `a_enter`). No merge across incompatible
  output schema epochs without explicit remap.
- **Region death:** no active member columns or no member activity for
  `death_patience = 200` stream events; dead regions retire, never reuse IDs.
- Lifecycle transitions are batched atomically into one region-map epoch.

### 2.3 Explicit state transfer rules

Predictive lattice nodes and decision heads are separate state records per
region, but follow the same lifecycle event and committed epoch. For every
transition, emit a recorded remap/transfer event with old/new IDs, epoch, and
transferred/untransferred state summary.

- **Split:** shared columns are partitioned deterministically (sorted IDs).
  The **survivor child** is the child with more active member columns (tie:
  lexicographically lowest sorted column-ID vector); it keeps the parent
  region ID and inherits the parent's predictive lattice node sufficient
  statistics/decision-head state for channels whose provenance/output slices
  remain owned by the survivor. The **new sibling child** gets a fresh region
  ID, fresh prior-initialized nodes/heads, lineage `parent_region_id` set, and
  a new code-space slice; any channels that exclusively map to the sibling by
  provenance are copied/transferred explicitly under a documented copy rule
  (sufficient statistics copied only for channels owned exclusively by the
  new sibling; priors otherwise). The parent pre-split snapshot is archived
  and referenced by the remap record; no silent loss.
- **Merge:** **survivor region** is the one with more active member columns
  (tie: lowest region ID); it keeps its region ID and code-space slice(s).
  Retired region's predictive sufficient statistics for shared channels are
  combined additively with effective-sample weights (or kept with survivor
  state if likelihood/prior versions are incompatible; incompatibility is
  recorded and retired state archived). Decision-head weights transfer by
  deterministic precision/visit-weighted combination when option/action/feature
  schema versions match; otherwise survivor state is kept and retired head is
  archived. Retired region ID/code slice are tombstoned; a merged remap event
  maps retired outputs to survivor outputs at the new epoch.
- **Death:** all nodes/heads move to archive/tombstone; active consumers drop
  the region/output at the next committed epoch; retained history remains
  inspectable in checkpoints; IDs/code slices are never reused without an
  explicit versioned code-space reset/remap.
- **Sibling/code slice:** each child/survivor records parent/sibling lineage
  plus provenance mappings; output slices are owned uniquely per region at any
  epoch.

### 2.4 Region-output code space: capacity, ownership, collisions

- **Proposed v1 code space:** 4096-bit sparse region-output vocabulary =
  256 slices x 16 bits (`code_slice_width = 16`, `code_slices = 256`).
- Each region owns exactly one 16-bit slice, allocated atomically at birth:
  survivor keeps its parent's slice on split/merge; a new child gets the
  lowest free slice index (deterministic). Slices are tombstoned on death/merge
  and not reused in the same code-space version; exhaustion returns a
  deterministic resource error (or requires a versioned code-space expansion
  amendment; no silent overlap).
- Slice bits carry generic region-output schema (e.g. bit0 active, bits1-4
  calibrated confidence bin, bits5-8 calibrated surprise/anomaly bin, bits9-11
  regime flag/id, bits12-15 provenance/output-code category; exact mapping
  frozen in C0 tests).
- **Ownership/collision epochs:** output-epoch bumps on any slice ownership or
  schema change; a would-be collision/duplicate allocation is an error and
  must be resolved by a deterministic remap at the next committed epoch. No
  silent overwrite of another region's slice; consumer weights are keyed by
  `(output_epoch, region_id, slice)` with remap-aware history.

### 2.5 Placement rule

- Region output/region node placement uses the normalized affinity-weighted
  centroid of active member-column positions; if the centroid norm is below
  `1e-12` or dispersed, use a deterministic medoid member cell (lowest
  unsigned cell ID). Occupied addresses follow the existing unique-address
  nearest-free rule with deterministic region-ID tie-break; collisions and
  displacements are recorded; placement updates commit only at region-map
  epochs.

### 2.6 Provenance hierarchy and recurrent edges

- Raw-input columns/regions are level 0. A region is level `r+1` iff at least
  one provenance input is a region of level `r`; level = longest acyclic
  provenance path (raw-input depth). Hierarchy depth/level is computed only
  over acyclic provenance edges.
- Feedback/cycles are kept in a separate explicit **recurrent edge set**;
  recurrent/feedback communication is reported separately and never boosts
  hierarchy level.
- Provenance records parent/child links, contributing column/region IDs,
  event/channel sources, and spatial/temporal evidence links so spatial and
  temporal streams are joined by provenance.

### 2.7 Consumer updates, checkpoints, and restore

- **Consumers update only at committed region-map/output epochs.** Policy,
  critic, decision heads, and downstream regions never update mid-repartition
  or mid-address-move; consumer state carries remap-aware histories/weight
  tables keyed by stable IDs and epochs.
- **Checkpoints must include:** layout/column state, region records/IDs/
  epochs/lineage/tombstones, code-space allocator/ownership/epoch, provenance
  and affinity edges, predictive lattice node state (including sufficient
  statistics/regime state/RNG state), decision-head state (values/precisions/
  posterior over goals/controllers/options/evidence), consumer remap state,
  and the last committed epoch.
- **Restore:** exact restore reproduces the checkpoint bit-identically
  (including IDs/epochs/allocator). Version/epoch mismatch errors
  deterministically; a new version requires an **explicit versioned remap**
  mapping old IDs/slices/features to new and is recorded in a remap ledger.
  Silent mismatch is forbidden.

---

## 3. Calibrated column/region signal contract

Raw neural activity is never a likelihood. Every column/region publishes a
typed generic signal record (names/keys to freeze in C0):

- **Inputs/provenance:** contributing entity/token IDs, event IDs, channel
  IDs, parent/child column/region IDs, spatial/temporal evidence links.
- **Spatial/temporal codes:** active sparse binary codes (columns/regions),
  predicted cells/features, and calibrated readout outputs.
- **Calibration fields:**
  - predicted cell/feature likelihoods (probabilities or log-likelihoods for
    observed inputs; calibration tested by log-score/Brier/ECE/coverage),
  - burst/prediction error as a calibrated probability/log-score (not raw
    burst count/activity),
  - anomaly score as calibrated log-likelihood/p-value (or explicit calibrated
    score with tail calibration),
  - readout posterior/confidence (probability vector/distribution with
    coverage/ECE),
  - uncertainty/precision/variance and regime/change flags from the local
    belief model.
- **Calibration/coverage/forecast-ledger requirements:** forecasting log
  score, Brier/ECE, reliability diagrams/bins, interval/quantile coverage,
  anomaly alarm rate/calibration, calibration by region/channel/context; the
  existing ledger/calibrate infrastructure is reused. Uncalibrated signals
  cannot be consumed as probabilities or used to drive action arbitration.
- **Separation of duties:** columns/regions/SP/TM/local predictive models only
  generate calibrated proposals/evidence/signals; **columns never select
  actions**; decision heads/arbiter consume calibrated signals plus goals and
  action/efference outcomes.

---

## 4. Per-region Bayesian belief nodes

- Each region owns zero or more generic Bayesian belief nodes (lattice-like
  count/outcome channels per region; Gamma/Beta/categorical extensions as
  needed by channel type) created/attached at region birth via the region
  event stream, using `holon.scope.runtime`/`holon.lattice.model` lifecycle as
  the template (deterministic node IDs derived from region ID + channel ID,
  `add-node`, `link-child!`, `restructure` preserving state).
- Links: parent/child source links from provenance DAG; neighbor/affinity
  links from the region affinity graph/layout; source weights/evidence-ranked
  sources learned; recurrent provenance links explicit.
- Per-node outputs: posterior predictive distribution, uncertainty/precision,
  calibration/coverage reports, regime/change flags (CUSUM/posterior), evidence
  weights/source attribution, and forecast ledgers. `add`/`restructure` keep
  sufficient statistics on transfer.
- Split/merge/death: nodes created/transferred/retired **in the same committed
  region-map epoch** as their region transition; transfer rules follow §2.3;
  archived nodes retained in checkpoints; no node ID reuse within a lineage.
- Predictive count nodes are kept separate from decision-head state (different
  likelihood/state/updates), but share lifecycle, stable IDs, epochs,
  event-stream registration, transfer/retirement, and checkpoint machinery.

---

## 5. Decision hierarchy, motivated control, and arbiter

### 5.1 Separate decision heads and proposals

Decision heads are per-region/module records (different state/likelihood from
predictive count nodes) sharing the region lifecycle/IDs/epochs. Each regional/
module head consumes its own calibrated local channels/beliefs, goals, and
action/efference/outcome signals and proposes options/action values with
precision/confidence and predicted outcomes. Modules learn on their own
outcome channels and update even when not selected; regional/module candidate
IDs are dynamic/stable with archive/restore (A1 contract) and no fixed-K
assumption.

### 5.2 Motivated control, EFE, EVC, safety

- **Goals/preferences:** `C_g = -drive_g` (from `goals.clj` semantics; generic
  need/preference channels), with learned goal precision from motivational
  context/history (contextual gate over motivational signals, not hand-coded).
- **Expected free energy / payoff:** EFE `G = risk + ambiguity =
  -E[ln P(o)] - I(s;o)` computed from calibrated belief/predictive posteriors
  and preference distributions (`preference.clj`/lattice posteriors); or
  posterior action/payoff expectations where EFE terms are unavailable.
  Exploration comes from posterior uncertainty/info gain, not arbitrary
  novelty reward modules.
- **EVC arbitration:** expected value of control sets identity (which
  option/module/goal), intensity (attention/precision/control gain), and
  duration (dwell/commitment) with explicit control/switch cost and hysteresis.
- **Asymmetric safety/lethal floors:** hard/asymmetric risk constraints or
  high-penalty preferences (e.g. floor violation) that cannot be traded
  linearly for ordinary reward; no scalar blending that hides lethal risk.
- **Hierarchy/timescales:** higher levels set slower-timescale prior
  preferences/precision for lower levels; lower levels return calibrated
  evidence/prediction errors/outcome updates to higher levels, all at
  committed epochs; provenance DAG depth defines level, recurrent edges are
  explicit feedback not hierarchy.

### 5.3 Generic signal bridge (no parallel worlds)

A single generic bridge connects region/lattice belief signals and action/
efference channels to decision heads and both execution loops (the unified
token/stream loop and the agent env loop) rather than maintaining two parallel
architectures:

- Region/lattice signals are delivered as the same generic `BeliefSignal`
  schema (§3/§4) into decision-head/arbiter feature interfaces; agent env
  outcomes and actions/efference are delivered as generic channels/events
  back into the region/lattice/unified loop.
- Decision heads/arbiter can consume region/module proposal values/advantages/
  uncertainties/precisions and region/lattice beliefs through the same
  region-agnostic sparse feature/evidence interface (A1 arbiter supports
  arbitrary active candidates and sparse features).
- Bridge is opt-in/default-off; disabled path is bit-identical to existing
  engine/agent defaults.

### 5.4 Design requirements folded in from the v5 negative (no gate relaxation)

The accepted v5 negative root-caused the failure to objective alignment/
decomposition, credit horizon, arbiter feature/scale mismatch, reward
scaling, exploration misdesign, and basic competence. The S1c contract must
implement these requirements:

1. **Aligned objective decomposition / precision weights:** auxiliary module
   rewards are not automatically an additive decomposition of the task
   objective. Decision heads must declare channel/objective relationships;
   when module values are combined, either verify additivity
   (`sum_m Q_m = Q_objective`) by tests or use calibrated normalized precision
   weights (e.g. A5-style per-channel normalization + hierarchical precision
   shrinkage to a trusted/default objective module). Never treat arbitrary
   scenario need drives as additive task reward without verification.
2. **Trusted/default task module with fallback/prior:** maintain a trusted
   task/environment objective module with a hierarchical prior; auxiliary/
   region/module heads can override only when calibrated expected improvement
   exceeds switch/control cost/uncertainty threshold; fallback is explicit and
   auditable (hysteresis/dwell).
3. **Proper-horizon arbiter credit:** arbiter evidence must use module return/
   TD/advantage or calibrated predictive evidence over a proper horizon (not
   myopic immediate step reward alone), with option/episode boundaries defined
   and evidence normalized. Report evidence/calibration.
4. **Richer generic arbiter features:** sparse generic features include module
   value/Q advantage, predictive uncertainty/reliability, calibration,
   region/lattice belief posteriors/regime/confidence, action/efference
   context, and generic context conjunctions (not only hand-coded context
   bits); feature interface is region-agnostic.
5. **Channel scale standardization:** reward/outcome channels are standardized/
   normalized by running statistics (per-channel EMA/scale, A5 semantics) or
   calibrated precision before combination; units/weights cannot dominate by
   raw scale.
6. **Principled exploration:** exploration/arbitration sampling comes from
   calibrated posterior uncertainty, Thompson/precision, or EFE info gain;
   no arbitrary novelty-reward module as a candidate.
7. **Calibration and switching diagnostics:** report posterior calibration
   (ECE/log-score/coverage), responsibility/precision, switch/dwell counts,
   EVC costs and floor constraints; outcome-independent pre-registered
   evaluation only.

---

## 6. Staged tests-first plan and proposed acceptance criteria (for review)

All stages are default-off/opt-in; engine contains no domain tokens; disabled
paths are bit-identical to existing defaults; tests first (failing tests
committed before implementation); deterministic seeded runs and exact
checkpoint/epoch tests required.

### C0: Contract/identity/lifecycle/calibration/input tests (no behavior change, default off)

- Unit/property tests for: ID counters never reused/tombstones; deterministic
  birth/split/merge/death hysteresis boundaries and tie-breaks; explicit
  weight/state transfer for predictive nodes and decision heads (split/
  merge/death/sibling/archive); code-space slice allocation/ownership/
  collision/output-epoch remap; centroid/medoid/unique-address placement;
  provenance hierarchy depth with recurrent edges separate; consumer update
  only at committed epochs/remap-aware state; checkpoint exact restore +
  version/epoch mismatch errors + explicit versioned remap; calibrated signal
  schema rejects raw activity as likelihood; generic input contract and
  fixtures (Doom physics reference-only, bnm-like, network-like, repo E3) +
  direct affinity-community parity; mixed-input withheld channel/modality/self
  labels and swapped-self-label adapters; latency/memory instrumentation.
- **Proposed acceptance:** all contract invariants/property tests pass;
  deterministic event stream/checkpoints exact; zero ID/slice reuse across
  stress/fuzz; default-off bit-identical; engine token scan clean; singleton
  generic region/belief update budget **(proposed)** median `<=0.1 ms`, p99
  `<=0.5 ms` on quiet host (measured standalone; O(n+regions+edges) memory,
  capped degree, no M^2 tables); checkpoint round-trip exact.

### C1: Generic dynamic-region + decision-node testbed

- Synthetic region/column event streams with birth/split/merge/death and
  nonstationary change points; lattice nodes + separate decision heads
  created/transferred/retired with state transfer/checkpoints; calibrated
  signal generation (predicted cells/likelihoods/burst/anomaly/readout
  posterior) with calibration/coverage/ledger; proposals/arbitration with
  proper-horizon evidence, precision weighting, trusted module fallback,
  EFE/EVC switch/hysteresis, asymmetric floors; calibration/regime flags;
  direct affinity-community reference parity; mixed-input/withheld channel/
  modality/self-label and swapped-agency controls; cross-domain fixtures
  (bnm-like event table, network-like traffic/anomalies, repo E3) using the
  same engine and no domain tokens; latency/memory and determinism tests.
- **Proposed acceptance (review to freeze exact numbers before run):** on
  pre-registered nonstationary/adaptive synthetic suites, learned-region
  decision system beats monolithic/flat and fixed-region controls on primary
  return/homeostatic metric (paired-seed bootstrap 10k seed 20261217 CI lower
  > 0) without calibration degradation (ECE/log-score/coverage gates
  pre-registered); posterior calibration beats uncalibrated/heuristic controls;
  proper recovery after change points without dither (bounded switches/dwell);
  withheld-self/ swapped-self controls show no privileged-self dependence;
  cross-domain fixtures form domain-appropriate regions (e.g. affinity/
  community separation/held-out predictive gain; thresholds frozen in C1
  pre-reg) and direct affinity reference parity within pre-registered
  tolerance; default-off bit-identical; latency/memory budgets (same C0
  proposed budgets plus batch/region epoch budget e.g. median <=0.5 ms/p99
  <=2 ms per committed epoch, to be frozen); exact deterministic rerun and
  checkpoint restore.

### C2: Doom learned-region integration (physics entities/events, self as entity)

- Adapter supplies Doom map entities/items/actions/events through the generic
  contract (evaluation names reference-only; no hand-assigned regions/ontology;
  self is one entity, action/efference generic; withheld/swapped self-label
  controls); engine forms learned regions/columns and decision heads/beliefs;
  compare against accepted v2/v3/v4/v5 baselines (default agent, linear-Q,
  scripted, random, tau-anneal, v5 arms) with pre-registered equal-budget
  adoption gates (v3/v4/v5 rule: paired bootstrap 10k seed 20261217; deltas/
  floors frozen in C2 amendment), per-seed/blocks, 200-ep curves for best
  defender, calibration/module diagnostics, latency/memory budgets; official
  scenario files/reference artifacts untouched; S2/S3 unchanged/separate.
- **Proposed acceptance:** C0/C1 gates pass and are reviewed; C2 own frozen
  pre-registration (no post-hoc gate relaxation) with at least
  non-inferiority+floors or superiority gate equivalent to accepted Doom
  rounds; no privileged-self requirement; cross-domain region quality
  diagnostics reported; outcome-independent evaluation.

---

## 7. Open decisions for review before freeze

1. Exact lifecycle thresholds/patiences in §2.2, code-space width/count in
   §2.4, and calibration/ECE/coverage/regime thresholds.
2. Concrete weight-transfer combination formula for merge/split state and
   version-remap semantics.
3. Exact C1 synthetic suites, cross-domain fixture generators/ground-truth
   metrics, and direct affinity-community parity tolerance.
4. EFE vs posterior-payoff decision-head form and EVC/switch-cost formula;
   proper-horizon evidence definition (option vs episode horizon).
5. Bridge schema and where/how the generic `BeliefSignal` joins the agent env
   loop and unified loop without changing defaults.
6. Latency/memory budget values for region/belief/epoch operations in C0-C2.
