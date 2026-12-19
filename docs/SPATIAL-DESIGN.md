# Spatial-structure layer: frozen pre-registration (S1, amendments A1–A12)

Status: **frozen pre-registration after review amendments A1–A12 (plus
pre-evaluation prototype-init correction below)**. Phase 8 completed at
567f563. S1 tests-first implementation landed in commits 6f8a6b9 (failing
tests; Phase 8 doc clarification at 43f553a), ce12deb (module + Doom tracker
adapter), and following status commit; S1 unit/tracker tests green; E1–E5
evaluation runs not yet started. S2/S3 require separate pre-registration
amendments and are not implemented in S1.

## Goal and primary purpose

Give every tracked feature (cell / column / item / token, with stable generic
ids) an address in a learned abstract space with hierarchical adjacency, using
`dodeca` (A5 dodecahedral discrete global grid) as the address space. The
layer is opt-in and provides:

1. active features associate with their spatial neighborhood (graded,
   multi-scale) alongside the existing temporal (TM) association operator;
2. coarse addresses form a `where-block` usable as an input block by
   policy / critic / attention / TM (fixed-width sparse coarse-address
   features);
3. later (S2), transitions as displacements pooled with TM via
   `holon.experts.blend`;
4. later still (S3), TM neighborhood segments and a distance-based credit
   kernel, only after an outcome-independent critic evaluation exists.

Primary purpose: a second association operator over tracked features — spatial
adjacency — not a replacement for TM and not an unconditional Winograd/credit
claim.

## Mandatory caveat: what a layout can and cannot learn

A layout learned only from TM co-activity / transition statistics restates
temporal relatedness. Independent information must therefore come from
exogenous hints supplied through optional data channels, and gains must be
measured on relations the temporal stream does not express. Every layout
evaluation must include:

- **random-layout control** (same feature set, seeded random dodeca cells,
  no hint/temporal learning), and
- **scrambled-hints control** (same hint values/types but ids permuted with a
  fixed seed, so hint structure exists but no longer aligns with feature ids).

No hint may be derived from evaluation targets/outcomes or from information
unavailable at decision time. A demonstration that the layout moves remains
uninterpretable without the temporal-only vs hints-only vs combined vs
random/scrambled controls.

**Held-out-edge exclusion (explicit).** Every evaluation edge is excluded
from the temporal statistics and from ALL hint affinities used to train the
layout. Random and scrambled controls use the same exclusion. Per experiment:
- E1: held-out positive pairs are removed from `:relations` / `:groups` /
  `:hierarchy` contributions and from temporal co-activity / transition
  counts; coordinate-derived proximity is reported separately and is never
  gated (it encodes distance by construction).
- E2: zero-shot edges `(u, v)` are removed from the graph hints used for the
  layout as well as never traversed by the walk.
- E3: zero-shot call edges are absent from the DFS temporal stream AND from
  the `:relations` call hints.
- Random-layout and scrambled-hints controls use the same held-out-edge
  exclusion.

## Staged approvals (do not jump stages)

- **S1 (this pre-registration)**: layout on dodeca (learned SOM + direct
  coordinate path), where-block, versioned persistence, data-channel
  parsing/validation, Doom spatial tracker adapter, and evaluation harness
  (E1–E5). Tests first after this frozen commit, then implementation.
- **S2 (separate pre-registration amendment, A12 hook)**: per-relation-kind
  displacement/path-integration predictor pooled with TM via
  `holon.experts.blend`; per-step `:displacement` channel. First testbed is
  the Doom spatial tracker: displacement channel = `(turn, move)` actions,
  target = observed object bearing/distance change; learned turn rate is
  compared against the calibrated constant from A10. Not implemented in S1.
- **S3 (separate pre-registration amendment)**: TM neighborhood segments and
  distance-based credit kernel. Only after an **outcome-independent** critic
  evaluation exists (freeze policy/critic/reward normalization during
  evaluation; compare V against Monte Carlo returns over ALL aligned states
  and all outcomes, with repeated rollouts from saved states or state groups
  defined only from current/past observations, and separate quick-kill
  probability calibration from value calibration — per the REWARD-ROBUSTNESS
  evaluation erratum). No critic/credit claims without that evaluation.

## Address space: dodeca (A5)

- Dependency pinned: `io.github.jlt-commons/dodeca` **v0.1.4**, sha
  `ef23763cd1f59437cbe26c2a628ebcba89842b14` (verified against the remote
  tag; no transitive deps).
- A5 discrete global grid: cell IDs are unsigned 64-bit longs (compare/sort
  with unsigned compare, never `<`); `dodeca.core` provides
  `lon-lat->cell`, `cell->parent`, `grid-disk`, `cell->children`,
  `resolution`, `valid-cell?`, `res0-cells`, `cell->lon-lat`.
- **Resolution rule for learned layouts (occupancy based, A2)**: `n` =
  number of tracked feature ids; `L` = smallest of `{3, 4, 5}` with
  `M(L) = num-cells(L) >= 2n` (≤ 50% occupancy). `num-cells` = 960 / 3840 /
  15360 for L=3/4/5. Report `:n`, `:L`, `:occupancy = n/M`, and
  `:collision-displaced` count/fraction per dataset. Doom width 627 -> L=4.
  Repo functions will be L=4 or L=5 as determined by the rule. If `n` is in
  (7680, 15360] (no resolution meets 2n at the cap) S1 uses L=5 with
  occupancy >50% flagged in the record; `n > 15360` is unsupported in S1
  (clear error).
- Parent/coarse resolution `P=1` (60 cells) is the default where-block.
  `P=2` (240 cells) is a secondary where-block arm in E2 only.
- Layout addresses are longs; runtime mapping is `id -> {:address long
  :coarse-index}` stored in versioned layout map/arrays. **Dodeca trig only
  happens offline** during embedding / coordinate projection and table
  construction. Per-decision work is dictionary/array lookup plus
  integer/array ops; precomputed parent and neighbor tables are compact
  (runtime persisted tables ≤ 5 MB; exact byte sizes reported by the memory
  test). SOM hop-distance/Gaussian workspaces are offline training state and
  are not persisted or used per decision.
- Attribution (required when implementing): `dodeca` derives from A5
  (Apache-2.0) and its authalic-latitude conversion adapts DGGAL (BSD-3,
  Ecere Corporation). Add the `dodeca` NOTICE text to
  `THIRD_PARTY_NOTICES.md` and keep the dependency's LICENSE/NOTICE.

## Generic data channels (optional, ids and numbers only)

All channels are optional; absence is valid and produces no hint affinity.
Ids are opaque EDN-comparable feature ids; numbers must be finite. Malformed
input is rejected with a clear exception (never silently coerced). Trained
layout inference must not mutate on hints unless an explicit online-update
option is enabled (off by default).

- `:coordinates {id [x y z]}` — abstract positions (3 finite doubles).
  Pairwise affinity `A_coord(a,b) = exp(-d(a,b)^2 / (2 sigma^2))` with
  `sigma = median positive pairwise Euclidean distance` over the supplied
  ids (if sigma = 0 or fewer than 2 ids, off-diagonal affinities are 0,
  diagonal 1). Coordinates are exogenous; they are not derived from labels/
  outcomes.
- `:relations [{:a id :b id :weight w :kind k}]` — pairwise affinities
  (`:weight` default 1.0, finite >= 0; `:kind` default `:generic`). Symmetric
  undirected; duplicate (unordered a,b,kind) summed then each source matrix
  divided by its max (clamped [0,1]); diagonal 1; self-relations ignored.
- `:groups {group-id [id ...]}` — membership affinity. For each group of
  size > 1, every unordered pair of distinct members gets `1/(size-1)`;
  sum over groups, divide by max, diagonal 1. Singleton groups contribute 0.
- `:hierarchy {parent [child ...]}` — tree-distance affinity. Forest allowed
  (multiple roots); validate each node has at most one parent, acyclic, no
  duplicate child conflict. `d_tree(a,b)` = undirected edge distance;
  `D = max tree depth`; `A_hier(a,b) = max(0, 1 - d_tree(a,b)/(2*max(1,D)))`
  (diagonal 1; unrelated nodes in different trees 0).
- **Temporal stats** (built from the training stream only): symmetric
  co-activity within window `W = 8` steps plus adjacent transition counts,
  normalized to [0,1] by max (diagonal 1). This is the temporal-only source.
- **Per-step `:displacement`** (implemented in `holon.spatial`; S1 default
  weight 0 preserves frozen layout weights): one map or a sequence of
  `{:from id :to id :kind keyword :delta [dx dy dz] :weight w}` entries,
  validated and canonicalized (defaults `:kind :generic`, `:delta [0 0 0]`,
  `:weight 1.0`; unknown fields/finite checks/negative weights rejected).
  `displacement-affinity` adds symmetric edges `weight / (1 + ||delta||)`
  (normalized, diagonal 1); `hint-affinities` exposes `:displacement` and
  `combine-affinities` accepts an explicit `{:displacement weight}` (default 0,
  so existing S1 layouts/artifacts are unchanged); `scramble-hints` permutes
  displacement endpoints with the other hint ids.
- **Fixed source weights (frozen)**: temporal 1.0, coordinates 1.0,
  relations 1.0, groups 0.5, hierarchy 0.5. Combined affinity
  `A = clamp(sum_s w_s * A_s / max_entry, 0, 1)` with diagonal 1; absent
  sources are omitted (not zero-filled duplicates); report active sources
  and **per-source share of the combined affinity** (per source: sum of
  weighted affinity mass divided by total weighted affinity mass, on the
  layout input; self mass excluded consistently) alongside hints-only and
  temporal-only arms. No tuning after evaluation starts.

## S1 layout: diffusion embedding + Kohonen SOM on dodeca (A1)

Two-step pre-registered learned layout method (no O(n*M*n)
dissimilarity-profile SOM):

1. **Deterministic diffusion embedding (random-feature heat/successor
   approximation)**: build row-normalized sparse combined affinity
   `Ahat_ij = A_ij / max(1e-12, sum_k A_ik)` (zero rows stay zero; diagonal
   preserved). Seed `R` is an `n x d` Gaussian projection with `d = 64`,
   generated from the seeded RNG stream (seed `20261219`) with Box-Muller
   (two uniform draws per entry, row-major rows then columns; `u1 =
   max(1e-12, u)`, `u2` second draw, `z = sqrt(-2 ln u1) cos(2 pi u2)`).
   `F = sum_{t=0..4} beta^t * Ahat^t * R` with `beta = 0.5` (iterative:
   `V0=R; F=R; for t=1..4 V_t=Ahat*V_{t-1}; F += beta^t V_t`).
   This is the temporal->spatial statistic; hints enter through `A`.
   Cost `O(nnz(Ahat)*d*T + n*d)`, `T = 5` terms.
2. **Classic Kohonen SOM on the `d=64` vectors**:
   - Deterministic seed `20261219`; version tag `:holon.spatial/layout/v1`.
   - Lattice: all `M = num-cells(L)` cells in canonical unsigned cell-id
     order; offline hop-distance table (BFS on dodeca neighbor graph from
     `grid-disk` 1-hop) is used only during offline training.
   - Prototype initialization: after generating `R`, draw `M` indices
     `i_j` with `rng/next-int!` from [0,n) using the same RNG stream and set
     `q_j = F[i_j, :]`.
   - Epochs `E = 30`; shuffle item order each epoch deterministically from
     the same RNG stream (`holon.rng/permutation`); learning rate geometric
     decay `lr_e = 0.5 * (0.05/0.5)^(e/(E-1))`; hop-distance neighborhood
     width `sigma_e = 2.0*2^(L-3) * ((0.5/2.0)^(e/(E-1)))` (i.e.
     `2.0*2^(L-3) -> 0.5*2^(L-3)` in lattice hop distance);
     neighborhood `h(j,j*) = exp(-d_hop(j,j*)^2/(2*sigma_e^2))`.
   - For each item i: `j* = argmin_j ||F[i,:] - q_j||_2^2` (tie lowest
     canonical lattice index); update all prototypes
     `q_j <- q_j + lr_e * h(j,j*) * (F[i,:] - q_j)`.
   - Assignment: each feature id maps to its BMU cell `j*(i)`; address is
     that dodeca cell id (long). Unique-address rule kept: process features
     in sorted id order; if a BMU is already occupied, assign the nearest
     unoccupied cell by lattice hop distance (tie lowest unsigned cell id);
     if n > M (only the occupancy-exception band) remaining collisions are
     allowed in sorted id order. Report collision-displaced count/fraction.
   - Cost `O(nnz(Ahat)*d*T + E*n*M*d)`. `jolt.native` float kernels are
     allowed for diffusion and SOM inner loops (not only integer table ops),
     provided interpreted-reference equality tests match within 1e-9
     tolerance. Native kernels are offline training only.
- Hinted coordinates are honored only through the combined affinity
  `A_coord` in this SOM path (no separate coordinate leakage).
- **Offline budgets and bounded neighborhoods (mandatory).** Layout training
  wall time ≤ 10 minutes per dataset at L ≤ 5 on the dev machine (quiet
  host); offline peak memory ≤ 2 GB. Do NOT materialize the all-cells hop
  table (`M^2` ≈ 236M pairs at L=5): precompute/compute only the required
  neighborhoods — hop disks up to the maximum SOM neighborhood radius
  `k <= 6` (~127 cells/cell, ≈1.9M entries at L=5, ≈16 MB) — plus on-demand
  bounded search for collision resolution. SOM updates use only prototypes
  within the bounded hop disk (radius `min(6, ceil(3*sigma_e))`; outside is
  zero neighborhood weight). Report measured wall time, peak memory and
  runtime/offline table bytes per dataset.

## Coordinate-driven addressing path, no SOM (A9)

A second layout path sits alongside the learned SOM layout: when positions
exist (Doom tracker), addresses come directly from projection with the same
output record and where-block API; the learned SOM layout handles abstract
feature relationships without coordinates.

- API: `make-layout ids channels {:addressing :som | :coordinate | :random}`;
  `:coordinate` requires `:coordinates` hints and a resolution/frame; no
  diffusion/SOM run. Output layout record has the same schema/version
  (`:version :holon.spatial/layout/v1`, `:addressing :coordinate`,
  `:addresses` long-array, coarse/parent tables, `:n`, `:L` = map
  resolution, `:occupancy = n/num-cells(L)`, `:collision-displaced`,
  `:source-shares`, layout hash); same where-block API/serialization.
  Both paths use the same unique-address rule and versioned persistence.
- Frames fixed:
  - `:frame :geo`: coordinates are `[lon-deg lat-deg]` (or `[lon-deg
    lat-deg z-ignored]`); address = `lon-lat->cell [lon lat] R` directly.
  - `:frame :abstract`: 3D coordinates `[x y z]` are deterministically
    projected to the sphere: subtract centroid, scale max radius to 1
    (zero radius -> lon=0, lat=0), `lon = atan2(y,x)*180/pi`, `lat =
    asin(z/r)*180/pi`, then `lon-lat->cell [lon lat] R`.
- Doom tracker map frame/scale (A10): `:frame :geo`, origin `(lon 0, lat 0)`,
  `1 degree = 200,000 m` (`5e-6 deg/m`), base map resolution `R = 23`
  (cell edge ~1.03 m; res22 ~2.05 m, so res-22/23 cells are ~1-2 m);
  hierarchy parents give multi-scale (e.g. res23 -> res19 ~16.4 m coarse
  cells, res15, ...). `lon = x_m * 5e-6`, `lat = y_m * 5e-6` where x is
  east/right and y is north/forward in the allocentric tracker frame.
- Generic coordinate layout coarse where-block uses the same P=1 (60) /
  P=2 (240) tables (parent cells via dodeca hierarchy); Doom adapter
  where-block is specified in A10/A11 below.

## Doom spatial tracker adapter (A10)

New adapter file `demos/doom/src/doom/spatial_tracker.clj` (adapter code
only; engine unchanged except the generic coordinate path). It is opt-in
and off by default.

1. **Heading integrator**: stateful yaw in degrees, initial yaw 0. On each
   decision of `tics` elapsed sidecar tics: `yaw += turn_rate_deg_per_tic *
   tics * dir` for `TURN_LEFT` (`dir = -1`), `TURN_RIGHT` (`dir = +1`),
   `still`/no turn (`dir = 0`). **Turn rate calibration protocol
   (pre-registered, do not assume prior)**: calibration episode uses
   `health_gathering` scenario with labels/objects on, seed 1, frame-skip 4,
   synchronous PLAYER, no move/fire, issuing `N = 12` turn decisions
   alternating left/right (6 each); bearing of a visible static reference
   label (same label name/bbox size across pre/post frames, e.g. Medikit) is
   normalized from label center vs screen center (`(cx - width/2)/(width/2)`
   in [-1,1]) and converted with fixed horizontal half-FOV 45 degrees
   (`bearing_deg = bearing_norm * 45.0`); for each valid decision with the
   same static label visible before and after, compute
   `|Δbearing_deg| / tics`; `turn_rate_deg_per_tic` = median over valid
   decisions; report n, left/right medians and IQR. Prior expectation
   ~1.25 deg/tic (~5 deg per 4-tic decision) is noted but not assumed; if
   fewer than 4 valid calibration decisions, report failure and do not run
   tracker arms rather than substituting the prior. Calibration is run once
   on a quiet host before tracker evaluation and the measured value is
   frozen in results.
2. **Egocentric detections -> allocentric A5 positions**: D2 label/object
   detections (class, bearing_norm in [-1,1], distance bucket
   near/mid/far via scenario `distance-thresholds`) are converted:
   `bearing_deg = bearing_norm * 45.0`, `world_bearing = yaw + bearing_deg`,
   fixed bucket distances `near = 2.0 m, mid = 5.0 m, far = 9.0 m`,
   `x_east = r * sin(world_bearing)`, `y_north = r * cos(world_bearing)`
   relative to a fixed tracker origin at the initial agent position (S1
   integrates heading only; forward `move` translation is not integrated
   until S2 displacement/path integration). Positions map to A5 addresses
   with the Doom frame/scale above (`lon = x*5e-6`, `lat = y*5e-6`,
   resolution 23 base; parent levels via dodeca hierarchy).
3. **Track memory per class**: per feature class list bounded to
   `max-tracks-per-class = 8`; each track `{:id :class :position [x y]
   :address long :last-seen-tic :confidence}`. Association: for each
   detection, match the nearest existing unmatched track of the same class
   within `association-radius-m = 3.0 m` (Euclidean in allocentric map;
   tie lowest track id); unmatched detection creates a new track with fresh
   id, position, confidence 1.0, last-seen-tic. Matched track updates
   position to the detection position, `last-seen-tic = tic`, confidence =
   `min(1.0, confidence + 0.2)`. Each decision, tracks not seen decay
   confidence `confidence *= 0.85`; drop tracks with `confidence < 0.1` or
   `tic - last-seen-tic > 24 * frame-skip`; if list exceeds 8, drop lowest
   confidence then oldest last-seen (tie lowest id). Identity persistence is
   measured by survival through occlusion and re-association on
   reappearance (association is position/class only, no id reuse).
4. **Where-block for the D2 agent**: fixed width `W_doom = 200` bits:
   heading sector one-hot 8 bits at offsets 0..7 (8 sectors of 45 degrees,
   sector index `floor(mod(yaw_deg + 22.5, 360)/45)`); followed by 64
   coarse-cell bins per class for classes `[:enemy :health :ammo]`
   (`3 * 64 = 192` bits at offsets 8..199). For each class, top-k = 2
   nearest tracked objects (by distance from tracker origin; tie lowest
   track id); each emits a bit at offset `8 + 64*class-index + (fnv1a32
   unsigned coarse-cell-id mod 64)` at coarse resolution `R_coarse = 19`
   (~16.4 m cells under the fixed scale). Bits are sparse binary; binary
   set iff present. Appended at fixed offsets beyond the existing D2
   token/item block: D2 base predictor input width 627 -> where bits occupy
   `[627, 827)` in the extended 827-bit SDR; token/item block positions and
   all existing 627 bits are unchanged, and the extended SDR is visible to
   both the TM proximal input and the readout. Off path (tracker/where
   disabled) is bit-identical to the 627-bit baseline (width, state,
   updates, RNG). Controls: egocentric-only arm uses `yaw = 0` fixed (no
   heading integration) with the same tracker/where-block; shuffled
   tracker positions control keeps the same heading sector, track counts/
   classes/top-k, but replaces each object's coarse cell with a seeded
   random coarse cell at R_coarse (seed 20261219) before hashing to bins.

## Where-block (generic) and concrete integration (A3)

- Width fixed by parent resolution: P=1 -> **W = 60** coarse parent cells
  (default); P=2 -> W = 240 (secondary arm in E2 only). Each active tracked
  id looks up its layout address -> precomputed coarse index (integer
  lookup).
- Variants fixed: `k=0` (coarse parent presence, weight 1.0) and `k=1`
  spread (parent plus its coarse-resolution grid-disk 1-hop neighbours at
  weight 0.25; aggregate by sum then clamp to 1.0 per cell). Sparse support
  sorted by coarse index; report width, support size, sparsity
  (support/W), weight sums.
- **Integration (A3, concrete)**: where bits are concatenated to the
  predictor input SDR at fixed offsets beyond the token block: existing
  predictor input width `W0` (token block keeps its own existing block and
  bit positions unchanged); where block occupies fixed offsets
  `[W0, W0 + W)` in the extended SDR, binary bit set iff where support
  entry is nonzero (parent and, for k=1, 1-hop neighbours). The extended SDR
  is visible to both the TM proximal input and the readout (policy/critic/
  attention). Off/nil path leaves the original width, bit positions, state
  and updates bit-identical (feature width increases only when enabled).
  P=1 -> 60 bits; P=2 -> 240 bits (E2 only); Doom D2 tracker uses W_doom =
  200 at offsets [627,827) as in A10. The where-block never replaces
  primary/token features.
- Budget: where-block ≤ 0.1 ms at 16 active items; total module overhead
  ≤ 0.3 ms/decision at Doom width 627 on a quiet host; precomputed runtime
  tables ≤ 5 MB. If interpreted Jolt path exceeds budget after optimization,
  `jolt.native` is allowed for runtime integer table ops too (exact outputs
  and interpreted equality tested); measure and report both.

## Evaluation pre-registration (S1, A4–A7, A11)

Common protocol: deterministic seeds; paired-seed bootstrap 10,000 resamples
seed 20261217, 5 paired seed clusters unless stated, percentile 95% CI;
every arm reported including controls/failures; no dropped arms. Layout and
evaluation train/test splits fixed before runs; hints never use held-out
labels/outcomes. Engine defaults untouched unless adoption gates pass.
Every layout evaluation reports per-source affinity shares, `:n :L
:occupancy :collision-displaced`, and keeps temporal-only and hints-only
arms.

- **E1 association quality.** Held-out relation-ranking benchmark over
  synthetic/real graphs with temporal streams and exogenous hints: score =
  proximity (inverse dodeca lattice hop distance / great-circle distance)
  ranking held-out positive hint-only pairs against matched negative pairs
  (ROC-AUC and precision@10). Arms per source: temporal-only, hints-only,
  combined, random layout, scrambled hints. Held-out positive pairs are
  excluded from all training affinities (relations/groups/hierarchy and
  temporal counts); coordinate proximity is reported separately and never
  gated. Gates: combined beats random with CI excluding 0, and combined beats
  temporal-only on hint-only relations with CI excluding 0. Report topology
  checks on ring/two-clusters/tree/hinted-coordinate graphs (ring adjacency
  proximity > 0.8, clusters separated, tree parent-child closer than non-tree,
  coordinate rank correlation > 0.8; exact checks frozen with tests).
- **E2 TEM-style structural generalization (A4).** Graph families: ring,
  2D torus, binary tree, clusters -> seeded random walks over tokens. Test:
  (i) seen-edge next-token accuracy, (ii) zero-shot edges = transitions
  (u,v) with both nodes visited but the edge never traversed; report
  accuracy vs nodes visited (1,2,4,8+ revisits). Zero-shot edges `(u,v)` are
  removed from the graph hints used for the layout as well as never traversed
  by the walk (same exclusion for random/scrambled controls). Arms: hybrid
  only, +where P1 k0, +where P1 k1, +where P2 k0, random layout (P1 k0),
  scrambled hints (P1 k0). **Primary adoption arm for the zero-shot gate is
  P1/k0 only**; P1/k1 and P2/k0 are secondary diagnostics (reported, not
  gated); no best-of-three selection after the run. Gate: primary P1/k0
  beats hybrid-only on zero-shot-edge accuracy with CI excluding 0 and
  seen-edge regression ≤ 1 percentage point.
- **E3 functions in a real repo via tree-sitter-jolt (A5).** Freeze
  `holon` commit `567f563`, files `src/holon/**/*.clj` (fixture snapshot).
  Ids = `defn`/`defn-` symbols; calls = in-snapshot var references; hints
  `:relations` (calls), `:groups` (namespaces), `:hierarchy`
  (namespace -> vars). Temporal stream = deterministic static traversal
  (DFS from sorted entry points = vars with no callers, seeded tie-breaks);
  dynamic execution traces out of scope for S1. Zero-shot call edges are
  absent from the DFS temporal stream AND from the `:relations` call hints
  (same exclusion for random/scrambled controls). Metrics: next-function
  accuracy on seen vs zero-shot call edges, retrieval@10 of callees by
  layout proximity, layout quality (namespace purity, topographic error vs
  graph distance); arms temporal-only / hints-only / combined / random /
  scrambled, each with and without where-block. **E3 qualification:** report
  E3 strictly as a single-repository case study (`holon@567f563`); no claim
  of generalization to other codebases without additional repositories (a
  second repo may be added later as replication, not in S1).
- **E4 Doom orientation/tracking evaluation (A11, rewritten).**
  (a) Tracker/orientation accuracy: predicted-vs-observed bearing/distance
  of a visible object after turn decisions (path-integration error in
  degrees), heading calibration error (calibrated rate vs held-out turn
  observations), identity persistence (track survives occlusion and
  re-associates on reappearance; synthetic occlusion/reappearance stress
  fixture plus observed label tracking). (b) Agent A/B: paired seeds 1-5 x
  12 episodes on `defend_the_center` (primary; enemies approach from
  multiple sides, off-screen tracking should help), `health_gathering`
  (medikit memory) and `basic`; arms = D2 baseline, +where (allocentric
  tracker), +where (egocentric-only, no heading integration), +where
  (shuffled tracker positions control); same agent hyperparameters; report
  raw mean/reached/steps/fire-on and paired-seed bootstrap. Gates: no
  regression on any scenario (pooled raw mean paired bootstrap lower bound
  > -15 for basic/health_gathering and > -0.3 for defend_the_center;
  reached >= baseline - 3 on every scenario) and improvement with CI
  excluding 0 (paired bootstrap lower bound > 0 on pooled raw mean) on at
  least one scenario; latency within the existing 2 ms median / 5 ms p99
  budget with the tracker on (`defend_the_center`, frame-skip 4, 1200
  steps, agent, full width with where-block). Random-layout/scrambled
  tracker positions and egocentric-only controls included; report all arms.
- **E5 realtime / memory / determinism.** Dodeca integration/determinism
  tests (stable cell ids, parent/neighbor symmetry, no runtime trig);
  diffusion/SOM determinism on same inputs/seed; native-vs-interpreted
  equality tests; topology preservation tests; hint parsing/validation;
  where-block width/sparsity tests; off-path bit-identical agent
  state/trajectory; versioned persistence round-trip (EDN + ModelStore);
  latency budgets (where-block ≤ 0.1 ms at 16 items, total overhead
  ≤ 0.3 ms/decision at Doom width; Doom tracker-on defend latency ≤ 2/≤5
  ms) and runtime table byte sizes ≤ 5 MB on a quiet host; numeric offline
  budgets: layout training wall time ≤ 10 minutes per dataset at L ≤ 5 on the
  quiet dev host, offline peak memory ≤ 2 GB, bounded neighborhoods (k ≤ 6,
  no M^2 all-cells hop table), with measured wall time, peak memory and
  table bytes reported per dataset; `holon.experts.blend` untouched in S1.

## S1 implementation boundary (after this frozen commit)

- Tests first: add `test/holon/spatial_test.clj` (observed failing before
  implementation) covering dodeca integration/determinism, data-channel
  parsing/validation, hint affinities/weights/shares, diffusion embedding
  determinism and analytic properties, SOM determinism/topology
  preservation on known graphs (ring, two clusters, tree, hinted
  coordinates), resolution/occupancy/collision-displaced reporting,
  coordinate->address projection (geo and abstract frames, Doom scale
  res22/23), where-block widths/sparsity/off-path bit-identity, versioned
  persistence, native-vs-interpreted equality for diffusion/SOM kernels,
  runtime latency and table memory budgets, offline runtime bound.
- Add `demos/doom/test/doom/spatial_tracker_test.clj` (tests first) covering
  heading integration with calibrated turn rate, turn-rate calibration from
  recorded/synthetic bearing sequences, egocentric->allocentric position
  conversion, track association/occlusion/decay/bounded list, Doom
  where-block offsets [627,827), shuffled-tracker control, off-path
  bit-identity (627 width), and latency with tracker on.
- New engine module `src/holon/spatial.clj` (+ subnamespaces if needed),
  add pinned `dodeca` dependency and `THIRD_PARTY_NOTICES.md` attribution;
  generic optional ids/channels/hints API; coordinate path no SOM;
  `demos/doom/src/doom/spatial_tracker.clj` adapter. Existing engine
  defaults and all prior artifacts stay untouched. No S2/S3 code or
  critic/credit claims in S1.

### Pre-evaluation implementation correction (before any E1-E5 run): SOM prototype initialization

Tests-first implementation of the sparse-lattice SOM exposed that the
originally drafted prototype initialization (draw `M` indices from `F` with
replacement and `q_j = F[i_j,:]`) creates exact duplicate prototypes and
BMU tie traps: with occupancy resolution (`M >= 2n`, e.g. M=960 for n<=480)
most lattice cells are never updated and ring/tree/coordinate topology tests
fail. Before any E1-E5 evaluation run, the prototype initialization is
corrected while keeping the frozen diffusion embedding (`F = sum
beta^t Ahat^t R`, beta=0.5, terms 5, d=64, seed 20261219), the classic
Kohonen SOM schedule (E=30, lr 0.5->0.05, hop-distance sigma
2.0*2^(L-3)->0.5*2^(L-3), bounded k<=6 neighborhoods, BMU lowest-index tie,
unique-address rule), and every gate/threshold unchanged:

- Compute the top two non-trivial right eigenvectors of the row-normalized
  combined affinity `Ahat` (deterministic seeded power iteration, orthogonal
  to the constant vector and to each other) as 2-D spectral coordinates of
  each tracked feature; normalize them to the unit disk.
- Project dodeca cell centers to the same unit disk with the Lambert
  azimuthal equal-area map centered at the north pole.
- Fit a ridge-regularized linear map from the 2-D coordinates to centered
  `F` and initialize prototype `q_j = mean(F) + u_j*B0 + v_j*B1`.
- Run the unchanged SOM epochs/updates from this initialization.

Topology test clarification (same frozen thresholds): ring adjacency
proximity is the fraction of ring edges within the random-layout median
pairwise hop distance (>0.8); clusters are separated (`within < between - 1`
hop); tree parent-child mean hop < non-tree mean hop; hinted-coordinate
proximity rank correlation is reported separately and never gated per
amendment #1. This correction is committed before any E1-E5 evaluation run.

### S1 evaluation erratum (harness-only amendment, before corrected E1–E4 runs)

Engine and adoption gates stay frozen. This amendment changes only the
evaluation harness and E2/E4 evaluation scope. The partial E1/E2 outputs at
commit 5d73245 are invalid as evidence and are moved to
`demos/doom/results/spatial-s1/superseded/` as superseded harness
diagnostics; they must not be reported as results.

1. **E1 ROC-AUC orientation and ties.** The previous `auc-and-p10` ranked
   descending scores with rank 0 = best but applied an ascending rank-sum
   formula, so all positives first scored 0.0 (expected 1.0), positives last
   scored 1.0 (expected 0.0), and all tied scored 0.0 (expected 0.5). Fix
   with a tie-aware **mid-rank** AUC: sort ascending by score (highest = worst
   rank orientation) or equivalently compute mid-ranks for ties and use
   standard Mann-Whitney AUC = (sum of positive mid-ranks - n_pos*(n_pos-1)/2)
   / (n_pos*n_neg), where tied scores share the mean rank and ties resolved
   by index are not allowed. Known-answer tests first: positives-first = 1.0,
   positives-last = 0.0, all-tied = 0.5, plus a mixed case with ties.
   Precision@10 keeps its existing correct orientation. Negative generation
   (24 unique negatives, no ring-edge collisions) is retained.
2. **E2 invalidity and corrected protocol.** The previous E2 is structurally
   uninformative: (a) ring and tree rows had n-zero-edges = 0 (removing every
   5th edge disconnected them/single-start walk missed endpoints); (b) the
   tree generator added only the left child (7 edges, not a 15-node binary
   tree); (c) the readout used integer seen counts + 0.5*where-overlap so an
   unseen held-out successor (max 0.5 on P1/k0) could never beat a seen
   successor (>=1.0), determining zero-shot accuracy by rule rather than
   layout; (d) temporal-only and hints-only layout arms required by the
   common protocol were missing. Corrected E2:
   - both children per internal tree node (15 nodes -> 14 undirected edges);
   - hold out only edges whose endpoints remain connected in the training
     graph (or restart walks per connected component), and use seeded walks/
     restarts that guarantee both endpoints of every held-out edge are
     visited without traversing held-out edges; assert nonzero zero-shot
     count per family (ring/torus/tree/clusters) and tree coverage;
   - replace the count readout with the actual hybrid/TM predictor with where
     bits appended to its predictor input SDR per A3, or explicitly redefine
     E2 under this amendment as a probabilistic spatial-prior probe
     (documented choice); in either case a test must demonstrate the primary
     predictor CAN select an unseen successor (e.g. a seen successor with
     weak where support vs an unseen one with strong spatial support);
   - arms include temporal-only and hints-only layout arms in addition to
     hybrid-only, P1/k0 (primary, no best-of-three), P1/k1, P2/k0, random
     P1/k0, scrambled-hints P1/k0; mechanical held-out exclusion tests must
     cover the actual E2 (and E3) datasets, not only a synthetic helper.
3. **E4 scope.** Because S1 integrates heading only (no forward translation),
   `health_gathering` is **diagnostic-only** in S1 (reported, not gated);
   `defend_the_center` and `basic` remain gated. Calibrated forward
   translation arrives with S2 under its own amendment.
4. **Sequence and decision gate.** Commit order: (1) this erratum amendment
   and superseded labeling; (2) failing harness tests first covering AUC
   known answers, tree children/coverage, nonzero zero-shot counts, predictor
   unseen-successor selection, and actual-dataset exclusion; (3) corrected
   E2/E1 harness; (4) rerun E1/E2 and report with the decision gate: corrected
   E1 failure -> investigate layout learning; E1 passes but E2 fails ->
   investigate where-block/readout integration; only valid E1/E2 justify
   running E3–E5. S2/S3 remain separately approved paths; no defaults change
   until valid evaluations pass and sign-off.

### S1 evaluation erratum clarifications (fixed before corrected runs)

- **AUC convention (0-based mid-ranks):** sort scores ascending (higher is
  better); tied scores share the mean of their 0-based positions; AUC =
  `(sum(mid-rank of positives) - n_pos*(n_pos-1)/2) / (n_pos*n_neg)`. Known
  answers: positives-first (highest scores) = 1.0, positives-last = 0.0,
  all-tied = 0.5; mixed ties use hand-computed value (e.g. scores
  `[3 2 2 1]` with positives at positions 0 and 2 -> mid-ranks 3 and 1.5,
  correction 1, AUC = (4.5-1)/4 = 0.875). Precision@10 orientation unchanged.
- **E2 predictor choice (explicit, before corrected runs):** E2 is defined as
  a probabilistic spatial-prior probe. For training-walk transition counts
  `c(u,v)` and binary where-block support `S(u)` from the arm layout:
  `score(u,v) = log1p(c(u,v)) + 2.0 * Jaccard(S(u), S(v))`, ties broken by
  lexicographic token id; hybrid-only omits the where term. This permits an
  unseen held-out successor with strong spatial support to beat a seen
  successor with weak support (demonstrated by a tests-first example).
  Arms: hybrid-only, primary P1/k0 (only gated arm), P1/k1, P2/k0, random
  P1/k0, scrambled-hints P1/k0, temporal-only P1/k0, hints-only P1/k0.
- **E2 data protocol:** tree has 15 nodes and 14 edges (both children of
  every internal node); held-out edges are removed from hints and training
  walk; seeded training walks restart per connected component of the
  non-held-edge graph and continue until every node is visited (guaranteeing
  both endpoints of every held-out edge are visited without traversing
  held-out edges); zero-shot count must be nonzero per graph family.
- **E4 scope:** health_gathering is diagnostic-only in S1; basic and
  defend_the_center are gated. S2 owns forward translation.

### End state: experience-driven spatial map (design addendum)

This is a design direction only; no implementation begins until valid E1/E2
are in and reviewed. S1's batch SOM is the bootstrap and the consolidation
operator, not the destination. The end goal is a self-adjusting spatial map
that evolves from experience the same way temporal memory does rather than a
batch-trained frozen layout. Pre-registration values are to be frozen in a
separate S1b amendment, not now.

1. **Online layout learner over the same stream as TM.** Per tracked feature:
   continuous position `u` (unit 3-vector on the sphere), quantized A5
   address, visit count `k`, coarse indices. On every co-activation/transition
   event `(a,b)` within the temporal window: attraction
   `u_a <- normalize(u_a + eta_a*(u_b - u_a))` and symmetric, with
   `eta_a = eta0/(1 + k_a/kappa)`; homeostatic repulsion between non-related
   near neighbours (seeded sampling or a uniformising term) to prevent
   collapse; hints act as clamped anchors (`:coordinates`) or as weighted
   attraction events (`:relations`/`:groups`/`:hierarchy`); a new feature is
   born at the centroid of the positions of the features active at its first
   occurrence (+ seeded jitter), then refined by later events — the spatial
   analogue of TM growing a segment on novelty. Budget: `O(k^2)` per step for
   `k` active items (<= 240 pair updates at k=16, 3-vector ops),
   re-quantisation (`lon-lat->cell` ~4 us) only on boundary crossings;
   target <= 0.1 ms/step, memory `O(n)`.
2. **Stability for consumers (the reason S1 froze inference).** Hysteresis:
   re-address only when the position leaves the current cell plus a margin;
   downstream consumers (TM/policy/critic) key on coarse where-bits, which
   change far less often; versioned address epochs; report address churn per
   1000 events and downstream accuracy across churn. No silent mutation of a
   layout that learned weights depend on.
3. **Consolidation (complementary-learning-systems framing).** The S1 batch
   SOM runs periodically over accumulated affinity statistics as a "sleep"
   step that re-optimises the global layout while staying anchored to the
   current online positions (minimise movement), then online learning
   continues from the consolidated addresses.
4. **Evaluation E6 (S1b).** Association-quality learning curves vs experience
   (events, not epochs) for online-learned vs batch-from-the-same-stream
   layouts; adaptation when relations change mid-stream (new items, moved
   coordinates, rewired graph) measured by events-to-recovery; churn and
   downstream-predictor stability; no regression on E1/E2 metrics at end of
   stream; controls: random-init, no-repulsion (collapse), no-hysteresis
   (thrash), frozen-layout.
5. **Staging.** S1 (current, unchanged) = batch layout + where-block + harness
   + consolidation operator; S1b = online experience-driven layout + E6; S2 =
   learned displacement/path integration (movement as experience) building on
   the online map and the Doom tracker; S3 unchanged behind the
   outcome-independent critic evaluation.

### S1 learner/benchmark amendment (before second corrected E1/E2 run)

The corrected E1/E2 run at `4f13aae` is accepted as a valid negative for the
frozen diffusion+SOM learner and old benchmarks, not as evidence that spatial
context is useless. Reviewer probes identified three separate causes:
global topology loss when n << M even with oracle full-ring hints; E1
uninformative under edge removal/no-structure temporal stream/index-arithmetic
negatives; and E2's capped seen-count readout making unseen successors
unselectable by construction. This amendment changes the learner and the E1/
E2 benchmark/harness before any rerun; engine/adoption gates and P1/k0 primary
remain otherwise unchanged.

1. **Primary deterministic learner: spectral eigenmap placement.** The
   primary trained layout is no longer diffusion+SOM. Compute the top three
   non-trivial right eigenvectors of the row-normalized combined affinity
   `Ahat = D^-1 A` (zero rows stay zero; diagonal preserved), using the
   symmetric normalized adjacency `S = D^-1/2 A D^-1/2` and mapping
   eigenvectors back by `D^-1/2` (same eigenspaces; deterministic seeded
   orthogonal power iteration on `(I+S)/2`, seed 20261219, 100 iterations,
   deflating the trivial eigenvector and prior eigenvectors; starts from the
   seeded RNG stream). Use eigenvalue-weighted spectral coordinates
   `lambda_k * v_k` (same top-3 eigenvectors; standard spectral/diffusion
   coordinate scaling). For each feature normalize its three eigenvector
   components to a unit 3-vector `[x y z]` (zero norm -> `[1 0 0]`), map
   `lon = atan2(y,x)*180/pi`, `lat = asin(clamp(z,-1,1))*180/pi`, convert
   with `lon-lat->cell` at the occupancy resolution `L`, then apply the
   existing unique-address rule in sorted id order (nearest unoccupied cell by
   hop distance, tie lowest unsigned cell id; report
   `:collision-displaced`). Cost is `O(nnz(Ahat)*iters + n log M)`; no
   `M^2` all-cells hop table is built. `:addressing :spectral` is the default
   trained learner and layout metadata records it. Diffusion+SOM
   (`:addressing :som`) is retained only as an opt-in diagnostic/refinement
   candidate until it passes the absolute topology tests below; it is not used
   by the primary E1/E2 runs.
2. **Absolute topology tests (replace relative-to-random criteria).** Frozen
   thresholds against the spectral primary learner, using full hints:
   - ring n=32: mean hop distance of ring edges `<= 3`, and all-pair mean hop
     distance `>= 50%` of the random-layout all-pair mean;
   - 16x16 torus: mean hop distance of torus edges `<= 3`, and all-pair mean
     `>= 50%` of random;
   - 63-node binary tree: mean parent-child hop `<= 3`, and all-pair mean
     `>= 50%` of random;
   (topology fixture sizes are chosen so the prescribed top-3 spectral
   eigenmap resolves local neighbourhoods at occupancy resolution L=3; E2
   evaluation datasets keep their pre-registered 4x4 torus and 15-node tree);
   - hinted-coordinate rank correlation `> 0.8` unchanged (rank correlation
     between layout great-circle/cell distance and coordinate Euclidean
     distance over all pairs).
   Clusters remain separated (`within < between - 1` hop).
3. **E1 redesign.** Ring n=32; full hint graph contains first-neighbour
   relations `i<->i+1` weight 1.0 plus redundant second-neighbour relations
   `i<->i+2` weight 0.5, so held-out pairs are inferable via alternative
   paths. Hold out every 4th first-neighbour edge (8 positive pairs), excluding
   it from all training affinities and temporal counts; training hints retain
   all second-neighbour relations and non-held first-neighbour relations.
   Negatives are 24 unique seeded random non-edge pairs of the full hint graph
   (`rng` seed `5000+seed`; neither first- nor second-neighbour ring pair).
   Temporal stream is a deterministic seeded random walk (seed `3000+seed`)
   of 240 tokens on the training (non-held) graph; held edges are never
   traversed. Arms remain temporal-only, hints-only, combined, random layout,
   scrambled hints. Harness ceiling test: a layout trained on FULL hints
   (held edges included) over the same held positives/negatives must reach
   AUC `>= 0.95`, otherwise the benchmark/learner is broken.
4. **E2 zero-shot readout/metric.** Dataset construction, exclusion, arms and
   controls are unchanged. For each directed held edge `(u,v)` with both
   endpoints visited, the unseen candidate set is
   `C(u) = {w in tokens : w != u and c(u,w) = 0}` where `c` is the training
   transition count (thus `v in C(u)`). The spatial-prior ranking of `w in
   C(u)` is ascending by `(hop-distance(u,w), -Jaccard(S(u),S(w)),
   pr-str(w))`; `S` is the arm's where-block support and Jaccard is omitted
   (0) for arms without a where-block. Report per-arm/per-family zero-shot
   top-1 accuracy and MRR (`mean 1/rank`) from this spatial prior, alongside
   the old seen-count predictor's zero-shot edge accuracy. The primary E2
   gate uses spatial-prior zero-shot top-1 for P1/k0 versus hybrid-only
   (paired bootstrap CI lower > 0) and seen-edge regression `<= 1 pp`; P1/k0
   remains the only gated arm, P1/k1 and P2/k0 remain secondary diagnostics,
   no best-of-three. Harness ceiling test: a topology-preserving oracle layout
   constructed with full graph knowledge (held edges included: each held-edge
   component is placed along adjacent dodeca cells at separated anchors and
   other nodes far away) must reach spatial-prior zero-shot top-1 `>= 0.9`
   over the four families (seed 1 aggregate), validating the readout metric
   independently of learner quality.
5. **Sequence.** Commit order: (A) default demo regression fix + test ->
   (B) this amendment text -> (C) failing harness/learner tests -> (D)
   spectral learner and benchmark fixes -> (E) rerun E1/E2 -> (F) report.
   E3-E5 remain gated on valid E1/E2 review; S1b/S2/S3 remain separate paths.

### S1c: emergent regions (design only; pre-registration values deferred to the S1c amendment; no implementation)

**Motivation (cortical principle).** The neocortex is a uniform substrate that
partitions into communicating regions according to what inputs/outputs they
are connected to (eyes -> vision, ears -> hearing, region-to-region -> higher
cognition). Regions create locality (less global computation) and abstraction
(a group of cells models one input signal and produces a signal other regions
consume; higher regions receive signals from lower ones). Sensor grounding and
evaluation labels are supplied; internal boundaries, local models, outputs,
and inter-region hierarchy are learned. The goal is the same principle in
Holon, not from hand-written adapters or ontologies.

**What exists today (honest state).** Holon has generic learning elements
(SP columns, TM cells, readouts, lattice nodes, experts); micro-scale
partitioning via SP topology/local inhibition; context-based partitioning via
unified scopes and controller active-set routing; and a lattice hierarchy
hand-built by ontology. Missing are regions that form from connectivity, run
local models, and publish consumable signals; all features are flattened into
one vector for a single policy/critic, and the Doom adapter hand-codes the
per-modality front-end.

**Mechanism (on top of the S1b experience-driven map).**
1. **Input channels attach at places.** A modality's bits enter through
   anchored positions supplied via the existing `:coordinates`/`:groups` hint
   channels. Anchors are optional scaffolding for normal runs; mixed-input
   runs withhold channel identities and modality-aligned anchors so region
   formation must discover structure from input statistics alone.
2. **Regions form as contiguous clusters on the layout.** Coarse dodeca cells
   with high internal and low external affinity are found by clustering the
   layout and revised online as experience accumulates; there is no hand
   assignment. Region discovery may not use channel names, modality identity,
   or pre-placed Doom regions as construction rules.
3. **Each column runs a local model; a region is a group of columns whose
   outputs are aggregated into one region-output signal.** The elementary unit
   is the cortical column: one SP+TM circuit (or one local-model instance)
   over a slice of input/provenance bits, with stable column IDs on the map.
   A region is a connectivity cluster of columns (co-located on the map /
   affinity community), NOT one big column. Compute and learning scale with
   column/region size.
4. **Columns publish outputs, regions aggregate them, and provenance is
   recorded.** Predictive cells, burst/surprise and readout are packaged as
   sparse region-output signals placed on the map at the region centroid;
   provenance records which raw inputs/lower-region outputs fed each column.
   Hierarchy follows the explicit rule below, not a heuristic "mostly outputs"
   label.
5. **The learning rule is modality-agnostic.** Specialization is a property
   of the input, not the region; any region can learn whichever input signal
   it is connected to.
6. **The policy/critic consume region outputs** (abstract, compact) instead
   of the raw flat vector; controller routing remains the inter-region
   communication mechanism.

**Explicit hierarchy rule.** Raw-input regions are level 0. A level `r+1`
region consumes lower-level outputs with at least one input from level `r`.
Hierarchy level is derived from provenance DAG depth, not from the fraction of
inputs that are region outputs. Provenance cycles are represented explicitly
as recurrent groups (same-level/feedback edges), NOT labeled as hierarchical
growth. Recurrent communication is kept distinct from the hierarchy metric
(e.g. hierarchy depth/level is computed on the acyclic provenance edges only;
cycle membership and recurrent message counts are reported separately).

**Column/region identity and output contract (mandatory prerequisite).** The S1c
amendment is blocked until this contract exists in a reviewed amendment and
tests cover every rule below; downstream stability is the main prerequisite,
not a detail. The contract must define:
- **Stable column IDs and region IDs across address changes.** Both column
  IDs and region IDs are stable, never-reused identifiers allocated at birth
  (monotonic counters). Columns and regions keep their IDs when centroids or
  addresses move, member features re-address under layout churn, or local
  models train; cells are addressed relative to their column so cell-level
  movement does not churn downstream weights. Column/region ID -> record
  mappings are versioned and checkpointed.
- **Split/merge/birth/death semantics (column and region).** Explicit
  deterministic rules and hysteresis thresholds for: birth (new contiguous
  column cluster / persistent novelty), death (no active features/inputs for a
  frozen age), split (which child column(s)/region inherits the parent ID and
  which get new IDs), and merge (which IDs survive and what happens to retired
  IDs). Temporary
  threshold-crossing events may not churn IDs without hysteresis.
- **Output weights across split/merge.** State whether published-region output
  weights/readout heads survive split/merge and exactly how they transfer: no
  silent loss or mutation; e.g. surviving region retains weights, new child
  receives a defined copy/reset, merge combines only by a documented rule
  (sum/normalize or retain survivor) with retired ID's weights archived; all
  transfers emit explicit remap events.
- **Region-output code-space ownership and collision handling.** Each region
  owns a defined slice of the region-output code space; allocation,
  reallocation, retirement and collision handling are versioned. A collision
  or reallocation bumps the output epoch and cannot silently overwrite another
  region's code-space.
- **Downstream consumer update policy.** Policy/critic/downstream regions may
  update only at committed region-map epochs (after birth/split/merge/death
  and code-space remaps freeze), never mid-repartition or during an in-flight
  address move; their update bounds/gating and remap-aware optimizer state are
  specified.
- **Version/epoch behavior and checkpoint restoration.** Region-map version,
  output epoch and per-region versions are defined; checkpoints include
  region records, IDs, code-space allocator, provenance links, remap history
  and consumer state. Restoration must either reproduce the exact epoch or
  apply an explicit versioned remap; silent checkpoint/epoch mismatch is an
  error.
- **Centroid placement of region outputs.** Output features are placed at the
  normalized affinity-weighted centroid of active member positions (coarse
  cell at current resolution); dispersed regions whose centroid norm is near
  zero use the deterministic medoid member cell (tie lowest unsigned cell id);
  occupied addresses use the unique-address rule with deterministic region-ID
  tie-break; collisions and displacements are recorded. Placement updates are
  committed only at region-map epochs.

**Doom mapping (evaluation references only).** The names heading region,
vision region, homeostatic region and task region are EVALUATION REFERENCES
ONLY, not construction rules or hand-assigned regions. In S1c core, a heading
region is evaluated from observed bearings without path integration; learned
heading/path integration belongs to S2 and is evaluated after S2 against the
calibrated tracker only as a reference, never as a supervised training target
(the learned region must not imitate the hand-written adapter). A vision
region models entity appearance/motion, a homeostatic region models
health/ammo, and a task region consumes their outputs to drive the policy.

**Evaluation (to pre-register in the S1c amendment).**
(a) **Region/column formation and selectivity**: report a column/region x modality
selectivity matrix across several channel->region assignments showing
simultaneous specialization (not merely that one region can learn one
modality); controls: shuffled anchors, random anchors, frozen regions, random
layout, mixed-channel inputs (no channel identities or modality-aligned
anchors), and a stationary-input false-repartition control. The same uniform
network under different assignments and a shuffled-assignment control must
show any region learns whichever input it is connected to, and mixed-input
runs must discover structure without channel identities.
(b) **Abstraction**: matched conditions — same trajectories and held-out
split, same decoder class/capacity, no supervised use of heading/bearing to
train region representations; held-out linear probes for region outputs and
raw features; higher-region outputs decode task variables (enemy bearing,
heading) better than raw features and the policy on region outputs matches or
beats the flat baseline at lower cost (paired seeds, same gates as earlier
Doom rounds).
(c) **Locality**: compare against a flat baseline with matched total
features, parameters and capacity; report active local models, weight-update
count, wiring/message count, peak memory, and median/p99 latency (a task
region consuming every output can still centralize compute — measure it).
(d) **Adaptation**: distinguish useful rewiring from instability — false
splits/merges under stationary input, events-to-recovery after a defined
change, column identity and region identity persistence, downstream
prediction accuracy across re-partitioning.
(e) **Direct affinity-community reference implementation**: cluster the
input/provenance affinity graph directly, run the same generic local model in
every region, and publish the same region-output schema; compare direct
clustering with clustering the S1b spatial map. This separates the value of
emergent regions from any extra value of the spatial embedding and gives a
simpler oracle for debugging identity, routing and downstream stability.
(f) **Latency/memory budgets unchanged** (`<= 2 ms / 5 ms` with regions on).

**Tests first (S1c).** Region/column formation determinism and stability under layout
churn; every rule of the column/region identity/output contract (column and
region ID persistence,
split/merge/birth/death, weight transfer, code-space ownership/collisions,
consumer update epochs, version/checkpoint restoration, centroid/dispersed/
occupied placement); channel anchoring and mixed-input discovery; shuffled/
random-anchor and shuffled-assignment controls; region-local model isolation
(updates touch only region features); region-output placement and provenance;
explicit hierarchy/recurrent-cycle rule; direct affinity-community reference
parity; stationary false-repartition control; matched-capacity locality and
probe controls; off-path bit-identical.

**Staging.** (1) complete and review valid S1/E1/E2 results; (2) implement S1b
and establish layout stability under E6; (3) pre-register S1c core with the
direct-community reference; (4) prove region identity, locality, rewiring and
stable downstream consumption; (5) run S2 path integration; (6) evaluate S1c
learned Doom regions against the tracker reference; (7) S3 unchanged behind
outcome-independent critic evaluation.

**Open questions to settle in the S1c amendment.** Region count/size control
and clustering thresholds/hysteresis, concrete region-output code-space
capacity/allocator parameters and weight-transfer normalization, routing
policy between regions, and direct affinity-community clustering method/
parameters. **Bottom line: the S1c amendment is not ready until the
region-identity/output contract and the direct-clustering control exist.**
### S1 E2 redesign amendment (before second E2 rerun; E1 unchanged)

The spectral-learner run at `aa5134c`/`3891688` is accepted: E1 passes both
gates; E2 still fails because the benchmark's held-out edges are
uninferable from the training graph (ring/tree endpoints disconnected;
torus/clusters dominated by closer unseen candidates) and its mod-4 `:groups`
hint pulls arbitrary nodes together. This amendment changes only the E2
benchmark/harness and readout comparison; E1 stays as-is (its datasets are not
touched), and E3-E5 remain gated.

1. **Inferable E2 families and redundant relations (tree dropped).** Drop the
   binary-tree zero-shot family: an unobserved tree edge is genuinely
   uninferable from remaining tree edges. E2 zero-shot families are:
   - **ring n=16**: base first-neighbour cycle edges weight 1.0; redundant
     second-neighbour relations `i<->i+2` weight 0.5; hold out every 4th
     canonical base edge (4 held pairs; 8 directed zero-shot edges).
   - **torus 4x4**: base horizontal/vertical torus edges weight 1.0; redundant
     diagonal relations `(r,c)<->(r+1,c+1)` and
     `(r,c)<->(r+1,c-1)` mod 4 weight 0.5; hold out every 5th canonical base
     edge (7 held pairs; 14 directed zero-shot edges).
   - **clusters n=15**: base three 5-cycle clusters (0-4, 5-9, 10-14) plus
     connector triangle `0-5, 5-10, 0-10` weight 1.0; redundant 2-step links
     within each cluster `i<->i+2` around the 5-cycle weight 0.5 (so each
     cluster's hint relations form a 5-clique); hold out every 5th canonical
     base edge (4 held pairs; 8 directed zero-shot edges).
   Training walks remain seeded random walks over the **base graph minus held
   edges** (component restarts + coverage paths, all nodes visited, held edges
   never traversed); redundant relations and held edges are hint-only/absent
   from training. Training hints = non-held base relations weight 1.0 +
   redundant relations weight 0.5; full hints (oracle) = all base + redundant.
   No-info hints = non-held base relations weight 1.0 only. Test must assert
   every held edge has finite training-graph distance exactly 2 in the
   augmented training hint graph (non-held base + redundant; held absent).
2. **Remove arbitrary mod-4 `:groups` hint.** The old mod-4 grouping pulled
   every 4th node together regardless of graph adjacency and is removed
   entirely from E2 hints/full-hints/no-info-hints. E2 layout hints use
   structural graph relations only (plus temporal walk stream); document this
   removal.
3. **Zero-shot metric (MRR + hit@3/hit@5).** For each directed held edge
   `(u,v)` with both endpoints visited, unseen candidates are
   `C(u) = {w != u : c(u,w)=0}` (training transition count `c`), ranked by
   `(hop-distance(u,w), -Jaccard(S(u),S(w)), pr-str(w))` as before; report
   **MRR** (`mean 1/rank`), **hit@3**, **hit@5**, and keep top-1 reported.
   Primary gated metric is all-candidate **MRR**. Also report a
   **graph-distance-matched** subset: define training-graph distance on the
   unweighted augmented training hint graph (non-held base + redundant, held
   absent); for each held edge `(u,v)` let `d = dist_train(u,v)` (=2 by
   construction) and `C_matched(u,v) = {w in C(u) : dist_train(u,w) = d}`;
   rank `v` within `C_matched` by the same prior and report MRR/hit@3/hit@5.
   This prevents a closer diagonal candidate from penalising a held edge of
   the same structural-inference distance.
4. **Oracle ceiling and NO-INFORMATION control.** Oracle layout (topology
   preserving constructed with held edges included) must achieve spatial-prior
   all-candidate MRR `>= 0.9` and hit@3 `>= 0.9` over the three families (seed
   1 aggregate); matched-subset ceiling is reported too. No-information
   control arm `no-info-p1-k0` trains the layout with `:no-info-hints` (no
   redundant relations) and same temporal steps; over all 5 seeds x 3 families
   its all-candidate MRR must be near analytic uniform chance
   `mean(H_{|C(u)|}/|C(u)|)` within `+0.10`, and hit@3 within `+0.10` of
   analytic chance `mean(min(3,|C(u)|)/|C(u)|)` (same tolerance on matched
   subset), proving the metric measures inference from structure.
5. **Like-for-like seen-edge gate.** Seen-edge accuracy for all arms is
   computed with the count-only next-token predictor
   `argmax_{w : c(u,w)>0} c(u,w)` (ties lexicographic token id), unchanged by
   where support or layout; the 1pp seen-edge regression gate compares
   hybrid-only vs P1/k0 like-for-like (same training counts). Spatial-prior
   seen-edge top-1/MRR may be reported as diagnostic only, not gated.
6. **Arms and gates.** Keep hybrid-only, primary P1/k0 only, P1/k1, P2/k0,
   random P1/k0, scrambled P1/k0, temporal-only P1/k0, hints-only P1/k0, plus
   `no-info-p1-k0`; keep all controls, no best-of-three, paired-seed bootstrap
   (10,000 resamples seed 20261217, 5 seed clusters, percentile 95% CI).
   Primary gate: P1/k0 beats hybrid-only on all-candidate spatial-prior MRR
   with CI lower >0 and count-predictor seen-edge regression <=1pp.
7. **Sequence.** Amendment text -> failing harness tests (inferable training
   distances exactly 2, dropped tree/no groups, no-information control near
   chance, oracle ceiling on MRR/hit@3, like-for-like seen predictor) ->
   harness fixes -> rerun E2 only (E1 artifacts unchanged) -> report.

### Deferred integration backlog (after S1b/S1c infrastructure)

Design only; no implementation now. Each item requires its own
pre-registration amendment before code, and none may start while S1's E2
validation is open. Implementation waits until S1b/S1c infrastructure exists
and the item's amendment is reviewed. Current priority stays: E2 redesign
amendment/tests/rerun for valid S1 evaluation.

1. **Uncertainty-aware where.** Replace binary where-bits with a lattice
   posterior over coarse cells (per-cell Gamma/Beta rate posteriors updated
   from observations, or the lattice node's predictive distribution over
   location bins); the where input becomes posterior weights/confidence
   instead of presence bits. Prerequisites: S1c region/local-model
   infrastructure + lattice nodes. Stage: S1c. Evaluation: calibration of the
   location posterior (Brier/PIT), downstream E1/E2/D2 comparisons vs binary
   where-block.
2. **Spatial adjacency as lattice prior structure.** Dodeca adjacency (parent
   chain + neighbour deltas) defines the candidate `:neighbor`/`:parent`
   source sets for lattice links and the bottom-up pooling order
   (res L -> L-1 -> ...), instead of/alongside the ontology levels.
   Prerequisites: online map (S1b) + lattice model. Stage: S1c. Evaluation:
   link-recovery quality and locality (candidate count, wall time) vs
   ontology-only structure; no regression on parity scenarios.
3. **Bayesian track association in the Doom spatial tracker.** Replace the
   nearest-position radius with a posterior over track identities (Gamma/Beta
   or Gaussian-Gamma over position/confidence; association probability =
   posterior odds vs new track), so occlusion/reappearance decisions carry
   confidence. Prerequisites: S1 tracker + S2 translation for accurate
   predictions. Stage: S2/tracker v2. Evaluation: identity-persistence rate
   and path-integration error vs the current heuristic, paired over seeds; no
   regression on defend/basic.
4. **Event-driven online map.** Implement S1b's experience-driven
   attraction/repulsion as an event-driven/native kernel in the same form as
   `holon.spiking/spike-accumulate` (integer/3-vector pair updates,
   bitwise/sparse-friendly), with an interpreted reference and equality tests.
   Prerequisites: validated S1b online rule (pre-registration values frozen
   first). Stage: S1b implementation. Evaluation: latency/memory budget with
   native vs interpreted; exact numeric equality.
5. **Evaluation requirement for any future where-block A/B.** Any future
   where-block A/B test must include a same-width random-bits control and a
   heading-only control to separate added capacity/context bits from spatial
   information (E4 controls showed no spatial-specific attribution).

### S1 E2 readout integration amendment (before E2-only rerun)

The E2 redesign rerun at `8013035` is accepted as a valid negative for the
readout as written, but its primary gate was vacuous: ranking by
`(hop-distance, -Jaccard, id)` made hop distance primary and where-block
Jaccard only a tiebreaker among candidates at identical integer hop distance.
Because hybrid-only and P1/k0 shared the same layout, their rankings and all
metrics were identical (`.2814/.4000/.6821/.5178`), so the P1/k0 vs
hybrid-only contrast was identically zero by construction. The previous E2
failure is therefore **not evidence about the where-block**. The signal
itself is real (hints-only-P1/k0 MRR `.314` / hit@3 `.542` / matched `.639`
vs chance `.246/.233/.482`), and source-weight dilution by equal fixed
weights is an S1b online source-weighting item, not a gate change.

1. **Joint spatial-prior score.** For candidate `w != u` in the unseen
   candidate set `C(u) = {w : c(u,w)=0}`, use:
   `score(u,w) = 2.0 * Jaccard(S(u), S(w)) - hop(u,w)` (higher is better;
   tie lexicographic token id). For hybrid-only there is no where-block
   support so `Jaccard = 0` and it ranks by `-hop`; P1/k0 gains `+2.0` for a
   same-coarse-cell candidate (Jaccard of binary where supports), allowing
   where-block structure to affect ranking even when hop distances differ.
   Rank all unseen candidates by this score; compute the matched-distance
   subset ranks under the same score. Report the old hop-first ranking
   (diagnostic: lower hop distance first, lexicographic id tie-break, no where
   term) alongside the new joint score; note that the prior `[hop, -Jaccard,
   id]` tiebreak changed no real ranking, so hop-first diagnostic values match
   the previous run.
2. **Failing harness tests first.**
   (a) Equal-hop constructed case: a where-sharing candidate must outrank a
       non-sharing one under the new joint score and must NOT outrank it under
       the old hop-first diagnostic key (equal hop, lexicographic id), and a
       one-hop-farther where-sharing candidate must beat a closer non-sharing
       candidate under the joint score while losing under hop-first (documents
       the vacuity).
   (b) Non-degeneracy on a real E2 dataset: P1/k0 ranking differs from
       hybrid-only and the P1/k0 - hybrid-only MRR contrast is not identically
       zero (or at minimum metrics differ), proving the where-block can affect
       the gate.
   (c) Oracle ceiling still `>= 0.9` all-candidate MRR and hit@3 under the
       new joint score.
   (d) No-information control (`no-info-p1-k0`) still within `+0.10` of
       analytic uniform chance under the new joint score (MRR/hit@3; matched
       subset too).
3. **Unchanged protocol.** Keep families (ring16/torus4x4/clusters15),
   redundant hints, held-out exclusion, MRR + hit@3/hit@5 primary metric,
   matched-distance subset, all controls, count-only seen-edge gate unchanged
   by where support, paired bootstrap (10,000 resamples seed 20261217), and P1/k0 as the only gated primary arm. Report
   hints-only-p1-k0 as the source ablation diagnostic; do not promote it to
   primary. Add a diagnostic for old hop-first ranking in metrics/rows.
4. **Sequence.** Amendment text -> failing harness tests -> score fix ->
   E2-only rerun (E1 artifacts unchanged) -> report. E3-E5 remain gated on
   valid E1/E2 review.


### S1 E2 verdict and layout-validation reframing amendment (before E3-E5)

**Verdict on `aed1518`: accepted as a valid negative for the where-block
spatial-prior gate, which is structurally uninformative and is retired.** The
where-block Jaccard and hop distance are derived from the SAME layout (coarse-
cell membership is a coarse-graining of proximity). On the seed 1 families
the held successor never shares a coarse cell with its source
(v-shares-cell 0 for ring/torus/clusters), and wherever a where-sharing
candidate exists it is already nearer than the remote held successor, so the
+2 Jaccard boost never crosses the held successor's rank (combined hop MRR ==
combined joint MRR exactly; hints-only too). Any score on (hop, Jaccard-of-
same-layout) cannot let the where-block beat the same layout without it. The
E2 where-block spatial-prior gate is retired; do not iterate it again.

Keep the positive results: harness tests added and green (equal-hop
where-sharing, one-hop vacuity, real-dataset non-degeneracy, oracle >=0.9,
no-info near chance); controls pass (no-info MRR .1489 / hit@3 .0333 below
chance .2463 / .2333; scrambled .1422/.025; random .2637/.1905; oracle
.9667/1.0; seen-edge gate like-for-like PASS). The layout itself carries
zero-shot structure: hints-only-p1-k0 MRR .3140 / hit@3 .5417 / matched
.6393 vs chance .2463/.2333/.4819, and combined p1-k0 .2814/.4000 beats
chance. Combined is diluted by fixed equal source weights (hints-only >
combined): an S1b online source-weighting item, not a gate change.

1. **E2 primary claim = layout/association validation.** Primary metric is
   the hints-only layout arm (`hints-only-p1-k0`) zero-shot MRR, hit@3 and
   matched-distance MRR versus controls (`random-p1-k0`, `scrambled-p1-k0`,
   `no-info-p1-k0`), with paired-seed bootstrap over the 5 seeds x 3 families
   (per-seed mean across families; 10,000 resamples seed 20261217, 5 paired
   seed clusters, percentile 95% CI). Gate: all nine contrasts (three metrics
   x three controls) must have CI lower > 0; keep seen-edge like-for-like
   count-only regression <= 1pp gate. Combined arm is reported as a
   source-weight diagnostic; P1/k0/hybrid-only where-block contrast is retired
   diagnostic and does NOT gate. Harness tests first for contrast computations
   (CI lo > 0 for hints-only vs each control on MRR/hit@3/matched).
2. **Where-block-as-input-feature test moves to E4.** D2 agent A/B (baseline
   vs +where-block, plus egocentric-only and shuffled tracker controls): there
   the where-block enters a learner (TM/readout/policy/critic) that has no
   direct hop access, so the contrast is meaningful. Optional E2b later with
   the actual hybrid/TM readout consuming where bits (A3 option) - not now.
3. **Proceed condition.** If E2 layout validation passes (all nine CIs exclude
   0 and seen-edge gate passes), proceed to E3 (single-repository case study)
   and E4 (Doom orientation/tracking) + E5 budgets; E3/E4 pre-registrations as
   already amended. No defaults change; no critic/credit claims.
4. **Sequence.** This erratum/reframing amendment + S1c clarification text ->
   failing tests (contrast computations) -> runner/report updates -> E2-only
   rerun (E1 artifacts unchanged) -> report.

### S1 E3 final pre-registration (single-repository case study, before E3 run)

E3 is strictly a single-repository case study (`holon@567f563`,
`src/holon/**/*.clj`); no generalization claim to other codebases. Snapshot
fixture: `bench/fixtures/holon_567f563_src_holon.edn` (43 files, sha256
`9b2ca554839fc70320cd1eee408cd9cd4d8090307d17d6d2a2aa31ee1c7bba82`).
`tree-sitter-jolt` is not available in the local checkout or fetchable; no
third-party dependency/licence is added, and the harness uses a deterministic
static snapshot parser over the committed fixture (ids/calls frozen in that
fixture). This limitation is reported with E3 results.

1. **Dataset/graph.** Ids = namespace-qualified `defn`/`defn-` symbols
   (first definition on duplicate). Calls = directed in-snapshot var
   references from definition forms (comments/strings ignored), canonicalised
   to unordered pairs for affinity/exclusion. Hints `:relations` = non-held
   calls weight 1.0; `:groups` = namespace membership; `:hierarchy` =
   namespace -> vars. Held-out edges are selected deterministically from
   sorted canonical calls by greedy witness selection with target
   `floor(|calls|/5)` = 339: an edge is held only if a length-2-3 alternate
   witness path exists using edges not already held or reserved as witness
   edges, and those witness edges are permanently excluded from held
   selection (so every held edge keeps a non-held alternate path in the final
   training graph). Actual frozen selection: 313 canonical held edges, 326
   directed held call edges, training distances {2: 245, 3: 68}. Held edges
   are removed from `:relations` hints AND never traversed by the DFS
   stream; held pairs are also zeroed from all training affinities via
   `eval-training-data` (groups/hierarchy included); same exclusion for
   random/scrambled controls. Temporal stream = static DFS from sorted entry
   points (vars with no incoming non-held directed calls, plus remaining
   sorted components), seeded tie-breaks (seeds 1-5), backtracking walk
   covering all 681 functions; dynamic traces out of scope.
2. **Evaluation seeds and arms.** Seeds 1-5 vary DFS tie-break order, random
   layout seed and scrambled-hints seed; held snapshot fixed. Arms = sources
   temporal-only / hints-only / combined / random / scrambled x where-block
   off / P1/k0 (`where-block` P1/k0 appended for predictor ranking); plus
   `no-info` (diagonal-only layout with no hints/temporal information) and
   `oracle-full-hints` (relations = all calls including held, groups/hierarchy,
   for ceiling check). `combined-p1-k0` is the primary E3 association arm;
   all other arms/where variants are diagnostics (P1/k0 only where-block
   primary; no best-of-three). Single-repository case-study report with
   paired-seed bootstrap over 5 seeds (10,000 resamples seed 20261217,
   percentile 95% CI).
3. **Metrics.** (a) Held-out retrieval@10 by layout proximity: for each
   directed held call edge `(u,v)`, check callee `v` in top-10 nearest
   functions to caller `u` AND caller `u` in top-10 nearest to callee `v`
   (hop ascending, tie `pr-str id`); average over both directions. (b)
   Next-function predictor = spatial-prior ranking by
   `score = 2.0*Jaccard(S(u),S(w)) - hop(u,w)` (higher better, tie
   lexicographic; no count+where); where off uses Jaccard=0. Seen edges =
   directed call transitions traversed by DFS (training transition count >0);
   reported seen next-function top1/MRR/hit@3 by ranking true successor among
   all functions != u. Zero-shot edges = directed held call edges; unseen
   candidate set `C(u) = {w != u : c(u,w)=0}`; report MRR/hit@3/top1 and
   training-graph-distance-matched subset (candidates w with training-graph
   distance from u equal to dist_train(u,v), held distance 2-3) plus analytic
   uniform chance MRR/hit@3. (c) Layout quality: namespace purity@5 =
   mean fraction of 5 nearest layout neighbours sharing namespace;
   topographic error = 1 - Spearman rank correlation between layout hop
   distance and training-call-graph shortest-path distance over a
   deterministic 2000-pair seeded sample (seed 20261219) of unordered
   functions; report both.
4. **Controls/ceiling tests (harness tests first).** Mechanical held-out
   exclusion on the actual E3 dataset (held pairs zero in every training
   source/combined and scrambled; absent from relations hints and DFS
   transitions; every held edge inferable with training distance 2-3).
   Oracle full-hints layout ceiling: seed1 retrieval@10 `>= 0.10` and
   all-candidate zero-shot MRR `>= 0.05` (otherwise parser/metric/harness
   broken). No-information control near chance: all-candidate zero-shot MRR
   and retrieval@10 within `+0.05` of analytic uniform chance (10/680 for
   retrieval@10); random/scrambled controls reported. No adoption gate is
   asserted for this single-repo case study; all arms/controls/failures are
   reported with paired-seed CIs, and E1/E2 remain the S1 gates.
5. **E5 handoff.** E3 reports offline wall time, peak memory and per-dataset
   table bytes against `<=10 min / <=2 GB` and no M^2 tables; determinism is
   checked by exact rerun of executed E3 arms.

### S1 E4 final pre-registration (Doom orientation/tracking, before E4 run)

Official scenario files are used unchanged (no reward-mode or hyperparameter
overrides): `defend_the_center` (PRIMARY, gated), `basic` (gated),
`health_gathering` (DIAGNOSTIC-ONLY in S1 because S1 integrates heading
only, no forward translation). Seeds 1-5 x 12 episodes for agent A/B; same
D2 agent hyperparameters (attention on, TM on, scenario policy/critic/credit
unchanged); engine defaults untouched.

1. **Turn-rate calibration protocol (A10).** `health_gathering`, seed 1,
   frame-skip 4, labels/objects on, synchronous PLAYER; 12 turn decisions
   alternating `:left`/`:right` (6 each), move still, no fire. Pre-run
   harness correction (observed sidecar labels change bbox width/height
   slightly with view perspective under turns, so exact w/h equality yielded
   only n=1 valid pair): visible labels before/after are matched one-to-one
   greedily by same `:name` and smallest relative bbox-size cost
   `|1 - w2/w1| + |1 - h2/h1|`, keeping only pairs whose bearing shift sign
   matches the turn direction; the lowest-cost valid pair is used per
   decision. Bearing degrees =
   `normalize(center_x - width/2) * 45` (normalize by width/2, clamp
   [-1,1]), delta bearing = post - pre, tics = raw tic delta (or frame-skip
   4). Per-observation rate = `|delta_bearing_deg| / tics`. Fit set = valid
   observations among decisions 0-5 (first 6); validation set = valid
   observations among decisions 6-11 (held-out). Calibrated rate = median of
   fit rates (report n, left/right medians, IQR); validation error (degrees)
   = `| |observed delta bearing| - rate*tics |` over validation decisions
   (report n, MAE, median). If fit n < 4, calibration fails and tracker arms
   are NOT run with a substituted prior. Prior 1.25 deg/tic noted only, never
   assumed.
2. **Path-integration error.** Separate `health_gathering` seed 1 episode,
   same static-label turn protocol (12 alternating turns, move still), using
   the calibrated rate frozen above. For each valid before/after label pair:
   predicted post bearing = pre bearing + rate*tics for left, pre -
   rate*tics for right; path-integration error = `|predicted - observed|`
   degrees; report n, mean, median. Distance bucket observed label tracking is
   reported with the same valid pairs (predicted fixed-bucket distance vs
   observed bucket from scenario thresholds; report exact-match fraction).
3. **Identity persistence.** Synthetic occlusion/reappearance stress fixture:
   8 deterministic trials (enemy/health/ammo classes, distinct positions,
   visible pre-gap, 4-decision occlusion, reappearance at same position);
   rate = fraction where the track ID after reappearance equals the initial
   ID (n=8). Observed-label tracking from the calibration/path-integration
   raw frames: for each label signature `(:name :w :h)` with a gap >=1
   decision and reappearance in the same sidecar episode, record persistence
   of tracker track ID (n and rate reported; n may be small/zero in this
   scenario, reported honestly).
4. **Agent A/B arms and gates.** Arms: `baseline` (D2 627-bit input, no
   tracker), `where-allocentric` (tracker heading integration on, calibrated
   turn rate, where-block width 200 appended -> 827 bits), `where-egocentric`
   (same tracker with heading integration off, fixed yaw 0, 827 bits),
   `where-shuffled` (heading on, scrambled coarse-cell positions seeded
   20261219, 827 bits). All arms run `run-agent` with same hyperparameters,
   seeds 1-5 x 12 episodes; report raw mean reward, reached, mean steps,
   fire-on fraction, per-seed means and paired-seed bootstrap (10,000
   resamples seed 20261217, 5 paired seed clusters, percentile 95% CI) vs
   baseline for every arm/scenario. Primary gate is for `where-allocentric`
   vs `baseline`: no regression on every gated scenario (pooled raw mean CI
   lower > -0.3 on `defend_the_center`, > -15 on `basic`; reached >= baseline
   - 3 on both gated scenarios) AND improvement with CI lower > 0 on pooled
   raw mean on at least one gated scenario. `health_gathering` is reported but
   not gated. All arms/controls reported including failures; no best-of-three.
5. **Latency and off-path.** Latency with tracker on: `defend_the_center`,
   frame-skip 4, 1200 requested decisions, agent, full 827-bit width with
   where-block; report end-to-end median/p99 (budget median <=2 ms, p99 <=5
   ms on quiet host) and tracker overhead separately (time spent in tracker
   update per decision, median/p99). Report where-block feature-width shift
   (627 -> 827) and off-path bit-identity (tracker nil leaves 627-bit
   features/state/trajectory unchanged; existing tests plus explicit check).
6. **Tests first.** New unit tests for label-bearing conversion, calibration
   split/held-out validation and failure threshold, path-integration error,
   identity-persistence stress fixture, and off-path bit identity before E4
   runs. E4 artifacts use official scenarios unchanged; no defaults changed;
   no critic/credit claims.

### S1b pre-registration amendment (online experience-driven map + E6) — amended per review; frozen before implementation

This amendment is design-only and requires review before any S1b code. S1 is
unchanged and signed off; S1b implements the experience-driven map and E6.
Values below are frozen for S1b; no defaults or S1 artifacts change.

1. **Per-feature state and versioning.** Each tracked feature id has: unit
   3-vector position `u` (double, length 1 normalized), visit count `k`
   (init 1 at birth), quantized address `addr` (unsigned A5 cell id at fixed
   occupancy resolution `L`), per-feature address version (int, starts 0),
   birth event index, and coarse P1/P2 indices. Map state carries
   `:layout-version :holon.spatial.online/v1`, `:seed 20261219` (birth and
   repulsion RNG states derive from `:seed` and `seed+1`),
   `:address-epoch` (starts 0), stream-event counter and consolidation count.
   `holon.spatial.online` is opt-in/unvalidated for spatial-layout
   superiority; S1b-2 arms are bench-only and no default/adoption change.
   `L` is fixed at map creation using S1 `choose-resolution(n_max)` where
   `n_max` is the declared stream vocabulary including future births (E6
   families `n_max <= 32`, so `L=3`); no runtime resolution change.
   Quantization: unit vector -> `lon = atan2(y,x)` deg,
   `lat = asin(clamp(z,-1,1))` deg -> `lon-lat->cell [lon lat] L`; unique
   addresses use the S1 nearest-free-cell hop rule, tie lowest unsigned cell
   id. Address updates are buffered within a stream step and committed
   atomically at the step boundary. Global `address-epoch` increments by 1
   for each committed step in which at least one existing feature's address
   changes; per-feature address-version increments on each change; a change
   event `{epoch :id :old :new :version :reason}` is recorded. Consumers read
   only committed epochs; no silent mid-step layout mutation. Checkpoints
   persist positions, k, addresses/versions, epoch, ids, hint state,
   consolidation count, and RNG states; restoration requires exact layout
   version/epoch or errors deterministically. Repeated runs from same
   inputs/seed restore/emit bit-identical state and addresses.
2. **Hysteresis and re-addressing.** Retain the current address while the raw
   quantized target cell lies in the closed 1-hop dodeca neighbor ring of the
   current address (`hop(current, raw_target) <= 1`), margin = one cell. Only
   when `hop(current, raw_target) >= 2` (or a coordinate anchor's clamped
   target is updated by a hint change) recompute a unique address for the
   feature (nearest free cell hop distance, tie lowest unsigned cell id); commit
   the new address only if it differs from current, bump per-feature version
   and step epoch at commit. New features assign initial address at birth
   (initial birth address is not counted as churn). Address churn per 1000
   stream events = `1000 * (# post-birth feature address changes) / (# stream
   events)`, counting changes caused by online steps, hint sweeps and sleep.
3. **Event stream definition (same stream as S1).** A stream is a sequence of
   steps `S_t` (sets of active feature ids). From it generate unordered pair
   events matching S1 temporal-affinity support in chronological arrival
   order: for each current step `T` and `dt = 0..W-1` where `W=8` and
   `T-dt >= 0`, for every distinct pair `{x,y}` with `x in S_{T-dt}`,
   `y in S_T` (dt=0: unordered pairs within `S_T`), emit one event weight
   `w = 2.0` if `dt=1` else `1.0`. Deterministic order:
   `[T, dt, pr-str min(x,y), pr-str max(x,y)]` with `dt` ascending and
   `<` by `pr-str`; no duplicate pair within a `(T,dt)` batch; self-pairs
   skipped. For E6, each stream step (one active token per step) is counted
   as one "stream event" for E6 x-axes, checkpoints, change/sleep numbering,
   churn and budgets; that step's emitted pair events are its attraction
   updates (at most `W-1 = 7` pair events, one per prior window offset, plus
   `S=8` repulsion samples = at most 15 pair updates). Dynamic traces are not
   used. A separate synthetic `k=16` active-set stress step (16 active ids in
   one step) is measured and reported as a stress row gated only by O(n)
   memory (no 0.1 ms/step gate).
4. **Attraction update.** Fixed `eta0 = 0.05`, `kappa = 32`; per-feature
   `eta_a = eta0 / (1 + k_a/kappa)`. For an attraction event (pair event or
   hint event, weight `w`), compute `alpha_a = eta_a * w`,
   `alpha_b = eta_b * w` from pre-event positions and apply simultaneously:
   `u_a' = normalize(u_a + alpha_a*(u_b - u_a))`,
   `u_b' = normalize(u_b + alpha_b*(u_a - u_b))`; increment `k_a,k_b` by 1.
   Clamped coordinate anchors never move (the other endpoint still moves
   toward them); zero-norm results retain the old vector. Pair events are
   processed in the deterministic order above.
5. **Hint handling.** `:coordinates` are clamped anchors: mapping from 3D
   coordinates to a unit vector is subtract centroid of all coordinate-hinted
   ids, divide by max Euclidean radius (max(1e-12, radius)), normalize
   (zero vector -> `[1,0,0]`); anchor position is fixed and excluded from
   attraction movement, repulsion movement and sleep blending. `:relations`,
   `:groups`, `:hierarchy` become weighted attraction events using S1 source
   weights (relations 1.0, groups 0.5, hierarchy 0.5) times the S1 normalized
   channel affinity `A_s(i,j)` (computed by S1 hint-affinity semantics;
   coordinate affinity excluded from hint events); iterate sources in order
   relations, groups, hierarchy then sorted canonical pairs with positive
   weight. Hint sweeps apply at initialization, every 100 stream events, and
   immediately after a hint/relation-change event; they update positions/visit
   counts (k+1) but are not counted as stream events for x-axis/churn
   denominators.
6. **Homeostatic repulsion (fixed law).** Once per stream step after its
   attraction events, draw exactly `S=8` unordered feature pairs from all
   currently tracked ids via independent RNG `rep-rng` seeded `20261220`
   (uniform `next-int!` draws, canonical sorted pair; duplicate samples
   allowed; skip if <2 features). Skip any pair containing a clamped
   coordinate anchor, any pair directly related by current `:relations`, in
   the same `:groups` group, or in the same `:hierarchy` tree. If pair cosine
   `dot(u_x,u_y) > cos(60 deg) = 0.5` (near), apply symmetric repulsion using
   fixed `eta_rep = 0.005` and pre-event positions:
   `u_x' = normalize(u_x + eta_rep*(u_x - u_y))`,
   `u_y' = normalize(u_y + eta_rep*(u_y - u_x))`; do not change `k`.
   Fixed constants: `S=8`, `theta_rep=60 deg`, `eta_rep=0.005`, `rep-rng`
   seed `20261220`.
7. **New-feature birth.** At first stream occurrence of an untracked id: if
   it has a `:coordinates` hint, assign clamped anchor position; otherwise
   birth context = distinct already-tracked ids active in the current step
   and preceding `W-1` steps (exclude the new id); centroid `c` = normalized
   sum of their unit positions (fallback `[0,0,0]` if empty/zero); seeded
   jitter `j` = three independent N(0, 0.05^2) draws from `birth-rng` seeded
   `20261219` (Box-Muller), `u_new = normalize(c + j)` (zero -> `[1,0,0]`);
   `k_new=1`; quantize/unique-address immediately at step commit. No
   coordinate leakage into non-coordinate features.
8. **Affinity accumulator and consolidation ("sleep").** Maintain O(n)
   symmetric sparse accumulators capped at **8 partners per feature**
   (`affinity-degree-cap=8`; when adding an edge makes a node exceed 8, evict
   the incident edge with smallest accumulated weight, tie lexicographically
   largest partner id, from both endpoints). Accumulate temporal attraction
   event weights and hint-event weights into this graph. Sleep trigger: every
   **500 stream events** (including event 500,1000,1500,2000) and once after
   the final event if not already triggered. At sleep: build normalized batch
   affinity `A_batch` from the top-8 accumulated event graph plus current
   hint affinities relations/groups/hierarchy with S1 source weights
   (coordinates excluded; diagonal 1; max-normalized as S1), compute S1 batch
   learner target unit positions `u_batch_i` via S1 spectral eigenmap
   placement (S1's consolidation/batch step; diffusion+SOM remains optional),
   then anchor-blend non-coordinate features:
   `u_i <- normalize((1 - lambda_sleep)*u_i + lambda_sleep*u_batch_i)` with
   fixed `lambda_sleep = 0.25`; clamped anchors unchanged; k unchanged.
   Re-quantize all features with hysteresis/unique-address rule and commit one
   epoch if any address changes. Sleep update is not a stream event and is
   reported separately and amortized in budget. E6 family `n_max` values:
   ring32-rewire 32, torus4x4-new-items 20, clusters15-rewire 15,
   coords24-move 24 (all <=32, so batch/sleep size <=32). Event/sleep order:
   events are numbered 1..2000; at event 1000 process event 1000 under the
   pre-change graph/hints, commit, record checkpoint 1000, then apply the
   change event plus hint sweep, then run the sleep scheduled at 1000 using
   updated hints/accumulated events before event 1001. At other multiples of
   500 (500,1500,2000) process the event, run sleep, then record the
   checkpoint.
9. **Budgets, memory, determinism.** Target online step cost **<=0.1 ms per
   E6 stream step (one active token per step; <=7 pair events + 8 repulsion
   samples)** on a quiet host (median and mean; sleep sweep reported
   separately plus amortized). A separate `k=16` active-set stress row reports
   runtime and must satisfy O(n) memory/no M^2 tables but is not gated by the
   0.1 ms target. Memory **O(n)** (positions/k/address/versions plus capped
   8n affinity accumulator plus input hints; no M^2 hop tables). Global seed
   `20261219`; `birth-rng` `20261219`, `rep-rng` `20261220`; no wall-clock
   dependence; repeated runs bit-identical.
10. **E6 protocol.** Synthetic streams use the same graph families as E1/E2
    plus a hinted-coordinate family; seeds 1-5; each stream has 2000 stream
    events with a defined change at event 1000:
    - `ring32-rewire`: E1 ring32 full first+second hints/walk; at event 1000
      deterministically rewire 4 canonical first-neighbour edges (replace
      indices 0,8,16,24 with edges to +5 steps forward while avoiding
      duplicates/self) and update hints.
    - `torus4x4-new-items`: E2 torus4x4 base+diagonal hints/walk; at event
      1000 add 4 new tokens connected by 2 deterministic edges each to
      existing torus nodes (`n_max=20`), include them in hints/stream.
    - `clusters15-rewire`: E2 clusters15 base+redundant hints/walk; at event
      1000 rewire 2 connector/chord edges deterministically.
    - `coords24-move`: 24-node hinted-coordinate path/ring graph (needed so
      the fixed 96 unique non-edge negative set exists; pre-run correction
      from the 12-node draft); at event 1000 move two coordinate anchors by
      fixed `[+1,0,0]` offsets and update coordinate hints.
    Held-out edge set H: define `G_union` per family/seed as the union of
    relation edges over pre- and post-change graphs, excluding edges added by
    the change event itself and excluding edges incident to new items added by
    the change event; H = every 5th canonical edge of that remaining old-edge
    set (sorted by pr-str), i.e. for these changes every 5th canonical edge of
    initial G0. H is absent from hints and stream at all times (E6 stream
    walks never traverse H edges and the E6 harness filters any within-window
    co-occurrence pair in H from attraction events/accumulator; graph-family
    hints relations exclude H; coords24-move is reported separately) and H is
    used for E2-style zero-shot metrics at every checkpoint. `coords24-move` encodes
    proximity directly in coordinates; it is reported separately as the
    coordinate-tracking/adaptation family and is NOT pooled into adoption
    criteria (a)/(b), which are pooled/evaluated over graph families
    ring32-rewire, torus4x4-new-items, clusters15-rewire only. Arms: `online` (full rule),
    `batch-end` (S1 batch eigenmap on final top-8 event graph + final hints,
    quantized at end only), `frozen-layout` (S1 batch layout on baseline hints
    + first 100 events, quantized, frozen positions/addresses afterward; new
    items born once and frozen), `random-init` (all n_max ids initialized
    uniform random unit vectors from seed at start, anchors clamped, same
    online rule without birth), `no-repulsion` (online with eta_rep=0),
    `no-hysteresis` (online with hysteresis margin 0: re-address on any raw
    cell change). Seeds paired across arms; 10,000 resample bootstrap seed
    20261217, percentile 95% CI.
    Metrics: learning-curve checkpoints at stream events
    `[100,200,400,600,800,1000,1050,1100,1200,1300,1400,1500,1600,1800,2000]`:
    E1-style association AUC on current relation graph G edges vs a fixed
    set of **unique seeded random non-edge pairs** of `G_union` (excluding
    G_union edges and H; target 96 pairs, or all available non-edge pairs
    when fewer than 96 exist — pre-run correction: torus old G_union has 56
    and clusters15 has 72 available non-edge pairs — sampled once per
    family/seed before the stream using RNG seed `(+ 20261219 seed)`, two uniform draws with
    rejection per pair, canonical sorted pairs, stored sorted by pr-str, used
    unchanged at every checkpoint; tie-aware mid-rank hop proximity of
    current quantized addresses), E2-style zero-shot MRR/hit@3/matched-subset on held-out H by
    hop distance (no where-block), analytic chance; events-to-recovery after
    event 1000 = first checkpoint where online AUC on post-change G is within
    `0.05` absolute of final `batch-end` AUC on post-change G and remains
    there through event 2000 (censored at 1000 events after change); identity
    persistence = fraction of born IDs retained to end (must be 1.0);
    address persistence = fraction of feature-epoch intervals with unchanged
    address; churn per 1000 events as defined above; collapse diagnostic =
    mean pairwise cosine at end and occupied coarse-cell count; learning
    curve/recovery/churn reported per family and seed.
    **Pre-registered adoption criteria for S1b (all required, else no default
    change):** (a) end-of-stream non-inferiority/beat: pooled paired-seed
    bootstrap lower bound (online - batch-end) > -0.02 on both E1 association
    AUC and E2 zero-shot MRR; (b) recovery: online recovers within <=500
    events after change on every family/seed, median <=500, and frozen-layout
    is censored (>1000) on at least 3 of 4 families; (c) bounded churn:
    online mean address churn <=100 per 1000 events on every family and mean
    address persistence >=0.99, while no-hysteresis churn >=2x online on every
    family (if this control separation fails because raw cell changes are
    rare, report the measured churn and mark the hysteresis benefit
    unsupported; the adoption rule is unchanged); (d) collapse control:
    no-repulsion end mean pairwise cosine >= online+0.20 and occupied coarse
    cells <=50% of online; (e) all controls and failures reported; no
    critic/credit claims. Pooling: criteria (a)/(b) evaluate graph families
    ring32-rewire/torus4x4-new-items/clusters15-rewire only; coords24-move is
    reported separately. Criteria (c)-(e) report all families with graph-family
    summaries driving adoption.
11. **Tests first for S1b implementation (before any S1b run).**
    Deterministic event ordering/weights; attraction eta decay and symmetric
    normalization; clamped coordinate anchors/hint events/weights; birth
    centroid+jitter+unique address; repulsion sampling/seeding/non-related
    skip/threshold; hysteresis 1-hop retention vs >=2-hop re-address; unique
    address/occupancy/collision; address epoch/version/atomic commit;
    persistence/checkpoint restore exact and version mismatch error; capped
    top-8 accumulator eviction; sleep trigger/blend/anchor regularization/
    epoch; order-independent determinism & repeated-run exactness; churn per
    1000 events; E6 fixtures/change events; E6 learning curve/AUC/MRR/
    recovery/identity/churn/collapse metrics; controls behavior; latency
    <=0.1 ms/E6 singleton-active stream step, separate k=16 stress row runtime
    measurement, and O(n) memory/no M^2 tables.

### S1b-2 amendment (E6 redesign + two mechanism arms) — design/pre-registration only; no implementation before review

**Status update (2026-12-19, scope-change amendment holon-1l7.8):** the S1b-2
WIP implementation/tests were later landed as a stopped preflight baseline
(`04333ce`, preflight artifact
`demos/doom/results/spatial-s1b2/e6-preflight.edn`) and **not adopted**:
preflight failed 15/15, full E6 was not run, no defaults changed.
`holon.spatial.online` is explicitly opt-in/unvalidated for spatial-layout
superiority, S1b-2a/2b arms are bench-only, direct-affinity regions are the
active C1/C2 path, and `P-S1b2` is paused (reopening criteria and root-cause/
redesign notes in `docs/SPATIAL-RESULTS.md`,
`docs/S1C-SCOPE-AMENDMENT-S1B2-PAUSED.md`, and `docs/S1C-CONTRACT.md`
§1.3/§7.4). The frozen pre-registration text below is unchanged.

This amendment is design-only. S1b implementation at `43022e2` is accepted
as a valid negative and is not changed or adopted by this text. No code or
run starts until this amendment is reviewed. All other S1b pre-registered
values and criteria remain frozen except the explicit changes below.

1. **Larger structural change events + discriminating recovery harness.**
   E6 change events at event 1000 are enlarged deterministically:
   - `ring32-rewire`: rewire 8 canonical first-neighbour edges at sorted
     first-neighbour indices `[0,4,8,12,16,20,24,28]`, replacing `(i,i+1)`
     with `(i,i+5 mod 32)` (skip/avoid duplicates or self-pairs); update
     hints/stream after event 1000.
   - `torus4x4-new-items`: add 8 new tokens `:t16..:t23` (`n_max=24`), each
     connected by 2 deterministic edges to existing torus nodes `:t((m mod
     16))` and `:t(((m+4) mod 16))` for `m=0..7`, include in post-change
     hints/stream.
   - `clusters15-rewire`: rewire 5 canonical base edges: take the sorted
     base-edge list, remove indices `[0,3,6,9,12]` and add edges
     `(i,i+5 mod 15)` for each removed edge's first endpoint where not
     self/duplicate/existing; update hints/stream.
   - `coords24-move`: move 8 coordinate anchors `:c0,:c3,:c6,:c9,:c12,:c15,
     :c18,:c21` by fixed `[+1,0,0]` offsets and update coordinate hints;
     coords24 remains reported separately and excluded from pooled (a)/(b).
   Harness test before any E6 rerun: on every graph family
   (`ring32-rewire`, `torus4x4-new-items`, `clusters15-rewire`) and every
   seed 1-5, the frozen-layout end-of-stream AUC on post-change G must be at
   least 0.08 below batch-end end-of-stream AUC (`batch-end - frozen >=
   0.08`); if any family/seed fails, the harness stops before recovery
   scoring/reporting. Recovery threshold remains `online_auc >= batch_end_auc
   - 0.05` on post-change G, stable through event 2000, first post-change
   checkpoint; with the >=0.08 frozen deficit a frozen arm cannot satisfy the
   threshold, so recovery can discriminate. Recovery remains censored at
   >1000 events; criteria otherwise unchanged.
2. **Two mechanism arms (fixed values; at most two; all reported).**
   - `S1b-2a consolidation-strong`: `lambda_sleep=0.5` and sleep interval
     `250` stream events (sleep at 250,500,750,1000,1250,1500,1750,2000 with
     the same event-1000 ordering: process event 1000, record checkpoint
     1000, apply change+hint sweep, then sleep; other multiples sleep then
     checkpoint).
   - `S1b-2b stabilization-slow`: `eta_rep=0.002` and hysteresis margin `2`
     hops (both fixed; addresses retained when raw target within closed
     2-hop ring of current address; re-address only at hop>=3; no-hysteresis
     control remains margin 0).
   Hypothesis: `S1b-2a` raises consolidation contribution to close the
   online-batch gap; `S1b-2b` reduces repulsion drift and ring churn.
   All other constants, arms/controls, event generation, held-out H,
   negatives, seeds, bootstrap, and reporting stay as frozen in S1b; no
   tuning after results.
3. **Collapse criterion and churn.** Criterion (d) is amended to keep the
   cosine separation gate only: `no-repulsion end mean pairwise cosine >=
   online + 0.20`; occupied coarse-cell count is reported as a diagnostic and
   is not an adoption gate (strengthened repulsion S=32/eta_rep 0.01 is not
   selected). Criterion (c) keeps `online mean churn <= 100 per 1000 events`
   on every graph family, mean address persistence >= 0.99, and
   `no-hysteresis churn >= 2x online` on every family, re-evaluated under the
   larger-change redesign; `S1b-2b` supplies the 2-hop-margin arm if
   hysteresis needs widening. All other adoption criteria (a), (b), (c),
   (d-cosine-amended), (e) remain required; `coords24-move` remains separate
   and excluded from pooled (a)/(b).
