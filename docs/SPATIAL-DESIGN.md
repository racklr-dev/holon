# Spatial-structure layer: frozen pre-registration (S1)

Status: **frozen pre-registration after review amendments A1–A8; S1 tests first
next; no spatial implementation/code exists yet**. Written after Phase 8
completed (567f563). This file is the frozen S1 pre-registration; S2/S3
require separate pre-registration amendments and are not implemented in S1.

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

## Staged approvals (do not jump stages)

- **S1 (this pre-registration)**: layout on dodeca, where-block, versioned
  persistence, data-channel parsing/validation, and the evaluation harness
  (E1–E5). Tests first after this frozen commit, then implementation.
- **S2 (separate pre-registration amendment)**: per-relation-kind
  displacement predictor and path integration pooled with TM via
  `holon.experts.blend`; per-step `:displacement` channel. Not implemented
  in S1.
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
- **Resolution rule (occupancy based, A2)**: `n` = number of tracked feature
  ids; `L` = smallest of `{3, 4, 5}` with `M(L) = num-cells(L) >= 2n`
  (≤ 50% occupancy). `num-cells` = 960 / 3840 / 15360 for L=3/4/5. Report
  `:n`, `:L`, `:occupancy = n/M`, and `:collision-displaced` count/fraction
  per dataset. Doom width 627 -> L=4 (3840 cells). Repo functions will be
  L=4 or L=5 as determined by the rule. If `n` is in (7680, 15360] (no
  resolution meets 2n at the cap) S1 uses L=5 with occupancy >50% flagged in
  the record; `n > 15360` is unsupported in S1 (clear error).
- Parent/coarse resolution `P=1` (60 cells; 16 children per parent at L=3,
  64 at L=4, 256 at L=5) is the default where-block. `P=2` (240 cells) is a
  secondary where-block arm in E2 only.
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
- **Per-step `:displacement`** (S2 only; schema frozen now):
  `{:from id :to id :kind keyword :delta [dx dy dz] :weight w}` optional
  per-step hints for path integration; S1 ignores this channel.
- **Fixed source weights (frozen)**: temporal 1.0, coordinates 1.0,
  relations 1.0, groups 0.5, hierarchy 0.5. Combined affinity
  `A = clamp(sum_s w_s * A_s / max_entry, 0, 1)` with diagonal 1; absent
  sources are omitted (not zero-filled duplicates); report active sources
  and **per-source share of the combined affinity** (per source: sum of
  weighted affinity mass divided by total weighted affinity mass, on the
  layout input; diagonal/self mass reported separately or excluded
  consistently) alongside hints-only and temporal-only arms. No tuning after
  evaluation starts.

## S1 layout: diffusion embedding + Kohonen SOM on dodeca (amended A1)

Two-step pre-registered method (no O(n*M*n) dissimilarity-profile SOM):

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
     provided interpreted-reference equality tests match within pre-registered
     1e-9 tolerance (or bit-exact where simple arithmetic ordering allows).
     Native kernels are offline training only.
- Hinted coordinates are honored only through the combined affinity
  `A_coord` (no separate coordinate leakage).
- Versioned persistence (`holon.agent.state`-style EDN-safe encode/decode):
  `{:version :holon.spatial/layout/v1 :n n :L L :P P :M M
  :occupancy (/ n M) :collision-displaced count
  :collision-displaced-fraction (/ displaced n) :seed :source-weights
  :source-hashes :source-shares :feature-ids [...] :addresses long-array
  :coarse-index int-array :coarse-ids [60 or 240 longs] :layout-hash ...}`;
  round-trip bit-exact; wrong version/missing tables rejected. Off/nil
  option adds no state and is bit-identical to baseline.

## Where-block and concrete integration (A3)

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
  P=1 -> 60 bits; P=2 -> 240 bits (E2 only). The where-block never replaces
  primary/token features.
- Budget: where-block ≤ 0.1 ms at 16 active items; total module overhead
  ≤ 0.3 ms/decision at Doom width 627 on a quiet host; precomputed runtime
  tables ≤ 5 MB. If interpreted Jolt path exceeds budget after optimization,
  `jolt.native` is allowed for runtime integer table ops too (exact outputs
  and interpreted equality tested); measure and report both.

## Evaluation pre-registration (S1, A4–A7)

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
  combined, random layout, scrambled hints. Gates: combined beats random
  with CI excluding 0, and combined beats temporal-only on hint-only
  relations with CI excluding 0. Report topology checks on ring/
  two-clusters/tree/hinted-coordinate graphs (ring adjacency proximity >
  0.8, clusters separated, tree parent-child closer than non-tree,
  coordinate rank correlation > 0.8; exact checks frozen with tests).
- **E2 TEM-style structural generalization (A4).** Graph families: ring,
  2D torus, binary tree, clusters -> seeded random walks over tokens. Test:
  (i) seen-edge next-token accuracy, (ii) zero-shot edges = transitions
  (u,v) with both nodes visited but the edge never traversed; report
  accuracy vs nodes visited (1,2,4,8+ revisits). Arms: hybrid only, +where
  P1 k0, +where P1 k1, +where P2 k0, random layout (P1 k0), scrambled hints
  (P1 k0). Gates: a +where arm beats hybrid-only on zero-shot-edge accuracy
  with CI excluding 0 and seen-edge regression ≤ 1 percentage point.
- **E3 functions in a real repo via tree-sitter-jolt (A5).** Freeze
  `holon` commit `567f563`, files `src/holon/**/*.clj` (fixture snapshot).
  Ids = `defn`/`defn-` symbols; calls = in-snapshot var references; hints
  `:relations` (calls), `:groups` (namespaces), `:hierarchy`
  (namespace -> vars). Temporal stream = deterministic static traversal
  (DFS from sorted entry points = vars with no callers, seeded tie-breaks);
  dynamic execution traces out of scope for S1. Metrics: next-function
  accuracy on seen vs zero-shot call edges, retrieval@10 of callees by
  layout proximity, layout quality (namespace purity, topographic error vs
  graph distance); arms temporal-only / hints-only / combined / random /
  scrambled, each with and without where-block.
- **E4 Doom egocentric mapping (A6, probe defined now).** D2 structured
  basic (labels/objects on, shaped-only official) agent + where-block;
  hints = egocentric coordinates (sector -> x in {-1,0,1}, distance -> y
  {far 0.3, mid 0.6, near 1.0}, z=0.0) plus `:groups` by item class; ids are
  D2 item feature ids (class x sector x distance) with fixed coordinate/
  group mapping recorded in the evaluation protocol. Probe = held-out
  after-turn transition proximity AUC: transitions where the turn changes
  sector; rank the actual next item against class-matched distractors by
  layout proximity. Gates: paired no-regression vs the D2 baseline (mean
  lower bound > -15, reached >= baseline - 3) and probe AUC improvement vs
  random layout with CI excluding 0; random layout and scrambled-hints
  controls included; paired seeds vs baseline reported like previous Doom
  rounds.
- **E5 realtime / memory / determinism.** Dodeca integration/determinism
  tests (stable cell ids, parent/neighbor symmetry, no runtime trig);
  diffusion/SOM determinism on same inputs/seed; native-vs-interpreted
  equality tests; topology preservation tests; hint parsing/validation;
  where-block width/sparsity tests; off-path bit-identical agent
  state/trajectory; versioned persistence round-trip (EDN + ModelStore);
  latency budgets (where-block ≤ 0.1 ms at 16 items, total overhead
  ≤ 0.3 ms/decision at Doom width) and runtime table byte sizes ≤ 5 MB on a
  quiet host; offline runtime bound (layout training on E1/E3 graphs within
  the pre-registered offline budget, reported wall time); `holon.experts.
  blend` untouched in S1.

## S1 implementation boundary (after this frozen commit)

- Tests first: add `test/holon/spatial_test.clj` (observed failing before
  implementation) covering dodeca integration/determinism, data-channel
  parsing/validation, hint affinities/weights/shares, diffusion embedding
  determinism and analytic properties, SOM determinism/topology
  preservation on known graphs (ring, two clusters, tree, hinted
  coordinates), resolution/occupancy/collision-displaced reporting,
  where-block widths/sparsity/off-path bit-identity, versioned persistence,
  native-vs-interpreted equality for diffusion/SOM kernels, runtime latency
  and table memory budgets, and offline runtime bound.
- New engine module `src/holon/spatial.clj` (+ subnamespaces if needed),
  add pinned `dodeca` dependency and `THIRD_PARTY_NOTICES.md` attribution;
  generic optional ids/channels/hints API; adapter supplies Doom/repo hints
  without engine Doom dependencies. Existing engine defaults and all prior
  artifacts stay untouched. No S2/S3 code or critic/credit claims in S1.
