# Spatial-structure layer: design and pre-registration candidate

Status: **design review draft for `holon.spatial`; no tests, code, or runs yet**.
Written after Phase 8 completed (567f563) and queued by the user. This file is
the proposed design + pre-registration; nothing here is implemented until the
review/amendment cycle freezes it, and the staged approvals below are mandatory.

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

- **S1 (this design)**: layout on dodeca, where-block, versioned persistence,
  data-channel parsing/validation, and the evaluation harness (E1–E5).
  Implement only after this design is reviewed and frozen; tests first.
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

- Dependency: `io.github.jlt-commons/dodeca` (tag `v0.1.4`, sha
  `ef23763cd1f59437cbe26c2a628ebcba89842b14`; no transitive deps).
- A5 discrete global grid: cell IDs are unsigned 64-bit longs (compare/sort
  with unsigned compare, never `<`); `dodeca.core` provides
  `lon-lat->cell`, `cell->parent`, `grid-disk`, `cell->children`,
  `resolution`, `valid-cell?`, `res0-cells`, `cell->lon-lat`.
- **Frozen working resolution**: `L = 3` (960 cells) for engine/Doom/synthetic
  layouts (covers ≤960 tracked features; Doom width 627). `L = 4` (3840
  cells) is the fixed pre-registered fallback only for evaluation sets with
  960 < n ≤ 3840 tracked features (reported per evaluation; not a tuning
  knob). Parent/coarse resolution `P = 1` (60 cells; 16 children per parent
  at L=3).
- Layout addresses are longs; runtime mapping is `id -> {:address long
  :coarse-index 0..59}` stored in a versioned layout map/arrays. **Dodeca
  trig only happens offline** during embedding / coordinate projection and
  table construction. Per-decision work is dictionary/array lookup plus
  integer/array ops; precomputed parent and neighbor tables are compact
  (res3 parent/neighbor arrays ≪ 5 MB; exact byte sizes are reported by the
  memory test).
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
- **Fixed source weights (proposed; frozen on approval)**: temporal 1.0,
  coordinates 1.0, relations 1.0, groups 0.5, hierarchy 0.5. Combined
  affinity `A = clamp(sum_s w_s * A_s / max_entry, 0, 1)` with diagonal 1;
  absent sources are omitted (not zero-filled duplicates); report which
  sources were active. No tuning after evaluation starts.

## S1 layout: relational Kohonen SOM on dodeca

- Deterministic seed `20261219`; version tag `:holon.spatial/layout/v1`.
- Input: n tracked feature ids and the symmetric normalized affinity `A`
  from the selected sources (diagonal 1); dissimilarity `Δ = 1 - A`
  (diagonal 0).
- Lattice: all `M = num-cells(L)` cells (960 at L=3), ordered canonically by
  unsigned cell id. Precompute neighbor hop distances up to 2 hops offline
  with `grid-disk` (and parent table at P=1); no trig at runtime.
- Relational SOM (classic dissimilarity-profile formulation, fixed values):
  - Prototype `q_j ∈ R^n` per lattice cell j, initialized deterministically:
    seeded RNG draws n-dimensional profiles from the data rows with
    replacement: `q_j = Δ[i_j, :]` for seeded random `i_j` (tie rules by
    canonical index).
  - Epochs `E = 30`; shuffled deterministic item order per epoch using the
    same seeded RNG stream; learning rate geometric decay
    `lr_e = 0.5 * (0.05/0.5)^(e/(E-1))`; neighborhood width
    `sigma_e = 2.0 * (0.5/2.0)^(e/(E-1))` in lattice hop distance;
    neighborhood `h(j,j*) = exp(-d(j,j*)^2/(2 sigma_e^2))`.
  - For each item i: `j* = argmin_j ||Δ[i,:] - q_j||_2^2` (tie lowest
    canonical lattice index); update every prototype
    `q_j <- q_j + lr_e * h(j,j*) * (Δ[i,:] - q_j)`.
  - Assignment: each feature id maps to its BMU cell `j*(i)` at the end of
    training (address = cell id long). If multiple features share a BMU,
    resolve deterministically by sorted feature id order, assigning the BMU
    to the first and each subsequent feature to the nearest unoccupied cell
    by lattice hop distance (tie lowest unsigned cell id); if n > M, allow
    remaining collisions in sorted id order (report collision count). This
    makes every tracked feature have a unique address up to capacity.
- Hinted coordinates are honored by initializing/pulling prototypes with the
  coordinate embedding only through the affinity `A_coord` (the SOM itself
  sees Δ only; no separate coordinate leakage). Topology preservation tests
  must pass on ring, two clusters, tree, and hinted-coordinate graphs with
  the above frozen values (no per-dataset tuning).
- Versioned persistence (`holon.agent.state`-style EDN-safe encode/decode):
  `{:version :holon.spatial/layout/v1 :resolution L :parent-resolution P
  :seed :source-weights :source-hashes :feature-ids [...] :addresses long-
  array :coarse-index int-array :coarse-ids [60 longs] :layout-hash ...}`;
  round-trip bit-exact; wrong version/missing tables rejected. Off/nil
  option adds no state and is bit-identical to baseline.

## Where-block

- Width fixed at `P = 1` cells: **W = 60** coarse parent cells (canonical
  unsigned order). Each active tracked id looks up its layout address ->
  precomputed coarse index (integer lookup).
- Variants fixed: `k=0` (coarse parent presence, weight 1.0) and optional
  `k=1` spread (parent plus its res1 grid-disk 1-hop coarse neighbors with
  weight 0.25; aggregate by max/sum? fixed: sum then clamp to 1.0 per cell).
  Sparse support sorted by coarse index; report width, support size,
  sparsity (support/60), and weight sums.
- Optional integration with policy/critic/attention/TM (opt-in):
  where-block bits appended to the sparse feature vector (feature width
  increases only when enabled; **off path feature width/state/updates
  bit-identical**). The where-block never replaces primary features.
- Budget: where-block ≤ 0.1 ms at 16 active items; total module overhead
  ≤ 0.3 ms/decision at Doom width 627 on a quiet host; precomputed tables
  ≤ 5 MB. If interpreted Jolt path exceeds budget after optimization,
  `jolt.native` is allowed for integer table ops only, preserving exact
  outputs; measure and report both.

## Evaluation pre-registration (S1)

Common protocol: deterministic seeds; paired-seed bootstrap 10,000 resamples
seed 20261217, 5 paired seed clusters unless stated, percentile 95% CI;
every arm reported including controls/failures; no dropped arms. Layout and
evaluation train/test splits fixed before runs; hints never use held-out
labels/outcomes. Engine defaults untouched unless adoption gates pass.

- **E1 association quality.** Held-out relation-ranking benchmark over
  synthetic/real graphs with temporal streams and exogenous hints: score =
  proximity (inverse dodeca lattice hop distance / great-circle distance)
  ranking held-out positive hint-only pairs against matched negative pairs
  (ROC-AUC and precision@10). Arms per source: temporal-only, hints-only,
  combined, random layout, scrambled hints. Gates: combined beats random with
  CI excluding 0, and combined beats temporal-only on hint-only relations
  with CI excluding 0. Report topology checks on ring/two-clusters/tree/
  hinted-coordinate graphs (e.g. ring adjacency proximity > 0.8, clusters
  separated, tree parent-child closer than non-tree, coordinate rank
  correlation > 0.8; exact checks frozen with tests).
- **E2 TEM-style structural generalization.** Temporal-memory sequence task
  whose graph structure is defined by hints (ring/tree/clusters) not by the
  temporal walk; test accuracy vs nodes visited (1,2,4,8+) and zero-shot
  relations. Arms: TM only, TM + where-block k=0, TM + where-block k=1,
  with random-layout and scrambled-hint controls. Gates: a +where variant
  must beat TM-only on zero-shot relation probes with CI excluding 0 and not
  regress seen-node accuracy beyond the pre-registered tolerance (1
  percentage point); otherwise remain opt-in/unadopted.
- **E3 functions in a real repo (tree-sitter-jolt).** Parse a fixed real
  Clojure repo snapshot via `tree-sitter-jolt` (source repo/commit frozen at
  approval; proposed snapshot is `holon` at commit 567f563 under `src/holon`
  to keep the artifact self-contained): ids = functions; hints = call
  relations (`:call`), namespace groups, AST hierarchy; temporal stream =
  observed call/co-occurrence sequence; evaluate next-function prediction,
  retrieval@k, and layout quality with temporal-only/hints-only/combined/
  random/scrambled arms. Gates: combined improves retrieval@k and held-out
  call-relation ranking vs temporal-only with CI excluding 0; no claim if
  width/where-block alone matches (report that finding).
- **E4 Doom egocentric mapping.** D2 structured basic (labels/objects on,
  shaped-only official) with where-block appended to the D2 agent, paired
  seeds 1-5 x 12 episodes vs baseline and random-layout/scrambled-hint
  controls; hints are current/past egocentric entity coordinates/groups only
  (no future/outcome hints), fixed source weights. Report raw mean/reached/
  steps/fire-on and bootstrap vs baseline; pre-registered acceptance requires
  no regression on basic/health/defend gates (same thresholds as earlier Doom
  rounds) and improvement on the egocentric relation probe with CI excluding
  0; otherwise where-block stays opt-in. (Exact probe definition frozen with
  the S1 implementation pre-registration.)
- **E5 realtime / memory / determinism.** Dodeca integration/determinism
  tests (stable cell ids, parent/neighbor symmetry, no runtime trig);
  layout determinism on same inputs/seed; topology preservation tests; hint
  parsing/validation; where-block width/sparsity tests; off-path
  bit-identical agent state/trajectory; versioned persistence round-trip
  (EDN + ModelStore); latency budgets (where-block ≤ 0.1 ms at 16 items,
  total overhead ≤ 0.3 ms/decision at Doom width) and table byte sizes
  ≤ 5 MB on a quiet host; `holon.experts.blend` untouched in S1.

## Implementation boundary for S1 (when approved)

- New engine module `src/holon/spatial.clj` (+ subnamespaces if needed), new
  tests `test/holon/spatial_test.clj` (tests first, observed failing),
  generic optional ids/channels/hints API; adapter supplies Doom/repo hints
  without engine Doom dependencies. Existing engine defaults and all prior
  artifacts stay untouched. S2/S3 stay unimplemented until separate
  pre-registered amendments after S1 evidence and the outcome-independent
  critic evaluation exist.
