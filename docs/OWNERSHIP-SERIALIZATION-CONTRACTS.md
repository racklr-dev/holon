# Ownership, mutation, and serialization contracts

This document inventories the array ownership and persistence models across
Holon and records the consolidation decisions for `holon-3sh.20` and
`holon-85q.28`. The invariant everywhere is that mutable primitive arrays have
one owner at a time, read paths do not mutate shared arrays, and any
snapshot/checkpoint crossing deep-copies primitive arrays instead of aliasing
the live state.

## Shared helpers

- `holon.arrays` (`src/holon/arrays.clj`): primitive-array predicates and
  recursive `clone-value` deep copy for maps/vectors/lists/sets and `double[]`,
  `long[]`, `int[]`. Snapshot/restore paths that need an in-memory copy use
  this instead of hand-rolled per-namespace clone loops.
- `holon.canonical` (`src/holon/canonical.clj`): canonical EDN serialization
  and pure-Clojure SHA-256 currently used by the quality runner. Pending
  follow-up: `region.schema` will alias the same helpers (dedup tracked under
  `holon-85q.28`) once the active region work lands, preventing drift between
  report/config hashes and region schema/decision digests.
- `holon.store` (`src/holon/store.clj`): canonical byte codec
  `encode-arrays-mixed` / `decode-arrays-typed` for typed primitive arrays,
  plus memory/file/sqlite part stores. `store/key-name` preserves keyword
  namespaces when addressing stored parts. Columns checkpoints and lattice
  model persistence use this codec; formats are versioned per subsystem.

## Per-subsystem contracts

| Subsystem | Mutable state / ownership | Read purity | Persistence / snapshot |
|---|---|---|---|
| `columns/connections`, `columns/temporal_memory` | Primitive arrays owned by the connection/TM handle; `:gen-cell` guards reject learning through stale handles. Learning operations thread the returned handle. | Inference/read helpers do not mutate arrays (stale read guards avoid OOB reads). | `columns/checkpoint` encode/decode via `store/encode-arrays-mixed` + typed decode; decoded maps get fresh arrays/new generation and restore `:zombie-permutation` (nil or long array). |
| `columns/spatial_pooler` | Connections handle owns `:proximal-sg`; learning via `step!` returns a new handle and rejects stale learning handles. | `active-columns` and checkpoint reads do not mutate the pooler. | `encode-sp` / `decode-sp` use `store/encode-arrays-mixed` with versioned meta/scalars; fresh arrays on decode. |
| `agent/policy`, `agent/value`, `agent/q` | Single-owner mutable policy/value/Q state; actor/update functions return updated handles. Sparse eligibility traces use flat primitive tables (`:ids`, `:slot`/`:lookup`, dense `:vals`/`:ts`, `:n`) with deterministic update order, trace caps/prune and Watkins/IW semantics; `trace-keys`/`trace-entry`/`trace-count`/`trace-contains?` are pure read-only introspection. | `act!`/`probabilities`/trace queries do not mutate supplied input arrays; returned diagnostic vectors are fresh; stale handled state ownership documented in namespace docstrings. | `agent/state` serializes the full agent state as EDN typed array maps (format-version 1). |
| `agent/arbiter` | Functional value semantics: select/observe return new arbiter state; per-candidate sparse feature maps hold `[mu var ts]`, with a global clock and closed-form dt precision forgetting (active offset/archived frozen time) applied only to touched features. | `select`/statistics reads are pure; observe never aliases caller feature arrays into state; previous arbiter tables are not mutated. | Persisted through `agent/state` EDN encoding. |
| `experts/blend` | `make-pool` owns `:log-weights` (double array); `observe!` mutates it in place after validating outcome range and before returning the pre-update mixture. | `weights` and `pool-probs` are read-only and return fresh double arrays; they never mutate log-weights. | Pools are part of model/agent state and serialized via the enclosing typed encoder. |
| `region/state`, `region/checkpoint`, `region/schema` | Region state values are immutable persistent maps; RNG states hold primitive arrays and are serialized explicitly. Derived caches live in metadata and are never checkpointed. | `commit` is atomic: errors leave input state unchanged; reads do not mutate codespace/provenance/calibration arrays. | `checkpoint`/`encode`/`restore` serialize complete state, RNG registry, epochs, schema hashes through canonical EDN; `serialize-value` handles EDN-safe long-array RNG state. Schema/decision digests use `holon.canonical`. |
| `scope/discover`, `scope/runtime` | Scope owns level arrays (`:flat`, `:centroids`, `:sims`, `:out`); `observe!` threads updated levels. `snapshot-scope`/`restore-scope` deep-copy via `holon.arrays/clone-value`. | `preview-scope`/`preview!` do not mutate scope/model; inference reads are pure. | `snapshot-runtime` stores a scope deep copy plus lattice model header/rows; `restore-runtime` rebuilds independent scope arrays and model. |
| `memory/gla` | Model owns parameter arrays; `stream-advance` reads live parameter arrays without mutation and reuses scratch/recent workspace metadata with structural-sharing SWA ring rows. Stream state owns `:S`, `:probs`, optional SWA rings/recent tokens; `snapshot-stream-state`/`restore-stream-state` deep-copy via `holon.arrays/clone-value`. | Public `forward` materializes diagnostic cache maps; `train-step!`/`evaluate`/`score-stream`/`next-probs` use the internal flat forward buffer path and return fresh outputs. | Stream state snapshot is opaque in-memory checkpoint (metadata workspace dropped/rebound on restore); model weights persist through enclosing model state serialization. |
| `lattice/model`, `lattice/store` | Model update functions own node array lifetimes; observe/restructure return new model values with fresh arrays; unit/dispersion scaling applied consistently. | Forecast/rate reads do not mutate model arrays; sparse posterior-NB uses forecast-needed order without materializing unrelated nodes. | `save-model!` / `load-model` persist header/rows through `store` codec; format-version 2 rejects legacy shapes explicitly with key/expected/actual details. |
| `spatial/online` (parked S1b-2) | Parked changes are untouched until S1b-2 lands. Snapshot/restore completeness (occ-version/raw-valid) and clone-state/BFS scratch separation are deferred and tracked in `holon-85q.7/.8/.16/.36/.38`. | Deferred with parked files. | Deferred with parked files. |
| `agent/state` | Format-version 1 EDN typed maps (`{:holon/array :double/:long/:int :values [...]}`) encode agent state including RNG and nested primitive arrays; `load-agent` restores fresh arrays, migrates pre-c1t.6 legacy trace maps and dense arbiter states to current primitive/sparse representations preserving steps/values, and requires host env/feature-fn. | `agent-state` and `encode` do not mutate input state. | Kept as EDN format for backward compatibility and readable state inspection; store binary codec is not substituted because it is a different persistence boundary. |

## Consolidation decisions (85q.28 / 3sh.20)

- Deep-copy helper consolidated in `holon.arrays`; scope and GLA snapshots use
  it now. Region checkpoint keeps its EDN long-array serialization format, to
  evaluate after active region work.
- Canonical EDN/SHA consolidated in `holon.canonical`; quality runner config
  hash uses it now. Region schema alias is pending follow-up after active region
  work, preserving existing digest values and config SHA provenance.
- Agent policy/value/q sparse trace tables and arbiter closed-form forgetting
  landed in `5bca6a6` with policy/value/q/arbiter differential parity, long-run
  and ownership/read-purity tests; agent read paths are non-mutating.
- Two serialization formats are intentionally retained:
  1. `holon.store` binary typed arrays for columns checkpoints and lattice
     model stores (compact, versioned per subsystem).
  2. `agent/state` EDN typed maps and region checkpoint canonical EDN for
     agent/region state (human-readable, exact-EDN round-trip checked by tests).
- `experts/blend` read paths are non-mutating and have regression tests;
  columns/TM/spatial-pooler mutable handles retain `:gen-cell` stale-handle
  guards; agent trace/arbiter primitive migration and read-purity contracts
  landed in `5bca6a6`.

## Evidence / regression tests

- `test/holon/arrays_test.clj`: deep-copy primitive array isolation.
- `test/holon/replay_equivalence_test.clj`: split-run bit-exact equivalence
  across region checkpoints, TM/pooler checkpoints, lattice store, scope
  runtime snapshots, and GLA stream snapshots.
- `test/holon/columns/*_test.clj`: stale TM/SP handles, checkpoint round trips.
- `test/holon/experts/blend_test.clj`: read purity and outcome validation.
- `test/holon/agent/state_test.clj`: mid-episode EDN round trip bit-exact.
- `test/holon/scope/discover_test.clj`, `runtime_test.clj`: snapshot isolation
  and runtime continuation.
- `test/holon/lattice/store_test.clj`: format-version rejection and bit-exact
  continuation.
