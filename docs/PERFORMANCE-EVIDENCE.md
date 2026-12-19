# Performance evidence and native-boundary audit (holon-c1t.8)

This file records before/after measurements and parity evidence for the
ROI-ranked performance plan (`holon-c1t.1`–`.8`). All timings are local probes
on Apple Silicon (Jolt v0.8.35); exact outputs/hashes were checked to match
the pre-change implementations unless noted.

## Spatial pooler (c1t.4)

Native `select-global-k!` min-heap + active-columns single primitive
sort/unique; parity tests cover ties, pre-used flags, stim threshold and k=0.

| Probe | Before | After |
|---|---:|---:|
| `select-global-k!` ncols=2000 k=105 | 4.829 ms | 0.351 ms (~13.8x) |
| `active-columns` 1000/635 standard | 0.859 ms | 0.337 ms (~2.5x) |
| `step!` 1000/635 learn (100 steps) | 1.172 ms/step | 0.540 ms/step (~2.2x) |
| `active-columns` local inhibition | 3.462 ms | 3.497 ms (unchanged; inhibition path dominates) |

Ownership: `active-columns` returns independent long-arrays for the
return value and info `:active-columns` (cloned for info), preserving the old
non-aliasing contract.

## Spatial affinity/hierarchy/SOM (c1t.5, spatial.clj part)

Sparse edge-linear `combine-affinities`/`source-mass`, one BFS per source in
`hierarchy-affinity`, and reusable `dists`/`queue` scratch + native update over
the visited BFS tail in `som-train`.

| Probe (clean HEAD old `09d4554` vs new `1676de0`) | Before | After |
|---|---:|---:|
| 80-id hierarchy+relations+groups spectral layout (same hash `fnv1a32-4e43efd8`) | 273.57 ms | 45.59 ms (~6.0x) |
| `combine-affinities` same fixture | 6.45 ms | 6.47 ms (parity noise) |
| `som40` L=5 layout (same hash `fnv1a32-4f7e3456`) | 253.03 ms | 269.36 ms (spectral init dominates) |

SOM scratch avoids allocating two `M`-long arrays per item per epoch and
visits only BFS-tail cells in the update kernel; 40 items x 30 epochs at L=5
previously allocated ~147 MB of per-item scratch (2 x 15360 longs x 1200).

## Spatial online occupancy/stamps and thread safety (c1t.5 online part; 85q.7/.8/.16/.36, d393cc5)

`spatial.online` (opt-in/unvalidated for spatial-layout superiority, no
default/adoption change) now keeps a primitive `:occ` int occupancy array
alongside `addr-idxs`, updated O(1) on births/moves instead of rebuilding a
HashSet of occupied indices and re-stamping `occ-stamps` on every assignment.
BFS reads occupancy directly and uses per-thread visited-stamp/queue scratch
(`ThreadLocal`); immutable cell geometry/hash/cap tables are cached once per
resolution (no shared mutable scratch). `commit-slots!` no longer marks a
trapped displaced feature raw-valid; it rechecks occ-version and moves once
the blocker vacates. Snapshot/restore persist `:occ-version` and per-feature
`raw-cache-idx/raw-valid/need-raw/need-cur/need-occ` and rebuild occupancy/
indices; add-affinity and singleton pairs are canonical; `:exclude-pairs` is
filtered from batch-affinity/consolidation; birth/repulsion RNG states derive
from `:seed`/`seed+1`.

Evidence: local E6-style singleton probe mean 0.0594 ms / median 0.0540 ms
(target <=0.1 ms PASS under `HOLON_PERF_ASSERT=1`; stress k16 ~3.03 ms);
spatial-online singleton latency test mean 0.0835 ms / median 0.0780 ms.
Regression tests cover displaced-trap recovery + complete snapshot/restore,
split-run bit-exact replay (including sleep), parallel maps at the same
resolution (deterministic sequential parity + unique addresses), per-thread
scratch isolation, order-independent degree-cap eviction, singleton/general
pair-event parity, held-out exclude-pair non-leakage, seeded RNG streams, and
occupancy/restore invariants.

## Shared native softmax

`holon.numeric/softmax-region` is the identical native body formerly duplicated
in `holon.readout` and `holon.model.hybrid`; parity verified by readout/hybrid/
unified/agent loop tests (44 tests / 333 assertions).

## Store codec

Plain and typed slow decoders share one `decode-blob-slow`; store/sqlite tests
verify tagged/untagged type and error parity (17 tests / 132 assertions).


## Agent traces and arbiter (c1t.6)

Policy/value/Q primitive sparse trace tables and arbiter sparse per-feature
closed-form forgetting (`5bca6a6`); differential parity vs map/dense references
and long-run/immutability tests (122 tests / 60,014 assertions).

| Probe (same workload before -> after) | Before | After |
|---|---:|---:|
| policy act+update | 317.4 us/op | 89.2 us/op |
| policy epsilon act+update | 150.2 us/op | 50.3 us/op |
| value TD(lambda) | 111.6 us/op | 18.0 us/op |
| Q(lambda) act+update | 83.0 us/op | 11.9 us/op |
| arbiter W=512 select+observe | 42.3 us/op | 21.4 us/op |
| arbiter observe-only | ~2.3 us/op | ~2.3 us/op flat across W=30..4096 (O(|fs|)) |



## Temporal memory and connections (c1t.3, `1dbf978`)

TM learning uses primitive two-pointer merge kernels for predicted/bursting/
inactive-column segment filters and removes per-step `max-news` map/boxing;
connections `grow-one` uses fixnum-safe reusable mask/stamp scratch with exact
restore, and `remove-synapse!` unlinks posting lists in O(1) using derived
`syn-pre-prev` links cached outside the connection map (checkpoint layout and
fresh/restored parity preserved; legacy/restored maps rebuild lazily).

| Probe (same workload before -> after) | Before | After |
|---|---:|---:|
| TM sequence training step | 182 us | 146–150 us |
| TM activation old-vs-new (isolated) | 221 us | 151 us (~1.46x) |
| TM pair training step | 105 us | 71 us (~1.48x) |
| connections grow 256 segments | 3839 us | 2252 us (~1.7x) |
| connections grow skip-existing | 3188 us | 932 us (~3.4x) |
| adjust/destroy 1000 synapses on one posting list | 3224 us | 125 us (~25x) |
| destroy segments 1000 segs on one posting list | 3358 us | 249 us (~13.5x) |

Isolated suites: TM/connections/checkpoint/metrics/spatial-pooler/
sequence-bench/readout 72 tests / 4,963 assertions green.


## Lattice posterior-NB forecast and learn path (c1t.1, `3df4db5`)

Flat-buffer native chunk kernel `pnb-run-chunk!` (+ pure reference) scoped to
`forecast-needed-order` using existing native samplers; primitive totals/path
transpose; constant-rate `observe!` uses calib-table-only passive update and
skips adaptive/res-hist work for posterior-NB integer channels; `learn-node!`
is c-outer with contiguous per-channel `ta`/`sa` writes. Baseline bit-level
probes matched (`MODEL_PROBE_MATCH`, `PNB_STATE_FORECAST_MATCH`).

| Probe (warmup + 7 reps; min/median ms) | Before | After |
|---|---:|---:|
| 1 node sims=200 h=1 | 0.607 / 0.691 | 0.121 / 0.122 (~5.0x) |
| 1 node sims=200 h=10 | 3.18 / 3.69 | 0.631 / 0.640 (~5.0–5.8x) |
| 3 nodes 2ch sims=400 h=4 | 18.99 / 20.97 | 4.81 / 4.85 (~4.0–4.3x) |

Bit-exact sampler floor is ~188 ns/draw vs augur ~293 ns/draw; remaining cost
is sampling + required arithmetic (no non-bit-exact shortcut). Lattice suite
115 tests / 6,414 assertions and bench 34 / 2,679 isolated green.


## GLA flat forward and streaming state (c1t.2, `01b2f04`)

Internal flat forward buffer path used by `train-step!`, `evaluate`,
`score-stream`, `next-probs` (public `forward` still materializes diagnostic
cache maps). `train-step!` packs params once and feeds flat gradients directly
to Adam; `stream-advance` reuses scratch/recent workspace metadata and
structural-sharing SWA ring rows (legacy flat SWA states accepted);
`snapshot-stream-state`/`restore-stream-state` now use `holon.arrays/clone-value`.

| Probe (same workload before -> after) | Before | After |
|---|---:|---:|
| `lm_suite` train-step T=32 V=256 d=12 | 644.3 us / 863 KB | 470.6 us / 423.7 KB (earlier 440.9 us / 357.5 KB) |
| `evaluate` 256 x T=32 | 70.5 ms / 169.0 MB | 53.3 ms / 65.0 MB (-24% time, -62% heap) |
| `score-stream` small T=1024 | 11.46 ms / 18.91 MB | 6.19 ms / 6.76 MB (-46% time, -64% heap) |
| `score-stream` large T=1024 | 11.90 ms / 21.93 MB | 8.30 ms / 8.27 MB (-30% time, -62% heap) |
| `stream-advance` dff24 W16 | ~13.6 us / 14,146 B | ~12.0 us / 10,368 B (-12% time, -27% heap) |
| `stream-advance` no-SWA | ~10.1 us / 10,624 B | ~8.3 us / 9,472 B (-18% time, -11% heap) |

Isolated GLA/replay/hybrid/unified/loop/hygiene suites: 79 tests / 3,336
assertions green. Stream-advance workspace reuse is state-metadata local
(metadata dropped/rebound on restore); advances sharing a workspace holder
are synchronized so concurrent branching is thread-safe, and non-SWA states
use shared empty SWA dummy arrays with a plain native mix region
(`stream-mix-plain-region`) that omits SWA parameter arrays.


## Region commit hot path (c1t.7/85q.18/.37/.38, `6c9fb56` + `31b5eee`)

Degree-cap on both endpoints/init-graph, lazy inactivity death scheduling,
codespace monotonic cursor/index, local adjacency prune, provenance
Kosaraju/radj reuse, anomaly ring arrays, pure phase threading, schema
canonical delegation, uniform active-edge touch fast path with exact fallback,
validate-event-at fast path, single-pass observation/due bookkeeping, scalar
calibration/decision/split-settled/merge/finalize fast paths.

| Benchmark (official warmup/timed) | Before | After | Target |
|---|---:|---:|---:|
| Singleton commit median / p99 | ~2.332 / 2.990 ms (clean 76799e6) | **0.097 / 0.219 ms** (clean C0 runner; probes 0.095-0.096 / 0.208-0.213) | <=0.1 / <=0.5 PASS |
| Epoch commit median / p99 | ~2.273 / 5.124 ms | **0.243 / 0.465 ms** (clean C0 runner; probe 0.231 / 0.452) | <=0.5 / <=2.0 PASS |

Final singleton timed-step phase breakdown (min/median us): commit 39.0/39.3
(prepare 20.9/21.2, channels 9.13/9.29, decisions 0.91/0.97, finalize
0.67/0.69, split 0.23, death 0.33, birth 0.065, merge 0.071); non-commit
fixture/arbiter work ~46 us. Isolated region 92 tests / 116,049 assertions
and bench 34 / 2,679 green.

## Timing gates (3sh.27)

All wall-clock assertions in default/demo tests are gated under
`HOLON_PERF_ASSERT=1` (policy step, spatial where-block, spatial pooler bench,
GLA stream/backward, spatial abstract layout, demo full-width decision
latency, sidecar end-to-end latency budget, and the final spatial-online
singleton and E6 latency rows in `test/holon/spatial_online_test.clj` /
`bench/test/holon/bench/spatial_e6_test.clj`). Measurements still print
informationally in normal runs; deterministic parity/correctness checks
remain unconditional. The CI-only `HOLON_CI_DEFER_PARKED_TIMING` `ns-unmap`
hack and runner deferral code were removed from `.github/workflows/ci.yml`
and both test runners (`83055d8`); default/CI runs execute every test
namespace, with wall-clock budgets opt-in.
