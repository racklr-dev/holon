# Round 4 performance results

These are in-process timings in microseconds (min of N runs after warmup) on the
same machine and seeds as the review probes. Median times are noisy under machine
load; use the minimum for comparisons. The baseline is commit `3953184`; each
section lists the commit that made the change.

The full profile and unified/TM sub-stage rows are available in-repo:

```sh
jolt -A:test -m holon.bench.perf
```

The in-repo bench uses fixed seeds, warmup and the minimum of N runs and prints
min/median per row. Native regions are JIT-compiled in dev and C-compiled by
`jolt build`. The checkpoint FFI path uses the little-endian native order and
falls back to the original ByteBuffer packing on a big-endian host.

## Targets

| Area | Goal | Result |
|---|---:|---:|
| TM seq compute learn=false 2048x32 | <= 60 us | 33 us |
| TM seq compute learn=false 128x8 | <= 15 us | 7 us |
| GLA train-step 12/12/12 T=32 | <= 850 us | 493-526 us |
| GLA train-step 24/16/16 T=48 | <= 2 ms | 1.00-1.03 ms |
| GLA stream-advance (base) | <= 10 us | 9 us |
| GLA combined FFN+SWA train-step vs pure Jolt (small/large) | >= 4x | 5.87x / 6.21x |
| readout predict / observe | <= 15 / <= 30 us | 7 / 14 us |
| metrics/burst-rate 2048x32 | <= 5 us | 2 us |
| scope/observe! (warm, 336 centroids) | <= 10 us | 9 us |
| checkpoint encode / decode | <= 2 ms | 1.31-1.40 / 1.65-1.75 ms |
| lat/link-child! idempotent | < 5 us | < 1 us (timer resolution) |

## Before / after by commit

All times are min microseconds unless marked ms.

### PERF-1 (`8742ff9`) idempotent lattice links

| Row | Before | After |
|---|---:|---:|
| lat/link-child! idempotent | 801 | 0 (timer floor) |
| srt/prepare! | 852 | 49-50 |
| unified step! vocab=256 | 2230 | 1463 |

### PERF-2 (`653a640`) delta one-hot fast path

| Row | Before | After |
|---|---:|---:|
| delta/read V=256 one-hot | 314 | 3 |
| delta/observe! V=256 one-hot | 319 | 2 |
| hybrid step-token vocab=256 | 931 | 364 |

### PERF-3 (`7a86a92`) TM inference skips learning candidates

| Row | Before | After |
|---|---:|---:|
| TM seq infer 2048x32 | 456 | 33 |
| TM seq infer 128x8 | 48 | 7 |
| TM seq learn 2048x32 | 252 | 180-199 |
| TM seq learn 128x8 | 68 | 43 |
| TM pair compute-pair 32x4 | 243 | 108 |

Inference leaves connections and RNG untouched and returns correctly predicted
cells as winners; learning candidates are not scanned, so a burst produces no
winner cells. This is an intentional inference change from the old code, which
advanced the RNG and populated winner cells on learn?=false; mixed
learn?=false then learn?=true sequences therefore diverge from old seeds.
Dead-cell scans use the sorted dead array; the hot connection helpers
(map/filter/choose/cells-with-fewest/live-cells-in-columns) are primitive-array
loops or native regions and accept unsorted cell inputs.

### PERF-4 (`f47f789`) native GLA kernels

| Row | Before | After |
|---|---:|---:|
| GLA forward 12/12/12 T=32 | 1461 | 236-237 |
| GLA backward 12/12/12 T=32 | 1820 | 207-208 |
| GLA train-step 12/12/12 T=32 | 3507 | 493-499 |
| GLA forward 24/16/16 T=48 | 3098 | 429-432 |
| GLA backward 24/16/16 T=48 | 4308 | 489-497 |
| GLA train-step 24/16/16 T=48 | 7745 | 997-1021 |
| GLA stream-advance | 41 | 9 |

Forward, backward, stream advance and Adam run in `jolt.native` regions over
packed flat buffers with specialized dimensions. Forward leaves the softmax
and cross-entropy loss to a separate region so generic fallback variants keep
the NaN propagation semantics; stream advance passes `E`/`Wo` directly and
packs the smaller parameters fresh on every call (no cached packed params in
the state). For valid finite inputs and in-range tokens, outputs match the
previous Clojure implementation within 1e-12; NaN/Inf edge propagation matches
the old semantics and invalid tokens or targets now raise ex-info. Probe15's
six gradient mutants still produce mismatches; the reference-value test in
`gla_test.clj` pins forward, backward and stream numbers.

### Round 5 GLA upgrades: SwiGLU FFN + causal SWA (`1462933`, `16c1dcc` + final native rewrite)

The final combined GLA kernels (SwiGLU FFN `:d-ff` plus causal sliding-window
attention `:swa-window`) are compared against the pure-Jolt reference path in
`holon.memory.gla.pure` (plain Clojure loops, no `jolt.native` regions).
Timings are minimum microseconds from `jolt -A:test -m holon.bench.perf`.

| Row | Pure Jolt | Native | Speedup |
|---|---:|---:|---:|
| combined forward 12/12/12 dff24 W16 T=32 | 1894 | 371 | 5.1x |
| combined backward 12/12/12 dff24 W16 T=32 | 5365 | 878 | 6.1x |
| combined train-step 12/12/12 dff24 W16 T=32 | 7691 | 1310 | 5.87x |
| combined forward 24/16/16 dff32 W32 T=48 | 4437 | 812 | 5.5x |
| combined backward 24/16/16 dff32 W32 T=48 | 26155 | 3981 | 6.6x |
| combined train-step 24/16/16 dff32 W32 T=48 | 31031 | 4994 | 6.21x |
| combined stream-advance 12/12/12 dff24 W16 | - | 16 | - |

Native and pure-Jolt forward, backward and one train-step match to 0.0
(max absolute difference across activations, gradients and updated params)
for all FFN/SWA on/off combinations; see `pure-jolt-reference-matches-native-ffn-and-swa`
in `gla_test.clj`. Native train-step is 5.87x (small) and 6.21x (large) faster
than the pure-Jolt baseline. The base disabled path stays at 247/220/526 us
(forward/backward/train-step, T=32) and 9 us stream-advance.

`jolt -A:test scripts/gla-mutants.clj` mutates FFN/SWA terms and runs the
finite-difference gradient check on 194 parameters: unmodified 0 mismatches;
drop b_lag 76, flip q/k dot 76, drop softmax normalization 76, drop window
cutoff 76, drop SWA conv-input term 40, drop FFN SiLU gate 155 and drop FFN
residual 143 mismatches.

### PERF-5 (`e1d3863`) native readout, pool and mixture helpers

| Row | Before | After |
|---|---:|---:|
| readout/predict 256x12 | 55 | 7 |
| readout/observe! 256x12 | 121 | 14 |
| blend/pool-probs 3x256 | 12 | 2 |
| blend/observe! 3x256 | 13 | 2 |
| hybrid step-token vocab=256 | 931 | 102-114 |
| hybrid step-token vocab=256 + GLA | 933 | 103-121 |
| unified step! vocab=256 | 2230 | 481 |

readout, softmax, pooling, hybrid mixture helpers and selected-mix are native.
Outputs match the old implementation exactly (max diff 0.0) for valid finite
in-range inputs; non-finite blend weights/probabilities and hybrid helper edges
preserve the old NaN/Inf propagation.

### PERF-6 (`b3af6a0`) scope, metrics, checkpoint and lattice loops

| Row | Before | After |
|---|---:|---:|
| metrics/burst-rate 2048x32 | 89 | 2 |
| metrics/burst-rate 128x8 | 8 | 0-1 |
| scope/observe! warm scope | 47 | 9 |
| srt/prepare! | 49 (after PERF-1) | 11 |
| lat/observe! sparse [fine coarse] | 23 | 14-18 |
| lat/emergent-features [coarse] | 27 | 10-17 |
| lat/forecast sims=16 [fine] | 23 | 13-20 |
| routing/active-nodes ids | 23 | 10-14 |
| checkpoint encode-tm 2048x32 | 18.1 ms | 1.31-1.43 ms |
| checkpoint decode-tm 2048x32 | 16.3 ms | 1.65-1.75 ms |
| unified step! vocab=256 | 2230 | 467 |

Burst-rate computes active/predicted column sets in a native kernel,
independent of cell array order. Scope keeps a bit-major flat centroid buffer
for native similarity/update while keeping the `:centroids` vector in sync and
grows its similarity scratch when NaN alphas allow count beyond the cap.
Checkpoint packing writes directly through a byte-array pointer with native
long/double conversion; the on-disk format and bit-exact round-trip are
unchanged, empty long arrays encode cleanly, and typed decode has a ByteBuffer
fallback on big-endian hosts. Lattice sparse paths select requested nodes by
index instead of scanning every node.

## Notes

- `jolt.native` regions keep results equal on valid finite inputs; no Clojure
  collections cross into a native body, and arrays are borrowed or returned
  fresh as appropriate.
- `store/encode-arrays` and `store/decode-arrays` keep the `HLN1` blob format;
  malformed blobs are still rejected with ex-info, and the entry-count bound
  now uses the true 8-byte minimum header so empty arrays with short names
  decode. Integer fields decoded by `decode-arrays-typed` truncate fractional
  doubles toward zero, map NaN to 0, and raise IllegalArgumentException outside
  the fixnum range on the native path; checkpoint data is always exact and in
  range.
- The delta one-hot fast path is equivalent to the dense rule for finite state
  entries and finite beta; beta=+Inf falls back to the dense update, and
  non-finite state entries are not scanned by the fast read path.
- The combined GLA kernels use `holon.memory.gla.pure` as the equality and
  performance baseline; `scripts/gla-mutants.clj` mutates FFN/SWA backward
  terms and checks that finite-difference gradient checks catch each mutant.
- TM learn?=false inference no longer consumes RNG or populates learning winner
  cells (winner cells are the correctly predicted cells, empty on bursts); old
  seeds for mixed inference/learning sequences are not reproduced. Sparse
  lattice paths do not mutate state beyond what the previous code did.

### Stage 2 B/C lattice calibration overhead

Measured with `jolt -A:test -m holon.bench.perf` after Stage 2 B/C
(defaults; min microseconds, machine under light load):

| Row | PERF-6 reference | Stage 2 C |
|---|---:|---:|
| lat/observe! sparse [fine coarse] | 14-18 | 31-34 |
| lat/predict-rates ids=[fine coarse] | 7 | 7 |
| lat/emergent-features [coarse] | 10-17 | 15-16 |
| lat/forecast sims=16 [fine] | 13-20 | 24-25 |
| unified step! vocab=256 | 467-481 | 481-523 (min 481) |

`observe!` now needs the projected one-step rate for calibration/CUSUM.
`fill-issued!` computes the projected/blended rate directly into each node's
`:calib-pred` in children-before-parents order without copying projection
arrays or building a result map, so observe does not run a second
`predict-rates` map pass; the multi-node projection test pins bit-identical
issued rates for dense and sparse active updates. Coverage-histogram and
exceedance-table decays are lazy (O(1) per observe/channel), and the
exceedance table is updated only for fractional channels. The remaining
sparse-observe increase is the per-step calibration math (dispersion,
exceedance raw-p, residual histogram) plus projected-rate computation; the
forecast row increase is the residual-quantile lookup and calibrated sampling.
`lat/forecast` samples, `predict-rates` and the unified step bench do not show
a material regression.


### Stage 2 D2 scale check (~7.5k node lattice)

From `scripts/bnm-ab/run.sh stage2d-live` (synthetic 7530-node
`bnm.structure/build`, six channels, two history scales, source arrays;
min/median over runs after warmup; timings vary by machine):

| Row | Result |
|---|---:|
| structure build | ~0.6 s |
| holon create | ~2.3 s |
| model node arrays | 208 MB |
| lat/observe! sparse, 64 active (closure 64) | 6.06 / 9.18 ms |
| lat/observe! sparse, realistic active 71 ids incl world (closure 4550) | 772 / 885 ms |
| lat/observe! dense all 7530 nodes | 878 / 914 ms |

Sparse observation skips inactive nodes (64-active closure does not scan the
other ~7466 nodes), while the `world` hierarchy closure keeps most heavy
leaf nodes active in the realistic case. Per-node observe cost at six
channels and up to six neighbours is ~200 us (mostly online EM source
updates and projected-rate/refresh math); driver and scale cleanup is
queued for Stage 2 D4.
