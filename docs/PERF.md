# Round 4 performance results

These are in-process timings in microseconds (min of N runs after warmup) on the
same machine and seeds as the review probes. Median times are noisy under machine
load; use the minimum for comparisons. The baseline is commit `3953184`; each
section lists the commit that made the change.

Two probes live outside the repo in the review workspace:
`probe30_profile.clj` (full profile) and `probe31_profile2.clj` (unified and TM
sub-stages). The same rows are available in-repo:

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
| TM seq compute learn=false 2048x32 | <= 60 us | 25 us |
| TM seq compute learn=false 128x8 | <= 15 us | 6 us |
| GLA train-step 12/12/12 T=32 | <= 850 us | 453-483 us |
| GLA train-step 24/16/16 T=48 | <= 2 ms | 0.94-1.01 ms |
| GLA stream-advance | <= 10 us | 5-6 us |
| readout predict / observe | <= 15 / <= 30 us | 7 / 14 us |
| metrics/burst-rate 2048x32 | <= 5 us | 1 us |
| scope/observe! (warm, 336 centroids) | <= 10 us | 9 us |
| checkpoint encode / decode | <= 2 ms | 1.40 / 1.65 ms |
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
| TM seq infer 2048x32 | 456 | 25 |
| TM seq infer 128x8 | 48 | 6 |
| TM seq learn 2048x32 | 252 | 180-199 |
| TM seq learn 128x8 | 68 | 43 |
| TM pair compute-pair 32x4 | 243 | 108 |

Inference leaves connections and RNG untouched and returns correctly predicted
cells as winners. Dead-cell scans use the sorted dead array; the hot connection
helpers (map/filter/choose/cells-with-fewest/live-cells-in-columns) are
primitive-array loops or native regions.

### PERF-4 (`f47f789`) native GLA kernels

| Row | Before | After |
|---|---:|---:|
| GLA forward 12/12/12 T=32 | 1461 | 210-213 |
| GLA backward 12/12/12 T=32 | 1820 | 202-213 |
| GLA train-step 12/12/12 T=32 | 3507 | 453-483 |
| GLA forward 24/16/16 T=48 | 3098 | 375-395 |
| GLA backward 24/16/16 T=48 | 4308 | 484-504 |
| GLA train-step 24/16/16 T=48 | 7745 | 942-1010 |
| GLA stream-advance | 41 | 5-6 |

Forward, backward, stream advance and Adam run in `jolt.native` regions over
packed flat buffers with specialized dimensions. Outputs match the previous
Clojure implementation within 1e-12. Probe15's six gradient mutants still
produce mismatches; the reference-value test in `gla_test.clj` pins forward,
backward and stream numbers.

### PERF-5 (`e1d3863`) native readout, pool and mixture helpers

| Row | Before | After |
|---|---:|---:|
| readout/predict 256x12 | 55 | 7 |
| readout/observe! 256x12 | 121 | 14 |
| blend/pool-probs 3x256 | 12 | 2 |
| blend/observe! 3x256 | 13 | 2 |
| hybrid step-token vocab=256 | 931 | 102-114 |
| hybrid step-token vocab=256 + GLA | 933 | 103-121 |
| unified step! vocab=256 (probe31) | 2230 | 481 |

readout, softmax, pooling, hybrid mixture helpers and selected-mix are native.
Outputs match the old implementation exactly (max diff 0.0).

### PERF-6 (`b3af6a0`) scope, metrics, checkpoint and lattice loops

| Row | Before | After |
|---|---:|---:|
| metrics/burst-rate 2048x32 | 89 | 1 |
| metrics/burst-rate 128x8 | 8 | 0-1 |
| scope/observe! warm scope | 47 | 9 |
| srt/prepare! | 49 | 11 |
| lat/observe! sparse [fine coarse] | 23 | 14-18 |
| lat/emergent-features [coarse] | 27 | 10-17 |
| lat/forecast sims=16 [fine] | 23 | 13-20 |
| routing/active-nodes ids | 23 | 10-14 |
| checkpoint encode-tm 2048x32 | 18.1 ms | 1.40-1.43 ms |
| checkpoint decode-tm 2048x32 | 16.3 ms | 1.66 ms |
| unified step! vocab=256 (probe31) | 2230 | 467 |

Burst-rate scans the sorted cell arrays in a native kernel. Scope keeps a
bit-major flat centroid buffer for native similarity/update while keeping the
`:centroids` vector in sync. Checkpoint packing writes directly through a
byte-array pointer with native long/double conversion; the on-disk format and
bit-exact round-trip are unchanged. Lattice sparse paths select requested nodes
by index instead of scanning every node.

## Notes

- `jolt.native` regions keep results equal; no Clojure collections cross into a
  native body, and arrays are borrowed or returned fresh as appropriate.
- `store/encode-arrays` and `store/decode-arrays` keep the `HLN1` blob format;
  malformed blob validation messages are unchanged.
- The TM inference path and sparse lattice paths do not mutate state beyond
  what the previous code did; seeded runs reproduce.
