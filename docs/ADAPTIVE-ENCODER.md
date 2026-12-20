# Adaptive-threshold sparse encoder

`holon.encoders.adaptive` is an opt-in encoder for continuous hidden states or
sensory channels. It wraps `holon.spiking/adaptive-threshold` without changing
any existing spiking defaults or GLA inner loops.

## API

```clojure
(require '[holon.encoders.adaptive :as ade])

(def enc (ade/make-adaptive-encoder {:k 3.0 :bits? false}))
(def r (ade/encode enc x))          ; x: double-array or finite sequence
(ade/decode r)                      ; counts * vth reconstruction
(ade/diagnostics r)                 ; scalar diagnostics without payloads
```

Options:

- `:k` positive finite rate target (default `3.0`).
- `:bits?` boolean (default `false`). When true, the result also carries
  `:spike-train` (bidirectional bitwise coding) and `:bit-sparsity`.
- The threshold clamp is the same as `adaptive-threshold`:
  `vth = clamp(mean(|x|)/k, 1e-5, 1e4)`.

Encoder results include `:counts`, `:active` (sorted nonzero-count indices),
`:active-count`, `:sparsity` (fraction zero counts), `:vth`, `:k`,
`:mean-abs-count`, `:l1-count`, `:max-abs-count`, `:burst?`,
`:error-bound` (`0.5 * vth`), `:max-abs-error`, and `:rmse`. Non-finite input
and invalid configuration are rejected.

## Rate and outlier behavior

Because the threshold uses the frame mean magnitude, the mean absolute count
tracks `k` across input-scale drift (scaling a frame scales `vth` inversely and
leaves integer counts unchanged). When most values are small and a rare value
is large, the mean is modest, so small values round to zero while the outlier
gets a large count (`:burst?` is true when `max-abs-count > 4*k`). Per-element
reconstruction error is bounded by `0.5 * vth`.

## Benchmark and telemetry

`jolt -M:bench -m holon.bench.adaptive-encoder` runs a deterministic vector
workload (default 512 dims, 8 inputs, 50 iterations, k=3.0). One local run:

- count-only: 10,320 encodes/sec (`counts-ms 38.8`), mean count sparsity
  0.077, mean `|count|` 3.004, mean max `|count|` 6.0;
- with `:bits? true`: 4,096 encodes/sec (`bit-ms 97.7`), bit sparsity 0.552.

Count sparsity is low on uniform noise at `k=3` because most entries round to
+/-1..3; sparser inputs (e.g. sparse/outlier vectors) produce much higher
`:sparsity`. Benchmark throughput is machine-dependent; the test suite only
checks the benchmark produces finite positive throughput and valid sparsity.

## Limitations and non-goals

- This is a standalone opt-in encoder; it does not modify GLA hot loops or
  existing spiking defaults. SpikingBrain A.6/B.2/C note no synchronous CPU/GPU
  speedup without packed low-bit kernels, so deeper bit-plane expansion in GLA
  inner loops is intentionally avoided.
- The threshold adapts per frame (no recurrent EMA state); streaming consumers
  should pass each frame independently.
