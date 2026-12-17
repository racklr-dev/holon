# Unified loop smoke runs

`holon.model.unified` runs token prediction, controller active-set routing, scope discovery and runtime lattice nodes in one stream. These two synthetic runs check that it holds together past the unit tests. Both use a pretrained GLA expert alongside the temporal-memory and delta experts, a controller budget of two active experts per token, and the runtime lattice observing each token's surprise.

| Run | Tokens | Vocab | Fine scopes | Coarse scopes | Lattice nodes | Accuracy | Mean active experts | Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 4 sequences x 16 x 20 epochs | 12 | 12 | 7 | 19 | 0.937 | 2.0 | 0.93 s |
| B | 5 sequences x 20 x 30 epochs | 20 | 20 | 12 | 32 | 0.757 | 2.0 | 2.48 s |

Run A used 300 GLA pretraining epochs; run B used 600. In both, the lattice node count equals the discovered fine and coarse scopes, every token ran exactly two experts, and the scopes were created during the stream rather than predeclared. Run B has lower accuracy because the vocabulary and sequence set are harder for the tiny GLA model; it is a smoke test of the loop, not a quality result.

Run them with `holon.bench.unified/run-bench` (see `src/holon/bench/unified.clj`).
