# Unified loop smoke runs

`holon.model.unified` runs token prediction, controller active-set routing, scope discovery and runtime lattice nodes in one stream. These two synthetic runs check that it holds together past the unit tests. Both use a pretrained GLA expert alongside the temporal-memory and delta experts, a controller budget of two active experts per token, and the runtime lattice observing each token's surprise.

| Run | Tokens | Vocab | Fine scopes | Coarse scopes | Lattice nodes | Accuracy | Mean active experts | Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 4 sequences x 16 x 20 epochs | 12 | 12 | 7 | 19 | 0.937 | 2.0 | 0.93 s |
| B | 5 sequences x 20 x 30 epochs | 20 | 20 | 12 | 32 | 0.757 | 2.0 | 2.48 s |

Run A used 300 GLA pretraining epochs; run B used 600. In both, the lattice node count equals the discovered fine and coarse scopes, every token ran exactly two experts, and the scopes were created during the stream rather than predeclared. Run B has lower accuracy because the vocabulary and sequence set are harder for the tiny GLA model; it is a smoke test of the loop, not a quality result.

The unified loop has since been extended to route active lattice nodes through the controller (top-1 by default even with a larger expert budget), issue Monte Carlo lattice forecasts and check interval coverage only when the same scope is revisited, compute emergent parent features and feed their disagreement into the sweep budget, grow fresh scopes on persistent or same-scope forecast-missed surprise, calibrate top-1 hybrid confidence so calibration changes the issued mixture, feed the lattice forecast/emergent/growth feedback into the next token's mixture temperature, score the hybrid top-1 forecast in the ledger, and feed TM burst rate as lattice channel 1 when two or more channels are configured. The two rows above are the earlier smoke runs of the token-prediction and scope-creation path; rerun with `holon.bench.unified/run-bench` (see `src/holon/bench/unified.clj`) and expect the extra growth/forecast fields in the returned stats.
