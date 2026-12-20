# Scale-preserving upcycling and growth splitting

`holon.growth` implements the pure upcycling rules from SpikingBrain (MoE
upcycling, Eq. 18): cloning a dense expert into `S` shared plus `N` routed
experts with top-`k` routing and scaling cloned outputs by

```
alpha = (S + k/N)^(-1/3)
```

(see `split-scale`). For the SpikingBrain-76B setting `S=1, k=1, N=16` this
gives `alpha = 0.98`.

## Pure helpers

- `split-scale` validates finite `S >= 0` and integer `1 <= k <= N` and
  returns `alpha`. Random-noise symmetry breaking is never used.
- `split-unit` splits one linear unit into `k+1` clones with identical
  incoming weights and outgoing weights scaled by
  `output-scale / ((k+1) * alpha)`, with each clone's output scale set to
  `alpha`. The sum of clone outputs equals the original unit output exactly.
- `upcycle-expert` deep-clones a parameter map into `S` shared and `N` routed
  clones, attaches `:output-scale alpha`, and returns mixture weight
  `1 / ((S+k) * alpha)`. Mixing `S+k` active clones as
  `mixture-weight * output-scale * expert-output` reproduces the pre-split
  output exactly, while pool/router evidence can also update all clones.

The tests in `test/holon/growth_csr5_test.clj` verify exact pre/post outputs
on readout weights, habitual Q values and TD errors, and GLA expert
probabilities/log-loss/Brier scores, plus parameter clone isolation,
deterministic behavior and validation failures.

## Wiring

- `holon.scope.runtime/force-grow!` accepts `{:growth-mode :scale-preserving}`.
  On surprise growth `holon.scope.discover/force-observe!` clones the nearest
  existing centroid at each level and rescales it by `split-scale` using the
  pre-growth level count `N`, `S=1, k=1` (overridable with `:scale-base` and
  `:k`). Existing centroids, prior scope paths and existing lattice node state
  are unchanged.
- `holon.model.unified/make-unified` accepts `:growth-mode :fresh` (default,
  existing behavior) or `:scale-preserving`, passed through on controller
  growth events.
- Default growth behavior (`:fresh`, two-arity `force-grow!`) is unchanged and
  keeps allocating fresh centroids from input bits.

## Limitations

- The upcycling scale is an initialization rule: it preserves pre-split
  outputs and calibration/TD quantities at the split point, but once clones
  receive different routing/updates they intentionally specialize.
- Runtime wiring is currently at scope/lattice surprise growth. Readout,
  habitual head and GLA expert copies use the pure helper semantics in tests;
  they have no existing runtime growth trigger to attach to yet.
- Scope centroid splitting scales stored centroid mass; it preserves existing
  cluster paths but does not create independent learned sub-experts.
