# Opt-in feature providers (adaptive spiking and GLA hidden outputs)

`holon.features.providers` supplies deterministic, opt-in feature providers.
Default behavior is unchanged: when no provider is configured, hybrid, unified,
and sensorimotor runtime paths never call provider code and retain their
existing outputs/artifacts.

## Provider API

A provider is a map `{:source keyword :width positive-int :provide (fn [ctx] result)}`
where `result` is `{:source :width :bits (sparse active bit indices)
:diagnostics (EDN-safe map)}`.

Factories:

- `(make-adaptive-provider {:width W :k 3.0 :vector-fn f})` uses
  `holon.encoders.adaptive` (adaptive-threshold counts + bidirectional bitwise
  coding) and projects nonzero spike bits modulo `W`. Default `vector-fn`
  reads `ctx :vector`, falling back to sorted
  `ctx :sensory-observation :scalars`.
- `(make-gla-hidden-provider {:model gla :width W :k 3.0 :tokens-fn f})` runs
  the GLA model on `ctx :tokens` (default) and encodes the final hidden output
  `:o` with the adaptive encoder into `W` sparse bits.
- `collect-features` projects provider bits to a target width and returns
  `:sources` and `:diagnostics`; `merge-bits` unions feature sets. Providers
  are validated by `validate-providers`.

## Wiring

- **Hybrid** (`holon.model.hybrid/make-hybrid`): `:feature-providers` is
  optional (default nil). When set, provider bits are projected to
  `:apical-input-size` and merged into the apical context SDR used by TM
  (requires `:apical-input-size > 0` for state effects; diagnostics are
  reported regardless). Step info exposes `:feature-sources`,
  `:feature-provider-diagnostics`, `:feature-bits`, and the merged
  `:apical-input`.
- **Unified** (`holon.model.unified/make-unified`): `:feature-providers` is
  optional (default nil) and forwarded to the hybrid; provider bits also
  augment the scope/lattice observation SDR (projected to scope `:n`). Step
  info carries the same diagnostics/source fields.
- **Sensorimotor runtime** (`holon.sensorimotor.runtime/make-runtime`):
  `:feature-providers` (top-level or in `:config`) augments the gated sensory
  feature vector before spatial pooling/TM/scope/joint-SDR use, projected to
  the feature-space width. Provider diagnostics are stored in
  `state :stage-info :feature-providers` and surfaced in runtime telemetry as
  `:feature-providers` and `:feature-sources`; default-off telemetry omits
  these keys. Snapshots/restores remain deterministic because diagnostics are
  plain EDN maps and providers are stateless pure functions.

## Feature source selection and limitations

- Source selection is explicit: only configured `:feature-providers` run;
  `:feature-sources` lists provider `:source` keywords in order. Adaptive
  sources describe sparse continuous-channel codes; `:gla-hidden` exposes the
  GLA expert's hidden output as additional features.
- GLA remains one compressed-memory expert alongside TM, local SWA, delta
  memory and explicit scope/lattice hierarchy. Feature providers do not
  replace those memories or make linear attention the sole long-horizon
  memory (SpikingBrain Table 12 notes linear attention fails exact recall).
- GLA hidden providers call forward inference for their token prefix; use
  them on opt-in paths where the extra compute is acceptable. Providers are
  pure/deterministic and carry no RNG state.
