# bnm-compat

Drop-in `bnm.core` facade backed by the generic Holon lattice engine. The
engine under `holon/src` has no bnm domain code; configuration mapping, bnm
ontology kinds/channels, weekly ingestion, snapshot conversion and evaluation
live in this project.

## Layout

- `src/bnm/core.clj` — newsroom-compatible API (`create`, `load`, `save!`,
  `add-events`, `add-coverage`, `outlook`, `record`, `drivers`, `label`,
  `restructure`, `flush-bins`, `register`, `period-eve?`, `risks`,
  `connections`).
- `src/bnm_compat/` — adapter, wrapper state/learning, outlook/track,
  compat store (save-what-changed, `import!`, drivers), legacy snapshot
  translation and slice evaluation.
- `scenarios/src/bnm_scenario/` — deterministic pure-data synthetic and
  newsroom-like slice generators plus the shared scenario interpreter.
- `oracle/` — bnm-only-classpath runner that produces the parity artifacts.
- `fixtures/` — committed oracle artifacts and the synthetic bnm format-3
  snapshot fixture.
- `results/` — committed newsroom-like slice metrics report.

## Test and oracle

```bash
cd projects/bnm-compat
jolt -M:test
# regenerate oracle artifacts from the read-only bnm checkout:
BNM_DIR=/path/to/bayesian-news-model ./oracle/run.sh synthetic
BNM_DIR=/path/to/bayesian-news-model ./oracle/run.sh slice
BNM_DIR=/path/to/bayesian-news-model ./oracle/run.sh snapshot
# snapshot accepts explicit outputs: ./oracle/run.sh snapshot seed.bnm expected.edn
```

The project's `src` precedes the bnm dependency on Jolt's classpath, so
`bnm.core` resolves to the facade here and to the real library in the oracle
runner (which uses a temp deps.edn without `src`). `src/holon` stays untouched.
