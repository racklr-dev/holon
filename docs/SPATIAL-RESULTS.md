# Spatial-structure S1 results (partial harness run)

Status: **incomplete — E1/E2 harness run; E3/E4/E5 not yet executed.**
Frozen pre-registration: docs/SPATIAL-DESIGN.md (amendments through 2bf52d8,
pre-evaluation init correction ce12deb). Held-out exclusion test
`holon.spatial-eval-test` passes mechanically (held-out pair absent from
temporal and every hint source, combined, and scrambled/random controls).

E1 (synthetic ring-with-held-out-edges, seeds 1-5, n=32; held-out 20% edges
excluded from relations and temporal stream; proximity = inverse dodeca hop)
mean ROC-AUC by arm: temporal-only 0.461, hints-only 0.188, combined 0.391,
random 0.625, scrambled 0.636. Gates: combined beats random FAIL, combined
beats temporal-only FAIL. Raw per-arm rows: results/spatial-s1/e1-trials.jsonl;
summary results/spatial-s1/e1.edn.

E2 (ring/torus/tree/clusters, seeds 1-5, zero-shot edges excluded from hints
and training walk; simple token/where readout predictor) zero-shot-edge mean
accuracy: hybrid 0.0, P1/k0 0.0, P1/k1 0.0, P2/k0 0.0, random P1/k0 0.0,
scrambled P1/k0 0.0. Primary P1/k0 gate FAIL (no improvement over hybrid);
seen-edge regression gate PASS. Raw rows results/spatial-s1/e2-trials.jsonl;
summary results/spatial-s1/e2.edn.

E3 (single-repo holon@567f563), E4 (Doom calibration/tracker A/B/latency),
E5 (offline wall/peak-memory/table-bytes per dataset report) remain to be
implemented/run; no adoption/defaults change; no critic/credit claims.
Fixtures/no defaults changed.
