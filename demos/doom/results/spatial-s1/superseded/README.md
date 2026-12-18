# Superseded partial harness diagnostics (NOT results)

The E1/E2 outputs in this directory were produced by the partial harness at
commit 5d73245 and are **invalid as evidence** per the S1 evaluation erratum
(docs/SPATIAL-DESIGN.md, evaluation erratum section): E1 AUC orientation and
ties were wrong; E2 ring/tree zero-shot coverage could be zero, the tree
generator omitted right children, the readout could never select an unseen
successor, and temporal-only/hints-only arms were missing. Kept only as
superseded harness diagnostics; do not report them as results.
