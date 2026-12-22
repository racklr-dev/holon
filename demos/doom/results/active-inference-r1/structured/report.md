# Post-review-6 Doom learning evaluation (learning-r2)

- Arms: `sensorimotor-flat`, `sensorimotor-hierarchy` (persistent per scenario/seed; separate from v5, tuning-r1, rfn and hierarchy)
- Frozen reference: `results/effectiveness-v5/summary.edn`
- Seeds: [1 2 3 4 5], episodes/seed: 60, block size: 12
- Source: unknown

## Pooled results

### sensorimotor-flat

| Scenario | n | Mean reward | SD | Mean steps | Reached |
|---|---:|---:|---:|---:|---:|
| basic | 6 | -194.667 | 223.398 | 48.7 | 2 |

### sensorimotor-hierarchy

| Scenario | n | Mean reward | SD | Mean steps | Reached |
|---|---:|---:|---:|---:|---:|
| basic | 0 | 0.000 | 0.000 | 0.0 | 0 |


## Frozen v5 comparisons (arm - frozen, paired seeds)

### sensorimotor-flat
- basic vs `agent`: new -194.667 vs frozen 17.717 (diff -212.383, paired 95% CI -410.083..-53.033, reached 2 vs 237)
- basic vs `linear-q`: new -194.667 vs frozen -72.080 (diff -122.587, paired 95% CI -392.200..238.517, reached 2 vs 164)
- basic vs `scripted`: new -194.667 vs frozen 57.027 (diff -251.693, paired 95% CI -442.100..-116.617, reached 2 vs 287)
- basic vs `random`: new -194.667 vs frozen -142.697 (diff -51.970, paired 95% CI -273.833..92.517, reached 2 vs 108)
### sensorimotor-hierarchy
- basic vs `agent`: new 0.000 vs frozen 17.717 (diff -17.717, paired 95% CI 0.000..0.000, reached 0 vs 237)
- basic vs `linear-q`: new 0.000 vs frozen -72.080 (diff 72.080, paired 95% CI 0.000..0.000, reached 0 vs 164)
- basic vs `scripted`: new 0.000 vs frozen 57.027 (diff -57.027, paired 95% CI 0.000..0.000, reached 0 vs 287)
- basic vs `random`: new 0.000 vs frozen -142.697 (diff 142.697, paired 95% CI 0.000..0.000, reached 0 vs 108)

## Paired arm comparison (hierarchy - flat, paired seeds)

- basic hierarchy - flat: 0.000 (paired 95% CI NaN..NaN; means 0.000 vs -194.667; reached 0 vs 2)

## Learning and runtime diagnostics

### sensorimotor-flat
- basic: progress `insufficient-data`, capacity `headroom`, recommendation `collect-more-episodes`; mean drive 3.338, curiosity 0.0000, credit 0.000, efe-fallback 0.028
### sensorimotor-hierarchy
- basic: progress `insufficient-data`, capacity `insufficient-data`, recommendation `collect-more-episodes`; mean drive 0.000, curiosity 0.0000, credit 0.000, efe-fallback 0.000

## Block learning curves

- sensorimotor-flat basic 12-episode blocks mean(reached/n): 0:-194.7(2/6)
- sensorimotor-hierarchy basic 12-episode blocks mean(reached/n): 

## Hierarchy diagnostics (sensorimotor-hierarchy)

- basic structure: max-levels 0, final-level-counts {}, relational-step-fraction 0.000, level-2+-fraction 0.000, active-level-fractions {}, final-levels []; spawns 0 splits 0 merges 0 consolidations 0; spawn-criteria evals 0 statuses {} reasons {} candidate-means {}
- basic precision: raw 0.000 effective 0.000 gate 0.000 positive-fraction 0.000 attenuation {}; confidence margin 0.000 efe 0.000 uncertainty 0.000; active-option-kind-fractions {} selected-option-kinds {}
- basic dynamics: interrupts 0 causes {} mean-elapsed 0.00, relabels 0 (events 0), failures 0.00 damage 0.00; sojourn n 0 mean 0.00 max 0; observed terminations 0 mean-duration 0.00 max 0.00, final duration posterior mean 0.00 max-upper 0; habitual confidence 0.000 selectivity 0.000 gap 0.000 agreement 0.000

No defaults or accepted artifacts were changed; adoption is not automatic.
