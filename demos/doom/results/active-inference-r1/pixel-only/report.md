# Post-review-6 Doom learning evaluation (learning-r2)

- Arms: `sensorimotor-flat`, `sensorimotor-hierarchy` (persistent per scenario/seed; separate from v5, tuning-r1, rfn and hierarchy)
- Frozen reference: `results/effectiveness-v5/summary.edn`
- Seeds: [1 2 3 4 5], episodes/seed: 60, block size: 12
- Source: unknown

## Pooled results

### sensorimotor-flat

| Scenario | n | Mean reward | SD | Mean steps | Reached |
|---|---:|---:|---:|---:|---:|
| basic_pixels | 6 | -196.333 | 225.110 | 48.7 | 2 |

### sensorimotor-hierarchy

| Scenario | n | Mean reward | SD | Mean steps | Reached |
|---|---:|---:|---:|---:|---:|
| basic_pixels | 0 | 0.000 | 0.000 | 0.0 | 0 |


## Frozen v5 comparisons (arm - frozen, paired seeds)

### sensorimotor-flat
### sensorimotor-hierarchy

## Paired arm comparison (hierarchy - flat, paired seeds)

- basic_pixels hierarchy - flat: 0.000 (paired 95% CI NaN..NaN; means 0.000 vs -196.333; reached 0 vs 2)

## Learning and runtime diagnostics

### sensorimotor-flat
- basic_pixels: progress `insufficient-data`, capacity `headroom`, recommendation `collect-more-episodes`; mean drive 1.880, curiosity 0.0000, credit 0.000, efe-fallback 0.028
### sensorimotor-hierarchy
- basic_pixels: progress `insufficient-data`, capacity `insufficient-data`, recommendation `collect-more-episodes`; mean drive 0.000, curiosity 0.0000, credit 0.000, efe-fallback 0.000

## Block learning curves

- sensorimotor-flat basic_pixels 12-episode blocks mean(reached/n): 0:-196.3(2/6)
- sensorimotor-hierarchy basic_pixels 12-episode blocks mean(reached/n): 

## Hierarchy diagnostics (sensorimotor-hierarchy)

- basic_pixels structure: max-levels 0, final-level-counts {}, relational-step-fraction 0.000, level-2+-fraction 0.000, active-level-fractions {}, final-levels []; spawns 0 splits 0 merges 0 consolidations 0; spawn-criteria evals 0 statuses {} reasons {} candidate-means {}
- basic_pixels precision: raw 0.000 effective 0.000 gate 0.000 positive-fraction 0.000 attenuation {}; confidence margin 0.000 efe 0.000 uncertainty 0.000; active-option-kind-fractions {} selected-option-kinds {}
- basic_pixels dynamics: interrupts 0 causes {} mean-elapsed 0.00, relabels 0 (events 0), failures 0.00 damage 0.00; sojourn n 0 mean 0.00 max 0; observed terminations 0 mean-duration 0.00 max 0.00, final duration posterior mean 0.00 max-upper 0; habitual confidence 0.000 selectivity 0.000 gap 0.000 agreement 0.000

No defaults or accepted artifacts were changed; adoption is not automatic.
