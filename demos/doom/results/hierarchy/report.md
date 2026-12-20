# Opt-in hierarchy Doom evaluation (hier)

- Arm: `sensorimotor-hierarchy` (opt-in hierarchy; separate from v5, tuning-r1 and rfn)
- Frozen reference: `results/effectiveness-v5/summary.edn`
- Seeds: [1 2 3 4 5], episodes/seed: 60, block size: 12
- Source: c4cc21d

## Pooled results

| Scenario | n | Mean reward | SD | Mean steps | Reached |
|---|---:|---:|---:|---:|---:|
| basic | 300 | -212.127 | 221.271 | 49.8 | 106 |
| defend_the_center | 300 | -0.983 | 0.128 | 71.0 | 0 |
| health_gathering | 300 | 358.040 | 94.308 | 113.1 | 44 |

## Frozen v5 comparisons (new - frozen, paired seeds)

- basic vs `agent`: new -212.127 vs frozen 17.717 (diff -229.843, paired 95% CI -263.433..-203.327, reached 106 vs 237)
- basic vs `linear-q`: new -212.127 vs frozen -72.080 (diff -140.047, paired 95% CI -190.820..-66.813, reached 106 vs 164)
- basic vs `scripted`: new -212.127 vs frozen 57.027 (diff -269.153, paired 95% CI -313.420..-231.813, reached 106 vs 287)
- basic vs `random`: new -212.127 vs frozen -142.697 (diff -69.430, paired 95% CI -111.517..-36.483, reached 106 vs 108)
- defend_the_center vs `agent`: new -0.983 vs frozen 3.180 (diff -4.163, paired 95% CI -5.193..-2.663, reached 0 vs 216)
- defend_the_center vs `linear-q`: new -0.983 vs frozen 5.873 (diff -6.857, paired 95% CI -7.193..-6.553, reached 0 vs 251)
- defend_the_center vs `scripted`: new -0.983 vs frozen 0.977 (diff -1.960, paired 95% CI -2.080..-1.840, reached 0 vs 79)
- defend_the_center vs `random`: new -0.983 vs frozen 0.580 (diff -1.563, paired 95% CI -1.637..-1.477, reached 0 vs 52)
- health_gathering vs `agent`: new 358.040 vs frozen 466.653 (diff -108.613, paired 95% CI -187.240..-29.987, reached 44 vs 142)
- health_gathering vs `linear-q`: new 358.040 vs frozen 516.267 (diff -158.227, paired 95% CI -213.187..-107.307, reached 44 vs 194)
- health_gathering vs `scripted`: new 358.040 vs frozen 457.640 (diff -99.600, paired 95% CI -146.560..-56.960, reached 44 vs 105)
- health_gathering vs `random`: new 358.040 vs frozen 396.627 (diff -38.587, paired 95% CI -80.107..0.080, reached 44 vs 67)

## Hierarchy diagnostics

- basic structure: max-levels 2, final-level-counts {1 1, 2 2, 3 1, 4 1, 5 1}, relational-step-fraction 0.159, level-2+-fraction 0.000, active-level-fractions {0 0.8449384038564542, 1 0.15506159614354578}, final-levels [{:level 0, :kind :primitive, :seeds 5, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 30}, :mean-failure-count 0.0, :mean-damage-total 0.0} {:level 1, :kind :relational, :seeds 1, :mean-basins 2.0, :max-basins 2, :mean-options 4.0, :mean-transition-rows 2.0, :option-kinds {:reach 2, :stay 2}, :mean-failure-count 2.0, :mean-damage-total 0.0}]; spawns 1 splits 0 merges 0 consolidations 230; spawn-criteria evals 230 statuses {:rejected 230} reasons {:no-relational-level 193, :diameter-within-horizon 37, :insufficient-evidence 37} candidate-means {:n-basins 2.0, :diameter 0.0, :transitions 2.0}
- basic precision: raw 0.017 effective 0.000 gate 0.000 positive-fraction 0.000 attenuation {:total-drive 0.764294161225733, :floor-proximity 0.0, :urgency 0.0013436495715050878, :surprise 0.0}; confidence margin 0.273 efe 0.107 uncertainty 0.961; active-option-kind-fractions {:none 0.8449384038564542, :reach 4.017139796464917E-4, :stay 0.1546598821638993} selected-option-kinds {:reach 1, :stay 60}
- basic dynamics: interrupts 2 causes {:timeout 1, :shock 1} mean-elapsed 8.50, relabels 0 (events 0), failures 2.00 damage 0.00; sojourn n 2316 mean 34.64 max 73; observed terminations 0 mean-duration 0.00 max 0.00, final duration posterior mean 1.05 max-upper 13; habitual confidence 0.160 selectivity 0.274 gap 0.077 agreement 0.113
- defend_the_center structure: max-levels 2, final-level-counts {1 2, 2 2, 3 2, 4 2, 5 2}, relational-step-fraction 0.973, level-2+-fraction 0.000, active-level-fractions {0 0.041113249166940445, 1 0.9588867508330595}, final-levels [{:level 0, :kind :primitive, :seeds 5, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 30}, :mean-failure-count 0.0, :mean-damage-total 0.0} {:level 1, :kind :relational, :seeds 5, :mean-basins 2.0, :max-basins 2, :mean-options 4.0, :mean-transition-rows 4.0, :option-kinds {:reach 10, :stay 10}, :mean-failure-count 45.03254507453651, :mean-damage-total 0.0}]; spawns 5 splits 0 merges 0 consolidations 330; spawn-criteria evals 330 statuses {:rejected 330} reasons {:no-relational-level 8, :diameter-within-horizon 322, :insufficient-evidence 66, :no-sustained-residual 145, :flat 1, :no-spectral-gap 1, :low-timescale-separation 1} candidate-means {:n-basins 1.9968944099378882, :diameter 0.9875776397515528, :transitions 43.737287434302736}
- defend_the_center precision: raw 0.294 effective 0.111 gate 0.349 positive-fraction 0.403 attenuation {:total-drive 1.0908645070556815, :floor-proximity 0.0, :urgency 1.260356807621908, :surprise 0.0}; confidence margin 1.604 efe 0.302 uncertainty 0.621; active-option-kind-fractions {:none 0.041113249166940445, :reach 0.26606279626413853, :stay 0.692823954568921} selected-option-kinds {:reach 446, :stay 414}
- defend_the_center dynamics: interrupts 314 causes {:timeout 140, :shock 174} mean-elapsed 26.33, relabels 0 (events 0), failures 225.16 damage 0.00; sojourn n 20431 mean 20.92 max 92; observed terminations 251 mean-duration 35.21 max 93.00, final duration posterior mean 12.83 max-upper 55; habitual confidence 0.160 selectivity 0.253 gap 0.066 agreement 0.385
- health_gathering structure: max-levels 2, final-level-counts {1 2, 2 2, 3 2, 4 2, 5 2}, relational-step-fraction 0.991, level-2+-fraction 0.000, active-level-fractions {0 0.01812662107993398, 1 0.981873378920066}, final-levels [{:level 0, :kind :primitive, :seeds 5, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 30}, :mean-failure-count 0.0, :mean-damage-total 0.0} {:level 1, :kind :relational, :seeds 5, :mean-basins 2.0, :max-basins 2, :mean-options 4.0, :mean-transition-rows 4.0, :option-kinds {:reach 10, :stay 10}, :mean-failure-count 2.9440340927729287, :mean-damage-total 0.0}]; spawns 5 splits 0 merges 0 consolidations 528; spawn-criteria evals 528 statuses {:rejected 528} reasons {:flat 376, :no-spectral-gap 5, :low-timescale-separation 375, :diameter-within-horizon 528, :insufficient-evidence 142, :no-sustained-residual 243} candidate-means {:n-basins 1.2878787878787878, :diameter 0.9791666666666666, :transitions 31.94597591340648}
- health_gathering precision: raw 0.311 effective 0.146 gate 0.433 positive-fraction 0.554 attenuation {:total-drive 0.4966215500122269, :floor-proximity 0.0, :urgency 1.066759019099269, :surprise 0.0}; confidence margin 1.673 efe 0.314 uncertainty 0.611; active-option-kind-fractions {:none 0.01812662107993398, :reach 0.0017684508370667295, :stay 0.9801049280829993} selected-option-kinds {:reach 10, :stay 652}
- health_gathering dynamics: interrupts 15 causes {:timeout 10, :shock 5} mean-elapsed 8.33, relabels 0 (events 0), failures 14.72 damage 0.00; sojourn n 33313 mean 33.28 max 158; observed terminations 347 mean-duration 66.95 max 151.00, final duration posterior mean 22.20 max-upper 92; habitual confidence 0.160 selectivity 0.815 gap 0.743 agreement 0.832

## Learning and runtime diagnostics

- basic: progress `peaked-declining`, capacity `pressure`, recommendation `reduce-or-regularize`; mean drive 3.402, curiosity 0.0002, credit 0.847, efe-fallback 0.002
- defend_the_center: progress `plateaued`, capacity `pressure`, recommendation `increase-capacity`; mean drive 1.172, curiosity 0.0221, credit -0.077, efe-fallback 0.000
- health_gathering: progress `improving`, capacity `pressure`, recommendation `increase-capacity`; mean drive 0.526, curiosity 0.0280, credit 0.778, efe-fallback 0.000

No defaults or accepted artifacts were changed; adoption is not automatic.
Hierarchy emergence is reported honestly including zero/partial emergence;
rfn used fresh runtimes per episode while this arm persists across episodes.

