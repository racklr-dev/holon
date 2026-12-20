# Doom model-size sweep (model-size-sweep)

- Phase: :screening; variants: (:medium :xlarge); arms: ("medium-flat" "medium-hierarchy" "xlarge-flat" "xlarge-hierarchy")
- Frozen reference: `results/effectiveness-v5/summary.edn`
- Source: a9a0086

## Screening results

| Scenario | Arm | n | Mean reward | SD | Mean steps | Reached |
|---|---|---:|---:|---:|---:|---:|
| medium-flat | basic | 120 | -192.175 | 241.979 | 43.9 | 52 |
| medium-flat | defend_the_center | 120 | -0.983 | 0.129 | 71.7 | 0 |
| medium-flat | health_gathering | 120 | 343.100 | 90.296 | 109.7 | 15 |
| medium-hierarchy | basic | 120 | -192.175 | 241.979 | 43.9 | 52 |
| medium-hierarchy | defend_the_center | 120 | -0.992 | 0.091 | 71.6 | 0 |
| medium-hierarchy | health_gathering | 120 | 380.967 | 111.088 | 117.5 | 23 |
| xlarge-flat | basic | 120 | -191.842 | 241.765 | 43.9 | 52 |
| xlarge-flat | defend_the_center | 120 | -0.950 | 0.219 | 71.6 | 0 |
| xlarge-flat | health_gathering | 120 | 286.133 | 16.970 | 96.5 | 0 |
| xlarge-hierarchy | basic | 120 | -191.842 | 241.765 | 43.9 | 52 |
| xlarge-hierarchy | defend_the_center | 120 | -1.000 | 0.000 | 71.7 | 0 |
| xlarge-hierarchy | health_gathering | 120 | 401.667 | 98.659 | 123.3 | 30 |

## Variant vs medium baseline (variant - medium, paired seeds)

- vs-medium xlarge-flat basic: diff 0.333 (95% CI 0.000..0.667, means -191.842 vs -192.175)
- vs-medium xlarge-flat defend_the_center: diff 0.033 (95% CI 0.000..0.067, means -0.950 vs -0.983)
- vs-medium xlarge-flat health_gathering: diff -56.967 (95% CI -115.000..1.067, means 286.133 vs 343.100)
- vs-medium xlarge-hierarchy basic: diff 0.333 (95% CI 0.000..0.667, means -191.842 vs -192.175)
- vs-medium xlarge-hierarchy defend_the_center: diff -0.008 (95% CI -0.017..0.000, means -1.000 vs -0.992)
- vs-medium xlarge-hierarchy health_gathering: diff 20.700 (95% CI 15.333..26.067, means 401.667 vs 380.967)

## Frozen v5 comparisons

### medium-flat
- basic vs `agent`: new -192.175 vs frozen 17.717 (diff -209.892, paired 95% CI -215.467..-198.633, reached 52 vs 237)
- basic vs `linear-q`: new -192.175 vs frozen -72.080 (diff -120.095, paired 95% CI -217.233..-151.200, reached 52 vs 164)
- basic vs `scripted`: new -192.175 vs frozen 57.027 (diff -249.202, paired 95% CI -274.250..-216.950, reached 52 vs 287)
- basic vs `random`: new -192.175 vs frozen -142.697 (diff -49.478, paired 95% CI -48.717..-18.133, reached 52 vs 108)
- defend_the_center vs `agent`: new -0.983 vs frozen 3.180 (diff -4.163, paired 95% CI -5.500..-4.317, reached 0 vs 216)
- defend_the_center vs `linear-q`: new -0.983 vs frozen 5.873 (diff -6.857, paired 95% CI -7.017..-6.850, reached 0 vs 251)
- defend_the_center vs `scripted`: new -0.983 vs frozen 0.977 (diff -1.960, paired 95% CI -2.050..-1.817, reached 0 vs 79)
- defend_the_center vs `random`: new -0.983 vs frozen 0.580 (diff -1.563, paired 95% CI -1.667..-1.500, reached 0 vs 52)
- health_gathering vs `agent`: new 343.100 vs frozen 466.653 (diff -123.553, paired 95% CI -204.733..-191.600, reached 15 vs 142)
- health_gathering vs `linear-q`: new 343.100 vs frozen 516.267 (diff -173.167, paired 95% CI -248.267..-73.000, reached 15 vs 194)
- health_gathering vs `scripted`: new 343.100 vs frozen 457.640 (diff -114.540, paired 95% CI -177.400..-26.267, reached 15 vs 105)
- health_gathering vs `random`: new 343.100 vs frozen 396.627 (diff -53.527, paired 95% CI -103.267..5.800, reached 15 vs 67)
### medium-hierarchy
- basic vs `agent`: new -192.175 vs frozen 17.717 (diff -209.892, paired 95% CI -215.467..-198.633, reached 52 vs 237)
- basic vs `linear-q`: new -192.175 vs frozen -72.080 (diff -120.095, paired 95% CI -217.233..-151.200, reached 52 vs 164)
- basic vs `scripted`: new -192.175 vs frozen 57.027 (diff -249.202, paired 95% CI -274.250..-216.950, reached 52 vs 287)
- basic vs `random`: new -192.175 vs frozen -142.697 (diff -49.478, paired 95% CI -48.717..-18.133, reached 52 vs 108)
- defend_the_center vs `agent`: new -0.992 vs frozen 3.180 (diff -4.172, paired 95% CI -5.533..-4.300, reached 0 vs 216)
- defend_the_center vs `linear-q`: new -0.992 vs frozen 5.873 (diff -6.865, paired 95% CI -7.000..-6.883, reached 0 vs 251)
- defend_the_center vs `scripted`: new -0.992 vs frozen 0.977 (diff -1.968, paired 95% CI -2.033..-1.850, reached 0 vs 79)
- defend_the_center vs `random`: new -0.992 vs frozen 0.580 (diff -1.572, paired 95% CI -1.650..-1.533, reached 0 vs 52)
- health_gathering vs `agent`: new 380.967 vs frozen 466.653 (diff -85.687, paired 95% CI -230.800..-89.800, reached 23 vs 142)
- health_gathering vs `linear-q`: new 380.967 vs frozen 516.267 (diff -135.300, paired 95% CI -146.467..-99.067, reached 23 vs 194)
- health_gathering vs `scripted`: new 380.967 vs frozen 457.640 (diff -76.673, paired 95% CI -75.600..-52.333, reached 23 vs 105)
- health_gathering vs `random`: new 380.967 vs frozen 396.627 (diff -15.660, paired 95% CI -20.267..-1.467, reached 23 vs 67)
### xlarge-flat
- basic vs `agent`: new -191.842 vs frozen 17.717 (diff -209.558, paired 95% CI -215.467..-197.967, reached 52 vs 237)
- basic vs `linear-q`: new -191.842 vs frozen -72.080 (diff -119.762, paired 95% CI -217.233..-150.533, reached 52 vs 164)
- basic vs `scripted`: new -191.842 vs frozen 57.027 (diff -248.868, paired 95% CI -274.250..-216.283, reached 52 vs 287)
- basic vs `random`: new -191.842 vs frozen -142.697 (diff -49.145, paired 95% CI -48.717..-17.467, reached 52 vs 108)
- defend_the_center vs `agent`: new -0.950 vs frozen 3.180 (diff -4.130, paired 95% CI -5.433..-4.317, reached 0 vs 216)
- defend_the_center vs `linear-q`: new -0.950 vs frozen 5.873 (diff -6.823, paired 95% CI -7.017..-6.783, reached 0 vs 251)
- defend_the_center vs `scripted`: new -0.950 vs frozen 0.977 (diff -1.927, paired 95% CI -2.050..-1.750, reached 0 vs 79)
- defend_the_center vs `random`: new -0.950 vs frozen 0.580 (diff -1.530, paired 95% CI -1.667..-1.433, reached 0 vs 52)
- health_gathering vs `agent`: new 286.133 vs frozen 466.653 (diff -180.520, paired 95% CI -319.733..-190.533, reached 0 vs 142)
- health_gathering vs `linear-q`: new 286.133 vs frozen 516.267 (diff -230.133, paired 95% CI -247.200..-188.000, reached 0 vs 194)
- health_gathering vs `scripted`: new 286.133 vs frozen 457.640 (diff -171.507, paired 95% CI -176.333..-141.267, reached 0 vs 105)
- health_gathering vs `random`: new 286.133 vs frozen 396.627 (diff -110.493, paired 95% CI -109.200..-102.200, reached 0 vs 67)
### xlarge-hierarchy
- basic vs `agent`: new -191.842 vs frozen 17.717 (diff -209.558, paired 95% CI -215.467..-197.967, reached 52 vs 237)
- basic vs `linear-q`: new -191.842 vs frozen -72.080 (diff -119.762, paired 95% CI -217.233..-150.533, reached 52 vs 164)
- basic vs `scripted`: new -191.842 vs frozen 57.027 (diff -248.868, paired 95% CI -274.250..-216.283, reached 52 vs 287)
- basic vs `random`: new -191.842 vs frozen -142.697 (diff -49.145, paired 95% CI -48.717..-17.467, reached 52 vs 108)
- defend_the_center vs `agent`: new -1.000 vs frozen 3.180 (diff -4.180, paired 95% CI -5.533..-4.317, reached 0 vs 216)
- defend_the_center vs `linear-q`: new -1.000 vs frozen 5.873 (diff -6.873, paired 95% CI -7.017..-6.883, reached 0 vs 251)
- defend_the_center vs `scripted`: new -1.000 vs frozen 0.977 (diff -1.977, paired 95% CI -2.050..-1.850, reached 0 vs 79)
- defend_the_center vs `random`: new -1.000 vs frozen 0.580 (diff -1.580, paired 95% CI -1.667..-1.533, reached 0 vs 52)
- health_gathering vs `agent`: new 401.667 vs frozen 466.653 (diff -64.987, paired 95% CI -204.733..-74.467, reached 30 vs 142)
- health_gathering vs `linear-q`: new 401.667 vs frozen 516.267 (diff -114.600, paired 95% CI -131.133..-73.000, reached 30 vs 194)
- health_gathering vs `scripted`: new 401.667 vs frozen 457.640 (diff -55.973, paired 95% CI -60.267..-26.267, reached 30 vs 105)
- health_gathering vs `random`: new 401.667 vs frozen 396.627 (diff 5.040, paired 95% CI 5.800..13.867, reached 30 vs 67)

## Hierarchy vs flat per variant

- medium basic hierarchy - flat: 0.000 (95% CI 0.000..0.000, means -192.175 vs -192.175)
- medium defend_the_center hierarchy - flat: -0.008 (95% CI -0.033..0.017, means -0.992 vs -0.983)
- medium health_gathering hierarchy - flat: 37.867 (95% CI -26.067..101.800, means 380.967 vs 343.100)
- xlarge basic hierarchy - flat: 0.000 (95% CI 0.000..0.000, means -191.842 vs -191.842)
- xlarge defend_the_center hierarchy - flat: -0.050 (95% CI -0.100..0.000, means -1.000 vs -0.950)
- xlarge health_gathering hierarchy - flat: 115.533 (95% CI 115.000..116.067, means 401.667 vs 286.133)

## Diagnostics and learning curves

### medium-flat
- basic: progress `peaked-declining`, capacity `pressure`, recommendation `reduce-or-regularize`; mean drive 3.408, curiosity 0.0000, credit 0.995, efe-fallback 0.002
- defend_the_center: progress `improving`, capacity `pressure`, recommendation `increase-capacity`; mean drive 0.778, curiosity 0.0333, credit -0.072, efe-fallback 0.000
- health_gathering: progress `improving`, capacity `headroom`, recommendation `continue-training`; mean drive 0.535, curiosity 0.0291, credit 0.768, efe-fallback 0.000
- medium-flat basic blocks: 0:-146.4 12:-265.1 24:-138.4 36:-164.6 48:-246.4
- medium-flat defend_the_center blocks: 0:-1.0 12:-1.0 24:-1.0 36:-1.0 48:-1.0
- medium-flat health_gathering blocks: 0:355.0 12:345.5 24:340.2 36:326.7 48:348.2
### medium-hierarchy
- basic: progress `peaked-declining`, capacity `pressure`, recommendation `reduce-or-regularize`; mean drive 3.408, curiosity 0.0000, credit 0.995, efe-fallback 0.002
- defend_the_center: progress `plateaued`, capacity `pressure`, recommendation `increase-capacity`; mean drive 1.540, curiosity 0.0157, credit -0.081, efe-fallback 0.000
- health_gathering: progress `plateaued`, capacity `pressure`, recommendation `increase-capacity`; mean drive 0.513, curiosity 0.0321, credit 0.796, efe-fallback 0.000
- medium-hierarchy basic blocks: 0:-146.4 12:-265.1 24:-138.4 36:-164.6 48:-246.4
- medium-hierarchy defend_the_center blocks: 0:-1.0 12:-1.0 24:-1.0 36:-1.0 48:-1.0
- medium-hierarchy health_gathering blocks: 0:361.7 12:395.3 24:404.5 36:357.7 48:385.7
### xlarge-flat
- basic: progress `peaked-declining`, capacity `headroom`, recommendation `reduce-or-regularize`; mean drive 3.406, curiosity 0.0000, credit 0.995, efe-fallback 0.002
- defend_the_center: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 1.202, curiosity 0.0234, credit -0.073, efe-fallback 0.000
- health_gathering: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 0.585, curiosity 0.0293, credit 0.732, efe-fallback 0.000
- xlarge-flat basic blocks: 0:-144.7 12:-265.1 24:-138.4 36:-164.6 48:-246.4
- xlarge-flat defend_the_center blocks: 0:-1.0 12:-1.0 24:-1.0 36:-0.9 48:-0.9
- xlarge-flat health_gathering blocks: 0:294.7 12:284.0 24:284.0 36:284.0 48:284.0
### xlarge-hierarchy
- basic: progress `peaked-declining`, capacity `headroom`, recommendation `reduce-or-regularize`; mean drive 3.406, curiosity 0.0000, credit 0.995, efe-fallback 0.002
- defend_the_center: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 1.539, curiosity 0.0156, credit -0.082, efe-fallback 0.000
- health_gathering: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 0.495, curiosity 0.0286, credit 0.804, efe-fallback 0.000
- xlarge-hierarchy basic blocks: 0:-144.7 12:-265.1 24:-138.4 36:-164.6 48:-246.4
- xlarge-hierarchy defend_the_center blocks: 0:-1.0 12:-1.0 24:-1.0 36:-1.0 48:-1.0
- xlarge-hierarchy health_gathering blocks: 0:444.8 12:397.5 24:398.8 36:370.8 48:396.3

## Hierarchy diagnostics

basic structure: max-levels 1, final-level-counts {4 1, 5 1}, relational-step-fraction 0.000, level-2+-fraction 0.000, active-level-fractions {0 1.0}, final-levels [{:level 0, :kind :primitive, :seeds 2, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 12}, :mean-failure-count 0.0, :mean-damage-total 0.0}]; spawns 0 splits 0 merges 0 consolidations 81; spawn-criteria evals 81 statuses {:rejected 81} reasons {:no-relational-level 81} candidate-means {:n-basins 0.0, :diameter 0.0, :transitions 0.0} | basic precision: raw 0.000 effective 0.000 gate 0.000 positive-fraction 0.000 attenuation {:total-drive 0.0, :floor-proximity 0.0, :urgency 0.0, :surprise 0.0}; confidence margin 0.000 efe 0.000 uncertainty 0.000; active-option-kind-fractions {:none 1.0} selected-option-kinds {} | basic dynamics: interrupts 0 causes {} mean-elapsed 0.00, relabels 0 (events 0), failures 0.00 damage 0.00; sojourn n 0 mean 0.00 max 0; observed terminations 0 mean-duration 0.00 max 0.00, final duration posterior mean 0.00 max-upper 0; habitual confidence 0.160 selectivity 0.289 gap 0.103 agreement 0.162 | - medium-hierarchy basic goal-blocks: active-ids 0.00 peak-levels 0.00 step-mean-levels 0.00 peak-sdr-bits 0
defend_the_center structure: max-levels 2, final-level-counts {4 2, 5 2}, relational-step-fraction 0.977, level-2+-fraction 0.000, active-level-fractions {0 0.036304398417500584, 1 0.9636956015824995}, final-levels [{:level 0, :kind :primitive, :seeds 2, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 12}, :mean-failure-count 0.0, :mean-damage-total 0.0} {:level 1, :kind :relational, :seeds 2, :mean-basins 2.0, :max-basins 2, :mean-options 4.0, :mean-transition-rows 4.0, :option-kinds {:reach 4, :stay 4}, :mean-failure-count 43.67118943284248, :mean-damage-total 0.0}]; spawns 2 splits 0 merges 0 consolidations 133; spawn-criteria evals 133 statuses {:rejected 133} reasons {:no-relational-level 3, :diameter-within-horizon 130, :insufficient-evidence 13, :no-sustained-residual 24} candidate-means {:n-basins 2.0, :diameter 1.0, :transitions 69.01267650451263} | defend_the_center precision: raw 0.522 effective 0.088 gate 0.162 positive-fraction 0.219 attenuation {:total-drive 1.4601313443859467, :floor-proximity 0.0, :urgency 1.355684489178497, :surprise 0.0}; confidence margin 1.386 efe 0.539 uncertainty 0.715; active-option-kind-fractions {:none 0.036304398417500584, :reach 0.42064230858738655, :stay 0.5430532929951128} selected-option-kinds {:reach 167, :stay 207} | defend_the_center dynamics: interrupts 154 causes {:timeout 84, :shock 70} mean-elapsed 25.34, relabels 0 (events 0), failures 87.34 damage 0.00; sojourn n 8282 mean 17.64 max 76; observed terminations 220 mean-duration 19.91 max 77.00, final duration posterior mean 12.05 max-upper 54; habitual confidence 0.160 selectivity 0.299 gap 0.122 agreement 0.613 | - medium-hierarchy defend_the_center goal-blocks: active-ids 3.93 peak-levels 0.98 step-mean-levels 0.98 peak-sdr-bits 4
health_gathering structure: max-levels 2, final-level-counts {4 2, 5 2}, relational-step-fraction 0.991, level-2+-fraction 0.000, active-level-fractions {0 0.01744186046511628, 1 0.9825581395348837}, final-levels [{:level 0, :kind :primitive, :seeds 2, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 12}, :mean-failure-count 0.0, :mean-damage-total 0.0} {:level 1, :kind :relational, :seeds 2, :mean-basins 2.0, :max-basins 2, :mean-options 4.0, :mean-transition-rows 4.0, :option-kinds {:reach 4, :stay 4}, :mean-failure-count 2.5125614318366845, :mean-damage-total 0.0}]; spawns 2 splits 0 merges 0 consolidations 219; spawn-criteria evals 219 statuses {:rejected 219} reasons {:flat 184, :no-spectral-gap 2, :low-timescale-separation 184, :diameter-within-horizon 219, :insufficient-evidence 28, :no-sustained-residual 102} candidate-means {:n-basins 1.1598173515981736, :diameter 0.9817351598173516, :transitions 58.08504556312111} | health_gathering precision: raw 0.624 effective 0.289 gate 0.440 positive-fraction 0.564 attenuation {:total-drive 0.48444704448718295, :floor-proximity 0.0, :urgency 1.0954339194554736, :surprise 0.0}; confidence margin 1.917 efe 0.635 uncertainty 0.553; active-option-kind-fractions {:none 0.01744186046511628, :reach 0.0017016449234259785, :stay 0.9808564946114577} selected-option-kinds {:reach 4, :stay 269} | health_gathering dynamics: interrupts 6 causes {:timeout 4, :shock 2} mean-elapsed 8.33, relabels 0 (events 0), failures 5.03 damage 0.00; sojourn n 13858 mean 35.21 max 158; observed terminations 267 mean-duration 51.72 max 159.00, final duration posterior mean 27.65 max-upper 93; habitual confidence 0.160 selectivity 0.889 gap 0.850 agreement 0.917 | - medium-hierarchy health_gathering goal-blocks: active-ids 3.97 peak-levels 1.00 step-mean-levels 0.99 peak-sdr-bits 4
basic structure: max-levels 1, final-level-counts {4 1, 5 1}, relational-step-fraction 0.000, level-2+-fraction 0.000, active-level-fractions {0 1.0}, final-levels [{:level 0, :kind :primitive, :seeds 2, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 12}, :mean-failure-count 0.0, :mean-damage-total 0.0}]; spawns 0 splits 0 merges 0 consolidations 81; spawn-criteria evals 81 statuses {:rejected 81} reasons {:no-relational-level 81} candidate-means {:n-basins 0.0, :diameter 0.0, :transitions 0.0} | basic precision: raw 0.000 effective 0.000 gate 0.000 positive-fraction 0.000 attenuation {:total-drive 0.0, :floor-proximity 0.0, :urgency 0.0, :surprise 0.0}; confidence margin 0.000 efe 0.000 uncertainty 0.000; active-option-kind-fractions {:none 1.0} selected-option-kinds {} | basic dynamics: interrupts 0 causes {} mean-elapsed 0.00, relabels 0 (events 0), failures 0.00 damage 0.00; sojourn n 0 mean 0.00 max 0; observed terminations 0 mean-duration 0.00 max 0.00, final duration posterior mean 0.00 max-upper 0; habitual confidence 0.160 selectivity 0.277 gap 0.098 agreement 0.172 | - xlarge-hierarchy basic goal-blocks: active-ids 0.00 peak-levels 0.00 step-mean-levels 0.00 peak-sdr-bits 0
defend_the_center structure: max-levels 2, final-level-counts {4 2, 5 2}, relational-step-fraction 0.977, level-2+-fraction 0.000, active-level-fractions {0 0.036283288754506336, 1 0.9637167112454936}, final-levels [{:level 0, :kind :primitive, :seeds 2, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 12}, :mean-failure-count 0.0, :mean-damage-total 0.0} {:level 1, :kind :relational, :seeds 2, :mean-basins 2.0, :max-basins 2, :mean-options 4.0, :mean-transition-rows 4.0, :option-kinds {:reach 4, :stay 4}, :mean-failure-count 43.67118943284248, :mean-damage-total 0.0}]; spawns 2 splits 0 merges 0 consolidations 133; spawn-criteria evals 133 statuses {:rejected 133} reasons {:no-relational-level 3, :diameter-within-horizon 130, :insufficient-evidence 14, :no-sustained-residual 21} candidate-means {:n-basins 2.0, :diameter 1.0, :transitions 68.87129170000364} | defend_the_center precision: raw 0.522 effective 0.088 gate 0.163 positive-fraction 0.219 attenuation {:total-drive 1.4581622697246897, :floor-proximity 0.0, :urgency 1.3549709268519599, :surprise 0.0}; confidence margin 1.388 efe 0.540 uncertainty 0.714; active-option-kind-fractions {:none 0.036283288754506336, :reach 0.42039772066519365, :stay 0.5433189905803001} selected-option-kinds {:reach 167, :stay 207} | defend_the_center dynamics: interrupts 154 causes {:timeout 85, :shock 69} mean-elapsed 25.34, relabels 0 (events 0), failures 87.34 damage 0.00; sojourn n 8287 mean 17.64 max 76; observed terminations 220 mean-duration 19.93 max 77.00, final duration posterior mean 12.06 max-upper 54; habitual confidence 0.160 selectivity 0.290 gap 0.123 agreement 0.642 | - xlarge-hierarchy defend_the_center goal-blocks: active-ids 3.93 peak-levels 0.98 step-mean-levels 0.98 peak-sdr-bits 4
health_gathering structure: max-levels 2, final-level-counts {4 2, 5 2}, relational-step-fraction 0.991, level-2+-fraction 0.000, active-level-fractions {0 0.016621621621621622, 1 0.9833783783783784}, final-levels [{:level 0, :kind :primitive, :seeds 2, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 12}, :mean-failure-count 0.0, :mean-damage-total 0.0} {:level 1, :kind :relational, :seeds 2, :mean-basins 2.0, :max-basins 2, :mean-options 4.0, :mean-transition-rows 4.0, :option-kinds {:reach 4, :stay 4}, :mean-failure-count 2.4949386295306164, :mean-damage-total 0.0}]; spawns 2 splits 0 merges 0 consolidations 230; spawn-criteria evals 230 statuses {:rejected 230} reasons {:flat 214, :no-spectral-gap 2, :low-timescale-separation 213, :diameter-within-horizon 230, :insufficient-evidence 31, :no-sustained-residual 121} candidate-means {:n-basins 1.0695652173913044, :diameter 0.9782608695652174, :transitions 58.25176018033536} | health_gathering precision: raw 0.625 effective 0.299 gate 0.455 positive-fraction 0.573 attenuation {:total-drive 0.4685861749659792, :floor-proximity 0.0, :urgency 1.140337837837838, :surprise 0.0}; confidence margin 1.931 efe 0.635 uncertainty 0.549; active-option-kind-fractions {:none 0.016621621621621622, :reach 0.0016216216216216215, :stay 0.9817567567567568} selected-option-kinds {:reach 4, :stay 283} | health_gathering dynamics: interrupts 6 causes {:timeout 4, :shock 2} mean-elapsed 8.33, relabels 0 (events 0), failures 4.99 damage 0.00; sojourn n 14554 mean 36.68 max 158; observed terminations 281 mean-duration 51.62 max 159.00, final duration posterior mean 27.19 max-upper 92; habitual confidence 0.160 selectivity 0.855 gap 0.789 agreement 0.860 | - xlarge-hierarchy health_gathering goal-blocks: active-ids 3.97 peak-levels 1.00 step-mean-levels 0.99 peak-sdr-bits 4

No defaults or accepted artifacts were changed; adoption is not automatic.
