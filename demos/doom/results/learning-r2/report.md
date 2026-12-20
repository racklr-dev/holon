# Post-review-6 Doom learning evaluation (learning-r2)

- Arms: `sensorimotor-flat`, `sensorimotor-hierarchy` (persistent per scenario/seed; separate from v5, tuning-r1, rfn and hierarchy)
- Frozen reference: `results/effectiveness-v5/summary.edn`
- Seeds: [1 2 3 4 5], episodes/seed: 60, block size: 12
- Source: 98eebba

## Pooled results

### sensorimotor-flat

| Scenario | n | Mean reward | SD | Mean steps | Reached |
|---|---:|---:|---:|---:|---:|
| basic | 300 | -212.127 | 221.271 | 49.8 | 106 |
| defend_the_center | 300 | -0.967 | 0.180 | 71.1 | 0 |
| health_gathering | 300 | 349.693 | 95.609 | 111.2 | 42 |

### sensorimotor-hierarchy

| Scenario | n | Mean reward | SD | Mean steps | Reached |
|---|---:|---:|---:|---:|---:|
| basic | 300 | -212.127 | 221.271 | 49.8 | 106 |
| defend_the_center | 300 | -0.980 | 0.140 | 71.0 | 0 |
| health_gathering | 300 | 353.373 | 96.455 | 111.8 | 40 |


## Frozen v5 comparisons (arm - frozen, paired seeds)

### sensorimotor-flat
- basic vs `agent`: new -212.127 vs frozen 17.717 (diff -229.843, paired 95% CI -263.433..-203.327, reached 106 vs 237)
- basic vs `linear-q`: new -212.127 vs frozen -72.080 (diff -140.047, paired 95% CI -190.820..-66.813, reached 106 vs 164)
- basic vs `scripted`: new -212.127 vs frozen 57.027 (diff -269.153, paired 95% CI -313.420..-231.813, reached 106 vs 287)
- basic vs `random`: new -212.127 vs frozen -142.697 (diff -69.430, paired 95% CI -111.517..-36.483, reached 106 vs 108)
- defend_the_center vs `agent`: new -0.967 vs frozen 3.180 (diff -4.147, paired 95% CI -5.193..-2.673, reached 0 vs 216)
- defend_the_center vs `linear-q`: new -0.967 vs frozen 5.873 (diff -6.840, paired 95% CI -7.133..-6.550, reached 0 vs 251)
- defend_the_center vs `scripted`: new -0.967 vs frozen 0.977 (diff -1.943, paired 95% CI -2.063..-1.823, reached 0 vs 79)
- defend_the_center vs `random`: new -0.967 vs frozen 0.580 (diff -1.547, paired 95% CI -1.657..-1.413, reached 0 vs 52)
- health_gathering vs `agent`: new 349.693 vs frozen 466.653 (diff -116.960, paired 95% CI -187.387..-46.533, reached 42 vs 142)
- health_gathering vs `linear-q`: new 349.693 vs frozen 516.267 (diff -166.573, paired 95% CI -234.107..-99.040, reached 42 vs 194)
- health_gathering vs `scripted`: new 349.693 vs frozen 457.640 (diff -107.947, paired 95% CI -156.920..-56.493, reached 42 vs 105)
- health_gathering vs `random`: new 349.693 vs frozen 396.627 (diff -46.933, paired 95% CI -86.173..-7.707, reached 42 vs 67)
### sensorimotor-hierarchy
- basic vs `agent`: new -212.127 vs frozen 17.717 (diff -229.843, paired 95% CI -263.433..-203.327, reached 106 vs 237)
- basic vs `linear-q`: new -212.127 vs frozen -72.080 (diff -140.047, paired 95% CI -190.820..-66.813, reached 106 vs 164)
- basic vs `scripted`: new -212.127 vs frozen 57.027 (diff -269.153, paired 95% CI -313.420..-231.813, reached 106 vs 287)
- basic vs `random`: new -212.127 vs frozen -142.697 (diff -69.430, paired 95% CI -111.517..-36.483, reached 106 vs 108)
- defend_the_center vs `agent`: new -0.980 vs frozen 3.180 (diff -4.160, paired 95% CI -5.210..-2.670, reached 0 vs 216)
- defend_the_center vs `linear-q`: new -0.980 vs frozen 5.873 (diff -6.853, paired 95% CI -7.160..-6.557, reached 0 vs 251)
- defend_the_center vs `scripted`: new -0.980 vs frozen 0.977 (diff -1.957, paired 95% CI -2.067..-1.837, reached 0 vs 79)
- defend_the_center vs `random`: new -0.980 vs frozen 0.580 (diff -1.560, paired 95% CI -1.650..-1.447, reached 0 vs 52)
- health_gathering vs `agent`: new 353.373 vs frozen 466.653 (diff -113.280, paired 95% CI -196.573..-29.987, reached 40 vs 142)
- health_gathering vs `linear-q`: new 353.373 vs frozen 516.267 (diff -162.893, paired 95% CI -213.187..-121.307, reached 40 vs 194)
- health_gathering vs `scripted`: new 353.373 vs frozen 457.640 (diff -104.267, paired 95% CI -146.560..-66.360, reached 40 vs 105)
- health_gathering vs `random`: new 353.373 vs frozen 396.627 (diff -43.253, paired 95% CI -80.747..-5.760, reached 40 vs 67)

## Paired arm comparison (hierarchy - flat, paired seeds)

- basic hierarchy - flat: 0.000 (paired 95% CI 0.000..0.000; means -212.127 vs -212.127; reached 106 vs 106)
- defend_the_center hierarchy - flat: -0.013 (paired 95% CI -0.037..0.007; means -0.980 vs -0.967; reached 0 vs 0)
- health_gathering hierarchy - flat: 3.680 (paired 95% CI -44.227..55.867; means 353.373 vs 349.693; reached 40 vs 42)

## Learning and runtime diagnostics

### sensorimotor-flat
- basic: progress `peaked-declining`, capacity `pressure`, recommendation `reduce-or-regularize`; mean drive 3.402, curiosity 0.0002, credit 0.847, efe-fallback 0.002
- defend_the_center: progress `improving`, capacity `pressure`, recommendation `increase-capacity`; mean drive 1.146, curiosity 0.0227, credit -0.075, efe-fallback 0.000
- health_gathering: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 0.537, curiosity 0.0284, credit 0.772, efe-fallback 0.000
### sensorimotor-hierarchy
- basic: progress `peaked-declining`, capacity `pressure`, recommendation `reduce-or-regularize`; mean drive 3.402, curiosity 0.0002, credit 0.847, efe-fallback 0.002
- defend_the_center: progress `improving`, capacity `pressure`, recommendation `increase-capacity`; mean drive 1.426, curiosity 0.0159, credit -0.079, efe-fallback 0.000
- health_gathering: progress `plateaued`, capacity `pressure`, recommendation `increase-capacity`; mean drive 0.532, curiosity 0.0295, credit 0.776, efe-fallback 0.000

## Block learning curves

- sensorimotor-flat basic 12-episode blocks mean(reached/n): 0:-196.7(24/60) 12:-213.3(21/60) 24:-204.9(21/60) 36:-191.7(24/60) 48:-254.1(16/60)
- sensorimotor-flat defend_the_center 12-episode blocks mean(reached/n): 0:-1.0(0/60) 12:-1.0(0/60) 24:-1.0(0/60) 36:-1.0(0/60) 48:-0.9(0/60)
- sensorimotor-flat health_gathering 12-episode blocks mean(reached/n): 0:350.9(8/60) 12:352.0(9/60) 24:340.1(6/60) 36:347.1(7/60) 48:358.4(12/60)
- sensorimotor-hierarchy basic 12-episode blocks mean(reached/n): 0:-196.7(24/60) 12:-213.3(21/60) 24:-204.9(21/60) 36:-191.7(24/60) 48:-254.1(16/60)
- sensorimotor-hierarchy defend_the_center 12-episode blocks mean(reached/n): 0:-1.0(0/60) 12:-1.0(0/60) 24:-1.0(0/60) 36:-1.0(0/60) 48:-0.9(0/60)
- sensorimotor-hierarchy health_gathering 12-episode blocks mean(reached/n): 0:354.1(10/60) 12:365.5(8/60) 24:365.3(9/60) 36:337.5(5/60) 48:344.4(8/60)

## Hierarchy diagnostics (sensorimotor-hierarchy)

- basic structure: max-levels 2, final-level-counts {1 1, 2 2, 3 1, 4 1, 5 1}, relational-step-fraction 0.159, level-2+-fraction 0.000, active-level-fractions {0 0.8449384038564542, 1 0.15506159614354578}, final-levels [{:level 0, :kind :primitive, :seeds 5, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 30}, :mean-failure-count 0.0, :mean-damage-total 0.0} {:level 1, :kind :relational, :seeds 1, :mean-basins 2.0, :max-basins 2, :mean-options 4.0, :mean-transition-rows 2.0, :option-kinds {:reach 2, :stay 2}, :mean-failure-count 1.5526834771623852, :mean-damage-total 0.0}]; spawns 1 splits 0 merges 0 consolidations 230; spawn-criteria evals 230 statuses {:rejected 230} reasons {:no-relational-level 193, :diameter-within-horizon 37, :insufficient-evidence 14} candidate-means {:n-basins 2.0, :diameter 0.8378378378378378, :transitions 24.490905661800706}
- basic precision: raw 0.093 effective 0.000 gate 0.000 positive-fraction 0.000 attenuation {:total-drive 0.764294161225733, :floor-proximity 0.0, :urgency 0.0013436495715050878, :surprise 0.0}; confidence margin 1.781 efe 0.599 uncertainty 0.593; active-option-kind-fractions {:none 0.8449384038564542, :reach 4.017139796464917E-4, :stay 0.1546598821638993} selected-option-kinds {:reach 1, :stay 60}
- basic dynamics: interrupts 2 causes {:timeout 1, :shock 1} mean-elapsed 8.50, relabels 0 (events 0), failures 1.55 damage 0.00; sojourn n 2316 mean 34.64 max 73; observed terminations 59 mean-duration 38.97 max 74.00, final duration posterior mean 4.09 max-upper 49; habitual confidence 0.160 selectivity 0.274 gap 0.077 agreement 0.113
- basic goal-blocks: episodes 300, active IDs 0.39 archived 0.00, final/peak goal levels 0.00/0.20, step-mean levels 0.19, step-mean/peak SDR bits 0.78/4, goal-level-step-fraction 0.158
- defend_the_center structure: max-levels 2, final-level-counts {1 2, 2 2, 3 2, 4 2, 5 2}, relational-step-fraction 0.973, level-2+-fraction 0.000, active-level-fractions {0 0.0411093903984232, 1 0.9588906096015768}, final-levels [{:level 0, :kind :primitive, :seeds 5, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 30}, :mean-failure-count 0.0, :mean-damage-total 0.0} {:level 1, :kind :relational, :seeds 5, :mean-basins 2.0, :max-basins 2, :mean-options 4.0, :mean-transition-rows 4.0, :option-kinds {:reach 10, :stay 10}, :mean-failure-count 34.076302258648425, :mean-damage-total 0.0}]; spawns 5 splits 0 merges 0 consolidations 330; spawn-criteria evals 330 statuses {:rejected 330} reasons {:no-relational-level 8, :diameter-within-horizon 322, :insufficient-evidence 40, :no-sustained-residual 86, :flat 1, :no-spectral-gap 1, :low-timescale-separation 1} candidate-means {:n-basins 1.9968944099378882, :diameter 0.9906832298136646, :transitions 62.297207555817614}
- defend_the_center precision: raw 0.560 effective 0.140 gate 0.225 positive-fraction 0.279 attenuation {:total-drive 1.3418312798661522, :floor-proximity 0.0, :urgency 1.3159308273499466, :surprise 0.0}; confidence margin 1.651 efe 0.581 uncertainty 0.632; active-option-kind-fractions {:none 0.0411093903984232, :reach 0.17133605518794875, :stay 0.7875545544136281} selected-option-kinds {:reach 173, :stay 641}
- defend_the_center dynamics: interrupts 268 causes {:timeout 90, :shock 178} mean-elapsed 28.75, relabels 0 (events 0), failures 170.38 damage 0.00; sojourn n 20433 mean 21.05 max 92; observed terminations 546 mean-duration 23.31 max 93.00, final duration posterior mean 13.28 max-upper 54; habitual confidence 0.160 selectivity 0.290 gap 0.111 agreement 0.558
- defend_the_center goal-blocks: episodes 300, active IDs 3.92 archived 0.00, final/peak goal levels 0.00/0.98, step-mean levels 0.97, step-mean/peak SDR bits 3.89/4, goal-level-step-fraction 0.973
- health_gathering structure: max-levels 2, final-level-counts {1 2, 2 2, 3 2, 4 2, 5 2}, relational-step-fraction 0.991, level-2+-fraction 0.000, active-level-fractions {0 0.0183428775948461, 1 0.9816571224051539}, final-levels [{:level 0, :kind :primitive, :seeds 5, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 30}, :mean-failure-count 0.0, :mean-damage-total 0.0} {:level 1, :kind :relational, :seeds 5, :mean-basins 2.0, :max-basins 2, :mean-options 4.0, :mean-transition-rows 4.0, :option-kinds {:reach 10, :stay 10}, :mean-failure-count 2.5226341590537613, :mean-damage-total 0.0}]; spawns 5 splits 0 merges 0 consolidations 521; spawn-criteria evals 521 statuses {:rejected 521} reasons {:flat 348, :no-spectral-gap 5, :low-timescale-separation 347, :diameter-within-horizon 521, :insufficient-evidence 72, :no-sustained-residual 230} candidate-means {:n-basins 1.3320537428023032, :diameter 0.9788867562380038, :transitions 55.661114172692756}
- health_gathering precision: raw 0.622 effective 0.280 gate 0.427 positive-fraction 0.549 attenuation {:total-drive 0.504221057496118, :floor-proximity 0.0, :urgency 1.0548795036984013, :surprise 0.0}; confidence margin 1.916 efe 0.634 uncertainty 0.553; active-option-kind-fractions {:none 0.0183428775948461, :reach 0.0017895490336435219, :stay 0.9798675733715104} selected-option-kinds {:reach 10, :stay 652}
- health_gathering dynamics: interrupts 15 causes {:timeout 10, :shock 5} mean-elapsed 8.33, relabels 0 (events 0), failures 12.61 damage 0.00; sojourn n 32913 mean 32.59 max 158; observed terminations 647 mean-duration 50.68 max 159.00, final duration posterior mean 26.84 max-upper 93; habitual confidence 0.160 selectivity 0.835 gap 0.775 agreement 0.862
- health_gathering goal-blocks: episodes 300, active IDs 3.97 archived 0.00, final/peak goal levels 0.00/1.00, step-mean levels 0.99, step-mean/peak SDR bits 3.96/4, goal-level-step-fraction 0.991

No defaults or accepted artifacts were changed; adoption is not automatic.
