# Doom model-size sweep (model-size-sweep)

- Phase: :screening; variants: (:small :medium :large :xlarge); arms: ("large-flat" "large-hierarchy" "medium-flat" "medium-hierarchy" "small-flat" "small-hierarchy" "xlarge-flat" "xlarge-hierarchy")
- Frozen reference: `results/effectiveness-v5/summary.edn`
- Source: a9a0086

## Screening results

| Scenario | Arm | n | Mean reward | SD | Mean steps | Reached |
|---|---|---:|---:|---:|---:|---:|
| small-flat | basic | 72 | -204.486 | 212.082 | 50.6 | 25 |
| small-flat | defend_the_center | 72 | -0.986 | 0.118 | 70.8 | 0 |
| small-flat | health_gathering | 72 | 352.278 | 102.259 | 111.3 | 10 |
| small-hierarchy | basic | 72 | -204.486 | 212.082 | 50.6 | 25 |
| small-hierarchy | defend_the_center | 72 | -0.958 | 0.201 | 70.8 | 0 |
| small-hierarchy | health_gathering | 72 | 347.333 | 94.793 | 110.4 | 10 |
| medium-flat | basic | 72 | -204.486 | 212.082 | 50.6 | 25 |
| medium-flat | defend_the_center | 72 | -0.986 | 0.118 | 70.8 | 0 |
| medium-flat | health_gathering | 72 | 352.278 | 102.259 | 111.3 | 10 |
| medium-hierarchy | basic | 72 | -204.486 | 212.082 | 50.6 | 25 |
| medium-hierarchy | defend_the_center | 72 | -0.986 | 0.118 | 70.8 | 0 |
| medium-hierarchy | health_gathering | 72 | 347.333 | 94.793 | 110.4 | 10 |
| large-flat | basic | 72 | -203.444 | 211.322 | 50.6 | 25 |
| large-flat | defend_the_center | 72 | -1.000 | 0.000 | 70.8 | 0 |
| large-flat | health_gathering | 72 | 361.611 | 99.054 | 113.7 | 10 |
| large-hierarchy | basic | 72 | -203.444 | 211.322 | 50.6 | 25 |
| large-hierarchy | defend_the_center | 72 | -0.986 | 0.118 | 70.8 | 0 |
| large-hierarchy | health_gathering | 72 | 396.000 | 110.010 | 121.2 | 18 |
| xlarge-flat | basic | 72 | -164.736 | 222.569 | 43.5 | 32 |
| xlarge-flat | defend_the_center | 72 | -0.972 | 0.165 | 71.0 | 0 |
| xlarge-flat | health_gathering | 72 | 375.444 | 102.863 | 116.8 | 12 |
| xlarge-hierarchy | basic | 72 | -165.014 | 222.810 | 43.5 | 32 |
| xlarge-hierarchy | defend_the_center | 72 | -1.000 | 0.000 | 70.8 | 0 |
| xlarge-hierarchy | health_gathering | 72 | 377.778 | 115.301 | 116.7 | 15 |

## Variant vs medium baseline (variant - medium, paired seeds)

- vs-medium large-flat basic: diff 1.042 (95% CI 0.000..3.125, means -203.444 vs -204.486)
- vs-medium large-flat defend_the_center: diff -0.014 (95% CI -0.042..0.000, means -1.000 vs -0.986)
- vs-medium large-flat health_gathering: diff 9.333 (95% CI -95.167..69.333, means 361.611 vs 352.278)
- vs-medium large-hierarchy basic: diff 1.042 (95% CI 0.000..3.125, means -203.444 vs -204.486)
- vs-medium large-hierarchy defend_the_center: diff 0.000 (95% CI 0.000..0.000, means -0.986 vs -0.986)
- vs-medium large-hierarchy health_gathering: diff 48.667 (95% CI -32.000..96.167, means 396.000 vs 347.333)
- vs-medium small-flat basic: diff 0.000 (95% CI 0.000..0.000, means -204.486 vs -204.486)
- vs-medium small-flat defend_the_center: diff 0.000 (95% CI 0.000..0.000, means -0.986 vs -0.986)
- vs-medium small-flat health_gathering: diff 0.000 (95% CI 0.000..0.000, means 352.278 vs 352.278)
- vs-medium small-hierarchy basic: diff 0.000 (95% CI 0.000..0.000, means -204.486 vs -204.486)
- vs-medium small-hierarchy defend_the_center: diff 0.028 (95% CI 0.000..0.083, means -0.958 vs -0.986)
- vs-medium small-hierarchy health_gathering: diff 0.000 (95% CI 0.000..0.000, means 347.333 vs 347.333)
- vs-medium xlarge-flat basic: diff 39.750 (95% CI 0.000..119.250, means -164.736 vs -204.486)
- vs-medium xlarge-flat defend_the_center: diff 0.014 (95% CI 0.000..0.042, means -0.972 vs -0.986)
- vs-medium xlarge-flat health_gathering: diff 23.167 (95% CI -4.000..74.833, means 375.444 vs 352.278)
- vs-medium xlarge-hierarchy basic: diff 39.472 (95% CI 0.000..118.417, means -165.014 vs -204.486)
- vs-medium xlarge-hierarchy defend_the_center: diff -0.014 (95% CI -0.042..0.000, means -1.000 vs -0.986)
- vs-medium xlarge-hierarchy health_gathering: diff 30.444 (95% CI 0.167..85.833, means 377.778 vs 347.333)

## Frozen v5 comparisons

### small-flat
- basic vs `agent`: new -204.486 vs frozen 17.717 (diff -222.203, paired 95% CI -285.408..-175.050, reached 25 vs 237)
- basic vs `linear-q`: new -204.486 vs frozen -72.080 (diff -132.406, paired 95% CI -193.950..6.142, reached 25 vs 164)
- basic vs `scripted`: new -204.486 vs frozen 57.027 (diff -261.513, paired 95% CI -348.992..-198.900, reached 25 vs 287)
- basic vs `random`: new -204.486 vs frozen -142.697 (diff -61.789, paired 95% CI -139.858..-2.033, reached 25 vs 108)
- defend_the_center vs `agent`: new -0.986 vs frozen 3.180 (diff -4.166, paired 95% CI -5.150..-1.300, reached 0 vs 216)
- defend_the_center vs `linear-q`: new -0.986 vs frozen 5.873 (diff -6.859, paired 95% CI -7.475..-6.450, reached 0 vs 251)
- defend_the_center vs `scripted`: new -0.986 vs frozen 0.977 (diff -1.963, paired 95% CI -2.133..-1.767, reached 0 vs 79)
- defend_the_center vs `random`: new -0.986 vs frozen 0.580 (diff -1.566, paired 95% CI -1.683..-1.392, reached 0 vs 52)
- health_gathering vs `agent`: new 352.278 vs frozen 466.653 (diff -114.376, paired 95% CI -154.967..-5.600, reached 10 vs 142)
- health_gathering vs `linear-q`: new 352.278 vs frozen 516.267 (diff -163.989, paired 95% CI -251.400..-102.100, reached 10 vs 194)
- health_gathering vs `scripted`: new 352.278 vs frozen 457.640 (diff -105.362, paired 95% CI -167.467..-86.833, reached 10 vs 105)
- health_gathering vs `random`: new 352.278 vs frozen 396.627 (diff -44.349, paired 95% CI -101.267..-14.067, reached 10 vs 67)
### small-hierarchy
- basic vs `agent`: new -204.486 vs frozen 17.717 (diff -222.203, paired 95% CI -285.408..-175.050, reached 25 vs 237)
- basic vs `linear-q`: new -204.486 vs frozen -72.080 (diff -132.406, paired 95% CI -193.950..6.142, reached 25 vs 164)
- basic vs `scripted`: new -204.486 vs frozen 57.027 (diff -261.513, paired 95% CI -348.992..-198.900, reached 25 vs 287)
- basic vs `random`: new -204.486 vs frozen -142.697 (diff -61.789, paired 95% CI -139.858..-2.033, reached 25 vs 108)
- defend_the_center vs `agent`: new -0.958 vs frozen 3.180 (diff -4.138, paired 95% CI -5.150..-1.300, reached 0 vs 216)
- defend_the_center vs `linear-q`: new -0.958 vs frozen 5.873 (diff -6.832, paired 95% CI -7.392..-6.450, reached 0 vs 251)
- defend_the_center vs `scripted`: new -0.958 vs frozen 0.977 (diff -1.935, paired 95% CI -2.133..-1.767, reached 0 vs 79)
- defend_the_center vs `random`: new -0.958 vs frozen 0.580 (diff -1.538, paired 95% CI -1.683..-1.308, reached 0 vs 52)
- health_gathering vs `agent`: new 347.333 vs frozen 466.653 (diff -119.320, paired 95% CI -216.800..41.400, reached 10 vs 142)
- health_gathering vs `linear-q`: new 347.333 vs frozen 516.267 (diff -168.933, paired 95% CI -251.400..-116.533, reached 10 vs 194)
- health_gathering vs `scripted`: new 347.333 vs frozen 457.640 (diff -110.307, paired 95% CI -167.467..-40.200, reached 10 vs 105)
- health_gathering vs `random`: new 347.333 vs frozen 396.627 (diff -49.293, paired 95% CI -101.267..32.933, reached 10 vs 67)
### medium-flat
- basic vs `agent`: new -204.486 vs frozen 17.717 (diff -222.203, paired 95% CI -285.408..-175.050, reached 25 vs 237)
- basic vs `linear-q`: new -204.486 vs frozen -72.080 (diff -132.406, paired 95% CI -193.950..6.142, reached 25 vs 164)
- basic vs `scripted`: new -204.486 vs frozen 57.027 (diff -261.513, paired 95% CI -348.992..-198.900, reached 25 vs 287)
- basic vs `random`: new -204.486 vs frozen -142.697 (diff -61.789, paired 95% CI -139.858..-2.033, reached 25 vs 108)
- defend_the_center vs `agent`: new -0.986 vs frozen 3.180 (diff -4.166, paired 95% CI -5.150..-1.300, reached 0 vs 216)
- defend_the_center vs `linear-q`: new -0.986 vs frozen 5.873 (diff -6.859, paired 95% CI -7.475..-6.450, reached 0 vs 251)
- defend_the_center vs `scripted`: new -0.986 vs frozen 0.977 (diff -1.963, paired 95% CI -2.133..-1.767, reached 0 vs 79)
- defend_the_center vs `random`: new -0.986 vs frozen 0.580 (diff -1.566, paired 95% CI -1.683..-1.392, reached 0 vs 52)
- health_gathering vs `agent`: new 352.278 vs frozen 466.653 (diff -114.376, paired 95% CI -154.967..-5.600, reached 10 vs 142)
- health_gathering vs `linear-q`: new 352.278 vs frozen 516.267 (diff -163.989, paired 95% CI -251.400..-102.100, reached 10 vs 194)
- health_gathering vs `scripted`: new 352.278 vs frozen 457.640 (diff -105.362, paired 95% CI -167.467..-86.833, reached 10 vs 105)
- health_gathering vs `random`: new 352.278 vs frozen 396.627 (diff -44.349, paired 95% CI -101.267..-14.067, reached 10 vs 67)
### medium-hierarchy
- basic vs `agent`: new -204.486 vs frozen 17.717 (diff -222.203, paired 95% CI -285.408..-175.050, reached 25 vs 237)
- basic vs `linear-q`: new -204.486 vs frozen -72.080 (diff -132.406, paired 95% CI -193.950..6.142, reached 25 vs 164)
- basic vs `scripted`: new -204.486 vs frozen 57.027 (diff -261.513, paired 95% CI -348.992..-198.900, reached 25 vs 287)
- basic vs `random`: new -204.486 vs frozen -142.697 (diff -61.789, paired 95% CI -139.858..-2.033, reached 25 vs 108)
- defend_the_center vs `agent`: new -0.986 vs frozen 3.180 (diff -4.166, paired 95% CI -5.150..-1.300, reached 0 vs 216)
- defend_the_center vs `linear-q`: new -0.986 vs frozen 5.873 (diff -6.859, paired 95% CI -7.475..-6.450, reached 0 vs 251)
- defend_the_center vs `scripted`: new -0.986 vs frozen 0.977 (diff -1.963, paired 95% CI -2.133..-1.767, reached 0 vs 79)
- defend_the_center vs `random`: new -0.986 vs frozen 0.580 (diff -1.566, paired 95% CI -1.683..-1.392, reached 0 vs 52)
- health_gathering vs `agent`: new 347.333 vs frozen 466.653 (diff -119.320, paired 95% CI -216.800..41.400, reached 10 vs 142)
- health_gathering vs `linear-q`: new 347.333 vs frozen 516.267 (diff -168.933, paired 95% CI -251.400..-116.533, reached 10 vs 194)
- health_gathering vs `scripted`: new 347.333 vs frozen 457.640 (diff -110.307, paired 95% CI -167.467..-40.200, reached 10 vs 105)
- health_gathering vs `random`: new 347.333 vs frozen 396.627 (diff -49.293, paired 95% CI -101.267..32.933, reached 10 vs 67)
### large-flat
- basic vs `agent`: new -203.444 vs frozen 17.717 (diff -221.161, paired 95% CI -282.283..-175.050, reached 25 vs 237)
- basic vs `linear-q`: new -203.444 vs frozen -72.080 (diff -131.364, paired 95% CI -193.950..9.267, reached 25 vs 164)
- basic vs `scripted`: new -203.444 vs frozen 57.027 (diff -260.471, paired 95% CI -345.867..-198.900, reached 25 vs 287)
- basic vs `random`: new -203.444 vs frozen -142.697 (diff -60.748, paired 95% CI -136.733..-2.033, reached 25 vs 108)
- defend_the_center vs `agent`: new -1.000 vs frozen 3.180 (diff -4.180, paired 95% CI -5.150..-1.300, reached 0 vs 216)
- defend_the_center vs `linear-q`: new -1.000 vs frozen 5.873 (diff -6.873, paired 95% CI -7.517..-6.450, reached 0 vs 251)
- defend_the_center vs `scripted`: new -1.000 vs frozen 0.977 (diff -1.977, paired 95% CI -2.133..-1.767, reached 0 vs 79)
- defend_the_center vs `random`: new -1.000 vs frozen 0.580 (diff -1.580, paired 95% CI -1.683..-1.433, reached 0 vs 52)
- health_gathering vs `agent`: new 361.611 vs frozen 466.653 (diff -105.042, paired 95% CI -250.133..48.233, reached 10 vs 142)
- health_gathering vs `linear-q`: new 361.611 vs frozen 516.267 (diff -154.656, paired 95% CI -197.267..-109.700, reached 10 vs 194)
- health_gathering vs `scripted`: new 361.611 vs frozen 457.640 (diff -96.029, paired 95% CI -182.000..-33.367, reached 10 vs 105)
- health_gathering vs `random`: new 361.611 vs frozen 396.627 (diff -35.016, paired 95% CI -122.467..39.767, reached 10 vs 67)
### large-hierarchy
- basic vs `agent`: new -203.444 vs frozen 17.717 (diff -221.161, paired 95% CI -282.283..-175.050, reached 25 vs 237)
- basic vs `linear-q`: new -203.444 vs frozen -72.080 (diff -131.364, paired 95% CI -193.950..9.267, reached 25 vs 164)
- basic vs `scripted`: new -203.444 vs frozen 57.027 (diff -260.471, paired 95% CI -345.867..-198.900, reached 25 vs 287)
- basic vs `random`: new -203.444 vs frozen -142.697 (diff -60.748, paired 95% CI -136.733..-2.033, reached 25 vs 108)
- defend_the_center vs `agent`: new -0.986 vs frozen 3.180 (diff -4.166, paired 95% CI -5.150..-1.300, reached 0 vs 216)
- defend_the_center vs `linear-q`: new -0.986 vs frozen 5.873 (diff -6.859, paired 95% CI -7.475..-6.450, reached 0 vs 251)
- defend_the_center vs `scripted`: new -0.986 vs frozen 0.977 (diff -1.963, paired 95% CI -2.133..-1.767, reached 0 vs 79)
- defend_the_center vs `random`: new -0.986 vs frozen 0.580 (diff -1.566, paired 95% CI -1.683..-1.392, reached 0 vs 52)
- health_gathering vs `agent`: new 396.000 vs frozen 466.653 (diff -70.653, paired 95% CI -134.967..62.833, reached 18 vs 142)
- health_gathering vs `linear-q`: new 396.000 vs frozen 516.267 (diff -120.267, paired 95% CI -155.233..-82.100, reached 18 vs 194)
- health_gathering vs `scripted`: new 396.000 vs frozen 457.640 (diff -61.640, paired 95% CI -72.200..-66.833, reached 18 vs 105)
- health_gathering vs `random`: new 396.000 vs frozen 396.627 (diff -0.627, paired 95% CI -7.300..0.933, reached 18 vs 67)
### xlarge-flat
- basic vs `agent`: new -164.736 vs frozen 17.717 (diff -182.453, paired 95% CI -211.833..-166.158, reached 32 vs 237)
- basic vs `linear-q`: new -164.736 vs frozen -72.080 (diff -92.656, paired 95% CI -193.950..125.392, reached 32 vs 164)
- basic vs `scripted`: new -164.736 vs frozen 57.027 (diff -221.763, paired 95% CI -243.850..-198.900, reached 32 vs 287)
- basic vs `random`: new -164.736 vs frozen -142.697 (diff -22.039, paired 95% CI -75.583..-2.033, reached 32 vs 108)
- defend_the_center vs `agent`: new -0.972 vs frozen 3.180 (diff -4.152, paired 95% CI -5.150..-1.300, reached 0 vs 216)
- defend_the_center vs `linear-q`: new -0.972 vs frozen 5.873 (diff -6.846, paired 95% CI -7.433..-6.450, reached 0 vs 251)
- defend_the_center vs `scripted`: new -0.972 vs frozen 0.977 (diff -1.949, paired 95% CI -2.133..-1.767, reached 0 vs 79)
- defend_the_center vs `random`: new -0.972 vs frozen 0.580 (diff -1.552, paired 95% CI -1.683..-1.350, reached 0 vs 52)
- health_gathering vs `agent`: new 375.444 vs frozen 466.653 (diff -91.209, paired 95% CI -158.967..41.500, reached 12 vs 142)
- health_gathering vs `linear-q`: new 375.444 vs frozen 516.267 (diff -140.822, paired 95% CI -176.567..-106.100, reached 12 vs 194)
- health_gathering vs `scripted`: new 375.444 vs frozen 457.640 (diff -82.196, paired 95% CI -92.633..-88.533, reached 12 vs 105)
- health_gathering vs `random`: new 375.444 vs frozen 396.627 (diff -21.182, paired 95% CI -31.300..-15.400, reached 12 vs 67)
### xlarge-hierarchy
- basic vs `agent`: new -165.014 vs frozen 17.717 (diff -182.731, paired 95% CI -211.833..-166.992, reached 32 vs 237)
- basic vs `linear-q`: new -165.014 vs frozen -72.080 (diff -92.934, paired 95% CI -193.950..124.558, reached 32 vs 164)
- basic vs `scripted`: new -165.014 vs frozen 57.027 (diff -222.041, paired 95% CI -243.850..-198.900, reached 32 vs 287)
- basic vs `random`: new -165.014 vs frozen -142.697 (diff -22.317, paired 95% CI -75.583..-2.033, reached 32 vs 108)
- defend_the_center vs `agent`: new -1.000 vs frozen 3.180 (diff -4.180, paired 95% CI -5.150..-1.300, reached 0 vs 216)
- defend_the_center vs `linear-q`: new -1.000 vs frozen 5.873 (diff -6.873, paired 95% CI -7.517..-6.450, reached 0 vs 251)
- defend_the_center vs `scripted`: new -1.000 vs frozen 0.977 (diff -1.977, paired 95% CI -2.133..-1.767, reached 0 vs 79)
- defend_the_center vs `random`: new -1.000 vs frozen 0.580 (diff -1.580, paired 95% CI -1.683..-1.433, reached 0 vs 52)
- health_gathering vs `agent`: new 377.778 vs frozen 466.653 (diff -88.876, paired 95% CI -130.967..41.567, reached 15 vs 142)
- health_gathering vs `linear-q`: new 377.778 vs frozen 516.267 (diff -138.489, paired 95% CI -246.067..-78.100, reached 15 vs 194)
- health_gathering vs `scripted`: new 377.778 vs frozen 457.640 (diff -79.862, paired 95% CI -162.133..-40.033, reached 15 vs 105)
- health_gathering vs `random`: new 377.778 vs frozen 396.627 (diff -18.849, paired 95% CI -95.933..33.100, reached 15 vs 67)

## Hierarchy vs flat per variant

- large basic hierarchy - flat: 0.000 (95% CI 0.000..0.000, means -203.444 vs -203.444)
- large defend_the_center hierarchy - flat: 0.014 (95% CI 0.000..0.042, means -0.986 vs -1.000)
- large health_gathering hierarchy - flat: 34.389 (95% CI -38.833..115.167, means 396.000 vs 361.611)
- medium basic hierarchy - flat: 0.000 (95% CI 0.000..0.000, means -204.486 vs -204.486)
- medium defend_the_center hierarchy - flat: 0.000 (95% CI 0.000..0.000, means -0.986 vs -0.986)
- medium health_gathering hierarchy - flat: -4.944 (95% CI -61.833..47.000, means 347.333 vs 352.278)
- small basic hierarchy - flat: 0.000 (95% CI 0.000..0.000, means -204.486 vs -204.486)
- small defend_the_center hierarchy - flat: 0.028 (95% CI 0.000..0.083, means -0.958 vs -0.986)
- small health_gathering hierarchy - flat: -4.944 (95% CI -61.833..47.000, means 347.333 vs 352.278)
- xlarge basic hierarchy - flat: -0.278 (95% CI -0.833..0.000, means -165.014 vs -164.736)
- xlarge defend_the_center hierarchy - flat: -0.028 (95% CI -0.083..0.000, means -1.000 vs -0.972)
- xlarge health_gathering hierarchy - flat: 2.333 (95% CI -69.500..48.500, means 377.778 vs 375.444)

## Diagnostics and learning curves

### small-flat
- basic: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 3.081, curiosity 0.0009, credit 0.797, efe-fallback 0.007
- defend_the_center: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 1.394, curiosity 0.0225, credit -0.077, efe-fallback 0.001
- health_gathering: progress `plateaued`, capacity `pressure`, recommendation `increase-capacity`; mean drive 0.542, curiosity 0.0449, credit 0.790, efe-fallback 0.000
- small-flat basic blocks: 0:-230.2 12:-178.8
- small-flat defend_the_center blocks: 0:-1.0 12:-1.0
- small-flat health_gathering blocks: 0:348.2 12:356.3
### small-hierarchy
- basic: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 3.081, curiosity 0.0009, credit 0.797, efe-fallback 0.007
- defend_the_center: progress `improving`, capacity `headroom`, recommendation `continue-training`; mean drive 1.380, curiosity 0.0223, credit -0.074, efe-fallback 0.001
- health_gathering: progress `plateaued`, capacity `pressure`, recommendation `increase-capacity`; mean drive 0.534, curiosity 0.0447, credit 0.785, efe-fallback 0.000
- small-hierarchy basic blocks: 0:-230.2 12:-178.8
- small-hierarchy defend_the_center blocks: 0:-1.0 12:-0.9
- small-hierarchy health_gathering blocks: 0:349.1 12:345.6
### medium-flat
- basic: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 3.081, curiosity 0.0009, credit 0.797, efe-fallback 0.007
- defend_the_center: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 1.393, curiosity 0.0225, credit -0.077, efe-fallback 0.001
- health_gathering: progress `plateaued`, capacity `pressure`, recommendation `increase-capacity`; mean drive 0.542, curiosity 0.0449, credit 0.790, efe-fallback 0.000
- medium-flat basic blocks: 0:-230.2 12:-178.8
- medium-flat defend_the_center blocks: 0:-1.0 12:-1.0
- medium-flat health_gathering blocks: 0:348.2 12:356.3
### medium-hierarchy
- basic: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 3.081, curiosity 0.0009, credit 0.797, efe-fallback 0.007
- defend_the_center: progress `improving`, capacity `headroom`, recommendation `continue-training`; mean drive 1.369, curiosity 0.0224, credit -0.077, efe-fallback 0.001
- health_gathering: progress `plateaued`, capacity `pressure`, recommendation `increase-capacity`; mean drive 0.534, curiosity 0.0447, credit 0.785, efe-fallback 0.000
- medium-hierarchy basic blocks: 0:-230.2 12:-178.8
- medium-hierarchy defend_the_center blocks: 0:-1.0 12:-1.0
- medium-hierarchy health_gathering blocks: 0:349.1 12:345.6
### large-flat
- basic: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 3.101, curiosity 0.0009, credit 0.797, efe-fallback 0.007
- defend_the_center: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 1.579, curiosity 0.0173, credit -0.080, efe-fallback 0.001
- health_gathering: progress `plateaued`, capacity `pressure`, recommendation `increase-capacity`; mean drive 0.533, curiosity 0.0497, credit 0.794, efe-fallback 0.000
- large-flat basic blocks: 0:-228.1 12:-178.8
- large-flat defend_the_center blocks: 0:-1.0 12:-1.0
- large-flat health_gathering blocks: 0:363.4 12:359.8
### large-hierarchy
- basic: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 3.101, curiosity 0.0009, credit 0.797, efe-fallback 0.007
- defend_the_center: progress `improving`, capacity `headroom`, recommendation `continue-training`; mean drive 1.379, curiosity 0.0234, credit -0.076, efe-fallback 0.001
- health_gathering: progress `improving`, capacity `pressure`, recommendation `increase-capacity`; mean drive 0.496, curiosity 0.0547, credit 0.815, efe-fallback 0.000
- large-hierarchy basic blocks: 0:-228.1 12:-178.8
- large-hierarchy defend_the_center blocks: 0:-1.0 12:-1.0
- large-hierarchy health_gathering blocks: 0:376.8 12:415.2
### xlarge-flat
- basic: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 3.033, curiosity 0.0046, credit 0.900, efe-fallback 0.007
- defend_the_center: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 1.384, curiosity 0.0231, credit -0.075, efe-fallback 0.001
- health_gathering: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 0.528, curiosity 0.0530, credit 0.805, efe-fallback 0.000
- xlarge-flat basic blocks: 0:-150.7 12:-178.8
- xlarge-flat defend_the_center blocks: 0:-1.0 12:-1.0
- xlarge-flat health_gathering blocks: 0:366.1 12:384.8
### xlarge-hierarchy
- basic: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 3.034, curiosity 0.0046, credit 0.900, efe-fallback 0.007
- defend_the_center: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 1.577, curiosity 0.0172, credit -0.080, efe-fallback 0.001
- health_gathering: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 0.505, curiosity 0.0528, credit 0.806, efe-fallback 0.000
- xlarge-hierarchy basic blocks: 0:-151.3 12:-178.8
- xlarge-hierarchy defend_the_center blocks: 0:-1.0 12:-1.0
- xlarge-hierarchy health_gathering blocks: 0:373.2 12:382.3

## Hierarchy diagnostics

basic structure: max-levels 2, final-level-counts {1 1, 2 2, 3 1}, relational-step-fraction 0.262, level-2+-fraction 0.000, active-level-fractions {0 0.743956043956044, 1 0.256043956043956}, final-levels [{:level 0, :kind :primitive, :seeds 3, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 18}, :mean-failure-count 0.0, :mean-damage-total 0.0} {:level 1, :kind :relational, :seeds 1, :mean-basins 2.0, :max-basins 2, :mean-options 4.0, :mean-transition-rows 2.0, :option-kinds {:reach 2, :stay 2}, :mean-failure-count 1.7936142836436553, :mean-damage-total 0.0}]; spawns 1 splits 0 merges 0 consolidations 54; spawn-criteria evals 54 statuses {:rejected 54} reasons {:no-relational-level 40, :diameter-within-horizon 14, :insufficient-evidence 14} candidate-means {:n-basins 2.0, :diameter 0.5714285714285714, :transitions 10.037119111170075} | basic precision: raw 0.144 effective 0.000 gate 0.000 positive-fraction 0.000 attenuation {:total-drive 1.2619757153677402, :floor-proximity 0.0, :urgency 0.002252747252747253, :surprise 0.0}; confidence margin 1.810 efe 0.564 uncertainty 0.581; active-option-kind-fractions {:none 0.743956043956044, :reach 0.0016483516483516484, :stay 0.2543956043956044} selected-option-kinds {:reach 1, :stay 24} | basic dynamics: interrupts 2 causes {:timeout 1, :shock 1} mean-elapsed 8.50, relabels 0 (events 0), failures 1.79 damage 0.00; sojourn n 932 mean 33.79 max 73; observed terminations 23 mean-duration 39.78 max 74.00, final duration posterior mean 6.70 max-upper 49; habitual confidence 0.160 selectivity 0.260 gap 0.062 agreement 0.118 | - large-hierarchy basic goal-blocks: active-ids 0.64 peak-levels 0.32 step-mean-levels 0.31 peak-sdr-bits 4
defend_the_center structure: max-levels 2, final-level-counts {1 2, 2 2, 3 2}, relational-step-fraction 0.924, level-2+-fraction 0.000, active-level-fractions {0 0.08948194662480377, 1 0.9105180533751962}, final-levels [{:level 0, :kind :primitive, :seeds 3, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 18}, :mean-failure-count 0.0, :mean-damage-total 0.0} {:level 1, :kind :relational, :seeds 3, :mean-basins 2.0, :max-basins 2, :mean-options 4.0, :mean-transition-rows 4.0, :option-kinds {:reach 6, :stay 6}, :mean-failure-count 11.622562698523211, :mean-damage-total 0.0}]; spawns 3 splits 0 merges 0 consolidations 79; spawn-criteria evals 79 statuses {:rejected 79} reasons {:no-relational-level 5, :diameter-within-horizon 74, :insufficient-evidence 27, :no-sustained-residual 25, :flat 1, :no-spectral-gap 1, :low-timescale-separation 1} candidate-means {:n-basins 1.9864864864864864, :diameter 0.9594594594594594, :transitions 25.78815454099916} | defend_the_center precision: raw 0.540 effective 0.160 gate 0.252 positive-fraction 0.292 attenuation {:total-drive 1.2094241211729555, :floor-proximity 0.0, :urgency 1.2458283457613815, :surprise 0.0}; confidence margin 1.818 efe 0.590 uncertainty 0.580; active-option-kind-fractions {:none 0.08948194662480377, :reach 0.00706436420722135, :stay 0.9034536891679749} selected-option-kinds {:reach 6, :stay 158} | defend_the_center dynamics: interrupts 39 causes {:timeout 6, :shock 33} mean-elapsed 28.69, relabels 0 (events 0), failures 34.87 damage 0.00; sojourn n 4640 mean 24.38 max 87; observed terminations 125 mean-duration 28.17 max 88.00, final duration posterior mean 14.73 max-upper 58; habitual confidence 0.160 selectivity 0.261 gap 0.087 agreement 0.518 | - large-hierarchy defend_the_center goal-blocks: active-ids 3.78 peak-levels 0.96 step-mean-levels 0.93 peak-sdr-bits 4
health_gathering structure: max-levels 2, final-level-counts {1 2, 2 2, 3 2}, relational-step-fraction 0.978, level-2+-fraction 0.000, active-level-fractions {0 0.029903758020164987, 1 0.970096241979835}, final-levels [{:level 0, :kind :primitive, :seeds 3, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 18}, :mean-failure-count 0.0, :mean-damage-total 0.0} {:level 1, :kind :relational, :seeds 3, :mean-basins 2.0, :max-basins 2, :mean-options 4.0, :mean-transition-rows 4.0, :option-kinds {:reach 6, :stay 6}, :mean-failure-count 2.7700690731838016, :mean-damage-total 0.0}]; spawns 3 splits 0 merges 0 consolidations 134; spawn-criteria evals 134 statuses {:rejected 134} reasons {:flat 61, :no-spectral-gap 3, :low-timescale-separation 59, :diameter-within-horizon 134, :insufficient-evidence 44, :no-sustained-residual 67} candidate-means {:n-basins 1.544776119402985, :diameter 0.9477611940298507, :transitions 26.237681370527437} | health_gathering precision: raw 0.592 effective 0.283 gate 0.445 positive-fraction 0.565 attenuation {:total-drive 0.4645707913610497, :floor-proximity 0.0, :urgency 1.1271769019248397, :surprise 0.0}; confidence margin 1.884 efe 0.610 uncertainty 0.562; active-option-kind-fractions {:none 0.029903758020164987, :reach 0.004124656278643446, :stay 0.9659715857011916} selected-option-kinds {:reach 6, :stay 159} | health_gathering dynamics: interrupts 9 causes {:timeout 6, :shock 3} mean-elapsed 8.33, relabels 0 (events 0), failures 8.31 damage 0.00; sojourn n 8467 mean 36.71 max 158; observed terminations 156 mean-duration 53.79 max 159.00, final duration posterior mean 27.76 max-upper 95; habitual confidence 0.160 selectivity 0.853 gap 0.756 agreement 0.837 | - large-hierarchy health_gathering goal-blocks: active-ids 3.92 peak-levels 1.00 step-mean-levels 0.97 peak-sdr-bits 4
basic structure: max-levels 2, final-level-counts {1 1, 2 2, 3 1}, relational-step-fraction 0.262, level-2+-fraction 0.000, active-level-fractions {0 0.743956043956044, 1 0.256043956043956}, final-levels [{:level 0, :kind :primitive, :seeds 3, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 18}, :mean-failure-count 0.0, :mean-damage-total 0.0} {:level 1, :kind :relational, :seeds 1, :mean-basins 2.0, :max-basins 2, :mean-options 4.0, :mean-transition-rows 2.0, :option-kinds {:reach 2, :stay 2}, :mean-failure-count 1.7936142836436553, :mean-damage-total 0.0}]; spawns 1 splits 0 merges 0 consolidations 54; spawn-criteria evals 54 statuses {:rejected 54} reasons {:no-relational-level 40, :diameter-within-horizon 14, :insufficient-evidence 14} candidate-means {:n-basins 2.0, :diameter 0.5714285714285714, :transitions 10.037119111170075} | basic precision: raw 0.144 effective 0.000 gate 0.000 positive-fraction 0.000 attenuation {:total-drive 1.2619757153677402, :floor-proximity 0.0, :urgency 0.002252747252747253, :surprise 0.0}; confidence margin 1.810 efe 0.564 uncertainty 0.581; active-option-kind-fractions {:none 0.743956043956044, :reach 0.0016483516483516484, :stay 0.2543956043956044} selected-option-kinds {:reach 1, :stay 24} | basic dynamics: interrupts 2 causes {:timeout 1, :shock 1} mean-elapsed 8.50, relabels 0 (events 0), failures 1.79 damage 0.00; sojourn n 932 mean 33.79 max 73; observed terminations 23 mean-duration 39.78 max 74.00, final duration posterior mean 6.70 max-upper 49; habitual confidence 0.160 selectivity 0.275 gap 0.073 agreement 0.121 | - medium-hierarchy basic goal-blocks: active-ids 0.64 peak-levels 0.32 step-mean-levels 0.31 peak-sdr-bits 4
defend_the_center structure: max-levels 2, final-level-counts {1 2, 2 2, 3 2}, relational-step-fraction 0.924, level-2+-fraction 0.000, active-level-fractions {0 0.0894643908181283, 1 0.9105356091818717}, final-levels [{:level 0, :kind :primitive, :seeds 3, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 18}, :mean-failure-count 0.0, :mean-damage-total 0.0} {:level 1, :kind :relational, :seeds 3, :mean-basins 2.0, :max-basins 2, :mean-options 4.0, :mean-transition-rows 4.0, :option-kinds {:reach 6, :stay 6}, :mean-failure-count 11.669593150031483, :mean-damage-total 0.0}]; spawns 3 splits 0 merges 0 consolidations 79; spawn-criteria evals 79 statuses {:rejected 79} reasons {:no-relational-level 5, :diameter-within-horizon 74, :insufficient-evidence 27, :no-sustained-residual 21, :flat 1, :no-spectral-gap 1, :low-timescale-separation 1} candidate-means {:n-basins 1.9864864864864864, :diameter 0.9594594594594594, :transitions 25.641466995167704} | defend_the_center precision: raw 0.540 effective 0.159 gate 0.249 positive-fraction 0.300 attenuation {:total-drive 1.2047420753626228, :floor-proximity 0.0, :urgency 1.2410148126348834, :surprise 0.0}; confidence margin 1.831 efe 0.590 uncertainty 0.576; active-option-kind-fractions {:none 0.0894643908181283, :reach 0.007062978222483814, :stay 0.9034726309593879} selected-option-kinds {:reach 6, :stay 158} | defend_the_center dynamics: interrupts 39 causes {:timeout 6, :shock 33} mean-elapsed 28.31, relabels 0 (events 0), failures 35.01 damage 0.00; sojourn n 4641 mean 24.29 max 87; observed terminations 125 mean-duration 28.30 max 88.00, final duration posterior mean 14.80 max-upper 58; habitual confidence 0.160 selectivity 0.256 gap 0.087 agreement 0.556 | - medium-hierarchy defend_the_center goal-blocks: active-ids 3.78 peak-levels 0.96 step-mean-levels 0.93 peak-sdr-bits 4
health_gathering structure: max-levels 2, final-level-counts {1 2, 2 2, 3 2}, relational-step-fraction 0.976, level-2+-fraction 0.000, active-level-fractions {0 0.03282193158953722, 1 0.9671780684104627}, final-levels [{:level 0, :kind :primitive, :seeds 3, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 18}, :mean-failure-count 0.0, :mean-damage-total 0.0} {:level 1, :kind :relational, :seeds 3, :mean-basins 2.0, :max-basins 2, :mean-options 4.0, :mean-transition-rows 4.0, :option-kinds {:reach 6, :stay 6}, :mean-failure-count 2.7752807381844895, :mean-damage-total 0.0}]; spawns 3 splits 0 merges 0 consolidations 123; spawn-criteria evals 123 statuses {:rejected 123} reasons {:flat 47, :no-spectral-gap 3, :low-timescale-separation 46, :diameter-within-horizon 123, :insufficient-evidence 44, :no-sustained-residual 56} candidate-means {:n-basins 1.6178861788617886, :diameter 0.943089430894309, :transitions 25.53758224718689} | health_gathering precision: raw 0.583 effective 0.264 gate 0.420 positive-fraction 0.537 attenuation {:total-drive 0.5014843600444068, :floor-proximity 0.0, :urgency 1.0374748490945673, :surprise 0.0}; confidence margin 1.840 efe 0.602 uncertainty 0.575; active-option-kind-fractions {:none 0.03282193158953722, :reach 0.004527162977867203, :stay 0.9626509054325956} selected-option-kinds {:reach 6, :stay 153} | health_gathering dynamics: interrupts 9 causes {:timeout 6, :shock 3} mean-elapsed 8.33, relabels 0 (events 0), failures 8.33 damage 0.00; sojourn n 7691 mean 32.07 max 158; observed terminations 150 mean-duration 50.77 max 159.00, final duration posterior mean 26.25 max-upper 98; habitual confidence 0.160 selectivity 0.801 gap 0.731 agreement 0.826 | - medium-hierarchy health_gathering goal-blocks: active-ids 3.92 peak-levels 1.00 step-mean-levels 0.97 peak-sdr-bits 4
basic structure: max-levels 2, final-level-counts {1 1, 2 2, 3 1}, relational-step-fraction 0.262, level-2+-fraction 0.000, active-level-fractions {0 0.743956043956044, 1 0.256043956043956}, final-levels [{:level 0, :kind :primitive, :seeds 3, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 18}, :mean-failure-count 0.0, :mean-damage-total 0.0} {:level 1, :kind :relational, :seeds 1, :mean-basins 2.0, :max-basins 2, :mean-options 4.0, :mean-transition-rows 2.0, :option-kinds {:reach 2, :stay 2}, :mean-failure-count 1.7936142836436553, :mean-damage-total 0.0}]; spawns 1 splits 0 merges 0 consolidations 54; spawn-criteria evals 54 statuses {:rejected 54} reasons {:no-relational-level 40, :diameter-within-horizon 14, :insufficient-evidence 14} candidate-means {:n-basins 2.0, :diameter 0.5714285714285714, :transitions 10.037119111170075} | basic precision: raw 0.144 effective 0.000 gate 0.000 positive-fraction 0.000 attenuation {:total-drive 1.2619757153677402, :floor-proximity 0.0, :urgency 0.002252747252747253, :surprise 0.0}; confidence margin 1.810 efe 0.564 uncertainty 0.581; active-option-kind-fractions {:none 0.743956043956044, :reach 0.0016483516483516484, :stay 0.2543956043956044} selected-option-kinds {:reach 1, :stay 24} | basic dynamics: interrupts 2 causes {:timeout 1, :shock 1} mean-elapsed 8.50, relabels 0 (events 0), failures 1.79 damage 0.00; sojourn n 932 mean 33.79 max 73; observed terminations 23 mean-duration 39.78 max 74.00, final duration posterior mean 6.70 max-upper 49; habitual confidence 0.160 selectivity 0.275 gap 0.073 agreement 0.121 | - small-hierarchy basic goal-blocks: active-ids 0.64 peak-levels 0.32 step-mean-levels 0.31 peak-sdr-bits 4
defend_the_center structure: max-levels 2, final-level-counts {1 2, 2 2, 3 2}, relational-step-fraction 0.924, level-2+-fraction 0.000, active-level-fractions {0 0.08948194662480377, 1 0.9105180533751962}, final-levels [{:level 0, :kind :primitive, :seeds 3, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 18}, :mean-failure-count 0.0, :mean-damage-total 0.0} {:level 1, :kind :relational, :seeds 3, :mean-basins 2.0, :max-basins 2, :mean-options 4.0, :mean-transition-rows 4.0, :option-kinds {:reach 6, :stay 6}, :mean-failure-count 12.22593648702759, :mean-damage-total 0.0}]; spawns 3 splits 0 merges 0 consolidations 79; spawn-criteria evals 79 statuses {:rejected 79} reasons {:no-relational-level 5, :diameter-within-horizon 74, :insufficient-evidence 27, :no-sustained-residual 24, :flat 1, :no-spectral-gap 1, :low-timescale-separation 1} candidate-means {:n-basins 1.9864864864864864, :diameter 0.9594594594594594, :transitions 25.8311084425519} | defend_the_center precision: raw 0.539 effective 0.161 gate 0.253 positive-fraction 0.297 attenuation {:total-drive 1.2131907694477633, :floor-proximity 0.0, :urgency 1.2410020113814757, :surprise 0.0}; confidence margin 1.820 efe 0.589 uncertainty 0.580; active-option-kind-fractions {:none 0.08948194662480377, :reach 0.00706436420722135, :stay 0.9034536891679749} selected-option-kinds {:reach 6, :stay 160} | defend_the_center dynamics: interrupts 41 causes {:timeout 6, :shock 35} mean-elapsed 27.98, relabels 0 (events 0), failures 36.68 damage 0.00; sojourn n 4640 mean 24.05 max 87; observed terminations 125 mean-duration 27.94 max 88.00, final duration posterior mean 14.58 max-upper 58; habitual confidence 0.160 selectivity 0.280 gap 0.098 agreement 0.520 | - small-hierarchy defend_the_center goal-blocks: active-ids 3.78 peak-levels 0.96 step-mean-levels 0.93 peak-sdr-bits 4
health_gathering structure: max-levels 2, final-level-counts {1 2, 2 2, 3 2}, relational-step-fraction 0.976, level-2+-fraction 0.000, active-level-fractions {0 0.03282193158953722, 1 0.9671780684104627}, final-levels [{:level 0, :kind :primitive, :seeds 3, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 18}, :mean-failure-count 0.0, :mean-damage-total 0.0} {:level 1, :kind :relational, :seeds 3, :mean-basins 2.0, :max-basins 2, :mean-options 4.0, :mean-transition-rows 4.0, :option-kinds {:reach 6, :stay 6}, :mean-failure-count 2.7752807381844895, :mean-damage-total 0.0}]; spawns 3 splits 0 merges 0 consolidations 123; spawn-criteria evals 123 statuses {:rejected 123} reasons {:flat 47, :no-spectral-gap 3, :low-timescale-separation 46, :diameter-within-horizon 123, :insufficient-evidence 44, :no-sustained-residual 56} candidate-means {:n-basins 1.6178861788617886, :diameter 0.943089430894309, :transitions 25.53758224718689} | health_gathering precision: raw 0.583 effective 0.264 gate 0.420 positive-fraction 0.537 attenuation {:total-drive 0.5014843600444068, :floor-proximity 0.0, :urgency 1.0374748490945673, :surprise 0.0}; confidence margin 1.840 efe 0.602 uncertainty 0.575; active-option-kind-fractions {:none 0.03282193158953722, :reach 0.004527162977867203, :stay 0.9626509054325956} selected-option-kinds {:reach 6, :stay 153} | health_gathering dynamics: interrupts 9 causes {:timeout 6, :shock 3} mean-elapsed 8.33, relabels 0 (events 0), failures 8.33 damage 0.00; sojourn n 7691 mean 32.07 max 158; observed terminations 150 mean-duration 50.77 max 159.00, final duration posterior mean 26.25 max-upper 98; habitual confidence 0.160 selectivity 0.801 gap 0.731 agreement 0.826 | - small-hierarchy health_gathering goal-blocks: active-ids 3.92 peak-levels 1.00 step-mean-levels 0.97 peak-sdr-bits 4
basic structure: max-levels 2, final-level-counts {1 2, 2 2, 3 1}, relational-step-fraction 0.670, level-2+-fraction 0.000, active-level-fractions {0 0.3432406519654842, 1 0.6567593480345159}, final-levels [{:level 0, :kind :primitive, :seeds 3, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 18}, :mean-failure-count 0.0, :mean-damage-total 0.0} {:level 1, :kind :relational, :seeds 2, :mean-basins 2.0, :max-basins 2, :mean-options 4.0, :mean-transition-rows 2.5, :option-kinds {:reach 4, :stay 4}, :mean-failure-count 1.8968071418218275, :mean-damage-total 0.0}]; spawns 2 splits 0 merges 0 consolidations 46; spawn-criteria evals 46 statuses {:rejected 46} reasons {:no-relational-level 15, :diameter-within-horizon 31, :insufficient-evidence 31} candidate-means {:n-basins 2.0, :diameter 0.8064516129032258, :transitions 10.268347450960588} | basic precision: raw 0.383 effective 0.000 gate 0.000 positive-fraction 0.000 attenuation {:total-drive 2.5182377290680042, :floor-proximity 0.0, :urgency 0.0032738095238095235, :surprise 0.0}; confidence margin 1.957 efe 0.583 uncertainty 0.538; active-option-kind-fractions {:none 0.3432406519654842, :reach 0.003835091083413231, :stay 0.6529242569511026} selected-option-kinds {:reach 3, :stay 41} | basic dynamics: interrupts 3 causes {:shock 2, :timeout 1} mean-elapsed 7.33, relabels 0 (events 0), failures 3.79 damage 0.00; sojourn n 2055 mean 35.05 max 73; observed terminations 41 mean-duration 49.59 max 74.00, final duration posterior mean 14.20 max-upper 79; habitual confidence 0.160 selectivity 0.293 gap 0.087 agreement 0.177 | - xlarge-hierarchy basic goal-blocks: active-ids 1.33 peak-levels 0.56 step-mean-levels 0.54 peak-sdr-bits 4
defend_the_center structure: max-levels 2, final-level-counts {1 2, 2 2, 3 2}, relational-step-fraction 0.924, level-2+-fraction 0.000, active-level-fractions {0 0.08944684189878384, 1 0.9105531581012162}, final-levels [{:level 0, :kind :primitive, :seeds 3, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 18}, :mean-failure-count 0.0, :mean-damage-total 0.0} {:level 1, :kind :relational, :seeds 3, :mean-basins 2.0, :max-basins 2, :mean-options 4.0, :mean-transition-rows 4.0, :option-kinds {:reach 6, :stay 6}, :mean-failure-count 11.365477771254433, :mean-damage-total 0.0}]; spawns 3 splits 0 merges 0 consolidations 79; spawn-criteria evals 79 statuses {:rejected 79} reasons {:no-relational-level 5, :diameter-within-horizon 74, :insufficient-evidence 27, :no-sustained-residual 12, :flat 1, :no-spectral-gap 1, :low-timescale-separation 1} candidate-means {:n-basins 1.9864864864864864, :diameter 0.9594594594594594, :transitions 25.62127315478036} | defend_the_center precision: raw 0.540 effective 0.087 gate 0.139 positive-fraction 0.185 attenuation {:total-drive 1.413714163574027, :floor-proximity 0.0, :urgency 1.2914059435072576, :surprise 0.0}; confidence margin 1.832 efe 0.590 uncertainty 0.576; active-option-kind-fractions {:none 0.08944684189878384, :reach 0.007061592781482934, :stay 0.9034915653197332} selected-option-kinds {:reach 6, :stay 157} | defend_the_center dynamics: interrupts 38 causes {:timeout 6, :shock 32} mean-elapsed 28.16, relabels 0 (events 0), failures 34.10 damage 0.00; sojourn n 4642 mean 24.51 max 87; observed terminations 125 mean-duration 28.58 max 88.00, final duration posterior mean 14.93 max-upper 58; habitual confidence 0.160 selectivity 0.268 gap 0.104 agreement 0.628 | - xlarge-hierarchy defend_the_center goal-blocks: active-ids 3.78 peak-levels 0.96 step-mean-levels 0.93 peak-sdr-bits 4
health_gathering structure: max-levels 2, final-level-counts {1 2, 2 2, 3 2}, relational-step-fraction 0.978, level-2+-fraction 0.000, active-level-fractions {0 0.031071428571428573, 1 0.9689285714285715}, final-levels [{:level 0, :kind :primitive, :seeds 3, :mean-basins 0.0, :max-basins 0, :mean-options 6.0, :mean-transition-rows 0.0, :option-kinds {:primitive 18}, :mean-failure-count 0.0, :mean-damage-total 0.0} {:level 1, :kind :relational, :seeds 3, :mean-basins 2.0, :max-basins 2, :mean-options 4.0, :mean-transition-rows 4.0, :option-kinds {:reach 6, :stay 6}, :mean-failure-count 2.7780039038848354, :mean-damage-total 0.0}]; spawns 3 splits 0 merges 0 consolidations 129; spawn-criteria evals 129 statuses {:rejected 129} reasons {:flat 38, :no-spectral-gap 3, :low-timescale-separation 37, :diameter-within-horizon 129, :insufficient-evidence 46, :no-sustained-residual 58} candidate-means {:n-basins 1.7054263565891472, :diameter 0.9457364341085271, :transitions 25.39953089177131} | health_gathering precision: raw 0.588 effective 0.282 gate 0.447 positive-fraction 0.559 attenuation {:total-drive 0.46787326642064325, :floor-proximity 0.0, :urgency 1.0973809523809523, :surprise 0.0}; confidence margin 1.872 efe 0.607 uncertainty 0.566; active-option-kind-fractions {:none 0.031071428571428573, :reach 0.004285714285714286, :stay 0.9646428571428571} selected-option-kinds {:reach 6, :stay 153} | health_gathering dynamics: interrupts 9 causes {:timeout 6, :shock 3} mean-elapsed 8.33, relabels 0 (events 0), failures 8.33 damage 0.00; sojourn n 8139 mean 36.44 max 158; observed terminations 150 mean-duration 53.76 max 159.00, final duration posterior mean 27.62 max-upper 105; habitual confidence 0.160 selectivity 0.777 gap 0.568 agreement 0.623 | - xlarge-hierarchy health_gathering goal-blocks: active-ids 3.92 peak-levels 1.00 step-mean-levels 0.97 peak-sdr-bits 4

No defaults or accepted artifacts were changed; adoption is not automatic.
