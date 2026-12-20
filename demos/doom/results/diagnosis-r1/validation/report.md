# Doom model-size sweep (model-size-sweep)

- Phase: :screening; variants: (:medium :noskill :habit-major); arms: ("habit-major-flat" "medium-flat" "noskill-flat")
- Frozen reference: `results/effectiveness-v5/summary.edn`
- Source: 3d897a9

## Screening results

| Scenario | Arm | n | Mean reward | SD | Mean steps | Reached |
|---|---|---:|---:|---:|---:|---:|
| medium-flat | basic | 120 | -192.175 | 241.979 | 43.9 | 52 |
| medium-flat | defend_the_center | 120 | -0.983 | 0.129 | 71.7 | 0 |
| medium-flat | health_gathering | 120 | 343.100 | 90.296 | 109.7 | 15 |
| noskill-flat | basic | 120 | -0.875 | 111.569 | 19.4 | 77 |
| noskill-flat | defend_the_center | 120 | 7.267 | 3.067 | 139.7 | 116 |
| noskill-flat | health_gathering | 120 | 403.700 | 110.127 | 122.8 | 31 |
| habit-major-flat | basic | 120 | 14.325 | 90.800 | 17.5 | 81 |
| habit-major-flat | defend_the_center | 120 | 6.217 | 4.021 | 127.2 | 105 |
| habit-major-flat | health_gathering | 120 | 328.333 | 103.477 | 105.0 | 14 |

## Variant vs medium baseline (variant - medium, paired seeds)

- vs-medium habit-major-flat basic: diff 206.500 (95% CI 180.600..232.400, means 14.325 vs -192.175)
- vs-medium habit-major-flat defend_the_center: diff 7.200 (95% CI 5.850..8.550, means 6.217 vs -0.983)
- vs-medium habit-major-flat health_gathering: diff -14.767 (95% CI -75.733..46.200, means 328.333 vs 343.100)
- vs-medium noskill-flat basic: diff 191.300 (95% CI 168.550..214.050, means -0.875 vs -192.175)
- vs-medium noskill-flat defend_the_center: diff 8.250 (95% CI 8.017..8.483, means 7.267 vs -0.983)
- vs-medium noskill-flat health_gathering: diff 60.600 (95% CI 19.067..102.133, means 403.700 vs 343.100)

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
### noskill-flat
- basic vs `agent`: new -0.875 vs frozen 17.717 (diff -18.592, paired 95% CI -30.083..-1.417, reached 77 vs 237)
- basic vs `linear-q`: new -0.875 vs frozen -72.080 (diff 71.205, paired 95% CI -3.183..17.350, reached 77 vs 164)
- basic vs `scripted`: new -0.875 vs frozen 57.027 (diff -57.902, paired 95% CI -60.200..-48.400, reached 77 vs 287)
- basic vs `random`: new -0.875 vs frozen -142.697 (diff 141.822, paired 95% CI 150.417..165.333, reached 77 vs 108)
- defend_the_center vs `agent`: new 7.267 vs frozen 3.180 (diff 4.087, paired 95% CI 2.983..3.700, reached 116 vs 216)
- defend_the_center vs `linear-q`: new 7.267 vs frozen 5.873 (diff 1.393, paired 95% CI 1.000..1.633, reached 116 vs 251)
- defend_the_center vs `scripted`: new 7.267 vs frozen 0.977 (diff 6.290, paired 95% CI 5.967..6.667, reached 116 vs 79)
- defend_the_center vs `random`: new 7.267 vs frozen 0.580 (diff 6.687, paired 95% CI 6.350..6.983, reached 116 vs 52)
- health_gathering vs `agent`: new 403.700 vs frozen 466.653 (diff -62.953, paired 95% CI -185.667..-89.467, reached 31 vs 142)
- health_gathering vs `linear-q`: new 403.700 vs frozen 516.267 (diff -112.567, paired 95% CI -146.133..-53.933, reached 31 vs 194)
- health_gathering vs `scripted`: new 403.700 vs frozen 457.640 (diff -53.940, paired 95% CI -75.267..-7.200, reached 31 vs 105)
- health_gathering vs `random`: new 403.700 vs frozen 396.627 (diff 7.073, paired 95% CI -1.133..24.867, reached 31 vs 67)
### habit-major-flat
- basic vs `agent`: new 14.325 vs frozen 17.717 (diff -3.392, paired 95% CI -18.033..16.933, reached 81 vs 237)
- basic vs `linear-q`: new 14.325 vs frozen -72.080 (diff 86.405, paired 95% CI 15.167..29.400, reached 81 vs 164)
- basic vs `scripted`: new 14.325 vs frozen 57.027 (diff -42.702, paired 95% CI -41.850..-36.350, reached 81 vs 287)
- basic vs `random`: new 14.325 vs frozen -142.697 (diff 157.022, paired 95% CI 162.467..183.683, reached 81 vs 108)
- defend_the_center vs `agent`: new 6.217 vs frozen 3.180 (diff 3.037, paired 95% CI 1.533..3.050, reached 105 vs 216)
- defend_the_center vs `linear-q`: new 6.217 vs frozen 5.873 (diff 0.343, paired 95% CI -1.167..1.700, reached 105 vs 251)
- defend_the_center vs `scripted`: new 6.217 vs frozen 0.977 (diff 5.240, paired 95% CI 3.800..6.733, reached 105 vs 79)
- defend_the_center vs `random`: new 6.217 vs frozen 0.580 (diff 5.637, paired 95% CI 4.183..7.050, reached 105 vs 52)
- health_gathering vs `agent`: new 328.333 vs frozen 466.653 (diff -138.320, paired 95% CI -280.467..-145.400, reached 14 vs 142)
- health_gathering vs `linear-q`: new 328.333 vs frozen 516.267 (diff -187.933, paired 95% CI -202.067..-148.733, reached 14 vs 194)
- health_gathering vs `scripted`: new 328.333 vs frozen 457.640 (diff -129.307, paired 95% CI -131.200..-102.000, reached 14 vs 105)
- health_gathering vs `random`: new 328.333 vs frozen 396.627 (diff -68.293, paired 95% CI -69.933..-57.067, reached 14 vs 67)

## Hierarchy vs flat per variant


## Diagnostics and learning curves

### medium-flat
- basic: progress `peaked-declining`, capacity `pressure`, recommendation `reduce-or-regularize`; mean drive 3.408, curiosity 0.0000, credit 0.995, efe-fallback 0.002
- defend_the_center: progress `improving`, capacity `pressure`, recommendation `increase-capacity`; mean drive 0.778, curiosity 0.0333, credit -0.072, efe-fallback 0.000
- health_gathering: progress `improving`, capacity `headroom`, recommendation `continue-training`; mean drive 0.535, curiosity 0.0291, credit 0.768, efe-fallback 0.000
- medium-flat basic blocks: 0:-146.4 12:-265.1 24:-138.4 36:-164.6 48:-246.4
- medium-flat defend_the_center blocks: 0:-1.0 12:-1.0 24:-1.0 36:-1.0 48:-1.0
- medium-flat health_gathering blocks: 0:355.0 12:345.5 24:340.2 36:326.7 48:348.2
### noskill-flat
- basic: progress `improving`, capacity `headroom`, recommendation `continue-training`; mean drive 2.583, curiosity 0.0007, credit 1.078, efe-fallback 0.002
- defend_the_center: progress `peaked-declining`, capacity `headroom`, recommendation `reduce-or-regularize`; mean drive 1.581, curiosity 0.0205, credit 0.351, efe-fallback 0.000
- health_gathering: progress `plateaued`, capacity `pressure`, recommendation `increase-capacity`; mean drive 0.496, curiosity 0.0371, credit 0.810, efe-fallback 0.000
- noskill-flat basic blocks: 0:14.1 12:14.9 24:2.7 36:-55.4 48:19.3
- noskill-flat defend_the_center blocks: 0:5.7 12:8.0 24:7.2 36:8.5 48:7.0
- noskill-flat health_gathering blocks: 0:402.0 12:396.3 24:409.7 36:389.7 48:420.8
### habit-major-flat
- basic: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 2.572, curiosity 0.0005, credit 1.037, efe-fallback 0.000
- defend_the_center: progress `peaked-declining`, capacity `headroom`, recommendation `reduce-or-regularize`; mean drive 1.684, curiosity 0.0181, credit 0.309, efe-fallback 0.000
- health_gathering: progress `peaked-declining`, capacity `headroom`, recommendation `reduce-or-regularize`; mean drive 0.572, curiosity 0.0325, credit 0.765, efe-fallback 0.000
- habit-major-flat basic blocks: 0:-27.1 12:13.9 24:40.2 36:17.6 48:27.0
- habit-major-flat defend_the_center blocks: 0:3.6 12:7.1 24:6.0 36:8.1 48:6.2
- habit-major-flat health_gathering blocks: 0:337.7 12:284.0 24:306.8 36:378.3 48:334.8

No defaults or accepted artifacts were changed; adoption is not automatic.
