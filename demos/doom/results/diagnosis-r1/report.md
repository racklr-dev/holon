# Doom model-size sweep (model-size-sweep)

- Phase: :screening; variants: (:medium :noskill :habit-major); arms: ("habit-major-flat" "medium-flat" "noskill-flat")
- Frozen reference: `results/effectiveness-v5/summary.edn`
- Source: f591822

## Screening results

| Scenario | Arm | n | Mean reward | SD | Mean steps | Reached |
|---|---|---:|---:|---:|---:|---:|
| medium-flat | basic | 72 | -204.486 | 212.082 | 50.6 | 25 |
| medium-flat | defend_the_center | 72 | -0.986 | 0.118 | 70.8 | 0 |
| medium-flat | health_gathering | 72 | 352.278 | 102.259 | 111.3 | 10 |
| noskill-flat | basic | 72 | -3.903 | 110.656 | 20.4 | 46 |
| noskill-flat | defend_the_center | 72 | 5.792 | 3.323 | 129.7 | 63 |
| noskill-flat | health_gathering | 72 | 376.278 | 106.614 | 117.3 | 18 |
| habit-major-flat | basic | 72 | -37.250 | 153.583 | 25.3 | 41 |
| habit-major-flat | defend_the_center | 72 | 6.403 | 3.714 | 130.3 | 62 |
| habit-major-flat | health_gathering | 72 | 313.111 | 87.798 | 101.9 | 6 |

## Variant vs medium baseline (variant - medium, paired seeds)

- vs-medium habit-major-flat basic: diff 167.236 (95% CI 116.000..219.292, means -37.250 vs -204.486)
- vs-medium habit-major-flat defend_the_center: diff 7.389 (95% CI 6.542..8.292, means 6.403 vs -0.986)
- vs-medium habit-major-flat health_gathering: diff -39.167 (95% CI -72.333..22.833, means 313.111 vs 352.278)
- vs-medium noskill-flat basic: diff 200.583 (95% CI 168.125..260.500, means -3.903 vs -204.486)
- vs-medium noskill-flat defend_the_center: diff 6.778 (95% CI 5.208..8.792, means 5.792 vs -0.986)
- vs-medium noskill-flat health_gathering: diff 24.000 (95% CI -59.167..133.833, means 376.278 vs 352.278)

## Frozen v5 comparisons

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
### noskill-flat
- basic vs `agent`: new -3.903 vs frozen 17.717 (diff -21.619, paired 95% CI -38.708..-6.925, reached 46 vs 237)
- basic vs `linear-q`: new -3.903 vs frozen -72.080 (diff 68.177, paired 95% CI -20.825..266.642, reached 46 vs 164)
- basic vs `scripted`: new -3.903 vs frozen 57.027 (diff -60.929, paired 95% CI -88.492..-30.775, reached 46 vs 287)
- basic vs `random`: new -3.903 vs frozen -142.697 (diff 138.794, paired 95% CI 97.542..166.092, reached 46 vs 108)
- defend_the_center vs `agent`: new 5.792 vs frozen 3.180 (diff 2.612, paired 95% CI 0.650..7.492, reached 63 vs 216)
- defend_the_center vs `linear-q`: new 5.792 vs frozen 5.873 (diff -0.082, paired 95% CI -2.267..2.292, reached 63 vs 251)
- defend_the_center vs `scripted`: new 5.792 vs frozen 0.977 (diff 4.815, paired 95% CI 3.167..7.025, reached 63 vs 79)
- defend_the_center vs `random`: new 5.792 vs frozen 0.580 (diff 5.212, paired 95% CI 3.817..7.108, reached 63 vs 52)
- health_gathering vs `agent`: new 376.278 vs frozen 466.653 (diff -90.376, paired 95% CI -214.133..100.500, reached 18 vs 142)
- health_gathering vs `linear-q`: new 376.278 vs frozen 516.267 (diff -139.989, paired 95% CI -166.200..-117.567, reached 18 vs 194)
- health_gathering vs `scripted`: new 376.278 vs frozen 457.640 (diff -81.362, paired 95% CI -146.000..-33.633, reached 18 vs 105)
- health_gathering vs `random`: new 376.278 vs frozen 396.627 (diff -20.349, paired 95% CI -86.467..32.567, reached 18 vs 67)
### habit-major-flat
- basic vs `agent`: new -37.250 vs frozen 17.717 (diff -54.967, paired 95% CI -66.117..-45.417, reached 41 vs 237)
- basic vs `linear-q`: new -37.250 vs frozen -72.080 (diff 34.830, paired 95% CI -27.533..225.433, reached 41 vs 164)
- basic vs `scripted`: new -37.250 vs frozen 57.027 (diff -94.277, paired 95% CI -129.700..-77.433, reached 41 vs 287)
- basic vs `random`: new -37.250 vs frozen -142.697 (diff 105.447, paired 95% CI 79.433..113.967, reached 41 vs 108)
- defend_the_center vs `agent`: new 6.403 vs frozen 3.180 (diff 3.223, paired 95% CI 2.183..5.242, reached 62 vs 216)
- defend_the_center vs `linear-q`: new 6.403 vs frozen 5.873 (diff 0.529, paired 95% CI 0.042..0.883, reached 62 vs 251)
- defend_the_center vs `scripted`: new 6.403 vs frozen 0.977 (diff 5.426, paired 95% CI 4.775..6.250, reached 62 vs 79)
- defend_the_center vs `random`: new 6.403 vs frozen 0.580 (diff 5.823, paired 95% CI 4.858..6.900, reached 62 vs 52)
- health_gathering vs `agent`: new 313.111 vs frozen 466.653 (diff -153.542, paired 95% CI -227.300..-10.500, reached 6 vs 142)
- health_gathering vs `linear-q`: new 313.111 vs frozen 516.267 (diff -203.156, paired 95% CI -231.533..-174.433, reached 6 vs 194)
- health_gathering vs `scripted`: new 313.111 vs frozen 457.640 (diff -144.529, paired 95% CI -159.167..-144.633, reached 6 vs 105)
- health_gathering vs `random`: new 313.111 vs frozen 396.627 (diff -83.516, paired 95% CI -99.633..-78.433, reached 6 vs 67)

## Hierarchy vs flat per variant


## Diagnostics and learning curves

### medium-flat
- basic: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 3.081, curiosity 0.0009, credit 0.797, efe-fallback 0.007
- defend_the_center: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 1.393, curiosity 0.0225, credit -0.077, efe-fallback 0.001
- health_gathering: progress `plateaued`, capacity `pressure`, recommendation `increase-capacity`; mean drive 0.542, curiosity 0.0449, credit 0.790, efe-fallback 0.000
- medium-flat basic blocks: 0:-230.2 12:-178.8
- medium-flat defend_the_center blocks: 0:-1.0 12:-1.0
- medium-flat health_gathering blocks: 0:348.2 12:356.3
### noskill-flat
- basic: progress `improving`, capacity `headroom`, recommendation `continue-training`; mean drive 2.475, curiosity 0.0013, credit 0.979, efe-fallback 0.007
- defend_the_center: progress `improving`, capacity `pressure`, recommendation `increase-capacity`; mean drive 1.634, curiosity 0.0284, credit 0.296, efe-fallback 0.000
- health_gathering: progress `improving`, capacity `pressure`, recommendation `increase-capacity`; mean drive 0.531, curiosity 0.0660, credit 0.801, efe-fallback 0.000
- noskill-flat basic blocks: 0:-27.6 12:19.8
- noskill-flat defend_the_center blocks: 0:4.7 12:6.9
- noskill-flat health_gathering blocks: 0:348.9 12:403.7
### habit-major-flat
- basic: progress `improving`, capacity `headroom`, recommendation `continue-training`; mean drive 2.733, curiosity 0.0009, credit 1.015, efe-fallback 0.007
- defend_the_center: progress `improving`, capacity `pressure`, recommendation `increase-capacity`; mean drive 1.649, curiosity 0.0254, credit 0.319, efe-fallback 0.001
- health_gathering: progress `peaked-declining`, capacity `headroom`, recommendation `reduce-or-regularize`; mean drive 0.579, curiosity 0.0454, credit 0.769, efe-fallback 0.000
- habit-major-flat basic blocks: 0:-62.4 12:-12.1
- habit-major-flat defend_the_center blocks: 0:5.5 12:7.3
- habit-major-flat health_gathering blocks: 0:342.2 12:284.0

No defaults or accepted artifacts were changed; adoption is not automatic.
