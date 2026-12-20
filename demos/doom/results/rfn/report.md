# Unified sensorimotor Doom evaluation (rfn)

- Arm: `sensorimotor-runtime` (default-off; separate from official v5 and Doom defaults)
- Frozen reference: `results/effectiveness-v5/summary.edn` (controls/baselines summarized there)
- Seeds: [1 2 3 4 5], episodes/seed: 60, block size: 12
- Source: 9960bc7

## Pooled results

| Scenario | n | Mean reward | SD | Mean steps | Reached |
|---|---:|---:|---:|---:|---:|
| basic | 300 | -210.567 | 167.499 | 55.7 | 80 |
| defend_the_center | 300 | 0.310 | 1.985 | 81.5 | 47 |
| health_gathering | 300 | 430.547 | 135.481 | 126.7 | 117 |

## Frozen v5 comparisons (new - frozen, paired seeds)

- basic vs `agent`: new -210.567 vs frozen 17.717 (diff -228.283, paired 95% CI -248.700..-202.160, reached 80 vs 237)
- basic vs `linear-q`: new -210.567 vs frozen -72.080 (diff -138.487, paired 95% CI -219.217..-9.423, reached 80 vs 164)
- basic vs `scripted`: new -210.567 vs frozen 57.027 (diff -267.593, paired 95% CI -275.317..-255.677, reached 80 vs 287)
- basic vs `random`: new -210.567 vs frozen -142.697 (diff -67.870, paired 95% CI -89.877..-46.803, reached 80 vs 108)
- defend_the_center vs `agent`: new 0.310 vs frozen 3.180 (diff -2.870, paired 95% CI -3.940..-1.543, reached 47 vs 216)
- defend_the_center vs `linear-q`: new 0.310 vs frozen 5.873 (diff -5.563, paired 95% CI -5.883..-5.217, reached 47 vs 251)
- defend_the_center vs `scripted`: new 0.310 vs frozen 0.977 (diff -0.667, paired 95% CI -0.950..-0.347, reached 47 vs 79)
- defend_the_center vs `random`: new 0.310 vs frozen 0.580 (diff -0.270, paired 95% CI -0.653..0.177, reached 47 vs 52)
- health_gathering vs `agent`: new 430.547 vs frozen 466.653 (diff -36.107, paired 95% CI -122.653..54.440, reached 117 vs 142)
- health_gathering vs `linear-q`: new 430.547 vs frozen 516.267 (diff -85.720, paired 95% CI -113.680..-55.173, reached 117 vs 194)
- health_gathering vs `scripted`: new 430.547 vs frozen 457.640 (diff -27.093, paired 95% CI -41.893..-8.093, reached 117 vs 105)
- health_gathering vs `random`: new 430.547 vs frozen 396.627 (diff 33.920, paired 95% CI 25.987..41.640, reached 117 vs 67)

## Learning and runtime diagnostics

- basic: progress `peaked-declining`, capacity `headroom`, recommendation `reduce-or-regularize`; mean drive 3.056, curiosity 0.0000, credit 0.174, efe-fallback 0.028, skill-proposal 1.000
- defend_the_center: progress `plateaued`, capacity `headroom`, recommendation `change-representation-or-learning-params`; mean drive 1.724, curiosity 0.0824, credit 0.031, efe-fallback 0.013, skill-proposal 1.000
- health_gathering: progress `peaked-declining`, capacity `headroom`, recommendation `reduce-or-regularize`; mean drive 0.444, curiosity 0.2680, credit 1.266, efe-fallback 0.008, skill-proposal 1.000

No defaults or accepted artifacts were changed; adoption is not automatic.

