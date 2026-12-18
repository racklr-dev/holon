# Real-text byte LM runs

These runs are small: 200 KB slices with about 7k parameters (three seeds, 2,000 steps), a larger 1 MB run with about 12k parameters and matched baselines, and a long-passage evaluation that streams 1,024-byte passages through the model state. They show that the training path works end to end and which way things move. They are not a scaling study.

## Setup

- Corpora: the first 200,000 bytes of TinyStories V2 GPT-4 valid and the first 200,000 bytes of enwik8 for the matched small comparison; the first 1,000,000 bytes of each for the larger run. `bench/scripts/fetch-lm-data.sh` fetches both slices.
- Small split: the first 120,000 bytes are used for random training sequences of length 32. Validation uses fixed non-overlapping 32-byte chunks starting at `len - 10,000`.
- Large split: the first 800,000 bytes are used for random training sequences of length 48. Validation uses fixed non-overlapping 48-byte chunks starting at `len - 100,000`.
- Validation sample size: the original comparison tables below were measured on 32 validation chunks (1,024 bytes small, 1,536 bytes large). That is a small sample: differences under roughly 0.1 bpb are noisy, and the per-seed spread already shows it. The Jolt runner and `bench/baselines_torch.py` now default to 256 chunks (`:val-seqs 256` / sixth argument); use `bench/scripts/run-lm-bench.sh small|large|long` to reproduce all presets with the larger validation set. The Round 5 FFN/SWA ablation reports both the 32-chunk and 256-chunk samples from the same trained models.
- Metric: mean next-byte cross-entropy in bits per byte (`nats / ln 2`).
- GLA (`holon.memory.gla` in Jolt): byte vocabulary 256, causal depthwise conv kernel 3, SiLU output gate, output RMSNorm, and selective decay per key and value dimension. Optional branches: a SwiGLU FFN (`:d-ff`, hidden width, default 0 disables) after the gated output and before the final RMSNorm, and a causal sliding-window attention branch (`:swa-window`, default 0 disables; query/key width `:d-swa`, default `d-v`) projecting from the conv output with learned per-lag bias and summing into o-pre before the SiLU gate. Forward and backward are hand-written, gradient-checked against finite differences, and cross-checked against a pure-Jolt reference path; training uses Adam at lr 0.01 with batch size 1.
- Baselines: `bench/baselines_torch.py` runs under PyTorch 2.15 via `uv` as an external benchmark oracle, outside the Jolt runtime. It trains a matched causal Transformer and a Mamba-lite model (depthwise causal conv, selective scan, SiLU gate) for the same steps, learning rate and budget. The bigram baseline is online Laplace-smoothed and runs in Jolt on the same split. The Round 5 FFN/SWA matched-parameter controls are plain Jolt GLA runs with adjusted `d-in`/`d-k`/`d-v`; the torch baselines were not rerun for the ablations.

## Small comparison, 2,000 steps, 200 KB slices

GLA: `d-in 12`, `d-k 12`, `d-v 12`, 7,360 parameters (checked by `holon.memory.gla/param-count`). Seeds 1, 2 and 3; means with per-seed bpb in brackets.

| Model (params) | TinyStories bpb | TinyStories acc | enwik8 bpb | enwik8 acc |
|---|---:|---:|---:|---:|
| Bigram (Laplace) | 3.584 | 0.275 | 4.471 | 0.207 |
| Tiny Transformer (6,800) | 3.502 (3.480, 3.519, 3.507) | 0.277 | 4.517 (4.436, 4.643, 4.471) | 0.184 |
| GLA, Jolt (7,360) | 3.064 (3.082, 3.049, 3.060) | 0.371 | 4.228 (4.274, 4.144, 4.267) | 0.280 |
| Mamba-lite (6,880) | 3.074 (3.046, 3.100, 3.076) | 0.388 | 4.050 (4.096, 4.043, 4.011) | 0.304 |

At 4,000 steps, GLA (seeds 1 and 2) reached 2.979 bpb on TinyStories (3.014, 2.944) and 4.183 on enwik8 (4.115, 4.251). The Transformer and Mamba-lite numbers were not rerun at 4,000 steps.

Adding output RMSNorm and the selective value-dimension gate brought TinyStories from 3.225 to 3.064 bpb over three seeds, about level with Mamba-lite at a slightly larger parameter count. enwik8 is still about 0.18 bpb behind Mamba-lite and has a wide seed spread (4.144 to 4.274).

## Larger matched comparison, 2,000 steps, 1 MB slices, seed 1

GLA: `d-in 24`, `d-k 16`, `d-v 16`, 12,960 parameters, sequence length 48. Transformer 12,120 parameters; Mamba-lite 12,352 parameters.

| Model (params) | TinyStories bpb | TinyStories acc | enwik8 bpb | enwik8 acc |
|---|---:|---:|---:|---:|
| Bigram (Laplace) | 3.186 | 0.353 | 3.723 | 0.252 |
| Transformer (12,120) | 3.366 | 0.313 | 3.854 | 0.236 |
| GLA, Jolt (12,960) | 2.646 | 0.468 | 3.466 | 0.323 |
| Mamba-lite (12,352) | 2.560 | 0.444 | 3.404 | 0.317 |

Mamba-lite still leads by about 0.06-0.09 bpb at this setting. GLA beats the Transformer and the bigram on both corpora. These larger-setting rows are seed 1 only; the gap is a single-seed estimate, not a resolved difference (the small-setting seed spread reaches 0.13 bpb on enwik8).

## Long-passage run

GLA with the same 12,960-parameter shape was trained on 128-byte sequences for 1,000 steps (seed 1, 1 MB slices) and scored on 16 whole 1,024-byte validation passages (16,384 bytes total, still a small sample), carrying state across every token with no chunk resets (`gla/score-stream`). `holon.bench.lm/run-long-passage` builds those passages once and scores both GLA and the Laplace bigram on exactly the same bytes with state reset per passage; `bench/scripts/run-lm-bench.sh long` reproduced the values below:

| Model | TinyStories bpb | enwik8 bpb |
|---|---:|---:|
| GLA, 1,024-token passages | 2.628 | 3.469 |
| Bigram on the same passages | 3.285 | 3.763 |

## Round 5 FFN and SWA ablations

These rows use the same data slices, training budget (2,000 steps, lr 0.01, batch size 1), and seeds as the tables above; the baseline rows reproduce the original numbers. `matched-*` rows are plain GLA (no FFN or SWA) with adjusted `d-in`/`d-k`/`d-v` chosen to land near the parameter count of the variant they bracket. The 32-chunk columns use the first 32 validation chunks (the same bytes as the original small and large tables); the 256-chunk columns use the larger validation sample from the same trained model. Small rows are means over seeds 1-3 with per-seed bpb and accuracy in brackets; large rows are seed 1 only. Bigram numbers are unchanged from the tables above. `jolt -A:bench bench/scripts/gla-ablation.clj` reproduces these rows.

### Small 200 KB slices

TinyStories:

| Model (params) | 32 bpb | 32 acc | 256 bpb | 256 acc |
|---|---:|---:|---:|---:|
| GLA baseline (7360) | 3.064 (3.082, 3.049, 3.060) | 0.371 (0.382, 0.364, 0.366) | 2.979 (2.986, 2.993, 2.959) | 0.401 (0.403, 0.397, 0.404) |
| Matched plain GLA (~SWA) (7812) | 3.064 (3.116, 3.070, 3.006) | 0.381 (0.374, 0.364, 0.404) | 2.973 (2.984, 2.972, 2.964) | 0.402 (0.401, 0.391, 0.414) |
| GLA + SWA (7808) | 3.091 (3.106, 3.097, 3.069) | 0.383 (0.365, 0.379, 0.406) | 2.963 (2.999, 2.951, 2.940) | 0.409 (0.400, 0.402, 0.424) |
| Matched plain GLA (~FFN) (8288) | 3.052 (3.096, 3.074, 2.986) | 0.375 (0.357, 0.367, 0.402) | 2.955 (3.005, 2.950, 2.911) | 0.409 (0.398, 0.406, 0.422) |
| GLA + FFN (8284) | 3.091 (3.162, 3.067, 3.044) | 0.380 (0.359, 0.388, 0.392) | 2.979 (3.043, 2.934, 2.959) | 0.398 (0.370, 0.415, 0.409) |
| Matched plain GLA (~FFN+SWA) (8712) | 3.073 (3.161, 3.045, 3.011) | 0.373 (0.350, 0.376, 0.394) | 2.956 (3.017, 2.937, 2.913) | 0.407 (0.394, 0.408, 0.418) |
| GLA + FFN + SWA (8732) | 3.078 (3.151, 3.057, 3.028) | 0.379 (0.358, 0.392, 0.386) | 2.937 (2.969, 2.930, 2.911) | 0.413 (0.413, 0.407, 0.420) |

enwik8:

| Model (params) | 32 bpb | 32 acc | 256 bpb | 256 acc |
|---|---:|---:|---:|---:|
| GLA baseline (7360) | 4.228 (4.274, 4.144, 4.267) | 0.280 (0.263, 0.294, 0.281) | 4.418 (4.420, 4.385, 4.451) | 0.247 (0.242, 0.256, 0.242) |
| Matched plain GLA (~SWA) (7812) | 4.221 (4.209, 4.240, 4.213) | 0.286 (0.294, 0.265, 0.297) | 4.394 (4.405, 4.349, 4.429) | 0.253 (0.264, 0.236, 0.258) |
| GLA + SWA (7808) | 4.223 (4.211, 4.133, 4.323) | 0.302 (0.294, 0.316, 0.296) | 4.407 (4.369, 4.283, 4.571) | 0.259 (0.254, 0.272, 0.251) |
| Matched plain GLA (~FFN) (8288) | 4.187 (4.242, 4.068, 4.251) | 0.305 (0.301, 0.306, 0.306) | 4.453 (4.602, 4.311, 4.447) | 0.256 (0.262, 0.251, 0.254) |
| GLA + FFN (8284) | 4.201 (4.233, 4.219, 4.151) | 0.306 (0.308, 0.304, 0.306) | 4.417 (4.432, 4.386, 4.434) | 0.261 (0.260, 0.267, 0.257) |
| Matched plain GLA (~FFN+SWA) (8712) | 4.121 (4.105, 4.094, 4.163) | 0.297 (0.275, 0.299, 0.316) | 4.382 (4.410, 4.270, 4.464) | 0.254 (0.235, 0.258, 0.269) |
| GLA + FFN + SWA (8732) | 4.210 (4.209, 4.129, 4.291) | 0.291 (0.301, 0.297, 0.274) | 4.447 (4.448, 4.409, 4.483) | 0.248 (0.253, 0.250, 0.242) |

### Large 1 MB slices, seed 1

TinyStories:

| Model (params) | 32 bpb | 32 acc | 256 bpb | 256 acc |
|---|---:|---:|---:|---:|
| GLA baseline (12960) | 2.646 | 0.468 | 2.685 | 0.454 |
| Matched plain GLA (~SWA) (14136) | 2.608 | 0.461 | 2.639 | 0.461 |
| GLA + SWA (14144) | 2.623 | 0.460 | 2.614 | 0.458 |
| Matched plain GLA (~FFN) (14576) | 2.603 | 0.463 | 2.646 | 0.465 |
| GLA + FFN (14576) | 2.631 | 0.462 | 2.667 | 0.456 |
| Matched plain GLA (~FFN+SWA) (15756) | 2.585 | 0.478 | 2.600 | 0.471 |
| GLA + FFN + SWA (15760) | 2.589 | 0.488 | 2.609 | 0.467 |

enwik8:

| Model (params) | 32 bpb | 32 acc | 256 bpb | 256 acc |
|---|---:|---:|---:|---:|
| GLA baseline (12960) | 3.466 | 0.323 | 3.562 | 0.302 |
| Matched plain GLA (~SWA) (14136) | 3.441 | 0.328 | 3.505 | 0.318 |
| GLA + SWA (14144) | 3.440 | 0.326 | 3.525 | 0.306 |
| Matched plain GLA (~FFN) (14576) | 3.438 | 0.340 | 3.527 | 0.311 |
| GLA + FFN (14576) | 3.497 | 0.314 | 3.587 | 0.305 |
| Matched plain GLA (~FFN+SWA) (15756) | 3.404 | 0.322 | 3.506 | 0.311 |
| GLA + FFN + SWA (15760) | 3.462 | 0.306 | 3.582 | 0.297 |

### What the ablation shows

- FFN is roughly neutral at the small setting: TinyStories 3.091 vs 3.064 bpb (32 chunks) and 2.979 vs 2.979 (256 chunks), enwik8 4.201 vs 4.228 (32) and 4.417 vs 4.418 (256), for 12.5% more parameters. The matched plain-GLA control at 8,288 params beats FFN on three of the four small mean comparisons. At 1 MB the exact-parameter control at 14,576 params beats FFN on TinyStories and enwik8 (2.603/2.646 vs 2.631/2.667, 3.438/3.527 vs 3.497/3.587). No gain from the FFN is claimed.
- SWA alone is mixed on the small slices (32 chunks: TinyStories 3.091 vs 3.064, enwik8 4.223 vs 4.228; 256 chunks: 2.963 vs 2.979, 4.407 vs 4.418), and the 7,812-param control is close or better on three of those four means. At 1 MB SWA reaches 2.623/2.614 on TinyStories and 3.440/3.525 on enwik8 against the 3.466/3.562 baseline, but the matched 14,136-param control is close on TinyStories (2.608/2.639) and better on enwik8 at 256 chunks (3.505). The differences are small and single-seed.
- FFN + SWA at the small setting is mixed across samples and corpora: TinyStories 3.078 vs 3.064 (32) and 2.937 vs 2.979 (256), enwik8 4.210 vs 4.228 (32) and 4.447 vs 4.418 (256). The 8,712-param control beats it on both enwik8 means and on TinyStories at 32 chunks. At 1 MB the 15,756-param control is at 2.585/2.600 on TinyStories and 3.404/3.506 on enwik8 vs 2.589/2.609 and 3.462/3.582 for the combined variant. The gains over the baseline largely track the larger widths; they are not resolved architectural gains.
- Caveats carry over from the original tables: 32-chunk validation is a 1,024/1,536-byte sample and noisy; differences under about 0.1 bpb are not resolved, seed spread on enwik8 reaches 0.13 bpb at the small setting, and the 1 MB rows are one seed. The long-passage table above remains base GLA only; FFN/SWA were not rerun there.

## What this shows

- The Jolt GLA block trains on real bytes and beats the bigram and matched Transformer at both 200 KB and 1 MB settings.
- Selective state decay, RMSNorm, the causal convolution and SiLU gate closed the TinyStories gap to Mamba-lite. On enwik8 and at the larger setting Mamba-lite still leads, by 0.06-0.18 bpb depending on scale.
- Streaming 1,024-token passages works without chunk resets and scores in the same range as chunked evaluation. All of this is still single-seed at the larger size and far from a full-corpus training run.
- The Round 5 FFN and SWA branches show no consistent gain over matched-parameter plain GLA; the small differences are within the validation-sample noise and mixed across seeds and corpora.

## Reproduce

```sh
bench/scripts/fetch-lm-data.sh
bench/scripts/run-lm-bench.sh small    # Jolt GLA/bigram + torch baselines, seeds 1-3, val-seqs 256
bench/scripts/run-lm-bench.sh large    # 1 MB presets, seeds 1-3, val-seqs 256
bench/scripts/run-lm-bench.sh long     # same-passage GLA vs bigram long-passage run
# or a quick Jolt-only run:
jolt -A:bench -m holon.bench.lm
# Round 5 FFN/SWA ablation with matched-parameter controls and 32/256 chunks:
jolt -A:bench bench/scripts/gla-ablation.clj
# Gradient mutation probe for the FFN/SWA kernels:
jolt -A:bench bench/scripts/gla-mutants.clj
```
