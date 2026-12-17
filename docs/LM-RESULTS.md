# Small real-text byte LM runs (multi-seed update)

Status: 16 December 2026. Tiny scale (200 KB slices, ~7k parameters, 2,000 steps, 2 seeds); a wiring and direction check, not a scaling claim.

## Setup

- Corpora: 200 KB slices from TinyStories (V2 GPT-4 valid, first 200,000 bytes) and enwik8 (first 200,000 bytes); `scripts/fetch-lm-data.sh` fetches both.
- Split: first 120,000 bytes for random training sequences of length 32; validation is 32 fixed non-overlapping 32-byte chunks starting at `len - 10,000`.
- Metric: mean next-byte cross-entropy in bits per byte (`nats / ln 2`) over the validation chunks.
- GLA (`holon.memory.gla` in Jolt): byte vocab 256, `d-in 16`, `d-k 12`, `d-v 8`, causal depthwise conv kernel 3, SiLU output gate = 7,316 parameters; hand-written forward/backward + Adam, lr 0.01, 2,000 steps, batch size 1, seeds 1 and 2.
- Baselines (external benchmark oracle, `bench/baselines_torch.py`, PyTorch 2.15 via `uv`, not part of the Jolt runtime): matched-parameter causal Transformer (6,800 params) and Mamba-lite (6,880 params: depthwise causal conv + selective scan + SiLU gate), same steps/lr/budget, seeds 1 and 2. Online Laplace-smoothed bigram in Jolt on the same split.

## Results after 2,000 steps (mean of seeds 1 and 2, per-seed bpb in brackets)

| Model (params) | TinyStories bpb | TinyStories acc | enwik8 bpb | enwik8 acc |
|---|---:|---:|---:|---:|
| Bigram (Laplace) | 3.584 | 0.275 | 4.471 | 0.207 |
| Tiny Transformer (6,800) | 3.500 (3.480, 3.519) | 0.274 | 4.540 (4.436, 4.643) | 0.179 |
| GLA v2, Jolt (7,316) | **3.252** (3.252, 3.252) | 0.357 | **4.178** (4.382, 3.973) | 0.275 |
| Mamba-lite (6,880) | **3.073** (3.046, 3.100) | 0.389 | **4.070** (4.096, 4.043) | 0.300 |

GLA v2 at 4,000 steps (seeds 1, 2) reached 3.144 bpb on TinyStories (3.228, 3.060) and 4.245 on enwik8 (4.194, 4.297). The earlier GLA v1 without conv/SiLU gate at 2,000 steps single-seed was 3.391 / 4.331 bpb vs Mamba-lite 3.024 / 4.047; the conv + gate change moved GLA closer on TinyStories (gap ~0.18 bpb) and roughly brought it level with its earlier enwik8 run while beating the Transformer on both slices. Mamba-lite still leads on both corpora and has lower seed variance on enwik8.

## What this says

- The Jolt GLA block trains end-to-end on real bytes and beats a bigram and the matched causal Transformer on both slices at this budget.
- Adding the causal convolution and SiLU output gate helped TinyStories clearly; the remaining gap to Mamba-lite is plausibly its selective, input-dependent state transitions and lower-variance normalization/state parameterization, which are the next ablations.
- These numbers are tiny, two-seed, 200 KB slices. They establish the benchmark harness and direction, not a scaling result.

## Reproduce

```sh
scripts/fetch-lm-data.sh
jolt -A:test -m holon.bench.lm        # 800 steps by default; see run-gla for options
# 2,000-step multi-seed GLA numbers use holon.bench.lm/run-gla with :steps 2000 :seed 1|2
for f in data/tinystories_valid_200k.txt data/enwik8_200k.txt; do
  uv run --python 3.12 --with torch python bench/baselines_torch.py "$f" 2000 0.01 1,2
done
```
