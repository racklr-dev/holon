# Small real-text byte LM runs

These runs are small: 200 KB slices, about 7k parameters, 2,000 steps, two seeds. They check that the training path works end to end and give a rough direction. They do not say anything about scale.

## Setup

- Corpora: the first 200,000 bytes of TinyStories V2 GPT-4 valid and the first 200,000 bytes of enwik8. `scripts/fetch-lm-data.sh` fetches both.
- Split: the first 120,000 bytes are used for random training sequences of length 32. Validation uses 32 fixed non-overlapping 32-byte chunks starting at `len - 10,000`.
- Metric: mean next-byte cross-entropy in bits per byte (`nats / ln 2`) over the validation chunks.
- GLA (`holon.memory.gla` in Jolt): byte vocabulary 256, `d-in 16`, `d-k 12`, `d-v 8`, causal depthwise conv kernel 3 and SiLU output gate, 7,316 parameters. Forward and backward are hand-written and trained with Adam at lr 0.01 for 2,000 steps with batch size 1, seeds 1 and 2.
- Baselines: `bench/baselines_torch.py` runs under PyTorch 2.15 via `uv` as an external benchmark oracle, outside the Jolt runtime. It trains a matched causal Transformer (6,800 parameters) and a Mamba-lite model (6,880 parameters, with depthwise causal conv, selective scan and SiLU gate) for the same steps, learning rate and budget, seeds 1 and 2. The bigram baseline is online Laplace-smoothed and runs in Jolt on the same split.

## Results after 2,000 steps

Means of seeds 1 and 2, with per-seed bits per byte in brackets.

| Model (params) | TinyStories bpb | TinyStories acc | enwik8 bpb | enwik8 acc |
|---|---:|---:|---:|---:|
| Bigram (Laplace) | 3.584 | 0.275 | 4.471 | 0.207 |
| Tiny Transformer (6,800) | 3.500 (3.480, 3.519) | 0.274 | 4.540 (4.436, 4.643) | 0.179 |
| GLA v2, Jolt (7,316) | 3.252 (3.252, 3.252) | 0.357 | 4.178 (4.382, 3.973) | 0.275 |
| Mamba-lite (6,880) | 3.073 (3.046, 3.100) | 0.389 | 4.070 (4.096, 4.043) | 0.300 |

At 4,000 steps, GLA v2 (seeds 1 and 2) reached 3.144 bpb on TinyStories (3.228, 3.060) and 4.245 on enwik8 (4.194, 4.297).

The earlier GLA v1, without the convolution and SiLU gate, scored 3.391 and 4.331 bpb in a single-seed 2,000-step run; Mamba-lite scored 3.024 and 4.047 in the same comparison. Adding the conv and gate moved GLA closer on TinyStories (about 0.18 bpb behind) and landed roughly where it was before on enwik8, while beating the Transformer on both slices. Mamba-lite still leads on both corpora and varies less across seeds on enwik8.

## What this shows

- The Jolt GLA block trains on real bytes and beats the bigram and matched causal Transformer on both slices at this budget.
- The causal convolution and SiLU output gate helped clearly on TinyStories. The remaining gap to Mamba-lite may come from its selective, input-dependent state transitions and its normalization and state parameterization. Those are the next things to ablate.
- With two seeds and 200 KB slices, this is a check of the harness and a first direction, not a scaling result.

## Reproduce

```sh
scripts/fetch-lm-data.sh
jolt -A:test -m holon.bench.lm        # 800 steps by default; see run-gla for options
# 2,000-step multi-seed GLA numbers use holon.bench.lm/run-gla with :steps 2000 :seed 1|2
for f in data/tinystories_valid_200k.txt data/enwik8_200k.txt; do
  uv run --python 3.12 --with torch python bench/baselines_torch.py "$f" 2000 0.01 1,2
done
```
