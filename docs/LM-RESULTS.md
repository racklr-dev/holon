# Small real-text byte LM runs

These runs are small: 200 KB slices, about 7k parameters, 2,000 steps and three seeds, plus one larger smoke run at 12.5k parameters on 1 MB slices. They show that the training path works end to end and which way things move. They say nothing about scale.

## Setup

- Corpora: the first 200,000 bytes of TinyStories V2 GPT-4 valid and the first 200,000 bytes of enwik8 for the matched comparison; the first 1,000,000 bytes of each for the larger run. `scripts/fetch-lm-data.sh` fetches both slices.
- Split: the first 120,000 bytes are used for random training sequences of length 32 (first 800,000 bytes with sequences of length 48 for the 1 MB run). Validation uses 32 fixed non-overlapping chunks starting at `len - 10,000`.
- Metric: mean next-byte cross-entropy in bits per byte (`nats / ln 2`) over the validation chunks.
- GLA (`holon.memory.gla` in Jolt): byte vocabulary 256, `d-in 12`, `d-k 12`, `d-v 12`, causal depthwise conv kernel 3, SiLU output gate and output RMSNorm = 7,216 parameters. Forward and backward are hand-written and trained with Adam at lr 0.01 for 2,000 steps with batch size 1, seeds 1, 2 and 3.
- Baselines: `bench/baselines_torch.py` runs under PyTorch 2.15 via `uv` as an external benchmark oracle, outside the Jolt runtime. It trains a matched causal Transformer (6,800 parameters) and a Mamba-lite model (6,880 parameters, with depthwise causal conv, selective scan and SiLU gate) for the same steps, learning rate and budget, seeds 1, 2 and 3. The bigram baseline is online Laplace-smoothed and runs in Jolt on the same split.

## Results after 2,000 steps, 200 KB slices

Means of seeds 1, 2 and 3, with per-seed bits per byte in brackets.

| Model (params) | TinyStories bpb | TinyStories acc | enwik8 bpb | enwik8 acc |
|---|---:|---:|---:|---:|
| Bigram (Laplace) | 3.584 | 0.275 | 4.471 | 0.207 |
| Tiny Transformer (6,800) | 3.502 (3.480, 3.519, 3.507) | 0.277 | 4.517 (4.436, 4.643, 4.471) | 0.184 |
| GLA v2, Jolt (7,216) | 3.119 (3.145, 3.110, 3.102) | 0.375 | 4.242 (4.312, 4.121, 4.294) | 0.271 |
| Mamba-lite (6,880) | 3.074 (3.046, 3.100, 3.076) | 0.388 | 4.050 (4.096, 4.043, 4.011) | 0.304 |

At 4,000 steps, GLA v2 (seeds 1 and 2) reached 3.040 bpb on TinyStories (3.074, 3.006) and 4.219 on enwik8 (4.198, 4.240). The Transformer and Mamba-lite numbers were not rerun at 4,000 steps.

Adding output RMSNorm and changing the shape from `d-in 16, d-k 12, d-v 8` to `12/12/12` brought TinyStories from 3.225 to 3.119 bpb over the same three seeds, leaving a gap of about 0.045 bpb to Mamba-lite. enwik8 moved slightly the other way (4.218 to 4.242) and still has the widest seed spread (4.121 to 4.312), so the remaining gap of about 0.19 bpb there is not explained by the shape or RMSNorm alone.

## Larger smoke run (1 MB slices, 12.5k parameters)

GLA with `d-in 24, d-k 16, d-v 16` (12,560 parameters), sequence length 48, 2,000 steps, seed 1:

| Model | TinyStories bpb | TinyStories acc | enwik8 bpb | enwik8 acc |
|---|---:|---:|---:|---:|
| Bigram (Laplace) | 3.186 | 0.353 | 3.723 | 0.252 |
| GLA v2, Jolt | 2.666 | 0.465 | 3.509 | 0.329 |

Matched Transformer and Mamba-lite baselines were not run at this larger setting yet.

## What this shows

- The Jolt GLA block trains on real bytes and beats both the bigram and the matched causal Transformer on both slices at the 200 KB budget. On TinyStories it is now within 0.05 bpb of Mamba-lite at the same step count.
- The convolution, SiLU gate, RMSNorm and larger value dimension helped. On enwik8 the seed spread and the remaining gap to Mamba-lite point at its selective, input-dependent state transitions as the next difference to test.
- On the 1 MB slice and 12.5k parameters the model still beats the bigram on both corpora. That is a scale smoke test, not a matched comparison yet.

## Reproduce

```sh
scripts/fetch-lm-data.sh
jolt -A:test -m holon.bench.lm        # 800 steps by default; see run-gla for options
# 2,000-step three-seed GLA numbers use holon.bench.lm/run-gla with :steps 2000 and :seed 1, 2, 3
for f in data/tinystories_valid_200k.txt data/enwik8_200k.txt; do
  uv run --python 3.12 --with torch python bench/baselines_torch.py "$f" 2000 0.01 1,2,3
done
```
