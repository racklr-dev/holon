# Small real-text byte LM runs

These runs are small: 200 KB slices, about 7k parameters, 2,000 steps and three seeds. They show that the training path works end to end and which way things move. They say nothing about scale.

## Setup

- Corpora: the first 200,000 bytes of TinyStories V2 GPT-4 valid and the first 200,000 bytes of enwik8. `scripts/fetch-lm-data.sh` fetches both.
- Split: the first 120,000 bytes are used for random training sequences of length 32. Validation uses 32 fixed non-overlapping 32-byte chunks starting at `len - 10,000`.
- Metric: mean next-byte cross-entropy in bits per byte (`nats / ln 2`) over the validation chunks.
- GLA (`holon.memory.gla` in Jolt): byte vocabulary 256, `d-in 12`, `d-k 12`, `d-v 12`, causal depthwise conv kernel 3 and SiLU output gate, 7,204 parameters. Forward and backward are hand-written and trained with Adam at lr 0.01 for 2,000 steps with batch size 1, seeds 1, 2 and 3.
- Baselines: `bench/baselines_torch.py` runs under PyTorch 2.15 via `uv` as an external benchmark oracle, outside the Jolt runtime. It trains a matched causal Transformer (6,800 parameters) and a Mamba-lite model (6,880 parameters, with depthwise causal conv, selective scan and SiLU gate) for the same steps, learning rate and budget, seeds 1, 2 and 3. The bigram baseline is online Laplace-smoothed and runs in Jolt on the same split.

## Results after 2,000 steps

Means of seeds 1, 2 and 3, with per-seed bits per byte in brackets.

| Model (params) | TinyStories bpb | TinyStories acc | enwik8 bpb | enwik8 acc |
|---|---:|---:|---:|---:|
| Bigram (Laplace) | 3.584 | 0.275 | 4.471 | 0.207 |
| Tiny Transformer (6,800) | 3.502 (3.480, 3.519, 3.507) | 0.277 | 4.517 (4.436, 4.643, 4.471) | 0.184 |
| GLA v2, Jolt (7,204) | 3.225 (3.256, 3.236, 3.184) | 0.352 | 4.218 (4.113, 4.156, 4.384) | 0.260 |
| Mamba-lite (6,880) | 3.074 (3.046, 3.100, 3.076) | 0.388 | 4.050 (4.096, 4.043, 4.011) | 0.304 |

At 4,000 steps, GLA v2 (seeds 1 and 2) reached 3.069 bpb on TinyStories (3.044, 3.094) and 4.101 on enwik8 (3.960, 4.243). The Transformer and Mamba-lite numbers were not rerun at 4,000 steps.

Changing the GLA shape from `d-in 16, d-k 12, d-v 8` (7,316 parameters, 2,000 steps) to `12/12/12` (7,204 parameters) left TinyStories nearly unchanged and helped enwik8 over seeds 1 and 2. Mamba-lite still leads both corpora after 2,000 steps by roughly 0.15-0.17 bpb. It also varies less across seeds on enwik8.

## What this shows

- The Jolt GLA block trains on real bytes and beats both the bigram and the matched causal Transformer on both slices at this budget.
- The causal convolution, SiLU output gate and larger value dimension moved GLA from about 0.4 bpb behind Mamba-lite to about 0.15 bpb behind at 2,000 steps. Mamba-lite's selective, input-dependent state transitions are the most obvious remaining difference to test.
- With three seeds and 200 KB slices, this is a check of the harness and a first direction, not a scaling result.

## Reproduce

```sh
scripts/fetch-lm-data.sh
jolt -A:test -m holon.bench.lm        # 800 steps by default; see run-gla for options
# 2,000-step three-seed GLA numbers use holon.bench.lm/run-gla with :steps 2000 and :seed 1, 2, 3
for f in data/tinystories_valid_200k.txt data/enwik8_200k.txt; do
  uv run --python 3.12 --with torch python bench/baselines_torch.py "$f" 2000 0.01 1,2,3
done
```
