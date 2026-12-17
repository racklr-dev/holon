# Real-text byte LM runs

These runs are small: 200 KB slices with about 7k parameters (three seeds, 2,000 steps), a larger 1 MB run with about 12k parameters and matched baselines, and a long-passage evaluation that streams 1,024-byte passages through the model state. They show that the training path works end to end and which way things move. They are not a scaling study.

## Setup

- Corpora: the first 200,000 bytes of TinyStories V2 GPT-4 valid and the first 200,000 bytes of enwik8 for the matched small comparison; the first 1,000,000 bytes of each for the larger run. `scripts/fetch-lm-data.sh` fetches both slices.
- Small split: the first 120,000 bytes are used for random training sequences of length 32. Validation uses 32 fixed non-overlapping 32-byte chunks starting at `len - 10,000`.
- Large split: the first 800,000 bytes are used for random training sequences of length 48. Validation uses 32 fixed 48-byte chunks starting at `len - 100,000`.
- Metric: mean next-byte cross-entropy in bits per byte (`nats / ln 2`).
- GLA (`holon.memory.gla` in Jolt): byte vocabulary 256, causal depthwise conv kernel 3, SiLU output gate, output RMSNorm, and selective decay per key and value dimension. Forward and backward are hand-written and checked against finite differences; training uses Adam at lr 0.01 with batch size 1.
- Baselines: `bench/baselines_torch.py` runs under PyTorch 2.15 via `uv` as an external benchmark oracle, outside the Jolt runtime. It trains a matched causal Transformer and a Mamba-lite model (depthwise causal conv, selective scan, SiLU gate) for the same steps, learning rate and budget. The bigram baseline is online Laplace-smoothed and runs in Jolt on the same split.

## Small comparison, 2,000 steps, 200 KB slices

GLA: `d-in 12`, `d-k 12`, `d-v 12`, 7,372 parameters. Seeds 1, 2 and 3; means with per-seed bpb in brackets.

| Model (params) | TinyStories bpb | TinyStories acc | enwik8 bpb | enwik8 acc |
|---|---:|---:|---:|---:|
| Bigram (Laplace) | 3.584 | 0.275 | 4.471 | 0.207 |
| Tiny Transformer (6,800) | 3.502 (3.480, 3.519, 3.507) | 0.277 | 4.517 (4.436, 4.643, 4.471) | 0.184 |
| GLA, Jolt (7,372) | 3.064 (3.082, 3.049, 3.060) | 0.371 | 4.228 (4.274, 4.144, 4.267) | 0.280 |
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

Mamba-lite still leads by about 0.06-0.09 bpb at this setting. GLA beats the Transformer and the bigram on both corpora.

## Long-passage run

GLA with the same 12,960-parameter shape was trained on 128-byte sequences for 1,000 steps (seed 1, 1 MB slices) and scored on 16 whole 1,024-byte validation passages, carrying state across every token with no chunk resets (`gla/score-stream`):

| Model | TinyStories bpb | enwik8 bpb |
|---|---:|---:|
| GLA, 1,024-token passages | 2.628 | 3.469 |
| Bigram on the same passages | 3.285 | 3.763 |

## What this shows

- The Jolt GLA block trains on real bytes and beats the bigram and matched Transformer at both 200 KB and 1 MB settings.
- Selective state decay, RMSNorm, the causal convolution and SiLU gate closed the TinyStories gap to Mamba-lite. On enwik8 and at the larger setting Mamba-lite still leads, by 0.06-0.18 bpb depending on scale.
- Streaming 1,024-token passages works without chunk resets and scores in the same range as chunked evaluation. All of this is still single-seed at the larger size and far from a full-corpus training run.

## Reproduce

```sh
scripts/fetch-lm-data.sh
jolt -A:test -m holon.bench.lm        # 800 steps by default; see run-gla for options
# small 2,000-step GLA numbers: holon.bench.lm/run-gla with :steps 2000 and :seed 1, 2, 3
for f in data/tinystories_valid_200k.txt data/enwik8_200k.txt; do
  uv run --python 3.12 --with torch python bench/baselines_torch.py "$f" 2000 0.01 1,2,3 small
done
# larger 2,000-step comparison:
for f in data/tinystories_valid_1m.txt data/enwik8_1m.txt; do
  uv run --python 3.12 --with torch python bench/baselines_torch.py "$f" 2000 0.01 1 large
done
```
