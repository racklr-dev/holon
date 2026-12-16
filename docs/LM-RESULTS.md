# Small real-text byte LM runs (first comparison)

Status: first real-text benchmark slice, 16 December 2026. Tiny scale, single seed; a wiring/shape check, not a scaling claim.

## Setup

- Corpora: 200 KB slices from TinyStories (V2 GPT-4 valid, first 200,000 bytes) and enwik8 (first 200,000 bytes).
- Split: first 120,000 bytes for random training sequences of length 32; validation is 32 fixed non-overlapping 32-byte chunks starting at `len - 10,000`.
- Metric: mean next-byte cross-entropy in bits per byte (`nats / ln 2`) over the validation chunks.
- GLA (`holon.memory.gla` in Jolt): byte vocab 256, `d-in 16`, `d-k 12`, `d-v 8` = 7,116 parameters, one layer with diagonal gates and tied-free readout, hand-written forward/backward + Adam, lr 0.01, 2,000 steps, batch size 1, seed 1.
- Baselines (external benchmark oracle, `bench/baselines_torch.py`, PyTorch 2.15 via `uv`; not part of the Jolt runtime): matched-parameter causal Transformer (6,800 params, 1 layer, d_model 16, 2 heads) and Mamba-lite (6,880 params, d_model 16, d_inner 32, d_state 8, depthwise causal conv + selective scan + gate), same steps/lr/seed/budget. Online Laplace-smoothed bigram in Jolt on the same split (trained on all training transitions).

## Results (2,000 steps)

| Model (params) | TinyStories bpb | TinyStories acc | enwik8 bpb | enwik8 acc |
|---|---:|---:|---:|---:|
| Bigram (Laplace) | 3.584 | 0.275 | 4.471 | 0.207 |
| Tiny Transformer (6,800) | 3.461 | 0.300 | 4.356 | 0.207 |
| GLA (7,116) | **3.391** | 0.311 | **4.331** | 0.251 |
| Mamba-lite (6,880) | **3.024** | 0.404 | **4.047** | 0.299 |

The GLA model at 800 steps was 3.462 bpb on TinyStories and 4.525 on enwik8; bigram, Transformer and Mamba-lite at 800 steps were 3.584/3.704/3.274 and 4.471/4.599/4.324 respectively.

## What this says

- The Jolt GLA block trains end-to-end on real bytes and, at this tiny budget, matches or slightly beats a matched causal Transformer and a bigram on both slices.
- Mamba-lite is clearly ahead at the same parameter count. Its extra ingredients are gating, causal convolution and selective state transitions; that is the next thing to add/ablate in `holon.memory.gla`.
- Differences are small and single-seed at this scale. Longer runs, multiple seeds, larger models, and the full sequences (not 200 KB) are needed before reading anything into the ordering.

## Reproduce

```sh
scripts/fetch-lm-data.sh
jolt -A:test -m holon.bench.lm        # 800 steps by default; see run-gla for options
# 2000-step numbers were produced with holon.bench.lm/run-gla opts :steps 2000
for f in data/tinystories_valid_200k.txt data/enwik8_200k.txt; do
  uv run --python 3.12 --with torch python bench/baselines_torch.py "$f" 2000 0.01
done
```
