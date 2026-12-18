#!/bin/sh
# Fetch the small real-text slices used by holon.bench.lm and bench/baselines_torch.py. Run from the repo root.
set -eu
mkdir -p data
curl -sL --max-time 120 -r 0-199999 \
  https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt \
  -o data/tinystories_valid_200k.txt
if [ ! -f data/enwik8.zip ]; then
  curl -sL --max-time 300 http://mattmahoney.net/dc/enwik8.zip -o data/enwik8.zip
fi
unzip -p data/enwik8.zip enwik8 | head -c 200000 > data/enwik8_200k.txt
curl -sL --max-time 120 -r 0-999999 \
  https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt \
  -o data/tinystories_valid_1m.txt
unzip -p data/enwik8.zip enwik8 | head -c 1000000 > data/enwik8_1m.txt
ls -l data/tinystories_valid_200k.txt data/enwik8_200k.txt data/tinystories_valid_1m.txt data/enwik8_1m.txt
