#!/usr/bin/env bash
set -euo pipefail

OUT="${OUT:-packed_attention_nsys}"
SCENARIO="${SCENARIO:-two_level}"

nsys profile \
  --trace=cuda,nvtx,osrt \
  --sample=none \
  --cpuctxsw=none \
  --force-overwrite=true \
  -o "${OUT}" \
  .venv/bin/python bench.py \
    --scenario "${SCENARIO}" \
    --batch-size 32 \
    --prefix-blocks 64 \
    --branch-blocks 32 \
    --suffix-tokens 512 \
    --iterations 200 \
    --warmup 100 \
    --backends packed
