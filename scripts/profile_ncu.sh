#!/usr/bin/env bash
set -euo pipefail

OUT="${OUT:-packed_attention_ncu}"
KERNEL_REGEX="${KERNEL_REGEX:-regex:.*packed_attention_kernel.*fwd.*}"

ncu \
  --kernel-name "${KERNEL_REGEX}" \
  --launch-skip 100 \
  --launch-count 1 \
  --set detailed \
  --force-overwrite \
  -o "${OUT}" \
  .venv/bin/python bench.py \
    --scenario one_level \
    --batch-size 16 \
    --prefix-blocks 64 \
    --suffix-tokens 512 \
    --iterations 110 \
    --warmup 100 \
    --backends packed
