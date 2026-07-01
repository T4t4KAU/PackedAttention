from __future__ import annotations

import argparse
import json

import torch

from patbench.benchmark import run_benchmark_case
from patbench.types import WorkloadConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scenario",
        choices=[
            "no_share",
            "one_level",
            "two_level",
            "hierarchical",
            "long_tail",
        ],
        default="one_level",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cohort-size", type=int)
    parser.add_argument("--branching-levels", type=int, choices=[1, 2, 4], default=1)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--prefix-blocks", type=int, default=32)
    parser.add_argument("--branch-blocks", type=int, default=16)
    parser.add_argument("--suffix-tokens", type=int, default=256)
    parser.add_argument("--long-suffix-tokens", type=int, default=4096)
    parser.add_argument("--long-tail-count", type=int, default=2)
    parser.add_argument("--q-heads", type=int, default=32)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, choices=[64, 128], default=128)
    parser.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-blocks-per-cta", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=["flash", "pat", "packed"],
        default=["flash", "pat", "packed"],
    )
    parser.add_argument("--check", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    config = WorkloadConfig(
        scenario=args.scenario,
        batch_size=args.batch_size,
        cohort_size=args.cohort_size,
        branching_levels=args.branching_levels,
        block_size=args.block_size,
        shared_prefix_blocks=args.prefix_blocks,
        branch_prefix_blocks=args.branch_blocks,
        suffix_tokens=args.suffix_tokens,
        long_suffix_tokens=args.long_suffix_tokens,
        long_tail_count=args.long_tail_count,
        num_query_heads=args.q_heads,
        num_kv_heads=args.kv_heads,
        head_dim=args.head_dim,
        dtype=dtype,
        seed=args.seed,
    )
    result = run_benchmark_case(
        config,
        backends=args.backends,
        warmup=args.warmup,
        iterations=args.iterations,
        max_blocks_per_cta=args.max_blocks_per_cta or None,
        check_reference=args.check,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
