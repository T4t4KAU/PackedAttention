from __future__ import annotations

import argparse
import json

import torch

from patbench.flash_adapter import FlashAttentionRunner, FlashAttentionUnavailable
from patbench.pat_adapter import PatRunner
from patbench.reference import error_report, reference_attention
from patbench.timing import benchmark_cuda_interleaved
from patbench.types import WorkloadConfig
from patbench.workload import build_prepacked_schedule, generate_workload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--scenario",
        choices=["no_share", "one_level", "two_level", "long_tail"],
        default="one_level",
    )
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--prefix-blocks", type=int, default=32)
    p.add_argument("--branch-blocks", type=int, default=16)
    p.add_argument("--suffix-tokens", type=int, default=256)
    p.add_argument("--long-suffix-tokens", type=int, default=4096)
    p.add_argument("--long-tail-count", type=int, default=2)
    p.add_argument("--q-heads", type=int, default=32)
    p.add_argument("--kv-heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, choices=[64, 128], default=128)
    p.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--max-blocks-per-cta", type=int, default=0)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--iterations", type=int, default=1000)
    p.add_argument(
        "--backends",
        nargs="+",
        choices=["flash", "pat", "packed"],
        default=["flash", "pat", "packed"],
    )
    p.add_argument("--check", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    cfg = WorkloadConfig(
        scenario=args.scenario,
        batch_size=args.batch_size,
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
    workload = generate_workload(cfg)
    schedule = build_prepacked_schedule(
        workload,
        max_blocks_per_cta=args.max_blocks_per_cta or None,
    )

    result = {
        "config": {
            **vars(args),
            "dtype": args.dtype,
            "device": torch.cuda.get_device_name(),
            "compute_capability": torch.cuda.get_device_capability(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "num_ctas": len(schedule.ctas),
            "num_tile_groups": len(schedule.query_tables),
            "max_split": schedule.max_split_per_seq,
        },
        "benchmarks": {},
        "errors": {},
        "notes": [],
    }

    ref = reference_attention(workload) if args.check else None
    runners = {}

    for backend in ("pat", "packed"):
        if backend not in args.backends:
            continue
        try:
            pat = PatRunner(
                workload,
                schedule,
                backend=backend,
            )
            pat_out = pat()
            if ref is not None:
                result["errors"][f"{backend}_vs_reference"] = error_report(pat_out, ref)
            runners[backend] = pat
        except Exception as exc:
            result["notes"].append(f"{backend} unavailable: {exc}")

    if "flash" in args.backends:
        try:
            runner = FlashAttentionRunner(workload)
            out = runner()
            if ref is not None:
                result["errors"]["flash_vs_reference"] = error_report(out, ref)
            runners["flash"] = runner
            result["notes"].append(
                "All backends read the same paged K/V cache, block table, and "
                "sequence lengths with preallocated outputs."
            )
        except FlashAttentionUnavailable as exc:
            result["notes"].append(f"FlashAttention unavailable: {exc}")

    result["benchmarks"] = benchmark_cuda_interleaved(
        runners,
        warmup=args.warmup,
        iterations=args.iterations,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
