from __future__ import annotations

from dataclasses import asdict
from typing import Iterable

import torch

from .flash_adapter import FlashAttentionRunner
from .pat_adapter import PatRunner
from .reference import error_report, reference_attention
from .timing import benchmark_cuda_interleaved
from .types import WorkloadConfig
from .workload import build_prepacked_schedule, generate_workload


def dtype_name(dtype: torch.dtype) -> str:
    if dtype == torch.float16:
        return "fp16"
    if dtype == torch.bfloat16:
        return "bf16"
    return str(dtype)


def run_benchmark_case(
    config: WorkloadConfig,
    *,
    backends: Iterable[str] = ("flash", "pat", "packed"),
    warmup: int = 100,
    iterations: int = 1000,
    max_blocks_per_cta: int | None = None,
    check_reference: bool = False,
) -> dict:
    selected = tuple(backends)
    workload = generate_workload(config)
    schedule = build_prepacked_schedule(
        workload,
        max_blocks_per_cta=max_blocks_per_cta,
    )

    config_dict = asdict(config)
    config_dict["dtype"] = dtype_name(config.dtype)
    logical_tokens = int(workload.seq_lens.sum().item())
    unique_valid_tokens = sum(segment.kv_len for segment in workload.segments)
    shared_logical_tokens = sum(
        len(segment.seq_ids) * segment.kv_len
        for segment in workload.segments
        if len(segment.seq_ids) > 1
    )
    shared_token_ratio = (
        shared_logical_tokens / logical_tokens if logical_tokens else 0.0
    )
    kv_storage_reduction_ratio = (
        1.0 - unique_valid_tokens / logical_tokens if logical_tokens else 0.0
    )

    result = {
        "config": config_dict,
        "workload": {
            "logical_tokens": logical_tokens,
            "unique_valid_tokens": unique_valid_tokens,
            "shared_logical_tokens": shared_logical_tokens,
            "shared_token_ratio": shared_token_ratio,
            "kv_storage_reduction_ratio": kv_storage_reduction_ratio,
            "physical_blocks": workload.k_cache.shape[0],
            "max_seq_len": int(workload.seq_lens.max().item()),
            "num_ctas": len(schedule.ctas),
            "num_tile_groups": len(schedule.query_tables),
            "max_split": schedule.max_split_per_seq,
        },
        "environment": {
            "device": torch.cuda.get_device_name(),
            "compute_capability": list(torch.cuda.get_device_capability()),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
        },
        "benchmarks": {},
        "errors": {},
    }

    runners = {}
    outputs = {}
    if "pat" in selected:
        runners["pat"] = PatRunner(workload, schedule, backend="pat")
    if "packed" in selected:
        runners["packed"] = PatRunner(workload, schedule, backend="packed")
    if "flash" in selected:
        runners["flash"] = FlashAttentionRunner(workload)

    for name, runner in runners.items():
        outputs[name] = runner()
    torch.cuda.synchronize()

    if "pat" in outputs:
        for name in ("packed", "flash"):
            if name in outputs:
                result["errors"][f"{name}_vs_pat"] = error_report(
                    outputs[name], outputs["pat"]
                )

    if check_reference:
        reference = reference_attention(workload)
        for name, output in outputs.items():
            result["errors"][f"{name}_vs_reference"] = error_report(output, reference)

    result["benchmarks"] = benchmark_cuda_interleaved(
        runners,
        warmup=warmup,
        iterations=iterations,
    )
    return result
