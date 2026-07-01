from __future__ import annotations

from collections.abc import Callable

import torch


def _summarize(samples: list[float]) -> dict[str, float]:
    values = torch.tensor(samples, dtype=torch.float64)
    return {
        "mean_us": float(values.mean().item()),
        "p50_us": float(torch.quantile(values, 0.50).item()),
        "p90_us": float(torch.quantile(values, 0.90).item()),
        "p99_us": float(torch.quantile(values, 0.99).item()),
        "min_us": float(values.min().item()),
    }


@torch.no_grad()
def benchmark_cuda_interleaved(
    runners: dict[str, Callable[[], torch.Tensor]],
    *,
    warmup: int = 100,
    iterations: int = 1000,
) -> dict[str, dict[str, float]]:
    if not runners:
        return {}

    for _ in range(warmup):
        for fn in runners.values():
            fn()
    torch.cuda.synchronize()

    names = list(runners)
    starts = {
        name: [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
        for name in names
    }
    ends = {
        name: [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
        for name in names
    }

    for iteration in range(iterations):
        offset = iteration % len(names)
        for name in names[offset:] + names[:offset]:
            starts[name][iteration].record()
            runners[name]()
            ends[name][iteration].record()
    torch.cuda.synchronize()

    return {
        name: _summarize(
            [
                start.elapsed_time(end) * 1000.0
                for start, end in zip(starts[name], ends[name])
            ]
        )
        for name in names
    }
