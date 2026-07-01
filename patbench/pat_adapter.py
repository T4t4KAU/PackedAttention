from __future__ import annotations

from dataclasses import dataclass
import importlib
from typing import Literal

import torch

from .types import PrepackedSchedule, Workload


Backend = Literal["pat", "packed"]


def _load_op(backend: Backend):
    module_name = (
        "_pat_attention_cuda" if backend == "pat" else "_packed_attention_cuda"
    )
    try:
        extension = importlib.import_module(module_name)
    except ImportError as exc:
        raise RuntimeError(
            f"The {module_name} extension is not built. Run "
            "`uv pip install -e . --no-build-isolation` first."
        ) from exc
    return getattr(extension, f"{backend}_attention")


@dataclass
class PatWorkspace:
    out: torch.Tensor
    softmax_lse: torch.Tensor
    split_out: torch.Tensor
    split_lse: torch.Tensor


class PatRunner:
    def __init__(
        self,
        workload: Workload,
        schedule: PrepackedSchedule,
        *,
        backend: Backend = "pat",
    ) -> None:
        self.backend = backend
        self.op = _load_op(backend)
        self.workload = workload
        self.schedule = schedule

        cfg = workload.config
        self.workspace = PatWorkspace(
            out=torch.empty_like(workload.q),
            softmax_lse=torch.empty(
                cfg.batch_size,
                cfg.num_query_heads,
                1,
                dtype=torch.float32,
                device=cfg.device,
            ),
            split_out=torch.empty(
                cfg.batch_size,
                cfg.num_query_heads,
                schedule.max_split_per_seq,
                cfg.head_dim,
                dtype=torch.float32,
                device=cfg.device,
            ),
            split_lse=torch.empty(
                cfg.batch_size,
                cfg.num_query_heads,
                schedule.max_split_per_seq,
                dtype=torch.float32,
                device=cfg.device,
            ),
        )

    @torch.no_grad()
    def __call__(self) -> torch.Tensor:
        w = self.workspace
        s = self.schedule
        x = self.workload

        self.op(
            w.out,
            w.softmax_lse,
            w.split_out,
            w.split_lse,
            x.q,
            x.k_cache,
            x.v_cache,
            s.num_split_per_seq,
            s.query_tables,
            s.block_tables,
            s.num_seqs_per_ctas,
            s.cta_ranks,
            s.kv_lens,
            s.mnw,
            s.max_split_per_seq,
            x.softmax_scale,
        )
        return w.out
