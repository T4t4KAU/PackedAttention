from __future__ import annotations

import os
from pathlib import Path

import torch

from .types import Workload


class FlashAttentionUnavailable(RuntimeError):
    pass


def _default_library_path() -> Path:
    return (
        Path(__file__).resolve().parents[1]
        / "build"
        / "vllm-flash-attn"
        / "_vllm_fa2_C.abi3.so"
    )


class FlashAttentionRunner:
    """vLLM FA2 baseline over the same paged KV tensors as PAT."""

    def __init__(self, workload: Workload) -> None:
        library_path = Path(os.environ.get("VLLM_FA2_LIBRARY", _default_library_path()))
        if not library_path.is_file():
            raise FlashAttentionUnavailable(
                f"vLLM FA2 library not found at {library_path}. "
                "Build it with scripts/build_flash_attention.sh."
            )

        try:
            torch.ops.load_library(str(library_path))
        except OSError as exc:
            raise FlashAttentionUnavailable(
                f"Could not load vLLM FA2 library: {library_path}"
            ) from exc

        self.op = torch.ops._vllm_fa2_C.varlen_fwd
        self.workload = workload
        self.q = workload.q[:, 0]
        self.out_4d = torch.empty_like(workload.q)
        self.out = self.out_4d[:, 0]
        self.cu_seqlens_q = torch.arange(
            workload.config.batch_size + 1,
            dtype=torch.int32,
            device=workload.q.device,
        )
        self.dummy_cu_seqlens_k = torch.empty_like(self.cu_seqlens_q)
        self.max_seqlen_k = int(workload.seq_lens.max().item())

    @torch.no_grad()
    def __call__(self) -> torch.Tensor:
        self.op(
            self.q,
            self.workload.k_cache,
            self.workload.v_cache,
            self.out,
            self.cu_seqlens_q,
            self.dummy_cu_seqlens_k,
            self.workload.seq_lens,
            None,
            self.workload.block_table,
            None,
            1,
            self.max_seqlen_k,
            0.0,
            self.workload.softmax_scale,
            False,
            True,
            -1,
            -1,
            0.0,
            False,
            0,
            None,
        )
        return self.out_4d
