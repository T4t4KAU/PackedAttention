from __future__ import annotations

import torch

from .types import Workload


@torch.no_grad()
def reference_attention(workload: Workload) -> torch.Tensor:
    """FP32 paged-KV reference for single-token decode."""
    cfg = workload.config
    hratio = cfg.num_query_heads // cfg.num_kv_heads
    outputs: list[torch.Tensor] = []

    for seq_id, seq_len_tensor in enumerate(workload.seq_lens):
        seq_len = int(seq_len_tensor.item())
        n_blocks = (seq_len + cfg.block_size - 1) // cfg.block_size
        block_ids = workload.block_table[seq_id, :n_blocks].long()

        k = workload.k_cache.index_select(0, block_ids).reshape(
            -1, cfg.num_kv_heads, cfg.head_dim
        )[:seq_len]
        v = workload.v_cache.index_select(0, block_ids).reshape(
            -1, cfg.num_kv_heads, cfg.head_dim
        )[:seq_len]

        k = k.repeat_interleave(hratio, dim=1).float()
        v = v.repeat_interleave(hratio, dim=1).float()
        q = workload.q[seq_id, 0].float()

        scores = torch.einsum("hd,khd->hk", q, k) * workload.softmax_scale
        probs = torch.softmax(scores, dim=-1)
        out = torch.einsum("hk,khd->hd", probs, v)
        outputs.append(out.to(workload.q.dtype))

    return torch.stack(outputs, dim=0).unsqueeze(1)


def error_report(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    diff = (actual.float() - expected.float()).abs()
    denom = expected.float().abs().clamp_min(1e-6)
    return {
        "max_abs": float(diff.max().item()),
        "mean_abs": float(diff.mean().item()),
        "max_rel": float((diff / denom).max().item()),
    }
