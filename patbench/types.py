from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch


Scenario = Literal[
    "no_share",
    "one_level",
    "two_level",
    "hierarchical",
    "long_tail",
]


@dataclass(frozen=True)
class WorkloadConfig:
    scenario: Scenario = "one_level"
    batch_size: int = 16
    cohort_size: int | None = None
    branching_levels: int = 1
    block_size: int = 16
    shared_prefix_blocks: int = 32
    branch_prefix_blocks: int = 16
    suffix_tokens: int = 256
    long_suffix_tokens: int = 4096
    long_tail_count: int = 2
    num_query_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    dtype: torch.dtype = torch.float16
    device: str = "cuda"
    seed: int = 1234


@dataclass(frozen=True)
class Segment:
    """A physical KV segment shared by seq_ids."""

    seq_ids: tuple[int, ...]
    block_ids: tuple[int, ...]
    kv_len: int
    name: str


@dataclass(frozen=True)
class PatCta:
    query_ids: tuple[int, ...]
    block_ids: tuple[int, ...]
    kv_len: int
    rank: int
    tile: tuple[int, int, int]


@dataclass
class PrepackedSchedule:
    query_tables: list[torch.Tensor]
    block_tables: list[torch.Tensor]
    num_seqs_per_ctas: list[torch.Tensor]
    cta_ranks: list[torch.Tensor]
    kv_lens: list[torch.Tensor]
    mnw: list[int]
    num_split_per_seq: torch.Tensor
    max_split_per_seq: int
    ctas: list[PatCta]


@dataclass
class Workload:
    config: WorkloadConfig
    q: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    segments: list[Segment]

    @property
    def softmax_scale(self) -> float:
        return self.config.head_dim**-0.5
