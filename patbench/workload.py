from __future__ import annotations

from collections import defaultdict

import torch

from .types import PatCta, PrepackedSchedule, Segment, Workload, WorkloadConfig


class _BlockAllocator:
    def __init__(self) -> None:
        self.next_id = 0

    def alloc(self, n: int) -> tuple[int, ...]:
        if n < 0:
            raise ValueError("Block count must be non-negative")
        result = tuple(range(self.next_id, self.next_id + n))
        self.next_id += n
        return result


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _validate_config(cfg: WorkloadConfig) -> None:
    if cfg.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if cfg.block_size <= 0:
        raise ValueError("block_size must be positive")
    if cfg.num_query_heads % cfg.num_kv_heads != 0:
        raise ValueError("num_query_heads must be divisible by num_kv_heads")
    if cfg.cohort_size is not None:
        if cfg.cohort_size <= 0 or cfg.cohort_size > cfg.batch_size:
            raise ValueError("cohort_size must be in [1, batch_size]")
        if cfg.batch_size % cfg.cohort_size != 0:
            raise ValueError("batch_size must be divisible by cohort_size")
    if cfg.branching_levels not in (1, 2, 4):
        raise ValueError("branching_levels must be 1, 2, or 4")
    if cfg.head_dim not in (64, 128):
        raise ValueError("Current PAT path expects head_dim 64 or 128")
    if cfg.scenario not in (
        "no_share",
        "one_level",
        "two_level",
        "hierarchical",
        "long_tail",
    ):
        raise ValueError(f"Unsupported scenario: {cfg.scenario}")


def generate_workload(cfg: WorkloadConfig) -> Workload:
    """Create Q, paged K/V cache, block table, lengths, and known prefix segments.

    Physical block IDs are shared when sequences share a prefix. Padding entries
    in block_table are zero but are never read beyond seq_lens.
    """
    _validate_config(cfg)
    torch.manual_seed(cfg.seed)

    alloc = _BlockAllocator()
    block_rows: list[list[int]] = [[] for _ in range(cfg.batch_size)]
    seq_lens = [0 for _ in range(cfg.batch_size)]
    segments: list[Segment] = []

    all_seqs = tuple(range(cfg.batch_size))
    cohort_size = cfg.cohort_size or cfg.batch_size
    cohorts = tuple(
        all_seqs[start : start + cohort_size]
        for start in range(0, cfg.batch_size, cohort_size)
    )

    if cfg.scenario != "no_share" and cfg.shared_prefix_blocks > 0:
        for cohort_id, seq_ids in enumerate(cohorts):
            root_blocks = alloc.alloc(cfg.shared_prefix_blocks)
            root_len = cfg.shared_prefix_blocks * cfg.block_size
            segments.append(
                Segment(seq_ids, root_blocks, root_len, f"root_{cohort_id}")
            )
            for seq_id in seq_ids:
                block_rows[seq_id].extend(root_blocks)
                seq_lens[seq_id] += root_len

    hierarchy_depth = 1
    if cfg.scenario == "two_level":
        hierarchy_depth = 2
    elif cfg.scenario == "hierarchical":
        hierarchy_depth = cfg.branching_levels

    for level in range(1, hierarchy_depth):
        groups_per_cohort = 2**level
        for cohort_id, cohort in enumerate(cohorts):
            for group_id in range(groups_per_cohort):
                start = len(cohort) * group_id // groups_per_cohort
                end = len(cohort) * (group_id + 1) // groups_per_cohort
                seq_ids = cohort[start:end]
                if not seq_ids:
                    continue
                blocks = alloc.alloc(cfg.branch_prefix_blocks)
                seg_len = cfg.branch_prefix_blocks * cfg.block_size
                segments.append(
                    Segment(
                        seq_ids,
                        blocks,
                        seg_len,
                        f"branch_l{level}_c{cohort_id}_g{group_id}",
                    )
                )
                for seq_id in seq_ids:
                    block_rows[seq_id].extend(blocks)
                    seq_lens[seq_id] += seg_len

    for seq_id in all_seqs:
        if cfg.scenario == "long_tail" and seq_id < cfg.long_tail_count:
            suffix_len = cfg.long_suffix_tokens
        else:
            suffix_len = cfg.suffix_tokens

        n_blocks = _ceil_div(suffix_len, cfg.block_size)
        blocks = alloc.alloc(n_blocks)
        segments.append(Segment((seq_id,), blocks, suffix_len, f"suffix_{seq_id}"))
        block_rows[seq_id].extend(blocks)
        seq_lens[seq_id] += suffix_len

    max_blocks = max(len(row) for row in block_rows)
    block_table = torch.zeros(
        (cfg.batch_size, max_blocks),
        dtype=torch.int32,
        device=cfg.device,
    )
    for i, row in enumerate(block_rows):
        block_table[i, : len(row)] = torch.tensor(
            row, dtype=torch.int32, device=cfg.device
        )

    num_physical_blocks = max(alloc.next_id, 1)
    q = torch.randn(
        cfg.batch_size,
        1,
        cfg.num_query_heads,
        cfg.head_dim,
        dtype=cfg.dtype,
        device=cfg.device,
    )
    k_cache = torch.randn(
        num_physical_blocks,
        cfg.block_size,
        cfg.num_kv_heads,
        cfg.head_dim,
        dtype=cfg.dtype,
        device=cfg.device,
    )
    v_cache = torch.randn_like(k_cache)
    seq_lens_tensor = torch.tensor(seq_lens, dtype=torch.int32, device=cfg.device)

    return Workload(
        config=cfg,
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        block_table=block_table,
        seq_lens=seq_lens_tensor,
        segments=segments,
    )


def _select_tile(num_seqs: int, hratio: int, kv_len: int) -> tuple[int, int, int]:
    effective_q = num_seqs * hratio
    if effective_q <= 16:
        m, warps = 16, 1
    elif effective_q <= 32:
        m, warps = 32, 2
    else:
        m, warps = 64, 4

    if kv_len < 32:
        n = 16
    elif kv_len < 64:
        n = 32
    elif kv_len < 128:
        n = 64
    else:
        n = 128

    if m == 64:
        n = max(n, 32)
    return m, n, warps


def _split_segment(
    segment: Segment,
    block_size: int,
    max_blocks_per_cta: int | None,
) -> list[Segment]:
    if not max_blocks_per_cta or len(segment.block_ids) <= max_blocks_per_cta:
        return [segment]

    parts: list[Segment] = []
    consumed_tokens = 0
    blocks = segment.block_ids
    for start in range(0, len(blocks), max_blocks_per_cta):
        ids = blocks[start : start + max_blocks_per_cta]
        remaining = segment.kv_len - consumed_tokens
        part_len = min(len(ids) * block_size, remaining)
        parts.append(
            Segment(
                segment.seq_ids,
                ids,
                part_len,
                f"{segment.name}_part{len(parts)}",
            )
        )
        consumed_tokens += part_len
    return parts


def build_prepacked_schedule(
    workload: Workload,
    *,
    max_blocks_per_cta: int | None = None,
) -> PrepackedSchedule:
    """Build deterministic prepacked CTA metadata for standalone profiling.

    This is intentionally simpler than the production radix-tree cost model.
    It uses the known segments emitted by generate_workload and is intended for
    repeatable operator profiling.
    """
    cfg = workload.config
    hratio = cfg.num_query_heads // cfg.num_kv_heads
    max_queries_per_cta = max(1, 64 // hratio)

    rank_per_seq = [0] * cfg.batch_size
    ctas: list[PatCta] = []

    for segment in workload.segments:
        for part in _split_segment(segment, cfg.block_size, max_blocks_per_cta):
            seq_ids = part.seq_ids
            for offset in range(0, len(seq_ids), max_queries_per_cta):
                chunk = seq_ids[offset : offset + max_queries_per_cta]
                ranks = {rank_per_seq[seq_id] for seq_id in chunk}
                if len(ranks) != 1:
                    raise RuntimeError(
                        "All queries in a shared CTA must have the same rank; "
                        "change segment ordering or split the CTA."
                    )
                rank = ranks.pop()
                tile = _select_tile(len(chunk), hratio, part.kv_len)
                ctas.append(
                    PatCta(
                        query_ids=tuple(chunk),
                        block_ids=part.block_ids,
                        kv_len=part.kv_len,
                        rank=rank,
                        tile=tile,
                    )
                )
                for seq_id in chunk:
                    rank_per_seq[seq_id] += 1

    groups: dict[tuple[int, int, int], list[PatCta]] = defaultdict(list)
    for cta in ctas:
        groups[cta.tile].append(cta)

    query_tables: list[torch.Tensor] = []
    block_tables: list[torch.Tensor] = []
    num_seqs_per_ctas: list[torch.Tensor] = []
    cta_ranks: list[torch.Tensor] = []
    kv_lens: list[torch.Tensor] = []
    mnw: list[int] = []

    for tile in sorted(groups):
        group = groups[tile]
        max_queries = max(len(cta.query_ids) for cta in group)
        max_blocks = max(len(cta.block_ids) for cta in group)

        q_table = torch.zeros(
            (len(group), max_queries), dtype=torch.int32, device=cfg.device
        )
        b_table = torch.zeros(
            (len(group), max_blocks), dtype=torch.int32, device=cfg.device
        )
        nseq = torch.empty(len(group), dtype=torch.int32, device=cfg.device)
        ranks = torch.empty(len(group), dtype=torch.int32, device=cfg.device)
        lens = torch.empty(len(group), dtype=torch.int32, device=cfg.device)

        for i, cta in enumerate(group):
            q_table[i, : len(cta.query_ids)] = torch.tensor(
                cta.query_ids, dtype=torch.int32, device=cfg.device
            )
            b_table[i, : len(cta.block_ids)] = torch.tensor(
                cta.block_ids, dtype=torch.int32, device=cfg.device
            )
            nseq[i] = len(cta.query_ids)
            ranks[i] = cta.rank
            lens[i] = cta.kv_len

        query_tables.append(q_table)
        block_tables.append(b_table)
        num_seqs_per_ctas.append(nseq)
        cta_ranks.append(ranks)
        kv_lens.append(lens)
        mnw.extend(tile)

    num_split_per_seq = torch.tensor(rank_per_seq, dtype=torch.int32, device=cfg.device)
    max_split = max(rank_per_seq)

    return PrepackedSchedule(
        query_tables=query_tables,
        block_tables=block_tables,
        num_seqs_per_ctas=num_seqs_per_ctas,
        cta_ranks=cta_ranks,
        kv_lens=kv_lens,
        mnw=mnw,
        num_split_per_seq=num_split_per_seq,
        max_split_per_seq=max_split,
        ctas=ctas,
    )
