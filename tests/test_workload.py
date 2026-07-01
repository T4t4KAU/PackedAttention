import pytest
import torch

from patbench.types import WorkloadConfig
from patbench.workload import build_prepacked_schedule, generate_workload


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "scenario",
    ["no_share", "one_level", "two_level", "hierarchical", "long_tail"],
)
def test_workload_and_schedule(scenario):
    cfg = WorkloadConfig(
        scenario=scenario,
        batch_size=8,
        branching_levels=4,
        shared_prefix_blocks=4,
        branch_prefix_blocks=2,
        suffix_tokens=31,
        long_suffix_tokens=257,
    )
    workload = generate_workload(cfg)
    schedule = build_prepacked_schedule(workload, max_blocks_per_cta=8)

    assert workload.q.shape == (8, 1, 32, 128)
    assert workload.block_table.dtype == torch.int32
    assert schedule.max_split_per_seq >= 1
    assert schedule.num_split_per_seq.shape == (8,)
    assert len(schedule.ctas) > 0

    for seq_id, expected in enumerate(schedule.num_split_per_seq.tolist()):
        ranks = sorted(cta.rank for cta in schedule.ctas if seq_id in cta.query_ids)
        assert ranks == list(range(expected))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cohorts_share_only_within_each_candidate_group():
    cfg = WorkloadConfig(
        scenario="one_level",
        batch_size=8,
        cohort_size=4,
        shared_prefix_blocks=2,
        suffix_tokens=16,
    )
    workload = generate_workload(cfg)

    assert torch.equal(workload.block_table[0, :2], workload.block_table[3, :2])
    assert torch.equal(workload.block_table[4, :2], workload.block_table[7, :2])
    assert not torch.equal(workload.block_table[0, :2], workload.block_table[4, :2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_four_level_hierarchy_adds_one_segment_per_path_level():
    cfg = WorkloadConfig(
        scenario="hierarchical",
        batch_size=8,
        cohort_size=8,
        branching_levels=4,
        shared_prefix_blocks=1,
        branch_prefix_blocks=1,
        suffix_tokens=16,
    )
    workload = generate_workload(cfg)
    schedule = build_prepacked_schedule(workload)

    assert workload.seq_lens.tolist() == [5 * cfg.block_size] * cfg.batch_size
    assert schedule.num_split_per_seq.tolist() == [5] * cfg.batch_size
    assert schedule.max_split_per_seq == 5
