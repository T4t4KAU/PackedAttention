import pytest
import torch

from patbench.types import WorkloadConfig
from patbench.workload import build_prepacked_schedule, generate_workload


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "scenario", ["no_share", "one_level", "two_level", "long_tail"]
)
def test_workload_and_schedule(scenario):
    cfg = WorkloadConfig(
        scenario=scenario,
        batch_size=8,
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
