import pytest
import torch

from patbench.reference import reference_attention
from patbench.types import WorkloadConfig
from patbench.workload import generate_workload


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_reference_shape_and_finiteness():
    workload = generate_workload(
        WorkloadConfig(
            scenario="two_level",
            batch_size=4,
            shared_prefix_blocks=2,
            branch_prefix_blocks=1,
            suffix_tokens=17,
            num_query_heads=8,
            num_kv_heads=2,
            head_dim=64,
        )
    )
    out = reference_attention(workload)
    assert out.shape == workload.q.shape
    assert torch.isfinite(out).all()
