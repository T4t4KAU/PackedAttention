import pytest
import torch

from patbench.flash_adapter import FlashAttentionRunner
from patbench.pat_adapter import PatRunner
from patbench.reference import reference_attention
from patbench.types import WorkloadConfig
from patbench.workload import build_prepacked_schedule, generate_workload


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _input_snapshots(workload):
    return {
        "q": workload.q.clone(),
        "k_cache": workload.k_cache.clone(),
        "v_cache": workload.v_cache.clone(),
        "block_table": workload.block_table.clone(),
        "seq_lens": workload.seq_lens.clone(),
    }


def _assert_inputs_unchanged(workload, snapshots):
    for name, expected in snapshots.items():
        torch.testing.assert_close(getattr(workload, name), expected)


@pytest.fixture(scope="module")
def attention_case():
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
    schedule = build_prepacked_schedule(workload)
    return workload, schedule, reference_attention(workload)


def test_flash_attention(attention_case):
    workload, _, expected = attention_case
    snapshots = _input_snapshots(workload)
    runner = FlashAttentionRunner(workload)
    assert (
        runner.q.untyped_storage().data_ptr() == workload.q.untyped_storage().data_ptr()
    )
    actual = runner()
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
    _assert_inputs_unchanged(workload, snapshots)


@pytest.mark.parametrize("backend", ["pat", "packed"])
def test_paged_attention_backends(attention_case, backend):
    workload, schedule, expected = attention_case
    snapshots = _input_snapshots(workload)
    actual = PatRunner(workload, schedule, backend=backend)()
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
    _assert_inputs_unchanged(workload, snapshots)


def test_packed_matches_frozen_pat(attention_case):
    workload, schedule, _ = attention_case
    pat = PatRunner(workload, schedule, backend="pat")()
    packed = PatRunner(workload, schedule, backend="packed")()
    torch.testing.assert_close(packed, pat, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize(
    ("dtype", "head_dim"),
    [
        (torch.float16, 128),
        (torch.bfloat16, 64),
        (torch.bfloat16, 128),
    ],
)
def test_backend_dtype_and_head_dim_matrix(dtype, head_dim):
    workload = generate_workload(
        WorkloadConfig(
            scenario="one_level",
            batch_size=4,
            shared_prefix_blocks=2,
            suffix_tokens=17,
            num_query_heads=8,
            num_kv_heads=2,
            head_dim=head_dim,
            dtype=dtype,
        )
    )
    schedule = build_prepacked_schedule(workload)
    expected = reference_attention(workload)
    tolerance = 2e-2 if dtype == torch.float16 else 5e-2

    runners = [
        FlashAttentionRunner(workload),
        PatRunner(workload, schedule, backend="pat"),
        PatRunner(workload, schedule, backend="packed"),
    ]
    for runner in runners:
        actual = runner()
        torch.testing.assert_close(
            actual,
            expected,
            atol=tolerance,
            rtol=tolerance,
        )
