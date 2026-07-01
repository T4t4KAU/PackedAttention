import json
from collections import Counter
from pathlib import Path

from matrix_bench import generate_coverage_cases


def test_coverage_matrix_contains_every_requested_axis_value():
    spec = json.loads(Path("configs/sm120_matrix.json").read_text())
    cases = generate_coverage_cases(spec)
    counts = Counter(case["sweep"] for case in cases)

    assert len(cases) == 36
    assert counts == {name: len(values) for name, values in spec["sweeps"].items()}


def test_candidate_count_maps_to_independent_prefix_cohorts():
    spec = json.loads(Path("configs/sm120_matrix.json").read_text())
    cases = generate_coverage_cases(spec)
    candidate_cases = {
        case["value"]: case["config"]
        for case in cases
        if case["sweep"] == "candidate_sequences"
    }

    for candidates, config in candidate_cases.items():
        assert config.batch_size == 64
        assert config.cohort_size == candidates
        assert config.batch_size % config.cohort_size == 0
