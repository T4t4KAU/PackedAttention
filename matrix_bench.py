from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import time
from dataclasses import replace
from itertools import product
from pathlib import Path

import torch

from patbench.benchmark import run_benchmark_case
from patbench.types import WorkloadConfig


DTYPES = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def _blocks(tokens: int, block_size: int) -> int:
    return (tokens + block_size - 1) // block_size


def _base_config(spec: dict) -> WorkloadConfig:
    base = spec["base"]
    query_heads = base["num_query_heads"]
    return WorkloadConfig(
        scenario="one_level",
        batch_size=base["batch_size"],
        cohort_size=base["cohort_size"],
        branching_levels=1,
        block_size=base["block_size"],
        shared_prefix_blocks=_blocks(base["prefix_tokens"], base["block_size"]),
        branch_prefix_blocks=_blocks(base["branch_prefix_tokens"], base["block_size"]),
        suffix_tokens=base["suffix_tokens"],
        num_query_heads=query_heads,
        num_kv_heads=query_heads // base["gqa_ratio"],
        head_dim=base["head_dim"],
        dtype=DTYPES[base["dtype"]],
        seed=base["seed"],
    )


def _case(case_id: str, sweep: str, value, config: WorkloadConfig) -> dict:
    return {
        "case_id": case_id,
        "sweep": sweep,
        "value": value,
        "config": config,
    }


def generate_coverage_cases(spec: dict) -> list[dict]:
    base = _base_config(spec)
    sweeps = spec["sweeps"]
    cases = []

    for value in sweeps["batch_size"]:
        cases.append(
            _case(
                f"batch_size_{value}",
                "batch_size",
                value,
                replace(base, batch_size=value, cohort_size=value),
            )
        )

    for value in sweeps["prefix_tokens"]:
        cases.append(
            _case(
                f"prefix_tokens_{value}",
                "prefix_tokens",
                value,
                replace(
                    base,
                    shared_prefix_blocks=_blocks(value, base.block_size),
                ),
            )
        )

    for value in sweeps["candidate_sequences"]:
        cases.append(
            _case(
                f"candidate_sequences_{value}",
                "candidate_sequences",
                value,
                replace(base, batch_size=64, cohort_size=value),
            )
        )

    total_prefix_blocks = base.shared_prefix_blocks
    for value in sweeps["branching_levels"]:
        blocks_per_level = max(1, total_prefix_blocks // value)
        cases.append(
            _case(
                f"branching_levels_{value}",
                "branching_levels",
                value,
                replace(
                    base,
                    scenario="hierarchical",
                    batch_size=32,
                    cohort_size=32,
                    branching_levels=value,
                    shared_prefix_blocks=blocks_per_level,
                    branch_prefix_blocks=blocks_per_level,
                ),
            )
        )

    for value in sweeps["suffix_tokens"]:
        cases.append(
            _case(
                f"suffix_tokens_{value}",
                "suffix_tokens",
                value,
                replace(base, suffix_tokens=value),
            )
        )

    for value in sweeps["gqa_ratio"]:
        cases.append(
            _case(
                f"gqa_ratio_{value}",
                "gqa_ratio",
                value,
                replace(
                    base,
                    num_kv_heads=base.num_query_heads // value,
                ),
            )
        )

    for value in sweeps["dtype"]:
        cases.append(
            _case(
                f"dtype_{value}",
                "dtype",
                value,
                replace(base, dtype=DTYPES[value]),
            )
        )

    for value in sweeps["head_dim"]:
        cases.append(
            _case(
                f"head_dim_{value}",
                "head_dim",
                value,
                replace(base, head_dim=value),
            )
        )

    total_tokens = base.shared_prefix_blocks * base.block_size + base.suffix_tokens
    for value in sweeps["sharing_ratio"]:
        if value == 0:
            config = replace(
                base,
                scenario="no_share",
                shared_prefix_blocks=0,
                suffix_tokens=total_tokens,
            )
        else:
            prefix_tokens = (
                int(total_tokens * value) // base.block_size * base.block_size
            )
            suffix_tokens = max(base.block_size, total_tokens - prefix_tokens)
            config = replace(
                base,
                scenario="one_level",
                shared_prefix_blocks=_blocks(
                    total_tokens - suffix_tokens, base.block_size
                ),
                suffix_tokens=suffix_tokens,
            )
        cases.append(
            _case(
                f"sharing_ratio_{value:.2f}",
                "sharing_ratio",
                value,
                config,
            )
        )

    return cases


def generate_cartesian_cases(spec: dict) -> list[dict]:
    base = _base_config(spec)
    sweeps = spec["sweeps"]
    dimensions = (
        sweeps["batch_size"],
        sweeps["prefix_tokens"],
        sweeps["branching_levels"],
        sweeps["suffix_tokens"],
        sweeps["gqa_ratio"],
        sweeps["dtype"],
        sweeps["head_dim"],
    )
    cases = []
    for index, values in enumerate(product(*dimensions)):
        batch, prefix, levels, suffix, gqa, dtype, head_dim = values
        blocks_per_level = max(1, _blocks(prefix, base.block_size) // levels)
        config = replace(
            base,
            scenario="hierarchical",
            batch_size=batch,
            cohort_size=batch,
            branching_levels=levels,
            shared_prefix_blocks=blocks_per_level,
            branch_prefix_blocks=blocks_per_level,
            suffix_tokens=suffix,
            num_kv_heads=base.num_query_heads // gqa,
            dtype=DTYPES[dtype],
            head_dim=head_dim,
        )
        cases.append(
            _case(
                f"cartesian_{index:05d}",
                "cartesian",
                list(values),
                config,
            )
        )
    return cases


def _metric(record: dict, backend: str, name: str) -> float | None:
    return record.get("result", {}).get("benchmarks", {}).get(backend, {}).get(name)


def _speedup(record: dict, baseline: str) -> float | None:
    baseline_us = _metric(record, baseline, "p50_us")
    packed_us = _metric(record, "packed", "p50_us")
    if not baseline_us or not packed_us:
        return None
    return baseline_us / packed_us


def _geomean(values: list[float]) -> float | None:
    values = [value for value in values if value > 0]
    if not values:
        return None
    return math.exp(sum(math.log(value) for value in values) / len(values))


def _speedup_extreme(records: list[dict], baseline: str, *, best: bool) -> dict | None:
    values = [
        (speedup, record["case_id"])
        for record in records
        if (speedup := _speedup(record, baseline)) is not None
    ]
    if not values:
        return None
    speedup, case_id = max(values) if best else min(values)
    return {"case_id": case_id, "speedup": speedup}


def _flat_record(record: dict) -> dict:
    result = record.get("result", {})
    config = result.get("config", {})
    workload = result.get("workload", {})
    flat = {
        "case_id": record["case_id"],
        "sweep": record["sweep"],
        "value": json.dumps(record["value"]),
        "status": record["status"],
        "error": record.get("error", ""),
        "elapsed_s": record.get("elapsed_s"),
        "scenario": config.get("scenario"),
        "batch_size": config.get("batch_size"),
        "cohort_size": config.get("cohort_size"),
        "branching_levels": config.get("branching_levels"),
        "block_size": config.get("block_size"),
        "prefix_blocks": config.get("shared_prefix_blocks"),
        "branch_prefix_blocks": config.get("branch_prefix_blocks"),
        "suffix_tokens": config.get("suffix_tokens"),
        "query_heads": config.get("num_query_heads"),
        "kv_heads": config.get("num_kv_heads"),
        "head_dim": config.get("head_dim"),
        "dtype": config.get("dtype"),
        "logical_tokens": workload.get("logical_tokens"),
        "unique_valid_tokens": workload.get("unique_valid_tokens"),
        "shared_token_ratio": workload.get("shared_token_ratio"),
        "kv_storage_reduction_ratio": workload.get("kv_storage_reduction_ratio"),
        "max_seq_len": workload.get("max_seq_len"),
        "num_ctas": workload.get("num_ctas"),
        "num_tile_groups": workload.get("num_tile_groups"),
        "max_split": workload.get("max_split"),
        "packed_speedup_vs_pat": _speedup(record, "pat"),
        "packed_speedup_vs_flash": _speedup(record, "flash"),
    }
    for backend in ("flash", "pat", "packed"):
        for metric in ("mean_us", "p50_us", "p90_us", "p99_us", "min_us"):
            flat[f"{backend}_{metric}"] = _metric(record, backend, metric)
    for comparison in ("packed_vs_pat", "flash_vs_pat"):
        error = result.get("errors", {}).get(comparison, {})
        flat[f"{comparison}_max_abs"] = error.get("max_abs")
        flat[f"{comparison}_mean_abs"] = error.get("mean_abs")
    return flat


def _format_number(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def _format_extreme(value: dict | None) -> str:
    if value is None:
        return "-"
    return f"{value['speedup']:.2f}x (`{value['case_id']}`)"


def _format_error(value: float | None) -> str:
    return "-" if value is None else f"{value:.6g}"


def write_outputs(records: list[dict], output_dir: Path) -> None:
    flat_records = [_flat_record(record) for record in records]
    if not flat_records:
        raise ValueError("No benchmark records to summarize")
    csv_path = output_dir / "cases.csv"
    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(flat_records[0]))
        writer.writeheader()
        writer.writerows(flat_records)

    successful = [record for record in records if record.get("status") == "ok"]
    by_sweep = sorted({record["sweep"] for record in successful})
    pat_speedups = [
        speedup
        for record in successful
        if (speedup := _speedup(record, "pat")) is not None
    ]
    flash_speedups = [
        speedup
        for record in successful
        if (speedup := _speedup(record, "flash")) is not None
    ]
    packed_pat_errors = [
        record["result"]["errors"]["packed_vs_pat"]["max_abs"]
        for record in successful
        if "packed_vs_pat" in record["result"]["errors"]
    ]
    flash_pat_errors = [
        record["result"]["errors"]["flash_vs_pat"]["max_abs"]
        for record in successful
        if "flash_vs_pat" in record["result"]["errors"]
    ]
    summary = {
        "total": len(records),
        "successful": len(successful),
        "failed": len(records) - len(successful),
        "packed_geomean_speedup_vs_pat": _geomean(pat_speedups),
        "packed_geomean_speedup_vs_flash": _geomean(flash_speedups),
        "packed_wins_vs_pat": sum(value > 1 for value in pat_speedups),
        "packed_wins_vs_flash": sum(value > 1 for value in flash_speedups),
        "packed_best_vs_pat": _speedup_extreme(successful, "pat", best=True),
        "packed_worst_vs_pat": _speedup_extreme(successful, "pat", best=False),
        "packed_best_vs_flash": _speedup_extreme(successful, "flash", best=True),
        "packed_worst_vs_flash": _speedup_extreme(successful, "flash", best=False),
        "max_abs_error_packed_vs_pat": max(packed_pat_errors, default=None),
        "max_abs_error_flash_vs_pat": max(flash_pat_errors, default=None),
        "sweeps": {},
    }
    for sweep in by_sweep:
        subset = [record for record in successful if record["sweep"] == sweep]
        summary["sweeps"][sweep] = {
            "cases": len(subset),
            "packed_geomean_speedup_vs_pat": _geomean(
                [
                    speedup
                    for record in subset
                    if (speedup := _speedup(record, "pat")) is not None
                ]
            ),
            "packed_geomean_speedup_vs_flash": _geomean(
                [
                    speedup
                    for record in subset
                    if (speedup := _speedup(record, "flash")) is not None
                ]
            ),
        }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )

    lines = [
        "# SM120 Attention Benchmark Summary",
        "",
        f"- Cases: {summary['successful']}/{summary['total']} successful",
        "- PackedAttention geometric mean speedup vs PAT: "
        f"{_format_number(summary['packed_geomean_speedup_vs_pat'])}x",
        "- PackedAttention geometric mean speedup vs vLLM FA2: "
        f"{_format_number(summary['packed_geomean_speedup_vs_flash'])}x",
        f"- PackedAttention wins vs PAT: "
        f"{summary['packed_wins_vs_pat']}/{len(pat_speedups)}",
        f"- PackedAttention wins vs vLLM FA2: "
        f"{summary['packed_wins_vs_flash']}/{len(flash_speedups)}",
        "- Maximum absolute error, PackedAttention vs PAT: "
        f"{_format_error(summary['max_abs_error_packed_vs_pat'])}",
        "- Maximum absolute error, vLLM FA2 vs PAT: "
        f"{_format_error(summary['max_abs_error_flash_vs_pat'])}",
        "- Best/worst PackedAttention speedup vs PAT: "
        f"{_format_extreme(summary['packed_best_vs_pat'])} / "
        f"{_format_extreme(summary['packed_worst_vs_pat'])}",
        "- Best/worst PackedAttention speedup vs vLLM FA2: "
        f"{_format_extreme(summary['packed_best_vs_flash'])} / "
        f"{_format_extreme(summary['packed_worst_vs_flash'])}",
        "",
        "## Sweep Summary",
        "",
        "| Sweep | Cases | vs PAT | vs FA2 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for sweep, values in summary["sweeps"].items():
        lines.append(
            f"| {sweep} | {values['cases']} | "
            f"{_format_number(values['packed_geomean_speedup_vs_pat'])}x | "
            f"{_format_number(values['packed_geomean_speedup_vs_flash'])}x |"
        )

    lines.extend(
        [
            "",
            "## Cases",
            "",
            "| Case | Sweep | Value | Share | PAT p50 | Packed p50 | "
            "FA2 p50 | vs PAT | vs FA2 |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for record, flat in zip(records, flat_records):
        if record["status"] != "ok":
            lines.append(
                f"| {record['case_id']} | {record['sweep']} | "
                f"{record['value']} | - | ERROR | ERROR | ERROR | - | - |"
            )
            continue
        share = flat["shared_token_ratio"]
        lines.append(
            f"| {record['case_id']} | {record['sweep']} | "
            f"{record['value']} | {_format_number(100 * share, 1)}% | "
            f"{_format_number(flat['pat_p50_us'])} | "
            f"{_format_number(flat['packed_p50_us'])} | "
            f"{_format_number(flat['flash_p50_us'])} | "
            f"{_format_number(flat['packed_speedup_vs_pat'])}x | "
            f"{_format_number(flat['packed_speedup_vs_flash'])}x |"
        )

    failures = [record for record in records if record["status"] != "ok"]
    if failures:
        lines.extend(["", "## Failures", ""])
        for record in failures:
            lines.append(f"- `{record['case_id']}`: {record.get('error', 'unknown')}")
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=Path("configs/sm120_matrix.json")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/sm120_matrix"))
    parser.add_argument("--mode", choices=["coverage", "cartesian"], default="coverage")
    parser.add_argument("--sweeps", nargs="+")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=["flash", "pat", "packed"],
        default=["flash", "pat", "packed"],
    )
    parser.add_argument("--check-reference", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-cases", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    spec = json.loads(args.config.read_text())
    if args.mode == "coverage":
        cases = generate_coverage_cases(spec)
    else:
        cases = generate_cartesian_cases(spec)
    if args.sweeps:
        selected = set(args.sweeps)
        cases = [case for case in cases if case["sweep"] in selected]
    if args.max_cases is not None:
        cases = cases[: args.max_cases]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.output_dir / "cases.jsonl"
    records = []
    completed = set()
    if args.resume and jsonl_path.is_file():
        records = [
            json.loads(line)
            for line in jsonl_path.read_text().splitlines()
            if line.strip()
        ]
        completed = {record["case_id"] for record in records}
    else:
        jsonl_path.write_text("")

    pending = [case for case in cases if case["case_id"] not in completed]
    print(
        f"Running {len(pending)} cases ({len(cases) - len(pending)} already complete)"
    )

    with jsonl_path.open("a") as jsonl:
        for index, case in enumerate(pending, start=1):
            print(
                f"[{index}/{len(pending)}] {case['case_id']}",
                flush=True,
            )
            started = time.perf_counter()
            record = {
                "case_id": case["case_id"],
                "sweep": case["sweep"],
                "value": case["value"],
            }
            try:
                result = run_benchmark_case(
                    case["config"],
                    backends=args.backends,
                    warmup=args.warmup,
                    iterations=args.iterations,
                    check_reference=args.check_reference,
                )
                tolerance = 0.06 if case["config"].dtype == torch.bfloat16 else 0.03
                max_errors = [
                    error["max_abs"]
                    for name, error in result["errors"].items()
                    if name.endswith("_vs_pat")
                ]
                if max_errors and max(max_errors) > tolerance:
                    raise RuntimeError(
                        f"correctness error {max(max_errors):.6f} exceeds {tolerance}"
                    )
                record["status"] = "ok"
                record["result"] = result
            except Exception as error:
                record["status"] = "error"
                record["error"] = f"{type(error).__name__}: {error}"
            record["elapsed_s"] = time.perf_counter() - started
            jsonl.write(json.dumps(record, ensure_ascii=False) + "\n")
            jsonl.flush()
            records.append(record)
            gc.collect()
            torch.cuda.empty_cache()

    write_outputs(records, args.output_dir)
    print(f"Wrote {args.output_dir / 'cases.csv'}")
    print(f"Wrote {args.output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
