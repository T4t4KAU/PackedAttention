# PackedAttention Lab

Standalone CUDA lab for comparing three decode-attention operators with the
same Torch-generated queries and logical KV values:

| Backend | Input layout | Build target | Role |
| --- | --- | --- | --- |
| FlashAttention | paged KV | vLLM FA2, compute_80 PTX | baseline |
| PatAttention | paged KV | SM80 cubin + compute_80 PTX | frozen baseline |
| PackedAttention | paged KV | native SM120 cubin + compute_120 PTX | optimization target |

PatAttention and PackedAttention are separate source trees, Python modules,
CUDA namespaces, and shared libraries. Changes under `csrc/packed/` do not
modify or rebuild the frozen source under `csrc/pat/`.

The PAT-derived source retains its MIT license in
`csrc/pat/LICENSE.MIT` and `csrc/packed/LICENSE.MIT`.

## Requirements

- Linux x86_64
- NVIDIA GPU with compute capability 12.0 for PackedAttention
- NVIDIA driver supporting CUDA 13
- CUDA Toolkit 13.1 with `nvcc`
- Python 3.11 and `uv`
- Git

The tested environment uses Torch `2.12.1+cu130`, CUDA Toolkit `13.1`, and an
RTX 5070 (`sm_120`). The Toolkit is one minor version newer than the CUDA 13.0
runtime used to build the Torch wheel; Torch reports this as a supported minor
version mismatch warning.

## Install From Zero

Clone the project and enter it:

```bash
git clone <repository-url> PackedAttention
cd PackedAttention
```

Create the environment and install the CUDA 13.0 Torch wheel:

```bash
uv venv --python 3.11
uv pip install "torch==2.12.1+cu130" \
  --index-url https://download.pytorch.org/whl/cu130
uv pip install pytest ninja
```

Fetch the tested CUTLASS release:

```bash
git clone --depth 1 --branch v4.4.2 \
  https://github.com/NVIDIA/cutlass.git third_party/cutlass
```

Fetch the exact vLLM FlashAttention source used by this baseline:

```bash
git clone https://github.com/vllm-project/flash-attention.git \
  third_party/vllm-flash-attn
git -C third_party/vllm-flash-attn checkout \
  b3964b1d8b95d8e8447435668ab169a2700bab65
git -C third_party/vllm-flash-attn submodule update --init csrc/cutlass
```

## Build

Use low compiler concurrency on this project. All commands run from the
repository root.

### Build PAT And PackedAttention

```bash
PATH="$PWD/.venv/bin:$PATH" \
CUTLASS_ROOT="$PWD/third_party/cutlass" \
MAX_JOBS=1 NVCC_THREADS=1 \
.venv/bin/python setup.py build_ext --inplace
```

### Build Only PackedAttention

Use this after changing files under `csrc/packed/`:

```bash
PACKED_ATTENTION_BUILD=packed \
PATH="$PWD/.venv/bin:$PATH" \
CUTLASS_ROOT="$PWD/third_party/cutlass" \
MAX_JOBS=1 NVCC_THREADS=1 \
.venv/bin/python setup.py build_ext --inplace
```

### Build Only PAT

```bash
PACKED_ATTENTION_BUILD=pat \
PATH="$PWD/.venv/bin:$PATH" \
CUTLASS_ROOT="$PWD/third_party/cutlass" \
MAX_JOBS=1 NVCC_THREADS=1 \
.venv/bin/python setup.py build_ext --inplace
```

### Build vLLM FlashAttention

Build FA2 against the same Torch and CUDA environment:

```bash
MAX_JOBS=1 NVCC_THREADS=1 bash scripts/build_flash_attention.sh
```

The build creates:

```text
_pat_attention_cuda.so
_packed_attention_cuda.so
build/vllm-flash-attn/_vllm_fa2_C.abi3.so
```

PAT is compiled for SM80 plus forward-compatible `compute_80` PTX.
PackedAttention is compiled directly for SM120 plus `compute_120` PTX.

Verify the code objects:

```bash
cuobjdump --list-elf _pat_attention_cuda.so
cuobjdump --list-ptx _pat_attention_cuda.so
cuobjdump --list-elf _packed_attention_cuda.so
cuobjdump --list-ptx _packed_attention_cuda.so
```

## Test

All test tensors, paged KV tables, shared-prefix layouts, schedules, and
references are created with Torch:

```bash
.venv/bin/python -m pytest -q
```

The backend tests cover:

- vLLM FA2 with paged KV;
- frozen PatAttention;
- SM120 PackedAttention;
- PackedAttention versus PatAttention output equivalence.

## Benchmark

Run all three operators:

```bash
.venv/bin/python bench.py \
  --scenario two_level \
  --batch-size 16 \
  --prefix-blocks 64 \
  --branch-blocks 32 \
  --suffix-tokens 512 \
  --q-heads 32 \
  --kv-heads 8 \
  --head-dim 128 \
  --dtype fp16 \
  --warmup 100 \
  --iterations 1000 \
  --check
```

Select specific operators with `--backends`:

```bash
.venv/bin/python bench.py --backends pat packed --check
.venv/bin/python bench.py --backends flash
```

The report includes mean, p50, p90, p99, minimum latency, and error versus an
FP32 Torch reference.

All three backends consume the same Q, paged K/V cache, block table, sequence
lengths, dtype, head configuration, and softmax scale. Outputs and backend
metadata are allocated before timing. The timed path performs no KV gathering,
length grouping, layout conversion, or output copying.

### Full Parameter Matrix

Run the 36-case coverage matrix:

```bash
.venv/bin/python matrix_bench.py \
  --warmup 50 \
  --iterations 200 \
  --output-dir results/sm120_matrix
```

This independently sweeps batch size, prefix length, candidates sharing one
prefix, branch depth, suffix length, GQA ratio, dtype, head dimension, and
shared-token ratio. Each case changes one axis from the base configuration, so
the summary remains attributable. The much larger Cartesian mode is available
for bounded experiments:

```bash
.venv/bin/python matrix_bench.py \
  --mode cartesian \
  --max-cases 100 \
  --output-dir results/sm120_cartesian
```

Resume an interrupted run with `--resume`, or select axes with, for example,
`--sweeps prefix_tokens candidate_sequences sharing_ratio`.

The matrix runner writes each case immediately to `cases.jsonl`, then creates:

- `cases.csv`: latency percentiles, correctness errors, workload dimensions,
  shared-token ratio, KV storage reduction, and speedups for every case;
- `summary.md`: readable per-case table and per-axis geometric means;
- `summary.json`: machine-readable aggregate results.

## Optimize PackedAttention

Edit only `csrc/packed/`, then use the **Build Only PackedAttention** command.
This leaves both baseline binaries unchanged.

Set `PACKED_ATTENTION_MULTI_STREAM=0` to disable the candidate's current
multi-stream launch path during A/B tests.

## Profiling

Profile PackedAttention with Nsight Compute:

```bash
bash scripts/profile_ncu.sh
```

Profile CUDA streams and launches with Nsight Systems:

```bash
bash scripts/profile_nsys.sh
```

Useful overrides:

```bash
OUT=packed_long_prefix SCENARIO=two_level bash scripts/profile_nsys.sh
KERNEL_REGEX='regex:.*packed_attention_kernel.*' bash scripts/profile_ncu.sh
```

## Layout

```text
csrc/pat/       frozen PAT baseline, SM80/PTX
csrc/packed/    independently optimized SM120 implementation
patbench/       Torch workload, adapters, reference, and timing
tests/          Torch correctness tests for all three operators
bench.py        unified benchmark CLI
scripts/        Nsight profiling commands
build/vllm-flash-attn/_vllm_fa2_C.abi3.so
                vLLM paged-KV FlashAttention baseline
```

Current CUDA kernels support FP16/BF16, head dimensions 64/128, page sizes
divisible by 16, decode query length 1, and GQA ratios 1/2/4/8.
