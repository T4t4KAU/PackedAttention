#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE="${VLLM_FLASH_ATTN_SRC_DIR:-${ROOT}/third_party/vllm-flash-attn}"
BUILD="${ROOT}/build/vllm-flash-attn"
EXPECTED_REV="b3964b1d8b95d8e8447435668ab169a2700bab65"

if [[ ! -f "${SOURCE}/CMakeLists.txt" ]]; then
  echo "vLLM flash-attention source not found: ${SOURCE}" >&2
  exit 1
fi

ACTUAL_REV="$(git -C "${SOURCE}" rev-parse HEAD)"
if [[ "${ACTUAL_REV}" != "${EXPECTED_REV}" ]]; then
  echo "Expected vLLM flash-attention ${EXPECTED_REV}, found ${ACTUAL_REV}" >&2
  exit 1
fi

export PATH="${ROOT}/.venv/bin:${PATH}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"

cmake \
  -S "${SOURCE}" \
  -B "${BUILD}" \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DVLLM_TARGET_DEVICE=cuda \
  -DPython_EXECUTABLE="${ROOT}/.venv/bin/python" \
  -DVLLM_PYTHON_PATH="${ROOT}" \
  -DNVCC_THREADS="${NVCC_THREADS:-1}"

cmake --build "${BUILD}" --target _vllm_fa2_C -j"${MAX_JOBS:-1}"
