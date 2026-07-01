import os
from pathlib import Path

from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).parent

cutlass_root = Path(os.environ.get("CUTLASS_ROOT", ROOT / "third_party" / "cutlass"))
if not (cutlass_root / "include" / "cutlass" / "cutlass.h").is_file():
    raise RuntimeError(
        "CUTLASS was not found. Set CUTLASS_ROOT or clone CUTLASS into "
        "third_party/cutlass."
    )


def make_extension(
    name: str,
    source_dir: Path,
    gencode: list[str],
) -> CUDAExtension:
    sources = sorted(
        str(path) for pattern in ("*.cpp", "*.cu") for path in source_dir.glob(pattern)
    )
    return CUDAExtension(
        name=name,
        sources=sources,
        include_dirs=[
            str(source_dir),
            str(cutlass_root / "include"),
            str(cutlass_root / "tools" / "util" / "include"),
        ],
        extra_compile_args={
            "cxx": ["-O3", "-std=c++20"],
            "nvcc": [
                "-O3",
                "--use_fast_math",
                "-lineinfo",
                "-std=c++20",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_HALF2_OPERATORS__",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                *gencode,
            ],
        },
    )


extensions = {
    "pat": make_extension(
        "_pat_attention_cuda",
        ROOT / "csrc" / "pat",
        [
            "-gencode=arch=compute_80,code=sm_80",
            "-gencode=arch=compute_80,code=compute_80",
        ],
    ),
    "packed": make_extension(
        "_packed_attention_cuda",
        ROOT / "csrc" / "packed",
        [
            "-gencode=arch=compute_120,code=sm_120",
            "-gencode=arch=compute_120,code=compute_120",
        ],
    ),
}

build_target = os.environ.get("PACKED_ATTENTION_BUILD", "all")
if build_target == "all":
    ext_modules = list(extensions.values())
elif build_target in extensions:
    ext_modules = [extensions[build_target]]
else:
    raise RuntimeError("PACKED_ATTENTION_BUILD must be one of: all, pat, packed")

setup(
    name="packed-attention-lab",
    version="0.1.0",
    packages=find_packages(),
    ext_modules=ext_modules,
    cmdclass={
        "build_ext": BuildExtension.with_options(
            use_ninja=True,
            no_python_abi_suffix=True,
        )
    },
)
