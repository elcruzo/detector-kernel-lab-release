"""Build backend source from the shared interpolation implementation."""

from pathlib import Path

KERNELS = Path(__file__).resolve().parent / "kernels"
VARIANTS = (
    "direct",
    "table_planar",
    "table_pixel",
    "table_grid",
    "aligned_planar",
    "aligned_pixel",
    "aligned_grid",
    "even_grid",
)


def source(backend, dtype):
    if dtype not in ("float16", "float32"):
        raise ValueError("Unsupported output type")
    if backend == "metal":
        prefix = """#include <metal_stdlib>
using namespace metal;
#define SPACE device
#define INLINE inline
#define COORD_T float
"""
        prefix += (
            "#define OUT half\n#define CONVERT(v) half(v)\n"
            if dtype == "float16"
            else "#define OUT float\n#define CONVERT(v) (v)\n"
        )
        body = "metal.metal"
    elif backend == "cuda":
        prefix = """#include <cuda_fp16.h>
#define SPACE
#define INLINE __device__ __forceinline__
#define COORD_T double
"""
        prefix += (
            "#define OUT half\n#define CONVERT(v) __float2half_rn(v)\n"
            if dtype == "float16"
            else "#define OUT float\n#define CONVERT(v) (v)\n"
        )
        body = "cuda.cu"
    else:
        raise ValueError("Unsupported backend")
    return (
        prefix + (KERNELS / "core.h").read_text() + "\n" + (KERNELS / body).read_text()
    )
