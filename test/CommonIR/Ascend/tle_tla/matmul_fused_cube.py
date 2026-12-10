"""Fused TLE Cube matmul: multi-block grid + K-loop.

Semantics: a/b = GM inputs, stage_a/stage_b = L1, acc = L0C, dst = GM output.
Each K iteration issues nd2nz GM->L1 and an MMAD; only the last iteration
drains L0C->GM (skip_fixpipe on earlier iterations).

Run with the custom (rebased) compiler:
    SZ=128 TILE=64 python matmul_fused_cube.py
"""

import os

import torch
import torch_npu
import triton
import triton.language as tl
import triton.experimental.tle as tle
from triton.experimental.tle.language.dsa.ascend import L1, L0C
from triton.experimental.tle.language.dsa import (
    tile_alloc,
    tile_cube_launch,
    tile_cube_wait,
)


@triton.jit
def matmul_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                  AS_L1: tl.constexpr, AS_L0C: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    a_l1 = tile_alloc([BM, BK], A.dtype.element_ty, AS_L1)
    b_l1 = tile_alloc([BK, BN], B.dtype.element_ty, AS_L1)
    acc = tile_alloc([BM, BN], tl.float32, AS_L0C)
    for k in tl.static_range(0, K, BK):
        a_off = pid_m * BM * K + k * BK
        b_off = k * BK * N + pid_n * BN
        c_off = pid_m * BM * N + pid_n * BN
        tile_cube_launch(A, B, acc, a_l1, b_l1, C,
                         transpose_a=False, transpose_b=False,
                         init=(k == 0),
                         a_offset=a_off, b_offset=b_off, c_offset=c_off,
                         lda=K, ldb=N, ldc=N,
                         skip_fixpipe=(k + BK < K))
    tile_cube_wait()


DTYPE = os.environ.get("DTYPE", "float16")
_TORCH_DTYPE = {"float16": torch.float16, "bfloat16": torch.bfloat16}[DTYPE]
SZ = int(os.environ.get("SZ", "128"))
TILE = int(os.environ.get("TILE", "64"))
KZ = int(os.environ.get("KZ", str(TILE)))
M = N = SZ
K = KZ
BM = BN = BK = TILE
A = torch.randn((M, K), dtype=_TORCH_DTYPE, device="npu")
B = torch.randn((K, N), dtype=_TORCH_DTYPE, device="npu")
C = torch.empty((M, N), dtype=_TORCH_DTYPE, device="npu")
matmul_kernel[(M // BM, N // BN)](A, B, C, M, N, K, BM, BN, BK, L1, L0C)
torch.npu.synchronize()
ref = (A.float() @ B.float()).to(torch.float16)
print("maxdiff", (C.float() - ref.float()).abs().max().item())
print("allclose", bool(torch.allclose(C.float(), ref.float(), atol=0.5, rtol=1e-2)))
