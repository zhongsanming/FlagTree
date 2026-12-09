"""Fused Cube transpose_a / transpose_b test."""

import itertools

import torch
import torch_npu
import triton
import triton.language as tl
from triton.experimental.tle.language.dsa.ascend import L1, L0C
from triton.experimental.tle.language.dsa import (
    tile_alloc,
    tile_cube_launch,
    tile_cube_wait,
)


@triton.jit
def kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
           BM: tl.constexpr, BN: tl.constexpr,
           AROWS: tl.constexpr, ACOLS: tl.constexpr,
           BROWS: tl.constexpr, BCOLS: tl.constexpr,
           LDA: tl.constexpr, LDB: tl.constexpr,
           AOFF_MUL: tl.constexpr, BOFF_MUL: tl.constexpr,
           TA: tl.constexpr, TB: tl.constexpr,
           AS_L1: tl.constexpr, AS_L0C: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    a_l1 = tile_alloc([AROWS, ACOLS], A.dtype.element_ty, AS_L1)
    b_l1 = tile_alloc([BROWS, BCOLS], B.dtype.element_ty, AS_L1)
    acc = tile_alloc([BM, BN], tl.float32, AS_L0C)
    tile_cube_launch(A, B, acc, a_l1, b_l1, C,
                     transpose_a=TA, transpose_b=TB, init=True,
                     a_offset=pid_m * BM * AOFF_MUL,
                     b_offset=pid_n * BN * BOFF_MUL,
                     c_offset=pid_m * BM * N + pid_n * BN,
                     lda=LDA, ldb=LDB, ldc=N)
    tile_cube_wait()


def run(M, N, K, BM, BN, TA, TB):
    if TA:
        a_rows, a_cols, lda, aoff_mul = K, M, M, 1
    else:
        a_rows, a_cols, lda, aoff_mul = BM, K, K, K
    if TB:
        b_rows, b_cols, ldb, boff_mul = BN, K, K, K
    else:
        b_rows, b_cols, ldb, boff_mul = K, BN, N, 1
    A = torch.randn((K, M) if TA else (M, K),
                    dtype=torch.float16, device="npu")
    B = torch.randn((N, K) if TB else (K, N),
                    dtype=torch.float16, device="npu")
    C = torch.empty((M, N), dtype=torch.float16, device="npu")
    kernel[(M // BM, N // BN)](A, B, C, M, N, K, BM, BN,
                               a_rows, a_cols, b_rows, b_cols,
                               lda, ldb, aoff_mul, boff_mul, TA, TB,
                               L1, L0C)
    torch.npu.synchronize()
    a = A.float() if not TA else A.float().T
    b = B.float() if not TB else B.float().T
    ref = a @ b
    d = (C.float() - ref).abs().max().item()
    ok = bool(torch.allclose(C.float(), ref, atol=0.6, rtol=1e-2))
    return d, ok


for M, N, K, BM, BN in [(128, 128, 64, 64, 64), (64, 64, 64, 64, 64),
                        (128, 64, 64, 64, 64)]:
    for TA, TB in itertools.product([0, 1], repeat=2):
        d, ok = run(M, N, K, BM, BN, TA, TB)
        print(f"M={M} N={N} K={K} tile={BM}x{BN} TA={TA} TB={TB} "
              f"maxdiff={d:.4f} ok={ok}")
