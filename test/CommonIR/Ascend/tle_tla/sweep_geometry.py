"""Characterize the fused Cube tile geometry: which (BM, BN) tiles are correct."""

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
def fused(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
          AS_L1: tl.constexpr, AS_L0C: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    a_l1 = tile_alloc([BM, BK], A.dtype.element_ty, AS_L1)
    b_l1 = tile_alloc([BK, BN], B.dtype.element_ty, AS_L1)
    acc = tile_alloc([BM, BN], tl.float32, AS_L0C)
    tile_cube_launch(A, B, acc, a_l1, b_l1, C,
                     init=True,
                     a_offset=pid_m * BM * K,
                     b_offset=pid_n * BN,
                     c_offset=pid_m * BM * N + pid_n * BN,
                     lda=K, ldb=N, ldc=N)
    tile_cube_wait()


def run(M, N, K, BM, BN):
    A = torch.randn((M, K), dtype=torch.float16, device="npu")
    B = torch.randn((K, N), dtype=torch.float16, device="npu")
    C = torch.empty((M, N), dtype=torch.float16, device="npu")
    fused[(M // BM, N // BN)](A, B, C, M, N, K, BM, BN, K, L1, L0C)
    torch.npu.synchronize()
    ref = A.float() @ B.float()
    d = (C.float() - ref).abs().max().item()
    ok = bool(torch.allclose(C.float(), ref, atol=0.6, rtol=1e-2))
    return d, ok


CASES = [
    (128, 128, 64, 64, 64),
    (128, 128, 128, 128, 128),
    (256, 256, 64, 64, 64),
    (256, 256, 64, 128, 64),
    (256, 256, 64, 64, 128),
    (256, 256, 64, 128, 128),
    (256, 256, 64, 32, 64),
    (256, 256, 64, 64, 32),
    (512, 512, 64, 64, 64),
    (512, 512, 64, 128, 128),
]
for M, N, K, BM, BN in CASES:
    try:
        d, ok = run(M, N, K, BM, BN)
        print(f"M={M} N={N} K={K} BM={BM} BN={BN} "
              f"grid=({M//BM},{N//BN}) maxdiff={d:.4f} ok={ok}")
    except Exception as e:  # noqa: BLE001
        print(f"M={M} N={N} K={K} BM={BM} BN={BN} EXC {type(e).__name__}: {e}")
