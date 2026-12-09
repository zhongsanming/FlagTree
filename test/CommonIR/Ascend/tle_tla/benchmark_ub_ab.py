"""A/B: UB path with and without the vector epilogue."""

import os
import time

import torch
import torch_npu
import triton
import triton.language as tl
import triton.experimental.tle as tle
from triton.experimental.tle.language.dsa.ascend import L1, L0C, UB
from triton.experimental.tle.language.dsa import (
    tile_alloc,
    tile_cube_launch,
    tile_cube_wait,
    tile_to_tensor,
    tile_store,
)


@triton.jit
def fused_ub(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
             EPI: tl.constexpr, AS_L1: tl.constexpr, AS_L0C: tl.constexpr,
             AS_UB: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    a_l1 = tile_alloc([BM, BK], A.dtype.element_ty, AS_L1)
    b_l1 = tile_alloc([BK, BN], A.dtype.element_ty, AS_L1)
    acc = tile_alloc([BM, BN], tl.float32, AS_L0C)
    c_ub = tile_alloc([BM, BN], C.dtype.element_ty, AS_UB)
    tile_cube_launch(A, B, acc, a_l1, b_l1, c_ub,
                     init=True,
                     a_offset=pid_m * BM * K,
                     b_offset=pid_n * BN,
                     c_offset=0,
                     lda=K, ldb=N, ldc=BN)
    tile_cube_wait()
    t = tile_to_tensor(c_ub, writable=False)
    if EPI:
        t = (t.to(tl.float32) * 2.0 + 1.0)
        t = tl.maximum(t, 0.0).to(C.dtype.element_ty)
    c_view = tle.make_tensor_view(C, (M, N), (N, 1), tile=(BM, BN))
    tile_store(c_view, t, [pid_m, pid_n])


def bench(launch, iters=50):
    launch()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        launch()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters


SZ = int(os.environ.get("SZ", "512"))
TILE = int(os.environ.get("TILE", "64"))
M = N = SZ
K = int(os.environ.get("KZ", str(TILE)))
BM = BN = BK = TILE
A = torch.randn((M, K), dtype=torch.float16, device="npu")
B = torch.randn((K, N), dtype=torch.float16, device="npu")
C0 = torch.empty((M, N), dtype=torch.float16, device="npu")
C1 = torch.empty((M, N), dtype=torch.float16, device="npu")
grid = (M // BM, N // BN)
f0 = lambda: fused_ub[grid](A, B, C0, M, N, K, BM, BN, BK, 0, L1, L0C, UB)
f1 = lambda: fused_ub[grid](A, B, C1, M, N, K, BM, BN, BK, 1, L1, L0C, UB)
f0(); f1(); torch.npu.synchronize()
t0 = bench(f0)
t1 = bench(f1)
flops = 2.0 * M * N * K
print(f"ub no-epi {t0*1e6:.1f} us {flops/t0/1e12:.3f} TFLOPS")
print(f"ub epi    {t1*1e6:.1f} us {flops/t1/1e12:.3f} TFLOPS")
print(f"epi cost  {(t1-t0)*1e6:.1f} us ({t1/t0:.3f}x)")
