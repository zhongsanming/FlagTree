"""Benchmark the L0C->UB epilogue path against vendor tl.dot + epilogue.

Run: SZ=512 KZ=64 python benchmark_fused_ub.py
"""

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
             AS_L1: tl.constexpr, AS_L0C: tl.constexpr, AS_UB: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    a_l1 = tile_alloc([BM, BK], A.dtype.element_ty, AS_L1)
    b_l1 = tile_alloc([BK, BN], B.dtype.element_ty, AS_L1)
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
    t = (t * 2.0).to(C.dtype.element_ty)
    c_view = tle.make_tensor_view(C, (M, N), (N, 1), tile=(BM, BN))
    tile_store(c_view, t, [pid_m, pid_n])


@triton.jit
def vendor_epi(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    c_view = tle.make_tensor_view(C, (M, N), (N, 1), tile=(BM, BN))
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a_ptr = tl.make_block_ptr(A, (M, K), (K, 1), (pid_m * BM, k), (BM, BK), (1, 0))
        b_ptr = tl.make_block_ptr(B, (K, N), (N, 1), (k, pid_n * BN), (BK, BN), (1, 0))
        a = tl.load(a_ptr)
        b = tl.load(b_ptr)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
    tle.tile_store(c_view, (acc * 2.0).to(C.dtype.element_ty), [pid_m, pid_n])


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
C1 = torch.empty((M, N), dtype=torch.float16, device="npu")
C2 = torch.empty((M, N), dtype=torch.float16, device="npu")
ref = ((A.float() @ B.float()) * 2.0).to(torch.float16)
grid = (M // BM, N // BN)
fused = lambda: fused_ub[grid](A, B, C1, M, N, K, BM, BN, BK, L1, L0C, UB)
vendor = lambda: vendor_epi[grid](A, B, C2, M, N, K, BM, BN, BK)
fused()
vendor()
torch.npu.synchronize()
print("fused maxdiff", (C1.float() - ref.float()).abs().max().item())
print("vendor maxdiff", (C2.float() - ref.float()).abs().max().item())
tf = bench(fused)
tv = bench(vendor)
flops = 2.0 * M * N * K
print(f"fused-ub {tf*1e6:.1f} us {flops/tf/1e12:.3f} TFLOPS")
print(f"vendor   {tv*1e6:.1f} us {flops/tv/1e12:.3f} TFLOPS")
print(f"ratio    {tf/tv:.3f}")
