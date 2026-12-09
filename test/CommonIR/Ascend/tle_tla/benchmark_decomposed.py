"""Benchmark decomposed vs fused vs vendor TLE matmul at 512^3.

    SZ=512 KZ=512 TILE=64 python benchmark_decomposed.py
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
    tile_subview,
    tile_to_tensor,
    tile_store,
    tile_pool,
    tile_load_l1,
    tile_mmad,
    tile_fixpipe,
)


@triton.jit
def decomposed_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                      AS_L1: tl.constexpr, AS_L0C: tl.constexpr,
                      AS_UB: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    a_view = tle.make_tensor_view(A, (M, K), (K, 1), tile=(BM, BK))
    b_view = tle.make_tensor_view(B, (K, N), (N, 1), tile=(BK, BN))
    a_pool = tile_pool([([BM, BK], A.dtype.element_ty, AS_L1)], stages=2)
    b_pool = tile_pool([([BK, BN], B.dtype.element_ty, AS_L1)], stages=2)
    acc = tile_alloc([BM, BN], tl.float32, AS_L0C)
    c_ub = tile_alloc([BM, BN], C.dtype.element_ty, AS_UB)
    sa = a_pool.stage(0).get(0)
    sb = b_pool.stage(0).get(0)
    tile_load_l1(a_view, [pid_m, 0], out=sa)
    tile_load_l1(b_view, [0, pid_n], out=sb)
    acc_t = tile_mmad(sa, sb, acc, clear_accum=True,
                      real_m=BM, real_k=BK, real_n=BN)
    for k in range(BK, K, BK):
        st = (k // BK) % 2
        sa = a_pool.stage(st).get(0)
        sb = b_pool.stage(st).get(0)
        tile_load_l1(a_view, [pid_m, k // BK], out=sa)
        tile_load_l1(b_view, [k // BK, pid_n], out=sb)
        acc_t = tile_mmad(sa, sb, acc_t, clear_accum=False,
                          real_m=BM, real_k=BK, real_n=BN)
    tile_fixpipe(acc_t, c_ub)
    t = tile_to_tensor(c_ub, writable=False)
    c_view = tle.make_tensor_view(C, (M, N), (N, 1), tile=(BM, BN))
    tile_store(c_view, t, [pid_m, pid_n])


@triton.jit
def fused_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                 AS_L1: tl.constexpr, AS_L0C: tl.constexpr,
                 AS_UB: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    a_l1 = tile_alloc([2 * BM, BK], A.dtype.element_ty, AS_L1)
    b_l1 = tile_alloc([2 * BK, BN], B.dtype.element_ty, AS_L1)
    acc = tile_alloc([BM, BN], tl.float32, AS_L0C)
    c_ub = tile_alloc([BM, BN], C.dtype.element_ty, AS_UB)
    for k in range(0, K, BK):
        st = (k // BK) % 2
        sa = tile_subview(a_l1, [st * BM, 0], [BM, BK], [1, 1])
        sb = tile_subview(b_l1, [st * BK, 0], [BK, BN], [1, 1])
        tile_cube_launch(A, B, acc, sa, sb, c_ub,
                         init=(k == 0),
                         a_offset=pid_m * BM * K + k,
                         b_offset=k * N + pid_n * BN,
                         c_offset=0,
                         lda=K, ldb=N, ldc=BN)
    tile_cube_wait()
    t = tile_to_tensor(c_ub, writable=False)
    c_view = tle.make_tensor_view(C, (M, N), (N, 1), tile=(BM, BN))
    tile_store(c_view, t, [pid_m, pid_n])


@triton.jit
def vendor_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    c_view = tle.make_tensor_view(C, (M, N), (N, 1), tile=(BM, BN))
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a_ptr = tl.make_block_ptr(A, (M, K), (K, 1), (pid_m * BM, k), (BM, BK), (1, 0))
        b_ptr = tl.make_block_ptr(B, (K, N), (N, 1), (k, pid_n * BN), (BK, BN), (1, 0))
        acc = tl.dot(tl.load(a_ptr), tl.load(b_ptr), acc, out_dtype=tl.float32)
    tle.tile_store(c_view, acc.to(C.dtype.element_ty), [pid_m, pid_n])


def bench(launch, iters=50):
    launch()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        launch()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters


SZ = int(os.environ.get("SZ", "512"))
KZ = int(os.environ.get("KZ", "512"))
TILE = int(os.environ.get("TILE", "64"))
BK = int(os.environ.get("BKZ", str(TILE)))
M = N = SZ
K = KZ
BM = BN = TILE
A = torch.randn((M, K), dtype=torch.float16, device="npu")
B = torch.randn((K, N), dtype=torch.float16, device="npu")
C0 = torch.empty((M, N), dtype=torch.float16, device="npu")
C1 = torch.empty((M, N), dtype=torch.float16, device="npu")
C2 = torch.empty((M, N), dtype=torch.float16, device="npu")

grid = (M // BM, N // BN)
dec = lambda: decomposed_kernel[grid](A, B, C0, M, N, K, BM, BN, BK, L1, L0C, UB)
fus = lambda: fused_kernel[grid](A, B, C1, M, N, K, BM, BN, BK, L1, L0C, UB)
ven = lambda: vendor_kernel[grid](A, B, C2, M, N, K, BM, BN, BK)

dec(); fus(); ven()
torch.npu.synchronize()
ref = A.float() @ B.float()
for name, C in [("decomposed", C0), ("fused", C1), ("vendor", C2)]:
    print(f"{name:11s} maxdiff {(C.float() - ref).abs().max().item():.6f}")

flops = 2.0 * M * N * K
for name, fn in [("decomposed", dec), ("fused", fus), ("vendor", ven)]:
    t = bench(fn)
    print(f"{name:11s} {t*1e6:6.1f} us  {flops/t/1e12:.3f} TFLOPS")
