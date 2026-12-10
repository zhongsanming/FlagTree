"""Tile-size / leading-dimension sweep for the fused Cube matmul.

K is fixed to one BK=64 tile (the K-accumulation path is still parked).
Only BM=BN=64 is currently correct; 32/128 produce wrong results when
combined with BK=64 (see documents/tle_tla_evaluation.md).
Varies BM=BN over a small set and compares against the vendor tl.dot path.

    SZ=512 KZ=64 python sweep_fused_cube.py
"""

import os
import time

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
def fused_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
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
                         init=(k == 0),
                         a_offset=a_off, b_offset=b_off, c_offset=c_off,
                         lda=K, ldb=N, ldc=N,
                         skip_fixpipe=(k + BK < K))
    tile_cube_wait()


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
        a = tl.load(a_ptr)
        b = tl.load(b_ptr)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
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
KZ = int(os.environ.get("KZ", "64"))
M = N = SZ
K = KZ
A = torch.randn((M, K), dtype=torch.float16, device="npu")
B = torch.randn((K, N), dtype=torch.float16, device="npu")
ref = A.float() @ B.float()
flops = 2.0 * M * N * K

TILES = [int(x) for x in os.environ.get("TILES", "64").split(",")]
for TILE in TILES:
    BM = BN = TILE
    BK = 64
    if K != BK:
        continue
    C1 = torch.empty((M, N), dtype=torch.float16, device="npu")
    C2 = torch.empty((M, N), dtype=torch.float16, device="npu")
    grid = (M // BM, N // BN)
    fused = lambda: fused_kernel[grid](A, B, C1, M, N, K, BM, BN, BK, L1, L0C)
    vendor = lambda: vendor_kernel[grid](A, B, C2, M, N, K, BM, BN, BK)
    try:
        fused()
        vendor()
        torch.npu.synchronize()
        d1 = (C1.float() - ref).abs().max().item()
        d2 = (C2.float() - ref).abs().max().item()
        tf = bench(fused)
        tv = bench(vendor)
        print(f"tile={TILE:3d} grid={grid} fused={tf*1e6:7.1f}us {flops/tf/1e12:.3f}T "
              f"vendor={tv*1e6:7.1f}us {flops/tv/1e12:.3f}T ratio={tf/tv:.3f} "
              f"maxdiff fused/vendor={d1:.4g}/{d2:.4g}")
    except Exception as e:
        print(f"tile={TILE}: failed {type(e).__name__}: {e}")
