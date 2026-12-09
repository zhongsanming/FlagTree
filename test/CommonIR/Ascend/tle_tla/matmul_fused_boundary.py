"""Boundary shapes on the fused Cube path (M/N and K extents).

    python matmul_fused_boundary.py
"""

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
)


@triton.jit
def fused_gm(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr,
             AS_L1: tl.constexpr, AS_L0C: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    a_l1 = tile_alloc([BM, K], A.dtype.element_ty, AS_L1)
    b_l1 = tile_alloc([K, BN], B.dtype.element_ty, AS_L1)
    acc = tile_alloc([BM, BN], tl.float32, AS_L0C)
    tile_cube_launch(A, B, acc, a_l1, b_l1, C, init=True,
                     a_offset=pid_m * BM * K,
                     b_offset=pid_n * BN,
                     c_offset=pid_m * BM * N + pid_n * BN,
                     lda=K, ldb=N, ldc=N,
                     m_size=M, n_size=N, k_size=K)
    tile_cube_wait()


@triton.jit
def fused_kloop(A, B, C, M: tl.constexpr, N: tl.constexpr, K,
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
        tile_cube_launch(A, B, acc, sa, sb, c_ub, init=(k == 0),
                         a_offset=pid_m * BM * K + k,
                         b_offset=k * N + pid_n * BN,
                         c_offset=0, lda=K, ldb=N, ldc=BN,
                         m_size=M, n_size=N, k_size=K)
    tile_cube_wait()
    t = tile_to_tensor(c_ub, writable=False)
    c_view = tle.make_tensor_view(C, (M, N), (N, 1), tile=(BM, BN))
    tile_store(c_view, t, [pid_m, pid_n])


def run_gm(M, N, K, BM, BN):
    A = torch.randn((M, K), dtype=torch.float16, device="npu")
    B = torch.randn((K, N), dtype=torch.float16, device="npu")
    C = torch.empty((M, N), dtype=torch.float16, device="npu")
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    fused_gm[grid](A, B, C, M, N, K, BM, BN, L1, L0C)
    torch.npu.synchronize()
    ref = A.float() @ B.float()
    ok = bool(torch.allclose(C.float(), ref, atol=0.6, rtol=1e-2))
    print(f"gm   M={M} N={N} K={K} grid={grid} "
          f"maxdiff {(C.float() - ref).abs().max().item():.4f} ok={ok}")


def run_k(M, N, K, BM, BN, BK):
    A = torch.randn((M, K), dtype=torch.float16, device="npu")
    B = torch.randn((K, N), dtype=torch.float16, device="npu")
    C = torch.empty((M, N), dtype=torch.float16, device="npu")
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    fused_kloop[grid](A, B, C, M, N, K, BM, BN, BK, L1, L0C, UB)
    torch.npu.synchronize()
    ref = A.float() @ B.float()
    ok = bool(torch.allclose(C.float(), ref, atol=0.6, rtol=1e-2))
    print(f"kloop M={M} N={N} K={K} grid={grid} "
          f"maxdiff {(C.float() - ref).abs().max().item():.4f} ok={ok}")


run_gm(130, 130, 64, 64, 64)
run_gm(128, 128, 64, 64, 64)
run_k(64, 64, 70, 64, 64, 64)
run_k(64, 64, 128, 64, 64, 64)
run_k(130, 130, 130, 64, 64, 64)
