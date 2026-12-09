"""Document-style element-index loads via make_strided_view (traversal 1)."""

import os

import torch
import torch_npu
import triton
import triton.language as tl
import triton.experimental.tle as tle
from triton.experimental.tle.language.dsa.ascend import L1, L0C, UB
from triton.experimental.tle.language.dsa import (
    tile_alloc,
    tile_to_tensor,
    tile_store,
    tile_pool,
    tile_load_l1,
    tile_mmad,
    tile_fixpipe,
)


@triton.jit
def kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K,
           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
           AS_L1: tl.constexpr, AS_L0C: tl.constexpr, AS_UB: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    a_view = tle.make_strided_view(A, (M, K), (K, 1), tile=(BM, BK),
                                   traversal=(1, 1))
    b_view = tle.make_strided_view(B, (K, N), (N, 1), tile=(BK, BN),
                                   traversal=(1, 1))
    a_pool = tile_pool([([BM, BK], A.dtype.element_ty, AS_L1)], stages=2)
    b_pool = tile_pool([([BK, BN], B.dtype.element_ty, AS_L1)], stages=2)
    acc = tile_alloc([BM, BN], tl.float32, AS_L0C)
    c_ub = tile_alloc([BM, BN], C.dtype.element_ty, AS_UB)
    sa = a_pool.stage(0).get(0)
    sb = b_pool.stage(0).get(0)
    tile_load_l1(a_view, [pid_m * BM, 0], out=sa)
    tile_load_l1(b_view, [0, pid_n * BN], out=sb)
    acc_t = tile_mmad(sa, sb, acc, clear_accum=True,
                      real_m=BM, real_k=BK, real_n=BN)
    for k in range(BK, K, BK):
        st = (k // BK) % 2
        sa = a_pool.stage(st).get(0)
        sb = b_pool.stage(st).get(0)
        tile_load_l1(a_view, [pid_m * BM, k], out=sa)
        tile_load_l1(b_view, [k, pid_n * BN], out=sb)
        acc_t = tile_mmad(sa, sb, acc_t, clear_accum=False,
                          real_m=BM, real_k=BK, real_n=BN)
    tile_fixpipe(acc_t, c_ub)
    t = tile_to_tensor(c_ub, writable=False)
    c_view = tle.make_tensor_view(C, (M, N), (N, 1), tile=(BM, BN))
    tile_store(c_view, t, [pid_m, pid_n])


SZ = int(os.environ.get("SZ", "128"))
K = int(os.environ.get("KZ", "512"))
TILE = int(os.environ.get("TILE", "64"))
M = N = SZ
BM = BN = BK = TILE
A = torch.randn((M, K), dtype=torch.float16, device="npu")
B = torch.randn((K, N), dtype=torch.float16, device="npu")
C = torch.empty((M, N), dtype=torch.float16, device="npu")
grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
kernel[grid](A, B, C, M, N, K, BM, BN, BK, L1, L0C, UB)
torch.npu.synchronize()
ref = A.float() @ B.float()
print(f"M={M} N={N} K={K} grid={grid}")
print("maxdiff", (C.float() - ref).abs().max().item())
print("allclose", bool(torch.allclose(C.float(), ref, atol=0.6, rtol=1e-2)))
