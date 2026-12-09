"""Doc-style decomposed TLE matmul: tile_pool + tile_load_l1 + tile_mmad +
tile_fixpipe, with a runtime clear_accum K loop.

    SZ=128 KZ=128 python matmul_decomposed.py
    DTYPE=bf16 SZ=256 KZ=512 python matmul_decomposed.py
"""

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
    t = (t * 2.0).to(C.dtype.element_ty)
    c_view = tle.make_tensor_view(C, (M, N), (N, 1), tile=(BM, BN))
    tile_store(c_view, t, [pid_m, pid_n])


DTYPES = {"f16": torch.float16, "bf16": torch.bfloat16}

SZ = int(os.environ.get("SZ", "128"))
TILE = int(os.environ.get("TILE", "64"))
BK = int(os.environ.get("BKZ", str(TILE)))
K = int(os.environ.get("KZ", "128"))
DTYPE = os.environ.get("DTYPE", "f16")
dtype = DTYPES[DTYPE]
M = N = SZ
BM = BN = TILE
A = torch.randn((M, K), dtype=dtype, device="npu")
B = torch.randn((K, N), dtype=dtype, device="npu")
C = torch.empty((M, N), dtype=dtype, device="npu")
kernel[(M // BM, N // BN)](A, B, C, M, N, K, BM, BN, BK, L1, L0C, UB)
torch.npu.synchronize()
ref = ((A.float() @ B.float()) * 2.0).to(dtype)
print("maxdiff", (C.float() - ref.float()).abs().max().item())
tol = 0.5 if DTYPE == "f16" else 2.0
print("allclose", bool(torch.allclose(C.float(), ref.float(), atol=tol, rtol=1e-2)))
