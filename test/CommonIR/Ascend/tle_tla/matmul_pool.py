"""Doc-style K loop: double-buffered L1 (2 stages) + runtime clear_accum.

    SZ=128 KZ=128 python matmul_pool.py
    DTYPE=bf16 SZ=256 KZ=512 python matmul_pool.py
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
    tile_cube_launch,
    tile_cube_wait,
    tile_subview,
    tile_to_tensor,
    tile_store,
)


@triton.jit
def kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K,
           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
           AS_L1: tl.constexpr, AS_L0C: tl.constexpr, AS_UB: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    a_l1 = tile_alloc([2 * BM, BK], A.dtype.element_ty, AS_L1)
    b_l1 = tile_alloc([2 * BK, BN], A.dtype.element_ty, AS_L1)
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
    t = (t * 2.0).to(C.dtype.element_ty)
    c_view = tle.make_tensor_view(C, (M, N), (N, 1), tile=(BM, BN))
    tile_store(c_view, t, [pid_m, pid_n])


DTYPES = {"f16": torch.float16, "bf16": torch.bfloat16}

SZ = int(os.environ.get("SZ", "128"))
TILE = int(os.environ.get("TILE", "64"))
K = int(os.environ.get("KZ", "128"))
DTYPE = os.environ.get("DTYPE", "f16")
dtype = DTYPES[DTYPE]
M = N = SZ
BM = BN = BK = TILE
A = torch.randn((M, K), dtype=dtype, device="npu")
B = torch.randn((K, N), dtype=dtype, device="npu")
C = torch.empty((M, N), dtype=dtype, device="npu")
kernel[(M // BM, N // BN)](A, B, C, M, N, K, BM, BN, BK, L1, L0C, UB)
torch.npu.synchronize()
ref = ((A.float() @ B.float()) * 2.0).to(dtype)
print("maxdiff", (C.float() - ref.float()).abs().max().item())
tol = 0.5 if DTYPE == "f16" else 2.0
print("allclose", bool(torch.allclose(C.float(), ref.float(), atol=tol, rtol=1e-2)))
