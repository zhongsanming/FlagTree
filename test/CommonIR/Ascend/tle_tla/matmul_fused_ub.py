"""Faithful L0C -> UB path with a vector epilogue.

Fused Cube: nd2nz GM->L1, MMAD into L0C, Fixpipe L0C->UB.
Then a vector epilogue on the UB tile and a TensorView store to GM.

Run: SZ=128 KZ=64 python matmul_fused_ub.py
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
    tile_to_tensor,
    tile_store,
)


@triton.jit
def kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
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


DTYPE = os.environ.get("DTYPE", "float16")
_TD = {"float16": torch.float16, "bfloat16": torch.bfloat16}[DTYPE]
SZ = int(os.environ.get("SZ", "128"))
TILE = int(os.environ.get("TILE", "64"))
M = N = SZ
K = int(os.environ.get("KZ", str(TILE)))
BM = BN = BK = TILE
A = torch.randn((M, K), dtype=_TD, device="npu")
B = torch.randn((K, N), dtype=_TD, device="npu")
C = torch.empty((M, N), dtype=_TD, device="npu")
kernel[(M // BM, N // BN)](A, B, C, M, N, K, BM, BN, BK, L1, L0C, UB)
torch.npu.synchronize()
ref = ((A.float() @ B.float()) * 2.0).to(torch.float16)
print("maxdiff", (C.float() - ref.float()).abs().max().item())
print("allclose", bool(torch.allclose(C.float(), ref.float(), atol=0.5, rtol=1e-2)))
