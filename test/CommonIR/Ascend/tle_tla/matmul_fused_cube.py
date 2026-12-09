"""Fused TLE Cube matmul: nd2nz GM->L1, MMAD, Fixpipe L0C->GM.

This exercises the fused `tile_cube_launch` semantics:
  a/b = GM inputs, stage_a/stage_b = L1 buffers, acc = L0C, dst = GM output.

Run with the stock CANN device compiler:

    TRITON_ASCEND_BISHENGIR=system python matmul_fused_cube.py

The bundled (custom) bishengir build currently miscompiles this kernel into a
`set_mte2_nz_para` scalar-instruction fault, while the stock CANN compiler
produces correct results (`allclose True` for 64/128/256).
"""

import os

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
def mmad_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                AS_L1: tl.constexpr, AS_L0C: tl.constexpr):
    # Address spaces are passed as constexpr args: the Triton JIT re-creates
    # the module-level address-space objects between compile and launch, which
    # trips its "global changed" check if they are referenced directly.
    a_l1 = tile_alloc([BM, BK], A.dtype.element_ty, AS_L1)
    b_l1 = tile_alloc([BK, BN], B.dtype.element_ty, AS_L1)
    acc = tile_alloc([BM, BN], tl.float32, AS_L0C)
    tile_cube_launch(A, B, acc, a_l1, b_l1, C,
                     transpose_a=False, transpose_b=False,
                     init=True, mma="")
    tile_cube_wait()


SZ = int(os.environ.get("SZ", "128"))
M = N = K = SZ
BM = BN = BK = SZ
A = torch.randn((M, K), dtype=torch.float16, device="npu")
B = torch.randn((K, N), dtype=torch.float16, device="npu")
C = torch.empty((M, N), dtype=torch.float16, device="npu")
mmad_kernel[(1,)](A, B, C, M, N, K, BM, BN, BK, L1, L0C)
torch.npu.synchronize()
ref = (A.float() @ B.float()).to(torch.float16)
print("maxdiff", (C.float() - ref.float()).abs().max().item())
print("allclose", bool(torch.allclose(C.float(), ref.float(), atol=0.5, rtol=1e-2)))
