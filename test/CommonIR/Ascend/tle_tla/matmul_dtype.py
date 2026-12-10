"""Dtype coverage for the fused Cube path: f16 / bf16 / f32 / f32-acc-f16-out."""

import torch
import torch_npu
import triton
import triton.language as tl
from triton.experimental.tle.language.dsa.ascend import L1, L0C
from triton.experimental.tle.language.dsa import (
    tile_alloc,
    tile_cube_launch,
    tile_cube_wait,
)


@triton.jit
def fused(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
          AS_L1: tl.constexpr, AS_L0C: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    a_l1 = tile_alloc([BM, BK], A.dtype.element_ty, AS_L1)
    b_l1 = tile_alloc([BK, BN], B.dtype.element_ty, AS_L1)
    acc = tile_alloc([BM, BN], tl.float32, AS_L0C)
    tile_cube_launch(A, B, acc, a_l1, b_l1, C,
                     init=True,
                     a_offset=pid_m * BM * K,
                     b_offset=pid_n * BN,
                     c_offset=pid_m * BM * N + pid_n * BN,
                     lda=K, ldb=N, ldc=N)
    tile_cube_wait()


def run(name, dt, out_dt):
    M = N = 128
    K = 64
    BM = BN = BK = 64
    A = torch.randn((M, K), dtype=dt, device="npu")
    B = torch.randn((K, N), dtype=dt, device="npu")
    C = torch.empty((M, N), dtype=out_dt, device="npu")
    fused[(M // BM, N // BN)](A, B, C, M, N, K, BM, BN, BK, L1, L0C)
    torch.npu.synchronize()
    ref = A.float() @ B.float()
    d = (C.float() - ref).abs().max().item()
    ok = bool(torch.allclose(C.float(), ref, atol=0.6, rtol=1e-2))
    print(f"{name}: maxdiff={d:.5f} ok={ok}")


run("f16->f16", torch.float16, torch.float16)
run("bf16->bf16", torch.bfloat16, torch.bfloat16)
run("f16->f32", torch.float16, torch.float32)
run("bf16->f32", torch.bfloat16, torch.float32)
try:
    run("f32->f32", torch.float32, torch.float32)
except Exception as e:  # noqa: BLE001
    print("f32->f32 EXC", type(e).__name__, str(e)[:120])
