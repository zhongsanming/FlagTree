import torch
import torch_npu
import triton
import triton.language as tl
import triton.experimental.tle as tle
import triton.language.extra.cann.extension as extension

@triton.jit
def matmul_kernel(A, B, C, M, N, K,
                  stride_am, stride_ak, stride_bk, stride_bn,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    SUB: tl.constexpr = BM // 2
    c_view = tle.make_tensor_view(C, (M, N), (N, 1), tile=(SUB, BN))
    offs_am = pid_m * BM + tl.arange(0, BM)
    offs_bn = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    a_ptrs_base = A + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs_base = B + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    msk_m = offs_am < M
    msk_n = offs_bn < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs_base + k * BK * stride_ak,
                    mask=msk_m[:, None] & (offs_k[None, :] < K - k * BK), other=0.0)
        b = tl.load(b_ptrs_base + k * BK * stride_bk,
                    mask=msk_n[None, :] & (offs_k[:, None] < K - k * BK), other=0.0)
        acc = tl.dot(a, b, acc)
    for s in tl.static_range(2):
        sub = extension.extract_slice(acc, (s * SUB, 0), (SUB, BN), (1, 1))
        tle.tile_store(c_view, sub.to(tl.float16), [pid_m * 2 + s, pid_n])

M = N = K = 512
BM = BN = BK = 128
A = torch.randn((M, K), dtype=torch.float16, device="npu")
B = torch.randn((K, N), dtype=torch.float16, device="npu")
C = torch.empty((M, N), dtype=torch.float16, device="npu")
grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
matmul_kernel[grid](A, B, C, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1), BM, BN, BK)
torch.npu.synchronize()
ref = (A.float() @ B.float()).to(torch.float16)
print("maxdiff", (C.float() - ref.float()).abs().max().item())
print("allclose", bool(torch.allclose(C.float(), ref.float(), atol=0.5, rtol=1e-2)))
