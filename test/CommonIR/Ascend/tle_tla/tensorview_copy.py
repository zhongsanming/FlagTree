import torch
import torch_npu
import triton
import triton.language as tl
import triton.experimental.tle as tle

@triton.jit
def copy_kernel(x_ptr, o_ptr, BLOCK: tl.constexpr):
    xv = tle.make_tensor_view(x_ptr, shape=[BLOCK], strides=[1])
    ov = tle.make_tensor_view(o_ptr, shape=[BLOCK], strides=[1])
    with tle.scope(core_mode="vector"):
        t = tle.tile_load(xv, [0], shape=[BLOCK])
        tle.tile_store(ov, t, [0], shape=[BLOCK])

x = torch.arange(256, device="npu", dtype=torch.float32)
o = torch.empty_like(x)
copy_kernel[(1,)](x, o, BLOCK=256)
torch.npu.synchronize()
print("equal", bool((x == o).all().item()))
