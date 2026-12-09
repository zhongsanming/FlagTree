# Copyright 2025-     FlagOS Contributors
"""Ascend SIMD register-tier primitives (tle.vload / tle.vstore / tle.vop).

Two complementary views are covered:

* the tensor view: ``tle.vload`` returns a Triton tensor and stock arithmetic
  is used;
* the register view: ``tle.vload_vreg`` returns a ``tle.vreg`` and the
  ``tle.vadd``/``tle.vmul``/... wrappers emit ``tile.vop``.
"""

import pytest
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton.experimental.tle import scope as tle_scope

from .._dsa_backend import get_dsa_backend

torch = pytest.importorskip("torch")

BACKEND, DEVICE, SPACE = get_dsa_backend()
IS_ASCEND = BACKEND in ("npu", "ascend")

pytestmark = pytest.mark.skipif(not IS_ASCEND, reason="SIMD register tier is Ascend-only")


@triton.jit
def _tensor_view_kernel(X, O, BLOCK: tl.constexpr, SPACE: tl.constexpr):
    pid = tl.program_id(0)
    src = tle.dsa.alloc((BLOCK, ), tl.float32, SPACE)
    dst = tle.dsa.alloc((BLOCK, ), tl.float32, SPACE)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tle.dsa.copy(X + offs, src, [BLOCK])
    a = tle.vload(src)
    b = a * 2.0 + 1.0
    tle.vstore(dst, b)
    tle.dsa.copy(dst, O + offs, [BLOCK])


@triton.jit
def _vreg_kernel(X, O, BLOCK: tl.constexpr, TILE: tl.constexpr, SPACE: tl.constexpr):
    pid = tl.program_id(0)
    src = tle.dsa.alloc((BLOCK, ), tl.float32, SPACE)
    dst = tle.dsa.alloc((BLOCK, ), tl.float32, SPACE)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tle.dsa.copy(X + offs, src, [BLOCK])
    for off in tl.static_range(0, BLOCK, TILE):
        s = tle.dsa.subview(src, (off, ), (TILE, ), (1, ))
        d = tle.dsa.subview(dst, (off, ), (TILE, ), (1, ))
        with tle.simd_scope():
            a = tle.vload_vreg(s)
            b = tle.vmul(a, a)
            c = tle.vadds(b, 3)
            tle.vstore(d, c)
    tle.dsa.copy(dst, O + offs, [BLOCK])


@pytest.mark.parametrize("block", [256])
def test_tensor_view(block):
    n = 1024
    torch.manual_seed(0)
    x = torch.randn(n, device=DEVICE, dtype=torch.float32)
    out = torch.empty_like(x)
    _tensor_view_kernel[(n // block, )](x, out, BLOCK=block, SPACE=SPACE)
    torch.testing.assert_close(out, x * 2.0 + 1.0, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("block,tile", [(256, 64)])
def test_vreg(block, tile):
    n = 1024
    torch.manual_seed(0)
    x = torch.randn(n, device=DEVICE, dtype=torch.float32)
    out = torch.empty_like(x)
    _vreg_kernel[(n // block, )](x, out, BLOCK=block, TILE=tile, SPACE=SPACE)
    torch.testing.assert_close(out, x * x + 3.0, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])


@triton.jit
def _vreg_scope_call_kernel(X, O, BLOCK: tl.constexpr, TILE: tl.constexpr, SPACE: tl.constexpr):
    pid = tl.program_id(0)
    src = tle.dsa.alloc((BLOCK, ), tl.float32, SPACE)
    dst = tle.dsa.alloc((BLOCK, ), tl.float32, SPACE)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tle.dsa.copy(X + offs, src, [BLOCK])
    tle.dsa.copy(src, dst, [BLOCK])
    with tle_scope("simd"):
        a = tle.vload_vreg(tle.dsa.subview(src, (0, ), (TILE, ), (1, )))
        b = tle.vmax(a, a)
        tle.vstore(tle.dsa.subview(dst, (0, ), (TILE, ), (1, )), b)
    tle.dsa.copy(dst, O + offs, [BLOCK])


def test_vreg_scope_call():
    n = 1024
    block, tile = 256, 64
    torch.manual_seed(0)
    x = torch.randn(n, device=DEVICE, dtype=torch.float32)
    out = torch.empty_like(x)
    _vreg_scope_call_kernel[(n // block, )](x, out, BLOCK=block, TILE=tile, SPACE=SPACE)
    torch.testing.assert_close(out, x, atol=1e-6, rtol=1e-6)
