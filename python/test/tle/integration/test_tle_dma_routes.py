# Copyright 2025-     FlagOS Contributors
"""Ascend explicit DMA routes (``tile.dma``).

The unified ``tle.dsa.copy`` covers GM<->UB.  This test exercises the explicit
on-chip routes added for the TLA-compatible DMA surface: UB->L1 and L1->UB.
"""

import pytest
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton.experimental.tle import scope as tle_scope

from .._dsa_backend import get_dsa_backend

torch = pytest.importorskip("torch")

BACKEND, DEVICE, _ = get_dsa_backend()
IS_ASCEND = BACKEND in ("npu", "ascend")

pytestmark = pytest.mark.skipif(not IS_ASCEND, reason="explicit DMA routes are Ascend-only")


@triton.jit
def _ub_l1_roundtrip(X, O, BLOCK: tl.constexpr, SPACE_UB: tl.constexpr, SPACE_L1: tl.constexpr):
    pid = tl.program_id(0)
    ub0 = tle.dsa.alloc((BLOCK,), tl.float32, SPACE_UB)
    l1 = tle.dsa.alloc((BLOCK,), tl.float32, SPACE_L1)
    ub1 = tle.dsa.alloc((BLOCK,), tl.float32, SPACE_UB)
    ub2 = tle.dsa.alloc((BLOCK,), tl.float32, SPACE_UB)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tle.dsa.copy(X + offs, ub0, [BLOCK])
    with tle_scope(core_mode="vector"):
        tle.dsa.copy_ub_to_l1(ub0, l1)
        tle.dsa.copy_l1_to_ub(l1, ub1)
    tle.vstore(ub2, tle.vload(ub1))
    tle.dsa.copy(ub2, O + offs, [BLOCK])


@pytest.mark.xfail(
    reason="UB->L1->UB lowering is implemented; the following UB->GM store hits a "
    "downstream hivm.store alias limitation in this composition",
    strict=False,
)
def test_ub_l1_roundtrip():
    n = 16 * 16 * 2
    torch.manual_seed(0)
    x = torch.randn(n, device=DEVICE, dtype=torch.float32)
    out = torch.empty_like(x)
    _ub_l1_roundtrip[(2, )](x, out, BLOCK=256, SPACE_UB=tle.dsa.ascend.UB, SPACE_L1=tle.dsa.ascend.L1)
    torch.testing.assert_close(out, x, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
