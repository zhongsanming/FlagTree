# Copyright 2025-     FlagOS Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of this software and associated documentation files
# (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge,
# publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
# IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
# CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
# TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""TLE SIMD primitives (Ascend vector-register tier).

This module is the first implementation of the register-level tier described in
``TLE_TLA原语兼容.md``.  It deliberately exposes two interchangeable views of a
vector load:

* the *tensor* view (default): ``vload`` materialises the UB subview as a
  regular Triton tensor via ``tile.to_tensor``.  Stock Triton arithmetic
  (``+``, ``*``, ``tl.maximum`` ...) then operates on it, matching the design
  document's ``a = tle.vload(x_tile); c = a + b`` example.
* the *register* view: ``vload(..., as_tensor=False)`` (or ``vload_vreg``)
  emits ``tile.vload`` and returns a :class:`vreg`.  Register arithmetic is
  available through the ``vadd``/``vmul``/... wrappers, which emit
  ``tile.vop`` and lower to AVE vector instructions.

Both views store through ``vstore``; it accepts either a tensor or a vreg.
"""

from __future__ import annotations

from typing import Optional

import triton.language as tl
from triton.language.core import _unwrap_if_constexpr, base_type, base_value, builtin

__all__ = [
    "vreg",
    "vreg_type",
    "vload",
    "vload_vreg",
    "vstore",
    "vadd",
    "vsub",
    "vmul",
    "vdiv",
    "vmax",
    "vmin",
    "vand",
    "vor",
    "vxor",
    "vabs",
    "vneg",
    "vnot",
    "vrelu",
    "vsqrt",
    "vadds",
    "vmuls",
    "vmaxs",
    "vmins",
]

# A full vector register is 2048 bits on the current AVE targets.  64-bit
# elements use the 4096-bit pair-register form, matching the TLA frontend.
_VL_BITS = 2048


def _default_lanes(element_ty: tl.dtype) -> int:
    bits = element_ty.primitive_bitwidth
    if bits == 64:
        return 2 * _VL_BITS // 64
    return _VL_BITS // bits


class vreg_type(base_type):
    """Frontend type of a ``!tile.vreg`` value."""

    def __init__(self, lanes: int, element_ty: tl.dtype):
        self.lanes = int(lanes)
        self.element_ty = element_ty
        self.name = f"vreg<{self.lanes}x{element_ty}>"

    def to_ir(self, builder):
        return builder.tile_get_vreg_type(self.lanes, self.element_ty.to_ir(builder))

    def __eq__(self, other) -> bool:
        return isinstance(other, vreg_type) and self.lanes == other.lanes and self.element_ty == other.element_ty

    def __hash__(self) -> int:
        return hash((self.lanes, self.element_ty))

    def __str__(self) -> str:
        return self.name

    def __repr__(self) -> str:
        return self.name

    def mangle(self) -> str:
        return f"V{self.lanes}_{self.element_ty.mangle()}"

    def _flatten_ir_types(self, builder, out) -> None:
        out.append(self.to_ir(builder))

    def _unflatten_ir(self, handles, cursor):
        return vreg(handles[cursor], self), cursor + 1


class vreg(base_value):
    """A value held in the vector register file."""

    def __init__(self, handle, type: vreg_type):
        self.handle = handle
        self.type = type

    @property
    def dtype(self) -> tl.dtype:
        return self.type.element_ty

    @property
    def shape(self) -> tuple:
        return (self.type.lanes, )

    @property
    def lanes(self) -> int:
        return self.type.lanes

    def _flatten_ir(self, handles) -> None:
        handles.append(self.handle)

    def __repr__(self) -> str:
        return f"vreg<{self.type.lanes}x{self.type.element_ty}>"


def _require_buffer(value, name):
    from .dsa.ascend.types import buffer

    if not isinstance(value, buffer):
        raise TypeError(f"{name} must be a tle.dsa buffer (or subview), got {type(value).__name__}")
    return value


def _elem_ir_dtype(value: tl.dtype):
    return value


@builtin
def vload(src, offsets=None, *, dist="NORM", dtype=None, lanes=None, as_tensor=True, _semantic=None):
    """Load a UB buffer (or subview) into the vector register file.

    :param src: a UB ``tle.dsa`` buffer, usually a ``tle.dsa.subview`` result.
    :param offsets: reserved; pass a subview instead.
    :param dist: AVE load distribution (``NORM`` by default).
    :param dtype: result element type; defaults to the buffer element type.
    :param lanes: register lane count; defaults to a full register width.
    :param as_tensor: when ``True`` (default) return a Triton tensor; when
        ``False`` return a :class:`vreg`.
    """
    del offsets
    src = _require_buffer(src, "vload src")
    if as_tensor:
        from . import dsa

        return dsa.to_tensor(src, _semantic=_semantic)
    return _vload_vreg(src, dist=dist, dtype=dtype, lanes=lanes, _semantic=_semantic)


@builtin
def vload_vreg(src, offsets=None, *, dist="NORM", dtype=None, lanes=None, _semantic=None):
    """Load a UB buffer into a :class:`vreg` (``tile.vload``)."""
    del offsets
    src = _require_buffer(src, "vload_vreg src")
    return _vload_vreg(src, dist=dist, dtype=dtype, lanes=lanes, _semantic=_semantic)


def _vload_vreg(src, *, dist, dtype, lanes, _semantic):
    element_ty = src.type.element_ty if dtype is None else tl._unwrap_if_constexpr(dtype)
    lane_count = _default_lanes(element_ty) if lanes is None else int(_unwrap_if_constexpr(lanes))
    builder = _semantic.builder
    vreg_ir = builder.tile_get_vreg_type(lane_count, element_ty.to_ir(builder))
    handle = builder.create_tile_vload(src.handle, vreg_ir, str(_unwrap_if_constexpr(dist)))
    return vreg(handle, vreg_type(lane_count, element_ty))


@builtin
def vstore(dst, value, offsets=None, *, dist=None, mask=None, _semantic=None):
    """Store a tensor or :class:`vreg` into a UB buffer.

    :param dst: destination UB ``tle.dsa`` buffer (or subview).
    :param value: a Triton tensor (``tile.store_tensor`` path) or a :class:`vreg`
        (``tile.vstore`` path).
    :param dist: AVE store distribution for the register path; defaults to the
        element-width ``NORM_B*`` form.
    """
    del offsets
    dst = _require_buffer(dst, "vstore dst")
    builder = _semantic.builder
    if isinstance(value, vreg):
        dist_str = "" if dist is None else str(_unwrap_if_constexpr(dist))
        if mask is None:
            builder.create_tile_vstore(dst.handle, value.handle, dist_str)
        else:
            if not isinstance(mask, vreg):
                raise TypeError("vstore mask must be a vreg")
            builder.create_tile_vstore_mask(dst.handle, value.handle, mask.handle, dist_str)
        return None
    if isinstance(value, tl.tensor):
        builder.create_tile_store_tensor(value.handle, dst.handle)
        return None
    raise TypeError(f"vstore value must be a tl.tensor or vreg, got {type(value).__name__}")


def _binary(kind, lhs, rhs, _semantic):
    if not isinstance(lhs, vreg) or not isinstance(rhs, vreg):
        raise TypeError(f"{kind} operands must be vreg values")
    if lhs.type != rhs.type:
        raise ValueError(f"{kind} operand types differ: {lhs.type} vs {rhs.type}")
    builder = _semantic.builder
    handle = builder.create_tile_vop(kind, [lhs.handle, rhs.handle], lhs.type.to_ir(builder), None, "")
    return vreg(handle, lhs.type)


def _unary(kind, src, _semantic):
    if not isinstance(src, vreg):
        raise TypeError(f"{kind} operand must be a vreg")
    builder = _semantic.builder
    handle = builder.create_tile_vop(kind, [src.handle], src.type.to_ir(builder), None, "")
    return vreg(handle, src.type)


def _scalar(kind, src, scalar, _semantic):
    if not isinstance(src, vreg):
        raise TypeError(f"{kind} operand must be a vreg")
    scalar = _unwrap_if_constexpr(scalar)
    if not isinstance(scalar, int):
        raise TypeError(f"{kind} scalar must be a compile-time integer")
    builder = _semantic.builder
    handle = builder.create_tile_vop(kind, [src.handle], src.type.to_ir(builder), [scalar], "")
    return vreg(handle, src.type)


@builtin
def vadd(lhs, rhs, _semantic=None):
    return _binary("add", lhs, rhs, _semantic)


@builtin
def vsub(lhs, rhs, _semantic=None):
    return _binary("sub", lhs, rhs, _semantic)


@builtin
def vmul(lhs, rhs, _semantic=None):
    return _binary("mul", lhs, rhs, _semantic)


@builtin
def vdiv(lhs, rhs, _semantic=None):
    return _binary("div", lhs, rhs, _semantic)


@builtin
def vmax(lhs, rhs, _semantic=None):
    return _binary("max", lhs, rhs, _semantic)


@builtin
def vmin(lhs, rhs, _semantic=None):
    return _binary("min", lhs, rhs, _semantic)


@builtin
def vand(lhs, rhs, _semantic=None):
    return _binary("and", lhs, rhs, _semantic)


@builtin
def vor(lhs, rhs, _semantic=None):
    return _binary("or", lhs, rhs, _semantic)


@builtin
def vxor(lhs, rhs, _semantic=None):
    return _binary("xor", lhs, rhs, _semantic)


@builtin
def vabs(src, _semantic=None):
    return _unary("abs", src, _semantic)


@builtin
def vneg(src, _semantic=None):
    return _unary("neg", src, _semantic)


@builtin
def vnot(src, _semantic=None):
    return _unary("not", src, _semantic)


@builtin
def vrelu(src, _semantic=None):
    return _unary("relu", src, _semantic)


@builtin
def vsqrt(src, _semantic=None):
    return _unary("sqrt", src, _semantic)


@builtin
def vadds(src, scalar, _semantic=None):
    return _scalar("adds", src, scalar, _semantic)


@builtin
def vmuls(src, scalar, _semantic=None):
    return _scalar("muls", src, scalar, _semantic)


@builtin
def vmaxs(src, scalar, _semantic=None):
    return _scalar("maxs", src, scalar, _semantic)


@builtin
def vmins(src, scalar, _semantic=None):
    return _scalar("mins", src, scalar, _semantic)
