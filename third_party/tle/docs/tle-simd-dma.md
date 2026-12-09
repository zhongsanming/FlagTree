# TLE SIMD register tier and explicit DMA

This note records the first implementation of the TLA-compatible SIMD and DMA
surface described in `TLE_TLA原语兼容.md`.  The design keeps the foundation and
the primitives separate: everything below the `tle.*` API is expressed in the
shared CommonIR (`tile.*`) dialect, so a future foundation (for example a
different register type) can replace it without changing kernel code.

## Layers

```text
kernel            tle.vload / tle.vstore / tle.vadd / tle.simd_scope / tle.dsa.*
                         |
frontend          python/triton/experimental/tle/language/simd.py
                  python/triton/experimental/tle/language/dsa/ascend/compat.py
                         |
staged IR         tile.vload / tile.vstore / tile.vop / tile.simd_scope
(CommonIR/flir)   tile.dma (unified explicit DMA route)
                         |
Ascend lowering   third_party/ascend/lib/CommonIRToHIVM
                         |
hardware IR       hivm.hir.load/store/copy/l12ub/l12l0/l12bt/nd2nz/fixpipe
                  ave.hir.vload/masked_store/vmul/vadds/...
```

The staged IR is the `!tile.buf` / `!tile.vreg` form shown in the design
document.  On Ascend a `!tile.vreg` becomes a builtin `vector<lanes x T>` value
and the `tile.*` operations become AVE (`ave.hir.*`) instructions.

## SIMD load/store

Two interchangeable views are exposed:

| API | Result | Staged IR | Use |
| --- | --- | --- | --- |
| `tle.vload(buf)` | `tl.tensor` | `tile.to_tensor` | stock Triton arithmetic |
| `tle.vload_vreg(buf)` / `tle.simd.vload` | `tle.vreg` | `tile.vload` | explicit register arithmetic |
| `tle.vstore(buf, tensor)` | - | `tile.store_tensor` | tensor view |
| `tle.vstore(buf, vreg)` | - | `tile.vstore` | register view |

`tle.vload` defaults to the tensor view, matching the design document's
`a = tle.vload(x_tile); c = a + b` example.  The register view is opt-in.

`tle.simd_scope()` (or `tle.scope("simd")`) marks the region that lowers to a
`scope.scope` carrying the HIVM SIMD vector-function markers
(`hivm.vf_mode<SIMD>`, `hivm.func_core_type<AIV>`, `outline`, ...).

A full register is 2048 bits; 64-bit elements use the 4096-bit pair-register
form, matching the TLA frontend.

## SIMD arithmetic

The baseline is stock Triton arithmetic on the tensor view.  For the register
view the following thin wrappers emit `tile.vop` and lower to AVE:

```text
vadd vsub vmul vdiv vmax vmin vand vor vxor
vabs vneg vnot vrelu vsqrt
vadds vmuls vmaxs vmins
```

`tile.vop` carries a stable `kind` mnemonic and optional `scalar_imms`, so the
same op can be extended (shifts, compares, ...) without new IR.

## Explicit DMA

`tle.dsa.copy` remains the unified entry point.  Passing `params=` selects an
explicit route inferred from the operand memory spaces; the named helpers are
thin wrappers around `tile.dma`:

| Helper | Route | Ascend op |
| --- | --- | --- |
| `load_gm_to_ub` | `gm2ub` | `hivm.hir.load` |
| `store_ub_to_gm` | `ub2gm` | `hivm.hir.store` |
| `load_gm_to_l1` | `gm2l1` | `hivm.hir.nd2nz` |
| `load_gm_to_l1_mx_scale` | `gm2l1_mx` | `hivm.hir.load_scale` |
| `copy_ub_to_l1` | `ub2l1` | `hivm.hir.copy` |
| `copy_l1_to_ub` | `l1toub` | `hivm.hir.l12ub` |
| `copy_l1_to_bt` | `l1tobt` | `hivm.hir.l12bt` |
| `copy_l1_to_l0` | `l1tol0` | `hivm.hir.l12l0` |
| `copy_l1_to_gm` | `l1togm` | `hivm.hir.nz2nd` |
| `store_l0c_to_gm` | `l0ctogm` | `hivm.hir.fixpipe` |
| `copy_l0c_to_ub` | `l0ctoub` | `hivm.hir.fixpipe` |
| `copy_l0c_to_l1` | `l0ctol1` | `hivm.hir.fixpipe` |

`tile.dma` carries route-specific compile-time knobs in a `params` dictionary
(`l2_cache_ctrl`, `dma_mode`, `pre_quant`, `pre_relu`, `dual_dst_mode`,
`sub_block_idx`, `is_transposed`, `n`, ...).  This keeps one IR op for the whole
TLA DMA surface while preserving a 1:1 lowering.

## Validation

Working on Ascend950DT (`Ascend950DT_9572`):

* `python/test/tle/integration/test_tle_simd_primitives.py`:
  * tensor view: GM -> UB -> tensor arithmetic -> UB -> GM, passes on device;
  * register view: `tile.vload` -> `ave.hir.vmul` -> `ave.hir.vadds` ->
    `ave.hir.masked_store`, passes on device.
* The compiled `ttadapter` stage contains exactly
  `ave.hir.vload`, `ave.hir.pge`, `ave.hir.vmul`, `ave.hir.vadds` and
  `ave.hir.masked_store`.
* GM <-> UB via `tle.dsa.copy` is covered by the tensor test.
* The explicit UB -> L1 -> UB lowering produces `hivm.hir.copy` and
  `hivm.hir.l12ub`.  The device test is marked `xfail`: the final UB -> GM
  store in that particular composition hits a downstream `hivm.hir.store`
  alias/verifier limitation.  The route itself is emitted correctly; the
  remaining work is in the downstream bufferization of the L1 result.

## Build notes

The register tier needs the HIVMAVE dialect in the standalone AscendNPU-IR
build.  The tested dependency branches are:

* `zhongsanming/FlagTree-AscendNPU-IR:tle-simd-base` based on upstream
  `ff18b9eea` with:
  * `HIVMAVE` (and `MemRefExt`, `TensorView`) enabled in
    `STANDALONE_IR_BUILD_DIALECT`;
  * `BMU` left out (its intrinsics do not build against the pinned LLVM);
  * the generated AVE return-stack-address warning kept non-fatal.
* `zhongsanming/flir:tle-simd-primitives` adds `!tile.vreg`,
  `tile.vload/vstore/vstore_mask`, `tile.vop`, `tile.simd_scope` and
  `tile.dma`.
* `zhongsanming/FlagTree:tle-simd-primitives` adds the Python API, the
  CommonIR-to-HIVM lowering and the Ascend builder bindings.

The Ascend tools register the BishengIR dialects explicitly instead of using
`InitAllDialects.h`, so BMU is not required by `triton-opt` /
`triton-mlir-opt`.  `MLIRAVEDialect` and `BiShengIRTensorViewDialect` are
linked into the tools and the Python extension.
