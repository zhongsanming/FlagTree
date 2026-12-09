# TLE/TLA on FlagTree - Experiment Log

## Goal

Implement the TensorView / tile primitives from the TLE/TLA primitive
compatibility design, run the example kernels on Ascend 950DT, capture staged
IR, and evaluate the design.

## Environment

- FlagTree main @ 1522e517be54, Ascend backend
- CANN 9.3.0.P257 (ships AscendNPU-IR ff18b9eea)
- Ascend 950DT, LLVM patch 4ca23101
- Branch: tle-tla-principle

## Working

### TensorView 1D copy

tle.make_tensor_view / tle.tile_load / tle.tile_store

- TTIR: tv.make_tensor_view + tv.make_partition_view + tile.load/store
- TTADAPTER: memref + hivm.hir.load/store
- Test: test/CommonIR/Ascend/tle_tla/tensorview_copy.py
- Result: equal True

### TensorView 2D matmul store

Vendor-style matmul (tl.load + tl.dot) with TV output stores.

- Shape 512x512x512, tile 128x128, two 64x128 TV stores
- Test: test/CommonIR/Ascend/tle_tla/matmul_tv_store.py
- Result: maxdiff 0.03125, allclose True

Key fix: 2D TV stores must materialize directly into the GM subview, not via
UB + hivm.hir.store.

## In progress

### tile.cube_launch -> hivm.hir.mmadL1

- Added TileCubeLaunchToHIVM in
  third_party/ascend/lib/CommonIRToHIVM/TensorViewToHIVM.cpp.
- Lowering builds a real hivm.hir.mmadL1 with constant real_m/real_k/real_n.
- Tensor A/B operands (bufferization.to_tensor) are used so that
  NormalizeMatmul can see rank-2 shapes.

### tile_fixpipe -> hivm.hir.fixpipe

- TLE-owned binding create_tile_fixpipe emits hivm.hir.fixpipe directly.
- F322F16 pre-quant is selected for f16 destinations.
- The vendor fixpipe API expects CANN bl.buffer, not TLE !tile.buf, so a
  TLE-owned binding is used instead.

## Findings

1. Version skew: CANN 9.3.0.P257 ships AscendNPU-IR ff18b9eea (2026-11-24),
   while the vendored FlagTree tree is efb714158 (2026-10-13). The newer
   MmadL1Op adds an optional ping_pong_signal operand group (11 segments).
   The FlagTree tree was patched with the exact upstream hunk; see
   third_party/ascend/patches/npuir-mmad-ping-pong.patch.

2. MLIR bridge: the producer is MLIR22 and the CANN consumer is MLIR19.
   Bytecode must be emitted with version 4. Both libtriton.so and the bundled
   triton-mlir-opt in site-packages must be rebuilt from the same sources;
   syncing only libtriton.so leaves an ODS mismatch in triton-mlir-opt.

3. NormalizeMatmul / hivm-flatten-ops: hivm-flatten-ops collapses memref
   operands of HIVM structured ops to rank 1. The canonical tl.dot path
   keeps rank-2 MMAD operands because all its operands are tensors and its
   L1 buffers are produced by hivm.hir.load with tensor results. The explicit
   tile_copy path produces hivm.hir.copy into L1, which flattens the L1
   allocations and makes MMAD A/B rank-1; SetRealMKNPattern then fails with
   "failed to extract M/K/N".

## Next

1. Keep MMAD A/B rank-2 through hivm-flatten-ops (either produce L1 buffers
   via hivm.hir.load/tensor form, or mark the MMAD with already_set_real_mkn
   and pass constant real_mkn).
2. Verify f32 L0C -> f16 UB Fixpipe output end to end.
3. Implement TLE-owned tile_pool / tile_load_l1 wrappers and the tensor-core
   example.
4. Then the FP4 vector example and the vector-register IR layer.

## Artifacts

- logs/tensorview-ir/copy_kernel.{ttir,ttadapter,bcmlir,npubin}
- logs/tensorview-ir/matmul_kernel.{ttir,ttadapter,bcmlir,npubin}
- logs/tensorview-ir/flir_tensorview.patch
- third_party/ascend/patches/npuir-mmad-ping-pong.patch


## Backend constraint (2026-12-08)

CANN 9.3.0.P257 runs these passes inside its prebuilt bishengir-compile:

- hivm-flatten-ops (pass 29)
- convert-hfusion-to-hivm (pass 36, creates hivm.hir.mmadL1)
- hivm-normalize-matmul (pass 40)

A Triton-side hivm.hir.mmadL1 therefore exists before flatten and is
collapsed to rank 1, so NormalizeMatmul fails to extract M/K/N. Explicit
L0C/UB buffers also fail bufferization with read-before-first-write.
Patching the vendored AscendNPU-IR does not change CANN prebuilt passes.

The chosen resolution is to build our own BiShengIR toolchain from the
pinned AscendNPU-IR (efb714158) via TRITON_BUILD_NPUIR=ON, then:

1. Patch hivm-flatten-ops to preserve the TLE MMAD path (skip
   hivm.hir.copy to L1, hivm.hir.mmadL1, and hivm.hir.fixpipe).
2. Emit the MMAD with tensor A/B/C and use its result in the Fixpipe, so it
   matches CANN canonical post-conversion form.
3. Rebuild the custom compiler incrementally and stage the payload.

Current status: custom NPUIR build started in the background; FlagTree
TRITON_BUILD_NPUIR is now overridable from the environment.


## Custom BiShengIR result (2026-12-08)

TRITON_BUILD_NPUIR=ON built AscendNPU-IR efb714158 and staged the payload
into triton/backends/ascend/bishengir. The runtime now uses the custom
bishengir-opt/bishengir-compile.

Patches applied to the vendored tree:

- ping_pong_signal operand group (CANN 9.3.0 schema)
- hivm/hfusion flatten skips and hfusion-decompose skip for explicit MMAD
- null-layout guards in InferHIVMDataLayout
- non-tensor MMAD skip in InsertConvertLayout

Remaining blocker: the explicit pre-flatten Fixpipe/copy chain is not
flattened consistently by the final bufferization pipeline
(hivm.hir.copy src/dst dimensions differ; Fixpipe src rank 1 vs dst rank 2).
The vendor pipeline expects the canonical post-flatten form created by
convert-hfusion-to-hivm.

Recommendation: keep the explicit lowering behind a flag and use the vendor
tensor/linalg path for the runnable example, or continue patching the final
pipeline (higher risk).


## Custom compiler: runnable tensor baseline (2026-12-08)

The vendor tensor path (tl.load + tl.dot + TV store) passes with the custom
compiler: M=N=K=128, tile 64x64, maxdiff 0.0078125, allclose True.
The final IR contains the Cube mmadL1 and Fixpipe inserted by CANN.

## Explicit path status

With the custom compiler and compatibility patches, the explicit
tile.cube_launch/tile_fixpipe lowering now reaches the canonical tensor form
(to_tensor -> mmadL1 with tensor result -> Fixpipe). It gets through flatten,
NormalizeMatmul, layout inference, convert-layout insertion, mix-CV
verification, and the copy verifiers. It currently crashes in
MarkStrideAlignPass while processing the explicit form, and several later
vendor passes still assume the canonical pipeline-created ops.

Recommendation: use the tensor baseline for the runnable evaluation and keep
the explicit lowering/compiler work as experimental, unless we continue the
vendor pass-by-pass effort.


## Explicit path: current stop point (2026-12-08)

The explicit path reaches the canonical tensor form
(to_tensor(memory_space_cast) -> mmadL1 tensor result -> Fixpipe) and gets
through the earlier passes. It now crashes in MarkStrideAlignPass (SIGSEGV)
while walking the explicit MMAD/Fixpipe form, even after skipping tensor-form
operands. Several later vendor passes still assume the canonical
pipeline-created ops.

Continuing this route requires a pass-by-pass vendor effort, so the explicit
path is paused as experimental. The runnable baseline is the vendor tensor
path (tl.load + tl.dot + TV store), which produces Cube mmadL1 + Fixpipe and
passes numerically.


## All-1D explicit path (2026-12-08)

Implemented flat TLE buffers (1D memref.alloc), flat tile.copy, flat MMAD
(already_set_real_mkn), flat Fixpipe, and tile_to_tensor -> to_tensor +
expand_shape. This now passes flatten, NormalizeMatmul, layout inference,
convert-layout, MixCV, PlanMemory traversal, and AllocToPointerCast, and
reaches MarkRealCoreType. The remaining blocker is an invalid
memref.collapse_shape created by the buffer/MixCV lowering on the TV-store
temp (source default 2D -> result UB 1D), which the verifier rejects.

The runnable baseline remains the vendor tensor path; it passes on the
current build.


## All-1D reaches device codegen (2026-12-08)

With flat buffers, unrealized_conversion_cast alias tracking, memory-plan
tolerance, and a propagate-reshape skip, the explicit path reaches device
codegen. The A5 mma_tile template rejects the flat MMAD because it needs
fractal L1/L0C layouts. Re-enabling the vendor convert-layout for flat MMADs
crashes in computeMixedNDToFractalShape, which assumes rank 2/4.

Next options: emit the fractal view directly for the explicit MMAD, or extend
the convert-layout utilities to handle rank 1.

The vendor tensor baseline still passes (maxdiff 0.0078125 on this run).


## 2D-view / tensor-view attempts (2026-12-08)

- 2D memref views + vendor convert-layout: crashes in
  InsertConvertLayoutAroundMmadL1 on memref operands.
- 2D tensor views + fixpipe rewire: convert-layout runs, but the final
  memory plan reports read-before-write on the L0C alloc because the MMAD
  writes a tensor view and the alias chain is not recognized.
- Flat 1D memref (previous checkpoint): reaches device codegen, but the A5
  mma_tile template requires fractal layouts and device codegen fails.

FlagTree-only next option: do not pre-create the Fixpipe; let the vendor
insert-fixpipe consume the MMAD result (tensor path). Alternatively, keep the
explicit Fixpipe and add the alias/metadata the memory planner needs.


## Explicit path: fractal MMAD + Fixpipe; device template gap (2026-12-08)

The explicit path now emits fractal A/B (vendor convert-layout) and a 4D
fractal L0C view, producing mma_tile_half_to_float and
fixpipe_nz2nd_float_to_half_4d_to_2d_ubuf. All IR passes succeed; the device
compile fails with a non-zero exit and no diagnostic.

Template inspection: meta_op.aic.c220.O2.bc contains
fixpipe_nz2nd_float_to_half_4d_to_2d and mma_tile_half_to_float;
meta_op.aiv.c220.O2.bc contains store_ubuf_to_gm_2d_half. The
..._4d_to_2d_ubuf variant used by our call is absent. The working vendor
baseline uses fixpipe_nz2nd_float_to_half_2d_to_2d_gm (L0C->GM) and compiles.

Next: route the explicit fixpipe to GM, or build the UB fixpipe template
variant.


## Correction: UB Fixpipe template exists (2026-12-09)

The `fixpipe_nz2nd_float_to_half_4d_to_2d_ubuf` symbol IS present in
`meta_op.aic.c310.O2.bc` (verified with `strings`; `llvm-nm` reports zero
symbols for that wrapper). `mma_tile_half_to_float` is present in both
c220 and c310 aic templates.

The device failure occurs before the `.ll` is saved by `--save-temps`,
i.e. in `translateDeviceKernelToLLVM` / device lowering, not in template
linking. A likely cause is that `InsertLoadStoreForMixCV` was skipped for the
explicit MMAD, so the L0C->UB Fixpipe crosses the mix cube/vector boundary
without the required transfer. Re-enabling that pass (or handling the mix-CV
boundary) is the next debugging step.


## Device translation blocker (2026-12-09)

Re-enabling InsertLoadStoreForMixCV did not change the result: the explicit
path reaches device codegen, then `translateDeviceKernelToLLVM` fails
silently before the `.ll` is saved. The LLVM-dialect module is valid and
contains the expected mma_tile/fixpipe calls, so the next step is to surface
the translation diagnostic (e.g. run hivmc manually or add an emitError in
translateDeviceKernelToLLVM).


## Device lowering root cause: splitMixModule (2026-12-09)

The device failure is `splitMixModule` returning null because the kernel
function still has `hivm.func_core_type = #hivm.func_core_type<MIX>` when
lowering to LLVMIR. The mix-CV splitter does not separate the explicit
MMAD/Fixpipe into AIC/AIV modules, while the vendor tl.dot baseline does.

Next: integrate the explicit ops into the mix-CV scoping/splitting, or force a
single-core kernel.


## Template ABI findings + MIX split blocker (2026-12-09)

Facts established by inspecting the payload template bitcode and the
intermediate modules:

- The A5 regbase cube template `mma_tile_core` takes rank-4 (fractal) L1/L0C
  memrefs.  A rank-4 L0C accumulator produces a 46-argument
  `mma_tile_half_to_float` call; a rank-2 accumulator produces 42.
- The payload Fixpipe templates contain only 4D->2D and 5D->3D variants
  (`..._4d_to_2d_ubuf`, `..._4d_to_2d_gm`, `..._4d_to_2d_cbuf`,
  `..._5d_to_3d_*`).  There is **no** `fixpipe_nz2nd_..._2d_to_2d_*`
  symbol anywhere in CANN 9.3 or in the payload.
- Consequence: the L0C result must stay fractal rank-4 through the Fixpipe.
  `InsertConvertLayoutAroundMmadL1` keeps the fractal result only when the
  Fixpipe destination is an L1 alloc (`usedByFixpipeCbuf`).  We relaxed that
  check to also accept a UB destination, so the explicit L0C->UB fixpipe is
  legal and matches `..._4d_to_2d_ubuf`.
- The earlier vendor regression (`undefined symbol
  _mlir_ciface_fixpipe_nz2nd_float_to_half_2d_to_2d_gm`) was caused by a
  TLE-specific branch that kept C rank-2 for *all* MMADs carrying
  `already_set_real_mkn` (vendor MMADs carry it too).  Removing that branch
  restores the vendor path: `maxdiff 0.0039`, `allclose True`.

Current explicit-path blocker: the explicit kernel stays
`hivm.func_core_type = MIX`; our temporary `splitMixModule` fallback clones the
whole MIX function into both AIC and AIV, so the AIV (BiShengSIMD) pipeline sees
Cube `hivm.hir.convert_layout` / `mmadL1` and fails with
`failed to legalize operation 'hivm.hir.convert_layout'`.

Proper fix (next): make the mix-CV scoping produce separate AIC and AIV
functions for the explicit kernel.  The GM store is currently a
`bufferization.materialize_in_destination`, which the mix-CV pass does not
recognize as vector work; routing the final store through the canonical
`hivm.hir.store` (UB -> GM) path, or forcing a pure-AIC L0C->GM drain, should
let the splitter assign core types correctly.


## Root cause of the MIX split: staging copies (2026-12-09)

Comparing the final LLVM-dialect modules of the two runnable paths:

- Vendor `tl.load` + `tl.dot`: the kernel function is **AIC**.  GM->L1 copies
  lower to the cube-side `nd2nz_half` template; the epilogue store is a
  `bufferization.materialize_in_destination` into GM.  No MIX kernel, no split.
- Explicit TLE path: the kernel is **MIX**.  The TLE `tile_copy(A, a_l1)` for
  GM->L1 is lowered as `load_gm_to_ubuf_2d_half` (vector) followed by
  `copy_ubuf_to_cbuf_1d/3d_half` and `transpose_3d_without_last_axis_half`
  (vector), because the copy stages through UB to perform the ND->fractal
  transform.  That vector work plus the Cube MMAD makes the kernel MIX.

`SplitMixKernel` (the op-level splitter) is not part of the regbase
`buildFinalHIVMPipelines` path used here; only the tool-level
`splitMixModule`, which clones a whole MIX function into AIC and AIV.  The AIV
clone therefore still contains the Cube `convert_layout`/`mmadL1`, and the
BiShengSIMD pipeline fails to legalize it.

Implication for the design: the doc's L0C -> UB Fixpipe flow is inherently a
MIX kernel (Cube MMAD + vector UB->GM store), so it needs working op-level
MixCV splitting.  The quickest first milestone is instead the vendor-style
AIC-only flow: direct cube-side ND->NZ copy (GM->L1) plus L0C -> GM Fixpipe
(`..._4d_to_2d_gm`, which exists in the payload).  That removes the vector
staging copies and the MIX requirement, and should make the explicit
MMAD+Fixpipe path run end to end.


## AIC-only milestone: missing GM->L1 primitive (2026-12-09)

Implementing the AIC-only route exposed a frontend gap:

- `hivm.hir.copy` only supports **UB->UB** and **UB->L1**.  It cannot express
  a GM->L1 copy at all.  This is why the TLE `tile.copy` from a pointer tensor
  is lowered as Triton load (registers) -> `to_buffer` (UB) -> `hivm.copy`
  (UB->L1), i.e. vector work, and why the kernel becomes MIX.
- The cube-side ND->NZ GM->L1 transfer is a different op:
  `hivm.hir.nd2nz` (PIPE_MTE2, `CubeCoreTypeTrait`).  The vendor `tl.load` +
  `tl.dot` path reaches `nd2nz_half` through its block-pointer/dot lowering.
- TLE has no primitive that produces a GM->L1 `nd2nz` into a `tile.buf`.
  `tile_load(view, ..., dst_space=L1)` is rejected by `lowerViewLoad`
  (`dst_space other than UB is unsupported`), and `tile_cube_launch` takes
  `stage_a`/`stage_b` operands that the lowering currently ignores.

Therefore the AIC-only milestone needs two new TLE-side primitives:

1. `tile_copy`/`tile_nd2nz`: build a GM memref view from the kernel pointer and
   emit `hivm.hir.nd2nz` into the L1 `tile.buf`.
2. `tile_fixpipe` with a GM destination: build a GM memref view of the output
   and emit `hivm.hir.fixpipe` (selects `..._4d_to_2d_gm`).  This removes the
   UB buffer and the final UB->GM store.

With both, the kernel has only Cube ops (nd2nz, mmadL1, fixpipe) and stays AIC,
so no MIX split is required.  The shared helper is a pointer+shape+strides ->
GM memref view, analogous to the existing `tile_cube_launch` dst handling.

Status: vendor path remains green (`maxdiff 0.0039`, `allclose True`); explicit
path is blocked on these two primitives rather than on template or layout
issues.


## Fused tile_cube_launch implemented (2026-12-09)

Confirmed semantics (user): `a/b` are GM inputs, `stage_a/stage_b` are L1
buffers, `acc` is L0C, `dst` is the GM output.  `tile_cube_launch` now lowers
to a complete all-Cube sequence:

```mlir
hivm.hir.nd2nz {dst_continuous} ins(%A : memref<?xf16, gm>) outs(%a_l1 : memref<4096xf16, cbuf>)
hivm.hir.nd2nz {dst_continuous} ins(%B : memref<?xf16, gm>) outs(%b_l1 : memref<4096xf16, cbuf>)
%r = hivm.hir.mmadL1 {already_set_real_mkn} ins(fractal A/B) outs(fractal C)
hivm.hir.fixpipe {nz2nd, F322F16} ins(%r : tensor<4x4x16x16xf32>)
                                 outs(memref<64x64xf16, strided<[64,1]>, gm>)
```

Supporting changes:

- New `legalizeCubeLaunchPtrArgs` converts `tt.ptr` block args used by a
  `tile.cube_launch` into GM memrefs (`memref<?xT, gm>`), so no ptr<->memref
  materialization survives `ttir_to_linalg`.
- FLIR `CommonIR_CubeLaunchOp` relaxed `dst` from `TT_Ptr` to `AnyType`.
- TLE semantic `tile_cube_launch` now requires buffers only for
  `acc`/`stage_a`/`stage_b`; `a`/`b`/`dst` may be tensors.
- `mmad_aic.py` exercises the fused path (no tile_copy, no tile_fixpipe, no
  explicit store).

Status: the kernel compiles and launches; `nd2nz`/`mmadL1`/`fixpipe` are the
only compute ops, so the MIX split is gone.  The first run faults on device
with `vector core exception` (retCode 0x31) at `npuSynchronizeDevice`.  Next
step is device-level debugging of the nd2nz/MMAD cooperative layout and the
Fixpipe destination strides (the textual producer IR is also not re-parseable
by `bishengir-compile` because of an embedded `to` token, so use save-temps
from the real pipeline instead).

Vendor baseline re-verified after these changes: `maxdiff 0.015625`,
`allclose True`.


## Fused path now executes on the Cube core (2026-12-09)

Two more fixes moved the fused path from "wrong core" to "device-side L1
fault":

1. `mix_mode` was inferred as `aiv` because `existDot` in
   `TritonToLinalgPass.cpp` only looked for `tl.dot`/custom cube ops.  It now
   also recognizes `hivm::MmadL1Op`, `hivm::FixpipeOp`, `hivm::ND2NZOp`, so the
   kernel is tagged `mix` and the runtime selects the Cube core.  The failure
   changed from `vector core exception` to `aicore exception`, confirming the
   routing fix.
2. The nd2nz template is registered as `ND2NZ(gm, cbuf, 2, 4, T)`: a 2-D GM
   source and a 4-D NZ L1 destination.  The lowering now builds a 2-D
   contiguous GM tile view and a 4-D fractal L1 view for the transfer.

Remaining: the kernel faults early on the Cube with `l1 error info:
0x8a00070000` (aicore exception, PC = base + 0x200), i.e. during the first
nd2nz.  Next suspects: the GM tile leading dimension (we assume a contiguous
tile, stride = tile width, so this is only correct when the tile spans the
full matrix) and the exact `dst_continuous`/strides convention the template
expects.

Vendor baseline remains green (`allclose True`).


## Fused path: IR parity with the working vendor kernel (2026-12-09)

Captured and diffed the final LLVM-dialect modules of the fused explicit path
and the working vendor `tl.dot` path:

- `nd2nz_half` call: identical signature (2-D GM src, 4-D L1 dst), identical
  dst shape `[4,4,16,16]` and strides `[1024,256,16,1]`; src stride equals the
  matrix K in both.
- `mma_tile_half_to_float`: 46-parameter ABI in both; identical trailing
  scalar/enum arguments; same L1/L0C pointers (`a_l1` at 0, `b_l1` at 8192,
  `acc` at 0).
- `fixpipe_..._4d_to_2d_gm`: same variant and operand address spaces
  (`ptr<5>` L0C src, `ptr<1>` GM dst).
- Kernel signature: same memref-descriptor expansion; the only difference is
  the `tt.tensor_kind` attributes (used for device-print offset rewriting, not
  the ABI).
- Sync: same `SET.FLAG`/`WAIT.FLAG` pattern around the MTE2 copy and Cube op.

Despite this parity the fused kernel still faults on device with
`aicore exception` / `l1 error info: 0x8a00070000` at PC = base + 0x200, for
both 64x64 and a single 16x16 tile. Re-enabling infer-layout for the explicit
function did not change it (guard restored).

Conclusion: the remaining defect is below the MLIR/LLVM IR level (device
template/link or scheduling), not in the TLE lowering. Next debugging needs
device tooling (msprof/CANN logs) or a focused CANN-side reproduction of a
standalone nd2nz+MMAD+fixpipe kernel.


## Device fault: final diagnostics (2026-12-09)

Additional checks on the fused path:

- `unit_flag_mode` (the i8 in the `mma_tile_*` call) is 3 for the explicit
  kernel and 0 for the vendor kernel.  This is chosen by the GraphSyncSolver
  (`UnitFlagInfoBase`).  Running with
  `--enable-hivm-unit-flag-sync=false` still faults identically, so unit-flag
  scheduling is not the cause.
- Kernel signatures, argument descriptors, L1/L0C/GM pointers, and the
  nd2nz/MMAD/Fixpipe calls are otherwise identical to the working vendor path.
- Fault is `aicore exception`, `l1 error info: 0x8a00070000`, at PC =
  kernel base + 0x200, for 64x64 and single-block 16x16 tiles alike.

At this point the defect is below the IR and needs device-side tooling
(msprof / CANN logs) or a minimal CANN-side reproduction of a standalone
nd2nz + MMAD + Fixpipe kernel to compare against.  The TLE lowering itself
produces the same IR shape as the proven vendor path.


## Decoded device error: scalar instruction constraint (2026-12-09)

Enabling CANN logging (`ASCEND_GLOBAL_LOG_LEVEL=1`,
`ASCEND_SLOG_PRINT_TO_STDOUT=1`) decodes the failure:

```
errcode:(259) errorStr: The scalar instruction is abnormal.
Possible cause: The parameter violates the instruction constraints,
the binary version does not match, or the instruction is overwritten.
subErrType: 0x4
```

So this is not a data-path fault but an invalid scalar-parameter instruction,
i.e. the `set_mte2_nz_para` config emitted by the `nd2nz_half` template on A5.

What was verified identical to the working vendor kernel:
- `SET.CTRL`/`SBITSET0(60)`/`SBITSET1(48)` prologue,
- nd2nz/mma/fixpipe descriptors and address spaces,
- the template-derived values `n_tile_ceil = 64`, `c0_size`, `ndNum=1`,
  `dstNzC0Stride=64`, `dstNzNStride=1`, `dstNzMatrixStride=1`,
  `srcNdMatrixStride=0`.

The only differing input is `srcDValue = gm->strides[0]` (row stride): 128 for
the vendor's 64-wide tile inside a K=128 matrix, 64 for our full-matrix tile.
Both are valid 16-bit values, so this does not explain a constraint violation
by itself; it is the remaining candidate to test once the fused primitive
carries the real GM leading dimension (currently it assumes a contiguous tile).

Next: expose the GM leading dimension (or a tensor_view) in `tile_cube_launch`
and retest with a non-full-width tile, and/or reproduce `nd2nz` standalone in a
CANN sample to check the `set_mte2_nz_para` constraint.


## Breakthrough: fused path works with the stock CANN compiler (2026-12-09)

Switching only the device compiler to the **stock CANN `bishengir-compile`**
(CANN 9.3.0.P257) makes the fused all-Cube kernel run correctly:

```
SZ 64  allclose True
SZ 128 allclose True
SZ 256 allclose True   (maxdiff 0.001953125 at 64)
```

The vendor `tl.dot` baseline is also green under the stock compiler
(`maxdiff 0.015625`, `allclose True`).

So the TLE fused lowering (`nd2nz` GM->L1, `mmadL1`, `fixpipe` L0C->GM) is
correct.  The `set_mte2_nz_para` scalar-instruction fault is produced by the
**custom vendored AscendNPU-IR build** (`efb714158`), not by CANN 9.3
(`ff18b9eea`).  Likely a template/codegen difference in the nd2nz path.

Backend support:

- New env switch `TRITON_ASCEND_BISHENGIR=system` in
  `third_party/ascend/backend/utils.py` selects the CANN-installed
  `bishengir-compile` from `PATH` instead of the bundled payload build.
- The fused example is
  `test/CommonIR/Ascend/tle_tla/matmul_fused_cube.py`.

Next options:

1. Use the stock compiler for regbase/A5 by default (the custom build is only
   needed for the UB/MIX experiments, which are not yet runnable anyway).
2. Or rebase the custom NPUIR patches on the newer CANN source
   (`ff18b9eea`) so one compiler supports both.


## Rebased onto CANN AscendNPU-IR ff18b9eea (2026-12-09)

- Saved the local TLE patch from `efb714158`, then 3-way applied it onto CANN's
  `ff18b9eea`.  Most hunks applied cleanly.  Two needed manual work:
  - `HIVMDMAOps.cpp`: CANN added broadcast-axis handling to the copy shape
    verifier; the resolution keeps that and also allows flat-vs-ND shapes with
    equal element counts (the TLE relaxation).
  - `PlanMemory.cpp` moved from `Transforms/regbase/` to `Transforms/`; the
    unknown-op tolerance was ported to the new file.
- Branch `tle-tla-principle` pushed to
  `github.com/zhongsanming/FlagTree-AscendNPU-IR` (`b569e506c`).
- FLIR TLE changes (tensor_view support + `cube_launch` dst relaxation) pushed
  to `github.com/zhongsanming/flir` branch `tle-tla-principle` (`7b70e45`).
- The FlagTree patch snapshot `third_party/ascend/patches/npuir-tle-compat.patch`
  is regenerated as the diff `ff18b9eea..tle-tla-principle`.
- Custom compiler rebuild from the rebased tree is in progress; the verified
  runnable path remains the stock CANN compiler
  (`TRITON_ASCEND_BISHENGIR=system`).


## Rebase verified: custom compiler matches stock (2026-12-09)

After the rebase, the custom compiler built from `ff18b9eea` needed:

- `third-party/llvm-project` updated to `8996493` (defines `HiF8`) and
  `third-party/shmem` to `9b8937` (the SHAs pinned by `ff18b9eea`),
- one brace fix in the `HIVMDMAOps.cpp` conflict resolution,
- a full template rebuild (the `meta_op.*.bc` groups are `ALL` targets, not
  dependencies of `bishengir-compile`).

With the rebuilt binaries and regenerated templates staged into the payload,
the earlier `set_mte2_nz_para` scalar fault is gone:

```
fused 64    allclose True
fused 128   allclose True   (maxdiff 0.015625)
fused 256   allclose True   (maxdiff 0.03125)
vendor      allclose True   (maxdiff 0.0078125)
```

So one (rebased) compiler now supports both the vendor tensor path and the
fused all-Cube TLE path.  `TRITON_ASCEND_BISHENGIR=system` remains available
as a fallback/comparison switch.

Pushed branches with the same name `tle-tla-principle`:

- `zhongsanming/FlagTree-AscendNPU-IR` (`b569e506c` + brace fix)
- `zhongsanming/flir` (`7b70e45`)
- `zhongsanming/FlagTree` (this experiment log + patch snapshot)


## Geometry: offsets, leading dims, and benchmark (2026-12-09)

`tile_cube_launch` now carries:

- `a_offset`/`b_offset`/`c_offset` (element offsets into the GM buffers),
- `lda`/`ldb`/`ldc` (GM leading dimensions / row strides),
- `skip_fixpipe` (leave the result in L0C for K accumulation).

The lowering builds 2-D GM views with runtime offset/stride for `nd2nz` and
Fixpipe.  A multi-block matmul passes:

```
M=N=128, K=64, tile 64, grid 2x2   allclose True (maxdiff 0.0078125)
```

Benchmark (M=N=512, K=64, tile 64, 8x8 grid, custom compiler):

```
fused   29.9 us   1.121 TFLOPS
vendor  27.7 us   1.210 TFLOPS   (tl.dot baseline)
ratio   fused/vendor = 1.079
```

Both have the same numerical maxdiff (0.01514 vs fp32 ref).

Known limitation: K > BK (K-loop accumulation) is not working yet.  Two
issues: (1) a compute-only MMAD (`skip_fixpipe`) with an unused result is
dead-code-eliminated, so the next iteration reads `acc` before any write;
(2) two MMADs in one kernel trip a BiShengSIMD operand-space mismatch
(`ptr<2>` vs `ptr<5>`).  Follow-up: give the MMAD explicit memory effects (or
chain the accumulator SSA value) and revisit the core-type/split handling for
multiple Cube ops.


## Build note after the NPUIR rebase (2026-12-09)

- `ninja libtriton.so` (the Python extension the runtime uses) builds and the
  fused multi-block test passes.
- A plain `ninja` fails in `triton-opt` / `triton-mlir-opt`:
  `bishengir/Dialect/BMU/IR/BMUDialect.h.inc: file not found`.  CANN's
  `ff18b9eea` added the BMU dialect and FlagTree's NPUIR integration does not
  configure/generate it yet.
- Do not copy the standalone NPUIR generated headers into the FlagTree build
  directory: it overwrites `bishengir/Config/bishengir-config.h` with the
  standalone configuration and breaks the whole build.  Re-running CMake
  restores it.
- Follow-up: add the BMU dialect (tablegen + libraries) to the FlagTree
  `AscendNPU-IR` integration, or sync only the missing BMU generated headers
  without the config header.


## K > BK investigation (2026-12-09)

Three approaches were tried for K accumulation; none is usable yet:

1. **Static unroll + `init=false`** (constant): `NormalizeMatmul` lowers the
   accumulate into `hivm.hir.vadd`, so the kernel is classified MIX and the VF
   outliner produces an AIV function with a `ptr<2>`/`ptr<5>` call mismatch.
   The first iteration's MMAD is also DCE'd when `skip_fixpipe` leaves its
   result unused.
2. **Runtime `scf.for` + dynamic `init` operand**: compiles without `vadd`, but
   K=128 gives a wrong result (the accumulation is not applied) and K=512
   faults on device (aicore / L1-MTE). Likely loop-carried L0C and L1 WAR
   synchronization is missing/incorrect.
3. **Whole-K tile (`BK = K`)**: the template computes only part of K, so the
   result is wrong and the error grows with K.

Conclusion: K>BK needs a Cube-only L0C accumulate path (avoid the `vadd`
decomposition) plus correct loop-carried L1/L0C synchronization.  Parked; the
working configuration remains BK=64 with K=BK (multi-block M/N), which passes
and is benchmarked.  The init-operand/runtime-loop experiments were reverted.


## Robustness and tile sweep (2026-12-09)

- bf16 fused matmul (`128x128x64`, tile 64): `maxdiff 0.09375`,
  `allclose True` (the Fixpipe selects `F322BF16`).
- Tile sweep at `512x512x64`:
  - `BM=BN=64, BK=64`: correct (`maxdiff 0.01557`).
  - `BM=BN=32` / `BM=BN=128` with `BK=64`: wrong (`maxdiff ~52`).  The
    supported tile for the mixed M/N geometry is 64; the earlier full-matrix
    `BM=BN=BK=64/128/256` cases did work, but mixing a 128 M/N tile with a
    64 K tile does not.
- Repeated benchmark (`512x512x64`, tile 64): fused 29.4-30.7 us
  (1.09-1.14 TFLOPS) vs vendor 27.4 us (1.22 TFLOPS), ratio 1.07-1.12.
- transposes are not yet supported by the geometry.


## Tool build: LLVM coupling root cause (2026-12-09)

`libtriton.so` builds and runs, but `ninja` also tries `triton-opt` /
`triton-mlir-opt`, which include `bishengir/InitAllDialects.h`; the new
dialsects (BMU, TensorView, ...) have no generated headers in the FlagTree
build directory.  The root cause is LLVM coupling, not a missing file:

- The standalone NPUIR build uses the in-tree Huawei LLVM `8996493`.
- The FlagTree build uses `$LLVM_SYSPATH` (a different patched LLVM).
- Copying the standalone generated `.inc` headers into the FlagTree build
  fails (`mesh` undeclared, `getIndexingMapsArray` missing) because they were
  generated against the other LLVM.
- Copying the whole tree also overwrites `bishengir/Config/bishengir-config.h`
  with the standalone configuration.

Proper fix: build FlagTree against the same LLVM as NPUIR, or generate all
NPUIR dialect headers inside the FlagTree build (and add the BMU/TensorView
tablegen targets there).  Until then `ninja libtriton.so` is the supported
target.  Re-running CMake restores a polluted build directory.


## K-loop: memref-C attempt (2026-12-09)

To get true in-place L0C accumulation (avoid the `vadd` decomposition), the
lowering was changed to pass the accumulator as a **memref** (`TypeRange{}`,
zero-result MMAD) and read the Fixpipe from a tensor view of that buffer.
This fails in `ConvertLinalgIRToBinary` even for the single-tile `K=BK=64`
case; the device pipeline expects the tensor-result MMAD form.

Combined with the earlier attempts, K>BK is now known to need a dedicated
NPUIR accumulate design (a supported in-place L0C accumulate mode with
loop-carried synchronization), not a frontend tweak:

- static unroll + `init=false` -> `hivm.hir.vadd` (MIX) + DCE of the
  fixpipe-less first MMAD,
- runtime loop + dynamic `init` -> wrong results / K=512 device fault,
- in-loop `tile_cube_wait` -> no change,
- memref-C MMAD -> device-pipeline compile failure.

Reverted to the verified `K=BK=64` configuration.


## L0C -> UB + vector epilogue works (2026-12-09)

- `tile_cube_launch` now detects a **UB destination** (`tile.buf` in UB) and
  emits `hivm.hir.fixpipe ..._4d_to_2d_ubuf` instead of the GM drain.
- `test/CommonIR/Ascend/tle_tla/matmul_fused_ub.py` runs the faithful path:
  `nd2nz GM->L1 -> MMAD -> Fixpipe L0C->UB -> (tile_to_tensor) -> t * 2.0
   vector epilogue -> TensorView store`.
  - f16 (`128x128x64`): `maxdiff 0.0078125`, `allclose True`
  - bf16: `maxdiff 0.125`, `allclose True`
- The simple vector epilogue (multiply by 2) is handled by the MIX
  split/VF outliner, unlike the K-loop `vadd` case: the Cube part
  (nd2nz/MMAD/Fixpipe) and the Vector part (mul/TensorView store) split
  cleanly.
- Benchmark with the same epilogue (`512x512x64`, tile 64):
  - fused-ub: 33.3 us, 1.008 TFLOPS
  - vendor+epilogue: 25.1 us, 1.335 TFLOPS
  - ratio 1.32: the UB hop and MIX split cost ~32% versus the direct
    L0C->GM fused path (which is at vendor parity).

Next: bias / activation / FP4 quantization on the UB tile, then a
UB-path benchmark sweep.


## Richer vector epilogue on UB (2026-12-09)

`matmul_fused_epilogue.py` runs `t = max(2 * tile + 1, 0)` on the UB tile:

- f16: `maxdiff 0.03125`, `allclose True`
- bf16: `maxdiff 0.25`, `allclose True`

So the UB path supports multi-op vector epilogues (scale, bias, ReLU), not
just a single multiply.

FP4 status: this tree has no Ascend FP4 quantization intrinsics.  The CANN
Python extension only provides `libdevice`/`float16`; the `fp4` hits in the
tree are NVIDIA `nv_mma_shared_layout.fp4Padded` references.  An FP4 epilogue
needs the `950DT-fp4` branch / toolchain support (FP4 type + quantizing
vector intrinsics + Fixpipe/store support).


## UB path timing variance / FP4 branch check (2026-12-09)

- The 950DT used for these runs is shared (NPUs 0-3 run vLLM); repeated runs
  of the same kernel vary by ~25-37 us.  An A/B of the UB path with and
  without the epilogue gave 36.4 us (no-epi) vs 29.2 us (epi), i.e. the
  variance dominates and the epilogue cost cannot be resolved here.
  Functional results are stable; performance comparisons are indicative only
  (vendor 25-28 us, fused GM 27-31 us, fused UB 29-36 us).
- `zhongsanming/flir` branch `950DT-fp4-scale-fix` is only 2 commits ahead of
  the base but implements `ScaleDotElemType::E2M1` (FP4 dot **inputs**), not
  an Ascend FP4 **output quant** primitive.  No Ascend FP4 quantization
  intrinsics exist in this tree, so the FP4 epilogue needs a different
  toolchain/branch.


## Doc re-read and alignment (2026-12-09)

Re-reading `TLE_TLA原语兼容.md` shows the prototype differs from the target:

- **Cube API**: the table's unified primitive is `tl.dot`; the full Tensor-core
  example is explicit `tile_pool(stages=2)` + `tile_load_l1` + `tile_mmad`
  (`clear_accum=(k==0)`, `real_m/k/n`) + `tile_fixpipe` + `tile_to_tensor` +
  stock Triton epilogue.  Our `tile_cube_launch` is a fused convenience
  wrapper; the decomposed API is not exposed.
- **K loop**: the doc uses a runtime `tl.range`, a runtime `clear_accum`, and
  two L1 stages.
- **FP4**: the doc specifies a **vector-register IR layer**
  (`tile.vreg`, `tile.vop`, `tile.vintrin`, `tile.vreg_region`,
  `vload/vstore/vcvt/pack`), not just a quant intrinsic.
- **Sync**: `tle.pipe` unification plus barrier/sync_all/mutex are not
  implemented.

Double-buffer experiment:

- Implemented a 2-stage L1 ring as `tile_alloc([2*BM, BK], L1)` +
  `tile_subview(..., [stage*BM, 0], ...)` with a runtime stage, a runtime
  `clear_accum` (i1 `init` operand), and a runtime `tl.range` loop.
- The frontend IR is correct, but `TileCubeLaunchToHIVM` does not lower
  `tile.cube_launch` when `stage_a/b` are `tile.subview` results;
  `CommonIRToHIVM` then fails.  (`TileSubviewToMemrefSubview` itself handles
  dynamic offsets.)
- Reverted to the verified `K=BK` configuration.

Next: teach `TileCubeLaunchToHIVM` to accept subview stage operands (or lower
subviews before the TV pass), then retry the doc's K loop; then expose the
decomposed `tile_load_l1`/`tile_mmad`/`tile_fixpipe` API.


## Double-buffer diagnostic: failure is in CommonIRToHIVM (2026-12-09)

Added entry/exit prints to `TileCubeLaunchToHIVM` and re-ran the 2-stage L1
pool test:

- `[TLE-CUBE] try` once, then `[TLE-CUBE] remaining=0` -> the Cube pattern
  **does** match and lowers `tile.cube_launch` with `tile.subview` stage
  operands.
- The pipeline still fails, but in the subsequent `CommonIRToHIVM` pass
  (before `TritonToLinalg`), not in the Cube lowering: the `tile.subview`
  stage buffers (dynamic offsets) are converted to `memref.subview`, and the
  flat/fractal `memref.reinterpret_cast` + `to_tensor` chain built over them
  does not lower cleanly.

Next: make the subview-based L1 stages lower cleanly in `CommonIRToHIVM`
(e.g. fold the `unrealized_cast`/reinterpret chain over `memref.subview`, or
lower `tile.subview` before the TensorView pass), then retry the doc's K loop.


## K loop unblocked: double-buffered L1 + dynamic clear_accum (2026-12-09)

The doc-style K loop now works end to end.

Two independent bugs blocked it:

1. `tile.subview` lowering crashed in `TileSubviewToMemrefSubview`: tile
   buffers are stored in **flattened 1-D memrefs** (`convertBufToMemRef`), so
   the subview pattern saw a `memref<8192xf16>` source with 2-D
   offsets/sizes/strides and `memref::SubViewOp::inferResultType` asserted
   (`staticOffsets.size() == rank`).  Fixed by re-viewing the flat source with
   the operand's `tile.buf` shape and row-major strides (a
   `memref.reinterpret_cast`) before building the subview, and by lowering
   `tile.subview` **before** `tile.alloc` is flattened.
2. The `tile.subview` stage cast produced by `getAsMemRef` used an identity
   layout while the lowered `memref.subview` is dynamic-offset strided; the
   mismatch left an illegal memref->memref unrealized cast.  Fixed by giving
   the stage cast the same `strided<[BK, 1], offset: ?>` layout so it folds
   after subview lowering.

With those fixes and `init` as a real i1 operand, the following passes:

    a_l1 = tile_alloc([2*BM, BK], f16, L1)
    b_l1 = tile_alloc([2*BK, BN], f16, L1)
    for k in range(0, K, BK):
        sa = tile_subview(a_l1, [((k//BK) % 2)*BM, 0], [BM, BK], [1, 1])
        sb = tile_subview(b_l1, [((k//BK) % 2)*BK, 0], [BK, BN], [1, 1])
        tile_cube_launch(A, B, acc, sa, sb, c_ub, init=(k == 0), ...)

Verified (`matmul_pool.py`):
`SZ=128 K=64/128/512`, `SZ=256 K=512`, `SZ=128 K=1024`, bf16 `SZ=128 K=256`
all `allclose True` (maxdiff 0.0039-0.0625 f16, 3e-5 bf16).

Gotcha: the harness must pass the element offset of the K block
(`a_offset = pid_m*BM*K + k`, `b_offset = k*N + pid_n*BN`), not `k*BK`;
with `K == BK` the two coincide, which masked this earlier.

Benchmark (`benchmark_pool.py`, 512x512x512, tile 64, 8x8 grid, 8 K steps):

    pool   29.6 us   9.072 TFLOPS
    vendor 26.7 us  10.071 TFLOPS   (ratio 1.11)

So the explicit loop is at vendor parity on the shared die, and eight K steps
cost almost the same as one K=64 step did before (the earlier 27 us figure was
latency bound, not cube bound).


## Decomposed Cube API (2026-12-09)

The doc's explicit pipeline is now exposed:

- FLIR: `tile.load_l1` (GM TensorView tile -> L1), `tile.mmad` (one L1 x L1
  product into L0C, runtime `init`, `real_m/k/n`), `tile.fixpipe` (L0C -> UB or
  GM).
- Frontend: `tile_pool([(shape, dtype, space)], stages=N)` (multi-buffered
  pool with `.stage(i).get(j)`), `tile_load_l1(view, index, out=slot)`,
  `tile_mmad(...)` -> accumulator handle, `tile_fixpipe(src, dst)`.
- Lowering: `tile.load_l1` -> `hivm.hir.nd2nz` (reusing the TensorView access
  analysis), `tile.mmad` -> `hivm.hir.mmadL1`, `tile.fixpipe` ->
  `hivm.hir.fixpipe` (nz2nd, UB or GM).  The pointer-argument legalization was
  extended to `load_l1` sources.

Design finding: **the accumulator must be an SSA token, not a buffer.**
`tile_fixpipe(acc_buffer, dst)` after a K loop lowers to a `to_tensor` read of
the L0C buffer and codegen rejects it (`'memref.alloc' op error: read before
first write`): the L0C allocation has no connected writer because the MMAD
writes go through the MMAD result tensor.  The working shape is the
`tl.dot`-style accumulator chain, with the first K block peeled:

    acc_t = tile_mmad(sa0, sb0, acc, clear_accum=True, ...)     # acc = L0C buf
    for k in range(BK, K, BK):
        ...
        acc_t = tile_mmad(sa, sb, acc_t, clear_accum=False, ...)
    tile_fixpipe(acc_t, c_ub)

The op result is the fractal (NZ) L0C tile `[M/16, N/16, 16, 16]`; the frontend
keeps it opaque and `tile_fixpipe` recovers `M/N` from it.  This is the one
place where the doc's buffer-semantics form does not map onto the current
tensor-based HIVM pipeline: an ordering token (or a real in-place buffer
effect) is needed to support `tile_mmad(...); tile_fixpipe(acc, ...)` verbatim.

Verified (`matmul_decomposed.py`): `SZ=128 K=64/128/512`, `SZ=256 K=512`, and
bf16 `SZ=128 K=256`, all `allclose True` (maxdiff 0.0-0.0625).  Regressions
(fused GM, fused UB, fused K loop) stay green.

Benchmark (`benchmark_decomposed.py`, `512x512x512`, tile 64, 8x8 grid, shared
NPU):

    decomposed   30.8 us   8.71 TFLOPS
    fused        27.7 us   9.68 TFLOPS
    vendor       27.5 us   9.77 TFLOPS

The decomposed form is ~11% slower: the loop is serialized and each iteration
re-materializes the L1 stage subview (no cross-iteration software pipelining).
That is the next optimization target, not a correctness issue.


## K-tile sweep on the decomposed API (2026-12-09)

`BKZ` makes the K-tile size independent of the M/N tile in both test drivers.
`BK=128/256` are numerically wrong in **both** the fused and the decomposed
paths (`SZ=128 K=512`, maxdiff ~200), while `BK=64` is correct.  The fused and
decomposed timings move together (BK=64: 28.7 vs 26.1 us; BK=256: 35.2 vs
28.3 us), so the K-tile limit came from the shared `nd2nz`/fractal geometry,
not from the decomposition (fixed below).


## K-loop prefetch and sync-flag findings (2026-12-09)

Tried to close the decomposed-vs-fused gap with manual double buffering:

- One-block-ahead prefetch (`load k+BK` into the other pool stage while the
  MMAD computes `k`), 2 and 3 stages, without explicit flags: numerically
  wrong (maxdiff 42-58 at K=512).  The next load overwrites a stage the
  previous MMAD may still be reading (WAR), and it was sometimes faster,
  confirming the race.
- Added per-stage `tile.set_flag`/`tile.wait_flag` around the prefetch and the
  MMAD (`MTE2 -> M` for the load, `M -> MTE2` for the release).  This exposed
  a real frontend bug: the builders passed C++ enum values to the op, which
  stored `IntegerAttr` while the accessors expect `PipeAttr`/`EventIDAttr`
  (`cast<EventIDAttr>(IntegerAttr)` assertion).  Fixed in `tle_ir.cc` by
  building the proper enum attributes for set_flag/wait_flag/pipe_barrier.
- With the attribute fix the kernel reaches the device, but the explicitly
  flagged prefetch still faults (aicore error, L1 error).  The explicit flags
  interact with the compiler-inserted MTE2/Cube synchronization (duplicate or
  unbalanced events).

Conclusion: user-level prefetch needs compiler-visible pipeline integration
(the doc's `tle.pipe` unification), not flags layered on top of the automatic
sync pass.  Until then the serialized decomposed loop is the correct form and
`tile_cube_launch` stays the fast path.  The sync builders are now usable for
future work.


## Fractal block-order fix: arbitrary tile geometry (2026-12-09)

All non-square tiles were numerically wrong, including single-block ones, while
square tiles of any size (64x64, 128x128) were correct.  That signature pointed
at the NZ (fractal) block order: the lowering built
`[rows/16, cols/16, 16, 16]` with row-block-outermost strides, but NZ stores
the **column blocks outermost**, i.e. `[N/16, M/16, 16, 16]`.  For square tiles
both spellings are byte-identical, which is why only 64x64 (and square 128x128)
worked.

Fix: swap the outer two dims/strides in both the fused `tile_cube_launch`
helper and the decomposed `tvFractalMemRef`.  Results (`sweep_geometry.py`,
fused, K=64):

    M=256 N=256 BM=128 BN=64   maxdiff 0.0147  ok
    M=256 N=256 BM=64  BN=128  maxdiff 0.0134  ok
    M=256 N=256 BM=32  BN=64   maxdiff 0.0150  ok
    M=512 N=512 BM=128 BN=128  maxdiff 0.0154  ok
    M=128 N=64  BM=128 BN=64   maxdiff 0.0078  ok  (single block)

Decomposed path with the same fix: `BK=64/128/256` all `allclose True`, and
`BM=BN=128, SZ=256, K=128` correct.  Fused and decomposed regressions at
64x64 stay green.

This removes the previous `BM=BN=BK=64` restriction entirely.


## Transpose_a / transpose_b support (2026-12-09)

The Cube lowering now honours the transpose flags in both the fused and
decomposed paths.  A transposed operand is staged in its stored shape:

- `transpose_a`: A is `[K, M]`, the L1 tile is `[BK, BM]`, GM offset is a
  column offset (`pid_m*BM`), `lda = M`.
- `transpose_b`: B is `[N, K]`, the L1 tile is `[BN, BK]`, GM offset is a row
  offset (`pid_n*BN*K`), `ldb = K`.
- The MMAD keeps the logical `real_m/real_k/real_n`, and the fractal views are
  built over the stored `[K,M]` / `[N,K]` shapes.

`matmul_transpose.py` (fused, 2x2 and single block, all four TA/TB
combinations) and `matmul_decomposed_tb.py` (decomposed, B `[N,K]`, SZ=128 and
256) are all `allclose True`.

Pitfall for hand-written kernels: with `transpose_a` the A GM offset is a
column offset (`pid_m*BM`), not `pid_m*BM*lda`; using the row stride there
silently reads past the tile on multi-block grids.


## Dtype coverage and transpose composition (2026-12-09)

Dtype matrix on the fused Cube path (`matmul_dtype.py`, 128x64x128, tile 64):

    f16  -> f16   maxdiff 0.012   ok
    bf16 -> bf16  maxdiff 0.086   ok
    f16  -> f32   maxdiff 0.00001 ok
    bf16 -> f32   maxdiff 0.00000 ok
    f32  -> f32   maxdiff 0.00000 ok

So the explicit path already covers f16/bf16/f32 inputs and a float32 drain
(the Fixpipe `pre_quant` is `NO_QUANT` for f32, `F322F16/F322BF16` otherwise).

Composition: the decomposed K loop (2-stage pool, runtime `clear_accum`) with
`transpose_b` (B stored `[N, K]`) computes `A @ B^T` correctly for
`SZ=128/256, K=512` (`matmul_decomposed_tb_loop.py`, maxdiff 0.030/0.031).


## Boundary (non-multiple) shapes (2026-12-09)

The decomposed path now handles tiles that do not divide M/N/K.  In
`TileLoadL1ToHIVM` the GM tile is restricted to its in-bounds prefix
(`emitPrefixSubview` on the TensorView valid lengths) and the L1 stage is
zero-padded through `nd2nz`'s `init_out_buffer` + `pad_value` operands.  With
the padded stage the MMAD reads full tiles safely; partial M/N results are
discarded by `tile_store`, which already writes only the valid prefix.

Verified (`matmul_boundary.py`, `ceil` grid):

    M=N=130 K=70   maxdiff 0.0143  allclose True
    M=N=200 K=130  maxdiff 0.0154  allclose True
    M=N=64  K=64   maxdiff 0.0078  allclose True (aligned regression)

All other regressions stay green (decomposed K loop, TB loop, fused GM/UB,
full geometry sweep).

Note: the fused `tile_cube_launch` is still aligned-only - it takes raw GM
pointers + offsets and has no view extents, so it cannot compute valid
lengths.  Boundary support lives in the TensorView-based decomposed API.


## Boundary + transpose composition, and the buffer-form accumulator revisited

`matmul_boundary_tb.py` combines non-multiple shapes, `transpose_b`
(B `[N,K]`) and the K loop: `SZ=130 K=130` and `SZ=200 K=70` are both
`allclose True`, so the padded-load boundary support composes with transposes.

Re-tested the document's verbatim accumulator form
(`tile_mmad(sa, sb, acc, ...)` with the result unassigned, then
`tile_fixpipe(acc, c_ub)`).  After the recent lowering fixes it now *compiles*
(the old "read before first write" from PlanMemory is gone), but the result is
wrong even for a single K block (maxdiff ~49).  Cause: the MMAD result is
unused, so bufferization does not write the L0C outs tensor back into the
`acc` memref; the post-loop `to_tensor(acc)` reads an uninitialized buffer.
The tensor-chain form (`acc_t = tile_mmad(...)`, `tile_fixpipe(acc_t, ...)`)
is still required.  A compiler-side fix would need the MMAD lowering to
materialize its result back into the accumulator buffer when the result is
unused (or a real in-place buffer effect).


## Decomposed drains: L0C -> GM and L0C -> UB (2026-12-09)

`tile_fixpipe` now accepts a GM pointer as its destination, so the decomposed
API exposes the design's two explicit drains:

    tile_fixpipe(acc_t, C, c_offset=pid_m*BM*N + pid_n*BN, ldc=N)  # GM
    tile_fixpipe(acc_t, c_ub)                                       # UB + epilogue

`matmul_decomposed_gm.py` (2-stage K loop, direct GM drain) is correct for
`SZ=128/256, K=512`.  The GM drain writes a full `[BM, BN]` tile, so it is
aligned-only (a boundary block would write past the matrix); boundary shapes
must use the UB drain where `tile_store` masks the valid prefix.


## Verbatim buffer-form accumulator now works (2026-12-09)

The document's form

    for k in tl.range(0, K, BK):
        tile_load_l1(...)
        tile_mmad(sa, sb, acc, clear_accum=(k == 0), real_m=BM, real_k=BK, real_n=BN)
    tile_fixpipe(acc, c_ub)

now works, without the user threading a tensor.  A pre-lowering rewrite in the
TensorView pass turns the buffer form into the equivalent chain form:

- find a `tile.fixpipe` whose source is an accumulator buffer and a matching
  `tile.mmad` that writes it (dominating, or inside the enclosing `scf.for`);
- rebuild the loop with an extra tensor iter_arg (fractal L0C type) and yield
  the MMAD result;
- feed the iter_arg back into the `tile.mmad` accumulator operand, so the
  loop-carried value is the real accumulator and stays used (the MMAD was
  previously DCE'd, which is why the post-loop fixpipe read uninitialized
  memory);
- point the `tile_fixpipe` at the loop result.

Verified with `matmul_doc_form.py`: `K=64/128/512`, maxdiff 0.008-0.031,
all `allclose True`.  All other regressions (chain form, GM drain, boundary,
boundary+TB, fused GM/UB, transposes) stay green.


## Fused-path boundaries: m_size/n_size/k_size (2026-12-09)

`tile_cube_launch` now takes optional `m_size`/`n_size`/`k_size` extents
(0 = unbounded).  With them the fused lowering:

- derives each tile's (row, col) from its element offset and leading dim, so
  the transpose layouts are covered too;
- clamps the nd2nz GM source to the valid prefix and zero-pads the L1 stage
  (`init_out_buffer` + `pad_value`), like the decomposed path;
- clamps the Fixpipe GM destination to the valid M/N prefix, so boundary
  blocks write only in-bounds elements (the Fixpipe accepts a dynamic-sized
  subview).

Verified (`matmul_fused_boundary.py`):

    gm drain  M=N=130 K=64    maxdiff 0.0133  ok
    gm drain  M=N=128 K=64    maxdiff 0.0125  ok (aligned)
    K loop    M=N=64  K=70    maxdiff 0.0078  ok
    K loop    M=N=64  K=128   maxdiff 0.0140  ok
    K loop    M=N=130 K=130   maxdiff 0.0155  ok

All existing regressions (fused GM/UB, fused K loop, decomposed, doc form,
transposes, geometry sweep) stay green.


## Element-index TensorView: make_strided_view (2026-12-09)

Bound `tv.make_strided_view` and exposed `tle.make_strided_view(ptr, shape,
strides, tile=..., traversal=...)` in the TLE frontend.  With `traversal=(1,1)`
the view is indexed by element coordinates instead of tile coordinates, so the
document's load form works verbatim:

    a_view = tle.make_strided_view(A, (M, K), (K, 1), tile=(BM, BK),
                                   traversal=(1, 1))
    tile_load_l1(a_view, [pid_m * BM, k], out=sa)

`matmul_element_index.py` (K loop, 2-stage pool, UB drain) is correct for
`SZ=128 K=512` and for boundary `SZ=130 K=130` (the valid-length logic uses the
element index directly).  All regressions stay green.
