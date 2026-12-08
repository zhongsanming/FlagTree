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
