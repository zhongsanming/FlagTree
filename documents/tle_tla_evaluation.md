# TLE/TLA on Ascend 950DT — interim evaluation

## Status

| item | state |
|---|---|
| vendor `tl.dot` + TensorView store baseline | green (`maxdiff 0.015625`, `allclose True`) |
| explicit fused Cube primitive (`nd2nz` → `mmadL1` → `fixpipe`) | green for `K = BK` (64) |
| multi-block M/N (offsets + leading dims) | green (`128x128x64`, 2x2 grid; `256x256x512`) |
| K > BK accumulation | green: 2-stage L1 pool + runtime `clear_accum` (K up to 1024) |
| L0C → UB + vector epilogue | green (f16/bf16, multiply epilogue) |
| Richer vector epilogue (scale+bias+ReLU) | green |
| FP4 quantization epilogue | blocked: no Ascend FP4 intrinsics in this tree |
| custom NPUIR compiler rebased on CANN `ff18b9eea` | rebased, built, verified |
| stock CANN compiler path | green (fallback / comparison) |

Branches (all `tle-tla-principle`):
`zhongsanming/FlagTree`, `zhongsanming/flir`, `zhongsanming/FlagTree-AscendNPU-IR`.

## API as implemented

```python
a_l1 = tile_alloc([BM, BK], dtype, L1)
b_l1 = tile_alloc([BK, BN], dtype, L1)
acc  = tile_alloc([BM, BN], f32, L0C)
tile_cube_launch(A, B, acc, a_l1, b_l1, C,
                 a_offset=..., b_offset=..., c_offset=...,
                 lda=K, ldb=N, ldc=N, init=True, skip_fixpipe=False)
tile_cube_wait()
```

- GM inputs `A/B`, L1 staging buffers, L0C accumulator, GM output `C`.
- `offsets` + `lds` make a program grid address arbitrary tiles without
  pointer arithmetic in the lowering.
- `skip_fixpipe` was intended for K accumulation; it is not yet usable.

## User-friendliness

Good:
- One fused op expresses the whole Cube tile pipeline; no UB staging and no
  manual copy/fixpipe/store sequence for the common case.
- Offsets + leading dimensions match how a Triton kernel naturally addresses
  tiles, so the grid/K loop can be written in Python.
- Working examples and a benchmark are in
  `test/CommonIR/Ascend/tle_tla/`.

Rough edges:
- Address-space objects (`L1`, `L0C`) must be passed as `tl.constexpr`
  arguments: the JIT re-creates the module-level objects between compile and
  launch and trips its “global changed” check otherwise.
- K-loop ergonomics: the loop works with a runtime `init` operand, but the
  user must hand-roll a 2-stage L1 pool with `tile_subview` and the per-step
  GM element offsets; `tile_pool`/`tile_load_l1`/`tile_mmad` are not exposed
  yet.
- Tile buffers are flattened to 1-D memrefs internally; subviews are lowered
  back to 2-D views, which is invisible to users but constrains future tiling.
- Debug builds: a plain `ninja` fails on CANN's new BMU dialect; use
  `ninja libtriton.so`, or fix the NPUIR/BMU integration.
- The compiler choice matters: the bundled NPUIR build must match CANN's
  source generation, otherwise the same IR faults at the
  `set_mte2_nz_para`/`mma_tile` level.

## Performance

`benchmark_pool.py`, `512x512x512`, tile 64, 8x8 grid, 8 K steps (shared
NPU, indicative):

    pool (explicit K loop)  29.6 us   9.07 TFLOPS
    vendor tl.dot           26.7 us  10.07 TFLOPS   (ratio 1.11)

The earlier 512x512x64 numbers were latency bound; with 8 K steps the Cube
pipe is fed and the explicit path reaches vendor parity.

M=N=512, K=64, tile 64, 8x8 grid, Ascend 950DT (single NPU):

```
fused TLE Cube   29.4-30.7 us   1.09-1.14 TFLOPS
vendor tl.dot    27.4 us        1.22 TFLOPS
ratio            1.07-1.12
```

Both match the fp32 reference to the same fp16 rounding (maxdiff 0.01514).

Why the fused path is slightly slower:
- every program drains L0C → GM with Fixpipe; the vendor path also drains, so
  this is not the main cost;
- single-buffered `nd2nz` (no L1 double buffering / no overlap with the MMAD);
- K is only 64, so the Cube pipeline sees one MMA per program and launch/sync
  overhead dominates;
- no K pipelining.

The interesting performance work (K > 64, double buffering, tile size sweep)
is blocked by the K-accumulation issue.

## Implementation difficulty

- **Frontend/FLIR**: moderate. Added TensorView support, a TLE `cube_launch`
  with geometry, and `nd2nz`/`mmad`/`fixpipe` lowering. FLIR is a clean place
  to own these ops.
- **Lowering**: moderate. The main subtleties are flat vs rank-4 fractal
  memrefs, PlanMemory alias tracking through `reinterpret_cast`, and the
  nd2nz 2-D→4-D operand contract.
- **Compiler integration**: high. The hard parts are outside the frontend:
  core-type inference, MixCV splitting, layout inference, the `vadd`
  decomposition for `init=false`, VF outlining, and the NPUIR build/version
  coupling. The rebase from `efb714158` to CANN `ff18b9eea` was necessary to
  make the fused IR run.

## Robustness limits

- bf16 works (`maxdiff 0.09`).
- Only `BM=BN=64, BK=64` is correct for the multi-block geometry; 32/128 M/N
  tiles with BK=64 give wrong results.
- `transpose_a`/`transpose_b` are not implemented in the geometry yet.

## K > BK accumulation (resolved)

Earlier attempts failed for two reasons that were both lowering bugs, not
missing hardware support:

- Static unroll with `init=false` produced `hivm.hir.vadd` because the
  accumulate reached `NormalizeMatmul` as a tensor op; a **runtime `init`
  operand** into `mmadL1` keeps it a Cube op.
- The runtime loop then failed in `TileSubviewToMemrefSubview`: tile buffers
  are flattened to 1-D memrefs, and the subview was rebuilt with a rank
  mismatch (assert in `inferResultType`), plus an identity-layout stage cast
  that could not fold into the dynamic-offset `memref.subview`.
- Fixed by re-viewing the flat source with the buffer's 2-D shape, lowering
  `tile.subview` before the alloc flattening, and giving the stage cast the
  dynamic strided layout.

Result: `K=64/128/512/1024`, f16 and bf16, multi-block, all correct.
Double-buffered L1 (2 stages) is expressed as
`tile_alloc([2*BM, BK]) + tile_subview(...)`.

## Design recommendations

1. **Keep the fused primitive**, but also expose the decomposed pieces
   (`tile_nd2nz`/`tile_cube_mma`/`tile_fixpipe`) so users can build epilogues
   and K loops explicitly. The fused op is a convenience wrapper.
2. **Two explicit drains**: `L0C→GM` (all-Cube, this milestone) and
   `L0C→UB` (MIX, vector epilogue / FP4). Make the drain a parameter, not a
   hidden default.
3. **Geometry via tensor views or explicit `ld`/offset operands** (done) —
   avoid pointer arithmetic in TLE.
4. **Make the accumulate path Cube-only**: pass the accumulator as an L0C
   buffer and keep `init` as a real operand; teach the pipeline not to
   decompose MMAD accumulation into `vadd`.
5. **Pin the toolchain**: record the CANN/NPUIR/FLIR/LLVM SHAs and use the
   `tle-tla-principle` mirrors; add the BMU dialect to the FlagTree build.
6. **Multi-buffer nd2nz and K pipelining** once the K loop works; likely the
   largest performance win.

## Next steps (priority)

1. Expose the doc's decomposed API (`tile_pool(stages=2)`,
   `tile_load_l1`, `tile_mmad(clear_accum, real_m/k/n)`, `tile_fixpipe`) on
   top of the working lowering.
2. UB drain + vector epilogue: done (scale/bias/ReLU); FP4 needs the
   vector-register layer / toolchain support.
3. Add transpose/non-multiple-of-16 robustness tests.
4. Multi-buffer `nd2nz` + software pipelining inside the K loop (the loop is
   currently serialized: load -> mmad -> fixpipe each step).
5. Finish the BMU build integration so a plain `ninja` is green.
