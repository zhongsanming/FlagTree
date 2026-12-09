# TLE/TLA on Ascend 950DT — interim evaluation

## Status

| item | state |
|---|---|
| vendor `tl.dot` + TensorView store baseline | green (`maxdiff 0.015625`, `allclose True`) |
| explicit fused Cube primitive (`nd2nz` → `mmadL1` → `fixpipe`) | green, including a K loop (`matmul_pool`) |
| multi-block M/N (offsets + leading dims) | green (`128x128x64`, 2x2 grid; `256x256x512`) |
| K > BK accumulation | green: 2-stage L1 pool + runtime `clear_accum` (K up to 1024) |
| decomposed API (`tile_pool`/`tile_load_l1`/`tile_mmad`/`tile_fixpipe`) | green: K loop, UB drain, f16/bf16 |
| tile geometry (`BM/BN` 32-128, `BK` 64-256) | green after the NZ block-order fix |
| `transpose_a` / `transpose_b` | green (fused + decomposed, multi-block) |
| dtype coverage | green: f16/bf16/f32 inputs, f16/bf16/f32 drain |
| K loop + `transpose_b` composition | green (`SZ=256, K=512`, B stored `[N,K]`) |
| boundary (non-multiple) shapes | green in both paths (padded L1; fused `m/n/k` extents) |
| decomposed drains | both: L0C->GM (aligned, direct) and L0C->UB (epilogue/boundary) |
| verbatim buffer-form accumulator | green (automatic loop-carried rewrite) |
| element-index TensorView (`make_strided_view`) | green (doc's `[pid_m*BM, k]` load form) |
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

The decomposed form (closest to the design document):

```python
a_pool = tile_pool([([BM, BK], dtype, L1)], stages=2)
a_view = tle.make_tensor_view(A, (M, K), (K, 1), tile=(BM, BK))
sa = a_pool.stage(0).get(0)
tile_load_l1(a_view, [pid_m, 0], out=sa)
acc_t = tile_mmad(sa, sb, acc, clear_accum=True, real_m=BM, real_k=BK, real_n=BN)
for k in range(BK, K, BK):
    sa = a_pool.stage((k // BK) % 2).get(0)
    tile_load_l1(a_view, [pid_m, k // BK], out=sa)
    acc_t = tile_mmad(sa, sb, acc_t, clear_accum=False, real_m=BM, real_k=BK, real_n=BN)
tile_fixpipe(acc_t, c_ub)
```

The `acc_t` chain is optional now: the buffer form
(`tile_mmad(..., acc, ...)` then `tile_fixpipe(acc, c_ub)`) is rewritten into
this chain automatically (loop-carried accumulator + MMAD result feed-back),
so the document's verbatim form works.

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
- Accumulator ergonomics: `tile_mmad` returns an opaque fractal (NZ)
  accumulator tensor that must be threaded through the K loop
  (`acc_t = tile_mmad(sa, sb, acc_t, ...)`); the doc's buffer form
  `tile_mmad(...); tile_fixpipe(acc, ...)` still needs a compiler-visible
  ordering token.
- The first K block is peeled so the accumulator handle starts from the L0C
  buffer; the loop itself is written with `tile_pool(stages=2)`.
- `tile_load_l1` accepts either tile-grid indices (`[pid_m, k // BK]`) or
  element indices via `make_strided_view(..., traversal=(1, 1))`, which
  matches the document's `[pid_m * BM, k]` form.
- Boundary shapes work in both paths: the decomposed path pads `tile_load_l1`,
  the fused path takes optional `m_size`/`n_size`/`k_size` extents (0 =
  unbounded) and clamps both the nd2nz source and the Fixpipe destination.
- Tile buffers are flattened to 1-D memrefs internally; subviews are lowered
  back to 2-D views, which is invisible to users but constrains future tiling.
- Debug builds: a plain `ninja` fails on CANN's new BMU dialect; use
  `ninja libtriton.so`, or fix the NPUIR/BMU integration.
- The compiler choice matters: the bundled NPUIR build must match CANN's
  source generation, otherwise the same IR faults at the
  `set_mte2_nz_para`/`mma_tile` level.

## Performance

`benchmark_pool.py` / `benchmark_decomposed.py`, `512x512x512`, tile 64,
8x8 grid, 8 K steps (shared NPU, indicative):

    fused tile_cube_launch  27.7 us   9.68 TFLOPS
    decomposed doc API      30.8 us   8.71 TFLOPS   (~1.11x fused)
    vendor tl.dot           27.5 us   9.77 TFLOPS

The decomposed path is correct but ~11% slower than fused/vendor because the
K loop is serialized (load -> mmad each step) and the L1 stage subview is
re-materialized per iteration.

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
- Tile geometry is general after the NZ block-order fix: `BM/BN` 32-128
  (square and non-square) and `BK` 64/128/256 are correct in both the fused and
  decomposed paths.  The earlier failures came from assuming
  `[M/16, N/16, 16, 16]` block order; NZ is `[N/16, M/16, 16, 16]`, which is
  byte-identical only for square tiles.
- `transpose_a`/`transpose_b` are now implemented in the geometry (transposed
  operands are staged as `[K,M]` / `[N,K]`); verified in the fused and
  decomposed paths.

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

1. **Keep the fused primitive and the decomposed pieces** (now both exist:
   `tile_cube_launch` and `tile_pool`/`tile_load_l1`/`tile_mmad`/`tile_fixpipe`).
   Give the accumulator a real SSA token so the doc's buffer-semantics
   `tile_fixpipe(acc, ...)` works without peeling the first K block.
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

1. FP4 output quantization: the decomposed UB drain is ready, but this tree has
   no Ascend FP4 quant intrinsic, so it needs the vector-register layer plus a
   toolchain that exposes the convert.
2. Verbatim buffer-form accumulator: done (automatic loop-carried rewrite).
   Remaining edge: a loop with multiple accumulator buffers/MMADs picks the
   first match, which should be refined if that pattern is needed.
3. Compiler-side K-loop pipelining (`tle.pipe`): a manual one-block-ahead
   prefetch is wrong without sync, and explicit `set_flag`/`wait_flag` around
   it faults against the auto-inserted sync.  The flag builders are fixed.
4. Fused-path boundary support: done (optional `m_size`/`n_size`/`k_size`;
   clamped nd2nz source and Fixpipe destination).
5. Build hygiene: finish the BMU integration so a plain `ninja` is green.
