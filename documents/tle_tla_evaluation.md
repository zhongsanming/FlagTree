# TLE/TLA on Ascend 950DT — evaluation

Status as of 2026-12-09.  Target: Ascend 950DT, CANN 9.3.0.P257.
Branches (all `tle-tla-principle`): `zhongsanming/FlagTree` (`0f1320f`),
`zhongsanming/flir` (`1ef51cb`), `zhongsanming/FlagTree-AscendNPU-IR`
(`f8b7793cc`, rebased on CANN `ff18b9eea`).

The work has two layers: a vendor-equivalent baseline (`tl.dot` + TensorView
store) and an **explicit Cube path** built on new TLE primitives.  The explicit
path is the part evaluated here.

## 1. Capability matrix

| capability | state | evidence |
|---|---|---|
| vendor `tl.dot` + TensorView store | green | `matmul_tv_store.py` (maxdiff 0.015625) |
| fused Cube `nd2nz -> mmadL1 -> fixpipe` | green | `matmul_fused_cube.py` |
| multi-block M/N (offsets + leading dims) | green | 2x2, 8x8 grids |
| K > BK accumulation (2-stage L1 pool, runtime `clear_accum`) | green to K=1024 | `matmul_pool.py` |
| decomposed API (`tile_pool`/`tile_load_l1`/`tile_mmad`/`tile_fixpipe`) | green | `matmul_decomposed.py` |
| arbitrary tile geometry (`BM/BN` 32-128, `BK` 64-256) | green | `sweep_geometry.py` |
| `transpose_a` / `transpose_b` | green, fused + decomposed | `matmul_transpose.py`, `matmul_decomposed_tb*` |
| dtype coverage (f16/bf16/f32 in, f16/bf16/f32 out) | green | `matmul_dtype.py` |
| boundary (non-multiple) shapes | green, both paths | `matmul_boundary*.py`, `matmul_fused_boundary.py` |
| two drains: L0C->GM and L0C->UB | green | `matmul_decomposed_gm.py`, `matmul_fused_ub.py` |
| vector epilogue on UB | green (multiply; scale+bias+ReLU) | `matmul_fused_epilogue.py` |
| verbatim document accumulator form | green | `matmul_doc_form.py` |
| element-index TensorView loads | green | `matmul_element_index.py` |
| FP4 output quantization | **blocked** | no Ascend FP4 convert intrinsic in this tree |

## 2. API

Fused convenience form (one op per K block):

```python
a_l1 = tile_alloc([BM, BK], dtype, L1)
b_l1 = tile_alloc([BK, BN], dtype, L1)
acc  = tile_alloc([BM, BN], f32, L0C)
tile_cube_launch(A, B, acc, a_l1, b_l1, C,
                 a_offset=..., b_offset=..., c_offset=...,
                 lda=K, ldb=N, ldc=N,
                 init=(k == 0), transpose_a=False, transpose_b=False,
                 m_size=M, n_size=N, k_size=K)   # 0 = unbounded
tile_cube_wait()
```

Decomposed form (closest to the design document):

```python
a_pool = tile_pool([([BM, BK], dtype, L1)], stages=2)
a_view = tle.make_tensor_view(A, (M, K), (K, 1), tile=(BM, BK))   # tile indices
# or: tle.make_strided_view(A, (M, K), (K, 1), tile=(BM, BK), traversal=(1, 1))
for k in range(0, K, BK):
    sa = a_pool.stage((k // BK) % 2).get(0)
    tile_load_l1(a_view, [pid_m, k // BK], out=sa)
    tile_mmad(sa, sb, acc, clear_accum=(k == 0), real_m=BM, real_k=BK, real_n=BN)
tile_fixpipe(acc, c_ub)          # buffer form, or acc_t chain, or direct GM
```

Lowering map: `tile_load_l1` -> `hivm.hir.nd2nz`, `tile_mmad` ->
`hivm.hir.mmadL1`, `tile_fixpipe` -> `hivm.hir.fixpipe` (`nz2nd`, GM or UB).
The document's buffer form is rewritten automatically: the K loop is rebuilt
with a loop-carried accumulator tensor that is fed back into the MMAD, so the
post-loop fixpipe consumes the real accumulated value.

## 3. User-friendliness

Good:
- The fused op covers the common case with one call; the decomposed ops give
  explicit control when needed.
- Offset + leading-dimension addressing maps directly onto a Triton grid/K
  loop; no pointer arithmetic in the lowering.
- Boundaries are opt-in: `m_size`/`n_size`/`k_size` on the fused op, padded
  loads on the decomposed path.

Rough edges:
- Address-space objects (`L1`, `L0C`, `UB`) must be passed as `tl.constexpr`
  arguments (the JIT recreates module-level objects between compile and
  launch).
- Tile buffers are flattened to 1-D memrefs internally and subviews are
  rebuilt as 2-D views; invisible to users, but it constrains future tiling.
- Two index conventions coexist: tile-grid (`[pid_m, k // BK]`) for partition
  views and element (`[pid_m*BM, k]`) for `make_strided_view(..., traversal=(1,1))`.
- A plain `ninja` is not green (CANN BMU headers vs the NPUIR LLVM pin); use
  `ninja -C build/... libtriton.so`.
- The bundled NPUIR compiler must match the source generation, otherwise the
  same IR faults at `set_mte2_nz_para`/`mma_tile`.

## 4. Performance (indicative)

The 950DT used here is shared (other NPUs run vLLM), so repeated runs vary by
5-10%.  `512x512x512`, tile 64, 8x8 grid, 8 K steps:

    vendor tl.dot           27.5 us   9.77 TFLOPS
    fused tile_cube_launch  27.7 us   9.68 TFLOPS
    decomposed doc API      30.8 us   8.71 TFLOPS  (~1.11x fused)

The fused path is at vendor parity.  The decomposed path is ~11% slower because
the K loop is serialized (load -> mmad each step) and the L1 stage subview is
re-materialized per iteration; closing that needs compiler-side pipelining
(see section 6).  Earlier `K=64` numbers were latency bound.

## 5. Implementation difficulty

- Frontend/FLIR: moderate.  New ops (`load_l1`/`mmad`/`fixpipe`), builder
  bindings, enum-attribute handling, and the pool/subview helpers.
- Lowering: moderate-high.  The hard parts were the NZ fractal block order
  (`[N/16, M/16, 16, 16]`, byte-identical to the wrong order only for square
  tiles), flattened-tile memref/subview legality, padded DMA (`init_out_buffer`
  + `pad_value` + valid-prefix subviews), and bufferization: an unused MMAD
  result is dead-code-eliminated, so the buffer-form accumulator had to be
  rewritten into a loop-carried tensor before lowering.
- Compiler integration: high.  MixC/core assignment, PlanMemory aliasing, and
  the sync-insertion pass are the recurring sources of surprising failures.
  `tile.set_flag`/`wait_flag` had a real bug (enum operands stored as
  `IntegerAttr`); fixed, but user-level prefetch still conflicts with the
  auto-inserted synchronization.

## 6. Known limits / remaining work

1. **FP4 quantization**: the UB epilogue path is ready, but this CANN tree has
   no Ascend FP4 convert/pack intrinsic; needs a toolchain that exposes it plus
   the `tile.vreg`/`vop`/`vintrin` layer from the design document.
2. **Compiler-side K-loop pipelining / `tle.pipe`**: a manual one-block-ahead
   prefetch is wrong without synchronization, and explicit
   `set_flag`/`wait_flag` around it faults against the auto-sync pass.  The
   correct fix is inside the HIVM sync/pipeline pass, not user flags.
3. **Build hygiene**: plain `ninja` (BMU integration + one LLVM for FlagTree
   and NPUIR).
4. **Edge cases**: a loop with multiple accumulator buffers/MMADs picks the
   first match in the buffer-form rewrite; needs a per-buffer mapping if used.
5. **Performance measurement**: an isolated NPU would be needed for reliable
   tuning (multi-buffering, tile sizes).

## 7. Design recommendations

1. **Keep both forms.** The fused primitive is the right default; the
   decomposed primitives are needed for explicit pipelines, epilogues and
   boundary handling.
2. **Make the accumulator a first-class SSA token** (as `tl.dot` does).  We
   implemented this as an automatic loop-carried rewrite so the document's
   buffer form also works, but the token form is the simpler contract for the
   compiler.
3. **Make the drain explicit** (GM vs UB).  We expose both; the UB drain is
   the only safe route for boundary epilogues.
4. **Express boundaries with extents (fused) or valid-prefix views
   (decomposed)**, and pad the on-chip stage rather than masking the compute.
5. **Do synchronization/pipelining in the compiler.**  The hardware event
   space is static and the auto-sync pass already owns it; user-level flags
   should not be layered on top.
6. **Pin the toolchain.**  Record CANN/NPUIR/FLIR/LLVM SHAs and build
   everything against one LLVM; the current FlagTree/NPUIR LLVM coupling is the
   main source of build friction.
7. **NZ layout must be treated as a documented contract** (`[N/16, M/16, 16,
   16]`); the square-tile coincidence cost us the whole non-square geometry
   once.

## 8. Tests

`test/CommonIR/Ascend/tle_tla/`:
`tensorview_copy.py`, `matmul_tv_store.py`, `matmul_fused_cube.py`,
`benchmark_fused_cube.py`, `matmul_fused_ub.py`, `benchmark_fused_ub.py`,
`matmul_fused_epilogue.py`, `sweep_fused_cube.py`, `benchmark_ub_ab.py`,
`matmul_pool.py`, `benchmark_pool.py`, `matmul_decomposed.py`,
`benchmark_decomposed.py`, `matmul_decomposed_tb.py`,
`matmul_decomposed_tb_loop.py`, `matmul_decomposed_gm.py`,
`matmul_boundary.py`, `matmul_boundary_tb.py`, `matmul_fused_boundary.py`,
`matmul_doc_form.py`, `matmul_transpose.py`, `matmul_dtype.py`,
`matmul_element_index.py`, `sweep_geometry.py`.

Run pattern:

```
ROOT=/data1/zsm/pipet-workspace/opencode-tle
. "$ROOT/env.sh"
export ASCEND_RT_VISIBLE_DEVICES=4 TRITON_ALWAYS_COMPILE=1
unset TRITON_ASCEND_BISHENGIR
SZ=128 KZ=512 python "$ROOT/src/FlagTree/test/CommonIR/Ascend/tle_tla/matmul_decomposed.py"
```
