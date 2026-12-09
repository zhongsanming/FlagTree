/*
 * Copyright 2018-2020 Philippe Tillet
 * Copyright 2020-2022 OpenAI
 * Copyright 2025-     FlagOS Contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

//===----------------------------------------------------------------------===//
// CommonIRToHIVM — Lowers CommonIR dialect ops to HIVM (Ascend NPU) dialect
// ops.
//
// Strategy: greedy rewrite runs patterns iteratively to fixed point.
//   Step 1: tile.alloc → memref.alloc (produces memref with
//   #hivm.address_space) Step 2: tile.to_tensor → RAUW: replace all uses of
//   result with src operand,
//           then erase. The src is now memref (from Step 1), consumers get
//           memref instead of tensor, bridged by UnrealizedConversionCast.
//   Step 3: tile.copy → hivm.copy (tile.* src, on-chip DMA)
//                    or memref.copy (!tt.ptr src, GM↔local DMA; the ptr is
//                    bridged to memref via UnrealizedConversionCast)
//           tile.store_tensor → hivm.copy.
//   Step 4: tile.load/store → hivm.load/store
//   Step 5: sync ops → hivm sync ops
//===----------------------------------------------------------------------===//

#include "ascend/include/CommonIRToHIVM/Passes.h"

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "llvm/Support/LogicalResult.h"

using namespace mlir;
namespace tile = mlir::triton::tile;
namespace hivm = mlir::hivm;

namespace mlir {
namespace triton {
#define GEN_PASS_DEF_COMMONIRTOHIVM
#include "ascend/include/CommonIRToHIVM/Passes.h.inc"
} // namespace triton
} // namespace mlir

// =============================================================================
// Common Helpers
// =============================================================================

static bool isOneToOne(UnrealizedConversionCastOp op) {
  return op.getInputs().size() == 1 && op->getNumResults() == 1;
}

/// Return true if \p op is an annotation.mark operation.
static bool isAnnotationMark(Operation *op) {
  return op->getName().getStringRef() == "annotation.mark";
}

static Value castDefaultMemrefToGM(Value value, Location loc,
                                   PatternRewriter &rewriter) {
  auto memrefTy = dyn_cast<MemRefType>(value.getType());
  if (!memrefTy || memrefTy.getMemorySpace())
    return value;

  auto gmSpace = hivm::AddressSpaceAttr::get(rewriter.getContext(),
                                             hivm::AddressSpace::GM);
  auto gmTy = MemRefType::get(memrefTy.getShape(), memrefTy.getElementType(),
                              memrefTy.getLayout(), gmSpace);
  return rewriter.create<memref::MemorySpaceCastOp>(loc, gmTy, value);
}

static hivm::AddressSpace mapMemSpaceToHIVM(tile::MemorySpace tileSpace) {
  switch (tileSpace) {
  case tile::MemorySpace::GM:
    return hivm::AddressSpace::GM;
  case tile::MemorySpace::L1:
    return hivm::AddressSpace::L1;
  case tile::MemorySpace::L0A:
    return hivm::AddressSpace::L0A;
  case tile::MemorySpace::L0B:
    return hivm::AddressSpace::L0B;
  case tile::MemorySpace::L0C:
    return hivm::AddressSpace::L0C;
  case tile::MemorySpace::UB:
    return hivm::AddressSpace::UB;
  // Generic GPU memory spaces (Global/Shared/Local/Register) have no HIVM
  // counterpart and should never reach this lowering pass.
  case tile::MemorySpace::Global:
  case tile::MemorySpace::Shared:
  case tile::MemorySpace::Local:
  case tile::MemorySpace::Register:
    llvm_unreachable(
        "unsupported generic memory space in CommonIR-to-HIVM lowering");
  }
  llvm_unreachable("unknown CommonIR memory space");
}

static MemRefType convertBufToMemRef(tile::BufType bufTy) {
  auto shape = bufTy.getShape();
  auto elemTy = bufTy.getElementType();
  auto space = bufTy.getMemorySpace();
  auto *ctx = elemTy.getContext();
  return MemRefType::get(
      llvm::SmallVector<int64_t>(shape), elemTy, MemRefLayoutAttrInterface{},
      hivm::AddressSpaceAttr::get(ctx, mapMemSpaceToHIVM(space)));
}

static MemRefType convertTensorToMemRef(tile::TensorType tensorTy) {
  auto shape = tensorTy.getShape();
  auto elemTy = tensorTy.getElementType();
  auto space = tensorTy.getMemorySpace();
  auto *ctx = elemTy.getContext();
  return MemRefType::get(
      llvm::SmallVector<int64_t>(shape), elemTy, MemRefLayoutAttrInterface{},
      hivm::AddressSpaceAttr::get(ctx, mapMemSpaceToHIVM(space)));
}

/// Get the underlying memref value, converting tile/builtin tensor types to
/// memref.
static Value getAsMemRef(Value val, PatternRewriter &rewriter) {
  if (isa<MemRefType>(val.getType()))
    return val;
  // Look through UnrealizedConversionCast
  if (auto cast = val.getDefiningOp<UnrealizedConversionCastOp>()) {
    if (cast->getNumResults() == 1 && cast->getNumOperands() == 1) {
      auto inner = cast->getOperand(0);
      if (isa<MemRefType>(inner.getType()))
        return inner;
    }
  }
  // Convert tile/builtin types to memref
  Type targetTy;
  if (auto bufTy = dyn_cast<tile::BufType>(val.getType()))
    targetTy = convertBufToMemRef(bufTy);
  else if (auto tensorTy = dyn_cast<tile::TensorType>(val.getType()))
    targetTy = convertTensorToMemRef(tensorTy);
  else if (auto rankedTy = dyn_cast<RankedTensorType>(val.getType())) {
    auto elemTy = rankedTy.getElementType();
    if (auto ptrElemTy = dyn_cast<triton::PointerType>(elemTy)) {
      auto gmSpace = hivm::AddressSpaceAttr::get(val.getType().getContext(),
                                                 hivm::AddressSpace::GM);
      targetTy =
          MemRefType::get(rankedTy.getShape(), ptrElemTy.getPointeeType(),
                          MemRefLayoutAttrInterface{}, gmSpace);
    } else {
      targetTy = MemRefType::get(rankedTy.getShape(), elemTy);
    }
  } else if (auto ptrTy = dyn_cast<triton::PointerType>(val.getType())) {
    // tt.ptr<tensor<...>> → memref<...>
    auto pointeeTy = ptrTy.getPointeeType();
    auto gmSpace = hivm::AddressSpaceAttr::get(val.getType().getContext(),
                                               hivm::AddressSpace::GM);
    if (auto rankedTy = dyn_cast<RankedTensorType>(pointeeTy))
      targetTy = MemRefType::get(rankedTy.getShape(), rankedTy.getElementType(),
                                 MemRefLayoutAttrInterface{}, gmSpace);
    else
      targetTy = MemRefType::get({ShapedType::kDynamic}, pointeeTy,
                                 MemRefLayoutAttrInterface{}, gmSpace);
  } else
    return val;
  return rewriter
      .create<UnrealizedConversionCastOp>(val.getLoc(), targetTy, val)
      ->getResult(0);
}

static bool isTensorOfPointer(Type ty) {
  auto rankedTy = dyn_cast<RankedTensorType>(ty);
  return rankedTy && isa<triton::PointerType>(rankedTy.getElementType());
}

static void lowerScatteredLoad(tile::CopyOp op, Value ptr, Value buf,
                               PatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Value loaded = rewriter.create<triton::LoadOp>(
      loc, ptr, Value(), Value(), ArrayRef<int32_t>{},
      std::optional<triton::PaddingOption>(), triton::CacheModifier::NONE,
      triton::EvictionPolicy::NORMAL, false);

  auto ty = cast<RankedTensorType>(loaded.getType());
  Value mem = rewriter.create<bufferization::ToBufferOp>(
      loc, MemRefType::get(ty.getShape(), ty.getElementType()), loaded);

  rewriter.create<hivm::CopyOp>(loc, TypeRange{}, mem,
                                getAsMemRef(buf, rewriter));
  rewriter.eraseOp(op);
}

static void lowerScatteredStore(tile::CopyOp op, Value buf, Value ptr,
                                PatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Value mem = getAsMemRef(buf, rewriter);
  auto m = cast<MemRefType>(mem.getType());

  Value t = rewriter.create<bufferization::ToTensorOp>(
      loc, RankedTensorType::get(m.getShape(), m.getElementType()), mem, true,
      false);

  rewriter.replaceOpWithNewOp<triton::StoreOp>(
      op, ptr, t, Value(), ArrayRef<int32_t>{}, triton::CacheModifier::NONE,
      triton::EvictionPolicy::NORMAL);
}

static bool isTritonPointerLike(Type ty) {
  if (isa<triton::PointerType>(ty))
    return true;
  if (auto rankedTy = dyn_cast<RankedTensorType>(ty))
    return isa<triton::PointerType>(rankedTy.getElementType());
  return false;
}

static hivm::PIPE mapPipe(int64_t tilePipe) {
  switch (static_cast<tile::Pipe>(tilePipe)) {
  case tile::Pipe::PIPE_M:
    return hivm::PIPE::PIPE_M;
  case tile::Pipe::PIPE_V:
    return hivm::PIPE::PIPE_V;
  case tile::Pipe::PIPE_MTE1:
    return hivm::PIPE::PIPE_MTE1;
  case tile::Pipe::PIPE_MTE2:
    return hivm::PIPE::PIPE_MTE2;
  case tile::Pipe::PIPE_MTE3:
    return hivm::PIPE::PIPE_MTE3;
  case tile::Pipe::PIPE_FIX:
    return hivm::PIPE::PIPE_FIX;
  case tile::Pipe::PIPE_S:
    return hivm::PIPE::PIPE_S;
  }
  llvm_unreachable("unknown CommonIR pipe");
}

static hivm::EVENT mapEvent(int64_t tileEvent) {
  return static_cast<hivm::EVENT>(tileEvent);
}

// =============================================================================
// Step 1: tile.alloc → memref.alloc + #hivm.address_space
// =============================================================================
struct TileAllocToMemRef : OpRewritePattern<tile::AllocOp> {
  using OpRewritePattern<tile::AllocOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::AllocOp op,
                                PatternRewriter &rewriter) const final {
    auto bufTy = op.getResult().getType();
    rewriter.replaceOpWithNewOp<memref::AllocOp>(op, convertBufToMemRef(bufTy));
    return success();
  }
};

// =============================================================================
// step 1.5
// =============================================================================

struct TileSubviewToMemrefSubview : public OpRewritePattern<tile::SubViewOp> {
  using OpRewritePattern<tile::SubViewOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::SubViewOp op,
                                PatternRewriter &rewriter) const override {
    // 1. Convert the source buffer and deduce the result type
    Value sourceMemRef = getAsMemRef(op.getOperand(0), rewriter);
    auto sourceMemRefType = mlir::cast<MemRefType>(sourceMemRef.getType());

    // 2. Map dynamic offsets directly to OpFoldResult
    SmallVector<OpFoldResult> mixedOffsets = llvm::to_vector<4>(llvm::map_range(
        op.getOffsets(), [](Value v) { return OpFoldResult(v); }));

    // 3. Unpack static sizes and strides into OpFoldResult arrays
    SmallVector<OpFoldResult> mixedSizes = getAsOpFoldResult(op.getSizesAttr());
    SmallVector<OpFoldResult> mixedStrides =
        getAsOpFoldResult(op.getStridesAttr());

    auto targetShape = op.getType().getShape();
    auto inferredType =
        mlir::cast<MemRefType>(memref::SubViewOp::inferRankReducedResultType(
            targetShape, sourceMemRefType, mixedOffsets, mixedSizes,
            mixedStrides));

    // 4. Replace the old op with the standard memref.subview
    auto memrefSubview = rewriter.create<memref::SubViewOp>(
        op.getLoc(), inferredType, sourceMemRef, mixedOffsets, mixedSizes,
        mixedStrides);

    rewriter.replaceOp(op, memrefSubview.getResult());

    return success();
  }
};

// =============================================================================
// Step 2: tile.to_tensor → UnrealizedConversionCast (memref → tensor)
// =============================================================================
struct TileToTensorEliminate : OpRewritePattern<tile::ToTensorOp> {
  using OpRewritePattern<tile::ToTensorOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::ToTensorOp op,
                                PatternRewriter &rewriter) const final {
    // The src is now memref (from Step 1).  The result type is tensor<>.
    // Bridge the gap with UnrealizedConversionCast: memref → tensor.
    Value src = op.getOperand();
    auto resultTy = op.getResult().getType();
    if (op->getAttr("writable")) {
      // The caller (tle.dsa.to_tensor defaults to writable=True) expects an
      // in-place view: custom ops use such a tensor as a DPS out and write
      // the results back into the source buffer. Lower it to a writable
      // bufferization.to_tensor; a plain cast would make One-Shot
      // Bufferization copy the out into a fresh UB allocation that
      // hivm-plan-memory cannot plan, which ends up as a `call @malloc` in
      // the device code (AICore link failure) and a broken dataflow.
      rewriter.replaceOpWithNewOp<bufferization::ToTensorOp>(
          op, cast<RankedTensorType>(resultTy), src,
          /*restrict=*/true, /*writable=*/true);
      return success();
    }
    if (src.getType() != resultTy) {
      auto cast = rewriter.create<UnrealizedConversionCastOp>(op.getLoc(),
                                                              resultTy, src);
      rewriter.replaceOp(op, cast->getResult(0));
    } else {
      rewriter.replaceOp(op, src);
    }
    return success();
  }
};

// =============================================================================
// Step 3: tile.copy → hivm.copy / memref.copy
//   - tile.* source  → hivm.copy (on-chip buffer DMA)
//   - !tt.ptr source → memref.copy (GM→local DMA; later passes lower it)
// =============================================================================
struct TileCopyToHIVM : OpRewritePattern<tile::CopyOp> {
  using OpRewritePattern<tile::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::CopyOp op,
                                PatternRewriter &rewriter) const final {
    Value src = op.getOperand(0);
    Value dst = op.getOperand(1);

    if (isTensorOfPointer(src.getType())) {
      lowerScatteredLoad(op, src, dst, rewriter);
      return success();
    }
    if (isTensorOfPointer(dst.getType())) {
      lowerScatteredStore(op, src, dst, rewriter);
      return success();
    }

    Value srcMem = getAsMemRef(src, rewriter);
    Value dstMem = getAsMemRef(dst, rewriter);
    if (isTritonPointerLike(src.getType())) {
      rewriter.replaceOpWithNewOp<memref::CopyOp>(op, srcMem, dstMem);
      return success();
    }
    rewriter.create<hivm::CopyOp>(op.getLoc(), TypeRange{}, srcMem, dstMem);
    rewriter.eraseOp(op);
    return success();
  }
};

struct TileStoreTensorToHIVM : OpRewritePattern<tile::StoreTensorOp> {
  using OpRewritePattern<tile::StoreTensorOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::StoreTensorOp op,
                                PatternRewriter &rewriter) const final {
    Value dstMem = getAsMemRef(op.getOperand(1), rewriter);
    Value srcMem = op.getOperand(0);
    if (!isa<MemRefType>(srcMem.getType())) {
      auto tensorTy = dyn_cast<RankedTensorType>(srcMem.getType());
      if (!tensorTy)
        return failure();
      auto memrefTy =
          MemRefType::get(tensorTy.getShape(), tensorTy.getElementType());
      srcMem = rewriter.create<bufferization::ToBufferOp>(op.getLoc(), memrefTy,
                                                          srcMem);
    }

    rewriter.create<hivm::CopyOp>(op.getLoc(), TypeRange{}, srcMem, dstMem);
    rewriter.eraseOp(op);
    return success();
  }
};

// =============================================================================
// Step 4: tile.load → hivm.load
// =============================================================================
struct TileLoadToHIVM : OpRewritePattern<tile::LoadOp> {
  using OpRewritePattern<tile::LoadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::LoadOp op,
                                PatternRewriter &rewriter) const final {
    auto resultTy = op.getResult().getType();
    if (auto t = dyn_cast<tile::TensorType>(resultTy)) {
      auto memrefTy = convertTensorToMemRef(t);
      rewriter.replaceOpWithNewOp<hivm::LoadOp>(op, memrefTy, op.getSrc());
      return success();
    }
    return failure();
  }
};

// =============================================================================
// Step 4: tile.store → hivm.store
// =============================================================================
struct TileStoreToHIVM : OpRewritePattern<tile::StoreOp> {
  using OpRewritePattern<tile::StoreOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::StoreOp op,
                                PatternRewriter &rewriter) const final {
    Value src = getAsMemRef(op.getOperand(0), rewriter);
    rewriter.replaceOpWithNewOp<hivm::StoreOp>(op, Type(), src,
                                               op.getOperand(1));
    return success();
  }
};

// =============================================================================
// Step 5: Sync ops
// =============================================================================
struct TileSetFlagToHIVM : OpRewritePattern<tile::SetFlagOp> {
  using OpRewritePattern<tile::SetFlagOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(tile::SetFlagOp op,
                                PatternRewriter &rewriter) const final {
    auto *ctx = op->getContext();
    rewriter.replaceOpWithNewOp<hivm::SetFlagOp>(
        op,
        hivm::PipeAttr::get(ctx,
                            mapPipe(static_cast<int64_t>(op.getProducer()))),
        hivm::PipeAttr::get(ctx,
                            mapPipe(static_cast<int64_t>(op.getConsumer()))),
        hivm::EventAttr::get(ctx,
                             mapEvent(static_cast<int64_t>(op.getEvent()))),
        Value());
    return success();
  }
};

struct TileWaitFlagToHIVM : OpRewritePattern<tile::WaitFlagOp> {
  using OpRewritePattern<tile::WaitFlagOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(tile::WaitFlagOp op,
                                PatternRewriter &rewriter) const final {
    auto *ctx = op->getContext();
    rewriter.replaceOpWithNewOp<hivm::WaitFlagOp>(
        op,
        hivm::PipeAttr::get(ctx,
                            mapPipe(static_cast<int64_t>(op.getProducer()))),
        hivm::PipeAttr::get(ctx,
                            mapPipe(static_cast<int64_t>(op.getConsumer()))),
        hivm::EventAttr::get(ctx,
                             mapEvent(static_cast<int64_t>(op.getEvent()))),
        Value());
    return success();
  }
};

struct TilePipeBarrierToHIVM : OpRewritePattern<tile::PipeBarrierOp> {
  using OpRewritePattern<tile::PipeBarrierOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(tile::PipeBarrierOp op,
                                PatternRewriter &rewriter) const final {
    auto *ctx = op->getContext();
    rewriter.replaceOpWithNewOp<hivm::PipeBarrierOp>(
        op,
        hivm::PipeAttr::get(ctx, mapPipe(static_cast<int64_t>(op.getPipe()))));
    return success();
  }
};

struct TileCubeWaitToHIVM : OpRewritePattern<tile::CubeWaitOp> {
  using OpRewritePattern<tile::CubeWaitOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(tile::CubeWaitOp op,
                                PatternRewriter &rewriter) const final {
    auto *ctx = op->getContext();
    rewriter.replaceOpWithNewOp<hivm::SyncBlockWaitOp>(
        op, hivm::TCoreTypeAttr::get(ctx, hivm::TCoreType::VECTOR),
        hivm::PipeAttr::get(ctx, hivm::PIPE::PIPE_FIX),
        hivm::PipeAttr::get(ctx, hivm::PIPE::PIPE_MTE3),
        OpFoldResult(rewriter.getIndexAttr(0)));
    return success();
  }
};

struct TileGmOffsetToHIVM : OpRewritePattern<tile::GmOffsetOp> {
  using OpRewritePattern<tile::GmOffsetOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(tile::GmOffsetOp op,
                                PatternRewriter &rewriter) const final {
    auto loc = op.getLoc();
    Value result = op.getBase();
    auto indices = op.getIndices();
    auto strides = op.getStrides();
    for (size_t i = 0; i < indices.size(); ++i) {
      Value off = rewriter.create<arith::MulIOp>(loc, indices[i], strides[i]);
      result = rewriter.create<arith::AddIOp>(loc, result, off);
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pattern A: !tt.ptr<tensor<>> -> memref<>
//===----------------------------------------------------------------------===//
struct LowerPtrTensorCastToMemref
    : public OpRewritePattern<UnrealizedConversionCastOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(UnrealizedConversionCastOp op,
                                PatternRewriter &rewriter) const override {
    if (!isOneToOne(op))
      return failure();
    Value in = op.getInputs().front();
    auto ptrTy = dyn_cast<triton::PointerType>(in.getType());
    if (!ptrTy)
      return failure();
    auto tensorPointee = dyn_cast<RankedTensorType>(ptrTy.getPointeeType());
    if (!tensorPointee)
      return failure();
    auto outMemref = dyn_cast<MemRefType>(op->getResult(0).getType());
    if (!outMemref)
      return failure();
    if (outMemref.getShape() != tensorPointee.getShape() ||
        outMemref.getElementType() != tensorPointee.getElementType())
      return failure();

    Location loc = op.getLoc();
    // %t = tt.load %ptr : !tt.ptr<tensor<...>> (tensor-pointer overload)
    Value loaded = rewriter.create<triton::LoadOp>(
        loc, in, /*boundaryCheck=*/ArrayRef<int32_t>{},
        /*padding=*/std::optional<triton::PaddingOption>(),
        triton::CacheModifier::NONE, triton::EvictionPolicy::NORMAL,
        /*isVolatile=*/false);
    Value asMemref =
        rewriter.create<UnrealizedConversionCastOp>(loc, outMemref, loaded)
            .getResult(0);
    rewriter.replaceOp(op, asMemref);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pattern B: memref<..., #space> -> tensor<...>
//===----------------------------------------------------------------------===//
struct LowerMemrefCastToTensor
    : public OpRewritePattern<UnrealizedConversionCastOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(UnrealizedConversionCastOp op,
                                PatternRewriter &rewriter) const override {
    if (!isOneToOne(op))
      return failure();
    Value in = op.getInputs().front();
    auto memrefTy = dyn_cast<MemRefType>(in.getType());
    if (!memrefTy)
      return failure();
    auto tensorOut = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!tensorOut)
      return failure();
    if (memrefTy.getShape() != tensorOut.getShape() ||
        memrefTy.getElementType() != tensorOut.getElementType())
      return failure();

    Location loc = op.getLoc();
    // %t = bufferization.to_tensor %m restrict
    Value asTensor = rewriter.create<bufferization::ToTensorOp>(
        loc, tensorOut, in, /*restrict=*/true, /*writable=*/false);
    rewriter.replaceOp(op, asTensor);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pattern C (utility): simplify chains of one-to-one unrealized casts whose
// outer source type equals the outer result type.  This catches cases like
//   %a = unrealized_conversion_cast %x : memref -> tensor
//   %b = unrealized_conversion_cast %a : tensor -> memref
// which arise after the linalg pass partially converts surrounding ops.
//===----------------------------------------------------------------------===//
struct FoldRoundtripCast : public OpRewritePattern<UnrealizedConversionCastOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(UnrealizedConversionCastOp op,
                                PatternRewriter &rewriter) const override {
    if (!isOneToOne(op))
      return failure();
    Value in = op.getInputs().front();
    auto prev = in.getDefiningOp<UnrealizedConversionCastOp>();
    if (!prev || !isOneToOne(prev))
      return failure();
    Value origin = prev.getInputs().front();
    if (origin.getType() != op->getResult(0).getType())
      return failure();
    rewriter.replaceOp(op, origin);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Rewrite pattern: fold staging alloc + copy1 + to_tensor + copy2
//===----------------------------------------------------------------------===//
struct FoldStagingCopyPattern : public OpRewritePattern<memref::CopyOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::CopyOp copyOp,
                                PatternRewriter &rewriter) const override {
    Value stage = copyOp.getSource();
    auto stageCast = stage.getDefiningOp<memref::MemorySpaceCastOp>();
    if (stageCast)
      stage = stageCast.getSource();
    Value dst = copyOp.getTarget();

    // ① Destination must have an explicit memory space (on-chip buffer).
    auto dstType = dyn_cast<MemRefType>(dst.getType());
    if (!dstType || !dstType.getMemorySpace())
      return failure();

    // ② Source must be a staging memref.alloc in default/GM address space.
    auto stageAlloc = stage.getDefiningOp<memref::AllocOp>();
    if (!stageAlloc)
      return failure();
    auto stageType = stageAlloc.getType();
    if (auto stageSpace = stageType.getMemorySpace()) {
      auto stageAddr = dyn_cast<hivm::AddressSpaceAttr>(stageSpace);
      if (!stageAddr || stageAddr.getAddressSpace() != hivm::AddressSpace::GM)
        return failure();
    }

    // ③ Enumerate the source copy: memref.copy %src, %stage.
    //    Collect all users of %stage to verify the expected pattern.
    memref::CopyOp srcCopy;
    Operation *stageMark = nullptr;
    bufferization::ToTensorOp toTensor;
    Operation *tensorMark = nullptr;
    SmallVector<Operation *> otherUses;

    for (Operation *user : stage.getUsers()) {
      if (auto c = dyn_cast<memref::CopyOp>(user)) {
        if (c.getTarget() == stage) {
          if (srcCopy)
            return failure(); // multiple incoming copies — ambiguous
          srcCopy = c;
        } else if (c == copyOp.getOperation()) {
          continue; // the outgoing copy we are folding
        } else {
          otherUses.push_back(user);
        }
      } else if (isAnnotationMark(user)) {
        if (stageMark)
          otherUses.push_back(user);
        else
          stageMark = user;
      } else if (stageCast && user == stageCast.getOperation()) {
        continue;
      } else if (auto tt = dyn_cast<bufferization::ToTensorOp>(user)) {
        if (toTensor)
          otherUses.push_back(user);
        else
          toTensor = tt;
      } else {
        otherUses.push_back(user);
      }
    }

    // srcCopy is mandatory; toTensor is optional (Flavour A has it, B doesn't).
    if (!srcCopy || !otherUses.empty())
      return failure();

    // Collect annotation.mark users of the tensor value (only if toTensor
    // exists — Flavour A path).
    if (toTensor) {
      Value tensorVal = toTensor.getResult();
      for (Operation *user : tensorVal.getUsers()) {
        if (isAnnotationMark(user) && !tensorMark)
          tensorMark = user;
      }
    }

    Location loc = copyOp.getLoc();
    Value src = castDefaultMemrefToGM(srcCopy.getSource(), loc, rewriter);
    Value dstCbuf = dst;

    // ④ Create the merged copy: memref.copy %src, %dst(#space)
    rewriter.create<memref::CopyOp>(loc, src, dstCbuf);

    // ⑤ If there was an annotation.mark on %stage, move it to %dst.
    if (stageMark) {
      OperationState state(loc, "annotation.mark");
      state.addOperands(dstCbuf);
      for (auto &namedAttr : stageMark->getAttrs())
        state.addAttribute(namedAttr.getName(), namedAttr.getValue());
      rewriter.create(state);
    }

    // ⑥ For Flavour A: drop the address space via memory_space_cast and
    //    re-create the to_tensor pointing at the cbuf alloc.
    //    For Flavour B: nothing to do — the tensor path never existed.
    if (toTensor) {
      auto genericType =
          MemRefType::get(dstType.getShape(), dstType.getElementType());
      Value cast =
          rewriter.create<memref::MemorySpaceCastOp>(loc, genericType, dstCbuf);
      Value tensor = rewriter.create<bufferization::ToTensorOp>(
          toTensor.getLoc(), toTensor.getType(), cast, toTensor.getRestrict(),
          toTensor.getWritable());

      // ⑦ If there was an annotation.mark on the tensor value, re-create it.
      if (tensorMark) {
        OperationState state(loc, "annotation.mark");
        state.addOperands(tensor);
        for (auto &namedAttr : tensorMark->getAttrs())
          state.addAttribute(namedAttr.getName(), namedAttr.getValue());
        rewriter.create(state);
      }

      rewriter.replaceOp(toTensor, tensor);
    }

    // ⑧ Erase the dead ops.
    rewriter.eraseOp(copyOp);
    rewriter.eraseOp(srcCopy);
    if (stageCast)
      rewriter.eraseOp(stageCast);
    if (stageMark)
      rewriter.eraseOp(stageMark);
    if (tensorMark)
      rewriter.eraseOp(tensorMark);

    return success();
  }
};

// =============================================================================
// Vector-register (SIMD) lowering
//
// tile.vreg values become MLIR builtin `vector<lanes x elem>` values, the
// natural value type of the AVE register file.  tile.vload/vstore lower to
// hivmave.vload / hivmave.masked_store and tile.vop lowers to the matching
// hivmave arithmetic op.  tile.simd_scope becomes a scope.scope carrying the
// vector-function markers consumed by the bishengir outline-scope pass.
// =============================================================================

static VectorType vregToVector(tile::VRegType ty) {
  return VectorType::get({ty.getLanes()}, ty.getElementType());
}

/// Return the value as an AVE vector, or null when the producer has not been
/// rewritten yet.  Returning null lets the greedy driver retry after the
/// defining tile.vload/tile.vop has been lowered.
static Value getAsVector(Value value) {
  if (isa<VectorType>(value.getType()))
    return value;
  return Value();
}

static SmallVector<Value> zeroIndices(Location loc, MemRefType ty,
                                      PatternRewriter &rewriter) {
  SmallVector<Value> indices;
  for (int64_t i = 0; i < ty.getRank(); ++i)
    indices.push_back(rewriter.create<arith::ConstantIndexOp>(loc, 0));
  return indices;
}

static Value makeAllTrueMask(Location loc, VectorType vecTy,
                             PatternRewriter &rewriter) {
  auto maskTy = VectorType::get(
      {vecTy.getShape()[0]}, IntegerType::get(rewriter.getContext(), 1));
  return rewriter
      .create<hivmave::VFPgeOp>(loc, maskTy, hivmave::PgePattern::ALL)
      .getResult();
}

static Value makeScalarConstant(Location loc, Type elemTy, int64_t value,
                                PatternRewriter &rewriter) {
  if (auto intTy = dyn_cast<IntegerType>(elemTy))
    return rewriter.create<arith::ConstantOp>(
        loc, IntegerAttr::get(intTy, value));
  if (isa<FloatType>(elemTy))
    return rewriter.create<arith::ConstantOp>(
        loc, FloatAttr::get(elemTy, static_cast<double>(value)));
  return Value();
}

static std::optional<hivmave::LoadDist> resolveLoadDist(StringRef dist) {
  return hivmave::symbolizeLoadDist(dist);
}

static std::optional<hivmave::StoreDist> resolveStoreDist(StringRef dist,
                                                          Type elemTy) {
  if (!dist.empty())
    return hivmave::symbolizeStoreDist(dist);
  std::string normal =
      "NORM_B" + std::to_string(elemTy.getIntOrFloatBitWidth());
  return hivmave::symbolizeStoreDist(normal);
}

struct TileVLoadToAVE : OpRewritePattern<tile::VLoadOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::VLoadOp op,
                                PatternRewriter &rewriter) const final {
    Value base = getAsMemRef(op->getOperand(0), rewriter);
    auto memTy = dyn_cast<MemRefType>(base.getType());
    if (!memTy)
      return failure();
    auto regTy = op.getResult().getType();
    auto vecTy = vregToVector(regTy);
    auto distAttr = op.getDistAttr();
    StringRef dist = distAttr ? distAttr.getValue() : "NORM";
    auto distEnum = resolveLoadDist(dist);
    if (!distEnum) {
      op.emitError("unknown AVE load distribution: ") << dist;
      return failure();
    }
    auto indices = zeroIndices(op.getLoc(), memTy, rewriter);
    auto load = rewriter.create<hivmave::VFLoadOp>(
        op.getLoc(), vecTy, hivmave::LoadDistAttr::get(op.getContext(), *distEnum),
        base, indices);
    rewriter.replaceOp(op, load.getResult(0));
    return success();
  }
};

struct TileVStoreToAVE : OpRewritePattern<tile::VStoreOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::VStoreOp op,
                                PatternRewriter &rewriter) const final {
    Value val = getAsVector(op->getOperand(1));
    if (!val)
      return failure();
    Value base = getAsMemRef(op->getOperand(0), rewriter);
    auto memTy = dyn_cast<MemRefType>(base.getType());
    if (!memTy)
      return failure();
    auto vecTy = cast<VectorType>(val.getType());
    auto distEnum =
        resolveStoreDist(op.getDistAttr() ? op.getDistAttr().getValue() : "", vecTy.getElementType());
    if (!distEnum) {
      op.emitError("unknown AVE store distribution");
      return failure();
    }
    Value mask = makeAllTrueMask(op.getLoc(), vecTy, rewriter);
    auto indices = zeroIndices(op.getLoc(), memTy, rewriter);
    rewriter.create<hivmave::VFMaskedStoreOp>(
        op.getLoc(),
        hivmave::StoreDistAttr::get(op.getContext(), *distEnum), base, indices,
        mask, val);
    rewriter.eraseOp(op);
    return success();
  }
};

struct TileVStoreMaskToAVE : OpRewritePattern<tile::VStoreMaskOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::VStoreMaskOp op,
                                PatternRewriter &rewriter) const final {
    Value val = getAsVector(op->getOperand(1));
    Value mask = getAsVector(op->getOperand(2));
    if (!val || !mask)
      return failure();
    Value base = getAsMemRef(op->getOperand(0), rewriter);
    auto memTy = dyn_cast<MemRefType>(base.getType());
    if (!memTy)
      return failure();
    auto vecTy = cast<VectorType>(val.getType());
    auto distEnum =
        resolveStoreDist(op.getDistAttr() ? op.getDistAttr().getValue() : "", vecTy.getElementType());
    if (!distEnum) {
      op.emitError("unknown AVE store distribution");
      return failure();
    }
    auto indices = zeroIndices(op.getLoc(), memTy, rewriter);
    rewriter.create<hivmave::VFMaskedStoreOp>(
        op.getLoc(),
        hivmave::StoreDistAttr::get(op.getContext(), *distEnum), base, indices,
        mask, val);
    rewriter.eraseOp(op);
    return success();
  }
};

struct TileVOpToAVE : OpRewritePattern<tile::VOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::VOp op,
                                PatternRewriter &rewriter) const final {
    Location loc = op.getLoc();
    auto vecTy = vregToVector(op.getResult().getType());
    SmallVector<Value> inputs;
    for (Value input : op.getInputs()) {
      Value vec = getAsVector(input);
      if (!vec)
        return failure();
      inputs.push_back(vec);
    }
    Value mask = makeAllTrueMask(loc, vecTy, rewriter);
    StringRef kind = op.getKind();
    Value result;

#define BINARY_AVE(NAME, OP)                                                   \
  if (kind == NAME) {                                                          \
    if (inputs.size() != 2)                                                    \
      return op.emitOpError(NAME " expects two operands");                     \
    result = rewriter.create<hivmave::OP>(loc, vecTy, inputs[0], inputs[1],    \
                                          mask)                                \
                 .getResult();                                                 \
  } else
#define UNARY_AVE(NAME, OP)                                                    \
  if (kind == NAME) {                                                          \
    if (inputs.size() != 1)                                                    \
      return op.emitOpError(NAME " expects one operand");                      \
    result = rewriter.create<hivmave::OP>(loc, vecTy, inputs[0], mask)         \
                 .getResult();                                                 \
  } else
#define SCALAR_AVE(NAME, OP)                                                   \
  if (kind == NAME) {                                                          \
    if (inputs.size() != 1 || !op.getScalarImms())                             \
      return op.emitOpError(NAME " expects one operand and scalar_imms");      \
    Value scalar = makeScalarConstant(                                                 \
        loc, vecTy.getElementType(), (*op.getScalarImms())[0],      \
        rewriter);                                                             \
    if (!scalar)                                                               \
      return op.emitOpError("unsupported scalar type for " NAME);              \
    result = rewriter.create<hivmave::OP>(loc, vecTy, inputs[0], scalar, mask) \
                 .getResult();                                                 \
  } else

    BINARY_AVE("add", VFAddOp)
    BINARY_AVE("sub", VFSubOp)
    BINARY_AVE("mul", VFMulOp)
    BINARY_AVE("div", VFDivOp)
    BINARY_AVE("max", VFMaxOp)
    BINARY_AVE("min", VFMinOp)
    BINARY_AVE("umax", VMaxUIOp)
    BINARY_AVE("umin", VMinUIOp)
    BINARY_AVE("and", VFAndOp)
    BINARY_AVE("or", VFOrOp)
    BINARY_AVE("xor", VFXorOp)
    BINARY_AVE("mod", VFModOp)
    BINARY_AVE("absdiff", VFAbsDiffOp)
    BINARY_AVE("expdif", VFExpdifOp)
    BINARY_AVE("prelu", VFPReluOp)
    UNARY_AVE("abs", VFAbsOp)
    UNARY_AVE("neg", VFNegOp)
    UNARY_AVE("not", VFNotOp)
    UNARY_AVE("relu", VFReluOp)
    UNARY_AVE("sqrt", VFSqrtOp)
    UNARY_AVE("exp", VFExpOp)
    SCALAR_AVE("adds", VFAddsOp)
    SCALAR_AVE("muls", VFMulsOp)
    SCALAR_AVE("maxs", VFMaxsOp)
    SCALAR_AVE("umaxs", VMaxsUIOp)
    SCALAR_AVE("mins", VFMinsOp)
    SCALAR_AVE("umins", VMinsUIOp)
    SCALAR_AVE("lrelus", VFLRelusOp)
    {
      return op.emitOpError("unsupported tile.vop kind: ") << kind;
    }

#undef BINARY_AVE
#undef UNARY_AVE
#undef SCALAR_AVE

    rewriter.replaceOp(op, result);
    return success();
  }
};

struct TileSimdScopeToScope : OpRewritePattern<tile::SimdScopeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::SimdScopeOp op,
                                PatternRewriter &rewriter) const final {
    MLIRContext *ctx = op.getContext();
    auto scopeOp = rewriter.create<scope::ScopeOp>(op.getLoc(), TypeRange{});
    SmallVector<NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr(
        "hivm.tcore_type",
        hivm::TCoreTypeAttr::get(ctx, hivm::TCoreType::VECTOR)));
    attrs.push_back(rewriter.getNamedAttr("no_inline", rewriter.getUnitAttr()));
    attrs.push_back(rewriter.getNamedAttr("outline", rewriter.getUnitAttr()));
    attrs.push_back(
        rewriter.getNamedAttr("vector_mode", rewriter.getStringAttr("vec")));
    attrs.push_back(rewriter.getNamedAttr(
        "hivm.func_core_type",
        hivm::TFuncCoreTypeAttr::get(ctx, hivm::TFuncCoreType::AIV)));
    attrs.push_back(rewriter.getNamedAttr(
        "hivm.vf_mode",
        hivm::VFModeAttr::get(ctx, hivm::VFMode::SIMD)));
    attrs.push_back(
        rewriter.getNamedAttr("hivm.vector_function", rewriter.getUnitAttr()));
    scopeOp->setAttrs(attrs);

    Region &src = op.getBody();
    Region &dst = scopeOp.getRegion();
    rewriter.inlineRegionBefore(src, dst, dst.end());
    Block &entry = dst.front();
    Operation *terminator = entry.getTerminator();
    if (auto yield = dyn_cast<tile::YieldOp>(terminator)) {
      rewriter.setInsertionPointToEnd(&entry);
      rewriter.replaceOpWithNewOp<scope::ReturnOp>(yield);
    }
    rewriter.eraseOp(op);
    return success();
  }
};

// =============================================================================
// Explicit DMA routes (tile.dma)
// =============================================================================

static Attribute dmaParam(tile::DmaOp op, StringRef name) {
  if (auto params = op.getParams())
    return params->get(name);
  return Attribute();
}

static std::optional<int64_t> dmaI64(tile::DmaOp op, StringRef name) {
  if (auto attr = dmaParam(op, name))
    if (auto intAttr = dyn_cast<IntegerAttr>(attr))
      return intAttr.getInt();
  return std::nullopt;
}

static bool dmaBool(tile::DmaOp op, StringRef name, bool fallback = false) {
  if (auto attr = dmaParam(op, name))
    if (auto boolAttr = dyn_cast<BoolAttr>(attr))
      return boolAttr.getValue();
  return fallback;
}

static std::string dmaString(tile::DmaOp op, StringRef name,
                             StringRef fallback = "") {
  if (auto attr = dmaParam(op, name))
    if (auto strAttr = dyn_cast<StringAttr>(attr))
      return strAttr.getValue().str();
  return fallback.str();
}

static hivm::FixpipeDMAMode parseFixpipeDmaMode(StringRef mode) {
  if (mode == "nz2nd" || mode == "NZ2ND")
    return hivm::FixpipeDMAMode::NZ2ND;
  if (mode == "nz2dn" || mode == "NZ2DN")
    return hivm::FixpipeDMAMode::NZ2DN;
  return hivm::FixpipeDMAMode::NZ2NZ;
}

static hivm::FixpipeDualDstMode parseDualDstMode(StringRef mode) {
  if (mode == "row_split" || mode == "ROW_SPLIT")
    return hivm::FixpipeDualDstMode::ROW_SPLIT;
  if (mode == "column_split" || mode == "COLUMN_SPLIT")
    return hivm::FixpipeDualDstMode::COLUMN_SPLIT;
  return hivm::FixpipeDualDstMode::NO_DUAL;
}

static hivm::FixpipeSubBlock parseSubBlock(StringRef mode) {
  if (mode == "sub_block_1" || mode == "SUB_BLOCK_1")
    return hivm::FixpipeSubBlock::SUB_BLOCK_1;
  return hivm::FixpipeSubBlock::SUB_BLOCK_0;
}

static hivm::FixpipePreQuantMode parsePreQuant(StringRef mode) {
  if (mode == "f322f16" || mode == "F322F16")
    return hivm::FixpipePreQuantMode::F322F16;
  if (mode == "s322i8" || mode == "S322I8")
    return hivm::FixpipePreQuantMode::S322I8;
  if (mode == "qf322f32_pre" || mode == "QF322F32_PRE")
    return hivm::FixpipePreQuantMode::QF322F32_PRE;
  if (mode == "f322bf16" || mode == "F322BF16")
    return hivm::FixpipePreQuantMode::F322BF16;
  return hivm::FixpipePreQuantMode::NO_QUANT;
}

static hivm::FixpipePreReluMode parsePreRelu(StringRef mode) {
  if (mode == "normal_relu" || mode == "NORMAL_RELU")
    return hivm::FixpipePreReluMode::NORMAL_RELU;
  if (mode == "leaky_relu" || mode == "LEAKY_RELU")
    return hivm::FixpipePreReluMode::LEAKY_RELU;
  if (mode == "p_relu" || mode == "P_RELU")
    return hivm::FixpipePreReluMode::P_RELU;
  return hivm::FixpipePreReluMode::NO_RELU;
}

struct TileDmaToHIVM : OpRewritePattern<tile::DmaOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::DmaOp op,
                                PatternRewriter &rewriter) const final {
    Value src = getAsMemRef(op->getOperand(0), rewriter);
    Value dst = getAsMemRef(op->getOperand(1), rewriter);
    auto *ctx = op.getContext();
    Location loc = op.getLoc();
    StringRef route = op.getRoute();

    if (route == "gm2ub") {
      auto load = rewriter.create<hivm::LoadOp>(
          loc, TypeRange{}, src, dst, hivm::PadModeAttr(), Value(), Value(),
          Value());
      auto policy = dmaString(op, "l2_cache_ctrl", "normal_fv");
      if (policy == "normal_lv" || policy == "NORMAL_LV" ||
          policy == "EvictLast")
        load->setAttr("eviction_policy",
                      hivm::EvictionPolicyAttr::get(
                          ctx, hivm::EvictionPolicy::EvictLast));
      else
        load->setAttr("eviction_policy",
                      hivm::EvictionPolicyAttr::get(
                          ctx, hivm::EvictionPolicy::EvictFirst));
    } else if (route == "ub2gm") {
      rewriter.create<hivm::StoreOp>(loc, TypeRange{}, src, dst);
    } else if (route == "gm2l1") {
      auto nd2nz = rewriter.create<hivm::ND2NZOp>(
          loc, TypeRange{}, src, dst, rewriter.getUnitAttr());
      if (auto cache = dmaI64(op, "l2_cache_ctrl"))
        nd2nz->setAttr("l2_cache_mode",
                       rewriter.getI32IntegerAttr(static_cast<int32_t>(*cache)));
    } else if (route == "gm2l1_mx") {
      rewriter.create<hivm::LoadMXScaleOp>(
          loc, Type(), src, dst, dmaBool(op, "is_transposed"));
    } else if (route == "ub2l1") {
      rewriter.create<hivm::CopyOp>(loc, TypeRange{}, src, dst);
    } else if (route == "l1toub") {
      auto copy = rewriter.create<hivm::L12UBOp>(loc, TypeRange{}, src, dst);
      if (auto sub = dmaI64(op, "sub_block_idx"))
        copy->setAttr("sub_block_idx", rewriter.getI64IntegerAttr(*sub));
    } else if (route == "l1tobt") {
      auto n = dmaI64(op, "n").value_or(0);
      Value nIndex = rewriter.create<arith::ConstantIndexOp>(loc, n);
      rewriter.create<hivm::L12BTOp>(loc, TypeRange{}, src, dst, nIndex);
    } else if (route == "l1tol0") {
      auto dstTy = dyn_cast<MemRefType>(dst.getType());
      if (!dstTy)
        return op.emitOpError("l1tol0 requires a shaped destination");
      int64_t c0 = 256 / dstTy.getElementTypeBitWidth();
      int64_t k = 0, m = 0;
      auto spaceAttr = dyn_cast_or_null<hivm::AddressSpaceAttr>(
          dstTy.getMemorySpace());
      bool toL0A = spaceAttr &&
                   spaceAttr.getAddressSpace() == hivm::AddressSpace::L0A;
      if (dstTy.getRank() == 2) {
        if (toL0A) {
          m = dstTy.getDimSize(0);
          k = dstTy.getDimSize(1);
        } else {
          k = dstTy.getDimSize(0);
          m = dstTy.getDimSize(1);
        }
      } else if (dstTy.getRank() == 4) {
        k = dstTy.getDimSize(0) * c0;
        m = dstTy.getDimSize(1) * 16;
      } else {
        return op.emitOpError("l1tol0 requires a rank-2 or rank-4 destination");
      }
      OperationState state(loc, hivm::L12L0Op::getOperationName());
      state.addOperands({src, dst});
      state.addAttribute("k_part_idx", rewriter.getI64IntegerAttr(0));
      state.addAttribute("k_part", rewriter.getI64IntegerAttr(k));
      state.addAttribute("k_part_ceil", rewriter.getI64IntegerAttr(k));
      state.addAttribute("k_part_loop", rewriter.getI64IntegerAttr(1));
      state.addAttribute("k_part_actual", rewriter.getI64IntegerAttr(k));
      state.addAttribute("m", rewriter.getI64IntegerAttr(m));
      state.addAttribute("is_transposed",
                         rewriter.getBoolAttr(dmaBool(op, "is_transposed")));
      rewriter.create(state);
    } else if (route == "l1togm") {
      rewriter.create<hivm::NZ2NDOp>(loc, Type(), src, dst);
    } else if (route == "l0ctogm" || route == "l0ctoub" ||
               route == "l0ctol1") {
      auto dmaMode =
          parseFixpipeDmaMode(dmaString(op, "dma_mode", "nz2nz"));
      auto dualMode =
          parseDualDstMode(dmaString(op, "dual_dst_mode", "no_dual"));
      auto subBlock =
          parseSubBlock(dmaString(op, "sub_block_idx", "sub_block_0"));
      auto preQuant =
          parsePreQuant(dmaString(op, "pre_quant", "no_quant"));
      auto preRelu = parsePreRelu(dmaString(op, "pre_relu", "no_relu"));
      Value quantScale;
      if (auto attr = dmaParam(op, "quant_scale"))
        if (auto floatAttr = dyn_cast<FloatAttr>(attr))
          quantScale = rewriter.create<arith::ConstantOp>(loc, floatAttr);
      rewriter.create<hivm::FixpipeOp>(
          loc, TypeRange{}, src, dst,
          hivm::FixpipeDMAModeAttr::get(ctx, dmaMode),
          hivm::FixpipeDualDstModeAttr::get(ctx, dualMode),
          hivm::FixpipeSubBlockAttr::get(ctx, subBlock),
          hivm::FixpipePreQuantModeAttr::get(ctx, preQuant),
          hivm::FixpipePreReluModeAttr::get(ctx, preRelu),
          rewriter.getBoolAttr(dmaBool(op, "channel_split", false)),
          rewriter.getBoolAttr(dmaBool(op, "c0_pad_en", true)), quantScale);
    } else {
      return op.emitOpError("unsupported tile.dma route: ") << route;
    }
    rewriter.eraseOp(op);
    return success();
  }
};

// =============================================================================
// Pass
// =============================================================================
namespace {
struct CommonIRToHIVMPass
    : public mlir::triton::impl::CommonIRToHIVMBase<CommonIRToHIVMPass> {
  void runOnOperation() override;
};
} // namespace

void CommonIRToHIVMPass::runOnOperation() {
  auto module = getOperation();
  if (module
          .walk([](tile::CopyOp op) {
            if (op->getNumOperands() == 2)
              return WalkResult::advance();
            op.emitError("masked tile.copy is not supported by HIVM lowering");
            return WalkResult::interrupt();
          })
          .wasInterrupted())
    return signalPassFailure();

  // Use greedy rewrite to iteratively apply patterns to fixed point.
  // This avoids the type-conversion complexity of the dialect conversion
  // framework: tile.alloc → memref.alloc replaces !tile.buf with memref,
  // then tile.copy (now seeing memref operands) → hivm.copy, etc.

// apply pattern separately to ensure their relative order
// template lambda is a C++ 20 feature, so we'll have to use MACRO
#define APPLY_REWRITE_PATTERN(...)                                             \
  {                                                                            \
    RewritePatternSet patterns(&getContext());                                 \
    patterns.add<__VA_ARGS__>(&getContext());                                  \
    if (failed(applyPatternsAndFoldGreedily(module, std::move(patterns)))) {   \
      return signalPassFailure();                                              \
    }                                                                          \
  }

  APPLY_REWRITE_PATTERN(TileAllocToMemRef);
  APPLY_REWRITE_PATTERN(TileSubviewToMemrefSubview);
  APPLY_REWRITE_PATTERN(TileToTensorEliminate);
  APPLY_REWRITE_PATTERN(TileCopyToHIVM);
  APPLY_REWRITE_PATTERN(TileStoreTensorToHIVM);
  APPLY_REWRITE_PATTERN(TileLoadToHIVM);
  APPLY_REWRITE_PATTERN(TileStoreToHIVM);
  APPLY_REWRITE_PATTERN(TileDmaToHIVM);

  // Vector-register tier.  Producers are lowered before consumers so that a
  // tile.vstore/tile.vop sees builtin vector values; the greedy driver retries
  // a consumer if its producer has not been rewritten yet.
  APPLY_REWRITE_PATTERN(TileVLoadToAVE);
  APPLY_REWRITE_PATTERN(TileVOpToAVE);
  APPLY_REWRITE_PATTERN(TileVStoreToAVE);
  APPLY_REWRITE_PATTERN(TileVStoreMaskToAVE);
  APPLY_REWRITE_PATTERN(TileSimdScopeToScope);

  APPLY_REWRITE_PATTERN(TileSetFlagToHIVM);
  APPLY_REWRITE_PATTERN(TileWaitFlagToHIVM);
  APPLY_REWRITE_PATTERN(TilePipeBarrierToHIVM);
  APPLY_REWRITE_PATTERN(TileCubeWaitToHIVM);
  APPLY_REWRITE_PATTERN(TileGmOffsetToHIVM);

  // Step N: After all tile ops are lowered, convert !tile.buf types remaining
  // in tt.func signatures and tt.call ops (these arise when tile.alloc results
  // are passed across function boundaries).
  module.walk([](triton::FuncOp funcOp) {
    auto funcType = funcOp.getFunctionType();
    bool changed = false;

    // Convert input types
    SmallVector<Type> newInputs;
    for (auto ty : funcType.getInputs()) {
      if (auto bufTy = dyn_cast<tile::BufType>(ty)) {
        newInputs.push_back(convertBufToMemRef(bufTy));
        changed = true;
      } else {
        newInputs.push_back(ty);
      }
    }

    // Convert result types
    SmallVector<Type> newResults;
    for (auto ty : funcType.getResults()) {
      if (auto bufTy = dyn_cast<tile::BufType>(ty)) {
        newResults.push_back(convertBufToMemRef(bufTy));
        changed = true;
      } else {
        newResults.push_back(ty);
      }
    }

    if (!changed)
      return;

    // Update function type
    auto newFuncType =
        FunctionType::get(funcOp.getContext(), newInputs, newResults);
    funcOp.setFunctionType(newFuncType);

    // Update block argument types
    if (!funcOp.empty()) {
      Block &entry = funcOp.front();
      for (unsigned i = 0; i < entry.getNumArguments(); ++i) {
        if (auto bufTy =
                dyn_cast<tile::BufType>(entry.getArgument(i).getType())) {
          entry.getArgument(i).setType(convertBufToMemRef(bufTy));
        }
      }
    }
  });

  // Update tt.call result types to match new function signatures.
  module.walk([](triton::CallOp callOp) {
    for (unsigned i = 0; i < callOp->getNumResults(); ++i) {
      if (auto bufTy =
              dyn_cast<tile::BufType>(callOp->getResult(i).getType())) {
        callOp->getResult(i).setType(convertBufToMemRef(bufTy));
      }
    }
  });

  APPLY_REWRITE_PATTERN(LowerPtrTensorCastToMemref);
  APPLY_REWRITE_PATTERN(LowerMemrefCastToTensor);
  APPLY_REWRITE_PATTERN(FoldRoundtripCast);

  // Finally, fold any residual A<->B unrealized cast chains.
  SmallVector<UnrealizedConversionCastOp> casts;
  module->walk([&](UnrealizedConversionCastOp c) { casts.push_back(c); });
  reconcileUnrealizedCasts(casts);

  APPLY_REWRITE_PATTERN(FoldStagingCopyPattern);
}

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createCommonIRToHIVMPass() {
  return std::make_unique<CommonIRToHIVMPass>();
}
