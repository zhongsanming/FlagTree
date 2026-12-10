
#include "ascend/include/CommonIRToHIVM/Passes.h"
#include "ascend/include/CommonIRToHIVM/TensorViewAccessAnalysis.h"
#include "ascend/include/CommonIRToHIVM/TensorViewLowering.h"
#include "ascend/include/CommonIRToHIVM/TensorViewStrategy.h"
#include "ascend/include/CommonIRToHIVM/Utils.h"

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#include "triton-shared/Dialect/TensorView/IR/TensorViewDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::triton;

namespace hivm = mlir::hivm;
namespace tile = mlir::triton::tile;
namespace tv = mlir::triton::tv;

namespace mlir {
namespace triton {
#define GEN_PASS_DEF_COMMONIRTENSORVIEWTOHIVM
#include "ascend/include/CommonIRToHIVM/Passes.h.inc"
} // namespace triton
} // namespace mlir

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
  case tile::MemorySpace::GM: return hivm::AddressSpace::GM;
  case tile::MemorySpace::L1: return hivm::AddressSpace::L1;
  case tile::MemorySpace::L0A: return hivm::AddressSpace::L0A;
  case tile::MemorySpace::L0B: return hivm::AddressSpace::L0B;
  case tile::MemorySpace::L0C: return hivm::AddressSpace::L0C;
  case tile::MemorySpace::UB: return hivm::AddressSpace::UB;
  case tile::MemorySpace::Global:
  case tile::MemorySpace::Shared:
  case tile::MemorySpace::Local:
  case tile::MemorySpace::Register:
    llvm_unreachable("unsupported generic memory space in CommonIR-to-HIVM lowering");
  }
  llvm_unreachable("unknown CommonIR memory space");
}

static MemRefType convertBufToMemRef(tile::BufType bufTy) {
  auto shape = bufTy.getShape();
  auto elemTy = bufTy.getElementType();
  auto *ctx = elemTy.getContext();
  return MemRefType::get(llvm::SmallVector<int64_t>(shape), elemTy,
                         MemRefLayoutAttrInterface{},
                         hivm::AddressSpaceAttr::get(ctx, mapMemSpaceToHIVM(bufTy.getMemorySpace())));
}

static MemRefType convertTensorToMemRef(tile::TensorType tensorTy) {
  auto shape = tensorTy.getShape();
  auto elemTy = tensorTy.getElementType();
  auto *ctx = elemTy.getContext();
  return MemRefType::get(llvm::SmallVector<int64_t>(shape), elemTy,
                         MemRefLayoutAttrInterface{},
                         hivm::AddressSpaceAttr::get(ctx, mapMemSpaceToHIVM(tensorTy.getMemorySpace())));
}

static Value getAsMemRef(Value val, PatternRewriter &rewriter) {
  if (isa<MemRefType>(val.getType()))
    return val;
  if (auto cast = val.getDefiningOp<UnrealizedConversionCastOp>()) {
    if (cast->getNumResults() == 1 && cast->getNumOperands() == 1) {
      auto inner = cast->getOperand(0);
      if (isa<MemRefType>(inner.getType()))
        return inner;
    }
  }
  Type targetTy;
  if (auto bufTy = dyn_cast<tile::BufType>(val.getType())) {
    targetTy = convertBufToMemRef(bufTy);
    // A tile.subview stage carries a dynamic offset.  Give the cast the same
    // strided layout as the lowered memref.subview so it folds to the memref
    // once CommonIRToHIVM lowers the subview.
    if (val.getDefiningOp<tile::SubViewOp>()) {
      auto shape = bufTy.getShape();
      if (shape.size() == 2) {
        auto memTy = cast<MemRefType>(targetTy);
        auto layout = StridedLayoutAttr::get(
            val.getContext(), ShapedType::kDynamic,
            ArrayRef<int64_t>{shape[1], 1});
        targetTy = MemRefType::get(shape, bufTy.getElementType(), layout,
                                   memTy.getMemorySpace());
      }
    }
  }
  else if (auto tensorTy = dyn_cast<tile::TensorType>(val.getType()))
    targetTy = convertTensorToMemRef(tensorTy);
  else if (auto rankedTy = dyn_cast<RankedTensorType>(val.getType())) {
    auto elemTy = rankedTy.getElementType();
    if (auto ptrElemTy = dyn_cast<triton::PointerType>(elemTy)) {
      auto gmSpace = hivm::AddressSpaceAttr::get(val.getType().getContext(),
                                                 hivm::AddressSpace::GM);
      targetTy = MemRefType::get(rankedTy.getShape(), ptrElemTy.getPointeeType(),
                                 MemRefLayoutAttrInterface{}, gmSpace);
    } else {
      targetTy = MemRefType::get(rankedTy.getShape(), elemTy);
    }
  } else if (auto ptrTy = dyn_cast<triton::PointerType>(val.getType())) {
    auto pointeeTy = ptrTy.getPointeeType();
    auto gmSpace = hivm::AddressSpaceAttr::get(val.getType().getContext(),
                                               hivm::AddressSpace::GM);
    if (auto rankedTy = dyn_cast<RankedTensorType>(pointeeTy))
      targetTy = MemRefType::get(rankedTy.getShape(), rankedTy.getElementType(),
                                 MemRefLayoutAttrInterface{}, gmSpace);
    else
      targetTy = MemRefType::get({ShapedType::kDynamic}, pointeeTy,
                                 MemRefLayoutAttrInterface{}, gmSpace);
  } else {
    return val;
  }
  return rewriter.create<UnrealizedConversionCastOp>(val.getLoc(), targetTy, val)
      ->getResult(0);
}

// TensorView tile.load / tile.store direct lowering.
//
// A `tile.load`/`tile.store` whose operand is a `tv.tensor_view` is lowered
// here. Dense views use the dense lowering helpers; gather_scatter views use
// strategy-selected per-index payload DMA or scalar transfer.
// Both carry the explicit dst_space/src_space memory space.
// ============================================================================

/// Map TensorView padding to the access-analysis padding enum.
inline PaddingValue getPaddingValue(tv::PaddingValue value) {
  PaddingValue pad = PaddingValue::ZERO;
  switch (value) {
    case tv::PaddingValue::ZERO:
      pad = PaddingValue::ZERO;
      break;
    case tv::PaddingValue::NAN_VALUE:
      pad = PaddingValue::NAN_VALUE;
      break;
    case tv::PaddingValue::POS_INF:
      pad = PaddingValue::POS_INF;
      break;
    case tv::PaddingValue::NEG_INF:
      pad = PaddingValue::NEG_INF;
      break;
    default:
      break;
  }
  return pad;
}

// Trace a `tile.load`/`tile.store` operand back to the `tv.make_*_view` that
// produced it and gather the tile geometry. Handles both partition and strided
// encodings; for a partition view the traversal stride equals the tile size.
static TensorViewAccessInfo traceView(Value view, PatternRewriter &rewriter) {
  TensorViewAccessInfo info;
  auto viewTy = dyn_cast<tv::TensorViewType>(view.getType());
  if (!viewTy)
    return info;
  Attribute enc = viewTy.getEncoding();

  ArrayRef<int64_t> tile;
  ArrayRef<int64_t> dimMap;
  SmallVector<int64_t> dimMapStorage;
  SmallVector<int64_t> traversal;
  SmallVector<int64_t> sparseDims;
  PaddingValue padding = PaddingValue::ZERO;
  Value source;

  if (auto pv = dyn_cast_or_null<tv::PartitionViewAttr>(enc)) {
    auto make = view.getDefiningOp<tv::MakePartitionViewOp>();
    if (!make)
      return info;
    tile = pv.getTile();
    dimMap = pv.getDimMap();
    padding = getPaddingValue(pv.getPaddingValue());
    traversal.assign(tile.begin(), tile.end()); // step == size
    source = make.getSource();
  } else if (auto sv = dyn_cast_or_null<tv::StridedViewAttr>(enc)) {
    auto make = view.getDefiningOp<tv::MakeStridedViewOp>();
    if (!make)
      return info;
    tile = sv.getTile();
    dimMap = sv.getDimMap();
    padding = getPaddingValue(sv.getPaddingValue());
    ArrayRef<int64_t> ts = sv.getTraversalStrides();
    traversal.assign(ts.begin(), ts.end());
    source = make.getSource();
  } else if (auto gs = dyn_cast_or_null<tv::GatherScatterViewAttr>(enc)) {
    auto make = view.getDefiningOp<tv::MakeGatherScatterViewOp>();
    if (!make)
      return info;
    tile = gs.getTile();
    padding = getPaddingValue(gs.getPaddingValue());
    traversal.assign(tile.begin(), tile.end()); // contiguous step per dim
    sparseDims.assign(gs.getSparseDim().begin(), gs.getSparseDim().end());
    // A gather_scatter view keeps the base dimension order, so the tile
    // dimensions map onto the base dimensions identically.
    dimMapStorage.resize(tile.size());
    for (unsigned i = 0; i < tile.size(); ++i)
      dimMapStorage[i] = i;
    dimMap = dimMapStorage;
    source = make.getSource();
  } else {
    return info;
  }

  auto makeView = source.getDefiningOp<tv::MakeTensorViewOp>();
  auto baseTy = dyn_cast<tv::TensorViewType>(source.getType());
  if (!makeView || !baseTy)
    return info;

  if (tile.empty() || tile.size() != dimMap.size() ||
      tile.size() != traversal.size() ||
      makeView.getSizes().size() != makeView.getStrides().size() ||
      makeView.getSizes().size() != baseTy.getStrides().size())
    return info;

  Value base = getAsMemRef(makeView.getSource(), rewriter);
  if (!isa<MemRefType>(base.getType()))
    return info;
  base = castDefaultMemrefToGM(base, makeView.getLoc(), rewriter);

  for (int64_t tileSize : tile)
    if (tileSize <= 0)
      return TensorViewAccessInfo();
  for (int64_t step : traversal)
    if (step <= 0)
      return TensorViewAccessInfo();
  for (unsigned i = 0; i < dimMap.size(); ++i) {
    int64_t d = dimMap[i];
    if (d < 0 || static_cast<size_t>(d) >= makeView.getSizes().size())
      return TensorViewAccessInfo();
    for (unsigned j = 0; j < i; ++j)
      if (dimMap[j] == d)
        return TensorViewAccessInfo();
  }

  info.base = base;
  info.padding = padding;

  if (isa<tv::GatherScatterViewAttr>(enc))
    info.kind = TensorViewKind::GatherScatter;
  else if (isa<tv::StridedViewAttr>(enc))
    info.kind = TensorViewKind::Strided;
  else
    info.kind = TensorViewKind::Partition;

  info.elementType = viewTy.getElementType();
  info.tile.assign(tile.begin(), tile.end());
  info.traversal = std::move(traversal);
  info.dimMap.assign(dimMap.begin(), dimMap.end());
  info.sparseDims = std::move(sparseDims);
  info.shape.assign(makeView.getSizes().begin(), makeView.getSizes().end());
  info.staticShape.assign(baseTy.getShape().begin(), baseTy.getShape().end());
  info.strides.assign(makeView.getStrides().begin(),
                      makeView.getStrides().end());

  // The view *type*'s strides are usually all-dynamic even when the operands are
  // built from constants (a make_tensor_view on a runtime pointer carries
  // `strides=[?, ?]`), so fold each operand's constant value in here. Without
  // this, any contiguity test over `staticStrides` is unsatisfiable in practice.
  info.staticStrides.assign(baseTy.getStrides().begin(),
                            baseTy.getStrides().end());
  for (unsigned d = 0; d < info.staticStrides.size(); ++d) {
    if (!ShapedType::isDynamic(info.staticStrides[d]))
      continue;
    if (auto c = getConstantIntValue(info.strides[d]))
      info.staticStrides[d] = *c;
  }

  info.ok = true;
  return info;
}

// Compute the flat element offset of the tile selected by `indices`, and
// optionally the per-dimension valid (in-bounds) lengths used for tail padding.
// The tile *starts* at `index * traversal` along each view dimension; its
// extent is `tile`. For a partition view traversal == tile, so this reduces to
// the familiar `index * tile` start. Valid length always clamps against the
// tile extent, independent of the traversal stride.
static Value emitViewGeometry(OpBuilder &builder, Location loc,
                              const TensorViewAccessInfo &info, ValueRange indices,
                              SmallVectorImpl<Value> *validLengths) {
  Value offset;
  for (unsigned viewDim = 0; viewDim < info.rank(); ++viewDim) {
    unsigned baseDim = static_cast<unsigned>(info.dimMap[viewDim]);
    Value index = asIndexValue(builder, loc, indices[viewDim]);
    Value step =
        builder.create<arith::ConstantIndexOp>(loc, info.traversal[viewDim]);
    Value logical = builder.create<arith::MulIOp>(loc, index, step);

    if (validLengths) {
      Value tileSize =
          builder.create<arith::ConstantIndexOp>(loc, info.tile[viewDim]);
      Value extent = asIndexValue(builder, loc, info.shape[baseDim]);
      Value remaining = builder.create<arith::SubIOp>(loc, extent, logical);
      Value length =
          builder.create<arith::MinSIOp>(loc, remaining, tileSize);
      Value zero = builder.create<arith::ConstantIndexOp>(loc, 0);
      validLengths->push_back(
          builder.create<arith::MaxSIOp>(loc, length, zero));
    }

    Value stride = asIndexValue(builder, loc, info.strides[baseDim]);
    Value physical = builder.create<arith::MulIOp>(loc, logical, stride);
    offset = offset ? builder.create<arith::AddIOp>(loc, offset, physical)
                    : physical;
  }
  return offset;
}

// Build the GM-side memref for one tile via reinterpret_cast. The tile shape is
// `tile` (the traversal stride only moved the start offset, not the extent),
// so this helper is identical for partition and strided views.
static Value emitViewGmTile(OpBuilder &builder, Location loc,
                            const TensorViewAccessInfo &info, Value offset) {
  SmallVector<OpFoldResult> sizes;
  SmallVector<OpFoldResult> strides;
  SmallVector<int64_t> staticStrides;
  for (unsigned viewDim = 0; viewDim < info.rank(); ++viewDim) {
    unsigned baseDim = static_cast<unsigned>(info.dimMap[viewDim]);
    sizes.push_back(builder.getIndexAttr(info.tile[viewDim]));
    int64_t stride = info.staticStrides[baseDim];
    staticStrides.push_back(stride);
    if (stride == ShapedType::kDynamic)
      strides.push_back(info.strides[baseDim]);
    else
      strides.push_back(builder.getIndexAttr(stride));
  }

  auto layout = StridedLayoutAttr::get(builder.getContext(),
                                       ShapedType::kDynamic, staticStrides);
  auto gmSpace = hivm::AddressSpaceAttr::get(builder.getContext(),
                                             hivm::AddressSpace::GM);
  auto gmTy =
      MemRefType::get(info.tile, info.elementType, layout, gmSpace);
  return builder.create<memref::ReinterpretCastOp>(
      loc, gmTy, info.base, OpFoldResult(offset), sizes, strides);
}

// Restrict a full tile memref to its in-bounds prefix along every dimension so
// only valid lanes are moved; the padding fill covers the rest.
static Value emitPrefixSubview(OpBuilder &builder, Location loc, Value source,
                               ValueRange validLengths) {
  SmallVector<OpFoldResult> offsets;
  SmallVector<OpFoldResult> sizes;
  SmallVector<OpFoldResult> strides;
  for (Value length : validLengths) {
    offsets.push_back(builder.getIndexAttr(0));
    sizes.push_back(OpFoldResult(length));
    strides.push_back(builder.getIndexAttr(1));
  }
  return builder.create<memref::SubViewOp>(loc, source, offsets, sizes, strides);
}

// Resolve the on-chip memory space carried by a tile.load/tile.store into a
// HIVM address space. A null/absent attribute means the DSL did not specify a
// space, so we default to UB (the Vector working buffer). Generic GPU spaces
// are rejected: they never occur on the Ascend lowering path.
static hivm::AddressSpace
resolveTileSpace(std::optional<tile::MemorySpace> space) {
  if (!space)
    return hivm::AddressSpace::UB;
  return mapMemSpaceToHIVM(*space);
}

// Build the constant used to fill a tile's out-of-bounds lanes according to the
// view's padding value: the tail lanes of a dense boundary tile or the
// out-of-range lanes of a gather_scatter gather. Float element types support the
// IEEE special pads (nan / +inf / -inf); integers only support zero.
static Value emitPadConstant(OpBuilder &builder, Location loc, Type elementType,
                             PaddingValue padding) {
  if (auto floatTy = dyn_cast<FloatType>(elementType)) {
    const llvm::fltSemantics &sem = floatTy.getFloatSemantics();
    llvm::APFloat value = llvm::APFloat::getZero(sem);
    switch (padding) {
    case PaddingValue::NAN_VALUE:
      value = llvm::APFloat::getNaN(sem);
      break;
    case PaddingValue::POS_INF:
      value = llvm::APFloat::getInf(sem, /*Negative=*/false);
      break;
    case PaddingValue::NEG_INF:
      value = llvm::APFloat::getInf(sem, /*Negative=*/true);
      break;
    default:
      break;
    }
    return builder.create<arith::ConstantOp>(
        loc, builder.getFloatAttr(elementType, value));
  }
  return builder.create<arith::ConstantOp>(loc,
                                           builder.getZeroAttr(elementType));
}

// A tile.load/tile.store lowers through the TensorView path when its operand
// carries a partition, strided, or gather_scatter encoding and the index
// count matches the tile rank. The dense encodings share the contiguous DMA
// lowering; a gather_scatter view adds the discrete access path.
static bool isViewLowerable(tv::TensorViewType viewTy, size_t numIndices) {
  Attribute enc = viewTy.getEncoding();
  if (auto pv = dyn_cast_or_null<tv::PartitionViewAttr>(enc))
    return numIndices == pv.getTile().size();
  if (auto sv = dyn_cast_or_null<tv::StridedViewAttr>(enc))
    return numIndices == sv.getTile().size();
  if (auto gs = dyn_cast_or_null<tv::GatherScatterViewAttr>(enc))
    return numIndices == gs.getTile().size();
  return false;
}

// A dense tile is fully in bounds when every dimension's valid length
// (computed by emitViewGeometry) covers the whole tile extent. The base
// view's shape is a runtime value, so this can only be decided at runtime,
// not from the static tile size alone.
static Value emitAllInBounds(OpBuilder &b, Location loc,
                             const TensorViewAccessInfo &info,
                             ValueRange validLengths) {
  Value allIn = b.create<arith::ConstantIntOp>(loc, 1, /*width=*/1);
  for (unsigned d = 0; d < info.rank(); ++d) {
    Value tileSize = b.create<arith::ConstantIndexOp>(loc, info.tile[d]);
    Value full = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                         validLengths[d], tileSize);
    allIn = b.create<arith::AndIOp>(loc, allIn, full);
  }
  return allIn;
}

// Load a dense (partition/strided) tile, choosing at runtime between a
// whole-tile DMA and emitElementwiseFill's padded gather. Whether the tile stays
// in bounds is a runtime property of the base view's shape, so scf.if picks
// the branch once per tile invocation rather than at compile time. Both
// branches fill the same UB buffer, which keeps the scf.if result-free and
// gives the tile a single definition regardless of which one ran. A boundary
// tile takes the gather branch even though the view is dense, because the
// in-bounds region of a multi-dim tile is generally L-shaped and cannot be
// expressed as a single rectangular subview of the whole-tile DMA.
static Value emitDenseTileLoad(OpBuilder &b, Location loc,
                               const TensorViewAccessInfo &info, ValueRange indices,
                               Value offset, ValueRange validLengths,
                               hivm::AddressSpace dstSpace,
                               RankedTensorType resultTy, Value pad) {
  Value ub = b.create<memref::AllocOp>(
      loc, makeSpaceMemref(b.getContext(), info.tile, info.elementType,
                          dstSpace));
  Value allInBounds = emitAllInBounds(b, loc, info, validLengths);
  b.create<scf::IfOp>(
      loc, allInBounds,
      [&](OpBuilder &nested, Location nestedLoc) {
        Value gm = emitViewGmTile(nested, nestedLoc, info, offset);
        nested.create<hivm::LoadOp>(nestedLoc, TypeRange{}, gm, ub);
        nested.create<scf::YieldOp>(nestedLoc);
      },
      [&](OpBuilder &nested, Location nestedLoc) {
        emitElementwiseFill(nested, nestedLoc, info, indices, ub, pad);
        nested.create<scf::YieldOp>(nestedLoc);
      });
  return b.create<bufferization::ToTensorOp>(loc, resultTy, ub, true, false);
}

// A gather_scatter view pairs each sparse dimension with a tensor-valued index
// and every other dimension with a scalar index; a dense view (empty
// sparseDims) therefore expects all-scalar indices. Reject a mismatched operand
// so the element-access emitters can assume the pairing holds.
static bool viewIndicesWellTyped(const TensorViewAccessInfo &info, ValueRange indices) {
  for (unsigned d = 0; d < indices.size(); ++d) {
    bool isSparse = llvm::is_contained(info.sparseDims, static_cast<int64_t>(d));
    bool isTensor = isa<RankedTensorType>(indices[d].getType());
    if (isSparse != isTensor)
      return false;
  }
  return true;
}

// lowerViewLoad/lowerViewStore below call emitGatherLoad/emitScatterStore from
// TensorViewLowering.cpp; nothing reaches the emitters in the .inc any more
// (verified: zero references to emitPerIndexPayloadGather,
// emitSingleAffineGatherDMA or emitDensePayloadInBounds from this file).
// Including it only compiled a second, divergent copy of helpers that share
// names with the live ones -- edits to one silently did not affect the other.
//
// The file is kept rather than deleted because it holds the only working
// implementation of the affine fast path: emitAffineGmTile (which folds the
// index step into the sparse dim's stride) and emitAffineRunInBounds (which
// range-checks both ends of a run once per tile). Those are what
// emitSingleAffineGather/Scatter in TensorViewLowering.cpp need when the stubs
// there are filled in. See documents/commonir/tensorview_known_issues.md,
// Issues 1 and 3.

// Lower a `tile.load` off a TensorView. Dense views use emitDenseTileLoad;
// gather_scatter views use emitGatherLoad to select payload DMA or scalar
// transfer with bounds handling. The tile geometry comes from `traceView`.

static LogicalResult lowerViewLoad(tile::LoadOp op, PatternRewriter &rewriter) {
  auto resultTy = dyn_cast<RankedTensorType>(op.getResult().getType());
  if (!resultTy)
    return rewriter.notifyMatchFailure(op, "expected ranked tensor result");

  TensorViewAccessInfo info = traceView(op.getSrc(), rewriter);
  if (!info.ok || op.getIndices().size() != info.rank() ||
      resultTy.getRank() != static_cast<int64_t>(info.rank()) ||
      resultTy.getElementType() != info.elementType ||
      resultTy.getShape() != ArrayRef<int64_t>(info.tile))
    return rewriter.notifyMatchFailure(op, "unsupported TensorView load shape");
  if (!viewIndicesWellTyped(info, op.getIndices()))
    return rewriter.notifyMatchFailure(
        op, "TensorView load: sparse dims need tensor indices, dense dims scalar");

  Location loc = op.getLoc();
  // Only the GM -> UB DMA is lowered here; other on-chip spaces
  // (L1/L0A/L0B/L0C) are unsupported.
  hivm::AddressSpace space = resolveTileSpace(op.getDstSpace());
  if (space != hivm::AddressSpace::UB)
    return rewriter.notifyMatchFailure(
        op, "TensorView load: dst_space other than UB is unsupported");

  Value pad = emitPadConstant(rewriter, loc, info.elementType, info.padding);

  // PartitionView/StridedView
  if (!info.isSparse()) {
    SmallVector<Value> validLengths;
    Value offset =
        emitViewGeometry(rewriter, loc, info, op.getIndices(), &validLengths);
    Value tensor = emitDenseTileLoad(rewriter, loc, info, op.getIndices(),
                                     offset, validLengths, space, resultTy,
                                     pad);
    rewriter.replaceOp(op, tensor);
    return success();
  }

  // GatherScatterView selects per-index payload DMA when the strategy permits,
  // otherwise scalar transfer. Out-of-bounds elements take the padding value.
  // emitGatherLoad covers every lowerable gather: its own ScalarTransfer
  // branch is the element-wise path, so there is no fallback to add here.
  // A failure means the view is not lowerable at all, which leaves the
  // tile.load for whoever can handle it rather than being quietly dropped.
  // GatherScatterView
  auto gathered =
      emitGatherLoad(rewriter, loc, info, op.getIndices(), resultTy, space, pad);
  if (failed(gathered))
    return rewriter.notifyMatchFailure(op, "TensorView load: view is not "
                                           "lowerable as a gather");
  rewriter.replaceOp(op, *gathered);
  return success();
}

// Lower a `tile.store` into a TensorView. GatherScatterView selects per-index
// payload DMA or scalar transfer and leaves out-of-bounds elements unwritten;
// dense views use the dense store path below.
static LogicalResult lowerViewStore(tile::StoreOp op,
                                    PatternRewriter &rewriter) {
  auto valueTy = dyn_cast<RankedTensorType>(op.getSrc().getType());
  if (!valueTy)
    return rewriter.notifyMatchFailure(op, "expected ranked tensor source");

  TensorViewAccessInfo info = traceView(op.getDst(), rewriter);
  if (!info.ok || op.getIndices().size() != info.rank() ||
      valueTy.getRank() != static_cast<int64_t>(info.rank()) ||
      valueTy.getElementType() != info.elementType ||
      valueTy.getShape() != ArrayRef<int64_t>(info.tile))
    return rewriter.notifyMatchFailure(op,
                                       "unsupported TensorView store shape");
  if (!viewIndicesWellTyped(info, op.getIndices()))
    return rewriter.notifyMatchFailure(
        op,
        "TensorView store: sparse dims need tensor indices, dense dims scalar");

  Location loc = op.getLoc();
  // Only the UB -> GM DMA is lowered here; other on-chip spaces
  // (L1/L0A/L0B/L0C) are unsupported.
  hivm::AddressSpace srcSpace = resolveTileSpace(op.getSrcSpace());
  if (srcSpace != hivm::AddressSpace::UB)
    return rewriter.notifyMatchFailure(
        op, "TensorView store: src_space other than UB is unsupported");

  // A gather_scatter view writes valid payloads or scalar elements to their
  // indexed coordinates. As on the load side, emitScatterStore's
  // ScalarTransfer branch *is* the element-wise scatter, so a failure means
  // the view is not lowerable rather than "take the slow path".
  if (!info.sparseDims.empty()) {
    if (failed(emitScatterStore(rewriter, loc, info, op.getIndices(),
                                op.getSrc(), srcSpace)))
      return rewriter.notifyMatchFailure(op, "TensorView store: view is not "
                                             "lowerable as a scatter");
    rewriter.eraseOp(op);
    return success();
  }

  SmallVector<Value> validLengths;
  Value offset =
      emitViewGeometry(rewriter, loc, info, op.getIndices(), &validLengths);
  Value gm = emitViewGmTile(rewriter, loc, info, offset);
  Value gmSub = emitPrefixSubview(rewriter, loc, gm, validLengths);

  SmallVector<OpFoldResult> offsets;
  SmallVector<OpFoldResult> sizes;
  SmallVector<OpFoldResult> strides;
  for (Value length : validLengths) {
    offsets.push_back(rewriter.getIndexAttr(0));
    sizes.push_back(OpFoldResult(length));
    strides.push_back(rewriter.getIndexAttr(1));
  }
  Value slice = rewriter.create<tensor::ExtractSliceOp>(
      loc, op.getSrc(), offsets, sizes, strides);
  auto materialize = rewriter.create<bufferization::MaterializeInDestinationOp>(
      loc, slice, gmSub);
  materialize->setAttr("writable", rewriter.getUnitAttr());
  rewriter.eraseOp(op);
  return success();
}

static MemRefType convertTvPtrToMemRef(tv::PtrType ptrTy) {
  auto pointeeTy = ptrTy.getPointeeType();
  auto *ctx = pointeeTy.getContext();
  auto gmSpace = hivm::AddressSpaceAttr::get(ctx, hivm::AddressSpace::GM);
  if (auto rankedTy = dyn_cast<RankedTensorType>(pointeeTy))
    return MemRefType::get(rankedTy.getShape(), rankedTy.getElementType(),
                           MemRefLayoutAttrInterface{}, gmSpace);
  return MemRefType::get({ShapedType::kDynamic}, pointeeTy,
                         MemRefLayoutAttrInterface{}, gmSpace);
}

static void legalizeTvPtrSignature(triton::FuncOp func) {
  auto funcType = func.getFunctionType();
  bool changed = false;
  SmallVector<Type> newInputs;
  for (auto ty : funcType.getInputs()) {
    if (auto tvPtrTy = dyn_cast<tv::PtrType>(ty)) {
      newInputs.push_back(convertTvPtrToMemRef(tvPtrTy));
      changed = true;
    } else {
      newInputs.push_back(ty);
    }
  }
  if (!changed)
    return;
  func.setFunctionType(FunctionType::get(func.getContext(), newInputs,
                                         funcType.getResults()));
  if (func.empty())
    return;
  Block &entry = func.front();
  OpBuilder builder(&entry, entry.begin());
  for (unsigned i = 0; i < entry.getNumArguments(); ++i) {
    BlockArgument arg = entry.getArgument(i);
    auto tvPtrTy = dyn_cast<tv::PtrType>(arg.getType());
    if (!tvPtrTy)
      continue;
    arg.setType(convertTvPtrToMemRef(tvPtrTy));
    auto cast = builder.create<UnrealizedConversionCastOp>(func.getLoc(),
                                                           tvPtrTy, arg);
    arg.replaceAllUsesExcept(cast.getResult(0), cast);
  }
}

// The fused tile.cube_launch takes GM pointers for a/b/dst.  Their device
// signatures must become memrefs so the TLE/HIVM lowering can use them
// directly; otherwise a ptr<->memref materialization survives ttir_to_linalg.
static void legalizeCubeLaunchPtrArgs(triton::FuncOp func) {
  if (func.empty())
    return;
  Block &entry = func.front();
  llvm::SmallDenseSet<unsigned> argIndices;
  func.walk([&](tile::CubeLaunchOp op) {
    for (Value v : {op.getA(), op.getB(), op.getDst()}) {
      auto ba = dyn_cast<BlockArgument>(v);
      if (ba && ba.getOwner() == &entry &&
          isa<triton::PointerType>(ba.getType()))
        argIndices.insert(ba.getArgNumber());
    }
  });
  // A decomposed fixpipe may drain straight to a GM pointer argument.
  func.walk([&](tile::FixpipeOp op) {
    auto ba = dyn_cast<BlockArgument>(op.getDst());
    if (ba && ba.getOwner() == &entry &&
        isa<triton::PointerType>(ba.getType()))
      argIndices.insert(ba.getArgNumber());
  });
  // Decomposed stage loads take a TensorView built over the GM base pointer.
  func.walk([&](tile::LoadL1Op op) {
    Value v = op.getSrc();
    if (auto pv = v.getDefiningOp<tv::MakePartitionViewOp>())
      v = pv.getSource();
    if (auto mv = v.getDefiningOp<tv::MakeTensorViewOp>())
      v = mv.getSource();
    auto ba = dyn_cast<BlockArgument>(v);
    if (ba && ba.getOwner() == &entry &&
        isa<triton::PointerType>(ba.getType()))
      argIndices.insert(ba.getArgNumber());
  });
  if (argIndices.empty())
    return;

  auto funcType = func.getFunctionType();
  SmallVector<Type> newInputs(funcType.getInputs());
  auto *ctx = func.getContext();
  auto gmSpace =
      hivm::AddressSpaceAttr::get(ctx, hivm::AddressSpace::GM);
  for (unsigned idx : argIndices) {
    auto ptrTy = cast<triton::PointerType>(newInputs[idx]);
    newInputs[idx] = MemRefType::get(
        {ShapedType::kDynamic}, ptrTy.getPointeeType(),
        MemRefLayoutAttrInterface{}, gmSpace);
  }
  func.setFunctionType(
      FunctionType::get(ctx, newInputs, funcType.getResults()));
  for (unsigned idx : argIndices)
    entry.getArgument(idx).setType(newInputs[idx]);
}

namespace {
// ============================================================================
// Decomposed Cube pipeline: tile.load_l1 / tile.mmad / tile.fixpipe
// ============================================================================

static Value tvFlattenMemRef(Value mem, PatternRewriter &rewriter) {
  auto mt = dyn_cast<MemRefType>(mem.getType());
  if (!mt || mt.getRank() == 1)
    return mem;
  auto flatTy = MemRefType::get({mt.getNumElements()}, mt.getElementType(),
                                MemRefLayoutAttrInterface{},
                                mt.getMemorySpace());
  return rewriter.create<memref::ReinterpretCastOp>(
      mem.getLoc(), flatTy, mem, 0,
      ArrayRef<int64_t>{mt.getNumElements()}, ArrayRef<int64_t>{1});
}

static Value tvFractalMemRef(Value flatMem, int64_t rows, int64_t cols,
                             PatternRewriter &rewriter) {
  constexpr int64_t blk = 16;
  if (rows <= 0 || cols <= 0 || rows % blk || cols % blk)
    return Value();
  auto mt = cast<MemRefType>(flatMem.getType());
  auto *ctx = rewriter.getContext();
  // NZ stores the column blocks outermost: [N/16, M/16, 16, 16].
  SmallVector<int64_t> shape{cols / blk, rows / blk, blk, blk};
  SmallVector<int64_t> strides{(rows / blk) * blk * blk, blk * blk, blk, 1};
  auto layout = StridedLayoutAttr::get(ctx, /*offset=*/0, strides);
  auto viewTy = MemRefType::get(shape, mt.getElementType(), layout,
                                mt.getMemorySpace());
  return rewriter.create<memref::ReinterpretCastOp>(
      flatMem.getLoc(), viewTy, flatMem, 0, shape, strides);
}

static Value tvAsTensor(Value mem, bool writable, PatternRewriter &rewriter) {
  auto mt = cast<MemRefType>(mem.getType());
  auto tTy = RankedTensorType::get(mt.getShape(), mt.getElementType());
  return rewriter.create<bufferization::ToTensorOp>(
      mem.getLoc(), tTy, mem, /*restrict=*/true, /*writable=*/writable);
}

static Value tvGmTile2D(Value mem, int64_t rows, int64_t cols, Value offset,
                        Value ld, PatternRewriter &rewriter) {
  auto mt = cast<MemRefType>(mem.getType());
  auto *ctx = rewriter.getContext();
  auto layout = StridedLayoutAttr::get(
      ctx, ShapedType::kDynamic,
      ArrayRef<int64_t>{ShapedType::kDynamic, 1});
  auto viewTy = MemRefType::get({rows, cols}, mt.getElementType(), layout,
                                mt.getMemorySpace());
  SmallVector<OpFoldResult> sizes{rewriter.getIndexAttr(rows),
                                  rewriter.getIndexAttr(cols)};
  SmallVector<OpFoldResult> strides{OpFoldResult(ld),
                                    rewriter.getIndexAttr(1)};
  return rewriter.create<memref::ReinterpretCastOp>(
      mem.getLoc(), viewTy, mem, OpFoldResult(offset), sizes, strides);
}

/// tile.load_l1: GM TensorView tile -> L1 fractal buffer via ND2NZ.
struct TileLoadL1ToHIVM : OpRewritePattern<tile::LoadL1Op> {
  using OpRewritePattern<tile::LoadL1Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::LoadL1Op op,
                                PatternRewriter &rewriter) const override {
    auto dstTy = dyn_cast<tile::BufType>(op.getDst().getType());
    if (!dstTy)
      return rewriter.notifyMatchFailure(op,
                                         "load_l1 dst must be an L1 buffer");
    auto shape = dstTy.getShape();
    if (shape.size() != 2)
      return rewriter.notifyMatchFailure(op,
                                         "load_l1 expects a rank-2 buffer");

    TensorViewAccessInfo info = traceView(op.getSrc(), rewriter);
    if (!info.ok || op.getIndices().size() != info.rank() ||
        info.tile.size() != shape.size())
      return rewriter.notifyMatchFailure(op, "unsupported load_l1 TensorView");
    for (unsigned i = 0; i < shape.size(); ++i)
      if (info.tile[i] != shape[i])
        return rewriter.notifyMatchFailure(
            op, "load_l1 tile does not match the destination buffer");

    Location loc = op.getLoc();
    SmallVector<Value> validLengths;
    Value offset = emitViewGeometry(rewriter, loc, info, op.getIndices(),
                                    &validLengths);
    Value gm = emitViewGmTile(rewriter, loc, info, offset);
    // Restrict the GM source to its in-bounds prefix; the L1 tile is padded
    // below so boundary blocks compute the same as full ones.
    Value gmSub = emitPrefixSubview(rewriter, loc, gm, validLengths);
    Value dst = getAsMemRef(op.getDst(), rewriter);
    Value dst4D = tvFractalMemRef(tvFlattenMemRef(dst, rewriter), shape[0],
                                  shape[1], rewriter);
    if (!dst4D)
      return rewriter.notifyMatchFailure(
          op, "load_l1 destination is not fractal-aligned");
    Value padValue = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getZeroAttr(dstTy.getElementType()));
    rewriter.create<hivm::ND2NZOp>(loc, TypeRange{}, gmSub, dst4D,
                                   rewriter.getUnitAttr(),
                                   /*init_out_buffer=*/true, padValue);
    rewriter.eraseOp(op);
    return success();
  }
};

/// tile.mmad: L1 x L1 fractal product accumulated into L0C.
struct TileMmadToHIVM : OpRewritePattern<tile::MmadOp> {
  using OpRewritePattern<tile::MmadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::MmadOp op,
                                PatternRewriter &rewriter) const override {
    auto stageATy = dyn_cast<tile::BufType>(op.getStageA().getType());
    auto stageBTy = dyn_cast<tile::BufType>(op.getStageB().getType());
    if (!stageATy || !stageBTy)
      return rewriter.notifyMatchFailure(op,
                                         "mmad expects tile.buf staging tiles");
    auto sA = stageATy.getShape();
    auto sB = stageBTy.getShape();
    if (sA.size() != 2 || sB.size() != 2)
      return rewriter.notifyMatchFailure(op, "mmad expects rank-2 tiles");
    bool transA = op.getTransposeA().has_value();
    bool transB = op.getTransposeB().has_value();
    int64_t M = transA ? sA[1] : sA[0];
    int64_t K = transA ? sA[0] : sA[1];
    int64_t N = transB ? sB[0] : sB[1];
    int64_t kFromB = transB ? sB[1] : sB[0];
    if (K != kFromB)
      return rewriter.notifyMatchFailure(op, "transpose stage K mismatch");

    Location loc = op.getLoc();
    auto unit = rewriter.getUnitAttr();
    Value sa4D = tvFractalMemRef(
        tvFlattenMemRef(getAsMemRef(op.getStageA(), rewriter), rewriter),
        sA[0], sA[1], rewriter);
    Value sb4D = tvFractalMemRef(
        tvFlattenMemRef(getAsMemRef(op.getStageB(), rewriter), rewriter),
        sB[0], sB[1], rewriter);
    if (!sa4D || !sb4D)
      return rewriter.notifyMatchFailure(op,
                                         "mmad tile is not fractal-aligned");

    Value aView = tvAsTensor(sa4D, /*writable=*/false, rewriter);
    Value bView = tvAsTensor(sb4D, /*writable=*/false, rewriter);
    // The accumulator may be the L0C buffer (first use) or a tensor carried
    // through a K loop.
    Value cView = op.getAcc();
    if (auto accTy = dyn_cast<tile::BufType>(cView.getType())) {
      Value c4D = tvFractalMemRef(
          tvFlattenMemRef(getAsMemRef(cView, rewriter), rewriter), M, N,
          rewriter);
      if (!c4D)
        return rewriter.notifyMatchFailure(
            op, "mmad accumulator is not fractal-aligned");
      cView = tvAsTensor(c4D, /*writable=*/true, rewriter);
    }
    if (!isa<RankedTensorType>(cView.getType()))
      return rewriter.notifyMatchFailure(op,
                                         "mmad accumulator is not a tensor");
    auto mmad = rewriter.create<hivm::MmadL1Op>(
        loc, TypeRange{cView.getType()}, aView, bView, op.getInit(),
        op.getRealM(), op.getRealK(), op.getRealN(), cView,
        /*per_channel_bias=*/Value{},
        op.getTransposeA().has_value() ? unit : UnitAttr{},
        op.getTransposeB().has_value() ? unit : UnitAttr{},
        /*enable_HF32=*/UnitAttr{}, /*enable_I4=*/UnitAttr{});
    mmad->setAttr("already_set_real_mkn", rewriter.getUnitAttr());
    rewriter.replaceOp(op, mmad.getResult(0));
    return success();
  }
};

/// tile.fixpipe: drain L0C (buffer or tensor) to UB or GM.
struct TileFixpipeToHIVM : OpRewritePattern<tile::FixpipeOp> {
  using OpRewritePattern<tile::FixpipeOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::FixpipeOp op,
                                PatternRewriter &rewriter) const override {
    Value src = op.getSrc();
    int64_t M = 0, N = 0;
    if (auto bufTy = dyn_cast<tile::BufType>(src.getType())) {
      auto shape = bufTy.getShape();
      if (shape.size() != 2)
        return rewriter.notifyMatchFailure(op,
                                           "fixpipe expects a rank-2 tile");
      M = shape[0];
      N = shape[1];
      Value acc = getAsMemRef(src, rewriter);
      Value c4D =
          tvFractalMemRef(tvFlattenMemRef(acc, rewriter), M, N, rewriter);
      if (!c4D)
        return rewriter.notifyMatchFailure(
            op, "fixpipe accumulator is not fractal-aligned");
      src = tvAsTensor(c4D, /*writable=*/false, rewriter);
    } else if (auto tTy = dyn_cast<RankedTensorType>(src.getType())) {
      if (tTy.getRank() == 2) {
        M = tTy.getShape()[0];
        N = tTy.getShape()[1];
      } else if (tTy.getRank() == 4 && tTy.getShape()[2] == 16 &&
                 tTy.getShape()[3] == 16) {
        // Fractal (NZ) L0C tile produced by tile.mmad.
        M = tTy.getShape()[0] * 16;
        N = tTy.getShape()[1] * 16;
      } else {
        return rewriter.notifyMatchFailure(op,
                                           "fixpipe expects a rank-2 value");
      }
    } else {
      // The source is not materialized yet (e.g. an unlowered tile.mmad).
      return rewriter.notifyMatchFailure(
          op, "fixpipe source is not materialized");
    }

    Location loc = op.getLoc();
    Value dstMem = getAsMemRef(op.getDst(), rewriter);
    auto dTy = dyn_cast<MemRefType>(dstMem.getType());
    if (!dTy)
      return rewriter.notifyMatchFailure(op,
                                         "fixpipe dst must be a memref");

    bool dstIsUb = false;
    if (auto as =
            dyn_cast_or_null<hivm::AddressSpaceAttr>(dTy.getMemorySpace()))
      dstIsUb = as.getAddressSpace() == hivm::AddressSpace::UB;

    Value dstView;
    if (dstIsUb) {
      SmallVector<int64_t> shape{M, N};
      SmallVector<int64_t> strides{N, 1};
      auto layout = StridedLayoutAttr::get(rewriter.getContext(), 0, strides);
      auto viewTy = MemRefType::get(shape, dTy.getElementType(), layout,
                                    dTy.getMemorySpace());
      dstView = rewriter.create<memref::ReinterpretCastOp>(
          loc, viewTy, dstMem, 0, shape, strides);
    } else {
      dstView =
          tvGmTile2D(dstMem, M, N, op.getCOffset(), op.getLdc(), rewriter);
    }

    auto preQuant = hivm::FixpipePreQuantMode::NO_QUANT;
    if (dTy.getElementType().isF16())
      preQuant = hivm::FixpipePreQuantMode::F322F16;
    else if (dTy.getElementType().isBF16())
      preQuant = hivm::FixpipePreQuantMode::F322BF16;

    rewriter.create<hivm::FixpipeOp>(
        loc, TypeRange{}, src, dstView,
        hivm::FixpipeDMAModeAttr::get(rewriter.getContext(),
                                      hivm::FixpipeDMAMode::NZ2ND),
        hivm::FixpipeDualDstModeAttr(), hivm::FixpipeSubBlockAttr(),
        hivm::FixpipePreQuantModeAttr::get(rewriter.getContext(), preQuant),
        hivm::FixpipePreReluModeAttr(), BoolAttr(), BoolAttr(), Value{});
    rewriter.eraseOp(op);
    return success();
  }
};

// The doc-style buffer form
//   tile_mmad(..., acc, ...)   (result ignored)
//   tile_fixpipe(acc, ...)
// leaves the MMAD result unused, so it is dead and L0C is never written back.
// Before lowering, thread the MMAD result through the enclosing K loop (or use
// it directly when it dominates the fixpipe) so the fixpipe consumes the
// accumulated value.
static void threadTileBufferFixpipes(ModuleOp module, IRRewriter &rewriter) {
  SmallVector<tile::MmadOp> mmads;
  module.walk([&](tile::MmadOp op) { mmads.push_back(op); });
  if (mmads.empty())
    return;

  SmallVector<tile::FixpipeOp> fixpipes;
  module.walk([&](tile::FixpipeOp op) { fixpipes.push_back(op); });

  for (auto fix : fixpipes) {
    if (!isa<tile::BufType>(fix.getSrc().getType()))
      continue;

    tile::MmadOp producer;
    scf::ForOp producerLoop;
    for (auto mmad : mmads) {
      if (mmad.getAcc() != fix.getSrc())
        continue;
      if (mmad->getBlock() == fix->getBlock() && mmad->isBeforeInBlock(fix)) {
        producer = mmad;
        break;
      }
      auto loop = mmad->getParentOfType<scf::ForOp>();
      if (loop && loop->getBlock() == fix->getBlock() &&
          loop->isBeforeInBlock(fix)) {
        producer = mmad;
        producerLoop = loop;
        break;
      }
    }
    if (!producer)
      continue;
    if (!producerLoop) {
      fix.getSrcMutable().assign(producer->getResult(0));
      continue;
    }

    Location loc = producerLoop.getLoc();
    rewriter.setInsertionPoint(producerLoop);
    auto empty = rewriter.create<tensor::EmptyOp>(
        loc, cast<RankedTensorType>(producer->getResult(0).getType()),
        ValueRange{});
    SmallVector<Value> inits(producerLoop.getInitArgs());
    inits.push_back(empty);
    auto newLoop = rewriter.create<scf::ForOp>(
        loc, producerLoop.getLowerBound(), producerLoop.getUpperBound(),
        producerLoop.getStep(), inits);

    Block &oldBody = producerLoop.getRegion().front();
    Block &newBody = newLoop.getRegion().front();
    IRMapping map;
    for (unsigned i = 0; i < oldBody.getNumArguments(); ++i)
      map.map(oldBody.getArgument(i), newBody.getArgument(i));
    rewriter.setInsertionPointToStart(&newBody);
    for (Operation &op : oldBody.without_terminator())
      rewriter.clone(op, map);
    // Feed the carried accumulator back into the MMAD: the loop-carried value
    // becomes the real accumulator (placed in L0C) and stays used, so the
    // lowering keeps the MMAD instead of DCE-ing it.
    if (Operation *cloned = map.lookup(producer.getOperation())) {
      if (auto clonedMmad = dyn_cast<tile::MmadOp>(cloned))
        clonedMmad.getAccMutable().assign(
            newBody.getArgument(oldBody.getNumArguments()));
    }
    SmallVector<Value> yields;
    for (Value v : cast<scf::YieldOp>(oldBody.getTerminator()).getOperands())
      yields.push_back(map.lookup(v));
    yields.push_back(map.lookup(producer->getResult(0)));
    rewriter.setInsertionPointToEnd(&newBody);
    rewriter.create<scf::YieldOp>(loc, yields);

    for (unsigned i = 0; i < producerLoop.getNumResults(); ++i)
      producerLoop.getResult(i).replaceAllUsesWith(newLoop.getResult(i));
    fix.getSrcMutable().assign(newLoop.getResult(newLoop.getNumResults() - 1));
    producerLoop.erase();
  }
}

struct TileCubeLaunchToHIVM : OpRewritePattern<tile::CubeLaunchOp> {
  using OpRewritePattern<tile::CubeLaunchOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::CubeLaunchOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto *ctx = rewriter.getContext();

    auto stageATy = dyn_cast<tile::BufType>(op.getStageA().getType());
    auto stageBTy = dyn_cast<tile::BufType>(op.getStageB().getType());
    auto accTy = dyn_cast<tile::BufType>(op.getAcc().getType());
    if (!stageATy || !stageBTy || !accTy)
      return rewriter.notifyMatchFailure(
          op, "MMAD expects tile.buf L1/L0C staging buffers");
    auto sA = stageATy.getShape();
    auto sB = stageBTy.getShape();
    auto sC = accTy.getShape();
    if (sA.size() != 2 || sB.size() != 2 || sC.size() != 2)
      return rewriter.notifyMatchFailure(op, "MMAD expects rank-2 tiles");

    // Logical sizes; transposed operands are staged as [K, M] / [N, K].
    bool transA = op.getTransposeA().has_value();
    bool transB = op.getTransposeB().has_value();
    int64_t M = transA ? sA[1] : sA[0];
    int64_t K = transA ? sA[0] : sA[1];
    int64_t N = transB ? sB[0] : sB[1];
    int64_t kFromB = transB ? sB[1] : sB[0];
    if (K != kFromB)
      return rewriter.notifyMatchFailure(op, "transpose stage K mismatch");
    Type elemA = stageATy.getElementType();
    Type elemC = accTy.getElementType();

    // GM operands.  The fused semantics are: a/b are the GM inputs, stage_a/b
    // are the L1 destinations, and dst is the GM output of the Fixpipe.
    Value a = getAsMemRef(op.getA(), rewriter);
    Value b = getAsMemRef(op.getB(), rewriter);
    Value dst = getAsMemRef(op.getDst(), rewriter);
    Value stageA = getAsMemRef(op.getStageA(), rewriter);
    Value stageB = getAsMemRef(op.getStageB(), rewriter);
    Value acc = getAsMemRef(op.getAcc(), rewriter);

    auto flat = [&](Value mem) -> Value {
      auto mt = dyn_cast<MemRefType>(mem.getType());
      if (!mt || mt.getRank() == 1)
        return mem;
      auto flatTy = MemRefType::get({mt.getNumElements()}, mt.getElementType(),
                                    MemRefLayoutAttrInterface{},
                                    mt.getMemorySpace());
      return rewriter.create<memref::ReinterpretCastOp>(
          loc, flatTy, mem, 0, ArrayRef<int64_t>{mt.getNumElements()},
          ArrayRef<int64_t>{1});
    };

    // Rank-4 fractal (NZ) memref view over a flat native buffer.
    auto fractalMem = [&](Value flatMem, int64_t rows, int64_t cols) -> Value {
      constexpr int64_t blk = 16;
      if (rows % blk || cols % blk)
        return Value();
      auto mt = cast<MemRefType>(flatMem.getType());
      // NZ stores the column blocks outermost: [N/16, M/16, 16, 16].
      SmallVector<int64_t> shape{cols / blk, rows / blk, blk, blk};
      SmallVector<int64_t> strides{(rows / blk) * blk * blk, blk * blk, blk,
                                   1};
      auto layout = StridedLayoutAttr::get(ctx, /*offset=*/0, strides);
      auto viewTy =
          MemRefType::get(shape, mt.getElementType(), layout,
                          mt.getMemorySpace());
      return rewriter.create<memref::ReinterpretCastOp>(
          loc, viewTy, flatMem, 0, shape, strides);
    };
    // 2-D view of a GM tile with a runtime element offset and leading dim.
    auto gmTile2D = [&](Value mem, int64_t rows, int64_t cols,
                        Value offset, Value ld) -> Value {
      auto mt = cast<MemRefType>(mem.getType());
      auto layout = StridedLayoutAttr::get(
          ctx, ShapedType::kDynamic,
          ArrayRef<int64_t>{ShapedType::kDynamic, 1});
      auto viewTy = MemRefType::get({rows, cols}, mt.getElementType(), layout,
                                    mt.getMemorySpace());
      SmallVector<OpFoldResult> sizes{rewriter.getIndexAttr(rows),
                                      rewriter.getIndexAttr(cols)};
      SmallVector<OpFoldResult> strides{OpFoldResult(ld),
                                        rewriter.getIndexAttr(1)};
      return rewriter.create<memref::ReinterpretCastOp>(
          loc, viewTy, mem, OpFoldResult(offset), sizes, strides);
    };
    auto asTensor = [&](Value mem, bool writable) -> Value {
      auto mt = cast<MemRefType>(mem.getType());
      auto tTy = RankedTensorType::get(mt.getShape(), mt.getElementType());
      return rewriter.create<bufferization::ToTensorOp>(
          loc, tTy, mem, /*restrict=*/true, /*writable=*/writable);
    };

    Value sa4D = fractalMem(flat(stageA), sA[0], sA[1]);
    Value sb4D = fractalMem(flat(stageB), sB[0], sB[1]);
    Value c4D = fractalMem(flat(acc), M, N);
    if (!sa4D || !sb4D || !c4D)
      return rewriter.notifyMatchFailure(op, "MMAD tile not fractal-aligned");
    Value aSrc2D = gmTile2D(a, sA[0], sA[1], op.getAOffset(), op.getLda());
    Value bSrc2D = gmTile2D(b, sB[0], sB[1], op.getBOffset(), op.getLdb());

    // Optional M/N/K extents for boundary tiles.  A size of 0 means
    // "unbounded"; otherwise the GM source is clamped to its valid prefix and
    // the L1 stage is zero-padded through nd2nz.
    auto constValue = [](Value v) -> std::optional<int64_t> {
      if (auto c = v.getDefiningOp<arith::ConstantIndexOp>())
        return c.value();
      if (auto c = v.getDefiningOp<arith::ConstantIntOp>())
        return c.value();
      if (auto cast = v.getDefiningOp<arith::IndexCastOp>())
        if (auto c = cast.getIn().getDefiningOp<arith::ConstantIntOp>())
          return c.value();
      return std::nullopt;
    };
    auto unbounded = [&](Value v) {
      auto c = constValue(v);
      return c && *c == 0;
    };
    auto clamp = [&](int64_t tile, Value bound, Value start) -> OpFoldResult {
      if (unbounded(bound))
        return rewriter.getIndexAttr(tile);
      Value remaining = rewriter.create<arith::SubIOp>(loc, bound, start);
      Value extent = rewriter.create<arith::ConstantIndexOp>(loc, tile);
      Value m = rewriter.create<arith::MinSIOp>(loc, extent, remaining);
      Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
      Value clamped = rewriter.create<arith::MaxSIOp>(loc, m, zero);
      return OpFoldResult(clamped);
    };
    auto clamp2D = [&](Value src, int64_t r, int64_t c, Value rowBound,
                       Value rowStart, Value colBound, Value colStart) -> Value {
      if (unbounded(rowBound) && unbounded(colBound))
        return src;
      SmallVector<OpFoldResult> offs{rewriter.getIndexAttr(0),
                                     rewriter.getIndexAttr(0)};
      SmallVector<OpFoldResult> sizes{clamp(r, rowBound, rowStart),
                                      clamp(c, colBound, colStart)};
      SmallVector<OpFoldResult> strides{rewriter.getIndexAttr(1),
                                        rewriter.getIndexAttr(1)};
      return rewriter.create<memref::SubViewOp>(loc, src, offs, sizes, strides);
    };
    auto divIndex = [&](Value off, Value ld) {
      return rewriter.create<arith::DivSIOp>(loc, off, ld);
    };
    auto remIndex = [&](Value off, Value ld) {
      return rewriter.create<arith::RemSIOp>(loc, off, ld);
    };
    bool boundsA = !unbounded(op.getMSize()) || !unbounded(op.getKSize());
    bool boundsB = !unbounded(op.getKSize()) || !unbounded(op.getNSize());
    bool boundsC = !unbounded(op.getMSize()) || !unbounded(op.getNSize());
    if (boundsA)
      aSrc2D = clamp2D(aSrc2D, sA[0], sA[1],
                       transA ? op.getKSize() : op.getMSize(),
                       divIndex(op.getAOffset(), op.getLda()),
                       transA ? op.getMSize() : op.getKSize(),
                       remIndex(op.getAOffset(), op.getLda()));
    if (boundsB)
      bSrc2D = clamp2D(bSrc2D, sB[0], sB[1],
                       transB ? op.getNSize() : op.getKSize(),
                       divIndex(op.getBOffset(), op.getLdb()),
                       transB ? op.getKSize() : op.getNSize(),
                       remIndex(op.getBOffset(), op.getLdb()));

    // Cube-side ND->NZ transfer into L1 (PIPE_MTE2), no UB staging.
    // The nd2nz template signature is (2-D GM src, 4-D NZ L1 dst).
    auto unit = rewriter.getUnitAttr();
    if (boundsA) {
      Value pad = rewriter.create<arith::ConstantOp>(
          loc, rewriter.getZeroAttr(stageATy.getElementType()));
      rewriter.create<hivm::ND2NZOp>(loc, TypeRange{}, aSrc2D, sa4D, unit,
                                     /*init_out_buffer=*/true, pad);
    } else {
      rewriter.create<hivm::ND2NZOp>(loc, TypeRange{}, aSrc2D, sa4D, unit);
    }
    if (boundsB) {
      Value pad = rewriter.create<arith::ConstantOp>(
          loc, rewriter.getZeroAttr(stageBTy.getElementType()));
      rewriter.create<hivm::ND2NZOp>(loc, TypeRange{}, bSrc2D, sb4D, unit,
                                     /*init_out_buffer=*/true, pad);
    } else {
      rewriter.create<hivm::ND2NZOp>(loc, TypeRange{}, bSrc2D, sb4D, unit);
    }

    Value aView = asTensor(sa4D, /*writable=*/false);
    Value bView = asTensor(sb4D, /*writable=*/false);
    Value cView = asTensor(c4D, /*writable=*/true);

    Value init = op.getInit();
    Value realM = rewriter.create<arith::ConstantIndexOp>(loc, M);
    Value realK = rewriter.create<arith::ConstantIndexOp>(loc, K);
    Value realN = rewriter.create<arith::ConstantIndexOp>(loc, N);
    auto mmad = rewriter.create<hivm::MmadL1Op>(
        loc, TypeRange{cView.getType()}, aView, bView, init, realM, realK,
        realN, cView,
        /*per_channel_bias=*/Value{},
        op.getTransposeA().has_value() ? unit : UnitAttr{},
        op.getTransposeB().has_value() ? unit : UnitAttr{},
        /*enable_HF32=*/UnitAttr{}, /*enable_I4=*/UnitAttr{});
    mmad->setAttr("already_set_real_mkn", rewriter.getUnitAttr());

    // Drain L0C directly into the GM output unless accumulating over K.
    auto dTy = dyn_cast<MemRefType>(dst.getType());
    if (!dTy)
      return rewriter.notifyMatchFailure(op, "Fixpipe dst must be a memref");
    if (!op.getSkipFixpipe().has_value()) {
      // GM drain (tile-addressed) or UB drain (single UB tile, vector epilogue).
      bool dstIsUb = false;
      if (auto as =
              dyn_cast_or_null<hivm::AddressSpaceAttr>(dTy.getMemorySpace()))
        dstIsUb = as.getAddressSpace() == hivm::AddressSpace::UB;
      Value dstView;
      if (dstIsUb) {
        SmallVector<int64_t> shape{M, N};
        SmallVector<int64_t> strides{N, 1};
        auto layout = StridedLayoutAttr::get(ctx, /*offset=*/0, strides);
        auto viewTy =
            MemRefType::get(shape, dTy.getElementType(), layout,
                            dTy.getMemorySpace());
        dstView = rewriter.create<memref::ReinterpretCastOp>(
            loc, viewTy, dst, 0, shape, strides);
      } else {
        dstView = gmTile2D(dst, M, N, op.getCOffset(), op.getLdc());
        if (boundsC)
          dstView = clamp2D(dstView, M, N, op.getMSize(),
                            divIndex(op.getCOffset(), op.getLdc()),
                            op.getNSize(),
                            remIndex(op.getCOffset(), op.getLdc()));
      }

      auto preQuant = hivm::FixpipePreQuantMode::NO_QUANT;
      if (dTy.getElementType().isF16())
        preQuant = hivm::FixpipePreQuantMode::F322F16;
      else if (dTy.getElementType().isBF16())
        preQuant = hivm::FixpipePreQuantMode::F322BF16;
      rewriter.create<hivm::FixpipeOp>(
          loc, TypeRange{}, mmad.getResult(0), dstView,
          hivm::FixpipeDMAModeAttr::get(ctx, hivm::FixpipeDMAMode::NZ2ND),
          hivm::FixpipeDualDstModeAttr(), hivm::FixpipeSubBlockAttr(),
          hivm::FixpipePreQuantModeAttr::get(ctx, preQuant),
          hivm::FixpipePreReluModeAttr(), BoolAttr(), BoolAttr(), Value{});
    }

    (void)elemA;
    (void)elemC;
    rewriter.eraseOp(op);
    return success();
  }
};

struct TileLoadFromView : OpRewritePattern<tile::LoadOp> {
  using OpRewritePattern<tile::LoadOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(tile::LoadOp op, PatternRewriter &rewriter) const override {
    if (!isa<tv::TensorViewType>(op.getSrc().getType()))
      return failure();
    return lowerViewLoad(op, rewriter);
  }
};

struct TileStoreToView : OpRewritePattern<tile::StoreOp> {
  using OpRewritePattern<tile::StoreOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(tile::StoreOp op, PatternRewriter &rewriter) const override {
    if (!isa<tv::TensorViewType>(op.getDst().getType()))
      return failure();
    return lowerViewStore(op, rewriter);
  }
};

struct CommonIRTensorViewToHIVMPass
    : public mlir::triton::impl::CommonIRTensorViewToHIVMBase<
          CommonIRTensorViewToHIVMPass> {
  void runOnOperation() override {
    getOperation().walk([](triton::FuncOp func) {
      legalizeTvPtrSignature(func);
      legalizeCubeLaunchPtrArgs(func);
    });
    IRRewriter rewriter(&getContext());
    threadTileBufferFixpipes(getOperation(), rewriter);
    RewritePatternSet patterns(&getContext());
    patterns.add<TileLoadFromView, TileStoreToView, TileCubeLaunchToHIVM,
                 TileLoadL1ToHIVM, TileMmadToHIVM, TileFixpipeToHIVM>(
        &getContext());
    if (failed(applyPatternsAndFoldGreedily(getOperation(), std::move(patterns))))
      return signalPassFailure();
  }
};
} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createCommonIRTensorViewToHIVMPass() {
  return std::make_unique<CommonIRTensorViewToHIVMPass>();
}
