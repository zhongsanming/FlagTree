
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
  if (auto bufTy = dyn_cast<tile::BufType>(val.getType()))
    targetTy = convertBufToMemRef(bufTy);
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

namespace {
struct TileCubeLaunchToHIVM : OpRewritePattern<tile::CubeLaunchOp> {
  using OpRewritePattern<tile::CubeLaunchOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tile::CubeLaunchOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value a = getAsMemRef(op.getA(), rewriter);
    Value b = getAsMemRef(op.getB(), rewriter);
    Value acc = getAsMemRef(op.getAcc(), rewriter);
    auto aTy = dyn_cast<MemRefType>(a.getType());
    auto bTy = dyn_cast<MemRefType>(b.getType());
    auto cTy = dyn_cast<MemRefType>(acc.getType());
    if (!aTy || !bTy || !cTy || aTy.getRank() != 2 || bTy.getRank() != 2 ||
        cTy.getRank() != 2)
      return rewriter.notifyMatchFailure(op, "MMAD expects rank-2 L1/L0C buffers");

    int64_t M = aTy.getShape()[0];
    int64_t K = aTy.getShape()[1];
    int64_t N = bTy.getShape()[1];
    auto indexTy = rewriter.getIndexType();
    Value init = rewriter.create<arith::ConstantIntOp>(
        loc, op.getInit().has_value() ? 1 : 0, 1);
    Value realM = rewriter.create<arith::ConstantIndexOp>(loc, M);
    Value realK = rewriter.create<arith::ConstantIndexOp>(loc, K);
    Value realN = rewriter.create<arith::ConstantIndexOp>(loc, N);
    auto unit = rewriter.getUnitAttr();
    // Tile buffers are lowered to flat memrefs; the rank-2 value seen here is
    // only an unrealized cast of that flat allocation. Always work on the
    // underlying flat memref so no rank-changing cast survives to codegen.
    auto unwrapFlat = [](Value mem) -> Value {
      if (auto cast = mem.getDefiningOp<UnrealizedConversionCastOp>()) {
        if (cast->getNumOperands() == 1 &&
            isa<MemRefType>(cast->getOperand(0).getType()))
          return cast->getOperand(0);
      }
      return mem;
    };
    auto to2DTensor = [&](Value mem, Type bufType) -> Value {
      auto bufTy = dyn_cast<tile::BufType>(bufType);
      if (!bufTy)
        return mem;
      auto shape = llvm::SmallVector<int64_t>(bufTy.getShape());
      if (shape.size() != 2)
        return mem;
      mem = unwrapFlat(mem);
      auto memTy = dyn_cast<MemRefType>(mem.getType());
      if (!memTy)
        return mem;
      auto tTy = RankedTensorType::get(shape, memTy.getElementType());
      if (memTy.getRank() == 2)
        return rewriter.create<bufferization::ToTensorOp>(
            loc, tTy, mem, /*restrict=*/true, /*writable=*/false);
      if (memTy.getRank() != 1)
        return mem;
      auto flatTy = RankedTensorType::get({memTy.getNumElements()},
                                          memTy.getElementType());
      Value flat = rewriter.create<bufferization::ToTensorOp>(
          loc, flatTy, mem, /*restrict=*/true, /*writable=*/false);
      ReassociationIndices group{0, 1};
      return rewriter.create<tensor::ExpandShapeOp>(
          loc, tTy, flat, ArrayRef<ReassociationIndices>{group});
    };
    auto toFractalCTensor = [&](Value mem, Type bufType) -> Value {
      auto bufTy = dyn_cast<tile::BufType>(bufType);
      if (!bufTy)
        return mem;
      mem = unwrapFlat(mem);
      auto memTy = dyn_cast<MemRefType>(mem.getType());
      if (!memTy)
        return mem;
      auto shape = llvm::SmallVector<int64_t>(bufTy.getShape());
      if (shape.size() != 2)
        return mem;
      constexpr int64_t blk = 16;
      int64_t M = shape[0], N = shape[1];
      if (M % blk || N % blk)
        return mem;
      llvm::SmallVector<int64_t> fshape{M / blk, N / blk, blk, blk};
      llvm::SmallVector<int64_t> strides{(N / blk) * blk * blk, blk * blk, blk,
                                        1};
      auto viewTy = MemRefType::get(fshape, memTy.getElementType(),
                                    MemRefLayoutAttrInterface{},
                                    memTy.getMemorySpace());
      Value view = rewriter.create<memref::ReinterpretCastOp>(
          loc, viewTy, mem, 0, fshape, strides);
      auto tTy = RankedTensorType::get(fshape, memTy.getElementType());
      return rewriter.create<bufferization::ToTensorOp>(
          loc, tTy, view, /*restrict=*/true, /*writable=*/true);
    };
    Value aView = to2DTensor(a, op.getA().getType());
    Value bView = to2DTensor(b, op.getB().getType());
    Value cView = toFractalCTensor(acc, op.getAcc().getType());
    auto mmad = rewriter.create<hivm::MmadL1Op>(
        loc, TypeRange{cView.getType()}, aView, bView, init, realM, realK,
        realN, cView,
        /*per_channel_bias=*/Value{},
        op.getTransposeA().has_value() ? unit : UnitAttr{},
        op.getTransposeB().has_value() ? unit : UnitAttr{},
        /*enable_HF32=*/UnitAttr{}, /*enable_I4=*/UnitAttr{});
    mmad->setAttr("already_set_real_mkn", rewriter.getUnitAttr());
    auto rewire = [&](hivm::FixpipeOp fp) {
      Value src = fp.getSrc();
      bool match = (src == acc);
      if (!match) {
        if (auto cast = src.getDefiningOp<UnrealizedConversionCastOp>())
          match = cast->getNumOperands() == 1 &&
                  cast->getOperand(0) == op.getAcc();
      }
      if (match)
        fp.getSrcMutable().assign(mmad.getResult(0));
    };
    if (Block *block = op->getBlock())
      block->walk(rewire);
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
    getOperation().walk([](triton::FuncOp func) { legalizeTvPtrSignature(func); });
    RewritePatternSet patterns(&getContext());
    patterns.add<TileLoadFromView, TileStoreToView, TileCubeLaunchToHIVM>(&getContext());
    if (failed(applyPatternsAndFoldGreedily(getOperation(), std::move(patterns))))
      return signalPassFailure();
  }
};
} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createCommonIRTensorViewToHIVMPass() {
  return std::make_unique<CommonIRTensorViewToHIVMPass>();
}
