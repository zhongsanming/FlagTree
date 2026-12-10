// Copyright 2026 FlagOS Contributors
// TLE-owned TensorView builder extensions for the Ascend backend.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "triton-shared/Dialect/TensorView/IR/TensorViewBuilder.h"
#include "triton-shared/Dialect/TensorView/IR/TensorViewDialect.h"

#include "ir.h"

using namespace mlir;
namespace py = pybind11;
static void ensureTvDialect(MLIRContext *ctx) {
  if (!ctx->getLoadedDialect<mlir::triton::tv::TensorViewDialect>()) ctx->getOrLoadDialect<mlir::triton::tv::TensorViewDialect>();
}


static mlir::triton::tv::PaddingValue parseTvPadding(const std::string &v) {
  if (v == "zero") return mlir::triton::tv::PaddingValue::ZERO;
  if (v == "nan") return mlir::triton::tv::PaddingValue::NAN_VALUE;
  if (v == "inf") return mlir::triton::tv::PaddingValue::POS_INF;
  if (v == "-inf") return mlir::triton::tv::PaddingValue::NEG_INF;
  throw std::invalid_argument("unknown TensorView padding value: " + v);
}

static mlir::triton::tile::MemorySpaceAttr toTileSpace(Attribute attr,
                                                       MLIRContext *ctx) {
  using MS = mlir::triton::tile::MemorySpace;
  if (auto as = dyn_cast_or_null<mlir::hivm::AddressSpaceAttr>(attr)) {
    switch (as.getAddressSpace()) {
    case mlir::hivm::AddressSpace::GM: return mlir::triton::tile::MemorySpaceAttr::get(ctx, MS::GM);
    case mlir::hivm::AddressSpace::L1: return mlir::triton::tile::MemorySpaceAttr::get(ctx, MS::L1);
    case mlir::hivm::AddressSpace::L0A: return mlir::triton::tile::MemorySpaceAttr::get(ctx, MS::L0A);
    case mlir::hivm::AddressSpace::L0B: return mlir::triton::tile::MemorySpaceAttr::get(ctx, MS::L0B);
    case mlir::hivm::AddressSpace::L0C: return mlir::triton::tile::MemorySpaceAttr::get(ctx, MS::L0C);
    case mlir::hivm::AddressSpace::UB: return mlir::triton::tile::MemorySpaceAttr::get(ctx, MS::UB);
    default: return mlir::triton::tile::MemorySpaceAttr::get(ctx, MS::UB);
    }
  }
  return mlir::triton::tile::MemorySpaceAttr::get(ctx, MS::UB);
}

void init_tle_tensorview_ir(py::module &&m) {
  auto *cls = ir::getBuilderClass();
  cls->def("get_tensor_view_ty",
           [](TritonOpBuilder &self, Type elementType, int64_t rank,
              std::string viewKind, std::vector<int64_t> tile) -> Type {
             ensureTvDialect(self.getBuilder().getContext());
             llvm::SmallVector<int64_t> dynShape(rank, ShapedType::kDynamic);
             llvm::SmallVector<int64_t> dynStrides(rank, ShapedType::kDynamic);
             Attribute encoding;
             if (viewKind == "partition") {
               encoding = mlir::triton::tv::PartitionViewAttr::get(
                   self.getBuilder().getContext(), tile,
                   mlir::triton::tv::PaddingValue::ZERO);
             } else if (!viewKind.empty()) {
               throw py::value_error("unsupported TensorView kind: " + viewKind);
             }
             return mlir::triton::tv::TensorViewType::get(
                 dynShape, elementType, dynStrides, encoding);
           })
      .def("create_tensor_view",
           [](TritonOpBuilder &self, Value base, std::vector<Value> shape,
              std::vector<Value> strides) -> Value {
             ensureTvDialect(self.getBuilder().getContext());
             FailureOr<Value> view = mlir::triton::tv::createTensorViewBase(
                 self.getBuilder(), self.getLastLoc(), base, shape, strides);
             if (failed(view))
               throw py::value_error(
                   "TensorView base pointers must not contain pointer offsets");
             return *view;
           })
      .def("create_partition_view",
           [](TritonOpBuilder &self, Value view, std::vector<int64_t> tile,
              std::string padding) -> Value {
             ensureTvDialect(self.getBuilder().getContext());
             return mlir::triton::tv::createPartitionView(
                 self.getBuilder(), self.getLastLoc(), view, tile,
                 parseTvPadding(padding));
           })
      .def("create_strided_view",
           [](TritonOpBuilder &self, Value view, std::vector<int64_t> tile,
              std::vector<int64_t> traversal, std::string padding) -> Value {
             ensureTvDialect(self.getBuilder().getContext());
             return mlir::triton::tv::createStridedView(
                 self.getBuilder(), self.getLastLoc(), view, tile, traversal,
                 parseTvPadding(padding));
           })
      .def("create_tile_load",
           [](TritonOpBuilder &self, Value view, std::vector<Value> index,
              Type resultTy, Attribute space) -> Value {
             ensureTvDialect(self.getBuilder().getContext());
             auto ms = toTileSpace(space, self.getBuilder().getContext());
             auto op = self.create<mlir::triton::tile::LoadOp>(
                 resultTy, view, ValueRange(index), mlir::triton::tile::EngineAttr(), ms);
             return op.getResult();
           })
      .def("create_tile_store",
           [](TritonOpBuilder &self, Value value, Value view,
              std::vector<Value> index, Attribute space) -> void {
             ensureTvDialect(self.getBuilder().getContext());
             auto ms = toTileSpace(space, self.getBuilder().getContext());
             self.create<mlir::triton::tile::StoreOp>(
                 value, view, ValueRange(index), mlir::triton::tile::EngineAttr(),
                 mlir::triton::tile::LayoutAttr(), mlir::triton::tile::LayoutAttr(),
                 mlir::StringAttr(), ms);
           });
}

static hivm::AddressSpace toHivmSpace(mlir::triton::tile::MemorySpace space) {
  using MS = mlir::triton::tile::MemorySpace;
  switch (space) {
  case MS::GM: return hivm::AddressSpace::GM;
  case MS::L1: return hivm::AddressSpace::L1;
  case MS::L0A: return hivm::AddressSpace::L0A;
  case MS::L0B: return hivm::AddressSpace::L0B;
  case MS::L0C: return hivm::AddressSpace::L0C;
  case MS::UB: return hivm::AddressSpace::UB;
  default: return hivm::AddressSpace::UB;
  }
}

static MemRefType bufToMemRef(mlir::triton::tile::BufType ty) {
  auto *ctx = ty.getElementType().getContext();
  return MemRefType::get(
      llvm::SmallVector<int64_t>(ty.getShape()), ty.getElementType(),
      MemRefLayoutAttrInterface{},
      hivm::AddressSpaceAttr::get(ctx, toHivmSpace(ty.getMemorySpace())));
}

static MemRefType bufToFlatMemRef(mlir::triton::tile::BufType ty) {
  auto *ctx = ty.getElementType().getContext();
  int64_t n = 1;
  for (auto d : ty.getShape())
    n *= d;
  return MemRefType::get(
      {n}, ty.getElementType(), MemRefLayoutAttrInterface{},
      hivm::AddressSpaceAttr::get(ctx, toHivmSpace(ty.getMemorySpace())));
}

void init_tle_fixpipe_ir(py::module &&m) {
  auto *cls = ir::getBuilderClass();
  cls->def("create_tile_fixpipe",
           [](TritonOpBuilder &self, Value src, Value dst,
              std::string mode) -> void {
             auto srcTy = dyn_cast<mlir::triton::tile::BufType>(src.getType());
             auto dstTy = dyn_cast<mlir::triton::tile::BufType>(dst.getType());
             if (!srcTy || !dstTy)
               throw py::value_error("tile_fixpipe expects tile buffers");
             auto *ctx = self.getBuilder().getContext();
             auto srcMemTy = bufToFlatMemRef(srcTy);
             auto dstMemTy = bufToMemRef(dstTy);
             Value srcMem = self
                                .create<UnrealizedConversionCastOp>(
                                    TypeRange{srcMemTy}, ValueRange{src})
                                .getResult(0);
             Value dstMem = self
                                .create<UnrealizedConversionCastOp>(
                                    TypeRange{dstMemTy}, ValueRange{dst})
                                .getResult(0);
             auto dma = mode == "nz2dn"
                            ? hivm::FixpipeDMAMode::NZ2DN
                            : (mode == "normal" ? hivm::FixpipeDMAMode::NZ2NZ
                                                : hivm::FixpipeDMAMode::NZ2ND);
             auto preQuant = hivm::FixpipePreQuantMode::NO_QUANT;
             auto dstElem = dstTy.getElementType();
             if (dstElem.isF16())
               preQuant = hivm::FixpipePreQuantMode::F322F16;
             else if (dstElem.isBF16())
               preQuant = hivm::FixpipePreQuantMode::F322BF16;
             self.create<hivm::FixpipeOp>(
                 TypeRange{}, srcMem, dstMem,
                 hivm::FixpipeDMAModeAttr::get(ctx, dma),
                 hivm::FixpipeDualDstModeAttr(), hivm::FixpipeSubBlockAttr(),
                 hivm::FixpipePreQuantModeAttr::get(ctx, preQuant),
                 hivm::FixpipePreReluModeAttr(), BoolAttr(), BoolAttr(), Value{});
           });
}
