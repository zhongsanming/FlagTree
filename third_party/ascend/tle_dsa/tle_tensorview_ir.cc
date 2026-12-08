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
