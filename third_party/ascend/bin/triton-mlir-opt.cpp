//===- triton-mlir-opt.cpp - Triton-Ascend Optimizer Driver -----*- C++ -*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
//
// Main entry function for triton-mlir-opt built as standalone binary.
// This tool combines MLIR dialects and BishengIR dialects.
//
//===----------------------------------------------------------------------===//

// BishengIR includes. Register explicitly so the standalone build does not
// need BMU (which is not part of STANDALONE_IR_BUILD_DIALECT).
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "bishengir/Dialect/MathExt/IR/MathExt.h"
#include "bishengir/Dialect/MemRefExt/IR/MemRefExt.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "bishengir/Dialect/Symbol/IR/Symbol.h"
#include "bishengir/Dialect/TensorView/IR/TensorViewDialect.h"

#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "llvm/Support/InitLLVM.h"

int main(int argc, char **argv) {
  // Register all MLIR dialects and passes
  mlir::DialectRegistry registry;
  mlir::registerAllDialects(registry);

  // Register the BishengIR dialects used by the Ascend pipeline.
  registry.insert<mlir::annotation::AnnotationDialect,
                  mlir::hacc::HACCDialect,
                  mlir::hfusion::HFusionDialect,
                  mlir::hivm::HIVMDialect,
                  mlir::hivmave::AVEDialect,
                  mlir::mathExt::MathExtDialect,
                  mlir::scope::ScopeDialect,
                  mlir::symbol::SymbolDialect,
                  mlir::tv::TensorViewDialect,
                  bishengir::memref_ext::MemRefExtDialect>();

  return mlir::asMainReturnCode(mlir::MlirOptMain(
      argc, argv, "Triton-Ascend optimizer driver\n", registry));
}
