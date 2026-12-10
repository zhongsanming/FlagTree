add_triton_library(CommonIRToHIVM
  CommonIRToHIVM.cpp
  TensorViewAccessAnalysis.cpp
  TensorViewStrategy.cpp
  TensorViewLowering.cpp
  TensorViewToHIVM.cpp
  ReduceSumStrengthPass.cpp

  DEPENDS
  CommonIRToHIVMConversionPassIncGen

  LINK_LIBS
  CommonIRIR
  TensorViewIR
  BiShengIRHIVMDialect
  MLIRIR
  MLIRPass
  MLIRTransforms
  MLIRSupport
  TritonIR
  MLIRMemRefDialect
  MLIRTensorDialect
  MLIRBufferizationDialect
  MLIRArithDialect
)

add_dependencies(CommonIRToHIVM TensorViewIR TensorViewAttrsIncGen)
