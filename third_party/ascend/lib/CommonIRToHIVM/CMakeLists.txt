add_triton_library(CommonIRToHIVM
  CommonIRToHIVM.cpp
  ReduceSumStrengthPass.cpp

  DEPENDS
  CommonIRToHIVMConversionPassIncGen

  LINK_LIBS
  CommonIRIR
  BiShengIRHIVMDialect
  MLIRAVEDialect
  BiShengIRScopeDialect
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

# Ensure the AVE dialect generated headers exist before this library compiles.
add_dependencies(CommonIRToHIVM MLIRAVEDialect)
