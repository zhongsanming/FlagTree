#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
module attributes {hacc.target = #hacc.target<"Ascend950DT_9572">, ssbuffer.insertionOptimization} {
  func.func @matmul_kernel(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf16> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xf16> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xf16, #hivm.address_space<gm>>, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "mix", parallel_mode = "simd"} {
    %cst = arith.constant 0.000000e+00 : f16
    %c1_i32 = arith.constant 1 : i32
    %c128_i32 = arith.constant 128 : i32
    %c2_i32 = arith.constant 2 : i32
    %c0_i32 = arith.constant 0 : i32
    %c127_i32 = arith.constant 127 : i32
    %c128 = arith.constant 128 : index
    %c0 = arith.constant 0 : index
    %c64 = arith.constant 64 : index
    %cst_0 = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<128x128xf32>
    %1 = linalg.fill ins(%cst_0 : f32) outs(%0 : tensor<128x128xf32>) -> tensor<128x128xf32>
    %2 = arith.addi %arg6, %c127_i32 : i32
    %3 = arith.divsi %2, %c128_i32 : i32
    %4 = arith.divsi %arg13, %3 : i32
    %5 = arith.remsi %arg13, %3 : i32
    %6 = arith.index_cast %arg6 : i32 to index
    %7 = arith.index_cast %arg5 : i32 to index
    %8 = arith.muli %4, %c128_i32 : i32
    %9 = arith.muli %5, %c128_i32 : i32
    %10 = arith.addi %arg7, %c127_i32 : i32
    %11 = arith.divsi %10, %c128_i32 : i32
    %12 = scf.for %arg16 = %c0_i32 to %11 step %c1_i32 iter_args(%arg17 = %1) -> (tensor<128x128xf32>)  : i32 {
      %36 = arith.muli %arg16, %c128_i32 : i32
      %37 = arith.subi %arg7, %36 : i32
      %38 = arith.index_cast %8 : i32 to index
      %39 = arith.index_cast %arg8 : i32 to index
      %40 = arith.muli %38, %39 : index
      %41 = arith.index_cast %36 : i32 to index
      %42 = arith.addi %40, %41 : index
      %reinterpret_cast_9 = memref.reinterpret_cast %arg2 to offset: [%42], sizes: [128, 128], strides: [%39, 1] : memref<?xf16> to memref<128x128xf16, strided<[?, 1], offset: ?>>
      %alloc_10 = memref.alloc() : memref<128x128xf16>
      %43 = arith.addi %38, %c128 : index
      %44 = arith.maxsi %38, %7 : index
      %45 = arith.minsi %43, %44 : index
      %46 = arith.subi %45, %38 : index
      %47 = arith.index_cast %37 : i32 to index
      %48 = arith.maxsi %47, %c0 : index
      %49 = arith.minsi %48, %c128 : index
      %50 = arith.minsi %46, %c128 : index
      %51 = arith.maxsi %50, %c0 : index
      %52 = arith.minsi %49, %c128 : index
      %53 = arith.maxsi %52, %c0 : index
      %54 = arith.cmpi slt, %51, %c128 : index
      %55 = arith.cmpi slt, %53, %c128 : index
      %56 = arith.ori %54, %55 : i1
      scf.if %56 {
        linalg.fill ins(%cst : f16) outs(%alloc_10 : memref<128x128xf16>)
      } {hivm.unlikely_condition}
      %subview_11 = memref.subview %reinterpret_cast_9[0, 0] [%51, %53] [1, 1] : memref<128x128xf16, strided<[?, 1], offset: ?>> to memref<?x?xf16, strided<[?, 1], offset: ?>>
      %subview_12 = memref.subview %alloc_10[0, 0] [%51, %53] [1, 1] : memref<128x128xf16> to memref<?x?xf16, strided<[128, 1]>>
      memref.copy %subview_11, %subview_12 : memref<?x?xf16, strided<[?, 1], offset: ?>> to memref<?x?xf16, strided<[128, 1]>>
      %57 = bufferization.to_tensor %alloc_10 restrict writable : memref<128x128xf16>
      %58 = arith.muli %36, %arg9 : i32
      %59 = arith.index_cast %arg9 : i32 to index
      %60 = arith.index_cast %9 : i32 to index
      %61 = arith.index_cast %58 : i32 to index
      %62 = arith.addi %61, %60 : index
      %reinterpret_cast_13 = memref.reinterpret_cast %arg3 to offset: [%62], sizes: [128, 128], strides: [%59, 1] : memref<?xf16> to memref<128x128xf16, strided<[?, 1], offset: ?>>
      %alloc_14 = memref.alloc() : memref<128x128xf16>
      %63 = arith.addi %60, %c128 : index
      %64 = arith.maxsi %60, %6 : index
      %65 = arith.minsi %63, %64 : index
      %66 = arith.subi %65, %60 : index
      %67 = arith.minsi %66, %c128 : index
      %68 = arith.maxsi %67, %c0 : index
      %69 = arith.cmpi slt, %68, %c128 : index
      %70 = arith.ori %55, %69 : i1
      scf.if %70 {
        linalg.fill ins(%cst : f16) outs(%alloc_14 : memref<128x128xf16>)
      } {hivm.unlikely_condition}
      %subview_15 = memref.subview %reinterpret_cast_13[0, 0] [%53, %68] [1, 1] : memref<128x128xf16, strided<[?, 1], offset: ?>> to memref<?x?xf16, strided<[?, 1], offset: ?>>
      %subview_16 = memref.subview %alloc_14[0, 0] [%53, %68] [1, 1] : memref<128x128xf16> to memref<?x?xf16, strided<[128, 1]>>
      memref.copy %subview_15, %subview_16 : memref<?x?xf16, strided<[?, 1], offset: ?>> to memref<?x?xf16, strided<[128, 1]>>
      %71 = bufferization.to_tensor %alloc_14 restrict writable : memref<128x128xf16>
      %72 = linalg.matmul {indexing_maps = [#map, #map1, #map2], input_precision = "ieee"} ins(%57, %71 : tensor<128x128xf16>, tensor<128x128xf16>) outs(%arg17 : tensor<128x128xf32>) -> tensor<128x128xf32>
      scf.yield %72 : tensor<128x128xf32>
    }
    %extracted_slice = tensor.extract_slice %12[0, 0] [64, 128] [1, 1] : tensor<128x128xf32> to tensor<64x128xf32>
    %13 = arith.truncf %extracted_slice : tensor<64x128xf32> to tensor<64x128xf16>
    %14 = arith.muli %4, %c2_i32 : i32
    %15 = arith.index_cast %14 : i32 to index
    %16 = arith.muli %15, %c64 : index
    %17 = arith.subi %7, %16 : index
    %18 = arith.minsi %17, %c64 : index
    %19 = arith.maxsi %18, %c0 : index
    %20 = arith.muli %16, %6 : index
    %21 = arith.index_cast %5 : i32 to index
    %22 = arith.muli %21, %c128 : index
    %23 = arith.subi %6, %22 : index
    %24 = arith.minsi %23, %c128 : index
    %25 = arith.maxsi %24, %c0 : index
    %26 = arith.addi %20, %22 : index
    %reinterpret_cast = memref.reinterpret_cast %arg4 to offset: [%26], sizes: [64, 128], strides: [%6, 1] : memref<?xf16, #hivm.address_space<gm>> to memref<64x128xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
    %alloc = memref.alloc() : memref<64x128xf16, #hivm.address_space<ub>>
    %subview = memref.subview %reinterpret_cast[0, 0] [%19, %25] [1, 1] : memref<64x128xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
    %subview_1 = memref.subview %alloc[0, 0] [%19, %25] [1, 1] : memref<64x128xf16, #hivm.address_space<ub>> to memref<?x?xf16, strided<[128, 1]>, #hivm.address_space<ub>>
    %extracted_slice_2 = tensor.extract_slice %13[0, 0] [%19, %25] [1, 1] : tensor<64x128xf16> to tensor<?x?xf16>
    bufferization.materialize_in_destination %extracted_slice_2 in writable %subview_1 : (tensor<?x?xf16>, memref<?x?xf16, strided<[128, 1]>, #hivm.address_space<ub>>) -> ()
    hivm.hir.store ins(%subview_1 : memref<?x?xf16, strided<[128, 1]>, #hivm.address_space<ub>>) outs(%subview : memref<?x?xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>)
    %extracted_slice_3 = tensor.extract_slice %12[64, 0] [64, 128] [1, 1] : tensor<128x128xf32> to tensor<64x128xf32>
    %27 = arith.truncf %extracted_slice_3 : tensor<64x128xf32> to tensor<64x128xf16>
    %28 = arith.addi %14, %c1_i32 : i32
    %29 = arith.index_cast %28 : i32 to index
    %30 = arith.muli %29, %c64 : index
    %31 = arith.subi %7, %30 : index
    %32 = arith.minsi %31, %c64 : index
    %33 = arith.maxsi %32, %c0 : index
    %34 = arith.muli %30, %6 : index
    %35 = arith.addi %34, %22 : index
    %reinterpret_cast_4 = memref.reinterpret_cast %arg4 to offset: [%35], sizes: [64, 128], strides: [%6, 1] : memref<?xf16, #hivm.address_space<gm>> to memref<64x128xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
    %alloc_5 = memref.alloc() : memref<64x128xf16, #hivm.address_space<ub>>
    %subview_6 = memref.subview %reinterpret_cast_4[0, 0] [%33, %25] [1, 1] : memref<64x128xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
    %subview_7 = memref.subview %alloc_5[0, 0] [%33, %25] [1, 1] : memref<64x128xf16, #hivm.address_space<ub>> to memref<?x?xf16, strided<[128, 1]>, #hivm.address_space<ub>>
    %extracted_slice_8 = tensor.extract_slice %27[0, 0] [%33, %25] [1, 1] : tensor<64x128xf16> to tensor<?x?xf16>
    bufferization.materialize_in_destination %extracted_slice_8 in writable %subview_7 : (tensor<?x?xf16>, memref<?x?xf16, strided<[128, 1]>, #hivm.address_space<ub>>) -> ()
    hivm.hir.store ins(%subview_7 : memref<?x?xf16, strided<[128, 1]>, #hivm.address_space<ub>>) outs(%subview_6 : memref<?x?xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>)
    return
  }
}

