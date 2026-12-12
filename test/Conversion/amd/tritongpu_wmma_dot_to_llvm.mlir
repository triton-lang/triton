// RUN: triton-opt %s --split-input-file --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1100 --convert-builtin-func-to-llvm | FileCheck %s
// RUN: triton-opt %s --split-input-file --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1170 --convert-builtin-func-to-llvm | FileCheck %s --check-prefixes=CHECK,WMMA2FP8
// RUN: triton-opt %s --split-input-file --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1200 --convert-builtin-func-to-llvm | FileCheck %s --check-prefixes=CHECK,WMMA2FP8
// RUN: triton-opt %s --split-input-file --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1250 --convert-builtin-func-to-llvm | FileCheck %s --check-prefixes=GFX1250,GFX1250-NATIVE
// RUN: triton-opt %s --split-input-file --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1250-strict --convert-builtin-func-to-llvm --verify-diagnostics | FileCheck %s --check-prefixes=GFX1250

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#mma1 = #ttg.amd_wmma<{version = 1, ctaLayout = {warp = [[0, 1], [1, 0]]}}>
#mma2 = #ttg.amd_wmma<{version = 2, ctaLayout = {warp = [[0, 1], [1, 0]]}}>
#mma2_transposed = #ttg.amd_wmma<{version = 2, ctaLayout = {warp = [[0, 1], [1, 0]]}, isTranspose = true}>
#mma2_i4 = #ttg.amd_wmma<{version = 2, ctaLayout = {warp = [[0, 1], [1, 0]]}, isTranspose = true, instrShape = [16, 16, 32]}>
#mma3 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 32]}>
#mma3_transposed = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, isTranspose = true, instrShape = [16, 16, 32]}>
#mma3_f8 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  //  CHECK-LABEL: wmma1_dot_operand
  tt.func @wmma1_dot_operand(%arg0: !ttg.memdesc<64x64xf16, #shared, #smem>, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // 2 CTA * 4 rep * load_per_thread_per_instr
    // CHECK-COUNT-16: llvm.load %{{.*}} : !llvm.ptr<3> -> vector<8xf16>
    %0 = ttg.local_load %arg0 : !ttg.memdesc<64x64xf16, #shared, #smem> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 16}>>
    // CHECK-COUNT-128: llvm.load %{{.*}} : !llvm.ptr<3> -> vector<1xf16>
    %1 = ttg.local_load %arg0 : !ttg.memdesc<64x64xf16, #shared, #smem> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 16}>>

    %ptr0 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 16}>>
    %ptr1 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 16}>>
    tt.store %ptr0, %0 : tensor<64x64x!tt.ptr<f16>, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 16}>>
    tt.store %ptr1, %1 : tensor<64x64x!tt.ptr<f16>, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 16}>>
    tt.return
  }

  //  CHECK-LABEL: wmma2_dot_operand
  tt.func @wmma2_dot_operand(%arg0: !ttg.memdesc<64x64xf16, #shared, #smem>, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // 2 CTA * 4 rep * load_per_thread_per_instr
    // CHECK-COUNT-8: llvm.load %{{.*}} : !llvm.ptr<3> -> vector<8xf16>
    %0 = ttg.local_load %arg0 : !ttg.memdesc<64x64xf16, #shared, #smem> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma2, kWidth = 8}>>
    // CHECK-COUNT-64: llvm.load %{{.*}} : !llvm.ptr<3> -> vector<1xf16>
    %1 = ttg.local_load %arg0 : !ttg.memdesc<64x64xf16, #shared, #smem> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 8}>>

    %ptr0 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #ttg.dot_op<{opIdx = 0, parent = #mma2, kWidth = 8}>>
    %ptr1 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 8}>>
    tt.store %ptr0, %0 : tensor<64x64x!tt.ptr<f16>, #ttg.dot_op<{opIdx = 0, parent = #mma2, kWidth = 8}>>
    tt.store %ptr1, %1 : tensor<64x64x!tt.ptr<f16>, #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 8}>>
    tt.return
  }

  //  GFX1250-LABEL: wmma3_dot_operand_bf16
  tt.func @wmma3_dot_operand_bf16(%arg0: !ttg.memdesc<64x64xbf16, #shared, #smem>, %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // GFX1250-COUNT-8: llvm.load %{{.*}} : !llvm.ptr<3> -> vector<8xbf16>
    %0 = ttg.local_load %arg0 : !ttg.memdesc<64x64xbf16, #shared, #smem> -> tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma3, kWidth = 8}>>
    // GFX1250-COUNT-8: llvm.call_intrinsic "llvm.amdgcn.ds.load.tr16.b128"(%{{.*}}) : (!llvm.ptr<3>) -> vector<8xbf16>
    %1 = ttg.local_load %arg0 : !ttg.memdesc<64x64xbf16, #shared, #smem> -> tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma3, kWidth = 8}>>

    %ptr0 = tt.splat %arg1 : !tt.ptr<bf16> -> tensor<64x64x!tt.ptr<bf16>, #ttg.dot_op<{opIdx = 0, parent = #mma3, kWidth = 8}>>
    %ptr1 = tt.splat %arg1 : !tt.ptr<bf16> -> tensor<64x64x!tt.ptr<bf16>, #ttg.dot_op<{opIdx = 1, parent = #mma3, kWidth = 8}>>
    tt.store %ptr0, %0 : tensor<64x64x!tt.ptr<bf16>, #ttg.dot_op<{opIdx = 0, parent = #mma3, kWidth = 8}>>
    tt.store %ptr1, %1 : tensor<64x64x!tt.ptr<bf16>, #ttg.dot_op<{opIdx = 1, parent = #mma3, kWidth = 8}>>
    tt.return
  }

  //  CHECK-LABEL: wmma1_dot_f16
  tt.func @wmma1_dot_f16(%arg0: tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 16}>>, %arg1: tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 16}>>, %arg2: tensor<16x16xf16, #mma1>, %arg3: !tt.ptr<f16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // CHECK: llvm.mlir.undef : vector<16xf16>
    // CHECK-COUNT-8: llvm.extractvalue %{{.*}} : !llvm.struct<(f16, f16, f16, f16, f16, f16, f16, f16)>
    // CHECK-COUNT-8: llvm.insertelement {{.*}} : vector<16xf16>
    // CHECK-COUNT-16: llvm.extractvalue %{{.*}} : !llvm.struct<(f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16)>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<16xf16>
    // CHECK-COUNT-16: llvm.extractvalue %{{.*}} : !llvm.struct<(f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16)>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<16xf16>
    // CHECK: wmma.f16.16x16x16.f16{{.*}} : (vector<16xf16>, vector<16xf16>, vector<16xf16>, i1) -> vector<16xf16>
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 16}>> * tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 16}>> -> tensor<16x16xf16, #mma1>
    // CHECK-COUNT-8: llvm.extractelement {{.*}} : vector<16xf16>
    // CHECK-COUNT-8: llvm.insertelement {{.*}} : vector<1xf16>

    %ptr0 = tt.splat %arg3 : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>, #mma1>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f16>, #mma1>
    tt.return
  }

  //  CHECK-LABEL: wmma1_dot_bf16
  tt.func @wmma1_dot_bf16(%arg0: tensor<16x16xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 16}>>, %arg1: tensor<16x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 16}>>, %arg2: tensor<16x16xbf16, #mma1>, %arg3: !tt.ptr<bf16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // CHECK-COUNT-8: llvm.extractvalue %{{.*}} : !llvm.struct<(bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16)>
    // CHECK-COUNT-16: llvm.extractvalue %{{.*}} : !llvm.struct<(bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16)>
    // CHECK: llvm.bitcast %{{.*}} : vector<16xbf16> to vector<16xi16>
    // CHECK-COUNT-16: llvm.extractvalue %{{.*}} : !llvm.struct<(bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16)>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<16xbf16>
    // CHECK: llvm.bitcast %{{.*}} : vector<16xbf16> to vector<16xi16>
    // CHECK: wmma.bf16.16x16x16.bf16{{.*}} : (vector<16xi16>, vector<16xi16>, vector<16xbf16>, i1) -> vector<16xbf16>
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x16xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 16}>> * tensor<16x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 16}>> -> tensor<16x16xbf16, #mma1>

    %ptr0 = tt.splat %arg3 : !tt.ptr<bf16> -> tensor<16x16x!tt.ptr<bf16>, #mma1>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<bf16>, #mma1>
    tt.return
  }

  //  CHECK-LABEL: wmma1_dot_f16_tied
  tt.func @wmma1_dot_f16_tied(%arg0: tensor<64x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 16}>>, %arg1: tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 16}>>, %arg2: tensor<64x16xf16, #mma1>, %arg3: !tt.ptr<f16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // CHECK-COUNT-16: llvm.extractvalue %{{.*}} : !llvm.struct<(f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16)>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<16xf16>
    // CHECK-COUNT-16: llvm.extractvalue %{{.*}} : !llvm.struct<(f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16)>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<16xf16>
    // CHECK-COUNT-16: llvm.extractvalue %{{.*}} : !llvm.struct<(f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16)>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<16xf16>
    // CHECK-COUNT-16: llvm.extractvalue %{{.*}} : !llvm.struct<(f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16)>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<16xf16>
    // CHECK-COUNT-2: wmma.f16.16x16x16.f16.tied{{.*}} : (vector<16xf16>, vector<16xf16>, vector<16xf16>, i1) -> vector<16xf16>
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<64x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 16}>> * tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 16}>> -> tensor<64x16xf16, #mma1>
    // CHECK-COUNT-16: llvm.extractelement {{.*}} : vector<16xf16>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<1xf16>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f16> -> tensor<64x16x!tt.ptr<f16>, #mma1>
    tt.store %ptr0, %0 : tensor<64x16x!tt.ptr<f16>, #mma1>
    tt.return
  }

  //  CHECK-LABEL: wmma1_dot_bf16_tied
  tt.func @wmma1_dot_bf16_tied(%arg0: tensor<64x16xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 16}>>, %arg1: tensor<16x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 16}>>, %arg2: tensor<64x16xbf16, #mma1>, %arg3: !tt.ptr<bf16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // CHECK-COUNT-16: llvm.extractvalue %{{.*}} : !llvm.struct<(bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16)>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<16xbf16>
    // CHECK-COUNT-16: llvm.extractvalue %{{.*}} : !llvm.struct<(bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16)>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<16xbf16>
    // CHECK-COUNT-16: llvm.extractvalue %{{.*}} : !llvm.struct<(bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16)>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<16xbf16>
    // CHECK-COUNT-16: llvm.extractvalue %{{.*}} : !llvm.struct<(bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16, bf16)>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<16xbf16>
    // CHECK-COUNT-2: wmma.bf16.16x16x16.bf16.tied{{.*}} : (vector<16xi16>, vector<16xi16>, vector<16xbf16>, i1) -> vector<16xbf16>
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<64x16xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 16}>> * tensor<16x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 16}>> -> tensor<64x16xbf16, #mma1>
    // CHECK-COUNT-16: llvm.extractelement {{.*}} : vector<16xbf16>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<1xbf16>
    %ptr0 = tt.splat %arg3 : !tt.ptr<bf16> -> tensor<64x16x!tt.ptr<bf16>, #mma1>
    tt.store %ptr0, %0 : tensor<64x16x!tt.ptr<bf16>, #mma1>
    tt.return
  }

  //  CHECK-LABEL: wmma1_dot_int8_32
  tt.func @wmma1_dot_int8_32(%arg0: tensor<16x16xi8, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 16}>>, %arg1: tensor<16x16xi8, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 16}>>, %arg2: tensor<16x16xi32, #mma1>, %arg3: !tt.ptr<i32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // CHECK-COUNT-8: llvm.extractvalue %{{.*}} : !llvm.struct<(i32, i32, i32, i32, i32, i32, i32, i32)>
    // CHECK-COUNT-16: llvm.extractvalue %{{.*}} : !llvm.struct<(i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8)>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<16xi8>
    // CHECK: llvm.bitcast %{{.*}} : vector<16xi8> to vector<4xi32>
    // CHECK-COUNT-16: llvm.extractvalue %{{.*}} : !llvm.struct<(i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8)>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<16xi8>
    // CHECK: llvm.bitcast %{{.*}} : vector<16xi8> to vector<4xi32>
    // CHECK: wmma.i32.16x16x16.iu8{{.*}} : (i1, vector<4xi32>, i1, vector<4xi32>, vector<8xi32>, i1) -> vector<8xi32>
    %0 = tt.dot %arg0, %arg1, %arg2 {inputPrecision = 2 : i32, maxNumImpreciseAcc = 0 : i32} : tensor<16x16xi8, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 16}>> * tensor<16x16xi8, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 16}>> -> tensor<16x16xi32, #mma1>
    // CHECK-COUNT-8: llvm.insertelement {{.*}} : vector<1xi32>
    %ptr0 = tt.splat %arg3 : !tt.ptr<i32> -> tensor<16x16x!tt.ptr<i32>, #mma1>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<i32>, #mma1>
    tt.return
  }

  //  CHECK-LABEL: wmma1_dot_int4_32
  tt.func @wmma1_dot_int4_32(%arg0: tensor<16x16xi4, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 16}>>, %arg1: tensor<16x16xi4, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 16}>>, %arg2: tensor<16x16xi32, #mma1>, %arg3: !tt.ptr<i32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // CHECK-COUNT-8: llvm.extractvalue %{{.*}} : !llvm.struct<(i32, i32, i32, i32, i32, i32, i32, i32)>
    // CHECK-COUNT-16: llvm.extractvalue %{{.*}} : !llvm.struct<(i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4)>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<16xi4>
    // CHECK: llvm.bitcast %{{.*}} : vector<16xi4> to vector<2xi32>
    // CHECK-COUNT-16: llvm.extractvalue %{{.*}} : !llvm.struct<(i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4)>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<16xi4>
    // CHECK: llvm.bitcast %{{.*}} : vector<16xi4> to vector<2xi32>
    // CHECK: wmma.i32.16x16x16.iu4{{.*}} : (i1, vector<2xi32>, i1, vector<2xi32>, vector<8xi32>, i1) -> vector<8xi32>
    %0 = tt.dot %arg0, %arg1, %arg2 {inputPrecision = 2 : i32, maxNumImpreciseAcc = 0 : i32} : tensor<16x16xi4, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 16}>> * tensor<16x16xi4, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 16}>> -> tensor<16x16xi32, #mma1>
    // CHECK-COUNT-8: llvm.insertelement {{.*}} : vector<1xi32>
    %ptr0 = tt.splat %arg3 : !tt.ptr<i32> -> tensor<16x16x!tt.ptr<i32>, #mma1>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<i32>, #mma1>
    tt.return
  }

  //  CHECK-LABEL: wmma2_dot_int4_32
  tt.func @wmma2_dot_int4_32(%arg0: tensor<16x32xi4, #ttg.dot_op<{opIdx = 0, parent = #mma2_i4, kWidth = 16}>>, %arg1: tensor<32x16xi4, #ttg.dot_op<{opIdx = 1, parent = #mma2_i4, kWidth = 16}>>, %arg2: tensor<16x16xi32, #mma2_i4>, %arg3: !tt.ptr<i32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // CHECK-COUNT-8: llvm.extractvalue %{{.*}} : !llvm.struct<(i32, i32, i32, i32, i32, i32, i32, i32)>
    // CHECK-COUNT-16: llvm.extractvalue %{{.*}} : !llvm.struct<(i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4)>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<16xi4>
    // CHECK: llvm.bitcast %{{.*}} : vector<16xi4> to vector<2xi32>
    // CHECK-COUNT-16: llvm.extractvalue %{{.*}} : !llvm.struct<(i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4, i4)>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<16xi4>
    // CHECK: llvm.bitcast %{{.*}} : vector<16xi4> to vector<2xi32>
    // CHECK: wmma.i32.16x16x32.iu4{{.*}} : (i1, vector<2xi32>, i1, vector<2xi32>, vector<8xi32>, i1) -> vector<8xi32>
    %0 = tt.dot %arg0, %arg1, %arg2 {inputPrecision = 2 : i32, maxNumImpreciseAcc = 0 : i32} : tensor<16x32xi4, #ttg.dot_op<{opIdx = 0, parent = #mma2_i4, kWidth = 16}>> * tensor<32x16xi4, #ttg.dot_op<{opIdx = 1, parent = #mma2_i4, kWidth = 16}>> -> tensor<16x16xi32, #mma2_i4>
    // CHECK-COUNT-8: llvm.insertelement {{.*}} : vector<1xi32>
    %ptr0 = tt.splat %arg3 : !tt.ptr<i32> -> tensor<16x16x!tt.ptr<i32>, #mma2_i4>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<i32>, #mma2_i4>
    tt.return
  }

  // Regression test: non-scaled WMMA v2 dot with i8 operands (kBase=8).
  // Operands must be bitcast to i32, not i64 (i64 is only for scale operands).
  //  CHECK-LABEL: wmma2_dot_int8_32
  tt.func @wmma2_dot_int8_32(%arg0: tensor<16x16xi8, #ttg.dot_op<{opIdx = 0, parent = #mma2, kWidth = 8}>>, %arg1: tensor<16x16xi8, #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 8}>>, %arg2: tensor<16x16xi32, #mma2>, %arg3: !tt.ptr<i32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // CHECK-COUNT-8: llvm.extractvalue %{{.*}} : !llvm.struct<(i32, i32, i32, i32, i32, i32, i32, i32)>
    // CHECK-COUNT-8: llvm.extractvalue %{{.*}} : !llvm.struct<(i8, i8, i8, i8, i8, i8, i8, i8)>
    // CHECK-COUNT-8: llvm.insertelement {{.*}} : vector<8xi8>
    // CHECK: llvm.bitcast %{{.*}} : vector<8xi8> to vector<2xi32>
    // CHECK-COUNT-8: llvm.extractvalue %{{.*}} : !llvm.struct<(i8, i8, i8, i8, i8, i8, i8, i8)>
    // CHECK-COUNT-8: llvm.insertelement {{.*}} : vector<8xi8>
    // CHECK: llvm.bitcast %{{.*}} : vector<8xi8> to vector<2xi32>
    // CHECK: wmma.i32.16x16x16.iu8{{.*}} : (i1, vector<2xi32>, i1, vector<2xi32>, vector<8xi32>, i1) -> vector<8xi32>
    %0 = tt.dot %arg0, %arg1, %arg2 {inputPrecision = 2 : i32, maxNumImpreciseAcc = 0 : i32} : tensor<16x16xi8, #ttg.dot_op<{opIdx = 0, parent = #mma2, kWidth = 8}>> * tensor<16x16xi8, #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 8}>> -> tensor<16x16xi32, #mma2>
    // CHECK-COUNT-8: llvm.insertelement {{.*}} : vector<1xi32>
    %ptr0 = tt.splat %arg3 : !tt.ptr<i32> -> tensor<16x16x!tt.ptr<i32>, #mma2>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<i32>, #mma2>
    tt.return
  }

  // Regression test: non-scaled WMMA v2 dot with fp8 operands (kBase=8).
  // Operands must be bitcast to i32, not i64 (i64 is only for scale operands).
  // WMMA2FP8-LABEL: wmma2_dot_fp8
  tt.func @wmma2_dot_fp8(%arg0: tensor<16x16xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma2, kWidth = 8}>>, %arg1: tensor<16x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 8}>>, %arg2: tensor<16x16xf32, #mma2>, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // WMMA2FP8-COUNT-8: llvm.extractvalue %{{.*}} : !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32)>
    // WMMA2FP8-COUNT-8: llvm.insertelement {{.*}} : vector<8xf32>
    // WMMA2FP8-COUNT-8: llvm.insertelement {{.*}} : vector<8xi8>
    // WMMA2FP8: llvm.bitcast %{{.*}} : vector<8xi8> to vector<2xi32>
    // WMMA2FP8-COUNT-8: llvm.insertelement {{.*}} : vector<8xi8>
    // WMMA2FP8: llvm.bitcast %{{.*}} : vector<8xi8> to vector<2xi32>
    // WMMA2FP8: wmma.f32.16x16x16.fp8.fp8{{.*}} : (vector<2xi32>, vector<2xi32>, vector<8xf32>) -> vector<8xf32>
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x16xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma2, kWidth = 8}>> * tensor<16x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 8}>> -> tensor<16x16xf32, #mma2>
    // WMMA2FP8-COUNT-8: llvm.insertelement {{.*}} : vector<1xf32>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>, #mma2>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f32>, #mma2>
    tt.return
  }

  // WMMA2FP8-LABEL: wmma2_dot_fp8_bf8
  tt.func @wmma2_dot_fp8_bf8(%arg0: tensor<16x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma2, kWidth = 8}>>, %arg1: tensor<64x16xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 8}>>, %arg2: tensor<16x16xf32, #mma2>, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // WMMA2FP8-COUNT-8: llvm.extractvalue %{{.*}} : !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32)>
    // WMMA2FP8-COUNT-8: llvm.insertelement {{.*}} : vector<8xf32>
    // WMMA2FP8-COUNT-8: llvm.insertelement {{.*}} : vector<8xi8>
    // WMMA2FP8: llvm.bitcast %{{.*}} : vector<8xi8> to vector<2xi32>
    // WMMA2FP8-COUNT-8: llvm.insertelement {{.*}} : vector<8xi8>
    // WMMA2FP8: llvm.bitcast %{{.*}} : vector<8xi8> to vector<2xi32>
    // WMMA2FP8-COUNT-4: wmma.f32.16x16x16.fp8.bf8{{.*}} : (vector<2xi32>, vector<2xi32>, vector<8xf32>) -> vector<8xf32>
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma2, kWidth = 8}>> * tensor<64x16xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 8}>> -> tensor<16x16xf32, #mma2>
    // WMMA2FP8-COUNT-8: llvm.insertelement {{.*}} : vector<1xf32>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>, #mma2>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f32>, #mma2>
    tt.return
  }

  // WMMA2FP8-LABEL: wmma2_dot_bf8_fp8
  tt.func @wmma2_dot_bf8_fp8(%arg0: tensor<16x64xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma2, kWidth = 8}>>, %arg1: tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 8}>>, %arg2: tensor<16x16xf32, #mma2>, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // WMMA2FP8-COUNT-8: llvm.extractvalue %{{.*}} : !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32)>
    // WMMA2FP8-COUNT-8: llvm.insertelement {{.*}} : vector<8xf32>
    // WMMA2FP8-COUNT-8: llvm.insertelement {{.*}} : vector<8xi8>
    // WMMA2FP8: llvm.bitcast %{{.*}} : vector<8xi8> to vector<2xi32>
    // WMMA2FP8-COUNT-8: llvm.insertelement {{.*}} : vector<8xi8>
    // WMMA2FP8: llvm.bitcast %{{.*}} : vector<8xi8> to vector<2xi32>
    // WMMA2FP8-COUNT-4: wmma.f32.16x16x16.bf8.fp8{{.*}} : (vector<2xi32>, vector<2xi32>, vector<8xf32>) -> vector<8xf32>
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x64xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma2, kWidth = 8}>> * tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 8}>> -> tensor<16x16xf32, #mma2>
    // WMMA2FP8-COUNT-8: llvm.insertelement {{.*}} : vector<1xf32>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>, #mma2>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f32>, #mma2>
    tt.return
  }

  // WMMA2FP8-LABEL: wmma2_dot_bf8
  tt.func @wmma2_dot_bf8(%arg0: tensor<16x64xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma2, kWidth = 8}>>, %arg1: tensor<64x16xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 8}>>, %arg2: tensor<16x16xf32, #mma2>, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // WMMA2FP8-COUNT-8: llvm.extractvalue %{{.*}} : !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32)>
    // WMMA2FP8-COUNT-8: llvm.insertelement {{.*}} : vector<8xf32>
    // WMMA2FP8-COUNT-8: llvm.insertelement {{.*}} : vector<8xi8>
    // WMMA2FP8: llvm.bitcast %{{.*}} : vector<8xi8> to vector<2xi32>
    // WMMA2FP8-COUNT-8: llvm.insertelement {{.*}} : vector<8xi8>
    // WMMA2FP8: llvm.bitcast %{{.*}} : vector<8xi8> to vector<2xi32>
    // WMMA2FP8-COUNT-4: wmma.f32.16x16x16.bf8.bf8{{.*}} : (vector<2xi32>, vector<2xi32>, vector<8xf32>) -> vector<8xf32>
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x64xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma2, kWidth = 8}>> * tensor<64x16xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 8}>> -> tensor<16x16xf32, #mma2>
    // WMMA2FP8-COUNT-8: llvm.insertelement {{.*}} : vector<1xf32>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>, #mma2>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f32>, #mma2>
    tt.return
  }

  //  CHECK-LABEL: wmma2_dot
  tt.func @wmma2_dot(%arg0: tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma2, kWidth = 8}>>, %arg1: tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 8}>>, %arg2: tensor<16x16xf16, #mma2>, %arg3: !tt.ptr<f16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // CHECK-COUNT-8: llvm.extractvalue %{{.*}} : !llvm.struct<(f16, f16, f16, f16, f16, f16, f16, f16)>
    // CHECK-COUNT-8: llvm.extractvalue %{{.*}} : !llvm.struct<(f16, f16, f16, f16, f16, f16, f16, f16)>
    // CHECK-COUNT-8: llvm.extractvalue %{{.*}} : !llvm.struct<(f16, f16, f16, f16, f16, f16, f16, f16)>
    // CHECK: wmma.f16.16x16x16.f16{{.*}} : (vector<8xf16>, vector<8xf16>, vector<8xf16>, i1) -> vector<8xf16>
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma2, kWidth = 8}>> * tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 8}>> -> tensor<16x16xf16, #mma2>
    // CHECK-COUNT-8: llvm.extractelement {{.*}} : vector<8xf16>
    // CHECK-COUNT-8: llvm.insertelement {{.*}} : vector<1xf16>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>, #mma2>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f16>, #mma2>
    tt.return
  }

  // CHECK-LABEL: wmma2_transposed_dot
  tt.func @wmma2_transposed_dot(%arg0: tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma2_transposed, kWidth = 8}>>, %arg1: tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma2_transposed, kWidth = 8}>>, %arg2: tensor<16x16xf16, #mma2_transposed>) {
    // CHECK: wmma.f16.16x16x16.f16{{.*}} : (vector<8xf16>, vector<8xf16>, vector<8xf16>, i1) -> vector<8xf16>
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma2_transposed, kWidth = 8}>> * tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma2_transposed, kWidth = 8}>> -> tensor<16x16xf16, #mma2_transposed>
    tt.return
  }

  // kWidth = 16 spans two wmma instructions: the first takes registers 0-7 and
  // the second registers 8-15 of each lane.
  // CHECK-LABEL: wmma2_dot_kwidth16
  tt.func @wmma2_dot_kwidth16(%arg0: tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma2, kWidth = 16}>>, %arg1: tensor<32x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 16}>>, %arg2: tensor<16x16xf32, #mma2>) {
    // CHECK: llvm.extractvalue %arg0[0] :
    // CHECK: llvm.extractvalue %arg0[7] :
    // CHECK: llvm.extractvalue %arg1[0] :
    // CHECK: llvm.extractvalue %arg1[7] :
    // CHECK: wmma.f32.16x16x16.f16
    // CHECK: llvm.extractvalue %arg0[8] :
    // CHECK: llvm.extractvalue %arg0[15] :
    // CHECK: llvm.extractvalue %arg1[8] :
    // CHECK: llvm.extractvalue %arg1[15] :
    // CHECK: wmma.f32.16x16x16.f16
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma2, kWidth = 16}>> * tensor<32x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 16}>> -> tensor<16x16xf32, #mma2>
    tt.return
  }

  //  CHECK-LABEL: blocked_to_wmma1
  tt.func @blocked_to_wmma1(%arg0: tensor<128x16xi32, #blocked>) {
    // CHECK-COUNT-16: llvm.extractvalue {{.*}} : !llvm.struct<(i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<1xi32>
    %0 = ttg.convert_layout %arg0 {allocation.offset = 0 : i32} : tensor<128x16xi32, #blocked> -> tensor<128x16xi32, #mma1>
    tt.return
  }

  //  CHECK-LABEL: slice_blocked_to_wmma1
  tt.func @slice_blocked_to_wmma1(%arg0: tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>) {
    // CHECK-COUNT-16: llvm.extractvalue {{.*}} : !llvm.struct<(i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<4xi32>
    %0 = ttg.convert_layout %arg0 {allocation.offset = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<16xi32, #ttg.slice<{dim = 0, parent = #mma1}>>
    tt.return
  }

  //  CHECK-LABEL: wmma1_to_blocked
  tt.func @wmma1_to_blocked(%arg0: tensor<128x16xi32, #mma1>) {
    // CHECK-COUNT-32: llvm.extractvalue {{.*}} : !llvm.struct<(i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)>
    // CHECK-COUNT-32: llvm.insertelement {{.*}} : vector<1xi32>
    %0 = ttg.convert_layout %arg0 {allocation.offset = 0 : i32} : tensor<128x16xi32, #mma1> -> tensor<128x16xi32, #blocked>
    tt.return
  }

  //  CHECK-LABEL: slice_wmma1_to_blocked
  tt.func @slice_wmma1_to_blocked(%arg0: tensor<16xi32, #ttg.slice<{dim = 0, parent = #mma1}>>, %arg1: !tt.ptr<i32>) {
    // CHECK-COUNT-1: llvm.extractvalue {{.*}} : !llvm.struct<(i32)>
    // CHECK-COUNT-1: llvm.insertelement {{.*}} : vector<1xi32>
    %0 = ttg.convert_layout %arg0 {allocation.offset = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #mma1}>> -> tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<1xi32>
    %ptr0 = tt.splat %arg1 : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>, #ttg.slice<{dim = 0, parent = #blocked}>>
    tt.store %ptr0, %0 : tensor<16x!tt.ptr<i32>, #ttg.slice<{dim = 0, parent = #blocked}>>
    tt.return
  }

  //  CHECK-LABEL: blocked_to_wmma2
  tt.func @blocked_to_wmma2(%arg0: tensor<128x16xi32, #blocked>) {
    // CHECK-COUNT-16: llvm.extractvalue {{.*}} : !llvm.struct<(i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<1xi32>
    %0 = ttg.convert_layout %arg0 {allocation.offset = 0 : i32} : tensor<128x16xi32, #blocked> -> tensor<128x16xi32, #mma2>
    tt.return
  }

  //  CHECK-LABEL: slice_blocked_to_wmma2
  tt.func @slice_blocked_to_wmma2(%arg0: tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>) {
    // CHECK-COUNT-16: llvm.extractvalue {{.*}} : !llvm.struct<(i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<4xi32>
    %0 = ttg.convert_layout %arg0 {allocation.offset = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<16xi32, #ttg.slice<{dim = 0, parent = #mma2}>>
    tt.return
  }

  //  CHECK-LABEL: wmma2_to_blocked
  tt.func @wmma2_to_blocked(%arg0: tensor<128x16xi32, #mma2>) {
    // CHECK-COUNT-32: llvm.extractvalue {{.*}} : !llvm.struct<(i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<1xi32>
    %0 = ttg.convert_layout %arg0 {allocation.offset = 0 : i32} : tensor<128x16xi32, #mma2> -> tensor<128x16xi32, #blocked>
    tt.return
  }

  //  CHECK-LABEL: slice_wmma2_to_blocked
  tt.func @slice_wmma2_to_blocked(%arg0: tensor<16xi32, #ttg.slice<{dim = 0, parent = #mma2}>>, %arg1: !tt.ptr<i32>) {
    // CHECK-COUNT-1: llvm.extractvalue {{.*}} : !llvm.struct<(i32)>
    // CHECK-COUNT-1: llvm.insertelement {{.*}} : vector<1xi32>
    %0 = ttg.convert_layout %arg0 {allocation.offset = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #mma2}>> -> tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    // CHECK-COUNT-16: llvm.insertelement {{.*}} : vector<1xi32>
    %ptr0 = tt.splat %arg1 : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>, #ttg.slice<{dim = 0, parent = #blocked}>>
    tt.store %ptr0, %0 : tensor<16x!tt.ptr<i32>, #ttg.slice<{dim = 0, parent = #blocked}>>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [2, 1, 0]}>
#mma1 = #ttg.amd_wmma<{version = 1, rank = 3, ctaLayout = {warp = [[0, 0, 1], [0, 0, 2], [1, 0, 0]]}}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: wmma_dot_operand3d
  tt.func @wmma_dot_operand3d(%arg0: !ttg.memdesc<4x16x32xf16, #shared, #smem>, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // CHECK-COUNT-8: llvm.load %{{.*}} : !llvm.ptr<3> -> vector<8xf16>
    %0 = ttg.local_load %arg0 : !ttg.memdesc<4x16x32xf16, #shared, #smem> -> tensor<4x16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 16}>>
    // CHECK-COUNT-32: llvm.load %{{.*}} : !llvm.ptr<3> -> vector<1xf16>
    %1 = ttg.local_load %arg0 : !ttg.memdesc<4x16x32xf16, #shared, #smem> -> tensor<4x16x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 16}>>

    %ptr0 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<4x16x32x!tt.ptr<f16>, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 16}>>
    %ptr1 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<4x16x32x!tt.ptr<f16>, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 16}>>
    tt.store %ptr0, %0 : tensor<4x16x32x!tt.ptr<f16>, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 16}>>
    tt.store %ptr1, %1 : tensor<4x16x32x!tt.ptr<f16>, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 16}>>
    tt.return
  }

  // CHECK-LABEL: wmma_dot3d
  tt.func @wmma_dot3d(%arg0: tensor<2x16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 16}>>, %arg1: tensor<2x32x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 16}>>, %arg2: tensor<2x16x16xf16, #mma1>, %arg3: !tt.ptr<f16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // CHECK-COUNT-8: llvm.extractvalue %arg2
    // CHECK-COUNT-8: llvm.insertelement
    // CHECK-COUNT-16: llvm.extractvalue %arg0
    // CHECK-COUNT-16: llvm.insertelement
    // CHECK-COUNT-16: llvm.extractvalue %arg1
    // CHECK-COUNT-16: llvm.insertelement
    // CHECK: wmma.f16.16x16x16.f16{{.*}} : (vector<16xf16>, vector<16xf16>, vector<16xf16>, i1) -> vector<16xf16>
    // CHECK-COUNT-16: llvm.extractvalue %arg0
    // CHECK-COUNT-16: llvm.insertelement
    // CHECK-COUNT-16: llvm.extractvalue %arg1
    // CHECK-COUNT-16: llvm.insertelement
    // CHECK: wmma.f16.16x16x16.f16{{.*}} : (vector<16xf16>, vector<16xf16>, vector<16xf16>, i1) -> vector<16xf16>
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<2x16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 16}>> * tensor<2x32x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma1, kWidth = 16}>> -> tensor<2x16x16xf16, #mma1>
    // CHECK-COUNT-8: llvm.extractelement
    // CHECK-COUNT-8: llvm.insertelement

    %ptr0 = tt.splat %arg3 : !tt.ptr<f16> -> tensor<2x16x16x!tt.ptr<f16>, #mma1>
    tt.store %ptr0, %0 : tensor<2x16x16x!tt.ptr<f16>, #mma1>
    tt.return
  }
}

// -----

#mma3 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 32]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-LABEL: wmma3_dot_bf16
  tt.func @wmma3_dot_bf16(%arg0: tensor<16x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma3, kWidth = 8}>>, %arg1: tensor<32x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma3, kWidth = 8}>>, %arg2: tensor<16x16xf32, #mma3>, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // GFX1250-COUNT-8: llvm.extractvalue %{{.*}} : !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32)>
    // GFX1250-COUNT-8: llvm.insertelement {{.*}} : vector<8xf32>
    // GFX1250-COUNT-16: llvm.insertelement {{.*}} : vector<16xbf16>
    // GFX1250-COUNT-16: llvm.insertelement {{.*}} : vector<16xbf16>
    // GFX1250: wmma.f32.16x16x32.bf16{{.*}} : (vector<16xbf16>, vector<16xbf16>, i16, vector<8xf32>, i1, i1) -> vector<8xf32>
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma3, kWidth = 8}>> * tensor<32x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma3, kWidth = 8}>> -> tensor<16x16xf32, #mma3>

    %ptr0 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>, #mma3>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f32>, #mma3>
    tt.return
  }
}

// -----

#mma3_f32 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 4]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // kWidth = 8 spans four wmma instructions, which take 2 registers of each
  // lane: registers 0-1, 2-3, 4-5, then 6-7.
  // GFX1250-LABEL: wmma3_dot_f32_kwidth8
  tt.func @wmma3_dot_f32_kwidth8(%arg0: tensor<16x16xf32, #ttg.dot_op<{opIdx = 0, parent = #mma3_f32, kWidth = 8}>>, %arg1: tensor<16x16xf32, #ttg.dot_op<{opIdx = 1, parent = #mma3_f32, kWidth = 8}>>, %arg2: tensor<16x16xf32, #mma3_f32>) {
    // GFX1250: llvm.extractvalue %arg0[0] :
    // GFX1250: llvm.extractvalue %arg0[1] :
    // GFX1250: llvm.extractvalue %arg1[0] :
    // GFX1250: llvm.extractvalue %arg1[1] :
    // GFX1250: wmma.f32.16x16x4.f32
    // GFX1250: llvm.extractvalue %arg0[2] :
    // GFX1250: llvm.extractvalue %arg0[3] :
    // GFX1250: llvm.extractvalue %arg1[2] :
    // GFX1250: llvm.extractvalue %arg1[3] :
    // GFX1250: wmma.f32.16x16x4.f32
    // GFX1250: llvm.extractvalue %arg0[4] :
    // GFX1250: llvm.extractvalue %arg0[5] :
    // GFX1250: llvm.extractvalue %arg1[4] :
    // GFX1250: llvm.extractvalue %arg1[5] :
    // GFX1250: wmma.f32.16x16x4.f32
    // GFX1250: llvm.extractvalue %arg0[6] :
    // GFX1250: llvm.extractvalue %arg0[7] :
    // GFX1250: llvm.extractvalue %arg1[6] :
    // GFX1250: llvm.extractvalue %arg1[7] :
    // GFX1250: wmma.f32.16x16x4.f32
    // GFX1250-NOT: wmma.f32.16x16x4.f32
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x16xf32, #ttg.dot_op<{opIdx = 0, parent = #mma3_f32, kWidth = 8}>> * tensor<16x16xf32, #ttg.dot_op<{opIdx = 1, parent = #mma3_f32, kWidth = 8}>> -> tensor<16x16xf32, #mma3_f32>
    tt.return
  }
}

// -----

#mma3_transposed = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, isTranspose = true, instrShape = [16, 16, 32]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-LABEL: wmma3_transposed_dot_bf16
  tt.func @wmma3_transposed_dot_bf16(%arg0: tensor<16x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma3_transposed, kWidth = 8}>>, %arg1: tensor<32x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma3_transposed, kWidth = 8}>>, %arg2: tensor<16x16xf32, #mma3_transposed>, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // GFX1250-COUNT-8: llvm.extractvalue %{{.*}} : !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32)>
    // GFX1250-COUNT-8: llvm.insertelement {{.*}} : vector<8xf32>
    // GFX1250-COUNT-16: llvm.insertelement {{.*}} : vector<16xbf16>
    // GFX1250-COUNT-16: llvm.insertelement {{.*}} : vector<16xbf16>
    // GFX1250: wmma.f32.16x16x32.bf16{{.*}} : (vector<16xbf16>, vector<16xbf16>, i16, vector<8xf32>, i1, i1) -> vector<8xf32>
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma3_transposed, kWidth = 8}>> * tensor<32x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma3_transposed, kWidth = 8}>> -> tensor<16x16xf32, #mma3_transposed>

    %ptr0 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>, #mma3_transposed>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f32>, #mma3_transposed>
    tt.return
  }
}

// -----

#mma3_f8 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 64]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-LABEL: wmma3_dot_fp8
  tt.func @wmma3_dot_fp8(%arg0: tensor<16x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8, kWidth = 8}>>, %arg1: tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8, kWidth = 8}>>, %arg2: tensor<16x16xf32, #mma3_f8>, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // GFX1250-COUNT-8: llvm.extractvalue %{{.*}} : !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32)>
    // GFX1250-COUNT-8: llvm.insertelement {{.*}} : vector<8xf32>
    // GFX1250-COUNT-16: llvm.insertelement {{.*}} : vector<32xi8>
    // GFX1250-COUNT-16: llvm.insertelement {{.*}} : vector<32xi8>
    // GFX1250: llvm.bitcast %{{.*}} : vector<32xi8> to vector<8xi32>
    // GFX1250-COUNT-16: llvm.insertelement {{.*}} : vector<32xi8>
    // GFX1250-COUNT-16: llvm.insertelement {{.*}} : vector<32xi8>
    // GFX1250: llvm.bitcast %{{.*}} : vector<32xi8> to vector<8xi32>
    // GFX1250: wmma.f32.16x16x64.fp8.fp8{{.*}} : (vector<8xi32>, vector<8xi32>, i16, vector<8xf32>, i1, i1) -> vector<8xf32>
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8, kWidth = 8}>> * tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8, kWidth = 8}>> -> tensor<16x16xf32, #mma3_f8>
    // GFX1250-COUNT-8: llvm.insertelement {{.*}} : vector<1xf32>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>, #mma3_f8>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f32>, #mma3_f8>
    tt.return
  }
}

// -----

#mma3_f8 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 64]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-LABEL: wmma3_dot_fp8_bf8
  tt.func @wmma3_dot_fp8_bf8(%arg0: tensor<16x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8, kWidth = 8}>>, %arg1: tensor<64x16xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8, kWidth = 8}>>, %arg2: tensor<16x16xf32, #mma3_f8>, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // GFX1250-COUNT-8: llvm.extractvalue %{{.*}} : !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32)>
    // GFX1250-COUNT-8: llvm.insertelement {{.*}} : vector<8xf32>
    // GFX1250-COUNT-16: llvm.insertelement {{.*}} : vector<32xi8>
    // GFX1250-COUNT-16: llvm.insertelement {{.*}} : vector<32xi8>
    // GFX1250: llvm.bitcast %{{.*}} : vector<32xi8> to vector<8xi32>
    // GFX1250-COUNT-16: llvm.insertelement {{.*}} : vector<32xi8>
    // GFX1250-COUNT-16: llvm.insertelement {{.*}} : vector<32xi8>
    // GFX1250: llvm.bitcast %{{.*}} : vector<32xi8> to vector<8xi32>
    // GFX1250: wmma.f32.16x16x64.fp8.bf8{{.*}} : (vector<8xi32>, vector<8xi32>, i16, vector<8xf32>, i1, i1) -> vector<8xf32>
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8, kWidth = 8}>> * tensor<64x16xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8, kWidth = 8}>> -> tensor<16x16xf32, #mma3_f8>
    // GFX1250-COUNT-8: llvm.insertelement {{.*}} : vector<1xf32>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>, #mma3_f8>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f32>, #mma3_f8>
    tt.return
  }
}

// -----

#mma3_f8 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 64]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-LABEL: wmma3_dot_bf8_fp8
  tt.func @wmma3_dot_bf8_fp8(%arg0: tensor<16x64xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8, kWidth = 8}>>, %arg1: tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8, kWidth = 8}>>, %arg2: tensor<16x16xf32, #mma3_f8>, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // GFX1250-COUNT-8: llvm.extractvalue %{{.*}} : !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32)>
    // GFX1250-COUNT-8: llvm.insertelement {{.*}} : vector<8xf32>
    // GFX1250-COUNT-16: llvm.insertelement {{.*}} : vector<32xi8>
    // GFX1250-COUNT-16: llvm.insertelement {{.*}} : vector<32xi8>
    // GFX1250: llvm.bitcast %{{.*}} : vector<32xi8> to vector<8xi32>
    // GFX1250-COUNT-16: llvm.insertelement {{.*}} : vector<32xi8>
    // GFX1250-COUNT-16: llvm.insertelement {{.*}} : vector<32xi8>
    // GFX1250: llvm.bitcast %{{.*}} : vector<32xi8> to vector<8xi32>
    // GFX1250: wmma.f32.16x16x64.bf8.fp8{{.*}} : (vector<8xi32>, vector<8xi32>, i16, vector<8xf32>, i1, i1) -> vector<8xf32>
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x64xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8, kWidth = 8}>> * tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8, kWidth = 8}>> -> tensor<16x16xf32, #mma3_f8>
    // GFX1250-COUNT-8: llvm.insertelement {{.*}} : vector<1xf32>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>, #mma3_f8>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f32>, #mma3_f8>
    tt.return
  }
}

// -----

#mma3_f8 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 64]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-LABEL: wmma3_dot_bf8
  tt.func @wmma3_dot_bf8(%arg0: tensor<16x64xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8, kWidth = 8}>>, %arg1: tensor<64x16xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8, kWidth = 8}>>, %arg2: tensor<16x16xf32, #mma3_f8>, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // GFX1250-COUNT-8: llvm.extractvalue %{{.*}} : !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32)>
    // GFX1250-COUNT-8: llvm.insertelement {{.*}} : vector<8xf32>
    // GFX1250-COUNT-16: llvm.insertelement {{.*}} : vector<32xi8>
    // GFX1250-COUNT-16: llvm.insertelement {{.*}} : vector<32xi8>
    // GFX1250: llvm.bitcast %{{.*}} : vector<32xi8> to vector<8xi32>
    // GFX1250-COUNT-16: llvm.insertelement {{.*}} : vector<32xi8>
    // GFX1250-COUNT-16: llvm.insertelement {{.*}} : vector<32xi8>
    // GFX1250: llvm.bitcast %{{.*}} : vector<32xi8> to vector<8xi32>
    // GFX1250: wmma.f32.16x16x64.bf8.bf8{{.*}} : (vector<8xi32>, vector<8xi32>, i16, vector<8xf32>, i1, i1) -> vector<8xf32>
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x64xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8, kWidth = 8}>> * tensor<64x16xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8, kWidth = 8}>> -> tensor<16x16xf32, #mma3_f8>
    // GFX1250-COUNT-8: llvm.insertelement {{.*}} : vector<1xf32>

    %ptr0 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>, #mma3_f8>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f32>, #mma3_f8>
    tt.return
  }
}

// -----

#mma3_f8 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 64]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-LABEL: wmma3_dot_iu8
  tt.func @wmma3_dot_iu8(%arg0: tensor<16x64xi8, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8, kWidth = 8}>>, %arg1: tensor<64x16xi8, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8, kWidth = 8}>>, %arg2: tensor<16x16xi32, #mma3_f8>, %arg3: !tt.ptr<i32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // GFX1250: wmma.i32.16x16x64.iu8
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x64xi8, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8, kWidth = 8}>> * tensor<64x16xi8, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8, kWidth = 8}>> -> tensor<16x16xi32, #mma3_f8>
    %ptr0 = tt.splat %arg3 : !tt.ptr<i32> -> tensor<16x16x!tt.ptr<i32>, #mma3_f8>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<i32>, #mma3_f8>
    tt.return
  }
}

// -----

#mma3_f8_k128 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 128]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-NATIVE-LABEL: wmma3_dot_fp8_k128
  tt.func @wmma3_dot_fp8_k128(%arg0: tensor<16x128xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8_k128, kWidth = 16}>>, %arg1: tensor<128x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8_k128, kWidth = 16}>>, %arg2: tensor<16x16xf32, #mma3_f8_k128>, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // GFX1250-NATIVE: wmma.f32.16x16x128.fp8.fp8
    // expected-error @+2 {{wmma layout chosen invokes intrinsic llvm.amdgcn.wmma.f32.16x16x128.fp8.fp8, which is not supported on this architecture}}
    // expected-error @+1 {{failed to legalize operation}}
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x128xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8_k128, kWidth = 16}>> * tensor<128x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8_k128, kWidth = 16}>> -> tensor<16x16xf32, #mma3_f8_k128>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>, #mma3_f8_k128>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f32>, #mma3_f8_k128>
    tt.return
  }
}

// -----

#mma3_f8_k128 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 128]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-NATIVE-LABEL: wmma3_dot_fp8_bf8_k128
  tt.func @wmma3_dot_fp8_bf8_k128(%arg0: tensor<16x128xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8_k128, kWidth = 16}>>, %arg1: tensor<128x16xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8_k128, kWidth = 16}>>, %arg2: tensor<16x16xf32, #mma3_f8_k128>, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // GFX1250-NATIVE: wmma.f32.16x16x128.fp8.bf8
    // expected-error @+2 {{wmma layout chosen invokes intrinsic llvm.amdgcn.wmma.f32.16x16x128.fp8.bf8, which is not supported on this architecture}}
    // expected-error @+1 {{failed to legalize operation}}
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x128xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8_k128, kWidth = 16}>> * tensor<128x16xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8_k128, kWidth = 16}>> -> tensor<16x16xf32, #mma3_f8_k128>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>, #mma3_f8_k128>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f32>, #mma3_f8_k128>
    tt.return
  }
}

// -----

#mma3_f8_k128 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 128]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-NATIVE-LABEL: wmma3_dot_bf8_fp8_k128
  tt.func @wmma3_dot_bf8_fp8_k128(%arg0: tensor<16x128xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8_k128, kWidth = 16}>>, %arg1: tensor<128x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8_k128, kWidth = 16}>>, %arg2: tensor<16x16xf32, #mma3_f8_k128>, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // GFX1250-NATIVE: wmma.f32.16x16x128.bf8.fp8
    // expected-error @+2 {{wmma layout chosen invokes intrinsic llvm.amdgcn.wmma.f32.16x16x128.bf8.fp8, which is not supported on this architecture}}
    // expected-error @+1 {{failed to legalize operation}}
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x128xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8_k128, kWidth = 16}>> * tensor<128x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8_k128, kWidth = 16}>> -> tensor<16x16xf32, #mma3_f8_k128>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>, #mma3_f8_k128>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f32>, #mma3_f8_k128>
    tt.return
  }
}

// -----

#mma3_f8_k128 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 128]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-NATIVE-LABEL: wmma3_dot_bf8_k128
  tt.func @wmma3_dot_bf8_k128(%arg0: tensor<16x128xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8_k128, kWidth = 16}>>, %arg1: tensor<128x16xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8_k128, kWidth = 16}>>, %arg2: tensor<16x16xf32, #mma3_f8_k128>, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // GFX1250-NATIVE: wmma.f32.16x16x128.bf8.bf8
    // expected-error @+2 {{wmma layout chosen invokes intrinsic llvm.amdgcn.wmma.f32.16x16x128.bf8.bf8, which is not supported on this architecture}}
    // expected-error @+1 {{failed to legalize operation}}
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x128xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8_k128, kWidth = 16}>> * tensor<128x16xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8_k128, kWidth = 16}>> -> tensor<16x16xf32, #mma3_f8_k128>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>, #mma3_f8_k128>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f32>, #mma3_f8_k128>
    tt.return
  }
}

// -----

#mma3 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 32]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-LABEL: wmma3_dot_f16_acc_f16
  tt.func @wmma3_dot_f16_acc_f16(%arg0: tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma3, kWidth = 8}>>, %arg1: tensor<32x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma3, kWidth = 8}>>, %arg2: tensor<16x16xf16, #mma3>, %arg3: !tt.ptr<f16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // GFX1250-COUNT-8: llvm.insertelement {{.*}} : vector<8xf16>
    // GFX1250: wmma.f16.16x16x32.f16{{.*}} : (vector<16xf16>, vector<16xf16>, i16, vector<8xf16>, i1, i1) -> vector<8xf16>
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma3, kWidth = 8}>> * tensor<32x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma3, kWidth = 8}>> -> tensor<16x16xf16, #mma3>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>, #mma3>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f16>, #mma3>
    tt.return
  }
}

// -----

#mma3_f8 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 64]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-LABEL: wmma3_dot_fp8_acc_f16
  tt.func @wmma3_dot_fp8_acc_f16(%arg0: tensor<16x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8, kWidth = 8}>>, %arg1: tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8, kWidth = 8}>>, %arg2: tensor<16x16xf16, #mma3_f8>, %arg3: !tt.ptr<f16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // GFX1250-COUNT-8: llvm.insertelement {{.*}} : vector<8xf16>
    // GFX1250: wmma.f16.16x16x64.fp8.fp8{{.*}} : (vector<8xi32>, vector<8xi32>, i16, vector<8xf16>, i1, i1) -> vector<8xf16>
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8, kWidth = 8}>> * tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8, kWidth = 8}>> -> tensor<16x16xf16, #mma3_f8>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>, #mma3_f8>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f16>, #mma3_f8>
    tt.return
  }
}

// -----

#mma3_f8 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 64]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-LABEL: wmma3_dot_fp8_bf8_acc_f16
  tt.func @wmma3_dot_fp8_bf8_acc_f16(%arg0: tensor<16x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8, kWidth = 8}>>, %arg1: tensor<64x16xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8, kWidth = 8}>>, %arg2: tensor<16x16xf16, #mma3_f8>, %arg3: !tt.ptr<f16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // GFX1250-COUNT-8: llvm.insertelement {{.*}} : vector<8xf16>
    // GFX1250: wmma.f16.16x16x64.fp8.bf8{{.*}} : (vector<8xi32>, vector<8xi32>, i16, vector<8xf16>, i1, i1) -> vector<8xf16>
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x64xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8, kWidth = 8}>> * tensor<64x16xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8, kWidth = 8}>> -> tensor<16x16xf16, #mma3_f8>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>, #mma3_f8>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f16>, #mma3_f8>
    tt.return
  }
}

// -----

#mma3_f8 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 64]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-LABEL: wmma3_dot_bf8_fp8_acc_f16
  tt.func @wmma3_dot_bf8_fp8_acc_f16(%arg0: tensor<16x64xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8, kWidth = 8}>>, %arg1: tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8, kWidth = 8}>>, %arg2: tensor<16x16xf16, #mma3_f8>, %arg3: !tt.ptr<f16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // GFX1250-COUNT-8: llvm.insertelement {{.*}} : vector<8xf16>
    // GFX1250: wmma.f16.16x16x64.bf8.fp8{{.*}} : (vector<8xi32>, vector<8xi32>, i16, vector<8xf16>, i1, i1) -> vector<8xf16>
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x64xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8, kWidth = 8}>> * tensor<64x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8, kWidth = 8}>> -> tensor<16x16xf16, #mma3_f8>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>, #mma3_f8>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f16>, #mma3_f8>
    tt.return
  }
}

// -----

#mma3_f8 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 64]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-LABEL: wmma3_dot_bf8_acc_f16
  tt.func @wmma3_dot_bf8_acc_f16(%arg0: tensor<16x64xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8, kWidth = 8}>>, %arg1: tensor<64x16xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8, kWidth = 8}>>, %arg2: tensor<16x16xf16, #mma3_f8>, %arg3: !tt.ptr<f16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // GFX1250-COUNT-8: llvm.insertelement {{.*}} : vector<8xf16>
    // GFX1250: wmma.f16.16x16x64.bf8.bf8{{.*}} : (vector<8xi32>, vector<8xi32>, i16, vector<8xf16>, i1, i1) -> vector<8xf16>
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x64xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8, kWidth = 8}>> * tensor<64x16xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8, kWidth = 8}>> -> tensor<16x16xf16, #mma3_f8>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>, #mma3_f8>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f16>, #mma3_f8>
    tt.return
  }
}

// -----

#mma3_f8_k128 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 128]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-NATIVE-LABEL: wmma3_dot_fp8_k128_acc_f16
  tt.func @wmma3_dot_fp8_k128_acc_f16(%arg0: tensor<16x128xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8_k128, kWidth = 16}>>, %arg1: tensor<128x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8_k128, kWidth = 16}>>, %arg2: tensor<16x16xf16, #mma3_f8_k128>, %arg3: !tt.ptr<f16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // GFX1250-NATIVE: wmma.f16.16x16x128.fp8.fp8{{.*}} : (vector<16xi32>, vector<16xi32>, i16, vector<8xf16>, i1, i1) -> vector<8xf16>
    // expected-error @+2 {{wmma layout chosen invokes intrinsic llvm.amdgcn.wmma.f16.16x16x128.fp8.fp8, which is not supported on this architecture}}
    // expected-error @+1 {{failed to legalize operation}}
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x128xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8_k128, kWidth = 16}>> * tensor<128x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8_k128, kWidth = 16}>> -> tensor<16x16xf16, #mma3_f8_k128>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>, #mma3_f8_k128>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f16>, #mma3_f8_k128>
    tt.return
  }
}

// -----

#mma3_f8_k128 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 128]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-NATIVE-LABEL: wmma3_dot_fp8_bf8_k128_acc_f16
  tt.func @wmma3_dot_fp8_bf8_k128_acc_f16(%arg0: tensor<16x128xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8_k128, kWidth = 16}>>, %arg1: tensor<128x16xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8_k128, kWidth = 16}>>, %arg2: tensor<16x16xf16, #mma3_f8_k128>, %arg3: !tt.ptr<f16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // GFX1250-NATIVE: wmma.f16.16x16x128.fp8.bf8
    // expected-error @+2 {{wmma layout chosen invokes intrinsic llvm.amdgcn.wmma.f16.16x16x128.fp8.bf8, which is not supported on this architecture}}
    // expected-error @+1 {{failed to legalize operation}}
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x128xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8_k128, kWidth = 16}>> * tensor<128x16xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8_k128, kWidth = 16}>> -> tensor<16x16xf16, #mma3_f8_k128>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>, #mma3_f8_k128>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f16>, #mma3_f8_k128>
    tt.return
  }
}

// -----

#mma3_f8_k128 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 128]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-NATIVE-LABEL: wmma3_dot_bf8_fp8_k128_acc_f16
  tt.func @wmma3_dot_bf8_fp8_k128_acc_f16(%arg0: tensor<16x128xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8_k128, kWidth = 16}>>, %arg1: tensor<128x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8_k128, kWidth = 16}>>, %arg2: tensor<16x16xf16, #mma3_f8_k128>, %arg3: !tt.ptr<f16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // GFX1250-NATIVE: wmma.f16.16x16x128.bf8.fp8
    // expected-error @+2 {{wmma layout chosen invokes intrinsic llvm.amdgcn.wmma.f16.16x16x128.bf8.fp8, which is not supported on this architecture}}
    // expected-error @+1 {{failed to legalize operation}}
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x128xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8_k128, kWidth = 16}>> * tensor<128x16xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8_k128, kWidth = 16}>> -> tensor<16x16xf16, #mma3_f8_k128>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>, #mma3_f8_k128>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f16>, #mma3_f8_k128>
    tt.return
  }
}

// -----

#mma3_f8_k128 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 128]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-NATIVE-LABEL: wmma3_dot_bf8_k128_acc_f16
  tt.func @wmma3_dot_bf8_k128_acc_f16(%arg0: tensor<16x128xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8_k128, kWidth = 16}>>, %arg1: tensor<128x16xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8_k128, kWidth = 16}>>, %arg2: tensor<16x16xf16, #mma3_f8_k128>, %arg3: !tt.ptr<f16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // GFX1250-NATIVE: wmma.f16.16x16x128.bf8.bf8
    // expected-error @+2 {{wmma layout chosen invokes intrinsic llvm.amdgcn.wmma.f16.16x16x128.bf8.bf8, which is not supported on this architecture}}
    // expected-error @+1 {{failed to legalize operation}}
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x128xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma3_f8_k128, kWidth = 16}>> * tensor<128x16xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma3_f8_k128, kWidth = 16}>> -> tensor<16x16xf16, #mma3_f8_k128>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>, #mma3_f8_k128>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f16>, #mma3_f8_k128>
    tt.return
  }
}

// -----

#mma_acc = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, CGALayout = [[1, 0], [0, 1]], instrShape = [16, 16, 32]}>
#mma_a = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, CGALayout = [[1, 0], [0, 0]], instrShape = [16, 16, 32]}>
#mma_b = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, CGALayout = [[0, 0], [0, 1]], instrShape = [16, 16, 32]}>
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // Each CTA computes one 32x32 result tile. The CGA dimensions select tiles
  // and must not create additional per-CTA WMMA repetitions.
  // GFX1250-LABEL: wmma3_dot_clustered
  // GFX1250: wmma.f32.16x16x32.f16
  // GFX1250-NOT: wmma.f32.16x16x32.f16
  tt.func @wmma3_dot_clustered(
      %a: tensor<64x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma_a, kWidth = 8}>>,
      %b: tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma_b, kWidth = 8}>>,
      %acc: tensor<64x64xf32, #mma_acc>) {
    %result = tt.dot %a, %b, %acc, inputPrecision = ieee :
      tensor<64x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma_a, kWidth = 8}>> *
      tensor<16x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma_b, kWidth = 8}>> ->
      tensor<64x64xf32, #mma_acc>
    tt.return
  }
}

// -----

#mma3 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 32]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // A negated accumulator, tt.dot(a, b, -c), is folded into the C modifier
  // (C_mod = 1) of the first instruction of the K chain. The second one
  // accumulates onto that result.
  // GFX1250-LABEL: wmma3_dot_bf16_neg_acc
  // GFX1250-DAG: %[[ZERO:[0-9]+]] = llvm.mlir.constant(0 : i16) : i16
  // GFX1250-DAG: %[[NEG:[0-9]+]] = llvm.mlir.constant(1 : i16) : i16
  // GFX1250-NOT: llvm.fneg
  // GFX1250: %[[D0:[0-9]+]] = llvm.call_intrinsic "llvm.amdgcn.wmma.f32.16x16x32.bf16"(%{{[0-9]+}}, %{{[0-9]+}}, %[[NEG]], %{{[0-9]+}}, %{{[0-9]+}}, %{{[0-9]+}})
  // GFX1250-NOT: llvm.fneg
  // GFX1250: llvm.call_intrinsic "llvm.amdgcn.wmma.f32.16x16x32.bf16"(%{{[0-9]+}}, %{{[0-9]+}}, %[[ZERO]], %[[D0]], %{{[0-9]+}}, %{{[0-9]+}})
  tt.func @wmma3_dot_bf16_neg_acc(%arg0: tensor<16x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma3, kWidth = 8}>>, %arg1: tensor<64x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma3, kWidth = 8}>>, %arg2: tensor<16x16xf32, #mma3>, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    %neg = arith.negf %arg2 : tensor<16x16xf32, #mma3>
    %0 = tt.dot %arg0, %arg1, %neg, inputPrecision = ieee : tensor<16x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma3, kWidth = 8}>> * tensor<64x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma3, kWidth = 8}>> -> tensor<16x16xf32, #mma3>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>, #mma3>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f32>, #mma3>
    tt.return
  }
}

// -----

#mma3 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 32]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // The negation has another use, so it is not folded.
  // GFX1250-LABEL: wmma3_dot_bf16_neg_acc_multi_use
  // GFX1250-NOT: llvm.mlir.constant(1 : i16)
  // GFX1250: llvm.fneg
  // GFX1250-NOT: llvm.mlir.constant(1 : i16)
  // GFX1250: llvm.call_intrinsic "llvm.amdgcn.wmma.f32.16x16x32.bf16"
  tt.func @wmma3_dot_bf16_neg_acc_multi_use(%arg0: tensor<16x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma3, kWidth = 8}>>, %arg1: tensor<32x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma3, kWidth = 8}>>, %arg2: tensor<16x16xf32, #mma3>, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}, %arg4: !tt.ptr<f32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    %neg = arith.negf %arg2 : tensor<16x16xf32, #mma3>
    %0 = tt.dot %arg0, %arg1, %neg, inputPrecision = ieee : tensor<16x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma3, kWidth = 8}>> * tensor<32x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma3, kWidth = 8}>> -> tensor<16x16xf32, #mma3>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>, #mma3>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f32>, #mma3>
    %ptr1 = tt.splat %arg4 : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>, #mma3>
    tt.store %ptr1, %neg : tensor<16x16x!tt.ptr<f32>, #mma3>
    tt.return
  }
}
