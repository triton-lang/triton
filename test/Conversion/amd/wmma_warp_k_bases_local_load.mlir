// RUN: triton-opt %s --allocate-shared-memory --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1250 --reconcile-unrealized-casts | mlir-translate --mlir-to-llvmir | opt -passes=instcombine -S | FileCheck %s

#inner = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#part = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 1, partitionDim = 0, partitionLayout = #inner}>
#mma_kw = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[1, 0]]}, instrShape = [16, 16, 4], warpKBases = [1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.target" = "hip:gfx1250", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // Partitioned along K (2 partitions of 4 f32): warpKBases = [1] makes each wave
  // select its first partition by (wave_id & 1) and its second by ((wave_id & 1) ^ 1).
  // CHECK-LABEL: define {{.*}} @wmma_warp_k_bases_local_load
  // CHECK: %[[WAVE:.*]] = call i32 @llvm.amdgcn.wave.id()
  // CHECK: %[[WBIT:.*]] = and i32 %[[WAVE]], 1
  // CHECK: %[[BASE0:.*]] = extractelement <2 x ptr addrspace(3)> %{{.*}}, i32 %[[WBIT]]
  // CHECK: %[[WFLIP:.*]] = xor i32 %[[WBIT]], 1
  // CHECK: %[[BASE1:.*]] = extractelement <2 x ptr addrspace(3)> %{{.*}}, i32 %[[WFLIP]]
  // CHECK: %[[PTR0:.*]] = getelementptr {{.*}} ptr addrspace(3) %[[BASE0]],
  // CHECK: load <2 x float>, ptr addrspace(3) %[[PTR0]]
  // CHECK: %[[PTR1:.*]] = getelementptr {{.*}} ptr addrspace(3) %[[BASE1]],
  // CHECK: load <2 x float>, ptr addrspace(3) %[[PTR1]]
  tt.func @wmma_warp_k_bases_local_load(%arg0: !ttg.memdesc<8x16xf32, #part, #smem>) -> tensor<8x16xf32, #ttg.dot_op<{opIdx = 1, parent = #mma_kw, kWidth = 2}>> {
    %0 = ttg.local_load %arg0 : !ttg.memdesc<8x16xf32, #part, #smem> -> tensor<8x16xf32, #ttg.dot_op<{opIdx = 1, parent = #mma_kw, kWidth = 2}>>
    tt.return %0 : tensor<8x16xf32, #ttg.dot_op<{opIdx = 1, parent = #mma_kw, kWidth = 2}>>
  }
}
