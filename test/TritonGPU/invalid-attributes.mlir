// RUN: triton-opt %s -split-input-file -verify-diagnostics

// expected-error@+2 {{ttg.dot_op opIdx parameter can be 0 or 1, got: 2}}
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#dot_op = #ttg.dot_op<{opIdx = 2, parent = #blocked, kWidth = 2}>

// -----

// expected-error@+2 {{ttg.dot_op kWidth parameter is not supported when the parent is a blocked layout}}
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#dot_op = #ttg.dot_op<{opIdx = 1, parent = #blocked, kWidth = 8}>

// -----

// expected-error@+1 {{Volta (versionMajor = 1) is deprecated and no longer supported}}
#mma_volta = #ttg.nvidia_mma<{versionMajor = 1, warpsPerCTA = [1, 1], instrShape = [16, 8]}>
// -----
// expected-error@+1 {{versionMajor must be 2 (Ampere) or 3 (Hopper), got 99}}
#mma_bad_version = #ttg.nvidia_mma<{versionMajor = 99, warpsPerCTA = [1, 1], instrShape = [16, 8]}>

// -----

// expected-error@+2 {{ttg.dot_op kWidth parameter is mandatory for Ampere or Hopper MMA parent}}
#mma = #ttg.nvidia_mma<{versionMajor = 2, warpsPerCTA = [1, 1], instrShape = [16, 8]}>
#dot_op = #ttg.dot_op<{opIdx = 0, parent = #mma}>

// -----

// expected-error@+2 {{ttg.dot_op kWidth parameter is mandatory for Ampere or Hopper MMA parent}}
#mma = #ttg.nvidia_mma<{versionMajor = 3, warpsPerCTA = [1, 1], instrShape = [16, 8]}>
#dot_op = #ttg.dot_op<{opIdx = 0, parent = #mma}>

// -----

// expected-error@+2 {{ttg.dot_op opIdx parameter must be 0 for Hopper MMA parent, since Hopper WGMMA only allows first operand to be in registers}}
#mma = #ttg.nvidia_mma<{versionMajor = 3, warpsPerCTA = [1, 1], instrShape = [16, 8]}>
#dot_op = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>

// -----

// expected-error@+2 {{ttg.dot_op kWidth parameter is mandatory for MFMA parent}}
#mfma = #ttg.amd_mfma<{version = 2, warpsPerCTA = [1, 1, 1], instrShape = [32, 32, 8], isTransposed = false}>
#dot_op = #ttg.dot_op<{opIdx = 1, parent = #mfma}>

// -----

// expected-error@+2 {{ttg.dot_op kWidth parameter must be 8/16 for WMMA v1 (including packed cases for `scaled_dot`)}}
#wmma = #ttg.amd_wmma<{version = 1, ctaLayout = {warp = [[0, 1], [0, 2]]}}>
#dot_op = #ttg.dot_op<{opIdx = 1, parent = #wmma}>

// -----

// expected-error@+2 {{ttg.dot_op kWidth parameter must be 4/8/16 for WMMA v2 (including packed cases for `scaled_dot`)}}
#wmma = #ttg.amd_wmma<{version = 2, ctaLayout = {warp = [[0, 1], [0, 2]]}}>
#dot_op = #ttg.dot_op<{opIdx = 1, parent = #wmma, kWidth = 32}>

// -----

// expected-error@+1 {{invalid WMMA v1 instruction shape}}
#wmma = #ttg.amd_wmma<{version = 1, ctaLayout = {warp = []}, instrShape = [16, 16, 32]}>

// -----

// expected-error@+1 {{invalid WMMA v2 instruction shape}}
#wmma = #ttg.amd_wmma<{version = 2, ctaLayout = {warp = []}, instrShape = [16, 16, 64]}>

// -----

// expected-error@+1 {{invalid WMMA v3 instruction shape}}
#wmma = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = []}, instrShape = [16, 16, 16]}>

// -----

// expected-error@+1 {{version must be 0 or in the [2, 4] range}}
#mfma = #ttg.amd_mfma<{version = 10, warpsPerCTA = [1, 1, 1], instrShape = [32, 32, 8], isTransposed = false}>

// -----

// expected-error@+1 {{version must be 0 or in the [2, 4] range}}
#mfma = #ttg.amd_mfma<{version = 1, warpsPerCTA = [1, 1, 1], instrShape = [32, 32, 8], isTransposed = false}>

// -----

// expected-error@+1 {{invalid (mDim, nDim) combination}}
#mfma = #ttg.amd_mfma<{version = 2, warpsPerCTA = [1, 1, 1], instrShape = [16, 8, 8], isTransposed = false}>

// -----

// expected-error@+1 {{elementBitWidth must be 32 or 64}}
#mfma = #ttg.amd_mfma<{version = 2, warpsPerCTA = [1, 1, 1], instrShape = [16, 16, 16], isTransposed = false, elementBitWidth = 16}>

// -----

// expected-error@+1 {{warpKBases must have one entry per warp basis}}
#wmma = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[1, 0], [2, 0]]}, instrShape = [16, 16, 64], warpKBases = [4]}>

// -----

// expected-error@+1 {{warpKBases is only supported for WMMA v3}}
#wmma = #ttg.amd_wmma<{version = 1, ctaLayout = {warp = [[1, 0], [2, 0]]}, instrShape = [16, 16, 16], warpKBases = [1, 0]}>

// -----

// expected-error@+1 {{warpKBases is only supported for WMMA v3}}
#wmma = #ttg.amd_wmma<{version = 2, ctaLayout = {warp = [[1, 0], [2, 0]]}, instrShape = [16, 16, 16], warpKBases = [1, 0]}>
