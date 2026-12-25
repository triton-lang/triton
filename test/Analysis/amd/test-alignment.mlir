// RUN: triton-opt %s -test-print-amd-alignment -split-input-file -verify-diagnostics=only-expected -o /dev/null

// Test: Contiguity is limited by output shape when offset is zero.
// Input has contiguity [256, 64], but output shape is [128, 32], so
// contiguity is capped to [128, 32]. Divisibility remains unchanged at [8, 8].
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [32, 32, 8], isTransposed = true}>

tt.func public @kernel_contiguity_limiting_size(%arg0: tensor<256x64xf16, #mma> {tt.contiguity = dense<[256, 64]> : tensor<2xi32>, tt.divisibility = dense<[8, 8]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>}) {
  // expected-remark @below {{contiguity = [128, 32], divisibility = [8, 8], constancy = [1, 1], constant_value = <none>}}
  %0 = amdg.extract_slice %arg0 [0, 0] : tensor<256x64xf16, #mma> to tensor<128x32xf16, #mma>
  tt.return
}

// -----

// Test: Contiguity is limited by non-zero offset breaking alignment.
// Offset [64, 16] breaks contiguity groups: gcd(64, 256)=64, gcd(16, 64)=16.
// New contiguity is [64, 16]. Divisibility remains [8, 8] since gcd(8, 64)=8 and gcd(8, 16)=8.
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [1, 1], instrShape = [32, 32, 8], isTransposed = true}>

tt.func public @kernel_contiguity_limiting_offset(%arg0: tensor<256x64xf16, #mma> {tt.contiguity = dense<[256, 64]> : tensor<2xi32>, tt.divisibility = dense<[8, 8]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>}) {
  // expected-remark @below {{contiguity = [64, 16], divisibility = [8, 8], constancy = [1, 1], constant_value = <none>}}
  %0 = amdg.extract_slice %arg0 [64, 16] : tensor<256x64xf16, #mma> to tensor<128x32xf16, #mma>
  tt.return
}

// -----

// Test: Divisibility is reduced by offset.
// Offset [128, 32] reduces divisibility: gcd(1024, 128)=128, gcd(1024, 32)=32.
// Contiguity is [32, 32] (limited by output shape).
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [1, 1], instrShape = [32, 32, 8], isTransposed = true}>

tt.func public @kernel_divisibility(%arg0: tensor<256x64xf16, #mma> {tt.contiguity = dense<[256, 64]> : tensor<2xi32>, tt.divisibility = dense<[1024, 1024]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>}) {
  // expected-remark @below {{contiguity = [32, 32], divisibility = [128, 32], constancy = [1, 1], constant_value = <none>}}
  %0 = amdg.extract_slice %arg0 [128, 32] : tensor<256x64xf16, #mma> to tensor<32x32xf16, #mma>
  tt.return
}

// -----

// Test: Constancy is limited by output shape when offset is zero.
// Input has constancy [256, 64], but output shape is [128, 32], so
// constancy is capped to [128, 32]. Divisibility remains unchanged.
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [1, 1], instrShape = [32, 32, 8], isTransposed = true}>

tt.func public @kernel_constancy_limiting_size(%arg0: tensor<256x64xf16, #mma> {tt.contiguity = dense<[1, 1]> : tensor<2xi32>, tt.divisibility = dense<[1024, 1024]> : tensor<2xi32>, tt.constancy = dense<[256, 64]> : tensor<2xi32>}) {
  // expected-remark @below {{contiguity = [1, 1], divisibility = [1024, 1024], constancy = [128, 32], constant_value = <none>}}
  %0 = amdg.extract_slice %arg0 [0, 0] : tensor<256x64xf16, #mma> to tensor<128x32xf16, #mma>
  tt.return
}

// -----

// Test: Constancy is limited by non-zero offset breaking alignment.
// Offset [64, 16] breaks constancy groups: gcd(64, 128)=64, gcd(16, 32)=16.
// New constancy is [64, 16]. Divisibility remains unchanged.
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [1, 1], instrShape = [32, 32, 8], isTransposed = true}>

tt.func public @kernel_constancy_limiting_offset(%arg0: tensor<256x64xf16, #mma> {tt.contiguity = dense<[1, 1]> : tensor<2xi32>, tt.divisibility = dense<[1024, 1024]> : tensor<2xi32>, tt.constancy = dense<[128, 32]> : tensor<2xi32>}) {
  // expected-remark @below {{contiguity = [1, 1], divisibility = [1024, 1024], constancy = [64, 16], constant_value = <none>}}
  %0 = amdg.extract_slice %arg0 [64, 16] : tensor<256x64xf16, #mma> to tensor<128x32xf16, #mma>
  tt.return
}

// -----

// Test: As for tt.load, the result of amdg.buffer_load repeats wherever all of
// its tensor operands repeat: constancy is the gcd of the constancy of the
// offsets, mask, other and a tensor soffset. Contiguity and divisibility are 1.
// Atomic buffer loads and RMWs stay pessimistic: elements with equal addresses
// can still read different values.
#blocked = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>

tt.func public @buffer_load_constancy(%ptr: !tt.ptr<i32>, %s: i32, %n: i32,
    %offsets: tensor<512xi32, #blocked> {tt.contiguity = dense<1> : tensor<1xi32>, tt.divisibility = dense<1> : tensor<1xi32>, tt.constancy = dense<8> : tensor<1xi32>},
    %mask8: tensor<512xi1, #blocked> {tt.contiguity = dense<1> : tensor<1xi32>, tt.divisibility = dense<1> : tensor<1xi32>, tt.constancy = dense<8> : tensor<1xi32>},
    %mask4: tensor<512xi1, #blocked> {tt.contiguity = dense<1> : tensor<1xi32>, tt.divisibility = dense<1> : tensor<1xi32>, tt.constancy = dense<4> : tensor<1xi32>},
    %other2: tensor<512xi32, #blocked> {tt.contiguity = dense<1> : tensor<1xi32>, tt.divisibility = dense<1> : tensor<1xi32>, tt.constancy = dense<2> : tensor<1xi32>},
    %other16: tensor<512xi32, #blocked> {tt.contiguity = dense<1> : tensor<1xi32>, tt.divisibility = dense<1> : tensor<1xi32>, tt.constancy = dense<16> : tensor<1xi32>}) {
  // expected-remark @below {{contiguity = [1], divisibility = [1], constancy = [8], constant_value = <none>}}
  %0 = amdg.buffer_load %ptr[%offsets] : !tt.ptr<i32> -> tensor<512xi32, #blocked>
  // expected-remark @below {{contiguity = [1], divisibility = [1], constancy = [4], constant_value = <none>}}
  %1 = amdg.buffer_load %ptr[%offsets], %mask4, %other16 : !tt.ptr<i32> -> tensor<512xi32, #blocked>
  // expected-remark @below {{contiguity = [1], divisibility = [1], constancy = [2], constant_value = <none>}}
  %2 = amdg.buffer_load %ptr[%offsets], %mask8, %other2 : !tt.ptr<i32> -> tensor<512xi32, #blocked>
  %desc = amdg.make_buffer_desc %ptr, %n : !tt.ptr<i32> -> !amdg.buffer_desc<i32>
  // expected-remark @below {{contiguity = [1], divisibility = [1], constancy = [8], constant_value = <none>}}
  %3 = amdg.buffer_load %desc[%offsets] soffset = %s : i32 : !amdg.buffer_desc<i32> -> tensor<512xi32, #blocked>
  // expected-remark @below {{contiguity = [1], divisibility = [1], constancy = [1], constant_value = <none>}}
  %4 = amdg.buffer_atomic_load acquire, gpu, %desc[%offsets], %mask8 : !amdg.buffer_desc<i32> -> tensor<512xi32, #blocked>
  // expected-remark @below {{contiguity = [1], divisibility = [1], constancy = [1], constant_value = <none>}}
  %5 = amdg.buffer_atomic_rmw add, relaxed, gpu, %other16, %ptr[%offsets], %mask8 : !tt.ptr<i32> -> tensor<512xi32, #blocked>
  tt.return
}

// -----

// Test: A tensor soffset is uniform across the lanes of a wave but can differ
// between the registers of a thread. Here lanes span dim 0 only, so soffset is
// constant along dim 0 and varies along dim 1. Each dimension takes its own gcd.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [64, 1], warpsPerCTA = [1, 1], order = [1, 0]}>

tt.func public @buffer_load_constancy_tensor_soffset(%ptr: !tt.ptr<i32>, %n: i32,
    %offsets: tensor<64x8xi32, #blocked> {tt.contiguity = dense<1> : tensor<2xi32>, tt.divisibility = dense<1> : tensor<2xi32>, tt.constancy = dense<[2, 8]> : tensor<2xi32>},
    %soffset: tensor<64x8xi32, #blocked> {tt.contiguity = dense<1> : tensor<2xi32>, tt.divisibility = dense<1> : tensor<2xi32>, tt.constancy = dense<[64, 1]> : tensor<2xi32>}) {
  %desc = amdg.make_buffer_desc %ptr, %n : !tt.ptr<i32> -> !amdg.buffer_desc<i32>
  // expected-remark @below {{contiguity = [1, 1], divisibility = [1, 1], constancy = [2, 1], constant_value = <none>}}
  %0 = amdg.buffer_load %desc[%offsets] soffset = %soffset : tensor<64x8xi32, #blocked> : !amdg.buffer_desc<i32> -> tensor<64x8xi32, #blocked>
  tt.return
}
