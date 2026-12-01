// RUN: triton-opt --split-input-file %s --verify-diagnostics

// expected-error @below {{twoCTAs layout requires the first CGALayout block basis to be [1, 0]}}
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 32, colStride = 1, twoCTAs = true>

// -----

// expected-error @below {{twoCTAs layout requires the first CGALayout block basis to be [1, 0]}}
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 32, colStride = 1, CGALayout = [], twoCTAs = true>

// -----

// expected-error @below {{twoCTAs layout requires the first CGALayout block basis to be [1, 0]}}
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 32, colStride = 1, CGALayout = [[0, 1]], twoCTAs = true>

// -----

// expected-error @below {{two-CTA tensor memory with blockM=64 requires blockN >= 2}}
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 1, colStride = 1, CGALayout = [[1, 0]], twoCTAs = true>

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:120"} {
  tt.func @tcgen05_unsupported_target() {
    // expected-error @below {{'ttng.tmem_alloc' op requires tcgen05 support}}
    %0 = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory>
    tt.return
  }
}

// -----

// A descriptor's logical K must cover complete MMA instructions, even if its
// backing allocation is larger.
#shared_a = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 8}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = true, elementBitWidth = 8}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
!a = !ttg.memdesc<128x16xf8E4M3FN, #shared_a, #ttg.shared_memory, 128x32>
!b = !ttg.memdesc<16x64xf8E4M3FN, #shared_b, #ttg.shared_memory, 32x64>
!c = !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
  tt.func @tcgen5_fp8_k_too_small(%a: !a, %b: !b, %c: !c, %p: i1) {
    // expected-error @below {{K dimension must be at least 32 for 'f8E4M3FN' operands, but got 16}}
    ttng.tc_gen5_mma %a, %b, %c, %p, %p : !a, !b, !c
    tt.return
  }
}

// -----

#b_enc = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = true, elementBitWidth = 8}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
#scales = #ttng.tensor_memory_scales_encoding<>
!a = !ttg.memdesc<128x16xi8, #tmem, #ttng.tensor_memory>
!b = !ttg.memdesc<16x64xi8, #b_enc, #ttg.shared_memory>
!sa = !ttg.memdesc<128x1xi8, #scales, #ttng.tensor_memory>
!sb = !ttg.memdesc<64x1xi8, #scales, #ttng.tensor_memory>
!c = !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
  tt.func @tcgen5_scaled_fp4_k_too_small(%a: !a, %b: !b, %c: !c, %sa: !sa, %sb: !sb, %p: i1) {
    // expected-error @below {{K dimension must be at least 64 for this scaled MMA, but got 32}}
    ttng.tc_gen5_mma_scaled %a, %b, %c, %sa, %sb, %p, %p lhs = e2m1 rhs = e2m1 :
        !a, !b, !c, !sa, !sb
    tt.return
  }
}

// -----

#tmem_scales = #ttng.tensor_memory_scales_encoding<CGALayout = [[1, 0]]>
// expected-error @below {{tensor-memory scale allocations require at least 16 rows per CTA; got 8}}
!small_scales = !ttg.memdesc<16x8xi8, #tmem_scales, #ttng.tensor_memory>

// -----

#a = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
#d = #ttng.tensor_memory_encoding<blockM = 128, blockN = 8, colStride = 1>
#d64 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
#b = #ttg.shared_linear<{offset = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 0], [0, 0], [0, 0], [16, 0], [32, 0], [64, 0]]}, alignment = 16>
#b_k = #ttg.shared_linear<{offset = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 0], [0, 0], [0, 0], [16, 0], [32, 0], [64, 0], [128, 0]]}, alignment = 16>
#b_compact = #ttg.shared_linear<{offset = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0], [64, 0]]}, alignment = 16>
#b_overlap = #ttg.shared_linear<{offset = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0], [64, 0], [0, 0]]}, alignment = 16>
#b_overlap_k = #ttg.shared_linear<{offset = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0], [64, 0], [128, 0], [0, 0]]}, alignment = 16>
#b_full = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = true, elementBitWidth = 8}>
#scale = #ttng.tensor_memory_scales_encoding<>
!a = !ttg.memdesc<128x128xf8E4M3FN, #a, #ttng.tensor_memory>
!b = !ttg.memdesc<128x1xf8E4M3FN, #b, #ttg.shared_memory>
!b_compact = !ttg.memdesc<128x1xf8E4M3FN, #b_compact, #ttg.shared_memory>
!b_overlap = !ttg.memdesc<128x1xf8E4M3FN, #b_overlap, #ttg.shared_memory>
!b_overlap_k_view = !ttg.memdesc<128x1xf8E4M3FN, #b_overlap_k, #ttg.shared_memory, 256x1>
!b_view = !ttg.memdesc<128x1xf8E4M3FN, #b_full, #ttg.shared_memory, 128x8>
!b_k_view = !ttg.memdesc<128x1xf8E4M3FN, #b_k, #ttg.shared_memory, 256x1>
!d = !ttg.memdesc<128x1xf32, #d, #ttng.tensor_memory, mutable>
!d_m_view = !ttg.memdesc<128x1xf32, #d, #ttng.tensor_memory, mutable, 256x1>
!d64 = !ttg.memdesc<128x1xf32, #d64, #ttng.tensor_memory, mutable>
!sa = !ttg.memdesc<128x4xi8, #scale, #ttng.tensor_memory>
!sb = !ttg.memdesc<1x4xi8, #scale, #ttng.tensor_memory, 64x4>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @padded_mma_accepts_overlapping_rhs(%a: !a, %b: !b_overlap, %d: !d, %p: i1) {
    ttng.tc_gen5_mma %a, %b, %d, %p, %p : !a, !b_overlap, !d
    tt.return
  }

  tt.func @padded_mma_rejects_overlapping_rhs_k_subview(%a: !a, %b: !b_overlap_k_view, %d: !d, %p: i1) {
    // expected-error @below {{overlapping MMA core matrices require a complete allocation}}
    ttng.tc_gen5_mma %a, %b, %d, %p, %p : !a, !b_overlap_k_view, !d
    tt.return
  }

  tt.func @padded_mma_accepts_rhs_k_subview(%a: !a, %b: !b_k_view, %d: !d, %p: i1) {
    ttng.tc_gen5_mma %a, %b, %d, %p, %p : !a, !b_k_view, !d
    tt.return
  }

  tt.func @padded_mma_accepts_accumulator_m_subview(%a: !a, %b: !b, %d: !d_m_view, %p: i1) {
    ttng.tc_gen5_mma %a, %b, %d, %p, %p : !a, !b, !d_m_view
    tt.return
  }

  tt.func @padded_mma_rejects_compact_rhs(%a: !a, %b: !b_compact, %d: !d, %p: i1) {
    // expected-error @below {{B shared-memory layout is not compatible with MMA}}
    ttng.tc_gen5_mma %a, %b, %d, %p, %p : !a, !b_compact, !d
    tt.return
  }

  tt.func @padded_mma_accepts_repeated_rhs_core(%a: !a, %b: !b, %d: !d64, %p: i1) {
    ttng.tc_gen5_mma %a, %b, %d, %p, %p : !a, !b, !d64
    tt.return
  }

  tt.func @padded_mma_rejects_rhs_subview(%a: !a, %b: !b_view, %d: !d, %p: i1) {
    // expected-error @below {{cannot expand the N dimension of a shared-memory subview}}
    ttng.tc_gen5_mma %a, %b, %d, %p, %p : !a, !b_view, !d
    tt.return
  }

  tt.func @padded_mma_rejects_scale_subview(%a: !a, %b: !b, %d: !d, %sa: !sa, %sb: !sb, %p: i1) {
    // expected-error @below {{cannot expand the row dimension of a B scale subview}}
    ttng.tc_gen5_mma_scaled %a, %b, %d, %sa, %sb, %p, %p lhs = e4m3 rhs = e4m3 : !a, !b, !d, !sa, !sb
    tt.return
  }
}

// -----

#a = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
#b = #ttg.shared_linear<{offset = [[0, 0], [0, 0], [0, 0], [0, 0], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0], [64, 0]]}, alignment = 16>
#d = #ttng.tensor_memory_encoding<blockM = 128, blockN = 32, colStride = 1>
#scale = #ttng.tensor_memory_scales_encoding<>
!a = !ttg.memdesc<128x64xi8, #a, #ttng.tensor_memory>
!b = !ttg.memdesc<128x1xi8, #b, #ttg.shared_memory>
!d = !ttg.memdesc<128x2xf32, #d, #ttng.tensor_memory, mutable>
!sa = !ttg.memdesc<128x4xi8, #scale, #ttng.tensor_memory>
!sb = !ttg.memdesc<16x4xi8, #scale, #ttng.tensor_memory>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @padded_mma_requires_scale_rows(%a: !a, %b: !b, %d: !d, %sa: !sa, %sb: !sb, %p: i1) {
    // A 16-row scale allocation owns only half the physical rows needed for N=32.
    // expected-error @below {{B scale layout does not reserve the rows required by the MMA instruction}}
    ttng.tc_gen5_mma_scaled %a, %b, %d, %sa, %sb, %p, %p lhs = e2m1 rhs = e2m1 : !a, !b, !d, !sa, !sb
    tt.return
  }
}

// -----

#a = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, CGALayout = [[1, 0]], twoCTAs = true>
#b = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 8, CGALayout = [[0, 0]]}>
#d64 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1, CGALayout = [[1, 0]], twoCTAs = true>
#d128 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, CGALayout = [[1, 0]], twoCTAs = true>
!a = !ttg.memdesc<256x128xf8E4M3FN, #a, #ttng.tensor_memory>
!b32 = !ttg.memdesc<128x32xf8E4M3FN, #b, #ttg.shared_memory>
!b_view = !ttg.memdesc<128x64xf8E4M3FN, #b, #ttg.shared_memory, 128x128>
!d64 = !ttg.memdesc<256x32xf32, #d64, #ttng.tensor_memory, mutable>
!d128 = !ttg.memdesc<256x64xf32, #d128, #ttng.tensor_memory, mutable>
!sa = !ttg.memdesc<256x4xi8, #ttng.tensor_memory_scales_encoding<CGALayout = [[1, 0]]>, #ttng.tensor_memory>
!sb32 = !ttg.memdesc<32x4xi8, #ttng.tensor_memory_scales_encoding<CGALayout = [[0, 0]]>, #ttng.tensor_memory, 32x8>
!sb64 = !ttg.memdesc<64x4xi8, #ttng.tensor_memory_scales_encoding<CGALayout = [[0, 0]]>, #ttng.tensor_memory, 64x8>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @padded_mma_accepts_scale_k_subview(%a: !a, %b: !b32, %d: !d64, %sa: !sa, %sb: !sb32, %p: i1) {
    ttng.tc_gen5_mma_scaled %a, %b, %d, %sa, %sb, %p, %p lhs = e4m3 rhs = e4m3 {two_ctas} : !a, !b32, !d64, !sa, !sb32
    tt.return
  }

  tt.func @padded_two_cta_mma_accepts_rhs_n_subview(%a: !a, %b: !b_view, %d: !d128, %p: i1) {
    ttng.tc_gen5_mma %a, %b, %d, %p, %p {two_ctas} : !a, !b_view, !d128
    tt.return
  }

  tt.func @padded_mma_cannot_use_excluded_k_as_scale_padding(%a: !a, %b: !b_view, %d: !d128, %sa: !sa, %sb: !sb64, %p: i1) {
    // N=128 would read the K=4 basis excluded by the scale subview.
    // expected-error @below {{B scale layout does not reserve the rows required by the MMA instruction}}
    ttng.tc_gen5_mma_scaled %a, %b, %d, %sa, %sb, %p, %p lhs = e4m3 rhs = e4m3 {two_ctas} : !a, !b_view, !d128, !sa, !sb64
    tt.return
  }
}

// -----

#a = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 32}>
#b = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = true, elementBitWidth = 32}>
#buffered = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#d = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
!shared = !ttg.memdesc<128x128xf32, #a, #ttg.shared_memory>
!transposed = !ttg.memdesc<128x128xf32, #b, #ttg.shared_memory>
!buffered = !ttg.memdesc<128x128xf32, #buffered, #ttg.shared_memory>
!buffered_fp8 = !ttg.memdesc<128x128xf8E4M3FN, #buffered, #ttg.shared_memory>
!scales = !ttg.memdesc<128x4xi8, #ttng.tensor_memory_scales_encoding<>, #ttng.tensor_memory>
!d = !ttg.memdesc<128x128xf32, #d, #ttng.tensor_memory, mutable>
!bar = !ttg.memdesc<1xi64, #buffered, #ttg.shared_memory, mutable>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @mma_missing_barrier_predicate(%a: !shared, %b: !transposed, %d: !d, %p: i1, %bar: !bar) {
    // expected-error @below {{expected one predicate per completion barrier}}
    "ttng.tc_gen5_mma"(%a, %b, %d, %p, %p, %bar)
        <{is_async, operandSegmentSizes = array<i32: 1, 1, 1, 0, 1, 1, 1, 0, 0>}>
        : (!shared, !transposed, !d, i1, i1, !bar) -> ()
    tt.return
  }

  tt.func @mma_rejects_transposed_f32_lhs(%a: !transposed, %b: !transposed, %d: !d, %p: i1) {
    // expected-error @below {{transposed float32 shared-memory operands require unsupported 32-byte swizzle atomicity}}
    ttng.tc_gen5_mma %a, %b, %d, %p, %p : !transposed, !transposed, !d
    tt.return
  }

  tt.func @mma_rejects_transposed_f32_rhs(%a: !shared, %b: !shared, %d: !d, %p: i1) {
    // expected-error @below {{transposed float32 shared-memory operands require unsupported 32-byte swizzle atomicity}}
    ttng.tc_gen5_mma %a, %b, %d, %p, %p : !shared, !shared, !d
    tt.return
  }

  tt.func @mma_rejects_1d_buffered_lhs(%a: !buffered, %b: !transposed, %d: !d, %p: i1) {
    // expected-error @below {{expected rank-2 MMA operands}}
    ttng.tc_gen5_mma %a, %b, %d, %p, %p : !buffered, !transposed, !d
    tt.return
  }

  tt.func @scaled_mma_rejects_1d_buffered_operands(%a: !buffered_fp8, %d: !d, %s: !scales, %p: i1) {
    // expected-error @below {{expected rank-2 MMA operands}}
    ttng.tc_gen5_mma_scaled %a, %a, %d, %s, %s, %p, %p lhs = e4m3 rhs = e4m3 : !buffered_fp8, !buffered_fp8, !d, !scales, !scales
    tt.return
  }
}

// -----

#a = #ttng.tensor_memory_encoding<blockM = 128, blockN = 32, colStride = 1, CGALayout = [[1, 0]], twoCTAs = true>
#b = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = true, elementBitWidth = 8, CGALayout = [[0, 1]]}>
#d = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1, CGALayout = [[1, 0]], twoCTAs = true>
#scale = #ttng.tensor_memory_scales_encoding<CGALayout = [[0, 0]]>
!a = !ttg.memdesc<256x32xf8E4M3FN, #a, #ttng.tensor_memory>
!b = !ttg.memdesc<32x128xf8E4M3FN, #b, #ttg.shared_memory>
!d = !ttg.memdesc<256x128xf32, #d, #ttng.tensor_memory, mutable>
!sa = !ttg.memdesc<256x1xi8, #scale, #ttng.tensor_memory>
!sb = !ttg.memdesc<128x1xi8, #scale, #ttng.tensor_memory>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @scaled_two_cta_mma_rejects_n_repetitions(%a: !a, %b: !b, %d: !d, %sa: !sa, %sb: !sb, %p: i1) {
    // expected-error @below {{two-CTA MMA requires a single instruction along N}}
    ttng.tc_gen5_mma_scaled %a, %b, %d, %sa, %sb, %p, %p lhs = e4m3 rhs = e4m3 {two_ctas} : !a, !b, !d, !sa, !sb
    tt.return
  }
}

// -----

#a = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, CGALayout = [[1, 0]], twoCTAs = true>
#b = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 8, CGALayout = [[0, 1]]}>
#d = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1, CGALayout = [[1, 0]], twoCTAs = true>
!a = !ttg.memdesc<256x128xf8E4M3FN, #a, #ttng.tensor_memory>
!b = !ttg.memdesc<128x16xf8E4M3FN, #b, #ttg.shared_memory>
!d = !ttg.memdesc<256x16xf32, #d, #ttng.tensor_memory, mutable>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @mma_requires_matching_rhs_cta_offsets(%a: !a, %b: !b, %d: !d, %p: i1) {
    // The declared N=64 must be checked even though N=16 would match B.
    // expected-error @below {{B CTA layout does not match MMA instruction N = 64}}
    ttng.tc_gen5_mma %a, %b, %d, %p, %p {two_ctas} : !a, !b, !d
    tt.return
  }
}

// -----

#a = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 8, CGALayout = [[1, 0]]}>
#b = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 8, CGALayout = [[0, 1]]}>
#d = #ttng.tensor_memory_encoding<blockM = 64, blockN = 64, colStride = 1, CGALayout = [[1, 0]], twoCTAs = true>
!a = !ttg.memdesc<128x128xf8E4M3FN, #a, #ttg.shared_memory>
!b = !ttg.memdesc<128x16xf8E4M3FN, #b, #ttg.shared_memory>
!d = !ttg.memdesc<128x16xf32, #d, #ttng.tensor_memory, mutable, 128x64>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @mma_requires_matching_accumulator_rows(%a: !a, %b: !b, %d: !d, %p: i1) {
    // expected-error @below {{accumulator layout does not match MMA instruction N = 16}}
    ttng.tc_gen5_mma %a, %b, %d, %p, %p {two_ctas} : !a, !b, !d
    tt.return
  }
}

// -----

#a = #ttng.tensor_memory_encoding<blockM = 64, blockN = 32, colStride = 1>
#b = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#d = #ttng.tensor_memory_encoding<blockM = 64, blockN = 256, colStride = 1>
!a = !ttg.memdesc<64x32xbf16, #a, #ttng.tensor_memory>
!b = !ttg.memdesc<32x512xbf16, #b, #ttg.shared_memory>
!d = !ttg.memdesc<64x512xf32, #d, #ttng.tensor_memory, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @mma_interleaved_n(%a: !a, %b: !b, %d: !d, %p: i1) {
    // expected-error @below {{requires compatible TMEM row layouts for the LHS and accumulator}}
    ttng.tc_gen5_mma %a, %b, %d, %p, %p : !a, !b, !d
    tt.return
  }
}

// -----

#a = #ttng.tensor_memory_encoding<blockM = 64, blockN = 32, colStride = 1>
#b = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#d = #ttng.tensor_memory_encoding<blockM = 64, blockN = 128, colStride = 1>
!a = !ttg.memdesc<64x64xbf16, #a, #ttng.tensor_memory>
!b = !ttg.memdesc<64x128xbf16, #b, #ttg.shared_memory>
!d = !ttg.memdesc<64x128xf32, #d, #ttng.tensor_memory, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @mma_interleaved_k(%a: !a, %b: !b, %d: !d, %p: i1) {
    // expected-error @below {{requires compatible TMEM row layouts for the LHS and accumulator}}
    ttng.tc_gen5_mma %a, %b, %d, %p, %p : !a, !b, !d
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 32, colStride = 1>
#b = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
!a = !ttg.memdesc<64x64xbf16, #tmem, #ttng.tensor_memory>
!b = !ttg.memdesc<64x64xbf16, #b, #ttg.shared_memory>
!d = !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @mma_interleaved_k_and_n(%a: !a, %b: !b, %d: !d, %p: i1) {
    // K and N advance independently even when the row bases are equal.
    // expected-error @below {{requires compatible TMEM row layouts for the LHS and accumulator}}
    ttng.tc_gen5_mma %a, %b, %d, %p, %p : !a, !b, !d
    tt.return
  }
}

// -----

#a = #ttng.tensor_memory_encoding<blockM = 64, blockN = 32, colStride = 1, CGALayout = [[1, 0]], twoCTAs = true>
#b = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 16, CGALayout = [[0, 1]]}>
#d = #ttng.tensor_memory_encoding<blockM = 64, blockN = 64, colStride = 1, CGALayout = [[1, 0]], twoCTAs = true>
!a = !ttg.memdesc<128x16xf16, #a, #ttng.tensor_memory, 128x32>
!b = !ttg.memdesc<16x64xf16, #b, #ttg.shared_memory>
!d = !ttg.memdesc<128x64xf32, #d, #ttng.tensor_memory, mutable>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @mma_two_ctas_sliced_k(%a: !a, %b: !b, %d: !d, %p: i1) {
    // Row 64 selects K=16 in the allocation even though the slice hides it.
    // expected-error @below {{requires compatible TMEM row layouts for the LHS and accumulator}}
    ttng.tc_gen5_mma %a, %b, %d, %p, %p {two_ctas} : !a, !b, !d
    tt.return
  }
}

// -----

#a = #ttng.tensor_memory_encoding<blockM = 128, blockN = 16, colStride = 1, CGALayout = [[1, 0]], twoCTAs = true>
#b = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 16, CGALayout = [[0, 1]]}>
#d = #ttng.tensor_memory_encoding<blockM = 64, blockN = 64, colStride = 1, CGALayout = [[1, 0]], twoCTAs = true>
!a = !ttg.memdesc<256x16xf16, #a, #ttng.tensor_memory>
!b = !ttg.memdesc<16x64xf16, #b, #ttg.shared_memory>
!d = !ttg.memdesc<256x64xf32, #d, #ttng.tensor_memory, mutable>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @mma_two_ctas_mismatched_rows(%a: !a, %b: !b, %d: !d, %p: i1) {
    // Row 64 selects a different M in A and a different N in D.
    // expected-error @below {{requires compatible TMEM row layouts for the LHS and accumulator}}
    ttng.tc_gen5_mma %a, %b, %d, %p, %p {two_ctas} : !a, !b, !d
    tt.return
  }
}

// -----

// expected-error @below {{cache modifier cannot be combined with an L1 eviction priority}}
#invalid_cache_policy = #ttng.cache_policy<cache_modifier = cg, l1 = no_allocate>

// -----

// expected-error @below {{fp4Padded tensor memory layout requires colStride 1 but got 2}}
#bad_fp4_padded_tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 2, fp4Padded = true>

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
// expected-error @below {{tensor-memory element type bit width must be at least 8; got 1}}
!i1_tmem = !ttg.memdesc<128x128xi1, #tmem, #ttng.tensor_memory>

// -----

#shared_a = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 8}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 8}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
#tmem_acc_fp4_padded = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, fp4Padded = true>
#tmem_fp4_dense = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
#tmem_fp4_padded = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1, fp4Padded = true>
#tmem_scales = #ttng.tensor_memory_scales_encoding<>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
  tt.func public @dense_fp4_tmem_lhs_mixed_rhs_invalid(
      %a: !ttg.memdesc<128x64xi8, #tmem_fp4_dense, #ttng.tensor_memory>,
      %b: !ttg.memdesc<128x128xf8E5M2, #shared, #ttg.shared_memory>,
      %c: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
      %scale_a: !ttg.memdesc<128x4xi8, #tmem_scales, #ttng.tensor_memory>,
      %scale_b: !ttg.memdesc<128x4xi8, #tmem_scales, #ttng.tensor_memory>,
      %useAcc: i1,
      %pred: i1) {
    // expected-error @below {{expected e2m1 LHS operand to be fp4_padded when RHS is float8}}
    ttng.tc_gen5_mma_scaled %a, %b, %c, %scale_a, %scale_b, %useAcc, %pred lhs = e2m1 rhs = e5m2 :
       !ttg.memdesc<128x64xi8, #tmem_fp4_dense, #ttng.tensor_memory>,
       !ttg.memdesc<128x128xf8E5M2, #shared, #ttg.shared_memory>,
       !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
       !ttg.memdesc<128x4xi8, #tmem_scales, #ttng.tensor_memory>,
       !ttg.memdesc<128x4xi8, #tmem_scales, #ttng.tensor_memory>
    tt.return
  }

  tt.func public @fp4_padded_tmem_lhs_fp8_storage_invalid(
      %a: !ttg.memdesc<128x64xf8E5M2, #tmem_fp4_padded, #ttng.tensor_memory>,
      %b: !ttg.memdesc<128x128xf8E5M2, #shared, #ttg.shared_memory>,
      %c: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
      %scale_a: !ttg.memdesc<128x4xi8, #tmem_scales, #ttng.tensor_memory>,
      %scale_b: !ttg.memdesc<128x4xi8, #tmem_scales, #ttng.tensor_memory>,
      %useAcc: i1,
      %pred: i1) {
    // expected-error @below {{expected e2m1 LHS operand to have i8 storage}}
    ttng.tc_gen5_mma_scaled %a, %b, %c, %scale_a, %scale_b, %useAcc, %pred lhs = e2m1 rhs = e5m2 :
       !ttg.memdesc<128x64xf8E5M2, #tmem_fp4_padded, #ttng.tensor_memory>,
       !ttg.memdesc<128x128xf8E5M2, #shared, #ttg.shared_memory>,
       !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
       !ttg.memdesc<128x4xi8, #tmem_scales, #ttng.tensor_memory>,
       !ttg.memdesc<128x4xi8, #tmem_scales, #ttng.tensor_memory>
    tt.return
  }

  tt.func public @tcgen5_fp4_padded_accumulator_invalid(
      %a: !ttg.memdesc<128x128xf8E5M2, #shared_a, #ttg.shared_memory>,
      %b: !ttg.memdesc<128x128xf8E5M2, #shared, #ttg.shared_memory>,
      %c: !ttg.memdesc<128x128xf16, #tmem_acc_fp4_padded, #ttng.tensor_memory, mutable>,
      %accUse: i1,
      %pred: i1) {
    // expected-error @below {{accumulator layout must not be fp4_padded}}
    ttng.tc_gen5_mma %a, %b, %c, %accUse, %pred :
       !ttg.memdesc<128x128xf8E5M2, #shared_a, #ttg.shared_memory>,
       !ttg.memdesc<128x128xf8E5M2, #shared, #ttg.shared_memory>,
       !ttg.memdesc<128x128xf16, #tmem_acc_fp4_padded, #ttng.tensor_memory, mutable>
    tt.return
  }

  tt.func public @tcgen5_scaled_fp4_padded_accumulator_invalid(
      %a: !ttg.memdesc<128x64xi8, #tmem_fp4_padded, #ttng.tensor_memory>,
      %b: !ttg.memdesc<128x128xf8E5M2, #shared, #ttg.shared_memory>,
      %c: !ttg.memdesc<128x128xf32, #tmem_acc_fp4_padded, #ttng.tensor_memory, mutable>,
      %scale_a: !ttg.memdesc<128x4xi8, #tmem_scales, #ttng.tensor_memory>,
      %scale_b: !ttg.memdesc<128x4xi8, #tmem_scales, #ttng.tensor_memory>,
      %useAcc: i1,
      %pred: i1) {
    // expected-error @below {{accumulator layout must not be fp4_padded}}
    ttng.tc_gen5_mma_scaled %a, %b, %c, %scale_a, %scale_b, %useAcc, %pred lhs = e2m1 rhs = e5m2 :
       !ttg.memdesc<128x64xi8, #tmem_fp4_padded, #ttng.tensor_memory>,
       !ttg.memdesc<128x128xf8E5M2, #shared, #ttg.shared_memory>,
       !ttg.memdesc<128x128xf32, #tmem_acc_fp4_padded, #ttng.tensor_memory, mutable>,
       !ttg.memdesc<128x4xi8, #tmem_scales, #ttng.tensor_memory>,
       !ttg.memdesc<128x4xi8, #tmem_scales, #ttng.tensor_memory>
    tt.return
  }

  tt.func public @scaled_tmem_lhs_fp16_storage_invalid(
      %a: !ttg.memdesc<128x64xf16, #tmem, #ttng.tensor_memory>,
      %b: !ttg.memdesc<64x128xf16, #shared, #ttg.shared_memory>,
      %c: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
      %scale_a: !ttg.memdesc<128x4xi8, #tmem_scales, #ttng.tensor_memory>,
      %scale_b: !ttg.memdesc<128x4xi8, #tmem_scales, #ttng.tensor_memory>,
      %useAcc: i1,
      %pred: i1) {
    // expected-error @below {{unsupported LHS operand type for scaled MMA}}
    ttng.tc_gen5_mma_scaled %a, %b, %c, %scale_a, %scale_b, %useAcc, %pred lhs = fp16 rhs = fp16 :
       !ttg.memdesc<128x64xf16, #tmem, #ttng.tensor_memory>,
       !ttg.memdesc<64x128xf16, #shared, #ttg.shared_memory>,
       !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
       !ttg.memdesc<128x4xi8, #tmem_scales, #ttng.tensor_memory>,
       !ttg.memdesc<128x4xi8, #tmem_scales, #ttng.tensor_memory>
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65536 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @alloc_tensor_memory() {
    // expected-error @+1 {{uninitialized alloc must have a mutable memdesc type}}
    %0 = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory>
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65536 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tmem_layout_cta_mismatch() {
    // expected-error @+1 {{Layout has 1 CTAs per CGA, but the context requires 2 CTAs per CGA.}}
    %0 = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [2, 1], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
!mem = !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
module attributes {"ttg.num-warps" = 2 : i32, ttg.target = "cuda:100"} {
  tt.func @tmem_load_two_warps(%src: !mem) {
    // expected-error @+1 {{result register layout must have at least 4 warps}}
    %0 = ttng.tmem_load %src : !mem -> tensor<128x128xf32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65536 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @alloc_tensor_memory() {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %true = arith.constant true
    %0 = ttng.tmem_alloc %cst : (tensor<128x128xf32, #blocked>) -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory>
    // expected-error @+1 {{Cannot store into an immutable alloc}}
    ttng.tmem_store %cst, %0, %true : tensor<128x128xf32, #blocked> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory>
    tt.return
  }
}

// -----

#blocked_i32 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared_i32 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @async_shared_store_requires_cluster(%src: tensor<128xi32, #blocked_i32>, %dst: !ttg.memdesc<128xi32, #shared_i32, #smem, mutable>, %bar: !ttg.memdesc<1xi64, #shared_i32, #smem, mutable>) {
    // expected-error @+1 {{requires at least two CTAs in the cluster}}
    ttng.async_shared_store %src, %dst, %bar : tensor<128xi32, #blocked_i32> -> !ttg.memdesc<128xi32, #shared_i32, #smem, mutable>, !ttg.memdesc<1xi64, #shared_i32, #smem, mutable>
    tt.return
  }
}

// -----

#blocked_f16 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0]]}>
#shared_f16 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#barrier_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @async_shared_store_requires_packable_layout(%src: tensor<128xf16, #blocked_f16>, %dst: !ttg.memdesc<128xf16, #shared_f16, #smem, mutable>, %bar: !ttg.memdesc<2xi64, #barrier_shared, #smem, mutable>) {
    // expected-error @+1 {{requires a layout vectorizing stores to at least 32 bits}}
    ttng.async_shared_store %src, %dst, %bar : tensor<128xf16, #blocked_f16> -> !ttg.memdesc<128xf16, #shared_f16, #smem, mutable>, !ttg.memdesc<2xi64, #barrier_shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#scales = #ttg.linear<{register = [[0, 1], [0, 2], [32, 0], [64, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[0, 0], [0, 0]], block = []}>
#tmem = #ttng.tensor_memory_scales_encoding<>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65536 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @alloc_tensor_memory(%arg: !ttg.memdesc<128x4xi8, #shared1, #ttg.shared_memory, mutable>) {
    %cst = arith.constant dense<0> : tensor<128x4xi8, #scales>
    %0 = ttng.tmem_alloc %cst : (tensor<128x4xi8, #scales>) -> !ttg.memdesc<128x4xi8, #tmem, #ttng.tensor_memory>
    // expected-error @+1 {{Cannot copy into an immutable alloc}}
    ttng.tmem_copy %arg, %0 : !ttg.memdesc<128x4xi8, #shared1, #ttg.shared_memory, mutable>, !ttg.memdesc<128x4xi8, #tmem, #ttng.tensor_memory>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65536 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @init_barrier_zero_count() {
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    // expected-error @+1 {{count must be greater than or equal to 1}}
    ttng.init_barrier %bar, 0 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
tt.func @async_tma_gather(%desc: !tt.tensordesc<1x128xbf16, #shared>, %x_offsets: tensor<32xi32, #blocked>, %y_offset: i32,
                          %bar: !ttg.memdesc<2xi32, #shared1, #ttg.shared_memory, mutable>,
                          %result: !ttg.memdesc<32x128xbf16, #shared, #ttg.shared_memory, mutable>,
                          %pred: i1) {
  // expected-error @below {{barrier allocation must be a descriptor of Nxi64 type with N <= number of CTAs}}
  ttng.async_tma_gather %desc[%x_offsets, %y_offset] %result, %bar, %pred : !tt.tensordesc<1x128xbf16, #shared>, tensor<32xi32, #blocked>, i32, !ttg.memdesc<2xi32, #shared1, #ttg.shared_memory, mutable>, !ttg.memdesc<32x128xbf16, #shared, #ttg.shared_memory, mutable>, i1
  tt.return
}
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>

module attributes {"ttg.num-warps" = 4 : i32} {
tt.func @async_tma_gather(%desc: !tt.tensordesc<1x128xbf16, #shared>, %x_offsets: tensor<32xi32, #blocked>, %y_offset: i32,
                          %bar: !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>,
                          %result: !ttg.memdesc<32x128xbf16, #shared, #ttg.shared_memory>,
                          %pred: i1) {
  // expected-error @below {{cannot store into immutable memory}}
  ttng.async_tma_gather %desc[%x_offsets, %y_offset] %result, %bar, %pred : !tt.tensordesc<1x128xbf16, #shared>, tensor<32xi32, #blocked>, i32, !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>, !ttg.memdesc<32x128xbf16, #shared, #ttg.shared_memory>, i1
  tt.return
}
}

// -----

#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 256, 32]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 8}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>

module attributes {"ttg.num-warps" = 4 : i32} {
tt.func @wgmma(%a: tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>, %b: !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory>, %c: tensor<128x128xf16, #mma>) {
  // expected-error @below {{in-register LHS operand must have a kWidth of 2 but got 1}}
  %0 = ttng.warp_group_dot %a, %b, %c : tensor<128x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory> -> tensor<128x128xf16, #mma>
  tt.return
}
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @async_tma_copy_global_to_local(%arg0: !tt.tensordesc<1x256x32xf32, #shared>) -> tensor<256x32xf32, #blocked> {
    %true = arith.constant true
    %c32_i32 = arith.constant 32 : i32
    %0 = ttg.local_alloc : () -> !ttg.memdesc<256x32xf32, #shared, #smem, mutable>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // expected-error @below {{TMA descriptor must have NVMMA shared layout}}
    ttng.async_tma_copy_global_to_local %arg0[%c32_i32, %c32_i32, %c32_i32] %0, %1, %true : !tt.tensordesc<1x256x32xf32, #shared>, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<256x32xf32, #shared, #smem, mutable>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 8}>
#shared2 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @async_tma_copy_global_to_local(%arg0: !tt.tensordesc<1x256x32xf32, #shared>) -> tensor<256x32xf32, #blocked> {
    %true = arith.constant true
    %c32_i32 = arith.constant 32 : i32
    %0 = ttg.local_alloc : () -> !ttg.memdesc<256x32xf32, #shared, #smem, mutable>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    // expected-error @below {{TMA descriptor layout must not be transposed}}
    ttng.async_tma_copy_global_to_local %arg0[%c32_i32, %c32_i32, %c32_i32] %0, %1, %true : !tt.tensordesc<1x256x32xf32, #shared>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<256x32xf32, #shared, #smem, mutable>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}>
#nvmma32 = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 8}>
#nvmma64 = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
#shared_mbar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @async_tma_copy_global_to_local(%arg0: !tt.tensordesc<1x256x64xf32, #nvmma32>) {
    %true = arith.constant true
    %c32_i32 = arith.constant 32 : i32
    %0 = ttg.local_alloc : () -> !ttg.memdesc<256x64xf32, #nvmma64, #smem, mutable>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared_mbar, #smem, mutable>
    // expected-error @below {{TMA descriptor layout must match shared layout}}
    ttng.async_tma_copy_global_to_local %arg0[%c32_i32, %c32_i32, %c32_i32] %0, %1, %true : !tt.tensordesc<1x256x64xf32, #nvmma32>, !ttg.memdesc<1xi64, #shared_mbar, #smem, mutable> -> !ttg.memdesc<256x64xf32, #nvmma64, #smem, mutable>
    tt.return
  }
}
// -----

#nvmma = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16, CGALayout = [[1, 0]]}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttng.two-ctas" = false, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @async_tma_copy_global_to_local_requires_1d_barrier_layout(
      %arg0: !tt.tensordesc<64x128xf16, #nvmma>) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %0 = ttg.local_alloc : () -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    // expected-error @below {{TMA barrier cga_layout must be [[1]], got [[0]]}}
    ttng.async_tma_copy_global_to_local %arg0[%c0_i32, %c0_i32] %0, %1, %true : !tt.tensordesc<64x128xf16, #nvmma>, !ttg.memdesc<1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    tt.return
  }
}

// -----

#nvmma = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16, CGALayout = [[1, 0], [0, 1]]}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0], [0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32, "ttng.two-ctas" = true, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @async_tma_copy_global_to_local_requires_two_cta_barrier_layout(
      %arg0: !tt.tensordesc<64x128xf16, #nvmma>) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %0 = ttg.local_alloc : () -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    // expected-error @below {{TMA barrier cga_layout must be [[1], [2]] or [[0], [1]], got [[0], [0]]}}
    ttng.async_tma_copy_global_to_local %arg0[%c0_i32, %c0_i32] %0, %1, %true : !tt.tensordesc<64x128xf16, #nvmma>, !ttg.memdesc<1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}>
#nvmma_128 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared2 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tma_im2col_missing_offsets(%arg0: !ttng.tensordesc_im2col<64x128xf16, #nvmma_128>) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %0 = ttg.local_alloc : () -> !ttg.memdesc<64x128xf16, #nvmma_128, #smem, mutable>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    // expected-error @below {{IM2COL mode requires offsets to be provided}}
    ttng.async_tma_copy_global_to_local %arg0[%c0_i32, %c0_i32, %c0_i32, %c0_i32] %0, %1, %true : !ttng.tensordesc_im2col<64x128xf16, #nvmma_128>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<64x128xf16, #nvmma_128, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}>
#nvmma_128 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared2 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tma_im2col_wrong_offset_count(%arg0: !ttng.tensordesc_im2col<64x128xf16, #nvmma_128>) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %c1_i16 = arith.constant 1 : i16
    %0 = ttg.local_alloc : () -> !ttg.memdesc<64x128xf16, #nvmma_128, #smem, mutable>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    // expected-error @below {{IM2COL mode with 4D coordinates requires 2 offsets, but got 1}}
    ttng.async_tma_copy_global_to_local %arg0[%c0_i32, %c0_i32, %c0_i32, %c0_i32] offsets = [%c1_i16] %0, %1, %true : !ttng.tensordesc_im2col<64x128xf16, #nvmma_128>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<64x128xf16, #nvmma_128, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}>
#nvmma_128 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared2 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tma_tiled_with_offsets(%arg0: !tt.tensordesc<64x128xf16, #nvmma_128>) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %c1_i16 = arith.constant 1 : i16
    %0 = ttg.local_alloc : () -> !ttg.memdesc<64x128xf16, #nvmma_128, #smem, mutable>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    // expected-error @below {{TILED mode does not support offsets}}
    ttng.async_tma_copy_global_to_local %arg0[%c0_i32, %c0_i32] offsets = [%c1_i16] %0, %1, %true : !tt.tensordesc<64x128xf16, #nvmma_128>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<64x128xf16, #nvmma_128, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}>
#nvmma_128 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared2 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tma_im2col_2d_invalid(%arg0: !ttng.tensordesc_im2col<64x128xf16, #nvmma_128>) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %0 = ttg.local_alloc : () -> !ttg.memdesc<64x128xf16, #nvmma_128, #smem, mutable>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    // expected-error @below {{IM2COL mode requires at least 3D coordinates, but got 2D}}
    ttng.async_tma_copy_global_to_local %arg0[%c0_i32, %c0_i32] %0, %1, %true : !ttng.tensordesc_im2col<64x128xf16, #nvmma_128>, !ttg.memdesc<1xi64, #shared2, #smem, mutable> -> !ttg.memdesc<64x128xf16, #nvmma_128, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 8}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 8}>
#shared2 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#tmem_f16 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 256, colStride = 2>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @tcgen5(%a: !ttg.memdesc<128x128xbf16, #shared, #ttg.shared_memory>,
                  %b: !ttg.memdesc<128x256xbf16, #shared1, #ttg.shared_memory>,
                  %c: !ttg.memdesc<128x256xf16, #tmem_f16, #ttng.tensor_memory, mutable>,
                  %accUse: i1,
                  %pred: i1,
                  %barrier: !ttg.memdesc<1xi64, #shared2, #ttg.shared_memory, mutable>,
                  %barrierPred: i1) {
    // expected-error @below {{unsupported accumulator dtype for operand types 'bf16' and 'bf16', accumulator dtype is 'f16' but must be one of ['f32']}}
    ttng.tc_gen5_mma %a, %b, %c, %accUse, %pred, %barrier[%barrierPred] {is_async} :
       !ttg.memdesc<128x128xbf16, #shared, #ttg.shared_memory>,
       !ttg.memdesc<128x256xbf16, #shared1, #ttg.shared_memory>,
       !ttg.memdesc<128x256xf16, #tmem_f16, #ttng.tensor_memory, mutable>,
       !ttg.memdesc<1xi64, #shared2, #ttg.shared_memory, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 16, CGALayout = [[0, 0]]}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 16, CGALayout = [[0, 1]]}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 32, colStride = 1, CGALayout = [[0, 1]]>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 8 : i32} {
  tt.func @tcgen5_completion_barrier_cga_layout(
      %a: !ttg.memdesc<128x16xf16, #shared, #ttg.shared_memory>,
      %b: !ttg.memdesc<16x128xf16, #shared1, #ttg.shared_memory>,
      %c: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
      %accUse: i1,
      %pred: i1,
      %bar: !ttg.memdesc<1xi64, #barrier, #ttg.shared_memory>,
      %barPred: i1) {
    // expected-error @below {{completion barrier cga_layout must be}}
    ttng.tc_gen5_mma %a, %b, %c, %accUse, %pred, %bar[%barPred] {is_async} :
       !ttg.memdesc<128x16xf16, #shared, #ttg.shared_memory>,
       !ttg.memdesc<16x128xf16, #shared1, #ttg.shared_memory>,
       !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
       !ttg.memdesc<1xi64, #barrier, #ttg.shared_memory>
    tt.return
  }
}

// -----

#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @tcgen5_commit_completion_barrier_cga_layout(
      %bar: !ttg.memdesc<1xi64, #barrier, #smem, mutable>, %pred: i1) {
    // expected-error @below {{completion barrier cga_layout must be}}
    ttng.tc_gen5_commit %bar, %pred : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 8}>
#sharedT = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 8}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 8}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @tcgen5_mma_scaled_sync_with_barrier(
      %a: !ttg.memdesc<128x256xi8, #shared, #ttg.shared_memory>,
      %b: !ttg.memdesc<256x64xi8, #sharedT, #ttg.shared_memory>,
      %c: !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable>,
      %scale_a: !ttg.memdesc<128x8xf8E4M3FN, #shared1, #ttg.shared_memory>,
      %scale_b: !ttg.memdesc<64x8xf8E4M3FN, #shared1, #ttg.shared_memory>,
      %useAcc: i1,
      %pred: i1,
      %bar: !ttg.memdesc<1xi64, #barrier, #ttg.shared_memory, mutable>,
      %barPred: i1) {
    // expected-error @below {{The op is synchronous but a barrier is present.}}
    ttng.tc_gen5_mma_scaled %a, %b, %c, %scale_a, %scale_b, %useAcc, %pred lhs = e2m1 rhs = e2m1, %bar[%barPred] :
      !ttg.memdesc<128x256xi8, #shared, #ttg.shared_memory>,
      !ttg.memdesc<256x64xi8, #sharedT, #ttg.shared_memory>,
      !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable>,
      !ttg.memdesc<128x8xf8E4M3FN, #shared1, #ttg.shared_memory>,
      !ttg.memdesc<64x8xf8E4M3FN, #shared1, #ttg.shared_memory>,
      !ttg.memdesc<1xi64, #barrier, #ttg.shared_memory, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
#sharedT = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
#tmem_scales = #ttng.tensor_memory_scales_encoding<>
#tmem_scales_k_then_mn = #ttng.tensor_memory_scales_encoding<blockRepOrder = kThenMn>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tcgen5_mma_scaled_blackwell_k_then_mn(
      %a: !ttg.memdesc<128x64xi8, #shared, #ttg.shared_memory>,
      %b: !ttg.memdesc<64x128xi8, #sharedT, #ttg.shared_memory>,
      %c: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
      %scale_a: !ttg.memdesc<128x8xf8E4M3FN, #tmem_scales_k_then_mn, #ttng.tensor_memory>,
      %scale_b: !ttg.memdesc<128x8xf8E4M3FN, #tmem_scales, #ttng.tensor_memory>,
      %useAcc: i1,
      %pred: i1) {
    // expected-error @below {{A scales in tensor memory must use #ttng.tensor_memory_scales_encoding<blockRepOrder = mnThenK>}}
    ttng.tc_gen5_mma_scaled %a, %b, %c, %scale_a, %scale_b, %useAcc, %pred lhs = e2m1 rhs = e2m1 :
      !ttg.memdesc<128x64xi8, #shared, #ttg.shared_memory>,
      !ttg.memdesc<64x128xi8, #sharedT, #ttg.shared_memory>,
      !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
      !ttg.memdesc<128x8xf8E4M3FN, #tmem_scales_k_then_mn, #ttng.tensor_memory>,
      !ttg.memdesc<128x8xf8E4M3FN, #tmem_scales, #ttng.tensor_memory>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
#sharedT = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 256, colStride = 1>
#tmem_scales = #ttng.tensor_memory_scales_encoding<>
#tmem_scales_k_then_mn = #ttng.tensor_memory_scales_encoding<blockRepOrder = kThenMn>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:107", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tcgen5_mma_scaled_rubin_wrong_a_scale_block_rep_order(
      %a: !ttg.memdesc<256x128xi8, #shared, #ttg.shared_memory>,
      %b: !ttg.memdesc<128x256xi8, #sharedT, #ttg.shared_memory>,
      %c: !ttg.memdesc<256x256xf32, #tmem, #ttng.tensor_memory, mutable>,
      %scale_a: !ttg.memdesc<256x8xf8E4M3FN, #tmem_scales, #ttng.tensor_memory>,
      %scale_b: !ttg.memdesc<256x8xf8E4M3FN, #tmem_scales, #ttng.tensor_memory>,
      %useAcc: i1,
      %pred: i1,
      %bar: !ttg.memdesc<1xi64, #barrier, #ttg.shared_memory, mutable>,
      %barPred: i1) {
    // expected-error @below {{A scales in tensor memory must use #ttng.tensor_memory_scales_encoding<blockRepOrder = kThenMn>}}
    ttng.tc_gen5_mma_scaled %a, %b, %c, %scale_a, %scale_b, %useAcc, %pred lhs = e2m1 rhs = e2m1, %bar[%barPred] {is_async} :
      !ttg.memdesc<256x128xi8, #shared, #ttg.shared_memory>,
      !ttg.memdesc<128x256xi8, #sharedT, #ttg.shared_memory>,
      !ttg.memdesc<256x256xf32, #tmem, #ttng.tensor_memory, mutable>,
      !ttg.memdesc<256x8xf8E4M3FN, #tmem_scales, #ttng.tensor_memory>,
      !ttg.memdesc<256x8xf8E4M3FN, #tmem_scales, #ttng.tensor_memory>,
      !ttg.memdesc<1xi64, #barrier, #ttg.shared_memory, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
#sharedT = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 256, colStride = 1>
#tmem_scales = #ttng.tensor_memory_scales_encoding<>
#tmem_scales_k_then_mn = #ttng.tensor_memory_scales_encoding<blockRepOrder = kThenMn>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:107", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tcgen5_mma_scaled_rubin_wrong_b_scale_block_rep_order(
      %a: !ttg.memdesc<256x128xi8, #shared, #ttg.shared_memory>,
      %b: !ttg.memdesc<128x256xi8, #sharedT, #ttg.shared_memory>,
      %c: !ttg.memdesc<256x256xf32, #tmem, #ttng.tensor_memory, mutable>,
      %scale_a: !ttg.memdesc<256x8xf8E4M3FN, #tmem_scales_k_then_mn, #ttng.tensor_memory>,
      %scale_b: !ttg.memdesc<256x8xf8E4M3FN, #tmem_scales_k_then_mn, #ttng.tensor_memory>,
      %useAcc: i1,
      %pred: i1,
      %bar: !ttg.memdesc<1xi64, #barrier, #ttg.shared_memory, mutable>,
      %barPred: i1) {
    // expected-error @below {{B scales in tensor memory must use #ttng.tensor_memory_scales_encoding<blockRepOrder = mnThenK>}}
    ttng.tc_gen5_mma_scaled %a, %b, %c, %scale_a, %scale_b, %useAcc, %pred lhs = e2m1 rhs = e2m1, %bar[%barPred] {is_async} :
      !ttg.memdesc<256x128xi8, #shared, #ttg.shared_memory>,
      !ttg.memdesc<128x256xi8, #sharedT, #ttg.shared_memory>,
      !ttg.memdesc<256x256xf32, #tmem, #ttng.tensor_memory, mutable>,
      !ttg.memdesc<256x8xf8E4M3FN, #tmem_scales_k_then_mn, #ttng.tensor_memory>,
      !ttg.memdesc<256x8xf8E4M3FN, #tmem_scales_k_then_mn, #ttng.tensor_memory>,
      !ttg.memdesc<1xi64, #barrier, #ttg.shared_memory, mutable>
    tt.return
  }
}

// -----

#shared_clc = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0], [0]]}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0], [0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @clc_try_cancel_completion_barrier_cga_layout(
      %result: !ttg.memdesc<2xi64, #shared_clc, #smem>,
      %mbar: !ttg.memdesc<1xi64, #barrier, #smem>) {
    // expected-error @below {{completion barrier cga_layout must be}}
    ttng.clc_try_cancel %result, %mbar :
      !ttg.memdesc<2xi64, #shared_clc, #smem>, !ttg.memdesc<1xi64, #barrier, #smem>
    tt.return
  }
}

// -----

#shared_clc_bad = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @clc_try_cancel_result_cga_layout_bases_nonzero(
      %result: !ttg.memdesc<2xi64, #shared_clc_bad, #smem>,
      %mbar: !ttg.memdesc<1xi64, #barrier, #smem>) {
    // expected-error @below {{Expected CLC result buffer cga_layout bases to be all zeros. Got [[1]]}}
    ttng.clc_try_cancel %result, %mbar :
      !ttg.memdesc<2xi64, #shared_clc_bad, #smem>, !ttg.memdesc<1xi64, #barrier, #smem>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
  tt.func @fence_mbarrier_init_release_cluster_invalid() {
    // expected-error @below {{requires ttg.num-ctas > 1}}
    ttng.fence_mbarrier_init_release_cluster
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
  tt.func @arrive_barrier_multicast_invalid() {
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    // expected-error @below {{multicast arrive requires num_ctas > 1}}
    ttng.arrive_barrier %bar, 1 {multicastCTA = 1 : i32} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
  tt.func @arrive_barrier_multicast_zero_count() {
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    // expected-error @below {{count must be greater than or equal to 1}}
    ttng.arrive_barrier %bar, 0 {multicastCTA = 3 : i32} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
  tt.func @arrive_barrier_multicast_mask_overflow() {
    %bar = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #shared, #smem, mutable>
    // expected-error @below {{multicastCTA exceeds numCTAs - 1}}
    ttng.arrive_barrier %bar, 1 {multicastCTA = 7 : i32} : !ttg.memdesc<2xi64, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
  tt.func @arrive_barrier_multicast_negative_mask() {
    %bar = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #shared, #smem, mutable>
    // Negative masks are invalid and are rejected by the mask bounds check.
    // expected-error @below {{multicastCTA exceeds numCTAs - 1}}
    ttng.arrive_barrier %bar, 1 {multicastCTA = -1 : i32} : !ttg.memdesc<2xi64, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
  tt.func @arrive_barrier_multicast_non_identity_cga() {
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    // expected-error @below {{multicast barrier cga_layout must be [[1]], got [[0]]}}
    ttng.arrive_barrier %bar, 1 {multicastCTA = 1 : i32} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
  tt.func @cluster_barrier_invalid() {
    // expected-error @below {{requires ttg.num-ctas > 1}}
    ttng.cluster_barrier
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
  tt.func @init_barrier_in_default_region_invalid() {
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.warp_specialize()
    default {
      // expected-error @below {{cannot be used inside `ttg.warp_specialize`}}
      ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
      ttg.warp_yield
    }
    partition0() num_warps(4) {
      ttg.warp_return
    } : () -> ()
    tt.return
  }
}

// -----

// expected-error @+1 {{LinearEncodingAttr requires a permutation matrix layout after removing broadcast bases}}
#linear = #ttg.linear<{register = [[0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 1]], warp = [[16, 0], [8, 0]], block = []}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func @invalid_linear_layout(%arg0: tensor<32x64xi32, #linear>) {
    tt.return
  }
}

// -----

// Test that reduction with warps split across N dimension is rejected
// 128x256 with 8 warps -> warpsPerCTA = [4, 2] (2 warps in N)
#blocked_split = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 2], order = [0, 1]}>
#blocked_red = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
#tmem_warp_split = #ttng.tensor_memory_encoding<blockM = 128, blockN = 256, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.shared = 65544 : i32, ttg.target = "cuda:107", ttg.tensor_memory_size = 128 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tensor_memory_ld_red_warp_split_rejected() {
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<128x256xf32, #blocked_split>
    %0 = ttng.tmem_alloc %cst_0 {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : (tensor<128x256xf32, #blocked_split>) -> !ttg.memdesc<128x256xf32, #tmem_warp_split, #ttng.tensor_memory, mutable>
    // expected-error @below {{tmem_load reduction with N dimension sharded across threads is not supported.}}
    %result, %red = ttng.tmem_load %0 {redOp = #ttng.redOp<min>} : !ttg.memdesc<128x256xf32, #tmem_warp_split, #ttng.tensor_memory, mutable> -> tensor<128x256xf32, #blocked_split>, tensor<128xf32, #blocked_red>
    tt.return
  }
}

// -----

// Test that reduction with N shared across threads is rejected
#blocked_split = #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [0, 1]}>
#blocked_red = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#bm64_bn128 = #ttng.tensor_memory_encoding<blockM = 64, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.target = "cuda:107", ttg.tensor_memory_size = 128 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tensor_memory_ld_red_16x32bx2_atom_rejected() {
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked_split>
    %0 = ttng.tmem_alloc %cst_0 {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : (tensor<64x128xf32, #blocked_split>) -> !ttg.memdesc<64x128xf32, #bm64_bn128, #ttng.tensor_memory, mutable>
    // expected-error @below {{tmem_load reduction with N dimension sharded across threads is not supported.}}
    %result, %red = ttng.tmem_load %0 {redOp = #ttng.redOp<min>} : !ttg.memdesc<64x128xf32, #bm64_bn128, #ttng.tensor_memory, mutable> -> tensor<64x128xf32, #blocked_split>, tensor<64xf32, #blocked_red>
    tt.return
  }
}

// -----

// Test: abs requires redOp to be set
#blocked_abs = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem_abs = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.target = "cuda:107", ttg.tensor_memory_size = 128 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tensor_memory_ld_abs_requires_redop() {
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked_abs>
    %0 = ttng.tmem_alloc %cst_0 {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : (tensor<128x128xf32, #blocked_abs>) -> !ttg.memdesc<128x128xf32, #tmem_abs, #ttng.tensor_memory, mutable>
    // expected-error @below {{'abs' requires 'redOp' to be set}}
    %result = ttng.tmem_load %0 {abs = true} : !ttg.memdesc<128x128xf32, #tmem_abs, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked_abs>
    tt.return
  }
}

// -----

// Test: NaN requires redOp to be set
#blocked_nan = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem_nan = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.target = "cuda:107", ttg.tensor_memory_size = 128 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tensor_memory_ld_nan_requires_redop() {
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked_nan>
    %0 = ttng.tmem_alloc %cst_0 {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : (tensor<128x128xf32, #blocked_nan>) -> !ttg.memdesc<128x128xf32, #tmem_nan, #ttng.tensor_memory, mutable>
    // expected-error @below {{'NaN' requires 'redOp' to be set}}
    %result = ttng.tmem_load %0 {NaN = true} : !ttg.memdesc<128x128xf32, #tmem_nan, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked_nan>
    tt.return
  }
}

// -----

// Test: abs requires f32 element type
#blocked_abs_i32 = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#blocked_red_abs_i32 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#tmem_abs_i32 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.target = "cuda:107", ttg.tensor_memory_size = 128 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tensor_memory_ld_abs_requires_f32() {
    %cst_0 = arith.constant dense<0> : tensor<128x128xi32, #blocked_abs_i32>
    %0 = ttng.tmem_alloc %cst_0 {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : (tensor<128x128xi32, #blocked_abs_i32>) -> !ttg.memdesc<128x128xi32, #tmem_abs_i32, #ttng.tensor_memory, mutable>
    // expected-error @below {{'abs' requires floating-point element type (f32)}}
    %result, %red = ttng.tmem_load %0 {redOp = #ttng.redOp<min>, abs = true} : !ttg.memdesc<128x128xi32, #tmem_abs_i32, #ttng.tensor_memory, mutable> -> tensor<128x128xi32, #blocked_abs_i32>, tensor<128xi32, #blocked_red_abs_i32>
    tt.return
  }
}

// -----

// Test: NaN requires f32 element type
#blocked_nan_i32 = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#blocked_red_nan_i32 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#tmem_nan_i32 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.target = "cuda:107", ttg.tensor_memory_size = 128 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tensor_memory_ld_nan_requires_f32() {
    %cst_0 = arith.constant dense<0> : tensor<128x128xi32, #blocked_nan_i32>
    %0 = ttng.tmem_alloc %cst_0 {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : (tensor<128x128xi32, #blocked_nan_i32>) -> !ttg.memdesc<128x128xi32, #tmem_nan_i32, #ttng.tensor_memory, mutable>
    // expected-error @below {{'NaN' requires floating-point element type (f32)}}
    %result, %red = ttng.tmem_load %0 {redOp = #ttng.redOp<min>, NaN = true} : !ttg.memdesc<128x128xi32, #tmem_nan_i32, #ttng.tensor_memory, mutable> -> tensor<128x128xi32, #blocked_nan_i32>, tensor<128xi32, #blocked_red_nan_i32>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}>
#nvmma_no_broadcast = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[1, 0]]}>
#shared_bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @async_tma_copy_multicast_requires_broadcast(%arg0: !tt.tensordesc<64x128xf16, #nvmma_no_broadcast>) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %0 = ttg.local_alloc : () -> !ttg.memdesc<64x128xf16, #nvmma_no_broadcast, #smem, mutable>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #shared_bar, #smem, mutable>
    // expected-error @below {{multicast requires the shared layout to broadcast across CTAs}}
    ttng.async_tma_copy_global_to_local %arg0[%c0_i32, %c0_i32] %0, %1, %true {multicast} : !tt.tensordesc<64x128xf16, #nvmma_no_broadcast>, !ttg.memdesc<2xi64, #shared_bar, #smem, mutable> -> !ttg.memdesc<64x128xf16, #nvmma_no_broadcast, #smem, mutable>
    tt.return
  }
}

// -----

#blocked_broadcast = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0]]}>
#nvmma_no_broadcast = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[1, 0]]}>
#shared_bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @async_tma_gather_multicast_requires_broadcast(%arg0: !tt.tensordesc<1x128xf16, #nvmma_no_broadcast>) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %x_offsets = arith.constant dense<0> : tensor<32xi32, #blocked_broadcast>
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared_bar, #smem, mutable>
    %result = ttg.local_alloc : () -> !ttg.memdesc<32x128xf16, #nvmma_no_broadcast, #smem, mutable>
    // expected-error @below {{multicast requires the shared layout to broadcast across CTAs}}
    ttng.async_tma_gather %arg0[%x_offsets, %c0_i32] %result, %bar, %true {multicast} : !tt.tensordesc<1x128xf16, #nvmma_no_broadcast>, tensor<32xi32, #blocked_broadcast>, i32, !ttg.memdesc<1xi64, #shared_bar, #smem, mutable>, !ttg.memdesc<32x128xf16, #nvmma_no_broadcast, #smem, mutable>, i1
    tt.return
  }
}

// -----

#blocked_broadcast_parent = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [1, 0], CGALayout = [[0, 0], [0, 0]]}>
#blocked_broadcast = #ttg.slice<{dim = 0, parent = #blocked_broadcast_parent}>
#nvmma_partial_broadcast = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[1, 0], [0, 0]]}>
#shared_bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0], [0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @async_tma_gather_multicast_requires_matching_x_offset_cga(%arg0: !tt.tensordesc<1x128xf16, #nvmma_partial_broadcast>) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %x_offsets = arith.constant dense<0> : tensor<32xi32, #blocked_broadcast>
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared_bar, #smem, mutable>
    %result = ttg.local_alloc : () -> !ttg.memdesc<32x128xf16, #nvmma_partial_broadcast, #smem, mutable>
    // expected-error @below {{x offsets must have the same row CGA layout as the memdesc}}
    ttng.async_tma_gather %arg0[%x_offsets, %c0_i32] %result, %bar, %true {multicast} : !tt.tensordesc<1x128xf16, #nvmma_partial_broadcast>, tensor<32xi32, #blocked_broadcast>, i32, !ttg.memdesc<1xi64, #shared_bar, #smem, mutable>, !ttg.memdesc<32x128xf16, #nvmma_partial_broadcast, #smem, mutable>, i1
    tt.return
  }
}

// -----

#blocked_split_parent = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [1, 0], CGALayout = [[0, 1]]}>
#blocked_split = #ttg.slice<{dim = 0, parent = #blocked_split_parent}>
#nvmma_broadcast = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[0, 0]]}>
#shared_bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @async_tma_gather_multicast_requires_uniform_x_offsets(%arg0: !tt.tensordesc<1x128xf16, #nvmma_broadcast>) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %x_offsets = arith.constant dense<0> : tensor<32xi32, #blocked_split>
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared_bar, #smem, mutable>
    %result = ttg.local_alloc : () -> !ttg.memdesc<32x128xf16, #nvmma_broadcast, #smem, mutable>
    // expected-error @below {{x offsets must have the same row CGA layout as the memdesc}}
    ttng.async_tma_gather %arg0[%x_offsets, %c0_i32] %result, %bar, %true {multicast} : !tt.tensordesc<1x128xf16, #nvmma_broadcast>, tensor<32xi32, #blocked_split>, i32, !ttg.memdesc<1xi64, #shared_bar, #smem, mutable>, !ttg.memdesc<32x128xf16, #nvmma_broadcast, #smem, mutable>, i1
    tt.return
  }

}

// -----

#nvmma = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @tma_layout_rank_mismatch(
      %desc: !tt.tensordesc<2x32x64xi32, #nvmma>,
      %dst: !ttg.memdesc<2x32x64xi32, #nvmma, #smem, mutable>,
      %barrier: !ttg.memdesc<1xi64, #barrier, #smem, mutable>) {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    // expected-error @below {{TMA shared memory and layout ranks must match}}
    ttng.async_tma_copy_global_to_local %desc[%zero, %zero, %zero] %dst, %barrier, %true : !tt.tensordesc<2x32x64xi32, #nvmma>, !ttg.memdesc<1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<2x32x64xi32, #nvmma, #smem, mutable>
    tt.return
  }
}

// -----

// Test invalid TensorDescIm2ColType: rank-3 blockType (must be rank-2)
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
  // expected-error @below {{TensorDescIm2ColType requires rank-2 shape, got rank 3}}
  tt.func @tensordesc_im2col_wrong_rank(%desc: !ttng.tensordesc_im2col<32x64x128xf16>) {
    tt.return
  }
}

// -----

#shared_bad = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0], [2], [1]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 8 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @wait_barrier_invalid_cga_layout(%bar: !ttg.memdesc<4xi64, #shared_bad, #smem, mutable>, %phase: i32) {
    // expected-error @below {{broadcasted cluster barriers require bases to be the sequence}}
    ttng.wait_barrier %bar, %phase : !ttg.memdesc<4xi64, #shared_bad, #smem, mutable>
    tt.return
  }
  tt.func @async_copy_mbarrier_arrive_invalid_cga_layout(%bar: !ttg.memdesc<4xi64, #shared_bad, #smem, mutable>) {
    // expected-error @below {{broadcasted cluster barriers require bases to be the sequence}}
    ttng.async_copy_mbarrier_arrive %bar : !ttg.memdesc<4xi64, #shared_bad, #smem, mutable>
    tt.return
  }
}

// -----

#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1], [2]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @barrier_expect_fromCTA_out_of_range(%bar: !ttg.memdesc<4xi64, #barrier, #smem, mutable>, %pred: i1) {
    // expected-error @below {{fromCTA must be in the range [0, num_ctas - 1]}}
    ttng.barrier_expect %bar, 16 {fromCTA = -1 : i32}, %pred : !ttg.memdesc<4xi64, #barrier, #smem, mutable>
    tt.return
  }
  tt.func @arrive_barrier_fromCTA_out_of_range(%bar: !ttg.memdesc<4xi64, #barrier, #smem, mutable>, %pred: i1) {
    // expected-error @below {{fromCTA must be in the range [0, num_ctas - 1]}}
    ttng.arrive_barrier %bar, 1, %pred {fromCTA = 4 : i32} : !ttg.memdesc<4xi64, #barrier, #smem, mutable>
    tt.return
  }
}

// -----

#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0], [0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @barrier_expect_fromCTA_noncanonical_layout(%bar: !ttg.memdesc<4xi64, #barrier, #smem, mutable>, %pred: i1) {
    // expected-error @below {{fromCTA requires a 1D barrier with one element per CTA and canonical CGA layout}}
    ttng.barrier_expect %bar, 16 {fromCTA = 1 : i32}, %pred : !ttg.memdesc<4xi64, #barrier, #smem, mutable>
    tt.return
  }
}

// -----

#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1], [2]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @arrive_barrier_fromCTA_broadcast_layout(%bar: !ttg.memdesc<1xi64, #barrier, #smem, mutable>, %pred: i1) {
    // expected-error @below {{fromCTA requires a 1D barrier with one element per CTA and canonical CGA layout}}
    ttng.arrive_barrier %bar, 1, %pred {fromCTA = 1 : i32} : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    tt.return
  }
}

// -----

#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1], [2]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @arrive_barrier_fromCTA_multicast(%bar: !ttg.memdesc<4xi64, #barrier, #smem, mutable>, %pred: i1) {
    // expected-error @below {{fromCTA cannot be combined with multicast arrive}}
    ttng.arrive_barrier %bar, 1, %pred {multicastCTA = 1 : i32, fromCTA = 0 : i32} : !ttg.memdesc<4xi64, #barrier, #smem, mutable>
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @memdesc_reinterpret_changed_storage_size_tmem(%arg0: !ttg.memdesc<128x128xf16, #tmem, #ttng.tensor_memory>) {
    // expected-error @+1 {{result tensor-memory column footprint}}
    %0 = ttg.memdesc_reinterpret %arg0 : !ttg.memdesc<128x128xf16, #tmem, #ttng.tensor_memory> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory>
    tt.return
  }
}

// -----

#tmem_scales = #ttng.tensor_memory_scales_encoding<>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // expected-error @+1 {{tensor-memory scale descriptors must have rank 2; got 1}}
  tt.func public @tmem_scales_rank_one(%arg0: !ttg.memdesc<16xi8, #tmem_scales, #ttng.tensor_memory, 128x16>) {
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 256, colStride = 1, CGALayout = [[1, 0]]>
#tmem_scales = #ttng.tensor_memory_scales_encoding<CGALayout = [[1, 0]]>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @memdesc_reinterpret_contiguous_subview_changed_storage_size_tmem(%arg0: !ttg.memdesc<256x512xf32, #tmem, #ttng.tensor_memory, mutable>) {
    %sub = ttng.tmem_subslice %arg0 {offset = 496 : i32} : !ttg.memdesc<256x512xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<256x16xf32, #tmem, #ttng.tensor_memory, mutable, 256x512>
    // expected-error @+1 {{result tensor-memory column footprint}}
    %0 = ttg.memdesc_reinterpret %sub : !ttg.memdesc<256x16xf32, #tmem, #ttng.tensor_memory, mutable, 256x512> -> !ttg.memdesc<256x32xi8, #tmem_scales, #ttng.tensor_memory, mutable>
    tt.return
  }
}

// -----

#tmem_scales = #ttng.tensor_memory_scales_encoding<>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @memdesc_reinterpret_tmem_scales_subview_expands(%arg0: !ttg.memdesc<128x8xi8, #tmem_scales, #ttng.tensor_memory, mutable>) {
    %sub = ttng.tmem_subslice %arg0 {offset = 4 : i32} : !ttg.memdesc<128x8xi8, #tmem_scales, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x4xi8, #tmem_scales, #ttng.tensor_memory, mutable, 128x8>
    // expected-error @+1 {{result tensor-memory column footprint}}
    %0 = ttg.memdesc_reinterpret %sub : !ttg.memdesc<128x4xi8, #tmem_scales, #ttng.tensor_memory, mutable, 128x8> -> !ttg.memdesc<128x8xi8, #tmem_scales, #ttng.tensor_memory, mutable>
    tt.return
  }
}

// -----

#tmem_scales = #ttng.tensor_memory_scales_encoding<>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @memdesc_reinterpret_tmem_scales_restores_sliced_rows(%arg0: !ttg.memdesc<16x4xi8, #tmem_scales, #ttng.tensor_memory, mutable>) {
    %sub = ttng.tmem_subslice %arg0 {offset = 0 : i32, dim = 0 : i32} : !ttg.memdesc<16x4xi8, #tmem_scales, #ttng.tensor_memory, mutable> -> !ttg.memdesc<8x4xi8, #tmem_scales, #ttng.tensor_memory, mutable, 16x4>
    // expected-error @+1 {{result accesses tensor-memory rows outside the source subview}}
    %0 = ttg.memdesc_reinterpret %sub : !ttg.memdesc<8x4xi8, #tmem_scales, #ttng.tensor_memory, mutable, 16x4> -> !ttg.memdesc<16x4xi8, #tmem_scales, #ttng.tensor_memory, mutable>
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @memdesc_reinterpret_noncontiguous_tmem_subview(%arg0: !ttg.memdesc<256x256xf32, #tmem, #ttng.tensor_memory, mutable>) {
    %sub = ttng.tmem_subslice %arg0 {offset = 128 : i32, dim = 0 : i32} : !ttg.memdesc<256x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable, 256x256>
    // expected-error @+1 {{result tensor-memory column footprint includes columns not owned by the source subview}}
    %0 = ttg.memdesc_reinterpret %sub : !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable, 256x256> -> !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @memdesc_reinterpret_tmem_pipeline_subview_gap(%arg0: !ttg.memdesc<5x128x128xf32, #tmem, #ttng.tensor_memory, mutable>) {
    %stages = ttng.tmem_subslice %arg0 {offset = 0 : i32, dim = 0 : i32} : !ttg.memdesc<5x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable, 5x128x128>
    %view = ttng.tmem_subslice %stages {offset = 0 : i32, dim = 2 : i32} : !ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable, 5x128x128> -> !ttg.memdesc<2x128x64xf32, #tmem, #ttng.tensor_memory, mutable, 5x128x128>
    // expected-error @+1 {{result tensor-memory column footprint includes columns not owned by the source subview}}
    %result = ttg.memdesc_reinterpret %view : !ttg.memdesc<2x128x64xf32, #tmem, #ttng.tensor_memory, mutable, 5x128x128> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    tt.return
  }
}

// -----

#tmem64 = #ttng.tensor_memory_encoding<blockM = 64, blockN = 128, colStride = 1>
#tmem128 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @memdesc_reinterpret_tmem_subview_expands_rows(%arg0: !ttg.memdesc<64x128xf32, #tmem64, #ttng.tensor_memory, mutable>) {
    %sub = ttng.tmem_subslice %arg0 {offset = 64 : i32} : !ttg.memdesc<64x128xf32, #tmem64, #ttng.tensor_memory, mutable> -> !ttg.memdesc<64x64xf32, #tmem64, #ttng.tensor_memory, mutable, 64x128>
    // expected-error @+1 {{result tensor-memory row footprint (128) exceeds the source view (64)}}
    %0 = ttg.memdesc_reinterpret %sub : !ttg.memdesc<64x64xf32, #tmem64, #ttng.tensor_memory, mutable, 64x128> -> !ttg.memdesc<128x64xf32, #tmem128, #ttng.tensor_memory, mutable>
    tt.return
  }
}

// -----

#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @tmem_subslice_non_tmem_source() {
    %md = ttg.local_alloc : () -> !ttg.memdesc<128x128xi32, #shared1, #ttg.shared_memory, mutable>
    // expected-error @+1 {{The source must be a tensor memory buffer.}}
    %sub = ttng.tmem_subslice %md {offset = 0 : i32} : !ttg.memdesc<128x128xi32, #shared1, #ttg.shared_memory, mutable> -> !ttg.memdesc<128x128xi32, #shared1, #ttg.shared_memory, mutable>
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @tmem_subslice_rank_mismatch() {
    %md = ttng.tmem_alloc : () -> !ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    // expected-error @+1 {{The source and result must both be 2D or 3D tensor memory buffers.}}
    %sub = ttng.tmem_subslice %md {offset = 0 : i32} : !ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable, 2x128x128>
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @tmem_subslice_rows_mismatch() {
    %md = ttng.tmem_alloc : () -> !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable>
    // expected-error @+1 {{The result must have the same size as the source in the dimensions that are not being sliced.}}
    %sub = ttng.tmem_subslice %md {offset = 0 : i32} : !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable, 256x128>
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @tmem_subslice_element_type_mismatch() {
    %md = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xi32, #tmem, #ttng.tensor_memory, mutable>
    // expected-error @+1 {{The source and result must have the same element type.}}
    %sub = ttng.tmem_subslice %md {offset = 0 : i32} : !ttg.memdesc<128x128xi32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf16, #tmem, #ttng.tensor_memory, mutable, 128x128>
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @tmem_subslice_alloc_shape_mismatch() {
    %md = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    // expected-error @+1 {{The source and result must have the same alloc shape.}}
    %sub = ttng.tmem_subslice %md {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 2x128x128>
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 256, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @tmem_subslice_source_layout_noncontiguous() {
    %md = ttng.tmem_alloc : () -> !ttg.memdesc<64x1024xf32, #tmem, #ttng.tensor_memory, mutable>
    // expected-error @+1 {{The split offset may not touch the tile}}
    %sub = ttng.tmem_subslice %md {offset = 256 : i32} : !ttg.memdesc<64x1024xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<64x512xf32, #tmem, #ttng.tensor_memory, mutable, 64x1024>
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @tmem_subslice_offset_exceed() {
    %md = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    // expected-error @+1 {{The split offset may not exceed the source shape}}
    %sub = ttng.tmem_subslice %md {offset = 128 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @tmem_subslice_negative_offset(%md: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>) {
    // expected-error @+1 {{The split offset may not exceed the source shape}}
    %sub = ttng.tmem_subslice %md {offset = -64 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @tmem_subslice_stage_exceeds_view(
      %source: !ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable, 5x128x128>) {
    // expected-error @+1 {{The split offset may not exceed the source shape}}
    %expanded = ttng.tmem_subslice %source {offset = 1 : i32, dim = 0 : i32} :
      !ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable, 5x128x128> ->
      !ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable, 5x128x128>
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 1, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @tmem_subslice_subword_offset() {
    %md = ttng.tmem_alloc : () -> !ttg.memdesc<128x2xf16, #tmem, #ttng.tensor_memory, mutable>
    // expected-error @+1 {{The split offset must be 32-bit aligned in tensor memory.}}
    %sub = ttng.tmem_subslice %md {offset = 1 : i32} : !ttg.memdesc<128x2xf16, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x1xf16, #tmem, #ttng.tensor_memory, mutable, 128x2>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 2, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @tmem_copy_noncontiguous_too_narrow(%src: !ttg.memdesc<128x64xi32, #shared, #ttg.shared_memory>) {
    %md = ttng.tmem_alloc : () -> !ttg.memdesc<256x64xi32, #tmem, #ttng.tensor_memory, mutable>
    %sub = ttng.tmem_subslice %md {offset = 128 : i32, dim = 0 : i32} : !ttg.memdesc<256x64xi32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xi32, #tmem, #ttng.tensor_memory, mutable, 256x64>
    // expected-error @+1 {{at least 128 contiguous bits}}
    ttng.tmem_copy %src, %sub : !ttg.memdesc<128x64xi32, #shared, #ttg.shared_memory>, !ttg.memdesc<128x64xi32, #tmem, #ttng.tensor_memory, mutable, 256x64>
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, CGALayout = [[1, 0]]>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @tmem_subslice_row_across_ctas() {
    %md = ttng.tmem_alloc : () -> !ttg.memdesc<512x128xf32, #tmem, #ttng.tensor_memory, mutable>
    // expected-error @+1 {{The result may not be sliced across CTAs.}}
    %sub = ttng.tmem_subslice %md {offset = 256 : i32, dim = 0 : i32} : !ttg.memdesc<512x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable, 512x128>
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @tmem_subslice_row_too_small() {
    %md = ttng.tmem_alloc : () -> !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable>
    // expected-error @+1 {{the tensor shape must be at least 128x128. Got 64, 128}}
    %sub = ttng.tmem_subslice %md {offset = 0 : i32, dim = 0 : i32} : !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<64x128xf32, #tmem, #ttng.tensor_memory, mutable, 256x128>
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @tmem_subslice_row_offset_exceed(%md: !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable>) {
    // expected-error @+1 {{The split offset may not exceed the source shape}}
    %sub = ttng.tmem_subslice %md {offset = 256 : i32, dim = 0 : i32} : !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable, 256x128>
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // expected-error @+1 {{shape must have power-of-2 and non-zero dimensions; got 192, 128}}
  tt.func public @tmem_memdesc_row_non_power_of_two(%md: !ttg.memdesc<192x128xf32, #tmem, #ttng.tensor_memory, mutable, 256x128>) {
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // expected-error @+1 {{shape must have power-of-2 and non-zero dimensions; got 2, 192, 128}}
  tt.func public @tmem_memdesc_multibuffer_row_non_power_of_two(%md: !ttg.memdesc<2x192x128xf32, #tmem, #ttng.tensor_memory, mutable, 2x256x128>) {
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // expected-error @+1 {{alloc shape must have power-of-2 and non-zero dimensions; got 192, 128}}
  tt.func public @tmem_memdesc_alloc_row_non_power_of_two(%md: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable, 192x128>) {
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @tmem_subslice_invalid_dim() {
    %md = ttng.tmem_alloc : () -> !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable>
    // expected-error @+1 {{The slice dimension must be within the descriptor rank.}}
    %sub = ttng.tmem_subslice %md {offset = 0 : i32, dim = 2 : i32} : !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<256x64xf32, #tmem, #ttng.tensor_memory, mutable, 256x128>
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @tmem_subslice_negative_dim() {
    %md = ttng.tmem_alloc : () -> !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable>
    // expected-error @+1 {{The slice dimension must be within the descriptor rank.}}
    %sub = ttng.tmem_subslice %md {offset = 0 : i32, dim = -1 : i32} : !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<256x64xf32, #tmem, #ttng.tensor_memory, mutable, 256x128>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @async_tma_reduce_rejects_unsupported_kind(%arg0: !tt.tensordesc<32x32xf32, #shared>, %x: i32) {
    %src = ttg.local_alloc : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    // expected-error @below {{unsupported reduce kind inc for element type 'f32'}}
    ttng.async_tma_reduce inc, %arg0[%x, %x] %src : !tt.tensordesc<32x32xf32, #shared>, !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared_bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @async_tma_gather_requires_legal_x_offsets(%arg0: !tt.tensordesc<1x128xf16, #shared>) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %x_offsets = arith.constant dense<0> : tensor<32xi32, #blocked>
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared_bar, #smem, mutable>
    %result = ttg.local_alloc : () -> !ttg.memdesc<32x128xf16, #shared, #smem, mutable>
    // expected-error @below {{x offsets must have at least 4 contiguous elements per thread}}
    ttng.async_tma_gather %arg0[%x_offsets, %c0_i32] %result, %bar, %true : !tt.tensordesc<1x128xf16, #shared>, tensor<32xi32, #blocked>, i32, !ttg.memdesc<1xi64, #shared_bar, #smem, mutable>, !ttg.memdesc<32x128xf16, #shared, #smem, mutable>, i1
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 64}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @async_tma_reduce_rejects_signed_i64_add(%arg0: !tt.tensordesc<32x32xsi64, #shared>, %x: i32) {
    %src = ttg.local_alloc : () -> !ttg.memdesc<32x32xi64, #shared, #smem, mutable>
    // expected-error @below {{unsupported reduce kind add for element type 'si64'}}
    ttng.async_tma_reduce add, %arg0[%x, %x] %src : !tt.tensordesc<32x32xsi64, #shared>, !ttg.memdesc<32x32xi64, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:107", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @packed_arith_wrong_binary_arity(
      %a: tensor<256xf32, #blocked>,
      %b: tensor<256xf32, #blocked>,
      %c: tensor<256xf32, #blocked>) {
    // expected-error @below {{'ttng.packed_arith' op add expects 2 operands but got 3}}
    %0 = ttng.packed_arith add %a, %b, %c : (tensor<256xf32, #blocked>, tensor<256xf32, #blocked>, tensor<256xf32, #blocked>) -> tensor<256xf32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:107", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @packed_arith_wrong_fma_arity(
      %a: tensor<256xf32, #blocked>,
      %b: tensor<256xf32, #blocked>) {
    // expected-error @below {{'ttng.packed_arith' op fma expects 3 operands but got 2}}
    %0 = ttng.packed_arith fma %a, %b : (tensor<256xf32, #blocked>, tensor<256xf32, #blocked>) -> tensor<256xf32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:107", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @packed_arith_insufficient_unique_elements(
      %a: tensor<128xf32, #blocked>,
      %b: tensor<128xf32, #blocked>) {
    // expected-error @below {{'ttng.packed_arith' op result layout must provide a multiple of 2 unique elements per thread}}
    %0 = ttng.packed_arith add %a, %b : (tensor<128xf32, #blocked>, tensor<128xf32, #blocked>) -> tensor<128xf32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:107", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @packed_arith_unsupported_signature(
      %f16: tensor<256xf16, #blocked>,
      %f32: tensor<256xf32, #blocked>) {
    // expected-error @below {{'ttng.packed_arith' op unsupported add signature f16x2 <- (f16x2, f32x2)}}
    %0 = ttng.packed_arith add %f16, %f32 : (tensor<256xf16, #blocked>, tensor<256xf32, #blocked>) -> tensor<256xf16, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @packed_arith_invalid_alternate_result(
      %a: tensor<256xi8, #blocked>,
      %b: tensor<256xi8, #blocked>) {
    // expected-error @below {{'ttng.packed_arith' op result #0 must be ranked tensor of packed arithmetic result element values}}
    %0 = ttng.packed_arith mul %a, %b : (tensor<256xi8, #blocked>, tensor<256xi8, #blocked>) -> tensor<256xi8, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @packed_arith_mixed_widths(
      %a: tensor<256xf16, #blocked>,
      %b: tensor<256xf8E4M3FN, #blocked>) {
    // expected-error @below {{'ttng.packed_arith' op unsupported add signature f32x2 <- (f16x2, e4m3x4)}}
    %0 = ttng.packed_arith add %a, %b : (tensor<256xf16, #blocked>, tensor<256xf8E4M3FN, #blocked>) -> tensor<256xf32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @packed_arith_alternate_addend_must_match_result(
      %a: tensor<256xf8E5M2, #blocked>,
      %b: tensor<256xf8E5M2, #blocked>) {
    // expected-error @below {{'ttng.packed_arith' op unsupported add signature e4m3x4 <- (e5m2x4, e5m2x4)}}
    %0 = ttng.packed_arith add %a, %b : (tensor<256xf8E5M2, #blocked>, tensor<256xf8E5M2, #blocked>) -> tensor<256xf8E4M3FN, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#fp4 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @packed_arith_alternate_fma_addend_must_match_result(
      %a: tensor<128xi8, #fp4>,
      %b: tensor<256xf8E4M3FN, #blocked>,
      %c: tensor<256xf8E5M2, #blocked>) {
    // expected-error @below {{'ttng.packed_arith' op unsupported fma signature e4m3x4 <- (e2m1x4, e4m3x4, e5m2x4)}}
    %0 = ttng.packed_arith fma %a, %b, %c : (tensor<128xi8, #fp4>, tensor<256xf8E4M3FN, #blocked>, tensor<256xf8E5M2, #blocked>) -> tensor<256xf8E4M3FN, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @packed_arith_x4_insufficient_unique_elements(
      %a: tensor<2xf8E4M3FN, #blocked>,
      %b: tensor<2xf8E4M3FN, #blocked>) {
    // expected-error @below {{'ttng.packed_arith' op result layout must provide a multiple of 4 unique elements per thread}}
    %0 = ttng.packed_arith add %a, %b : (tensor<2xf8E4M3FN, #blocked>, tensor<2xf8E4M3FN, #blocked>) -> tensor<2xf8E4M3FN, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @packed_arith_f32x2_min_is_unsupported(
      %a: tensor<256xf32, #blocked>,
      %b: tensor<256xf32, #blocked>) {
    // expected-error @below {{'ttng.packed_arith' op unsupported min signature f32x2 <- (f32x2, f32x2)}}
    %0 = ttng.packed_arith min %a, %b : (tensor<256xf32, #blocked>, tensor<256xf32, #blocked>) -> tensor<256xf32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @packed_arith_x4_max_is_unsupported(
      %a: tensor<256xf8E4M3FN, #blocked>,
      %b: tensor<256xf8E4M3FN, #blocked>) {
    // expected-error @below {{'ttng.packed_arith' op unsupported max signature e4m3x4 <- (e4m3x4, e4m3x4)}}
    %0 = ttng.packed_arith max %a, %b : (tensor<256xf8E4M3FN, #blocked>, tensor<256xf8E4M3FN, #blocked>) -> tensor<256xf8E4M3FN, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @packed_arith_fp4_wrong_shape(
      %a: tensor<256xi8, #blocked>,
      %b: tensor<256xf8E4M3FN, #blocked>) {
    // expected-error @below {{'ttng.packed_arith' op requires every fp4 operand to have the result shape with the same single dimension halved}}
    %0 = ttng.packed_arith add %a, %b : (tensor<256xi8, #blocked>, tensor<256xf8E4M3FN, #blocked>) -> tensor<256xf8E4M3FN, #blocked>
    tt.return
  }
}

// -----

#result = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#fp4 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#linear_fp4 = #ttg.linear<{register = [[1], [2]], lane = [[4], [8], [16], [32], [64]], warp = [[128], [256]], block = []}>
#permuted = #ttg.linear<{register = [[2], [1], [4]], lane = [[8], [16], [32], [64], [128]], warp = [[256], [512]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @packed_arith_fp4_wrong_layout(
      %a: tensor<128xi8, #fp4>,
      %b: tensor<256xf8E4M3FN, #result>) {
    // expected-error @below {{'ttng.packed_arith' op fp4 operand 0 must have a layout compatible with the result}}
    %0 = ttng.packed_arith add %a, %b : (tensor<128xi8, #fp4>, tensor<256xf8E4M3FN, #result>) -> tensor<256xf8E4M3FN, #result>
    tt.return
  }

  tt.func @packed_arith_fp4_noncanonical_register_order(
      %a: tensor<512xi8, #linear_fp4>,
      %b: tensor<1024xf8E4M3FN, #permuted>) {
    // expected-error @below {{'ttng.packed_arith' op fp4 operand 0 must have a layout compatible with the result}}
    %0 = ttng.packed_arith add %a, %b : (tensor<512xi8, #linear_fp4>, tensor<1024xf8E4M3FN, #permuted>) -> tensor<1024xf8E4M3FN, #permuted>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @packed_arith_fp6_is_unsupported(
      %a: tensor<256xf6E3M2FN, #blocked>,
      %b: tensor<256xf8E4M3FN, #blocked>) {
    // expected-error @below {{'ttng.packed_arith' op operand #0 must be variadic of ranked tensor of packed arithmetic operand element values}}
    %0 = ttng.packed_arith add %a, %b : (tensor<256xf6E3M2FN, #blocked>, tensor<256xf8E4M3FN, #blocked>) -> tensor<256xf8E4M3FN, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @packed_arith_ue8m0_addend_must_match_result(
      %a: tensor<256xf8E4M3FN, #blocked>,
      %b: tensor<256xf8E8M0FNU, #blocked>) {
    // expected-error @below {{'ttng.packed_arith' op unsupported add signature e4m3x4 <- (e4m3x4, ue8m0x4)}}
    %0 = ttng.packed_arith add %a, %b : (tensor<256xf8E4M3FN, #blocked>, tensor<256xf8E8M0FNU, #blocked>) -> tensor<256xf8E4M3FN, #blocked>
    tt.return
  }
}

// -----

#result = #ttg.blocked<{sizePerThread = [4, 2], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#fp4_axis0 = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#fp4_axis1 = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @packed_arith_fp4_operands_require_matching_axes(
      %axis0: tensor<2x256xi8, #fp4_axis0>,
      %axis1: tensor<4x128xi8, #fp4_axis1>) {
    // expected-error @below {{'ttng.packed_arith' op requires every fp4 operand to have the result shape with the same single dimension halved}}
    %0 = ttng.packed_arith mul %axis0, %axis1 : (tensor<2x256xi8, #fp4_axis0>, tensor<4x128xi8, #fp4_axis1>) -> tensor<4x256xf8E4M3FN, #result>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32, CGALayout = [[1, 0]]}>
#blocked = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[1, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tma_store_rejects_remote_source(%desc: !tt.tensordesc<128x64xi32, #shared>, %view: !ttg.memdesc<128x64xi32, #shared, #smem, mutable, 256x64>, %x: i32) {
    // expected-error @below {{source subview may have an origin in another CTA}}
    ttng.async_tma_copy_local_to_global %desc[%x, %x] %view : !tt.tensordesc<128x64xi32, #shared>, !ttg.memdesc<128x64xi32, #shared, #smem, mutable, 256x64>
    tt.return
  }
  tt.func @tma_reduce_rejects_remote_source(%desc: !tt.tensordesc<128x64xi32, #shared>, %view: !ttg.memdesc<128x64xi32, #shared, #smem, mutable, 256x64>, %x: i32) {
    // expected-error @below {{source subview may have an origin in another CTA}}
    ttng.async_tma_reduce add, %desc[%x, %x] %view : !tt.tensordesc<128x64xi32, #shared>, !ttg.memdesc<128x64xi32, #shared, #smem, mutable, 256x64>
    tt.return
  }

  tt.func @tma_scatter_rejects_remote_source(%desc: !tt.tensordesc<1x64xi32, #shared>, %view: !ttg.memdesc<128x64xi32, #shared, #smem, mutable, 256x64>, %indices: tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>, %y: i32) {
    // expected-error @below {{source subview may have an origin in another CTA}}
    ttng.async_tma_scatter %desc[%indices, %y] %view : !tt.tensordesc<1x64xi32, #shared>, tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>, i32, !ttg.memdesc<128x64xi32, #shared, #smem, mutable, 256x64>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16, CGALayout = [[1, 0]]}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tma_load_rejects_row_subview_smaller_than_cta_split(%desc: !tt.tensordesc<1x64xf16, #shared>, %alloc: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>, %bar: !ttg.memdesc<2xi64, #barrier, #smem, mutable>, %x: i32, %pred: i1) {
    %view = ttg.memdesc_subslice %alloc [0, 0] : !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<1x64xf16, #shared, #smem, mutable, 128x64>
    // expected-error @below {{TMA shared-memory shape must cover every CTA split: dimension 0 has size 1 but 2 CTA splits}}
    ttng.async_tma_copy_global_to_local %desc[%x, %x] %view, %bar, %pred : !tt.tensordesc<1x64xf16, #shared>, !ttg.memdesc<2xi64, #barrier, #smem, mutable> -> !ttg.memdesc<1x64xf16, #shared, #smem, mutable, 128x64>
    tt.return
  }

  tt.func @tma_load_rejects_allocation_smaller_than_cta_split(%desc: !tt.tensordesc<1x64xf16, #shared>, %dst: !ttg.memdesc<1x64xf16, #shared, #smem, mutable>, %bar: !ttg.memdesc<2xi64, #barrier, #smem, mutable>, %x: i32, %pred: i1) {
    // expected-error @below {{TMA shared-memory shape must cover every CTA split: dimension 0 has size 1 but 2 CTA splits}}
    ttng.async_tma_copy_global_to_local %desc[%x, %x] %dst, %bar, %pred : !tt.tensordesc<1x64xf16, #shared>, !ttg.memdesc<2xi64, #barrier, #smem, mutable> -> !ttg.memdesc<1x64xf16, #shared, #smem, mutable>
    tt.return
  }

  tt.func @tma_im2col_rejects_rows_smaller_than_cta_split(%desc: !ttng.tensordesc_im2col<1x64xf16, #shared>, %dst: !ttg.memdesc<1x64xf16, #shared, #smem, mutable>, %bar: !ttg.memdesc<2xi64, #barrier, #smem, mutable>, %x: i32, %offset: i16, %pred: i1) {
    // expected-error @below {{TMA shared-memory shape must cover every CTA split: dimension 0 has size 1 but 2 CTA splits}}
    ttng.async_tma_copy_global_to_local %desc[%x, %x, %x] offsets = [%offset] %dst, %bar, %pred : !ttng.tensordesc_im2col<1x64xf16, #shared>, !ttg.memdesc<2xi64, #barrier, #smem, mutable> -> !ttg.memdesc<1x64xf16, #shared, #smem, mutable>
    tt.return
  }

  tt.func @tma_store_rejects_rows_smaller_than_cta_split(%desc: !tt.tensordesc<1x64xf16, #shared>, %src: !ttg.memdesc<1x64xf16, #shared, #smem, mutable>, %x: i32) {
    // expected-error @below {{TMA shared-memory shape must cover every CTA split: dimension 0 has size 1 but 2 CTA splits}}
    ttng.async_tma_copy_local_to_global %desc[%x, %x] %src : !tt.tensordesc<1x64xf16, #shared>, !ttg.memdesc<1x64xf16, #shared, #smem, mutable>
    tt.return
  }

  tt.func @tma_reduce_rejects_rows_smaller_than_cta_split(%desc: !tt.tensordesc<1x64xf16, #shared>, %src: !ttg.memdesc<1x64xf16, #shared, #smem, mutable>, %x: i32) {
    // expected-error @below {{TMA shared-memory shape must cover every CTA split: dimension 0 has size 1 but 2 CTA splits}}
    ttng.async_tma_reduce add, %desc[%x, %x] %src : !tt.tensordesc<1x64xf16, #shared>, !ttg.memdesc<1x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 32, CGALayout = [[0, 1], [0, 2], [0, 4], [0, 8]]}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1], [2], [4], [8]]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [1, 0], CGALayout = [[0, 0], [0, 0], [0, 0], [0, 0]]}>
#offsets = #ttg.slice<{dim = 0, parent = #blocked}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 16 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tma_gather_rejects_columns_smaller_than_cta_split(%desc: !tt.tensordesc<1x8xf32, #shared>, %dst: !ttg.memdesc<8x8xf32, #shared, #smem, mutable>, %bar: !ttg.memdesc<16xi64, #barrier, #smem, mutable>, %indices: tensor<8xi32, #offsets>, %y: i32, %pred: i1) {
    // expected-error @below {{TMA shared-memory shape must cover every CTA split: dimension 1 has size 8 but 16 CTA splits}}
    ttng.async_tma_gather %desc[%indices, %y] %dst, %bar, %pred : !tt.tensordesc<1x8xf32, #shared>, tensor<8xi32, #offsets>, i32, !ttg.memdesc<16xi64, #barrier, #smem, mutable>, !ttg.memdesc<8x8xf32, #shared, #smem, mutable>, i1
    tt.return
  }

  tt.func @tma_scatter_rejects_columns_smaller_than_cta_split(%desc: !tt.tensordesc<1x8xf32, #shared>, %src: !ttg.memdesc<8x8xf32, #shared, #smem, mutable>, %indices: tensor<8xi32, #offsets>, %y: i32) {
    // expected-error @below {{TMA shared-memory shape must cover every CTA split: dimension 1 has size 8 but 16 CTA splits}}
    ttng.async_tma_scatter %desc[%indices, %y] %src : !tt.tensordesc<1x8xf32, #shared>, tensor<8xi32, #offsets>, i32, !ttg.memdesc<8x8xf32, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#tma_split_rows = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16, CGALayout = [[1, 0]]}>
#tma_broadcast = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16, CGALayout = [[0, 0]]}>
#tma_offsets_parent = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[1, 0]]}>
#tma_offsets = #ttg.slice<{dim = 1, parent = #tma_offsets_parent}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tma_load_subview_covers_cta_split(%desc: !tt.tensordesc<2x64xf16, #tma_split_rows>, %alloc: !ttg.memdesc<128x64xf16, #tma_split_rows, #ttg.shared_memory, mutable>, %bar: !ttg.memdesc<2xi64, #barrier, #ttg.shared_memory, mutable>, %x: i32, %pred: i1) {
    %view = ttg.memdesc_subslice %alloc [0, 0] : !ttg.memdesc<128x64xf16, #tma_split_rows, #ttg.shared_memory, mutable> -> !ttg.memdesc<2x64xf16, #tma_split_rows, #ttg.shared_memory, mutable, 128x64>
    ttng.async_tma_copy_global_to_local %desc[%x, %x] %view, %bar, %pred : !tt.tensordesc<2x64xf16, #tma_split_rows>, !ttg.memdesc<2xi64, #barrier, #ttg.shared_memory, mutable> -> !ttg.memdesc<2x64xf16, #tma_split_rows, #ttg.shared_memory, mutable, 128x64>
    tt.return
  }

  tt.func @tma_load_broadcast_single_row(%desc: !tt.tensordesc<1x64xf16, #tma_broadcast>, %dst: !ttg.memdesc<1x64xf16, #tma_broadcast, #ttg.shared_memory, mutable>, %bar: !ttg.memdesc<2xi64, #barrier, #ttg.shared_memory, mutable>, %x: i32, %pred: i1) {
    ttng.async_tma_copy_global_to_local %desc[%x, %x] %dst, %bar, %pred : !tt.tensordesc<1x64xf16, #tma_broadcast>, !ttg.memdesc<2xi64, #barrier, #ttg.shared_memory, mutable> -> !ttg.memdesc<1x64xf16, #tma_broadcast, #ttg.shared_memory, mutable>
    tt.return
  }

  tt.func @tma_gather_single_row_descriptor(%desc: !tt.tensordesc<1x64xf16, #tma_split_rows>, %mem: !ttg.memdesc<32x64xf16, #tma_split_rows, #ttg.shared_memory, mutable>, %bar: !ttg.memdesc<2xi64, #barrier, #ttg.shared_memory, mutable>, %indices: tensor<32xi32, #tma_offsets>, %y: i32, %pred: i1) {
    ttng.async_tma_gather %desc[%indices, %y] %mem, %bar, %pred : !tt.tensordesc<1x64xf16, #tma_split_rows>, tensor<32xi32, #tma_offsets>, i32, !ttg.memdesc<2xi64, #barrier, #ttg.shared_memory, mutable>, !ttg.memdesc<32x64xf16, #tma_split_rows, #ttg.shared_memory, mutable>, i1
    tt.return
  }
}

// -----

#tma_rank3 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, rank = 3}>
#tma_rank2 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#tma_rank3_i32 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32, rank = 3}>
#tma_rank2_i32 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tma_load_rejects_merged_leading_dims(%desc: !tt.tensordesc<2x128x64xf16, #tma_rank3>, %dst: !ttg.memdesc<256x64xf16, #tma_rank2, #smem, mutable>, %bar: !ttg.memdesc<1xi64, #barrier, #smem, mutable>, %x: i32, %pred: i1) {
    // expected-error @below {{descriptor block shape [2, 128, 64] and tensor shape [256, 64] must match up to leading unit dimensions}}
    ttng.async_tma_copy_global_to_local %desc[%x, %x, %x] %dst, %bar, %pred : !tt.tensordesc<2x128x64xf16, #tma_rank3>, !ttg.memdesc<1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<256x64xf16, #tma_rank2, #smem, mutable>
    tt.return
  }

  tt.func @tma_store_rejects_merged_leading_dims(%desc: !tt.tensordesc<2x128x64xf16, #tma_rank3>, %src: !ttg.memdesc<256x64xf16, #tma_rank2, #smem, mutable>, %x: i32) {
    // expected-error @below {{descriptor block shape [2, 128, 64] and tensor shape [256, 64] must match up to leading unit dimensions}}
    ttng.async_tma_copy_local_to_global %desc[%x, %x, %x] %src : !tt.tensordesc<2x128x64xf16, #tma_rank3>, !ttg.memdesc<256x64xf16, #tma_rank2, #smem, mutable>
    tt.return
  }

  tt.func @tma_reduce_rejects_merged_leading_dims(%desc: !tt.tensordesc<2x128x32xi32, #tma_rank3_i32>, %src: !ttg.memdesc<256x32xi32, #tma_rank2_i32, #smem, mutable>, %x: i32) {
    // expected-error @below {{descriptor block shape [2, 128, 32] and tensor shape [256, 32] must match up to leading unit dimensions}}
    ttng.async_tma_reduce add, %desc[%x, %x, %x] %src : !tt.tensordesc<2x128x32xi32, #tma_rank3_i32>, !ttg.memdesc<256x32xi32, #tma_rank2_i32, #smem, mutable>
    tt.return
  }

  tt.func @tma_load_drops_leading_unit_dim(%desc: !tt.tensordesc<1x256x64xf16, #tma_rank3>, %dst: !ttg.memdesc<256x64xf16, #tma_rank2, #smem, mutable>, %bar: !ttg.memdesc<1xi64, #barrier, #smem, mutable>, %x: i32, %pred: i1) {
    ttng.async_tma_copy_global_to_local %desc[%x, %x, %x] %dst, %bar, %pred : !tt.tensordesc<1x256x64xf16, #tma_rank3>, !ttg.memdesc<1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<256x64xf16, #tma_rank2, #smem, mutable>
    tt.return
  }
}

// -----

#padded = #ttg.padded_shared<[1:+1] {order = [0], shape = [2]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @clc_load_result_padded(%result: !ttg.memdesc<2xi64, #padded, #smem>) {
    // expected-error @below {{CLC result buffer must have a contiguous shared-memory layout}}
    %0 = ttng.clc_load_result %result : !ttg.memdesc<2xi64, #padded, #smem> -> i128
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 1, partitionDim = 0, partitionLayout = #shared}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @clc_try_cancel_partitioned(%result: !ttg.memdesc<2xi64, #partitioned, #smem>, %barrier: !ttg.memdesc<1xi64, #shared, #smem>) {
    // expected-error @below {{CLC result buffer must have a contiguous shared-memory layout}}
    ttng.clc_try_cancel %result, %barrier : !ttg.memdesc<2xi64, #partitioned, #smem>, !ttg.memdesc<1xi64, #shared, #smem>
    tt.return
  }
}

// -----

#padded = #ttg.padded_shared<[1:+1] {order = [0], shape = [1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @async_copy_mbarrier_arrive_padded(%barrier: !ttg.memdesc<1xi64, #padded, #smem>) {
    // expected-error @below {{barrier must have a contiguous shared-memory layout}}
    ttng.async_copy_mbarrier_arrive %barrier : !ttg.memdesc<1xi64, #padded, #smem>
    tt.return
  }
}

// -----

#linear = #ttg.shared_linear<{offset = [[1]], block = [[0]]}, alignment = 16>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @init_barrier_shared_linear(%barrier: !ttg.memdesc<2xi64, #linear, #smem>) {
    // expected-error @below {{barrier must have a contiguous shared-memory layout}}
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<2xi64, #linear, #smem>
    tt.return
  }
  tt.func @clc_load_result_shared_linear(%result: !ttg.memdesc<2xi64, #linear, #smem>) {
    // expected-error @below {{CLC result buffer must have a contiguous shared-memory layout}}
    %0 = ttng.clc_load_result %result : !ttg.memdesc<2xi64, #linear, #smem> -> i128
    tt.return
  }
}

// -----

#vec = #ttg.swizzled_shared<{vec = 2, perPhase = 1, maxPhase = 1, order = [0]}>
#perPhase = #ttg.swizzled_shared<{vec = 1, perPhase = 2, maxPhase = 1, order = [0]}>
#maxPhase = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 2, order = [0]}>
#scalar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = []}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @init_barrier_nonunit_vec(%barrier: !ttg.memdesc<1xi64, #vec, #smem>) {
    // expected-error @below {{barrier must have a contiguous shared-memory layout}}
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<1xi64, #vec, #smem>
    tt.return
  }
  tt.func @clc_load_result_nonunit_per_phase(%result: !ttg.memdesc<2xi64, #perPhase, #smem>) {
    // expected-error @below {{CLC result buffer must have a contiguous shared-memory layout}}
    %0 = ttng.clc_load_result %result : !ttg.memdesc<2xi64, #perPhase, #smem> -> i128
    tt.return
  }
  tt.func @init_barrier_nonunit_max_phase(%barrier: !ttg.memdesc<1xi64, #maxPhase, #smem>) {
    // expected-error @below {{barrier must have a contiguous shared-memory layout}}
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<1xi64, #maxPhase, #smem>
    tt.return
  }
  tt.func @init_barrier_scalar_layout(%barrier: !ttg.memdesc<1xi64, #scalar, #smem>) {
    // expected-error @below {{barrier must have a contiguous shared-memory layout}}
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<1xi64, #scalar, #smem>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0], [1]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @init_barrier_interleaved_cta_broadcast(%barrier: !ttg.memdesc<2xi64, #shared, #smem>) {
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<2xi64, #shared, #smem>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @clc_load_result_subview(%alloc: !ttg.memdesc<4xi64, #shared, #smem>) {
    %view = ttg.memdesc_subslice %alloc [2] : !ttg.memdesc<4xi64, #shared, #smem> -> !ttg.memdesc<2xi64, #shared, #smem, 4>
    // expected-error @below {{CLC result buffer must have a contiguous shared-memory layout without subviews}}
    %0 = ttng.clc_load_result %view : !ttg.memdesc<2xi64, #shared, #smem, 4> -> i128
    tt.return
  }
  tt.func @init_barrier_subview(%alloc: !ttg.memdesc<2xi64, #shared, #smem>) {
    %view = ttg.memdesc_subslice %alloc [1] : !ttg.memdesc<2xi64, #shared, #smem> -> !ttg.memdesc<1xi64, #shared, #smem, 2>
    // expected-error @below {{barrier must have a contiguous shared-memory layout without subviews}}
    ttng.init_barrier %view, 1 : !ttg.memdesc<1xi64, #shared, #smem, 2>
    tt.return
  }
}

// -----

#tma_cache_shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#tma_cache_bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!tma_cache_desc = !tt.tensordesc<16x64xf16, #tma_cache_shared>
!tma_cache_dst = !ttg.memdesc<16x64xf16, #tma_cache_shared, #ttg.shared_memory, mutable>
!tma_cache_mbar = !ttg.memdesc<1xi64, #tma_cache_bar, #ttg.shared_memory, mutable>

tt.func @tma_cache_invalid(%desc: !tma_cache_desc, %dst: !tma_cache_dst, %bar: !tma_cache_mbar, %pred: i1, %coord: i32) {
  // expected-error @below {{TMA operations do not support cache modifiers}}
  ttng.async_tma_copy_global_to_local %desc[%coord, %coord] %dst, %bar, %pred {cachePolicy = #tt.cache_policy<cache_modifier = cg, eviction_policy = evict_normal>} : !tma_cache_desc, !tma_cache_mbar -> !tma_cache_dst
  tt.return
}

// -----

#tma_cache_shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#tma_cache_bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!tma_cache_desc = !tt.tensordesc<16x64xf16, #tma_cache_shared>
!tma_cache_dst = !ttg.memdesc<16x64xf16, #tma_cache_shared, #ttg.shared_memory, mutable>
!tma_cache_mbar = !ttg.memdesc<1xi64, #tma_cache_bar, #ttg.shared_memory, mutable>

tt.func @tma_cache_invalid(%desc: !tma_cache_desc, %dst: !tma_cache_dst, %bar: !tma_cache_mbar, %pred: i1, %coord: i32) {
  // expected-error @below {{TMA operations do not support cache modifiers}}
  ttng.async_tma_copy_global_to_local %desc[%coord, %coord] %dst, %bar, %pred {cachePolicy = #ttng.cache_policy<cache_modifier = cg>} : !tma_cache_desc, !tma_cache_mbar -> !tma_cache_dst
  tt.return
}

// -----

#tma_cache_shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#tma_cache_bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!tma_cache_desc = !tt.tensordesc<16x64xf16, #tma_cache_shared>
!tma_cache_dst = !ttg.memdesc<16x64xf16, #tma_cache_shared, #ttg.shared_memory, mutable>
!tma_cache_mbar = !ttg.memdesc<1xi64, #tma_cache_bar, #ttg.shared_memory, mutable>

tt.func @tma_cache_invalid(%desc: !tma_cache_desc, %dst: !tma_cache_dst, %bar: !tma_cache_mbar, %pred: i1, %coord: i32) {
  // expected-error @below {{TMA operations do not support L1 eviction policies}}
  ttng.async_tma_copy_global_to_local %desc[%coord, %coord] %dst, %bar, %pred {cachePolicy = #ttng.cache_policy<l1 = evict_first>} : !tma_cache_desc, !tma_cache_mbar -> !tma_cache_dst
  tt.return
}

// -----

#tma_cache_shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#tma_cache_bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!tma_cache_desc = !tt.tensordesc<16x64xf16, #tma_cache_shared>
!tma_cache_dst = !ttg.memdesc<16x64xf16, #tma_cache_shared, #ttg.shared_memory, mutable>
!tma_cache_mbar = !ttg.memdesc<1xi64, #tma_cache_bar, #ttg.shared_memory, mutable>

tt.func @tma_cache_invalid(%desc: !tma_cache_desc, %dst: !tma_cache_dst, %bar: !tma_cache_mbar, %pred: i1, %coord: i32) {
  // expected-error @below {{TMA operations do not support L2 prefetch size}}
  ttng.async_tma_copy_global_to_local %desc[%coord, %coord] %dst, %bar, %pred {cachePolicy = #ttng.cache_policy<l2_prefetch_size = 128 : i32>} : !tma_cache_desc, !tma_cache_mbar -> !tma_cache_dst
  tt.return
}

// -----

#tma_cache_shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#tma_cache_bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!tma_cache_desc = !tt.tensordesc<16x64xf16, #tma_cache_shared>
!tma_cache_dst = !ttg.memdesc<16x64xf16, #tma_cache_shared, #ttg.shared_memory, mutable>
!tma_cache_mbar = !ttg.memdesc<1xi64, #tma_cache_bar, #ttg.shared_memory, mutable>

tt.func @tma_cache_invalid(%desc: !tma_cache_desc, %dst: !tma_cache_dst, %bar: !tma_cache_mbar, %pred: i1, %coord: i32) {
  // expected-error @below {{unsupported TMA cache policy attribute}}
  ttng.async_tma_copy_global_to_local %desc[%coord, %coord] %dst, %bar, %pred {cachePolicy = "evict_first"} : !tma_cache_desc, !tma_cache_mbar -> !tma_cache_dst
  tt.return
}

// -----

#tma_cache_shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#tma_cache_bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!tma_cache_desc = !tt.tensordesc<16x64xf16, #tma_cache_shared>
!tma_cache_dst = !ttg.memdesc<16x64xf16, #tma_cache_shared, #ttg.shared_memory, mutable>
!tma_cache_mbar = !ttg.memdesc<1xi64, #tma_cache_bar, #ttg.shared_memory, mutable>

tt.func @tma_cache_invalid(%desc: !tma_cache_desc, %dst: !tma_cache_dst, %bar: !tma_cache_mbar, %pred: i1, %coord: i32) {
  // expected-error @below {{volatile TMA loads are not supported}}
  ttng.async_tma_copy_global_to_local %desc[%coord, %coord] %dst, %bar, %pred {isVolatile = true} : !tma_cache_desc, !tma_cache_mbar -> !tma_cache_dst
  tt.return
}

// -----

#tma_cache_shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#tma_cache_bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!tma_cache_desc = !tt.tensordesc<16x64xf16, #tma_cache_shared>
!tma_cache_dst = !ttg.memdesc<16x64xf16, #tma_cache_shared, #ttg.shared_memory, mutable>
!tma_cache_mbar = !ttg.memdesc<1xi64, #tma_cache_bar, #ttg.shared_memory, mutable>

tt.func @tma_cache_invalid(%desc: !tma_cache_desc, %dst: !tma_cache_dst, %bar: !tma_cache_mbar, %pred: i1, %coord: i32) {
  // expected-error @below {{use cachePolicy instead of legacy cache/evict attributes}}
  ttng.async_tma_copy_global_to_local %desc[%coord, %coord] %dst, %bar, %pred {evict = 1 : i32} : !tma_cache_desc, !tma_cache_mbar -> !tma_cache_dst
  tt.return
}

// -----

#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [1, 0]}>
#smem = #ttg.shared_memory
!tma_cache_desc = !tt.tensordesc<16x64xf16, #shared1>
!tma_cache_dst = !ttg.memdesc<16x64xf16, #shared1, #smem, mutable>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
tt.func @tma_cache_invalid_gather(%desc: !tt.tensordesc<1x128xbf16, #shared1>, %dst: !ttg.memdesc<32x128xbf16, #shared1, #smem, mutable>, %bar: !ttg.memdesc<1xi64, #shared, #smem, mutable>, %indices: tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>, %coord: i32, %pred: i1) {
  // expected-error @below {{TMA operations do not support L1 eviction policies}}
  ttng.async_tma_gather %desc[%indices, %coord] %dst, %bar, %pred {cachePolicy = #ttng.cache_policy<l1 = evict_first>} : !tt.tensordesc<1x128xbf16, #shared1>, tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>, i32, !ttg.memdesc<1xi64, #shared, #smem, mutable>, !ttg.memdesc<32x128xbf16, #shared1, #smem, mutable>, i1
  tt.return
}
}

// -----

#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [1, 0]}>
#smem = #ttg.shared_memory
!tma_cache_desc = !tt.tensordesc<16x64xf16, #shared1>
!tma_cache_dst = !ttg.memdesc<16x64xf16, #shared1, #smem, mutable>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
tt.func @tma_cache_invalid_scatter(%desc: !tt.tensordesc<1x128xbf16, #shared1>, %dst: !ttg.memdesc<32x128xbf16, #shared1, #smem, mutable>, %indices: tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>, %coord: i32) {
  // expected-error @below {{TMA operations do not support L2 prefetch size}}
  ttng.async_tma_scatter %desc[%indices, %coord] %dst {cachePolicy = #ttng.cache_policy<l2_prefetch_size = 128 : i32>} : !tt.tensordesc<1x128xbf16, #shared1>, tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>, i32, !ttg.memdesc<32x128xbf16, #shared1, #smem, mutable>
  tt.return
}
}

// -----

#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [1, 0]}>
#smem = #ttg.shared_memory
!tma_cache_desc = !tt.tensordesc<16x64xf16, #shared1>
!tma_cache_dst = !ttg.memdesc<16x64xf16, #shared1, #smem, mutable>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
tt.func @tma_cache_invalid_store(%desc: !tma_cache_desc, %dst: !tma_cache_dst, %coord: i32) {
  // expected-error @below {{TMA operations do not support cache modifiers}}
  ttng.async_tma_copy_local_to_global %desc[%coord, %coord] %dst {cachePolicy = #tt.cache_policy<cache_modifier = cg, eviction_policy = evict_normal>} : !tma_cache_desc, !tma_cache_dst
  tt.return
}
}

// -----

#fp6 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 8, padding = "b6p2x16"}>
#bytes = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 8}>
!desc = !tt.tensordesc<1x64xui8, #fp6>
!src = !ttg.memdesc<1x64xi8, #bytes, #ttg.shared_memory>
tt.func @fp6_tma_store_box_width(%desc: !desc, %coord: i32, %src: !src) {
  // expected-error @below {{TMA descriptor and shared memory packing must match}}
  ttng.async_tma_copy_local_to_global %desc[%coord, %coord] %src : !desc, !src
  tt.return
}

// -----

#fp6 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 8, padding = "b6x16_p32"}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!desc = !tt.tensordesc<2x64xui8, #fp6>
!dst = !ttg.memdesc<2x64xi8, #fp6, #ttg.shared_memory, mutable>
!mbar = !ttg.memdesc<1xi64, #bar, #ttg.shared_memory, mutable>
module attributes {ttg.target = "cuda:103"} {
  tt.func @fp6_load_box64(%desc: !desc, %coord: i32, %dst: !dst, %bar: !mbar, %pred: i1) {
    // expected-error @below {{64-value FP6 TMA requires a matching unswizzled rank-2 to rank-5 store}}
    ttng.async_tma_copy_global_to_local %desc[%coord, %coord] %dst, %bar, %pred : !desc, !mbar -> !dst
    tt.return
  }
}

// -----

#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
  tt.func @early_a_release_requires_rubin(%bar: !ttg.memdesc<1xi64, #bar, #ttg.shared_memory, mutable>) {
    // expected-error @below {{Early A release requires Rubin}}
    ttng.tc_gen5_commit %bar {early_a_release} : !ttg.memdesc<1xi64, #bar, #ttg.shared_memory, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!bar = !ttg.memdesc<1xi64, #shared, #ttg.shared_memory, mutable>
!dst = !ttg.memdesc<16xi32, #shared, #ttg.shared_memory, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  tt.func @bulk_unaligned_count(%src: !tt.ptr<i32>, %dst: !dst, %bar: !bar, %pred: i1) {
    // expected-error @below {{total byte count must be a positive multiple of 16 times the number of distinct CTA tiles}}
    ttng.async_bulk_copy_global_to_local %src, %dst, 17, %bar, %pred : !tt.ptr<i32>, !dst, !bar
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!bar = !ttg.memdesc<1xi64, #shared, #ttg.shared_memory, mutable>
!dst = !ttg.memdesc<16xi32, #shared, #ttg.shared_memory, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  tt.func @bulk_oversized_count(%src: !tt.ptr<i32>, %dst: !dst, %bar: !bar, %pred: i1) {
    // expected-error @below {{total byte count exceeds the destination view capacity}}
    ttng.async_bulk_copy_global_to_local %src, %dst, 80, %bar, %pred : !tt.ptr<i32>, !dst, !bar
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!bar = !ttg.memdesc<1xi64, #shared, #ttg.shared_memory, mutable>
!dst = !ttg.memdesc<16xi32, #shared, #ttg.shared_memory, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  tt.func @bulk_zero_count(%src: !tt.ptr<i32>, %dst: !dst, %bar: !bar, %pred: i1) {
    // expected-error @below {{total byte count must be a positive multiple of 16 times the number of distinct CTA tiles}}
    ttng.async_bulk_copy_global_to_local %src, %dst, 0, %bar, %pred : !tt.ptr<i32>, !dst, !bar
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#bar_layout = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!dst = !ttg.memdesc<16x16xi32, #shared, #ttg.shared_memory, mutable, 16x32>
!bar = !ttg.memdesc<1xi64, #bar_layout, #ttg.shared_memory, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @bulk_strided_view(%src: !tt.ptr<i32>, %dst: !dst, %bar: !bar, %pred: i1) {
    // expected-error @below {{destination view must be contiguous in physical shared memory}}
    ttng.async_bulk_copy_global_to_local %src, %dst, 16, %bar, %pred : !tt.ptr<i32>, !dst, !bar
    tt.return
  }
}

// -----

#shared = #ttg.padded_shared<[16:+4] {offset = [[1], [2], [4], [8], [16], [32]], block = []}>
#bar_layout = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!dst = !ttg.memdesc<64xi32, #shared, #ttg.shared_memory, mutable>
!bar = !ttg.memdesc<1xi64, #bar_layout, #ttg.shared_memory, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @bulk_padded_view(%src: !tt.ptr<i32>, %dst: !dst, %bar: !bar, %pred: i1) {
    // expected-error @below {{does not support padded shared-memory layouts}}
    ttng.async_bulk_copy_global_to_local %src, %dst, 16, %bar, %pred : !tt.ptr<i32>, !dst, !bar
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
!dst = !ttg.memdesc<256xi32, #shared, #ttg.shared_memory, mutable>
!bar = !ttg.memdesc<2xi64, #shared, #ttg.shared_memory, mutable>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @bulk_total_capacity(%src: !tt.ptr<i32>, %dst: !dst, %bar: !bar, %pred: i1) {
    // expected-error @below {{total byte count exceeds the destination view capacity}}
    ttng.async_bulk_copy_global_to_local %src, %dst, 1056, %bar, %pred : !tt.ptr<i32>, !dst, !bar
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
!dst = !ttg.memdesc<128xi32, #shared, #ttg.shared_memory, mutable>
!bar = !ttg.memdesc<1xi64, #shared, #ttg.shared_memory, mutable>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @bulk_shared_completion_barrier(%src: !tt.ptr<i32>, %dst: !dst, %bar: !bar, %pred: i1) {
    // expected-error @below {{requires a separate completion barrier in each CTA}}
    ttng.async_bulk_copy_global_to_local %src, %dst, 512, %bar, %pred : !tt.ptr<i32>, !dst, !bar
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
!dst = !ttg.memdesc<256xi32, #shared, #ttg.shared_memory, mutable>
!bar = !ttg.memdesc<2xi64, #shared, #ttg.shared_memory, mutable>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @bulk_unaligned_per_cta_count(%src: !tt.ptr<i32>, %dst: !dst, %bar: !bar, %pred: i1) {
    // A total aligned to 16 bytes is insufficient: each CTA would copy 24.
    // expected-error @below {{total byte count must be a positive multiple of 16 times the number of distinct CTA tiles}}
    ttng.async_bulk_copy_global_to_local %src, %dst, 48, %bar, %pred : !tt.ptr<i32>, !dst, !bar
    tt.return
  }
  tt.func @bulk_partial_total_count(%src: !tt.ptr<i32>, %dst: !dst, %bar: !bar, %pred: i1) {
    // Aligned partial copies are unsupported when the destination spans CTAs.
    // expected-error @below {{multi-CTA copies must fill the entire destination view}}
    ttng.async_bulk_copy_global_to_local %src, %dst, 768, %bar, %pred : !tt.ptr<i32>, !dst, !bar
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#bar_layout = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
!dst = !ttg.memdesc<128xi32, #shared, #ttg.shared_memory, mutable>
!bar = !ttg.memdesc<2xi64, #bar_layout, #ttg.shared_memory, mutable>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @bulk_partial_replicated_count(%src: !tt.ptr<i32>, %dst: !dst, %bar: !bar, %pred: i1) {
    // Replicated destinations also require a full-view copy.
    // expected-error @below {{multi-CTA copies must fill the entire destination view}}
    ttng.async_bulk_copy_global_to_local %src, %dst, 48, %bar, %pred : !tt.ptr<i32>, !dst, !bar
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
!dst = !ttg.memdesc<128xi32, #shared, #ttg.shared_memory, mutable, 256>
!bar = !ttg.memdesc<2xi64, #shared, #ttg.shared_memory, mutable>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @bulk_cross_cta_view(%src: !tt.ptr<i32>, %dst: !dst, %bar: !bar, %pred: i1) {
    // expected-error @below {{destination view must not slice across CTAs}}
    ttng.async_bulk_copy_global_to_local %src, %dst, 32, %bar, %pred : !tt.ptr<i32>, !dst, !bar
    tt.return
  }
}

// -----

#shared = #ttg.shared_linear<{offset = [[1], [2], [4], [8]], block = []}, alignment = 8>
#bar_layout = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!dst = !ttg.memdesc<16xi32, #shared, #ttg.shared_memory, mutable>
!bar = !ttg.memdesc<1xi64, #bar_layout, #ttg.shared_memory, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @bulk_unaligned_layout(%src: !tt.ptr<i32>, %dst: !dst, %bar: !bar, %pred: i1) {
    // expected-error @below {{destination layout must guarantee 16-byte alignment}}
    ttng.async_bulk_copy_global_to_local %src, %dst, 16, %bar, %pred : !tt.ptr<i32>, !dst, !bar
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#bar_layout = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!dst = !ttg.memdesc<16x16xi32, #shared, #ttg.shared_memory, mutable, 16x32>
!bar = !ttg.memdesc<1xi64, #bar_layout, #ttg.shared_memory, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @bulk_swizzled_view_with_holes(%src: !tt.ptr<i32>, %dst: !dst, %bar: !bar, %pred: i1) {
    // expected-error @below {{destination view must be contiguous in physical shared memory}}
    ttng.async_bulk_copy_global_to_local %src, %dst, 16, %bar, %pred : !tt.ptr<i32>, !dst, !bar
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
!src = !ttg.memdesc<16x16xi32, #shared, #ttg.shared_memory, mutable, 16x32>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @bulk_store_strided_view(%ptr: !tt.ptr<i32>, %smem: !src, %pred: i1) {
    // expected-error @below {{source view must be contiguous in physical shared memory}}
    ttng.async_bulk_copy_local_to_global %ptr, %smem, 16, %pred : !tt.ptr<i32>, !src
    tt.return
  }
}

// -----

#shared = #ttg.padded_shared<[16:+4] {offset = [[1], [2], [4], [8], [16], [32]], block = []}>
!src = !ttg.memdesc<64xi32, #shared, #ttg.shared_memory, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @bulk_store_padded_view(%ptr: !tt.ptr<i32>, %smem: !src, %pred: i1) {
    // expected-error @below {{does not support padded shared-memory layouts}}
    ttng.async_bulk_copy_local_to_global %ptr, %smem, 16, %pred : !tt.ptr<i32>, !src
    tt.return
  }
}

// -----

#s = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 8}>
#t = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
!a = !ttg.memdesc<128x32xf8E4M3FN, #s, #ttg.shared_memory>
!b = !ttg.memdesc<64x128xf8E4M3FN, #s, #ttg.shared_memory>
!d = !ttg.memdesc<128x128xf32, #t, #ttng.tensor_memory, mutable>
!e = !ttg.memdesc<128x1xi32, #t, #ttng.tensor_memory, 128x2>
module attributes {ttg.target = "cuda:103", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @short_sparsity_metadata_subview(%a: !a, %b: !b, %d: !d, %e: !e, %pred: i1) {
    // expected-error @below {{sparsity metadata must be a packed 128x2 i32 TMEM tile}}
    ttng.tc_gen5_mma %a, %b, %d, %pred, %pred sparsity_metadata %e : !e {is_async} : !a, !b, !d
    tt.return
  }
}

// -----

#s = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 8}>
#t = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
!full_a = !ttg.memdesc<128x64xf8E4M3FN, #s, #ttg.shared_memory>
!b = !ttg.memdesc<64x128xf8E4M3FN, #s, #ttg.shared_memory>
!d = !ttg.memdesc<128x128xf32, #t, #ttng.tensor_memory, mutable>
!e = !ttg.memdesc<128x2xi32, #t, #ttng.tensor_memory>
module attributes {ttg.target = "cuda:103", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @sparse_mma_requires_compressed_a(%a: !full_a, %b: !b, %d: !d, %e: !e, %pred: i1) {
    // expected-error @below {{expected the last dimension of the first operand}}
    ttng.tc_gen5_mma %a, %b, %d, %pred, %pred sparsity_metadata %e : !e {is_async} : !full_a, !b, !d
    tt.return
  }
}

// -----

#s = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16}>
#t = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
!a = !ttg.memdesc<128x16xf16, #s, #ttg.shared_memory>
!b = !ttg.memdesc<32x128xf16, #s, #ttg.shared_memory>
!d = !ttg.memdesc<128x128xf32, #t, #ttng.tensor_memory, mutable>
module attributes {ttg.target = "cuda:103", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @compressed_mma_requires_sparsity_metadata(%a: !a, %b: !b, %d: !d, %pred: i1) {
    // expected-error @below {{expected the last dimension of the first operand}}
    ttng.tc_gen5_mma %a, %b, %d, %pred, %pred {is_async} : !a, !b, !d
    tt.return
  }
}


// -----

#s = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16}>
#t = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
!a = !ttg.memdesc<128x32xf16, #s, #ttg.shared_memory>
!b = !ttg.memdesc<64x128xf16, #s, #ttg.shared_memory>
!d = !ttg.memdesc<128x128xf32, #t, #ttng.tensor_memory, mutable>
!e = !ttg.memdesc<128x1xi32, #t, #ttng.tensor_memory>
!abf16 = !ttg.memdesc<128x16xbf16, #s, #ttg.shared_memory>
!bbf16 = !ttg.memdesc<32x128xbf16, #s, #ttg.shared_memory>
!e2 = !ttg.memdesc<128x2xi32, #t, #ttng.tensor_memory>
!af16 = !ttg.memdesc<128x16xf16, #s, #ttg.shared_memory>
module attributes {ttg.target = "cuda:103", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @sparse_fp16_wrong_k(%a: !a, %b: !b, %d: !d, %e: !e, %pred: i1) {
    // expected-error @below {{expected the last dimension of the first operand}}
    ttng.tc_gen5_mma %a, %b, %d, %pred, %pred sparsity_metadata %e : !e {is_async} : !a, !b, !d
    tt.return
  }
  tt.func @sparse_mixed_f16_bf16(%a: !af16, %b: !bbf16, %d: !d, %e: !e, %pred: i1) {
    // expected-error @below {{sparse MMA requires matching FP16 or BF16 inputs, or FP8 inputs}}
    ttng.tc_gen5_mma %a, %b, %d, %pred, %pred sparsity_metadata %e : !e {is_async} : !af16, !bbf16, !d
    tt.return
  }
  tt.func @sparse_bf16_wrong_metadata(%a: !abf16, %b: !bbf16, %d: !d, %e: !e2, %pred: i1) {
    // expected-error @below {{sparsity metadata must be a packed 128x1 i32 TMEM tile}}
    ttng.tc_gen5_mma %a, %b, %d, %pred, %pred sparsity_metadata %e : !e2 {is_async} : !abf16, !bbf16, !d
    tt.return
  }
}

// -----

#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 32, 32]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 8}>
#meta = #ttg.linear<{register = [], lane = [[8, 0], [0, 1], [1, 0], [2, 0], [4, 0]], warp = [[16, 0], [32, 0]], block = []}>
!a = !ttg.memdesc<64x32xf8E4M3FN, #shared, #ttg.shared_memory>
!b = !ttg.memdesc<64x32xf8E4M3FN, #shared, #ttg.shared_memory>
module attributes {"ttg.num-warps" = 4 : i32} {
  tt.func @sparse_wgmma_n_major_b(%a: !a, %b: !b, %c: tensor<64x32xf32, #mma>, %e: tensor<64x2xi32, #meta>) {
    // expected-error @below {{sparse FP8 WGMMA requires K-major shared operands}}
    %0 = ttng.warp_group_dot %a, %b, %c sparsity_metadata %e : tensor<64x2xi32, #meta> : !a * !b -> tensor<64x32xf32, #mma>
    tt.return
  }
}

// -----

#s = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 8}>
#fp6 = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8, padding = "b6x16_p32"}>
#t = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
!a = !ttg.memdesc<128x32xf8E4M3FN, #s, #ttg.shared_memory>
!b = !ttg.memdesc<64x128xi8, #fp6, #ttg.shared_memory>
!d = !ttg.memdesc<128x128xf32, #t, #ttng.tensor_memory, mutable>
!e = !ttg.memdesc<128x2xi32, #t, #ttng.tensor_memory>
module attributes {ttg.target = "cuda:103", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @unsupported_sparse_fp6_rhs(%a: !a, %b: !b, %d: !d, %e: !e, %pred: i1) {
    // expected-error @below {{sparse MMA requires matching FP16 or BF16 inputs, or FP8 inputs}}
    ttng.tc_gen5_mma %a, %b, %d, %pred, %pred sparsity_metadata %e : !e {b_type = 2 : i32, is_async} : !a, !b, !d
    tt.return
  }
}

// -----

#a = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 8}>
#b = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 16}>
#padded = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 8, fp4Padded = true}>
#kb = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#t = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
#sf = #ttng.tensor_memory_scales_encoding<>
!a = !ttg.memdesc<128x32xi8, #a, #ttg.shared_memory>
!b = !ttg.memdesc<64x128xi16, #b, #ttg.shared_memory>
!padded = !ttg.memdesc<128x32xi8, #padded, #ttg.shared_memory>
!kb = !ttg.memdesc<64x128xi8, #kb, #ttg.shared_memory>
#m64 = #ttng.tensor_memory_encoding<blockM = 64, blockN = 32, colStride = 1>
#stride4 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 32, colStride = 4>
!m64 = !ttg.memdesc<128x32xi8, #m64, #ttng.tensor_memory>
!stride4 = !ttg.memdesc<128x32xi8, #stride4, #ttng.tensor_memory>
#n4 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 4, colStride = 1>
!subview = !ttg.memdesc<128x32xi8, #n4, #ttng.tensor_memory, 256x32>
!d = !ttg.memdesc<128x128xf32, #t, #ttng.tensor_memory, mutable>
!e = !ttg.memdesc<128x2xi32, #t, #ttng.tensor_memory>
!d16 = !ttg.memdesc<128x128xf16, #t, #ttng.tensor_memory, mutable>
#n32 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 32, colStride = 1>
!d32 = !ttg.memdesc<128x128xf32, #n32, #ttng.tensor_memory, mutable, 256x128>
!scale = !ttg.memdesc<128x4xf8E4M3FN, #sf, #ttng.tensor_memory>
module attributes {ttg.target = "cuda:103", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @sparse_nvfp4_repeated_n32_scale_tiles(%a: !a, %b: !kb, %d: !d32, %s: !scale, %e: !e, %p: i1) {
    // expected-error @below {{repeated sparse NVFP4 instructions require N >= 64 for B scales}}
    ttng.tc_gen5_mma_scaled %a, %b, %d, %s, %s, %p, %p lhs = e2m1 rhs = e2m1 sparsity_metadata %e : !e {is_async} : !a, !kb, !d32, !scale, !scale
    tt.return
  }
  tt.func @sparse_nvfp4_f16_accumulator(%a: !a, %b: !kb, %d: !d16, %s: !scale, %e: !e, %p: i1) {
    // expected-error @below {{sparse NVFP4 requires an f32 accumulator}}
    ttng.tc_gen5_mma_scaled %a, %b, %d, %s, %s, %p, %p lhs = e2m1 rhs = e2m1 sparsity_metadata %e : !e {is_async} : !a, !kb, !d16, !scale, !scale
    tt.return
  }
  tt.func @sparse_nvfp4_wide_storage(%a: !a, %b: !b, %d: !d, %s: !scale, %e: !e, %p: i1) {
    // expected-error @below {{sparse NVFP4 requires packed byte operands}}
    ttng.tc_gen5_mma_scaled %a, %b, %d, %s, %s, %p, %p lhs = e2m1 rhs = e2m1 sparsity_metadata %e : !e {is_async} : !a, !b, !d, !scale, !scale
    tt.return
  }
  tt.func @sparse_nvfp4_padded_shared_operand(%a: !padded, %b: !kb, %d: !d, %s: !scale, %e: !e, %p: i1) {
    // expected-error @below {{sparse NVFP4 requires unpadded shared operands}}
    ttng.tc_gen5_mma_scaled %a, %b, %d, %s, %s, %p, %p lhs = e2m1 rhs = e2m1 sparsity_metadata %e : !e {is_async} : !padded, !kb, !d, !scale, !scale
    tt.return
  }
  tt.func @sparse_nvfp4_interleaved_tmem_a(%a: !m64, %b: !kb, %d: !d, %s: !scale, %e: !e, %p: i1) {
    // expected-error @below {{requires compatible TMEM row layouts for the LHS and accumulator}}
    ttng.tc_gen5_mma_scaled %a, %b, %d, %s, %s, %p, %p lhs = e2m1 rhs = e2m1 sparsity_metadata %e : !e {is_async} : !m64, !kb, !d, !scale, !scale
    tt.return
  }
  tt.func @sparse_nvfp4_noncontiguous_tmem_subview(%a: !subview, %b: !kb, %d: !d, %s: !scale, %e: !e, %p: i1) {
    // expected-error @below {{sparse MMA requires packed 128-row TMEM storage for A}}
    ttng.tc_gen5_mma_scaled %a, %b, %d, %s, %s, %p, %p lhs = e2m1 rhs = e2m1 sparsity_metadata %e : !e {is_async} : !subview, !kb, !d, !scale, !scale
    tt.return
  }
  tt.func @sparse_nvfp4_strided_tmem_a(%a: !stride4, %b: !kb, %d: !d, %s: !scale, %e: !e, %p: i1) {
    // expected-error @below {{sparse MMA requires packed 128-row TMEM storage for A}}
    ttng.tc_gen5_mma_scaled %a, %b, %d, %s, %s, %p, %p lhs = e2m1 rhs = e2m1 sparsity_metadata %e : !e {is_async} : !stride4, !kb, !d, !scale, !scale
    tt.return
  }
}
