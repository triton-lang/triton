#include "PatternTritonGPUOpToLLVM.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace mlir::triton;

namespace {

// Build the straight-line permutation once per operation. Expanding all the
// bit operations separately for every register is expensive in MLIR and
// LLVM. Emit each block on one line. LLVM advances the source location
// for each newline in inline PTX, attributing generated instructions to
// unrelated lines of the kernel.
//
// Keep the sign splice bitwise too. A floating-point abs introduced
// by InstCombine can canonicalize signaling NaNs on NVIDIA GPUs.
std::string buildWordMix(const FpSanMix &mix) {
  unsigned width = mix.width;
  uint32_t one = width == 32 ? 1 : width == 16 ? 0x00010001 : 0x01010101;
  uint32_t magnitude = ((1u << (width - 1)) - 1) * one;
  std::string code;
  llvm::raw_string_ostream os(code);
  os << "{ .reg .b32 x, y, z, s; mov.b32 x, $1; ";

  // Only the low width-1 bits of each product matter. For bytes, place
  // alternating elements in halfwords so the products cannot overlap.
  auto multiply = [&](uint32_t factor) {
    if (width == 32) {
      os << "mul.lo.u32 x, x, " << factor << "; ";
    } else if (width == 16) {
      os << "shr.u32 y, x, 16; "
         << "mul.lo.u32 z, x, " << factor << "; "
         << "mul.lo.u32 y, y, " << factor << "; "
         << "prmt.b32 x, z, y, 0x5410; ";
    } else if (factor == 9) {
      // The forward byte multiplier is 9 modulo 128. Both summands
      // fit in seven bits, so x + (x << 3) cannot carry to the next byte.
      os << "shl.b32 y, x, 3; "
            "and.b32 y, y, 0x78787878; "
            "and.b32 x, x, 0x7f7f7f7f; "
            "add.u32 x, x, y; ";
    } else {
      os << "prmt.b32 y, x, 0, 0x4240; "
            "prmt.b32 z, x, 0, 0x4341; "
         << "mul.lo.u32 y, y, " << factor << "; "
         << "mul.lo.u32 z, z, " << factor << "; "
         << "prmt.b32 x, y, z, 0x6240; ";
    }
  };
  auto signedMultiply = [&](uint32_t factor) {
    if (width == 32) {
      os << "shr.s32 s, $1, 31; "
         << "mad.lo.u32 s, s, " << 2 * factor << ", " << factor << "; "
         << "mul.lo.u32 x, x, s; ";
      return;
    }
    if (width == 16) {
      // Select both signed multipliers in one word. Only the low half
      // of each product survives, so the upper bits of s and x cannot
      // affect the low result. Multiply the upper halves separately.
      uint32_t positive = factor * one;
      uint32_t negative = ((0u - factor) & 0xffffu) * one;
      os << "prmt.b32 s, $1, $1, 0xbb99; "
         << "mov.b32 y, " << negative << "; "
         << "lop3.b32 s, y, " << positive << ", s, 0xe4; "
         << "shr.u32 y, x, 16; shr.u32 z, s, 16; "
         << "mul.lo.u32 x, x, s; mul.lo.u32 y, y, z; "
         << "prmt.b32 x, x, y, 0x5410; ";
      return;
    }
    // Replicate the input sign and conditionally negate x. Clear the
    // high bit of (x ^ s) so adding one cannot carry into another lane.
    os << "prmt.b32 s, $1, $1, 0xba98; "
       << "lop3.b32 x, x, s, " << magnitude << ", 0x28; "
       << "and.b32 s, s, " << one << "; "
       << "add.u32 x, x, s; ";
    multiply(factor);
  };

  if (mix.inverse)
    signedMultiply(mix.mulB);
  else
    multiply(mix.mulA);
  for (unsigned s = mix.shift; s < width - 1; s *= 2) {
    // x ^= (x >> s) & mask. Exclude the sign and neighbouring lanes.
    uint32_t mask = ((1u << (width - 1 - s)) - 1) * one;
    os << "shr.u32 y, x, " << s << "; "
       << "lop3.b32 x, x, y, " << mask << ", 0x78; ";
    if (!mix.inverse)
      break;
  }
  if (mix.inverse)
    multiply(mix.mulA);
  else
    signedMultiply(mix.mulB);
  // Take the magnitude from x and the sign from the original input.
  os << "lop3.b32 $0, x, $1, " << magnitude << ", 0xe4; }";
  return code;
}

} // namespace

void mlir::triton::NVIDIA::mixFpSanWords(ConversionPatternRewriter &rw,
                                         Location loc, const FpSanMix &mix,
                                         MutableArrayRef<Value> words) {
  std::string code = buildWordMix(mix);
  for (Value &word : words)
    word = LLVM::InlineAsmOp::create(
               rw, loc, rw.getI32Type(), ValueRange{word}, code, "=r,r", false,
               false, LLVM::TailCallKind::None, false,
               LLVM::AsmDialectAttr::get(rw.getContext(),
                                         LLVM::AsmDialect::AD_ATT),
               ArrayAttr())
               .getResult(0);
}
