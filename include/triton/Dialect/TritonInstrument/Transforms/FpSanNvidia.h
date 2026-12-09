#ifndef TRITON_DIALECT_TRITONINSTRUMENT_TRANSFORMS_FPSANNVIDIA_H
#define TRITON_DIALECT_TRITONINSTRUMENT_TRANSFORMS_FPSANNVIDIA_H

namespace mlir::triton::instrument {

// Convert one word of signed bytes to two pairs of f16 values. Flip each
// sign bit to bias by 128. The f16 spacing at 1024 is one, so insert the
// biased bytes into the mantissa of 1024 and subtract 1152.
inline constexpr char expandSignedBytesPTX[] =
    "{ "
    ".reg .b32 x, l, h, bias; "
    "xor.b32 x, $2, 0x80808080; "
    "prmt.b32 l, x, 0x64646464, 0x4140; "
    "prmt.b32 h, x, 0x64646464, 0x4342; "
    "mov.b32 bias, 0x64806480; "
    "sub.f16x2 $0, l, bias; "
    "sub.f16x2 $1, h, bias; "
    "}";

// Split two signed words into f16 low and high bytes. Only the high
// byte is signed, so only it needs the sign flip and extra bias.
inline constexpr char splitI16PTX[] = "{ "
                                      ".reg .b32 l, h, bias, signedBias; "
                                      "mov.b32 bias, 0x64006400; "
                                      "mov.b32 signedBias, 0x64806480; "
                                      "prmt.b32 l, $2, 0x64646464, 0x4240; "
                                      "prmt.b32 h, $2, 0x64646464, 0x4341; "
                                      "xor.b32 h, h, 0x00800080; "
                                      "sub.f16x2 $0, l, bias; "
                                      "sub.f16x2 $1, h, signedBias; "
                                      "}";

} // namespace mlir::triton::instrument

#endif
