#ifndef TRITON_DIALECT_TRITONINSTRUMENT_TRANSFORMS_FPSANITIZERUTILS_H_
#define TRITON_DIALECT_TRITONINSTRUMENT_TRANSFORMS_FPSANITIZERUTILS_H_

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Tools/LinearLayout.h"
#include <optional>

// fpsan helpers exposed so backend-specific MMA/float ops outside
// FpSanitizer.cpp can reuse the emulation.
namespace mlir {
namespace triton {
namespace instrument {
namespace fpsan_detail {

namespace ttg = mlir::triton::gpu;

// Tag for unary float ops whose payload is rewritten by fpsanUnaryTagged.
enum class UnaryOpId : uint64_t {
  Exp = 0,
  Log,
  Exp2,
  Log2,
  Cos,
  Sin,
  Sqrt,
  Rsqrt,
  Erf,
  Floor,
  Ceil,
  PreciseSqrt,
  Barrier,
};

constexpr uint64_t getUnaryOpId(UnaryOpId opId) {
  return static_cast<uint64_t>(opId);
}

LogicalResult emitFpSanUnsupported(Operation *op);
LogicalResult emitFpSanCodegenError(Operation *op);
LogicalResult emitFpSanInvariantError(Operation *op);

Operation *createGlobalScratchBarrier(PatternRewriter &rewriter, Location loc,
                                      bool sharedClusterState = false);

std::pair<int64_t, int64_t> getMmaEmulationTileShape(PatternRewriter &rewriter,
                                                     Operation *op, int64_t m,
                                                     int64_t n, int64_t k,
                                                     IntegerType accElem);

ttg::BlockedEncodingAttr getOptimizedBlockedEncoding(PatternRewriter &rewriter,
                                                     ArrayRef<int64_t> shape,
                                                     Type elemType);

Value loadScratchStrided2D(PatternRewriter &rewriter, Location loc, Value base,
                           RankedTensorType tensorTy, int64_t stride1);

// Stores `tensor` (embedded if float) at `base`; (i,j) -> i*stride0 +
// j*stride1.
Operation *storeScratchStrided2D(PatternRewriter &rewriter, Location loc,
                                 Value base, Value tensor,
                                 RankedTensorType tensorTy, int64_t stride0,
                                 int64_t stride1, bool ignoreCTA = false);

// Tiled FMA emulation of A @ B [+ D if useDInt] into dPtr, without scales.
// Strides are in elements, in fpsan's column-major scratch convention (see
// createStoreScratchMemory in TritonInstrument/IR/Utility.h).
std::optional<scf::ForOp> runUnscaledMmaEmulationLoops(
    PatternRewriter &rewriter, Location loc, Value aPtr, Value bPtr, Value dPtr,
    int64_t m, int64_t n, int64_t k, int64_t tileM, int64_t tileN,
    RankedTensorType aTileTy, RankedTensorType bTileTy,
    RankedTensorType accTileTy, ttg::DistributedEncodingTrait accLayout,
    IntegerType accElem, Value useDInt, Value predInt, int64_t aStride,
    int64_t bStride, int64_t dStride, int64_t aRowStride = 1,
    int64_t bRowStride = 1, int64_t dRowStride = 1);

// Scales for the scaled emulation: column-major [M, K/aScaleFactor] and
// [N, K/bScaleFactor], element (row, g) at row + g * {a,b}ScaleStride. A null
// scale ptr leaves that operand unscaled; KPackFactor 2 = two e2m1 per byte.
struct DotScaleConfig {
  Value aScalePtr;
  Value bScalePtr;
  RankedTensorType aScaleTileTy;
  RankedTensorType bScaleTileTy;
  int64_t aScaleStride = 0;
  int64_t bScaleStride = 0;
  int64_t aKPackFactor = 1;
  int64_t bKPackFactor = 1;
  int64_t aScaleFactor = 0;
  int64_t bScaleFactor = 0;
  triton::ScaleDotElemType aElemType;
  triton::ScaleDotElemType bElemType;
  FloatType computeElem;
  const LinearLayout *aScaleOffsets = nullptr;
  const LinearLayout *bScaleOffsets = nullptr;
};

FloatType getDotScaledComputeFloatType(PatternRewriter &rewriter,
                                       triton::ScaleDotElemType aElemType,
                                       triton::ScaleDotElemType bElemType);

// Splits packed e2m1 bytes along `axis` into nibbles (low first), doubling
// that extent in `logicalTy`.
Value unpackPackedFp4Tensor(PatternRewriter &rewriter, Location loc,
                            Value packed, int64_t axis,
                            RankedTensorType logicalTy);

// Scaled variant of runUnscaledMmaEmulationLoops; A/B tile types use the
// stored (packed, for e2m1) element type and K extent.
std::optional<scf::ForOp> runScaledMmaEmulationLoops(
    PatternRewriter &rewriter, Location loc, Value aPtr, Value bPtr, Value dPtr,
    int64_t m, int64_t n, int64_t k, int64_t tileM, int64_t tileN,
    RankedTensorType aTileTy, RankedTensorType bTileTy,
    RankedTensorType accTileTy, ttg::DistributedEncodingTrait accLayout,
    IntegerType accElem, Value useDInt, Value predInt, int64_t aStride,
    int64_t bStride, int64_t dStride, const DotScaleConfig &scale,
    int64_t aRowStride = 1, int64_t bRowStride = 1, int64_t dRowStride = 1);

// Payload-math primitives for backend float ops with no tt/arith/math
// equivalent. embedToInt/unembedToFloat wrap tti.experimental_fpsan_embed/
// _unembed (identity if already int).
Value embedToInt(PatternRewriter &rewriter, Location loc, Value v);
Value unembedToFloat(PatternRewriter &rewriter, Location loc, Value v,
                     Type floatTy);

// Scrambles the payload with a per-`opId` hash tag. Does not preserve
// algebraic identities; use only when no closed form exists.
Value fpsanUnaryTagged(PatternRewriter &rewriter, Location loc, Value input,
                       UnaryOpId opId);

// Closed-form FMA payload: embed(a) * embed(b) + embed(c).
Value fpsanFma(PatternRewriter &rewriter, Location loc, Value a, Value b,
               Value c);

// Closed-form num/den via the modular inverse of den's payload. Compute 1/x
// as fpsanFDiv(one, x) to stay bit-identical to other reciprocal rewrites.
Value fpsanFDiv(PatternRewriter &rewriter, Location loc, Value num, Value den);

// Closed-form exp/exp2/sin/cos payloads preserving exp(a+b)=exp(a)*exp(b)
// etc. Result has the same type as `input`; use castFloatPayloadToType to
// narrow.
Value fpsanExp(PatternRewriter &rewriter, Location loc, Value input);
Value fpsanExp2(PatternRewriter &rewriter, Location loc, Value input);
Value fpsanSin(PatternRewriter &rewriter, Location loc, Value input);
Value fpsanCos(PatternRewriter &rewriter, Location loc, Value input);

// Same-shape integer type for a float(-tensor) type; null otherwise.
Type getIntTypeLike(Type ty);

// Resizes an embedded payload to `targetTy`: sign-extend to widen,
// bit-diffusion (not plain truncate) to narrow, matching arith.extf/truncf
// patterns.
Value castFloatPayloadToType(PatternRewriter &rewriter, Location loc, Value v,
                             Type targetTy);

} // namespace fpsan_detail
} // namespace instrument
} // namespace triton
} // namespace mlir

#endif
