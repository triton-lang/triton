#include <array>
#include <sstream>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Interfaces/FunctionImplementation.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/Utils/InferIntRangeCommon.h"
#include "mlir/Support/LLVM.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"

namespace mlir {
namespace triton {

void LoadOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Read::get(), &getPtrMutable(),
                       GlobalMemory::get());
  if (getIsVolatile())
    effects.emplace_back(MemoryEffects::Write::get());
}

} // namespace triton
} // namespace mlir

#define GET_OP_CLASSES
#include "triton/Dialect/Triton/IR/Ops.cpp.inc"

// enum attribute definitions
#include "triton/Dialect/Triton/IR/OpsEnums.cpp.inc"

#include "TritonCanonicalize.inc"

namespace mlir {
namespace triton {

OpFoldResult AnnotateOp::fold(FoldAdaptor adaptor) {
  if ((*this)->getAttrs().empty())
    return getSrc();
  return {};
}

void AnnotateOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                             MLIRContext *context) {
  patterns.add(+[](AnnotateOp op, PatternRewriter &rewriter) -> LogicalResult {
    Operation *definingOp = op.getSrc().getDefiningOp();
    if (!definingOp || definingOp->getNumResults() != 1)
      return failure();
    rewriter.modifyOpInPlace(definingOp, [&] {
      for (NamedAttribute attr : op->getAttrs())
        definingOp->setDiscardableAttr(attr.getName(), attr.getValue());
    });
    rewriter.replaceOp(op, op.getSrc());
    return success();
  });
}

LogicalResult
verifyCacheModifier(CacheModifier modifier, CachePolicyOperation operation,
                    function_ref<InFlightDiagnostic()> emitError) {
  bool isSupported = false;
  switch (operation) {
  case CachePolicyOperation::Load:
    isSupported =
        modifier == CacheModifier::NONE || modifier == CacheModifier::CA ||
        modifier == CacheModifier::CG || modifier == CacheModifier::CS ||
        modifier == CacheModifier::CV;
    break;
  case CachePolicyOperation::Store:
    isSupported =
        modifier == CacheModifier::NONE || modifier == CacheModifier::WB ||
        modifier == CacheModifier::CG || modifier == CacheModifier::CS ||
        modifier == CacheModifier::WT;
    break;
  }
  if (isSupported)
    return success();
  return emitError() << "cache modifier '" << stringifyCacheModifier(modifier)
                     << "' is not supported for "
                     << (operation == CachePolicyOperation::Load ? "loads"
                                                                 : "stores");
}

LogicalResult verifyCachePolicy(Operation *op, Attribute cachePolicy,
                                CachePolicyOperation operation) {
  if (!cachePolicy)
    return success();
  Dialect &dialect = cachePolicy.getDialect();
  auto *interface = dyn_cast<DialectCachePolicyInterface>(&dialect);
  if (!interface)
    return op->emitOpError("unsupported cache policy attribute ")
           << cachePolicy;
  return interface->verifyCachePolicy(cachePolicy, operation, [&]() {
    return op->emitOpError("invalid cache policy: ");
  });
}

//-- LoadOp --
void LoadOp::build(OpBuilder &builder, OperationState &state, Value ptr,
                   bool isVolatile) {
  LoadOp::build(builder, state, ptr, /*mask=*/{}, /*other=*/{},
                /*cachePolicy=*/{}, isVolatile);
}

void LoadOp::build(OpBuilder &builder, OperationState &state, Value ptr,
                   Value mask, bool isVolatile) {
  LoadOp::build(builder, state, ptr, mask, /*other=*/{},
                /*cachePolicy=*/{}, isVolatile);
}

void LoadOp::build(OpBuilder &builder, OperationState &state, Value ptr,
                   Value mask, Value other, bool isVolatile) {
  LoadOp::build(builder, state, ptr, mask, other, /*cachePolicy=*/{},
                isVolatile);
}

Value LoadOp::getPredicateOperand() { return getMask(); }

void LoadOp::setPredicateOperand(Value pred) { getMaskMutable().assign(pred); }

Type LoadOp::getPredicateOperandTypeLike() { return getPtr().getType(); }

LogicalResult LoadOp::verify() {
  return verifyCachePolicy(*this, getCachePolicyAttr(),
                           CachePolicyOperation::Load);
}

LogicalResult LoadOp::canonicalize(LoadOp op, PatternRewriter &rewriter) {
  // Without "other", a false-masked load produces an undefined value.
  if (!op.getOther() || !op.getMask() || !matchPattern(op.getMask(), m_Zero()))
    return failure();
  rewriter.replaceOp(op, op.getOther());
  return success();
}

//-- StoreOp --
void StoreOp::build(OpBuilder &builder, OperationState &state, Value ptr,
                    Value value) {
  StoreOp::build(builder, state, ptr, value, /*mask=*/{},
                 /*cachePolicy=*/{});
}

void StoreOp::build(OpBuilder &builder, OperationState &state, Value ptr,
                    Value value, Value mask, bool ignoreCTA) {
  StoreOp::build(builder, state, ptr, value, mask, /*cachePolicy=*/{},
                 ignoreCTA);
}

Value StoreOp::getPredicateOperand() { return getMask(); }

void StoreOp::setPredicateOperand(Value pred) { getMaskMutable().assign(pred); }

Type StoreOp::getPredicateOperandTypeLike() { return getPtr().getType(); }

LogicalResult StoreOp::verify() {
  return verifyCachePolicy(*this, getCachePolicyAttr(),
                           CachePolicyOperation::Store);
}

LogicalResult StoreOp::canonicalize(StoreOp op, PatternRewriter &rewriter) {
  return eraseIfPredicateIsFalse(op, rewriter);
}

Value AtomicRMWOp::getPredicateOperand() { return getMask(); }

void AtomicRMWOp::setPredicateOperand(Value pred) {
  getMaskMutable().assign(pred);
}

Type AtomicRMWOp::getPredicateOperandTypeLike() { return getPtr().getType(); }

LogicalResult AtomicRMWOp::verify() {
  RMWOp op = getAtomicRmwOp();
  if ((op == RMWOp::AND || op == RMWOp::OR || op == RMWOp::XOR) &&
      !isa<IntegerType>(getElementTypeOrSelf(getVal().getType())))
    return emitOpError() << stringifyRMWOp(op)
                         << " requires an integer element type";
  return success();
}

Value AtomicLoadOp::getPredicateOperand() { return getMask(); }

void AtomicLoadOp::setPredicateOperand(Value pred) {
  getMaskMutable().assign(pred);
}

Type AtomicLoadOp::getPredicateOperandTypeLike() { return getPtr().getType(); }

Value AtomicStoreOp::getPredicateOperand() { return getMask(); }

void AtomicStoreOp::setPredicateOperand(Value pred) {
  getMaskMutable().assign(pred);
}

Type AtomicStoreOp::getPredicateOperandTypeLike() { return getPtr().getType(); }

LogicalResult AtomicStoreOp::canonicalize(AtomicStoreOp op,
                                          PatternRewriter &rewriter) {
  return eraseIfPredicateIsFalse(op, rewriter);
}

static LogicalResult verifyAtomicLoadStoreType(Operation *op, Type ptrTy) {
  Type elementTy = getElementTypeOrSelf(getPointeeType(ptrTy));
  if (!elementTy.isIntOrFloat())
    return op->emitOpError("only supports integer and floating-point elements");
  if (elementTy.getIntOrFloatBitWidth() < 8)
    return op->emitOpError("does not support sub-byte elements");
  return success();
}

LogicalResult AtomicLoadOp::verify() {
  if (getSem() != MemSemantic::ACQUIRE && getSem() != MemSemantic::RELAXED)
    return emitOpError("only supports acquire and relaxed semantics");
  return verifyAtomicLoadStoreType(getOperation(), getPtr().getType());
}

LogicalResult AtomicStoreOp::verify() {
  if (getSem() != MemSemantic::RELEASE && getSem() != MemSemantic::RELAXED)
    return emitOpError("only supports release and relaxed semantics");
  return verifyAtomicLoadStoreType(getOperation(), getPtr().getType());
}

LogicalResult AtomicPollOp::verify() {
  if (getSem() != MemSemantic::ACQUIRE && getSem() != MemSemantic::RELAXED)
    return emitOpError("only supports acquire and relaxed semantics");

  unsigned bitWidth =
      getElementTypeOrSelf(getExpected().getType()).getIntOrFloatBitWidth();
  if (bitWidth != 16 && bitWidth != 32 && bitWidth != 64)
    return emitOpError(
        "only supports integer elements with width {16, 32, 64}");
  return success();
}

//-- TransOp --
OpFoldResult TransOp::fold(FoldAdaptor adaptor) {
  // transpose(x, order=[0, 1, ...]) -> x
  if (isIota(getOrder())) {
    // If the source and result types are the same, we can return the source
    // If their layout is different (even if structurally equivalent), we need
    // to insert a convert_layout in between as otherwise ::fold complains
    // We do this in CanonicalizeConvertFromTranspose
    if (getSrc().getType() == getType()) {
      return getSrc();
    }
  }

  // transpose(transpose(x)) -> transpose(x)
  if (auto innerTrans = getSrc().getDefiningOp<TransOp>()) {
    setOrder(applyPermutation(innerTrans.getOrder(), getOrder()));
    setOperand(innerTrans.getSrc());
    return getResult();
  }

  // Eliminate splat constant transpose ops.
  if (auto attr =
          llvm::dyn_cast_if_present<SplatElementsAttr>(adaptor.getSrc()))
    return attr.reshape(getType());

  return {};
}

LogicalResult TransOp::verify() {
  auto order = getOrder();
  auto srcTy = cast<RankedTensorType>(getSrc().getType());
  if (order.size() != srcTy.getShape().size()) {
    return emitError("order must have the same size as the source tensor");
  }
  if (!isPermutationOfIota(order)) {
    return emitError("order must be a permutation of 0..n-1");
  }
  SmallVector<int64_t> retShape = applyPermutation(srcTy.getShape(), order);
  if (retShape != getType().getShape()) {
    return emitError(
        "result shape must match the permutation of the source shape");
  }
  return success();
}

LogicalResult
TransOp::inferReturnTypes(MLIRContext *context, std::optional<Location> loc,
                          TransOp::Adaptor adaptor,
                          SmallVectorImpl<Type> &inferredReturnTypes) {

  // type is the same as the input
  auto argTy = cast<RankedTensorType>(adaptor.getSrc().getType());
  auto shape = argTy.getShape();
  auto order = adaptor.getOrder();
  SmallVector<int64_t> retShape = applyPermutation(shape, order);

  auto retEltTy = argTy.getElementType();
  Attribute argEncoding = argTy.getEncoding();
  Attribute retEncoding;
  if (argEncoding) {
    Dialect &dialect = argEncoding.getDialect();
    auto inferLayoutInterface = cast<DialectInferLayoutInterface>(&dialect);
    if (failed(inferLayoutInterface->inferTransOpEncoding(
            argEncoding, shape, order, retEncoding, loc))) {
      return failure();
    }
  }
  inferredReturnTypes.push_back(
      RankedTensorType::get(retShape, retEltTy, retEncoding));
  return success();
}

//-- DotOp --
LogicalResult
DotOp::inferReturnTypes(MLIRContext *context, std::optional<Location> location,
                        ValueRange operands, DictionaryAttr attributes,
                        PropertyRef properties, RegionRange regions,
                        SmallVectorImpl<Type> &inferredReturnTypes) {
  // type is the same as the accumulator
  auto accTy = cast<RankedTensorType>(operands[2].getType());
  inferredReturnTypes.push_back(accTy);

  // verify encodings
  auto aEnc = cast<RankedTensorType>(operands[0].getType()).getEncoding();
  auto bEnc = cast<RankedTensorType>(operands[1].getType()).getEncoding();
  auto retEnc = accTy.getEncoding();
  if (aEnc) {
    assert(bEnc && retEnc);
    Dialect &dialect = retEnc.getDialect();
    auto interface = cast<DialectInferLayoutInterface>(&dialect);
    if (interface->inferDotOpEncoding(aEnc, 0, retEnc, location).failed())
      return failure();
    if (interface->inferDotOpEncoding(bEnc, 1, retEnc, location).failed())
      return failure();
  }
  return success();
}

bool DotSparseOp::verifyDims() {
  auto a = getA().getType().getShape();
  auto b = getB().getType().getShape();
  return 2 * a.back() == b[b.size() - 2];
}

static bool isPackedFp4(Type elem) {
  return elem.isInteger(8) || isa<PackedFloat4E2M1Type>(elem);
}

template <typename DotTy>
static LogicalResult verifySparseDot(DotTy op, int64_t expectedBRows) {
  constexpr bool scaled = std::is_same_v<DotTy, DotSparseScaledOp>;
  auto a = op.getA().getType(), b = op.getB().getType();
  auto sparsityMetadata = op.getSparsityMetadata().getType();
  if (a.getRank() != 2 || a.getDimSize(0) != 128 || b.getDimSize(1) < 16 ||
      b.getDimSize(1) > 256)
    return op.emitOpError("requires a 128-row tile with N between 16 and 256");
  Type elem = a.getElementType();
  bool is16Bit = elem.isF16() || elem.isBF16();
  if (!scaled && (b.getElementType() != elem ||
                  (!is16Bit && !isa<Float8E4M3FNType, Float8E5M2Type>(elem))))
    return op.emitOpError("expected matching FP16, BF16 or FP8 inputs");
  Type acc = op.getC().getType().getElementType();
  if (!acc.isF32() && !(acc.isF16() && !elem.isBF16() && !scaled))
    return op.emitOpError(
        "requires an FP32 accumulator, or FP16 for FP16 or FP8 inputs");
  if (b.getDimSize(0) != expectedBRows ||
      !sparsityMetadata.getElementType().isInteger(32) ||
      sparsityMetadata.getShape() != ArrayRef<int64_t>({128, is16Bit ? 1 : 2}))
    return op.emitOpError(
        "invalid compressed K dimension or sparsity metadata tile");
  return success();
}

LogicalResult DotSparseOp::verify() {
  bool is16Bit = getA().getType().getElementTypeBitWidth() == 16;
  return verifySparseDot(*this, is16Bit ? 32 : 64);
}

bool DotSparseScaledOp::verifyDims() {
  auto a = getA().getType(), b = getB().getType();
  int64_t storedK =
      a.getShape().back() * (isPackedFp4(a.getElementType()) ? 2 : 1);
  int64_t logicalK = b.getShape().drop_back().back() *
                     (isPackedFp4(b.getElementType()) ? 2 : 1);
  return 2 * storedK == logicalK;
}

LogicalResult DotSparseScaledOp::verify() {
  auto a = getA().getType(), b = getB().getType();
  bool bFp4 = isPackedFp4(b.getElementType());
  bool nvfp4 = isPackedFp4(a.getElementType()) && bFp4;
  int64_t k = nvfp4 ? 128 : 64;
  if (failed(verifySparseDot(*this, bFp4 ? k / 2 : k)))
    return failure();
  auto checkScale = [nvfp4](RankedTensorType type, int64_t rows) {
    Type elem = type.getElementType();
    bool validType = nvfp4
                         ? isa<Float8E4M3FNType>(elem)
                         : (elem.isInteger(8) || isa<Float8E8M0FNUType>(elem));
    return validType &&
           type.getShape() == ArrayRef<int64_t>({rows, nvfp4 ? 4 : 1});
  };
  if (!checkScale(getAScale().getType(), a.getDimSize(0)) ||
      !checkScale(getBScale().getType(), b.getDimSize(1)))
    return emitOpError(
        nvfp4 ? "sparse NVFP4 requires four E4M3 scales per row"
              : "sparse MX requires one E8M0 scale per 64 logical K values");
  return success();
}

LogicalResult DotOp::verify() {
  auto aTy = getA().getType();
  auto bTy = getB().getType();
  if (aTy.getElementType().getIntOrFloatBitWidth() !=
      bTy.getElementType().getIntOrFloatBitWidth())
    return emitError(
        "element types of operands A and B must have same bit width");
  auto aEncoding = aTy.getEncoding();
  auto bEncoding = bTy.getEncoding();
  if (!aEncoding && !bEncoding)
    return success();
  // Verify that the encodings are valid.
  if (!aEncoding || !bEncoding)
    return emitError("mismatching encoding between A and B operands");
  auto accTy = getC().getType();
  auto retEnc = accTy.getEncoding();
  if (!retEnc)
    return emitError("miss encoding of C operand");
  Dialect &dialect = retEnc.getDialect();
  auto interface = cast<DialectInferLayoutInterface>(&dialect);
  return interface->verifyDotOpEncodingCompatibility(getOperation(), aEncoding,
                                                     bEncoding);
}

//-- DotScaledOp --
bool DotScaledOp::verifyDims() {
  auto aShape = this->getA().getType().getShape();
  auto bShape = this->getB().getType().getShape();

  auto aKdim = aShape[aShape.size() - 1];
  auto bKdim = bShape[aShape.size() - 2];
  if (this->getAElemType() == ScaleDotElemType::E2M1) {
    if (this->getLhsKPack())
      aKdim *= 2;
  }
  if (this->getBElemType() == ScaleDotElemType::E2M1) {
    if (this->getRhsKPack())
      bKdim *= 2;
  }

  return aKdim == bKdim;
}

bool DotScaledOp::verifyOutputDims() {
  auto cShape = this->getC().getType().getShape();
  auto oMdim = cShape[cShape.size() - 2];
  auto oNdim = cShape[cShape.size() - 1];
  auto aShape = this->getA().getType().getShape();
  auto bShape = this->getB().getType().getShape();
  auto adim = aShape[aShape.size() - 2];
  auto bdim = bShape[bShape.size() - 1];
  if (this->getAElemType() == ScaleDotElemType::E2M1) {
    if (!this->getLhsKPack())
      adim *= 2;
  }
  if (this->getBElemType() == ScaleDotElemType::E2M1) {
    if (!this->getRhsKPack())
      bdim *= 2;
  }
  if (adim != oMdim || bdim != oNdim)
    return false;
  return true;
}

LogicalResult DotScaledOp::verify() {
  auto aShape = this->getA().getType().getShape();
  int64_t rank = aShape.size();
  if (rank < 2)
    return this->emitError("operands must be at least 2D");

  auto k = aShape[rank - 1];
  if (this->getAElemType() == ScaleDotElemType::E2M1) {
    if (this->getLhsKPack())
      k *= 2;
  }
  auto cShape = this->getC().getType().getShape();
  int64_t mDim = cShape[cShape.size() - 2];
  int64_t nDim = cShape[cShape.size() - 1];
  int32_t scaleFactor;
  std::string scaleErr;
  if (failed(deduceScaleFactor(
          getA(), getAScale(), getAElemType(), getLhsKPack(), getB(),
          getBScale(), getBElemType(), getRhsKPack(), scaleFactor, scaleErr)))
    return this->emitError(scaleErr);

  if (getAScale()) {
    auto aScaleShape = getAScale().getType().getShape();
    if (aScaleShape[rank - 2] != mDim)
      return this->emitError(
          "scales M dimension must match the operand M dimension");
    if (aScaleShape[rank - 1] != k / scaleFactor)
      return this->emitError("scales K dimension must match the operand K "
                             "divided by the scale factor");
  }
  if (getBScale()) {
    auto bScaleShape = getBScale().getType().getShape();
    if (bScaleShape[rank - 2] != nDim)
      return this->emitError(
          "scales N dimension must match the operand N dimension");
    if (bScaleShape[rank - 1] != k / scaleFactor)
      return this->emitError("scales K dimension must match the operand K "
                             "divided by the scale factor");
  }

  auto retEnc = getC().getType().getEncoding();
  if (!retEnc)
    return success();
  auto scaleEncoding = [](TypedValue<RankedTensorType> scale) -> Attribute {
    return scale ? scale.getType().getEncoding() : Attribute();
  };
  auto interface = cast<DialectInferLayoutInterface>(&retEnc.getDialect());
  return interface->verifyDotScaledOpEncodingCompatibility(
      getOperation(), getA().getType().getEncoding(),
      getB().getType().getEncoding(), scaleEncoding(getAScale()),
      scaleEncoding(getBScale()));
}

LogicalResult deduceScaleFactor(ArrayRef<int64_t> lhsShape,
                                std::optional<ArrayRef<int64_t>> lhsScaleShape,
                                ScaleDotElemType lhsFormat, bool lhsKPack,
                                ArrayRef<int64_t> rhsShape,
                                std::optional<ArrayRef<int64_t>> rhsScaleShape,
                                ScaleDotElemType rhsFormat, bool rhsKPack,
                                int32_t &scaleFactor, std::string &errMsg) {
  auto deduceByShape = [&errMsg](ArrayRef<int64_t> operandShape,
                                 std::optional<ArrayRef<int64_t>> scaleShape,
                                 int opIdx, ScaleDotElemType format,
                                 bool kPack) -> int32_t {
    if (!scaleShape)
      return 0;
    if (llvm::product_of(*scaleShape) == 1)
      return 0;

    int64_t unpackFactor = (format == ScaleDotElemType::E2M1 && kPack) ? 2 : 1;
    int64_t kdim = operandShape[opIdx == 0 ? operandShape.size() - 1
                                           : operandShape.size() - 2] *
                   unpackFactor;
    int32_t scaleFactor = kdim / (*scaleShape)[scaleShape->size() - 1];
    if (scaleFactor != 16 && scaleFactor != 32) {
      std::ostringstream oss;
      oss << "scale factor must be 16 or 32. Got " << scaleFactor;
      errMsg = oss.str();
      return 0;
    }
    return scaleFactor;
  };

  errMsg.clear();
  int32_t scaleFactorA =
      deduceByShape(lhsShape, lhsScaleShape, 0, lhsFormat, lhsKPack);
  if (!errMsg.empty())
    return failure();
  int32_t scaleFactorB =
      deduceByShape(rhsShape, rhsScaleShape, 1, rhsFormat, rhsKPack);
  if (!errMsg.empty())
    return failure();

  if (scaleFactorA == 0 && scaleFactorB == 0) {
    scaleFactor = 32;
    return success();
  }
  if (scaleFactorA != 0 && scaleFactorB != 0) {
    if (scaleFactorA != scaleFactorB) {
      std::ostringstream oss;
      oss << "Operands must have the same scale factor; (lhs: " << scaleFactorA
          << " vs rhs: " << scaleFactorB << ")";
      errMsg = oss.str();
      return failure();
    }
    scaleFactor = scaleFactorA;
    return success();
  }
  scaleFactor = scaleFactorA != 0 ? scaleFactorA : scaleFactorB;
  return success();
}

LogicalResult DotScaledOp::deduceScaleFactor(
    Value lhs, Value lhsScale, ScaleDotElemType lhsFormat, bool lhsKPack,
    Value rhs, Value rhsScale, ScaleDotElemType rhsFormat, bool rhsKPack,
    int32_t &scaleFactor, std::string &errMsg) {
  auto getScaleShape = [](Value scale) -> std::optional<ArrayRef<int64_t>> {
    if (!scale) {
      return std::nullopt;
    } else {
      return cast<RankedTensorType>(scale.getType()).getShape();
    }
  };

  auto lhsShape = cast<RankedTensorType>(lhs.getType()).getShape();
  auto rhsShape = cast<RankedTensorType>(rhs.getType()).getShape();

  return triton::deduceScaleFactor(lhsShape, getScaleShape(lhsScale), lhsFormat,
                                   lhsKPack, rhsShape, getScaleShape(rhsScale),
                                   rhsFormat, rhsKPack, scaleFactor, errMsg);
}

int32_t DotScaledOp::deduceScaleFactor() {
  int32_t scaleFactor;
  std::string errMsg;
  if (failed(deduceScaleFactor(
          getA(), getAScale(), getAElemType(), getLhsKPack(), getB(),
          getBScale(), getBElemType(), getRhsKPack(), scaleFactor, errMsg)))
    llvm::report_fatal_error(errMsg.c_str());
  return scaleFactor;
}

//-- MakeRangeOp --
void MakeRangeOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                              MLIRContext *ctx) {
  // Fold a comparison with a constant when every element gives the same result.
  patterns.add(+[](arith::CmpIOp op, PatternRewriter &rewriter) {
    auto range = op.getLhs().getDefiningOp<MakeRangeOp>();
    APInt bound;
    if (!range || !matchPattern(op.getRhs(), m_ConstantInt(&bound)))
      return failure();

    // make_range has signed i32 endpoints and excludes end.
    auto values = ConstantIntRanges::fromSigned(
        range.getStartAttr().getValue(), range.getEndAttr().getValue() - 1);
    auto result = intrange::evaluatePred(
        static_cast<intrange::CmpPredicate>(op.getPredicate()), values,
        ConstantIntRanges::constant(bound));
    if (!result)
      return failure();

    rewriter.replaceOpWithNewOp<arith::ConstantOp>(
        op, DenseElementsAttr::get(cast<ShapedType>(op.getType()),
                                   rewriter.getBoolAttr(*result)));
    return success();
  });
}

OpFoldResult MakeRangeOp::fold(FoldAdaptor adaptor) {
  // make_range(start, start + 1) -> constant(start)
  if (adaptor.getStart() + 1 == adaptor.getEnd()) {
    auto shapedType = cast<ShapedType>(getType());
    return SplatElementsAttr::get(shapedType, adaptor.getStartAttr());
  }
  return {};
}

LogicalResult MakeRangeOp::verify() {
  int64_t start = getStartAttr().getInt();
  int64_t end = getEndAttr().getInt();
  if (start >= end) {
    return this->emitOpError() << "start must be less than end";
  }
  auto ty = getType();
  if (ty.getShape().size() != 1) {
    return this->emitOpError() << "return type must be a 1D tensor";
  }
  if (end - start != ty.getShape()[0]) {
    return this->emitOpError()
           << "number of elements in returned tensor, " << ty.getShape()[0]
           << ", must match size of range [" << start << ", " << end
           << "), which has " << end - start << " elements";
  }
  if (!ty.getElementType().isInteger(32)) {
    return this->emitOpError() << "returned tensor must have i32 elements";
  }
  return success();
}

//-- ReduceOp --
static LogicalResult
inferReduceReturnShape(std::optional<Location> loc, RankedTensorType argTy,
                       Type retEltTy, int axis,
                       SmallVectorImpl<Type> &inferredReturnTypes) {
  auto retShape = argTy.getShape().vec();
  retShape.erase(retShape.begin() + axis);
  if (retShape.empty()) {
    // 0d-tensor -> scalar
    inferredReturnTypes.push_back(retEltTy);
  } else {
    // nd-tensor where n >= 1
    // infer encoding
    Attribute argEncoding = argTy.getEncoding();
    Attribute retEncoding;
    if (argEncoding) {
      Dialect &dialect = argEncoding.getDialect();
      auto inferLayoutInterface = cast<DialectInferLayoutInterface>(&dialect);
      if (failed(inferLayoutInterface->inferReduceOpEncoding(
              argEncoding, axis, retEncoding, loc))) {
        return failure();
      }
    }
    // create type
    inferredReturnTypes.push_back(
        RankedTensorType::get(retShape, retEltTy, retEncoding));
  }
  return success();
}

LogicalResult
ReduceOp::inferReturnTypes(MLIRContext *context, std::optional<Location> loc,
                           ValueRange operands, DictionaryAttr attributes,
                           PropertyRef properties, RegionRange regions,
                           SmallVectorImpl<Type> &inferredReturnTypes) {
  Properties *prop = properties.as<Properties *>();
  int axis = prop->axis.getInt();
  for (auto arg : operands) {
    auto argTy = cast<RankedTensorType>(arg.getType());
    auto retEltTy = argTy.getElementType();
    if (failed(inferReduceReturnShape(loc, argTy, retEltTy, axis,
                                      inferredReturnTypes))) {
      return failure();
    }
  }
  return success();
}

// Helpers for Reductions and Scans
namespace {

template <class Op> LogicalResult verifyReduceScan(Op &op) {
  if (op.getOperands().empty()) {
    return op.emitOpError() << "must have at least 1 operand";
  }
  if (op.getNumOperands() != op.getNumResults()) {
    return op.emitOpError() << "must have the same number of inputs as outputs";
  }
  auto axis = op.getAxis();
  auto firstRank = 0;
  for (auto tensorTy : op.getInputTypes()) {
    int64_t rank = tensorTy.getRank();
    if (axis < 0 || axis >= rank)
      return op.emitOpError() << "axis out of bounds for operand rank " << rank;
    if (firstRank == 0)
      firstRank = rank;
    else if (rank != firstRank)
      return op.emitOpError()
             << "all operands must have the same rank, but got ranks "
             << firstRank << " and " << rank;
  }
  for (auto [opElemTy, resTy] :
       llvm::zip(op.getElementTypes(), op.getResultTypes())) {
    if (opElemTy != getElementTypeOrSelf(resTy)) {
      return op.emitOpError() << "operand types and result types must agree";
    }
  }
  return success();
}

LogicalResult verifyCallbackBody(Operation *owner, Region &body,
                                 llvm::SmallPtrSetImpl<Region *> &visited) {
  if (!visited.insert(&body).second)
    return success();
  WalkResult result = body.walk([&](Operation *op) -> WalkResult {
    // Shared-memory allocation also records scratch used by callees on tt.call.
    if (op->hasAttr("allocation.size"))
      return op->emitOpError("requires shared memory scratch in a ")
             << owner->getName().getStringRef() << " callback";
    if (auto call = dyn_cast<CallOp>(op)) {
      // A threaded function pass can be rewriting the callee concurrently.
      if (op->getContext()->isMultithreadingEnabled())
        return WalkResult::advance();
      auto fn = dyn_cast_or_null<FuncOp>(call.resolveCallable());
      if (!fn)
        return WalkResult::advance(); // tt.call verifies its callee.
      return verifyCallbackBody(owner, fn.getBody(), visited);
    }
    if (!isa<LLVM::AssumeOp, AssertOp, PrintOp>(op)) {
      auto effects = dyn_cast<MemoryEffectOpInterface>(op);
      if (hasUnknownEffects(op) || (effects && !effects.hasNoEffect()))
        return op->emitOpError("is not allowed in a ")
               << owner->getName().getStringRef()
               << " callback. Expected a pure operation, llvm.intr.assume, "
                  "tt.assert or tt.print";
    }
    return WalkResult::advance();
  });
  return success(!result.wasInterrupted());
}

LogicalResult verifyCallbackBody(Operation *owner, Region &body) {
  llvm::SmallPtrSet<Region *, 4> visited;
  return verifyCallbackBody(owner, body, visited);
}

template <class ReturnOp, class Op> LogicalResult verifyRegionsImpl(Op &op) {
  auto argElementTypes = op.getElementTypes();
  const auto &operands = op.getOperands();
  const auto numArgs = 2 * operands.size();
  auto &block = *op.getBody();
  if (block.getNumArguments() != numArgs) {
    return op.emitOpError() << "nested block must take " << numArgs
                            << " arguments, but given block with "
                            << block.getNumArguments() << " arguments";
  }
  const auto &blockArgTypes = block.getArgumentTypes();
  for (unsigned i = 0; i < numArgs; ++i) {
    const auto &blockArgTy = blockArgTypes[i];
    const auto &argElemTy = argElementTypes[i % operands.size()];
    if (blockArgTy != argElemTy) {
      return op.emitOpError()
             << "type mismatch on combine operation. Expected argument " << i
             << " to have type " << argElemTy << " but got " << blockArgTy;
    }
  }

  auto terminator = dyn_cast<ReturnOp>(block.getTerminator());
  if (!terminator) {
    return op.emitOpError()
           << "combine operation must be terminated "
           << "with a ReduceReturnOp but got " << block.getTerminator();
  }
  const auto &combineResults = terminator->getOperands();
  if (combineResults.size() != operands.size()) {
    return op.emitOpError()
           << "expected combine operation to return " << operands.size()
           << " values but got " << combineResults.size();
  }
  for (unsigned i = 0; i < combineResults.size(); ++i) {
    const auto &resultTy = combineResults[i].getType();
    const auto &argElemTy = argElementTypes[i];
    if (resultTy != argElemTy) {
      return op.emitOpError()
             << "type mismatch on combine operation. Expected argument " << i
             << " to have type " << argElemTy << " but got " << resultTy;
    }
  }
  return verifyCallbackBody(op, op.getCombineOp());
}

llvm::SmallVector<RankedTensorType>
getInputTypesImpl(const Operation::operand_range &operands) {
  llvm::SmallVector<RankedTensorType> srcTys;
  srcTys.reserve(operands.size());
  for (const auto &ty : operands.getTypes()) {
    srcTys.push_back(cast<RankedTensorType>(ty));
  }
  return srcTys;
}

template <typename ValueRange>
llvm::SmallVector<Type> getElementTypesImpl(const ValueRange &operands) {
  llvm::SmallVector<Type> srcElemTys;
  srcElemTys.reserve(operands.size());
  for (const auto &op : operands) {
    srcElemTys.push_back(cast<RankedTensorType>(op.getType()).getElementType());
  }
  return srcElemTys;
}

} // namespace

LogicalResult ReduceOp::verify() { return verifyReduceScan(*this); }

LogicalResult ReduceOp::verifyRegions() {
  return verifyRegionsImpl<ReduceReturnOp>(*this);
}

llvm::SmallVector<RankedTensorType> ReduceOp::getInputTypes() {
  return getInputTypesImpl(this->getOperands());
}

llvm::SmallVector<Type> ReduceOp::getElementTypes() {
  return getElementTypesImpl(this->getOperands());
}

::mlir::Operation *ReduceOp::getSingleCombiner() {
  if (getNumOperands() != 1 || getNumResults() != 1)
    return nullptr;
  Block *block = &(*getCombineOp().begin());
  Operation *yield = block->getTerminator();
  Operation *reduceOp = yield->getOperand(0).getDefiningOp();
  if (!reduceOp || reduceOp->getNumOperands() != 2 ||
      reduceOp->getNumResults() != 1)
    return nullptr;
  Value arg0 = block->getArgument(0), arg1 = block->getArgument(1);
  Value lhs = reduceOp->getOperand(0), rhs = reduceOp->getOperand(1);
  // For commutative combiners, the reversed argument-operand mapping is
  // equivalent.
  bool reversedMapping = (lhs == arg1 && rhs == arg0) &&
                         reduceOp->hasTrait<OpTrait::IsCommutative>();
  if (!(lhs == arg0 && rhs == arg1) && !reversedMapping)
    return nullptr;

  return reduceOp;
}

bool ReduceOp::isCommutative() {
  Block &block = getCombineOp().front();
  // Restrict the proof to a pure, straight-line expression DAG.
  for (Operation &op : block.without_terminator())
    if (op.getNumRegions() || !isMemoryEffectFree(&op))
      return false;

  // Number each value twice: with the original arguments and with the two
  // input tuples exchanged. Captures are opaque leaves shared by both views.
  DenseMap<Value, std::array<unsigned, 2>> numbers;
  unsigned nextNumber = 0;
  unsigned numOperands = getNumOperands();
  for (unsigned i = 0; i < numOperands; ++i) {
    numbers[block.getArgument(i)] = {nextNumber, nextNumber + 1};
    numbers[block.getArgument(i + numOperands)] = {nextNumber + 1, nextNumber};
    nextNumber += 2;
  }
  auto getNumber = [&](Value value, unsigned view) {
    auto [it, inserted] =
        numbers.try_emplace(value, std::array{nextNumber, nextNumber});
    if (inserted)
      ++nextNumber;
    return it->second[view];
  };

  struct Expression {
    Operation *op;
    SmallVector<unsigned> operands;
    SmallVector<unsigned> results;
  };
  DenseMap<size_t, SmallVector<Expression, 1>> expressions;
  for (Operation &op : block.without_terminator()) {
    for (unsigned view = 0; view < 2; ++view) {
      SmallVector<unsigned> operands;
      for (Value operand : op.getOperands())
        operands.push_back(getNumber(operand, view));
      if (op.hasTrait<OpTrait::IsCommutative>())
        llvm::sort(operands);

      size_t hash = OperationEquivalence::computeHash(
          &op,
          [&](Value operand) {
            return llvm::hash_value(getNumber(operand, view));
          },
          OperationEquivalence::ignoreHashValue,
          OperationEquivalence::IgnoreLocations);
      auto &bucket = expressions[hash];
      // A hash match alone is not a proof. Compare the full operation,
      // including its types, attributes and properties, and numbered operands.
      auto it = llvm::find_if(bucket, [&](const Expression &expr) {
        return expr.operands == operands &&
               OperationEquivalence::isEquivalentTo(
                   expr.op, &op, OperationEquivalence::ignoreValueEquivalence,
                   /*markEquivalent=*/nullptr,
                   OperationEquivalence::IgnoreLocations);
      });
      if (it == bucket.end()) {
        SmallVector<unsigned> results;
        for (unsigned i = 0; i < op.getNumResults(); ++i)
          results.push_back(nextNumber++);
        bucket.push_back({&op, std::move(operands), std::move(results)});
        it = std::prev(bucket.end());
      }
      for (auto [result, number] : llvm::zip(op.getResults(), it->results))
        numbers[result][view] = number;
    }
  }

  return llvm::all_of(block.getTerminator()->getOperands(), [&](Value value) {
    return getNumber(value, 0) == getNumber(value, 1);
  });
}

//-- ScanOp --
void ScanOp::build(OpBuilder &builder, OperationState &state,
                   ValueRange operands, int axis, bool reverse) {
  SmallVector<Type> inferredReturnTypes;
  for (auto arg : operands)
    inferredReturnTypes.push_back(arg.getType());
  ScanOp::build(builder, state, inferredReturnTypes, operands, axis, reverse);
}

LogicalResult
ScanOp::inferReturnTypes(MLIRContext *context, std::optional<Location> location,
                         ValueRange operands, DictionaryAttr attributes,
                         PropertyRef properties, RegionRange regions,
                         SmallVectorImpl<Type> &inferredReturnTypes) {
  for (auto arg : operands)
    inferredReturnTypes.push_back(arg.getType());
  return success();
}

LogicalResult ScanOp::verify() { return verifyReduceScan(*this); }

LogicalResult ScanOp::verifyRegions() {
  return verifyRegionsImpl<ScanReturnOp>(*this);
}

llvm::SmallVector<RankedTensorType> ScanOp::getInputTypes() {
  return getInputTypesImpl(this->getOperands());
}

llvm::SmallVector<Type> ScanOp::getElementTypes() {
  return getElementTypesImpl(this->getOperands());
}

//-- MapElementwiseOp
LogicalResult MapElementwiseOp::verify() {
  if (getOperands().empty()) {
    return emitOpError() << "MapElementwiseOp must have at least 1 operand";
  }
  if (!llvm::isPowerOf2_32(getPack())) {
    return emitOpError() << "Pack must be a power of 2";
  }
  return success();
}

template <typename T>
static SmallVector<T> repeatInterleave(const SmallVectorImpl<T> &vs,
                                       int nRepeat) {
  SmallVector<T> result;
  result.reserve(vs.size() * nRepeat);
  for (auto v : vs)
    for (int i = 0; i < nRepeat; ++i)
      result.push_back(v);
  return result;
}

LogicalResult MapElementwiseOp::verifyRegions() {
  // Verify signature
  auto *firstBlock = &getRegion().getBlocks().front();
  if (firstBlock->getNumArguments() != getNumOperands() * getPack()) {
    return emitOpError() << "region has wrong number of arguments";
  }

  auto expectedArgTypes =
      repeatInterleave(getElementTypesImpl(getOperands()), getPack());
  if (firstBlock->getArgumentTypes() != expectedArgTypes) {
    return emitError() << "argument types did not match";
  }
  auto expectedReturnTypes =
      repeatInterleave(getElementTypesImpl(getResults()), getPack());
  for (auto ret : getRegion().getOps<MapElementwiseReturnOp>())
    if (ret->getOperandTypes() != expectedReturnTypes)
      return ret.emitError(
          "region return does not match map_elementwise result");
  return verifyCallbackBody(*this, getRegion());
}

//-- SplatOp --
OpFoldResult SplatOp::fold(FoldAdaptor adaptor) {
  auto value = adaptor.getSrc();
  if (!value)
    return {};
  if (!isa<FloatAttr, IntegerAttr>(value))
    return {};
  auto shapedType = cast<ShapedType>(getType());
  auto ret = SplatElementsAttr::get(shapedType, ArrayRef<Attribute>(value));
  return ret;
}

//-- UnsplatOp --
LogicalResult UnsplatOp::verify() {
  auto srcShape = getSrc().getType().getShape();
  if (product(srcShape) != 1) {
    return emitError("source tensor must have exactly one element");
  }
  return success();
}

LogicalResult UnsplatOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, ValueRange operands,
    DictionaryAttr attributes, PropertyRef properties, RegionRange regions,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  auto dstTy = cast<RankedTensorType>(operands[0].getType()).getElementType();
  inferredReturnTypes.push_back(dstTy);
  return success();
}

//-- ExpandDimsOp --
LogicalResult ExpandDimsOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> loc, ValueRange operands,
    DictionaryAttr attributes, PropertyRef properties, RegionRange regions,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  // infer shape
  auto arg = operands[0];
  auto argTy = cast<RankedTensorType>(arg.getType());
  auto retShape = argTy.getShape().vec();
  Properties *prop = properties.as<Properties *>();
  int axis = prop->axis.getInt();
  retShape.insert(retShape.begin() + axis, 1);
  // infer encoding
  Attribute argEncoding = argTy.getEncoding();
  Attribute retEncoding;
  if (argEncoding) {
    Dialect &dialect = argEncoding.getDialect();
    auto inferLayoutInterface = cast<DialectInferLayoutInterface>(&dialect);
    if (failed(inferLayoutInterface->inferExpandDimsOpEncoding(
            argEncoding, axis, retEncoding, loc)))
      return emitOptionalError(loc, "failed to infer layout for ExpandDimsOp");
  }
  // create type
  auto argEltTy = argTy.getElementType();
  inferredReturnTypes.push_back(
      RankedTensorType::get(retShape, argEltTy, retEncoding));
  return success();
}

LogicalResult ExpandDimsOp::canonicalize(ExpandDimsOp op,
                                         PatternRewriter &rewriter) {
  auto definingOp = op.getSrc().getDefiningOp();
  if (!definingOp) {
    return failure();
  }
  // expand_dims(splat) -> splat
  if (auto splat = dyn_cast<SplatOp>(definingOp)) {
    rewriter.replaceOpWithNewOp<SplatOp>(op, op.getType(), splat.getSrc());
    return success();
  }
  // expand_dims(broadcast(x)) -> broadcast(expand_dims(x))
  //
  // On its own this doesn't do much, but consider
  //    broadcast(expand_dims(broadcast))
  // -> broadcast(broadcast(expand_dims))
  // -> broadcast(expand_dims)
  if (auto broadcast = dyn_cast<BroadcastOp>(definingOp)) {
    auto src = broadcast.getSrc();
    auto srcTy = src.getType();
    SmallVector<int64_t> newExpandShape(srcTy.getShape());
    newExpandShape.insert(newExpandShape.begin() + op.getAxis(), 1);

    // Infer the encoding of the new expand op, if encodings are present.
    Attribute newExpandEnc;
    if (auto srcEnc = srcTy.getEncoding()) {
      Dialect &dialect = srcEnc.getDialect();
      auto inferLayoutInterface = cast<DialectInferLayoutInterface>(&dialect);
      if (failed(inferLayoutInterface->inferExpandDimsOpEncoding(
              srcEnc, op.getAxis(), newExpandEnc, std::nullopt)))
        return failure();
    }

    auto newExpandTy = RankedTensorType::get(
        newExpandShape, srcTy.getElementType(), newExpandEnc);
    auto newExpand = ExpandDimsOp::create(rewriter, op.getLoc(), newExpandTy,
                                          src, op.getAxis());
    auto newBroadcast = BroadcastOp::create(
        rewriter, broadcast.getLoc(), op.getType(), newExpand.getResult());
    rewriter.replaceOp(op, {newBroadcast.getResult()});
    return success();
  }

  return failure();
}

template <typename ViewLikeOp>
static OpFoldResult foldViewLikeOp(ViewLikeOp op, Attribute value) {
  if (!value)
    return {};

  auto shapedType = cast<ShapedType>(op.getType());
  if (auto denseElemsAttr = dyn_cast<DenseElementsAttr>(value)) {
    if (denseElemsAttr.isSplat()) {
      return denseElemsAttr.resizeSplat(shapedType);
    } else {
      return denseElemsAttr.reshape(shapedType);
    }
  }
  return {};
}

OpFoldResult ExpandDimsOp::fold(FoldAdaptor adaptor) {
  return foldViewLikeOp(*this, adaptor.getSrc());
}

//-- ReshapeOp --

std::optional<unsigned> ReshapeOp::getExpandDimsAxis() {
  auto srcTy = getSrc().getType();
  auto dstTy = getType();
  if (srcTy.getRank() + 1 != dstTy.getRank())
    return std::nullopt;
  auto srcShape = srcTy.getShape();
  auto dstShape = dstTy.getShape();
  for (unsigned axis = 0; axis < dstShape.size(); ++axis) {
    if (dstShape[axis] == 1 &&
        srcShape.take_front(axis) == dstShape.take_front(axis) &&
        srcShape.drop_front(axis) == dstShape.drop_front(axis + 1))
      return axis;
  }
  return std::nullopt;
}

void ReshapeOp::build(OpBuilder &builder, OperationState &state,
                      ArrayRef<int64_t> shape, Value src) {
  auto srcTy = cast<RankedTensorType>(src.getType());
  auto srcEnc = srcTy.getEncoding();
  Attribute dstEnc;
  if (srcEnc) {
    auto result = cast<DialectInferLayoutInterface>(&srcEnc.getDialect())
                      ->inferReshapeOpEncoding(srcTy.getShape(), srcEnc, shape,
                                               dstEnc, state.location);
    assert(succeeded(result));
  }
  auto dstTy = RankedTensorType::get(shape, srcTy.getElementType(), dstEnc);
  build(builder, state, dstTy, src, false);
}

LogicalResult ReshapeOp::canonicalize(ReshapeOp op, PatternRewriter &rewriter) {
  if (op.getEfficientLayout())
    return failure();

  auto definingOp = op.getSrc().getDefiningOp();
  if (!definingOp) {
    return failure();
  }

  // reshape(expand_dims(x)) -> x
  if (auto expandDims = dyn_cast<ExpandDimsOp>(definingOp)) {
    if (op.getType() == expandDims.getSrc().getType()) {
      rewriter.replaceOp(op, expandDims.getSrc());
      return success();
    }
  }

  // reshape(reshape) -> reshape
  if (auto parentReshape = dyn_cast<ReshapeOp>(definingOp)) {
    rewriter.replaceOpWithNewOp<ReshapeOp>(
        op, op.getType(), parentReshape.getSrc(), op.getEfficientLayout());
    return success();
  }

  // reshape(splat) -> splat
  if (auto splat = dyn_cast<SplatOp>(definingOp)) {
    rewriter.replaceOpWithNewOp<SplatOp>(op, op.getType(), splat.getSrc());
    return success();
  }

  return failure();
}

OpFoldResult ReshapeOp::fold(FoldAdaptor adaptor) {
  if (getType() == getSrc().getType()) {
    // no-op
    return getSrc();
  }

  return foldViewLikeOp(*this, adaptor.getSrc());
}

LogicalResult ReshapeOp::verify() {
  auto dstTy = getType();
  auto srcTy = getSrc().getType();
  if (getType().getNumElements() != srcTy.getNumElements()) {
    return emitError(
        "number of src and dst elements of reshape must be the same");
  }

  Attribute srcEnc = srcTy.getEncoding();
  Attribute dstEnc = dstTy.getEncoding();
  if (!!srcEnc != !!dstEnc) {
    return emitError("Op requires that either (a) src and dst both have "
                     "encodings, or (b) neither does.");
  }

  if (!srcEnc) {
    return success();
  }

  // Check that we can infer the dst encoding from the src encoding and that the
  // inferred dst encoding is the same as the given dst encoding.
  Attribute inferredDstEnc;
  auto layoutInterface =
      cast<DialectInferLayoutInterface>(&srcEnc.getDialect());
  auto result = layoutInterface->inferReshapeOpEncoding(
      srcTy.getShape(), srcEnc, dstTy.getShape(), inferredDstEnc, getLoc());
  if (failed(result))
    return failure();
  return layoutInterface->verifyLayoutsAreEqual(
      dstTy.getShape(), inferredDstEnc, dstEnc, getLoc());
}

//-- FpToFpOp --

// Fold FpToFpOp when the input operand is a constant zero.
OpFoldResult FpToFpOp::fold(FoldAdaptor adaptor) {
  auto srcVal = getSrc();
  auto dstTy = getType();
  // Fold trivial cast
  if (srcVal.getType() == dstTy) {
    return srcVal;
  }

  auto resElemType = cast<FloatType>(getElementTypeOrSelf(getType()));
  const llvm::fltSemantics &semantic = resElemType.getFloatSemantics();

  if (matchPattern(srcVal, m_PosZeroFloat())) {
    llvm::APFloat posZero =
        llvm::APFloat::getZero(semantic, /*negative=*/false);
    if (auto tensorTy = dyn_cast<RankedTensorType>(dstTy))
      return DenseElementsAttr::get(tensorTy, posZero);
    return Builder(getContext()).getFloatAttr(resElemType, posZero);
  }

  if (matchPattern(srcVal, m_NegZeroFloat())) {
    llvm::APFloat negZero = llvm::APFloat::getZero(semantic, /*negative=*/true);
    if (auto tensorTy = dyn_cast<RankedTensorType>(dstTy))
      return DenseElementsAttr::get(tensorTy, negZero);
    return Builder(getContext()).getFloatAttr(resElemType, negZero);
  }

  return {};
}

LogicalResult FpToFpOp::verify() {
  unsigned srcWidth = getElementTypeOrSelf(getSrc()).getIntOrFloatBitWidth();
  unsigned dstWidth = getElementTypeOrSelf(getType()).getIntOrFloatBitWidth();
  if (dstWidth < srcWidth && !getRounding())
    return emitError("Rounding mode is required for FP downcast");
  if (dstWidth > srcWidth && getRounding())
    return emitError("Rounding mode is not allowed for FP upcast");
  return success();
}

LogicalResult FpSanHomomorphicCastOp::verify() {
  unsigned srcWidth =
      getElementTypeOrSelf(getInput().getType()).getIntOrFloatBitWidth();
  unsigned dstWidth = getElementTypeOrSelf(getType()).getIntOrFloatBitWidth();
  if (dstWidth > srcWidth)
    return emitOpError("destination must not be wider than input");
  return success();
}

//-- BitcastOp --
OpFoldResult BitcastOp::fold(FoldAdaptor adaptor) {
  if (getSrc().getType() == getType())
    return getSrc();
  return {};
}

LogicalResult BitcastOp::verify() {
  // Bitcast only allows conversion between types with the same bit width.
  Type dstType = getType();
  Type srcType = getSrc().getType();
  // Strip tensor shapes; SameOperandsAndResultShape guarantees shapes match.
  if (auto dstTensorType = dyn_cast<RankedTensorType>(dstType))
    dstType = dstTensorType.getElementType();
  if (auto srcTensorType = dyn_cast<RankedTensorType>(srcType))
    srcType = srcTensorType.getElementType();
  bool dstIsPtr = isa<triton::PointerType>(dstType);
  bool srcIsPtr = isa<triton::PointerType>(srcType);
  if (dstIsPtr || srcIsPtr) {
    // Bitcast supports pointer-to-pointer conversions but not
    // pointer-to-scalar.
    if (dstIsPtr && srcIsPtr) {
      if (triton::getAddressSpace(dstType) != triton::getAddressSpace(srcType))
        return emitError(
            "Cannot bitcast pointer between different address spaces");
      return success();
    }
    return emitError("Cannot bitcast pointer to non-pointer type");
  }
  unsigned dstBits = getIntOrFloatOrPtrBitWidth(dstType);
  unsigned srcBits = getIntOrFloatOrPtrBitWidth(srcType);
  if (dstBits != srcBits) {
    return emitError("Cannot bitcast data-type of size ")
           << srcBits << " to data-type of size " << dstBits;
  }
  return success();
}

//-- BroadcastOp --
void BroadcastOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                              MLIRContext *context) {
  results.add<BroadcastSplatPattern, BroadcastBroadcastPattern>(context);
}

OpFoldResult BroadcastOp::fold(FoldAdaptor adaptor) {
  if (getType() == getSrc().getType()) {
    // no-op
    return getSrc();
  }

  auto value = adaptor.getSrc();
  if (!value)
    return {};

  if (auto denseElemsAttr = dyn_cast<SplatElementsAttr>(value)) {
    auto shapedType = cast<ShapedType>(getType());
    return denseElemsAttr.resizeSplat(shapedType);
  }
  return {};
}

LogicalResult BroadcastOp::verify() {
  auto src = getSrc();
  auto srcTensorType = cast<RankedTensorType>(src.getType());
  auto srcShape = srcTensorType.getShape();
  auto result = getResult();
  auto resultTensorType = cast<RankedTensorType>(result.getType());
  auto resultShape = resultTensorType.getShape();
  if (srcShape.size() != resultShape.size()) {
    return emitError("rank of source must be same as rank of result");
  }
  for (size_t i = 0; i < srcShape.size(); i++) {
    if (srcShape[i] != 1 && srcShape[i] != resultShape[i]) {
      return emitError("Different dimensions at index ")
             << i << " between source and result.  "
             << "Broadcast requires the source dimension to be 1.";
    }
  }
  auto srcEncoding = srcTensorType.getEncoding();
  if (srcEncoding && resultTensorType.getEncoding()) {
    auto interface =
        cast<DialectInferLayoutInterface>(&srcEncoding.getDialect());
    if (failed(interface->verifyBroadcastOpEncoding(srcTensorType,
                                                    resultTensorType)))
      return emitOpError("requires matching source and result layouts up to "
                         "broadcasting");
  }
  return success();
}

//-- AddPtrOp --
OpFoldResult AddPtrOp::fold(FoldAdaptor adaptor) {
  // addptr(ptr, 0) -> ptr
  if (matchPattern(adaptor.getOffset(), m_Zero())) {
    return getPtr();
  }
  return {};
}

//-- MakeTensorDescOp --
void MakeTensorDescOp::build(OpBuilder &builder, OperationState &state,
                             Value base, ValueRange shape, ValueRange strides,
                             ArrayRef<int32_t> blockShape, bool isSignedInteger,
                             triton::PaddingOption padding) {
  auto ptrTy = dyn_cast<triton::PointerType>(base.getType());
  if (!ptrTy) {
    llvm::report_fatal_error("Expected pointer type");
  }
  auto elemTy = ptrTy.getPointeeType();
  SmallVector<int64_t> blockShape64(blockShape);
  auto descTy = TensorDescType::get(blockShape64, elemTy, isSignedInteger);
  auto paddingAttr = PaddingOptionAttr::get(builder.getContext(), padding);
  return build(builder, state, descTy, base, shape, strides, paddingAttr);
}

//-- IntToPtrOp --
// Pattern 1: int_to_ptr(ptr_to_int(ptr)) -> ptr
// Eliminates round-trip pointer conversions
struct CanonicalizeIntToPtrOfPtrToInt : public OpRewritePattern<IntToPtrOp> {
  CanonicalizeIntToPtrOfPtrToInt(MLIRContext *context)
      : OpRewritePattern<IntToPtrOp>(context, 1) {}

  LogicalResult matchAndRewrite(IntToPtrOp intToPtrOp,
                                PatternRewriter &rewriter) const override {
    // Match: int_to_ptr(ptr_to_int(ptr))
    auto ptrToIntOp = intToPtrOp.getSrc().getDefiningOp<PtrToIntOp>();
    if (!ptrToIntOp)
      return failure();
    rewriter.replaceOpWithNewOp<BitcastOp>(intToPtrOp, intToPtrOp.getType(),
                                           ptrToIntOp.getSrc());
    return success();
  }
};

// Pattern 2: int_to_ptr(addi(val, constant_offset)) -> addptr(int_to_ptr(val),
// element_offset). Only when offset is constant and divisible by element size
struct CanonicalizeIntToPtrWithAdd : public OpRewritePattern<IntToPtrOp> {
  CanonicalizeIntToPtrWithAdd(MLIRContext *context)
      : OpRewritePattern<IntToPtrOp>(context, 1) {}

  LogicalResult matchAndRewrite(IntToPtrOp intToPtrOp,
                                PatternRewriter &rewriter) const override {
    // Match: int_to_ptr(addi(val, constant_offset))
    auto addOp = intToPtrOp.getSrc().getDefiningOp<arith::AddIOp>();
    if (!addOp)
      return failure();

    Value intValue = addOp.getLhs();
    Value offsetValue = addOp.getRhs();

    // Get the element size from the result pointer type
    auto resultType = intToPtrOp.getType();
    auto ptrType = cast<PointerType>(getElementTypeOrSelf(resultType));
    int64_t elemSizeBits = triton::getPointeeBitWidth(ptrType);
    int64_t elemSizeBytes = std::max<int64_t>(1, elemSizeBits / 8);

    // Check if offset is a constant (either directly or via splat)
    // Only apply canonicalization for constant offsets
    std::optional<int64_t> constantByteOffset;
    if (auto constOp = offsetValue.getDefiningOp<arith::ConstantOp>()) {
      if (auto intAttr = dyn_cast<IntegerAttr>(constOp.getValue())) {
        constantByteOffset = intAttr.getValue().getSExtValue();
      } else if (auto splatAttr =
                     dyn_cast<SplatElementsAttr>(constOp.getValue())) {
        constantByteOffset =
            splatAttr.getSplatValue<IntegerAttr>().getValue().getSExtValue();
      }
    }

    if (!constantByteOffset.has_value())
      return failure(); // Only handle constant offsets

    // Check if the byte offset is divisible by element size
    if (constantByteOffset.value() % elemSizeBytes != 0)
      return failure();

    // Compute element offset at compile time
    int64_t elementOffset = constantByteOffset.value() / elemSizeBytes;

    // Create int_to_ptr(val) for the base
    auto loc = intToPtrOp.getLoc();
    Value basePtr = IntToPtrOp::create(rewriter, loc, resultType, intValue);

    // Create the element offset constant
    Value elementOffsetValue;

    // Get the integer type from the offset value to match its type
    Type offsetElemType;
    if (auto tensorType = dyn_cast<RankedTensorType>(offsetValue.getType())) {
      offsetElemType = tensorType.getElementType();
    } else {
      offsetElemType = offsetValue.getType();
    }

    if (auto tensorType = dyn_cast<RankedTensorType>(resultType)) {
      // Create a splat constant for tensor types, matching the offset's type
      auto offsetAttr = rewriter.getIntegerAttr(offsetElemType, elementOffset);
      auto splatType = RankedTensorType::get(
          tensorType.getShape(), offsetElemType, tensorType.getEncoding());
      auto splatAttr = SplatElementsAttr::get(splatType, offsetAttr);
      elementOffsetValue = arith::ConstantOp::create(rewriter, loc, splatAttr);
    } else {
      // Scalar case
      elementOffsetValue = arith::ConstantOp::create(
          rewriter, loc,
          rewriter.getIntegerAttr(offsetElemType, elementOffset));
    }

    // Replace with addptr(int_to_ptr(val), element_offset)
    rewriter.replaceOpWithNewOp<AddPtrOp>(intToPtrOp, resultType, basePtr,
                                          elementOffsetValue);
    return success();
  }
};

void IntToPtrOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                             MLIRContext *context) {
  results.add<CanonicalizeIntToPtrOfPtrToInt, CanonicalizeIntToPtrWithAdd>(
      context);
}

// The following ops, including `call`, `func`, and `return` are copied and
// modified from
// https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Func/IR/FuncOps.cpp
// We could revert it back once MLIR has a better inliner interface.
//-- FuncOp --
void FuncOp::build(OpBuilder &builder, OperationState &state, StringRef name,
                   FunctionType type, ArrayRef<NamedAttribute> attrs,
                   ArrayRef<DictionaryAttr> argAttrs) {
  state.addAttribute(SymbolTable::getSymbolAttrName(),
                     builder.getStringAttr(name));
  state.addAttribute(getFunctionTypeAttrName(state.name), TypeAttr::get(type));
  state.attributes.append(attrs.begin(), attrs.end());
  state.addRegion();

  if (argAttrs.empty())
    return;
  assert(type.getNumInputs() == argAttrs.size());
  call_interface_impl::addArgAndResultAttrs(
      builder, state, argAttrs, /*resultAttrs=*/{},
      getArgAttrsAttrName(state.name), getResAttrsAttrName(state.name));
}

ParseResult FuncOp::parse(OpAsmParser &parser, OperationState &result) {
  auto buildFuncType =
      [](Builder &builder, ArrayRef<Type> argTypes, ArrayRef<Type> results,
         function_interface_impl::VariadicFlag,
         std::string &) { return builder.getFunctionType(argTypes, results); };

  return function_interface_impl::parseFunctionOp(
      parser, result, /*allowVariadic=*/false,
      getFunctionTypeAttrName(result.name), buildFuncType,
      getArgAttrsAttrName(result.name), getResAttrsAttrName(result.name));
}

void FuncOp::print(OpAsmPrinter &printer) {
  function_interface_impl::printFunctionOp(
      printer, *this, /*isVariadic=*/false, getFunctionTypeAttrName(),
      getArgAttrsAttrName(), getResAttrsAttrName());
}

// -- CallOp --
LogicalResult CallOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  // Check that the callee attribute was specified.
  auto fnAttr = (*this).getProperties().callee;
  if (!fnAttr)
    return emitOpError("requires a 'callee' symbol reference attribute");
  FuncOp fn = symbolTable.lookupNearestSymbolFrom<FuncOp>(*this, fnAttr);
  if (!fn)
    return emitOpError() << "'" << fnAttr.getValue()
                         << "' does not reference a valid function";

  // Verify that the operand and result types match the callee.
  auto fnType = fn.getFunctionType();
  if (fnType.getNumInputs() != getNumOperands())
    return emitOpError("incorrect number of operands for callee");

  for (unsigned i = 0, e = fnType.getNumInputs(); i != e; ++i)
    if (getOperand(i).getType() != fnType.getInput(i))
      return emitOpError("operand type mismatch: expected operand type ")
             << fnType.getInput(i) << ", but provided "
             << getOperand(i).getType() << " for operand number " << i;

  if (fnType.getNumResults() != getNumResults())
    return emitOpError("incorrect number of results for callee");

  for (unsigned i = 0, e = fnType.getNumResults(); i != e; ++i)
    if (getResult(i).getType() != fnType.getResult(i)) {
      auto diag = emitOpError("result type mismatch at index ") << i;
      diag.attachNote() << "      op result types: " << getResultTypes();
      diag.attachNote() << "function result types: " << fnType.getResults();
      return diag;
    }

  return success();
}

// -- ReturnOp --
LogicalResult ReturnOp::verify() {
  auto function = cast<FuncOp>((*this)->getParentOp());

  // The operand number and types must match the function signature.
  const auto &results = function.getFunctionType().getResults();
  if (getNumOperands() != results.size())
    return emitOpError("has ")
           << getNumOperands() << " operands, but enclosing function (@"
           << function.getName() << ") returns " << results.size();

  for (unsigned i = 0, e = results.size(); i != e; ++i)
    if (getOperand(i).getType() != results[i])
      return emitError() << "type of return operand " << i << " ("
                         << getOperand(i).getType()
                         << ") doesn't match function result type ("
                         << results[i] << ")"
                         << " in function @" << function.getName();

  return success();
}

// -- JoinOp --

void JoinOp::build(OpBuilder &builder, OperationState &state, Value lhs,
                   Value rhs) {
  auto lhsTy = cast<RankedTensorType>(lhs.getType());
  SmallVector<int64_t> retShape(lhsTy.getShape());
  retShape.push_back(2);

  Attribute srcEnc = lhsTy.getEncoding();
  Attribute retEnc;
  if (srcEnc) {
    if (failed(cast<DialectInferLayoutInterface>(&srcEnc.getDialect())
                   ->inferDefaultJoinOpEncoding(
                       srcEnc, retEnc, lhsTy.getShape(), state.location))) {
      llvm_unreachable("failed to infer join encoding");
    }
  }
  auto retTy = RankedTensorType::get(retShape, lhsTy.getElementType(), retEnc);
  JoinOp::build(builder, state, retTy, lhs, rhs);
}

LogicalResult JoinOp::verify() {
  RankedTensorType srcTy = getLhs().getType();
  SmallVector<int64_t> retShape(srcTy.getShape());
  retShape.push_back(2);

  RankedTensorType retTy = getType();
  if (SmallVector<int64_t>(retTy.getShape()) != retShape) {
    return emitOpError("result shape must be (")
           << retShape << "), but got " << retTy.getShape();
  }
  if (retTy.getElementType() != srcTy.getElementType()) {
    return emitOpError("result element type must match the input element type");
  }
  Attribute retEnc = retTy.getEncoding();
  if (!retEnc) {
    if (srcTy.getEncoding()) {
      return emitOpError("result encoding must be specified");
    }
    return success();
  }
  // There are multiple correct destination layout for a given source layout but
  // there is only one correct source layout (modulo broadcasting) for a given
  // destination layout. So we verify that the source layout match the
  // destination layout.
  Attribute srcEnc;
  Location location = getLoc();
  if (cast<DialectInferLayoutInterface>(&retEnc.getDialect())
          ->inferSplitOpEncoding(retEnc, srcEnc, retShape, location)
          .failed()) {
    return failure();
  }

  if (cast<triton::DialectInferLayoutInterface>(&srcEnc.getDialect())
          ->verifyLayoutsAreEqual(srcTy.getShape(), srcEnc, srcTy.getEncoding(),
                                  {}, /*ignoreRegBroadcast=*/true)
          .failed()) {
    return emitOpError("incompatible join layout");
  }
  return success();
}

OpFoldResult JoinOp::fold(FoldAdaptor adaptor) {
  // join(split(x)[0], split(x)[1]) -> x
  // Only fold when both operands are exactly the two results of a single split
  // and the reconstructed type matches, so layout encodings are preserved.
  auto lhsSplit = getLhs().getDefiningOp<SplitOp>();
  auto rhsSplit = getRhs().getDefiningOp<SplitOp>();
  if (lhsSplit && lhsSplit == rhsSplit && getLhs() == lhsSplit.getOutLHS() &&
      getRhs() == lhsSplit.getOutRHS() &&
      lhsSplit.getSrc().getType() == getType())
    return lhsSplit.getSrc();
  return {};
}

// -- SplitOp --
bool SplitOp::isCompatibleReturnTypes(TypeRange lhs, TypeRange rhs) {
  for (auto [lhs, rhs] : llvm::zip_equal(lhs, rhs)) {
    auto lhsTy = cast<RankedTensorType>(lhs);
    auto rhsTy = cast<RankedTensorType>(rhs);
    if (lhsTy.getShape() != rhsTy.getShape() ||
        lhsTy.getElementType() != rhsTy.getElementType())
      return false;

    auto lhsEnc = lhsTy.getEncoding();
    auto rhsEnc = rhsTy.getEncoding();
    if (!lhsEnc || !rhsEnc) {
      if (lhsEnc || rhsEnc)
        return false;
      continue;
    }

    if (failed(cast<DialectInferLayoutInterface>(&lhsEnc.getDialect())
                   ->verifyLayoutsAreEqual(lhsTy.getShape(), lhsEnc, rhsEnc, {},
                                           /*ignoreRegBroadcast=*/true)))
      return false;
  }
  return true;
}

LogicalResult SplitOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location,
    SplitOp::Adaptor adaptor, SmallVectorImpl<Type> &inferredReturnTypes) {
  auto srcTy = cast<RankedTensorType>(adaptor.getSrc().getType());
  auto srcShape = srcTy.getShape();

  if (srcShape.empty() || srcShape.back() != 2) {
    return emitOptionalError(location,
                             "last dimension of input tensor must be 2");
  }
  ArrayRef<int64_t> retShape(srcShape.begin(), srcShape.end() - 1);

  Attribute srcEnc = srcTy.getEncoding();
  Attribute retEnc;
  if (srcEnc) {
    if (cast<DialectInferLayoutInterface>(&srcEnc.getDialect())
            ->inferSplitOpEncoding(srcEnc, retEnc, srcTy.getShape(), location)
            .failed()) {
      return failure();
    }
  }
  auto retTy = RankedTensorType::get(retShape, srcTy.getElementType(), retEnc);
  inferredReturnTypes.push_back(retTy);
  inferredReturnTypes.push_back(retTy);
  return success();
}

LogicalResult SplitOp::fold(FoldAdaptor adaptor,
                            SmallVectorImpl<OpFoldResult> &results) {
  // split(join(a, b)) -> (a, b)
  // Guard on exact type equality so we never silently drop a layout conversion.
  if (auto join = getSrc().getDefiningOp<JoinOp>()) {
    if (join.getLhs().getType() == getOutLHS().getType() &&
        join.getRhs().getType() == getOutRHS().getType()) {
      results.push_back(join.getLhs());
      results.push_back(join.getRhs());
      return success();
    }
  }
  return failure();
}

// -- ElementwiseInlineAsmOp --
void ElementwiseInlineAsmOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  if (getPure())
    return;
  effects.emplace_back(MemoryEffects::Read::get());
  effects.emplace_back(MemoryEffects::Write::get());
  for (OpOperand &operand : getOperation()->getOpOperands())
    if (auto *interface = dyn_cast<DialectInlineAsmInterface>(
            &operand.get().getType().getDialect()))
      interface->getOperandEffects(operand, effects);
}

LogicalResult verifyInlineAsmOperands(Operation *op, bool isPure) {
  for (OpOperand &operand : op->getOpOperands())
    if (auto *interface = dyn_cast<DialectInlineAsmInterface>(
            &operand.get().getType().getDialect()))
      if (failed(interface->verifyOperand(operand, isPure)))
        return failure();
  return success();
}

Speculation::Speculatability ElementwiseInlineAsmOp::getSpeculatability() {
  if (getPure())
    return Speculation::Speculatable;
  return Speculation::NotSpeculatable;
}

LogicalResult ElementwiseInlineAsmOp::verify() {
  if (getPackedElement() <= 0)
    return emitOpError("packed_element must be positive");
  RankedTensorType tensorType;
  for (Type type : llvm::concat<Type>(getOperandTypes(), getResultTypes())) {
    auto tensor = dyn_cast<RankedTensorType>(type);
    if (!tensor)
      continue;
    if (tensorType && tensor.getShape() != tensorType.getShape())
      return emitOpError("requires matching tensor shapes");
    if (tensorType && tensor.getEncoding() != tensorType.getEncoding())
      return emitOpError("requires matching tensor encodings");
    tensorType = tensor;
    size_t numInputElems = tensor.getNumElements();
    if (numInputElems % getPackedElement() != 0) {
      return emitError("number of input elements ")
             << numInputElems
             << " must be a multiple of the op's packed_element attribute, "
             << getPackedElement();
    }
  }
  return verifyInlineAsmOperands(*this, getPure());
}

// -- ExternElementwiseOp --
void ExternElementwiseOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  if (getPure())
    return;
  effects.emplace_back(MemoryEffects::Write::get());
  effects.emplace_back(MemoryEffects::Read::get());
}

Speculation::Speculatability ExternElementwiseOp::getSpeculatability() {
  if (getPure())
    return Speculation::Speculatable;
  return Speculation::NotSpeculatable;
}

// -- GatherOp --
LogicalResult GatherOp::verify() {
  RankedTensorType indicesTy = getIndices().getType();
  RankedTensorType srcTy = getSrc().getType();
  RankedTensorType resTy = getResult().getType();

  if (indicesTy.getShape() != resTy.getShape()) {
    return emitOpError("indices and output shapes must match");
  }
  if (indicesTy.getEncoding() != resTy.getEncoding()) {
    return emitOpError("indices and output encodings must match");
  }
  if (srcTy.getElementType() != resTy.getElementType()) {
    return emitOpError("input and output element types must match");
  }
  if (srcTy.getRank() != indicesTy.getRank()) {
    return emitOpError("input and indices ranks must match");
  }
  if (getAxis() >= srcTy.getRank()) {
    return emitOpError("gather dimension must be less than the input rank");
  }
  for (uint32_t dim = 0; dim < indicesTy.getRank(); ++dim) {
    if (dim == getAxis())
      continue;
    if (indicesTy.getShape()[dim] != srcTy.getShape()[dim]) {
      return emitOpError("indices dimension ")
             << dim << " must match the corresponding input dimension";
    }
  }

  return success();
}

LogicalResult GatherOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, ValueRange operands,
    DictionaryAttr attributes, PropertyRef properties, RegionRange regions,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  GatherOpAdaptor adaptor(operands, attributes, properties, regions);
  auto indicesType = cast<RankedTensorType>(adaptor.getIndices().getType());
  auto srcType = cast<RankedTensorType>(adaptor.getSrc().getType());

  // Shape and encoding of the indices with the element type of the src.
  inferredReturnTypes.push_back(indicesType.clone(srcType.getElementType()));
  return success();
}

// -- DescriptorGatherOp
LogicalResult verifyGatherScatterResultType(Operation *op,
                                            ShapedType resultType,
                                            ShapedType indicesType) {
  if (indicesType.getRank() != 1)
    return op->emitOpError("x offsets must be a 1D tensor, but got ")
           << indicesType;
  if (resultType.getRank() != 2)
    return op->emitOpError("result must be a 2D tensor, but got ")
           << resultType;

  // The swizzling of TMA accesses matches that of the MMAv3 shared memory
  // layouts. However, these have minimum size requirements.
  // TODO: We can support smaller gather sizes by padding the `local_alloc` this
  // lowers to to the nearest minimum tile size.
  if (unsigned rows = resultType.getShape()[0]; rows < 8) {
    return op->emitOpError("must have at least 8 rows, but got ") << rows;
  }

  Type dtype = resultType.getElementType();
  unsigned bitWidth = getIntOrFloatOrPtrBitWidth(dtype);
  if (bitWidth > 32)
    return op->emitOpError("TMA dtype cannot be greater than 32 bits");

  unsigned minCols = 32 / bitWidth * 8;
  if (unsigned cols = resultType.getShape()[1]; cols < minCols) {
    return op->emitOpError("must have at least ")
           << minCols << " columns for " << dtype << ", but got " << cols;
  }

  if (resultType.getShape()[0] != indicesType.getShape()[0]) {
    return op->emitOpError("result tensor must have as many rows as indices (")
           << indicesType.getShape()[0] << "), but got " << resultType;
  }

  return success();
}

LogicalResult verifyGatherScatterOp(Operation *op, ShapedType blockType,
                                    ShapedType resultType,
                                    ShapedType indicesType) {
  // Gather from `!tt.tensordesc<1xMxdtype>`.
  if (blockType.getRank() != 2) {
    return op->emitOpError("descriptor block must be a 2D tensor, but got ")
           << blockType;
  }
  if (blockType.getShape()[0] != 1) {
    return op->emitOpError("descriptor block must have exactly 1 row, but got ")
           << blockType;
  }

  // With x offsets `tensor<Nxinttype>` into `tensor<NxMxdtype>`.
  if (failed(verifyGatherScatterResultType(op, resultType, indicesType)))
    return failure();

  if (resultType.getShape()[1] != blockType.getShape()[1]) {
    return op->emitOpError("result tensor number of columns must match block (")
           << blockType.getShape()[1] << "), but got " << resultType;
  }
  if (resultType.getElementType() != blockType.getElementType()) {
    return op->emitOpError("result tensor element type must match block (")
           << blockType.getElementType() << "), but got " << resultType;
  }

  return success();
}

LogicalResult DescriptorGatherOp::verify() {
  return verifyGatherScatterOp(*this,
                               getDesc().getType().getSignlessBlockType(),
                               getResult().getType(), getXOffsets().getType());
}

// -- DescriptorScatterOp --
LogicalResult DescriptorScatterOp::verify() {
  return verifyGatherScatterOp(*this,
                               getDesc().getType().getSignlessBlockType(),
                               getSrc().getType(), getXOffsets().getType());
}

// -- DescriptorLoadOp --
LogicalResult verifyDescriptorLoadStoreOp(Operation *op,
                                          TensorDescInterface desc,
                                          ShapedType tensor) {
  RankedTensorType block = desc.getSignlessBlockType();
  if (isFP6(block.getElementType())) {
    if (!isa<DescriptorStoreOp>(op) || !tensor.getElementType().isInteger(8))
      return op->emitOpError(
          "packed FP6 descriptors require stores of i8 codes");
  } else if (block.getElementType() != tensor.getElementType()) {
    return op->emitOpError("descriptor block and tensor element types must "
                           "match, but got descriptor element type ")
           << block.getElementType() << " and tensor element type "
           << tensor.getElementType();
  }

  // The tensor must have the block's shape, except that rank-reducing accesses
  // may drop leading unit dimensions of the block.
  ArrayRef<int64_t> blockShape = block.getShape();
  ArrayRef<int64_t> tensorShape = tensor.getShape();
  ArrayRef<int64_t> keptBlockShape = blockShape;
  if (blockShape.size() > tensorShape.size()) {
    size_t numDropped = blockShape.size() - tensorShape.size();
    if (llvm::all_of(blockShape.take_front(numDropped),
                     [](int64_t size) { return size == 1; }))
      keptBlockShape = blockShape.drop_front(numDropped);
  }
  if (keptBlockShape != tensorShape)
    return op->emitOpError("descriptor block shape [")
           << blockShape << "] and tensor shape [" << tensorShape
           << "] must match up to leading unit dimensions of the block";
  return success();
}

LogicalResult DescriptorLoadOp::verify() {
  return verifyDescriptorLoadStoreOp(*this, getDesc().getType(), getType());
}

// -- DescriptorStoreOp --
LogicalResult DescriptorStoreOp::verify() {
  return verifyDescriptorLoadStoreOp(*this, getDesc().getType(),
                                     getSrc().getType());
}

// -- DescriptorReduceOp --
LogicalResult DescriptorReduceOp::verify() {
  return verifyDescriptorLoadStoreOp(*this, getDesc().getType(),
                                     getSrc().getType());
}

} // namespace triton
} // namespace mlir
