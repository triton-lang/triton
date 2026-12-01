/*
 * Copyright (c) 2023 NVIDIA Corporation & Affiliates. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Support/LLVM.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/TargetInfoBase.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/SparseMma.h"
#include "triton/Dialect/TritonGPU/IR/TritonGPUInterfaces.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/NvmmaSmemAttrs.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/TMAUtils.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/TargetFeatures.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/TensorMemoryUtils.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/TritonNvidiaGPUOpInterfaces.cpp.inc"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/TMAUtilities.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/StrUtil.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir::triton::gpu;

namespace mlir {
namespace triton {
namespace nvidia_gpu {

static LogicalResult verifyTcgen05Target(Operation *op) {
  auto targetInfo =
      TargetInfoBase::fromModuleOp(op->getParentOfType<ModuleOp>());
  if (targetInfo && !targetInfo->supportsTcgen05())
    return op->emitOpError("requires tcgen05 support");
  return success();
}

// -- PackedArithOp --
namespace {
constexpr llvm::StringLiteral Half = "hb";
constexpr llvm::StringLiteral X2 = "fhb";
constexpr llvm::StringLiteral Alternate = "542u";
constexpr llvm::StringLiteral AlternateResult = "54";

struct PackedArithSignatureRule {
  llvm::StringLiteral operations;
  StringRef resultTypes;
  StringRef operandTypes[3];
  llvm::StringLiteral modifiers;
  unsigned operandSuffixes;
};
} // namespace

static const PackedArithTypeInfo &getPackedArithTypeInfo(Type elementType) {
  static const struct {
    TypeID type;
    PackedArithTypeInfo info;
  } types[] = {
      {TypeID::get<Float32Type>(), {"f32x2", 2, 64, 'f'}},
      {TypeID::get<Float16Type>(), {"f16x2", 2, 32, 'h'}},
      {TypeID::get<BFloat16Type>(), {"bf16x2", 2, 32, 'b'}},
      {TypeID::get<Float8E5M2Type>(), {"e5m2x4", 4, 32, '5'}},
      {TypeID::get<Float8E4M3FNType>(), {"e4m3x4", 4, 32, '4'}},
      {TypeID::get<IntegerType>(), {"e2m1x4", 4, 16, '2'}},
      {TypeID::get<Float8E8M0FNUType>(), {"ue8m0x4", 4, 32, 'u'}},
  };
  for (const auto &type : types)
    if (elementType.getTypeID() == type.type)
      return type.info;
  llvm_unreachable("unsupported packed arithmetic element type");
}

static FailureOr<PackedArithInstructionSpec>
resolvePackedArithInstructionSpec(PackedArithOp op) {
  auto kind = op.getOpKind();
  const auto *result = &getPackedArithTypeInfo(op.getType().getElementType());
  SmallVector<const PackedArithTypeInfo *, 3> operands;
  for (Value operand : op.getOperands())
    operands.push_back(&getPackedArithTypeInfo(
        cast<RankedTensorType>(operand.getType()).getElementType()));

  // clang-format off
  static constexpr PackedArithSignatureRule signatures[] = {
      // operations       result           operands                     modifiers  suffixes
      {"add sub mul",    X2,              {"=", "="},                  "",        0},
      {"fma",            X2,              {"=", "=", "="},             "rn",      0},
      {"min max",        Half,            {"=", "="},                  "",        0},
      {"add sub",        "f",             {Half, "f"},                 "",        2},
      {"add sub",        "h",             {"f", "f"},                  "rz.ftz",  2},
      {"add sub",        "b",             {"f", "f"},                  "rz",      2},
      {"mul",            "h",             {"f", "f"},                  "ftz.rz",  2},
      {"mul",            "b",             {"f", "f"},                  "rz",      2},
      {"mul",            Half,            {"=", "!"},                  "",        2},
      {"fma",            "f",             {Half, "f", "f"},            "rn",      3},
      {"add sub",        AlternateResult, {Alternate, "="},            "",        1},
      {"mul",            AlternateResult, {Alternate, Alternate},      "",        2},
      {"fma",            AlternateResult, {Alternate, Alternate, "="}, "",        2},
  };
  // clang-format on

  auto matches = [result](StringRef types, const PackedArithTypeInfo *info) {
    if (types == "=")
      return info == result;
    if (types == "!")
      return info != result && Half.contains(info->kind);
    return types.contains(info->kind);
  };
  for (const PackedArithSignatureRule &signature : signatures) {
    if (!StringRef(signature.operations)
             .contains(stringifyPackedArithOpKind(kind)) ||
        !matches(signature.resultTypes, result))
      continue;
    auto types = ArrayRef(signature.operandTypes).take_front(operands.size());
    if (!llvm::all_of(llvm::zip_equal(operands, types), [&](auto pair) {
          return matches(std::get<1>(pair), std::get<0>(pair));
        }))
      continue;
    return PackedArithInstructionSpec{result, std::move(operands),
                                      signature.modifiers,
                                      signature.operandSuffixes};
  }
  return failure();
}

PackedArithInstructionSpec getPackedArithInstructionSpec(PackedArithOp op) {
  auto spec = resolvePackedArithInstructionSpec(op);
  assert(succeeded(spec) && "expected a verified packed arithmetic operation");
  return std::move(*spec);
}

static std::optional<unsigned> inferPackedArithFp4Axis(PackedArithOp op) {
  auto resultShape = op.getType().getShape();
  std::optional<unsigned> axis;
  for (Value operand : op.getOperands()) {
    auto type = cast<RankedTensorType>(operand.getType());
    if (!type.getElementType().isInteger(8))
      continue;
    if (type.getRank() != resultShape.size())
      return std::nullopt;
    auto shape = type.getShape();
    auto [sourceDim, resultDim] = llvm::mismatch(shape, resultShape);
    if (sourceDim == shape.end())
      return std::nullopt;
    unsigned differing = std::distance(shape.begin(), sourceDim);
    if (2 * *sourceDim != *resultDim ||
        !llvm::equal(shape.drop_front(differing + 1),
                     resultShape.drop_front(differing + 1)) ||
        (axis && *axis != differing))
      return std::nullopt;
    axis = differing;
  }
  return axis;
}

unsigned getPackedArithFp4Axis(PackedArithOp op) {
  auto axis = inferPackedArithFp4Axis(op);
  assert(axis && "expected a verified packed arithmetic operation with an "
                 "FP4 operand");
  return *axis;
}

LogicalResult PackedArithOp::verify() {
  unsigned expectedOperands = getOpKind() == PackedArithOpKind::FMA ? 3 : 2;
  if (getNumOperands() != expectedOperands)
    return emitOpError() << stringifyPackedArithOpKind(getOpKind())
                         << " expects " << expectedOperands
                         << " operands but got " << getNumOperands();

  auto tensorType = getResult().getType();
  const auto &resultInfo = getPackedArithTypeInfo(tensorType.getElementType());
  if (!isa_and_nonnull<DistributedEncodingTrait>(tensorType.getEncoding()))
    return emitOpError("requires a distributed tensor layout");

  auto instruction = resolvePackedArithInstructionSpec(*this);
  if (failed(instruction)) {
    auto diag = emitOpError()
                << "unsupported " << stringifyPackedArithOpKind(getOpKind())
                << " signature " << resultInfo.suffix << " <- (";
    llvm::interleaveComma(getOperands(), diag, [&](Value operand) {
      diag << getPackedArithTypeInfo(
                  cast<RankedTensorType>(operand.getType()).getElementType())
                  .suffix;
    });
    return diag << ")";
  }

  std::optional<unsigned> fp4Axis = inferPackedArithFp4Axis(*this);
  if (!fp4Axis && llvm::any_of(instruction->operands,
                               [](auto *info) { return info->isFP4(); }))
    return emitOpError("requires every fp4 operand to have the result shape "
                       "with the same single dimension halved");

  unsigned packWidth = resultInfo.lanes;
  unsigned resultRegisters = getUniqueElemsPerThread(tensorType);
  if (resultRegisters < packWidth || resultRegisters % packWidth != 0)
    return emitOpError() << "result layout must provide a multiple of "
                         << packWidth << " unique elements per thread";

  Attribute canonicalFp4Encoding;
  if (fp4Axis) {
    auto *dialect =
        tensorType.getEncoding()
            .getDialect()
            .getRegisteredInterface<triton::DialectInferLayoutInterface>();
    if (dialect &&
        failed(dialect->inferFp4ToFpOpEncoding(
            tensorType.getShape(), *fp4Axis, tensorType.getEncoding(),
            canonicalFp4Encoding, /*fwdInference=*/false, std::nullopt)))
      canonicalFp4Encoding = {};
  }

  for (auto [index, operand] : llvm::enumerate(getOperands())) {
    auto operandType = cast<RankedTensorType>(operand.getType());
    const auto &operandInfo = *instruction->operands[index];
    if (operandInfo.isFP4()) {
      if (!isa_and_nonnull<DistributedEncodingTrait>(
              operandType.getEncoding()) ||
          !canonicalFp4Encoding ||
          !areLayoutsEquivalent(
              operandType.getShape(),
              cast<LayoutEncodingTrait>(canonicalFp4Encoding),
              cast<LayoutEncodingTrait>(operandType.getEncoding())))
        return emitOpError() << "fp4 operand " << index
                             << " must have a layout compatible with the "
                                "result";
      continue;
    }
    if (operandType.getShape() != tensorType.getShape())
      return emitOpError() << "operand " << index
                           << " must have the result shape "
                           << tensorType.getShape() << ", but got "
                           << operandType.getShape();
    if (!isa_and_nonnull<LayoutEncodingTrait>(operandType.getEncoding()) ||
        !areLayoutsEquivalent(
            tensorType.getShape(),
            cast<LayoutEncodingTrait>(operandType.getEncoding()),
            cast<LayoutEncodingTrait>(tensorType.getEncoding())))
      return emitOpError() << "operand " << index
                           << " must have a layout equivalent to the result";
  }

  return success();
}

// -- WarpGroupDotOp --
LogicalResult WarpGroupDotOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, ValueRange operands,
    DictionaryAttr attributes, PropertyRef properties, RegionRange regions,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  // type is the same as the accumulator
  auto accTy = cast<RankedTensorType>(operands[2].getType());
  inferredReturnTypes.push_back(accTy);

  // verify encodings
  auto aEnc = cast<TensorOrMemDesc>(operands[0].getType()).getEncoding();
  auto bEnc = cast<MemDescType>(operands[1].getType()).getEncoding();
  auto retEnc = accTy.getEncoding();
  if (aEnc) {
    assert(bEnc);
    Dialect &dialect = aEnc.getDialect();
    auto interface = cast<DialectInferLayoutInterface>(&dialect);
    if (interface->inferDotOpEncoding(aEnc, 0, retEnc, location).failed())
      return failure();
    if (interface->inferDotOpEncoding(bEnc, 1, retEnc, location).failed())
      return failure();
  }
  return success();
}

bool WarpGroupDotOp::verifyDims() {
  int64_t storedK = getA().getType().getShape().back();
  int64_t logicalK = getB().getType().getDimSize(0);
  if (getSparsityMetadata()) {
    Type elem = getA().getType().getElementType();
    const auto &tile =
        elem.isF16() || elem.isBF16() ? kF16Sparse2To4 : kFp8Sparse2To4;
    return tile.matches(storedK, logicalK);
  }
  return storedK == logicalK;
}

LogicalResult WarpGroupDotOp::verify() {
  auto resTy = getD().getType();
  auto nvmmaEnc = dyn_cast<NvidiaMmaEncodingAttr>(resTy.getEncoding());
  if (!nvmmaEnc || !nvmmaEnc.isHopper())
    return emitOpError("WGMMA result layout must be Hopper NVMMA");

  if (!isa<NVMMASharedEncodingAttr, DotOperandEncodingAttr,
           SharedLinearEncodingAttr>(getA().getType().getEncoding()))
    return emitOpError("WGMMA A operand must have NVMMA shared or dot layout");
  if (!isa<NVMMASharedEncodingAttr, SharedLinearEncodingAttr>(
          getB().getType().getEncoding()))
    return emitOpError("WGMMA B operand must have NVMMA shared layout");

  auto numWarps = gpu::lookupNumWarps(getOperation());
  if (numWarps % 4)
    return emitOpError("WGMMA requires num_warps to be divisible by 4");

  auto retShapePerCTA = getShapePerCTA(resTy);
  int rank = retShapePerCTA.size();
  if (rank != 2)
    return emitOpError("WGMMA result shape must be 2D");
  if (retShapePerCTA[0] % 64 != 0)
    return emitOpError("WGMMA result M dimension must be divisible by 64");
  if (retShapePerCTA[1] % 8 != 0)
    return emitOpError("WGMMA result N dimension must be divisible by 8");

  if (auto sparsityMetadata = getSparsityMetadata()) {
    Type elem = getA().getType().getElementType();
    bool fp8 = isa<Float8E4M3FNType, Float8E5M2Type>(elem);
    if ((!fp8 && !elem.isF16() && !elem.isBF16()) ||
        getB().getType().getElementType() != elem ||
        !resTy.getElementType().isF32())
      return emitOpError("sparse WGMMA requires matching FP16, BF16 or FP8 "
                         "inputs and FP32 accumulation");
    // FP8 WGMMA has no transpose immediates. Both shared descriptors must
    // store K contiguously. Register A already uses the instruction layout.
    if (fp8) {
      for (auto [operand, transposed] :
           {std::pair{Value(getA()), false}, std::pair{Value(getB()), true}}) {
        if (auto mem = dyn_cast<MemDescType>(operand.getType())) {
          auto attrs = getNvmmaSmemAttrs(mem);
          if (!attrs || attrs->transposed != transposed)
            return emitOpError(
                "sparse FP8 WGMMA requires K-major shared operands");
        }
      }
    }
    const auto &tile = fp8 ? kFp8Sparse2To4 : kF16Sparse2To4;
    if (getNumCTAs(nvmmaEnc) != 1 || nvmmaEnc.getWarpsPerCTA()[1] != 1 ||
        nvmmaEnc.getInstrShape()[2] != tile.storedA ||
        sparsityMetadata.getType().getShape() !=
            ArrayRef<int64_t>({resTy.getDimSize(0), tile.logical / 32}) ||
        !sparsityMetadata.getType().getElementType().isInteger(32))
      return emitOpError(
          "invalid sparse WGMMA tile or sparsity metadata shape");
    auto layouts = getWarpSparseMmaLayouts(
        getContext(), elem.getIntOrFloatBitWidth(), resTy.getShape(), numWarps);
    if (sparsityMetadata.getType().getEncoding() != layouts[2])
      return emitOpError("invalid sparse WGMMA sparsity metadata layout");
  }

  // Verify MMA version is supported for operands.
  int mmaVersion = nvmmaEnc.getVersionMajor();
  if (!supportMMA(getA(), mmaVersion) || !supportMMA(getB(), mmaVersion))
    return emitOpError("unsupported MMA version for the given operands");

  auto aElemTy = getA().getType().getElementType();
  if (getMaxNumImpreciseAcc() < 32 &&
      (llvm::isa<Float8E5M2Type, Float8E4M3FNType>(aElemTy)) &&
      resTy.getElementType().isF32()) {
    return emitOpError("Cannot use F32 as the accumulator element type when "
                       "the max_num_imprecise_acc is less than 32");
  }

  if (auto aTensorTy = dyn_cast<RankedTensorType>(getA().getType())) {
    auto aDotOpEnc = cast<DotOperandEncodingAttr>(aTensorTy.getEncoding());
    unsigned kWidth = 32 / aTensorTy.getElementTypeBitWidth();
    if (aDotOpEnc.getKWidth() != kWidth) {
      return emitOpError("in-register LHS operand must have a kWidth of ")
             << kWidth << " but got " << aDotOpEnc.getKWidth();
    }
  }

  return success();
}

void WarpGroupDotOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  auto &a = getAMutable();
  auto &b = getBMutable();
  if (isa<MemDescType>(a.get().getType()))
    effects.push_back(makeShared<MemoryEffects::Read>(&a, SharedKind::Async));
  if (isa<MemDescType>(b.get().getType()))
    effects.push_back(makeShared<MemoryEffects::Read>(&b, SharedKind::Async));
}

bool WarpGroupDotOp::needsPartialAccumulator() {
  const auto &a = getA();
  const auto &d = getD();
  auto aElTy = cast<triton::gpu::TensorOrMemDesc>(a.getType()).getElementType();
  bool isFP8 = llvm::isa<Float8E5M2Type, Float8E4M3FNType, Float8E5M2FNUZType,
                         Float8E4M3FNUZType>(aElTy);
  bool accFP32 =
      cast<triton::gpu::TensorOrMemDesc>(d.getType()).getElementType().isF32();
  uint32_t maxNumImpreciseAcc = getMaxNumImpreciseAcc();
  return isFP8 && accFP32 &&
         maxNumImpreciseAcc <= getB().getType().getDimSize(0);
}

// -- WarpGroupDotWaitOp --
LogicalResult WarpGroupDotWaitOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, ValueRange operands,
    DictionaryAttr attributes, PropertyRef properties, RegionRange regions,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  for (Value operand : operands)
    inferredReturnTypes.push_back(operand.getType());
  return success();
}

LogicalResult WarpGroupDotWaitOp::verify() {
  if (getOperands().empty())
    return emitOpError("expected to be waiting on at least one dependency");
  return success();
}

// -- InitBarrierOp --
LogicalResult InitBarrierOp::verify() {
  if (getCount() < 1)
    return emitOpError("count must be greater than or equal to 1");
  auto barrierTy = cast<MemDescType>(getAlloc().getType());
  // We cannot place cluster barriers inside warp-specialize regions, and we
  // need to place a relaxed cluster barrier between barrier.init and the first
  // barrier use.
  bool crossCTA = barrierTy.getShape()[0] != gpu::lookupNumCTAs(getOperation());
  if (crossCTA &&
      getOperation()->getParentOfType<mlir::triton::gpu::WarpSpecializeOp>())
    return emitOpError("cannot be used inside `ttg.warp_specialize`");
  return success();
}

TypedValue<MemDescType> InitBarrierOp::getBarrier() { return getAlloc(); }

// -- InvalBarrierOp --
TypedValue<MemDescType> InvalBarrierOp::getBarrier() { return getAlloc(); }

static LogicalResult verifyBarrierFromCTA(Operation *op, Value barrier,
                                          std::optional<uint32_t> fromCTA) {
  if (!fromCTA)
    return success();

  auto barrierTy = cast<MemDescType>(barrier.getType());
  uint32_t numCTAs = gpu::lookupNumCTAs(op);
  if (*fromCTA >= numCTAs)
    return op->emitOpError("fromCTA must be in the range [0, num_ctas - 1]");

  auto expectedCGALayout =
      CGAEncodingAttr::get1DLayout(op->getContext(), numCTAs);
  if (barrierTy.getRank() != 1 || barrierTy.getNumElements() != numCTAs ||
      getCGALayout(barrierTy.getEncoding()) != expectedCGALayout)
    return op->emitOpError("fromCTA requires a 1D barrier with one element "
                           "per CTA and canonical CGA layout");
  return success();
}

template <typename BarrierOp>
static LogicalResult canonicalizeBarrierFromCTA(BarrierOp op,
                                                PatternRewriter &rewriter) {
  if (op.getFromCTA() != gpu::lookupNumCTAs(op) - 1)
    return failure();
  rewriter.modifyOpInPlace(op, [&] { op.setFromCTAAttr(IntegerAttr()); });
  return success();
}

// -- BarrierExpectOp --
LogicalResult BarrierExpectOp::verify() {
  if (failed(verifyBarrierFromCTA(*this, getAlloc(), getFromCTA())))
    return failure();
  if (getPerWarp()) {
    int numWarps = gpu::lookupNumWarps(*this);
    if (numWarps <= 1 || getSize() % numWarps != 0)
      return emitOpError("per_warp requires multiple warps and size divisible "
                         "by the warp count");
  }
  return success();
}

LogicalResult BarrierExpectOp::canonicalize(BarrierExpectOp op,
                                            PatternRewriter &rewriter) {
  if (succeeded(eraseIfPredicateIsFalse(op, rewriter)))
    return success();
  return canonicalizeBarrierFromCTA(op, rewriter);
}

TypedValue<MemDescType> BarrierExpectOp::getBarrier() { return getAlloc(); }

bool BarrierExpectOp::isPerWarp() { return getPerWarp(); }

Value BarrierExpectOp::getPredicateOperand() { return getPred(); }

void BarrierExpectOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type BarrierExpectOp::getPredicateOperandTypeLike() {
  return getPred().getType();
}

// -- WaitBarrierOp --
LogicalResult WaitBarrierOp::canonicalize(WaitBarrierOp op,
                                          PatternRewriter &rewriter) {
  // Dependencies keep allocations live even when the wait is predicated off.
  if (!op.getDeps().empty())
    return failure();
  return eraseIfPredicateIsFalse(op, rewriter);
}

TypedValue<MemDescType> WaitBarrierOp::getBarrier() { return getAlloc(); }

Value WaitBarrierOp::getPredicateOperand() { return getPred(); }

void WaitBarrierOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type WaitBarrierOp::getPredicateOperandTypeLike() {
  return IntegerType::get(getContext(), 1);
}

static LogicalResult verifyBarrierCGALayout(Operation *op, Value barrier,
                                            CGAEncodingAttr expectedCGALayout,
                                            StringRef barrierName);

// -- ArriveBarrierOp --
LogicalResult ArriveBarrierOp::verify() {
  if (getCount() < 1)
    return emitOpError("count must be greater than or equal to 1");
  if (getPerWarp() && gpu::lookupNumWarps(*this) <= 1)
    return emitOpError("per_warp requires multiple warps");
  if (isMulticast()) {
    int numCTAs = triton::gpu::lookupNumCTAs(getOperation());
    if (numCTAs <= 1)
      return emitOpError("multicast arrive requires num_ctas > 1");
    if (getMulticastCTA() > static_cast<uint32_t>(numCTAs - 1))
      return emitOpError("multicastCTA exceeds numCTAs - 1");
    auto expectedCGALayout =
        CGAEncodingAttr::get1DLayout(getContext(), numCTAs);
    if (failed(verifyBarrierCGALayout(*this, getAlloc(), expectedCGALayout,
                                      "multicast barrier")))
      return failure();
  }
  if (failed(verifyBarrierFromCTA(*this, getAlloc(), getFromCTA())))
    return failure();
  if (isMulticast() && getFromCTA() &&
      *getFromCTA() != gpu::lookupNumCTAs(getOperation()) - 1)
    return emitOpError("fromCTA cannot be combined with multicast arrive");
  return success();
}

LogicalResult ArriveBarrierOp::canonicalize(ArriveBarrierOp op,
                                            PatternRewriter &rewriter) {
  if (succeeded(eraseIfPredicateIsFalse(op, rewriter)))
    return success();
  return canonicalizeBarrierFromCTA(op, rewriter);
}

TypedValue<MemDescType> ArriveBarrierOp::getBarrier() { return getAlloc(); }

bool ArriveBarrierOp::isPerWarp() { return getPerWarp(); }

Value ArriveBarrierOp::getPredicateOperand() { return getPred(); }

void ArriveBarrierOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type ArriveBarrierOp::getPredicateOperandTypeLike() {
  return IntegerType::get(getContext(), 1);
}

// -- AsyncSharedStoreOp --
LogicalResult AsyncSharedStoreOp::verify() {
  // PTX defines weak shared::cluster st.async as UB for a one-CTA cluster.
  if (gpu::lookupNumCTAs(getOperation()) < 2)
    return emitOpError("requires at least two CTAs in the cluster");
  if (!getDst().getType().getMutableMemory())
    return emitOpError("cannot store into immutable memory");
  if (failed(triton::gpu::verifyMemoryOpTypes(*this, getSrc().getType(),
                                              getDst().getType())))
    return failure();

  auto srcTy = getSrc().getType();
  auto dstTy = getDst().getType();
  unsigned bitwidth = getIntOrFloatOrPtrBitWidth(srcTy.getElementType());

  auto regLayout = toLinearLayout(srcTy);
  auto sharedLayout = toLinearLayoutIgnoringPadding(dstTy);
  auto kBlock = StringAttr::get(getContext(), "block");
  auto cvt = invertAndComposeLocal(sharedLayout, regLayout, {kBlock});
  std::optional<int> maybeMaxVecElems;
  if (isPaddedEncoding(dstTy.getEncoding()))
    maybeMaxVecElems = getMinInterval(dstTy.getEncoding());
  auto vectorization =
      largestVectorisation(getContext(), cvt, bitwidth, maybeMaxVecElems);
  unsigned elemsPerVec = vectorization.first;
  if (elemsPerVec * bitwidth < 32)
    return emitOpError("requires a layout vectorizing stores to at least 32 "
                       "bits");
  return success();
}

TypedValue<MemDescType> AsyncSharedStoreOp::getBarrier() {
  return getMbarrier();
}

static LogicalResult verifyClusterIsMultiCTA(Operation *op) {
  int numCTAs = triton::gpu::lookupNumCTAs(op);
  if (numCTAs <= 1)
    return op->emitOpError("requires ttg.num-ctas > 1");
  return success();
}

// -- FenceMBarrierInitReleaseClusterOp --
LogicalResult FenceMBarrierInitReleaseClusterOp::verify() {
  return verifyClusterIsMultiCTA(getOperation());
}

// -- ClusterBarrierOp --
LogicalResult ClusterBarrierOp::verify() {
  return verifyClusterIsMultiCTA(getOperation());
}

// -- TMA operation verifiers --
static std::string formatCGALayout(CGAEncodingAttr cgaLayout) {
  std::string str;
  llvm::raw_string_ostream os(str);
  auto kBlock = StringAttr::get(cgaLayout.getContext(), "block");
  os << "[";
  llvm::interleaveComma(cgaLayout.getLinearLayout().getBases().lookup(kBlock),
                        os, [&](const auto &basis) {
                          os << "[";
                          llvm::interleaveComma(basis, os);
                          os << "]";
                        });
  os << "]";
  return os.str();
}

static LogicalResult verifyBarrierCGALayout(Operation *op, Value barrier,
                                            CGAEncodingAttr expectedCGALayout,
                                            StringRef barrierName) {
  auto barrierTy = cast<MemDescType>(barrier.getType());
  auto actualCGALayout = getCGALayout(barrierTy.getEncoding());
  if (actualCGALayout != expectedCGALayout)
    return op->emitOpError() << barrierName << " cga_layout must be "
                             << formatCGALayout(expectedCGALayout) << ", got "
                             << formatCGALayout(actualCGALayout);
  return success();
}

static LogicalResult verifyCompletionBarrierLayout(Operation *op,
                                                   Value barrier) {
  auto expectedCGALayout =
      CGAEncodingAttr::get1DLayout(op->getContext(), gpu::lookupNumCTAs(op));
  return verifyBarrierCGALayout(op, barrier, expectedCGALayout,
                                "completion barrier");
}

static LogicalResult verifyTMABarrierLayout(Operation *op, Value barrier) {
  auto twoCTAsAttr =
      op->getParentOfType<ModuleOp>()->getAttrOfType<BoolAttr>(AttrTwoCTAsName);
  if (!twoCTAsAttr)
    return success();

  auto ctx = op->getContext();
  int numCTAs = gpu::lookupNumCTAs(op);
  auto barrierTy = cast<MemDescType>(barrier.getType());
  auto actualCGALayout = getCGALayout(barrierTy.getEncoding());
  auto oneCTACGALayout = CGAEncodingAttr::get1DLayout(ctx, numCTAs);
  if (actualCGALayout == oneCTACGALayout)
    return success();

  if (twoCTAsAttr.getValue()) {
    auto kBlock = StringAttr::get(ctx, "block");
    auto dim = standardOutDimNames(ctx, /*rank=*/1)[0];
    auto twoCTACGALayout = CGAEncodingAttr::get(
        ctx, LinearLayout::zeros1D(2, kBlock, dim) *
                 LinearLayout::identity1D(numCTAs / 2, kBlock, dim));
    if (actualCGALayout == twoCTACGALayout)
      return success();
    return op->emitOpError() << "TMA barrier cga_layout must be "
                             << formatCGALayout(oneCTACGALayout) << " or "
                             << formatCGALayout(twoCTACGALayout) << ", got "
                             << formatCGALayout(actualCGALayout);
  }

  return op->emitOpError() << "TMA barrier cga_layout must be "
                           << formatCGALayout(oneCTACGALayout) << ", got "
                           << formatCGALayout(actualCGALayout);
}

static LogicalResult verifyTMAEncoding(Operation *op, TensorDescInterface desc,
                                       MemDescType memDesc) {
  auto nvmma = dyn_cast<NVMMASharedEncodingAttr>(memDesc.getEncoding());
  if (!nvmma)
    return op->emitOpError("TMA descriptor must have NVMMA shared layout");
  if (nvmma.getRank() != memDesc.getRank())
    return op->emitOpError("TMA shared memory and layout ranks must match");
  auto descEnc =
      dyn_cast_if_present<NVMMASharedEncodingAttr>(desc.getSharedLayout());
  // NOTE: Cannot do descEnc != enc as the encodings may differ in rank for
  // rank-reducing loads
  if (!descEnc || descEnc.getTransposed() != nvmma.getTransposed() ||
      descEnc.getSwizzlingByteWidth() != nvmma.getSwizzlingByteWidth() ||
      descEnc.getElementBitWidth() != nvmma.getElementBitWidth() ||
      descEnc.isPaddedFp4() != nvmma.isPaddedFp4()) {
    return op->emitOpError("TMA descriptor layout must match shared layout, "
                           "but got descriptor layout ")
           << descEnc << " and shared memory layout " << nvmma;
  }
  bool store = isa<AsyncTMACopyLocalToGlobalOp>(op);
  // TMA loads put 16 packed codes and 4 pad bytes in each shared atom.
  // Stores read the low 6 bits of each byte and compact 16 bytes to 12.
  if (descEnc.getPadding() != nvmma.getPadding())
    return op->emitOpError(
        "TMA descriptor and shared memory packing must match");
  if (descEnc.isPaddedFp6()) {
    auto required = store ? NVMmaPadding::B6P2x16 : NVMmaPadding::B6x16P32;
    if (nvmma.getPadding() != required)
      return op->emitOpError(
          "FP6 loads require b6x16_p32 and stores require b6p2x16");
    if (!memDesc.getElementType().isInteger(8) || !isa<TensorDescType>(desc) ||
        (!store && !isa<AsyncTMACopyGlobalToLocalOp>(op)))
      return op->emitOpError(
          "FP6 only supports tiled TMA loads and stores with byte storage");
    auto swizzle = descEnc.getSwizzlingByteWidth();
    auto shape = desc.getShape();
    auto width = gpu::getShapePerCTA(descEnc, shape).back();
    if (width == 64) {
      if (!store || swizzle || shape.size() < 2 || shape.size() > 5 ||
          shape.back() != width || memDesc.getShape() != shape ||
          nvmma != descEnc)
        return op->emitOpError("64-value FP6 TMA requires a matching "
                               "unswizzled rank-2 to rank-5 store");
    } else if (width < 128 || (swizzle ? swizzle : width) != 128)
      return op->emitOpError("FP6 TMA requires a 128-value box");
  }
  if (nvmma.getTransposed())
    return op->emitOpError("TMA descriptor layout must not be transposed");
  auto splits = nvmma.getCGALayout().getCTASplitNum();
  // Gather/scatter get row positions from the x-offsets layout.
  unsigned firstDim = isa<AsyncTMAGatherOp, AsyncTMAScatterOp>(op) ? 1 : 0;
  for (unsigned dim = firstDim; dim < memDesc.getRank(); ++dim)
    if (memDesc.getDimSize(dim) < splits[dim])
      return op->emitOpError(
                 "TMA shared-memory shape must cover every CTA split")
             << ": dimension " << dim << " has size " << memDesc.getDimSize(dim)
             << " but " << splits[dim] << " CTA splits";
  return success();
}

bool hasCrossCTAAsyncSharedAccess(Operation *op) {
  if (auto bulk = dyn_cast<AsyncBulkCopyGlobalToLocalOp>(op))
    return bulk.getMulticast();
  if (auto tma = dyn_cast<TMALoadLikeOpInterface>(op))
    return tma.getMulticast() ||
           getTMASubviewCTAMask(cast<MemDescType>(tma.getResult().getType()));
  if (auto mma = dyn_cast<MMAv5OpInterface>(op))
    return mma.getTwoCtas();
  if (isa<TMEMCopyOp>(op))
    return getModuleTwoCTAs(op);
  return isa<CLCTryCancelOp>(op) && gpu::lookupNumCTAs(op) > 1;
}

static LogicalResult verifyAsyncTMALoadOp(Operation *op,
                                          TensorDescInterface desc,
                                          TypedValue<MemDescType> barrier,
                                          MemDescType resultType) {
  if (failed(verifyTMABarrierLayout(op, barrier)))
    return failure();
  if (!resultType.getMutableMemory())
    return op->emitOpError("cannot store into immutable memory");
  if (failed(verifyTMAEncoding(op, desc, resultType)))
    return failure();
  uint32_t subviewMask = getTMASubviewCTAMask(resultType);
  if (!subviewMask)
    return success();
  auto block = StringAttr::get(op->getContext(), "block");
  uint32_t barrierMask =
      toLinearLayout(barrier.getType()).getFreeVariableMasks().lookup(block);
  if (subviewMask > 1 || barrierMask > 1)
    return op->emitOpError(
        "TMA destination and completion barrier must belong to the same "
        "CTA or a CTA pair");
  return success();
}

static LogicalResult verifyAsyncTMAStoreOp(Operation *op,
                                           TypedValue<TensorDescType> desc,
                                           MemDescType srcType) {
  Attribute srcEnc = srcType.getEncoding();
  // `cp.async.bulk.tensor` to global memory and `cp.reduce.async.bulk.tensor`
  // do not support fp4_padded operands.
  if (isFp4Padded(srcEnc))
    return op->emitOpError("does not support fp4_padded operands");
  if (getTMASubviewCTAMask(srcType))
    return op->emitOpError("source subview may have an origin in another CTA");
  return verifyTMAEncoding(op, desc.getType(), srcType);
}

static LogicalResult verifyAsyncTMAGatherScatterOp(Operation *op,
                                                   ShapedType blockType,
                                                   MemDescType memDescType,
                                                   ShapedType indicesType) {
  if (blockType.getRank() != 2)
    return op->emitOpError("descriptor block must be a 2D tensor, but got ")
           << blockType;
  if (blockType.getShape()[0] != 1)
    return op->emitOpError("descriptor block must have exactly 1 row, but got ")
           << blockType;
  if (failed(verifyGatherScatterResultType(op, memDescType, indicesType)))
    return failure();

  if (memDescType.getShape()[1] != blockType.getShape()[1])
    return op->emitOpError("result tensor number of columns must match block (")
           << blockType.getShape()[1] << "), but got " << memDescType;
  if (memDescType.getElementType() != blockType.getElementType())
    return op->emitOpError("result tensor element type must match block (")
           << blockType.getElementType() << "), but got " << memDescType;

  auto xOffsetsType = cast<RankedTensorType>(indicesType);
  if (xOffsetsType.getEncoding()) {
    auto xCoordsLayout = triton::gpu::toLinearLayout(xOffsetsType);
    auto kLane = StringAttr::get(op->getContext(), "lane");
    if (getContigPerThread(xOffsetsType).front() < 4)
      return op->emitOpError(
          "x offsets must have at least 4 contiguous elements per thread");
    unsigned threadsPerWarp = xCoordsLayout.getInDimSize(kLane);
    if (xCoordsLayout.getFreeVariableMasks()[kLane] != (threadsPerWarp - 1))
      return op->emitOpError("x offsets must be broadcasted across each warp");
    auto kBlock = StringAttr::get(op->getContext(), "block");
    auto kDim0 = StringAttr::get(op->getContext(), "dim0");
    auto rowsCGA = getCGALayout(memDescType.getEncoding())
                       .getLinearLayout()
                       .sublayout({kBlock}, {kDim0});
    auto xOffsetsCGA =
        getCGALayout(xOffsetsType.getEncoding()).getLinearLayout();
    if (rowsCGA != xOffsetsCGA)
      return op->emitOpError(
          "x offsets must have the same row CGA layout as the memdesc");
  }
  return success();
}

// Helper to determine if the descriptor type is for im2col mode
static bool isIm2ColDescriptor(Type descType) {
  return isa<TensorDescIm2ColType>(descType);
}

static LogicalResult verifyAsyncTMACoords(Operation *op, ValueRange coords,
                                          TensorDescInterface desc,
                                          bool isIm2Col) {
  unsigned blockRank = desc.getShape().size();

  if (isIm2Col) {
    // For IM2COL mode, coordinates are for the full tensor (3D-5D)
    // not the 2D block shape
    if (coords.size() < 3)
      return op->emitOpError(
                 "IM2COL mode requires at least 3D coordinates, but got ")
             << coords.size() << "D";
    if (coords.size() > 5)
      return op->emitOpError(
                 "IM2COL mode supports at most 5D coordinates, but got ")
             << coords.size() << "D";
  } else {
    // For TILED mode, coordinates must match the block rank
    if (coords.size() != blockRank) {
      return op->emitOpError("expected ")
             << blockRank << " coordinates, but got " << coords.size();
    }
    if (coords.size() < 1 || coords.size() > 5)
      return op->emitOpError("must have between 1 and 5 coordinates");
  }
  return success();
}

static LogicalResult verifyTMAMode(Operation *op, bool isIm2Col,
                                   ValueRange coords, ValueRange offsets) {
  if (isIm2Col) {
    if (offsets.empty())
      return op->emitOpError("IM2COL mode requires offsets to be provided");

    // For IM2COL mode, the number of offsets should be coord.size() - 2
    // 4D tensors (4 coords) need 2 offsets, 5D tensors (5 coords) need 3
    // offsets
    size_t expectedOffsets = coords.size() - 2;
    if (offsets.size() != expectedOffsets) {
      return op->emitOpError("IM2COL mode with ")
             << coords.size() << "D coordinates requires " << expectedOffsets
             << " offsets, but got " << offsets.size();
    }
  } else {
    // TILED mode should not have offsets
    if (!offsets.empty())
      return op->emitOpError("TILED mode does not support offsets");
  }
  return success();
}

bool AsyncTMAReduceOp::isSupportedReduceKind(DescriptorReduceKind kind,
                                             Type elementType) {
  bool isInt32 = elementType.isInteger(32);
  bool isInt32Or64 = isInt32 || elementType.isInteger(64);
  bool isNotSignedInt64 =
      elementType.isInteger(64) && !elementType.isSignedInteger();
  bool isF16OrBF16 = elementType.isF16() || elementType.isBF16();
  switch (kind) {
  case DescriptorReduceKind::ADD:
    return isInt32 || isNotSignedInt64 || elementType.isF32() || isF16OrBF16;
  case DescriptorReduceKind::MIN:
  case DescriptorReduceKind::MAX:
    return isInt32Or64 || isF16OrBF16;
  case DescriptorReduceKind::AND:
  case DescriptorReduceKind::OR:
  case DescriptorReduceKind::XOR:
    return isInt32Or64;
  case DescriptorReduceKind::INC:
  case DescriptorReduceKind::DEC:
    return false;
  }
  llvm_unreachable("unknown descriptor reduce kind");
}

static LogicalResult verifyTMACachePolicy(Operation *op, Attribute attr) {
  if (attr) {
    if (auto policy = dyn_cast<triton::CachePolicyAttr>(attr)) {
      if (policy.getCacheModifier() != triton::CacheModifier::NONE)
        return op->emitOpError("TMA operations do not support cache modifiers");
    } else if (auto policy = dyn_cast<CachePolicyAttr>(attr)) {
      if (policy.getCacheModifier() != triton::CacheModifier::NONE)
        return op->emitOpError("TMA operations do not support cache modifiers");
      if (policy.getL1() != CacheEvictionPriority::NONE)
        return op->emitOpError(
            "TMA operations do not support L1 eviction policies");
      if (policy.getL2PrefetchSize())
        return op->emitOpError(
            "TMA operations do not support L2 prefetch size");
    } else {
      return op->emitOpError("unsupported TMA cache policy attribute ") << attr;
    }
  }
  return success();
}

// -- AsyncBulkCopyGlobalToLocalOp --
BulkCopyLayout getBulkCopyLayout(gpu::MemDescType type) {
  auto layout = toLinearLayout(type);
  auto block = StringAttr::get(type.getContext(), "block");
  unsigned broadcastMask = layout.getFreeVariableMasks().lookup(block);
  unsigned splitMask = (layout.getInDimSize(block) - 1) & ~broadcastMask;
  unsigned numTiles = 1u << llvm::popcount(splitMask);
  unsigned elementBytes = getIntOrFloatOrPtrBitWidth(type.getElementType()) / 8;
  return {unsigned(type.getNumElements() / numTiles) * elementBytes, splitMask,
          broadcastMask};
}

int64_t AsyncBulkCopyGlobalToLocalOp::getNumBytesPerCTA() {
  auto layout = getBulkCopyLayout(getDst().getType());
  return getNumBytes() / (1u << llvm::popcount(layout.splitMask));
}

LogicalResult PrefetchBulkOp::verify() {
  auto space = cast<PointerType>(getElementTypeOrSelf(getPtr().getType()))
                   .getAddressSpace();
  if (space != PtrAddrSpace::Global && space != PtrAddrSpace::Constant)
    return emitOpError("requires a global-memory source pointer");
  APInt numBytes;
  if (matchPattern(getNumBytes(), m_ConstantInt(&numBytes)) &&
      numBytes.getZExtValue() % 16 != 0)
    return emitOpError("byte count must be a multiple of 16");
  return success();
}

static LogicalResult verifyBulkCopy(Operation *op, gpu::MemDescType sharedTy,
                                    PointerType ptrTy, int64_t numBytes,
                                    bool isStore) {
  StringRef role = isStore ? "source" : "destination";
  auto emitOpError = [&](const Twine &message) {
    return op->emitOpError(message);
  };
  if (!isa<SharedMemorySpaceAttr>(sharedTy.getMemorySpace()))
    return emitOpError(role + " must be in shared memory");
  if (!isStore && !sharedTy.getMutableMemory())
    return emitOpError("cannot copy into immutable memory");
  auto encoding = cast<SharedEncodingTrait>(sharedTy.getEncoding());
  if (isa<PartitionedSharedEncodingAttr>(encoding))
    return emitOpError(
        "cannot span separately allocated shared-memory partitions");
  if (isPaddedEncoding(encoding))
    return emitOpError("does not support padded shared-memory layouts");
  if (encoding.getAlignment() < 16)
    return emitOpError(role + " layout must guarantee 16-byte alignment");
  unsigned elementBytes =
      getIntOrFloatOrPtrBitWidth(sharedTy.getElementType()) / 8;
  if (!elementBytes)
    return emitOpError(role + " elements must occupy at least one byte");

  auto linear = toLinearLayout(sharedTy);
  if (linear.getNumOutDims() != sharedTy.getRank())
    return emitOpError(role + " must select a single shared-memory buffer");
  auto withinView = [&](ArrayRef<int32_t> basis) {
    return llvm::all_of(
        llvm::zip_equal(basis, sharedTy.getShape()),
        [](auto pair) { return std::get<0>(pair) < std::get<1>(pair); });
  };
  auto block = StringAttr::get(op->getContext(), "block");
  if (!llvm::all_of(linear.getBases().lookup(block), withinView))
    return emitOpError(role + " view must not slice across CTAs");
  auto layout = getBulkCopyLayout(sharedTy);
  unsigned elements = layout.bytesPerCTA / elementBytes;
  auto offset = StringAttr::get(op->getContext(), "offset");
  // The low offset bits must cover exactly the view; higher bits select its
  // origin. This admits dense swizzled tiles (copied in physical byte order),
  // but rejects strided or swizzled subviews with holes. No inverse is needed.
  for (auto [bit, basis] : llvm::enumerate(linear.getBases().lookup(offset))) {
    if (withinView(basis) != ((uint64_t{1} << bit) < elements))
      return emitOpError(role +
                         " view must be contiguous in physical shared memory");
  }
  if (layout.bytesPerCTA < 16)
    return emitOpError(role + " view must contain at least 16 bytes per CTA");
  if (ptrTy.getAddressSpace() != PtrAddrSpace::Global)
    return emitOpError(isStore ? "requires a global-memory destination pointer"
                               : "requires a global-memory source pointer");
  unsigned numTiles = 1u << llvm::popcount(layout.splitMask);
  if (numBytes <= 0 || numBytes % (16 * numTiles))
    return emitOpError(
        "total byte count must be a positive multiple of 16 times "
        "the number of distinct CTA tiles");
  if ((numBytes / numTiles) > layout.bytesPerCTA)
    return emitOpError("total byte count exceeds the " + role +
                       " view capacity");
  if (linear.getInDimSize(block) > 1 &&
      (numBytes / numTiles) != layout.bytesPerCTA)
    return emitOpError("multi-CTA copies must fill the entire " + role +
                       " view");
  return success();
}

LogicalResult AsyncBulkCopyGlobalToLocalOp::verify() {
  if (failed(verifyBulkCopy(*this, getDst().getType(), getSrc().getType(),
                            getNumBytes(), /*isStore=*/false)))
    return failure();
  auto block = StringAttr::get(getContext(), "block");
  if (toLinearLayout(getBarrier().getType())
          .getFreeVariableMasks()
          .lookup(block))
    return emitOpError("requires a separate completion barrier in each CTA");
  return success();
}

int64_t AsyncBulkCopyLocalToGlobalOp::getNumBytesPerCTA() {
  auto layout = getBulkCopyLayout(getSrc().getType());
  return getNumBytes() / (1u << llvm::popcount(layout.splitMask));
}

LogicalResult AsyncBulkCopyLocalToGlobalOp::verify() {
  return verifyBulkCopy(*this, getSrc().getType(), getDst().getType(),
                        getNumBytes(), /*isStore=*/true);
}

LogicalResult
AsyncBulkCopyLocalToGlobalOp::canonicalize(AsyncBulkCopyLocalToGlobalOp op,
                                           PatternRewriter &rewriter) {
  return eraseIfPredicateIsFalse(op, rewriter);
}

Value AsyncBulkCopyLocalToGlobalOp::getPredicateOperand() { return getPred(); }

void AsyncBulkCopyLocalToGlobalOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type AsyncBulkCopyLocalToGlobalOp::getPredicateOperandTypeLike() {
  return getPred().getType();
}

LogicalResult
AsyncBulkCopyGlobalToLocalOp::canonicalize(AsyncBulkCopyGlobalToLocalOp op,
                                           PatternRewriter &rewriter) {
  return eraseIfPredicateIsFalse(op, rewriter);
}

Value AsyncBulkCopyGlobalToLocalOp::getPredicateOperand() { return getPred(); }

void AsyncBulkCopyGlobalToLocalOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type AsyncBulkCopyGlobalToLocalOp::getPredicateOperandTypeLike() {
  return getPred().getType();
}

// -- AsyncTMACopyGlobalToLocalOp --
LogicalResult
AsyncTMACopyGlobalToLocalOp::canonicalize(AsyncTMACopyGlobalToLocalOp op,
                                          PatternRewriter &rewriter) {
  return eraseIfPredicateIsFalse(op, rewriter);
}

LogicalResult AsyncTMACopyGlobalToLocalOp::verify() {
  // Do not silently accept obsolete attributes in generic textual IR.
  if ((*this)->hasAttr("cache") || (*this)->hasAttr("evict"))
    return emitOpError(
        "use cachePolicy instead of legacy cache/evict attributes");
  if (getIsVolatile())
    return emitOpError("volatile TMA loads are not supported");
  if (failed(verifyTMACachePolicy(*this, getCachePolicyAttr())))
    return failure();
  auto descType = getDesc().getType();
  bool isIm2Col = isIm2ColDescriptor(descType);
  auto descInterface = cast<TensorDescInterface>(descType);

  if (failed(verifyAsyncTMACoords(*this, getCoord(), descInterface, isIm2Col)))
    return failure();
  auto resultType = getResult().getType();
  if (failed(verifyDescriptorLoadStoreOp(*this, descType, resultType)))
    return failure();
  if (failed(verifyAsyncTMALoadOp(*this, descInterface, getBarrier(),
                                  getResult().getType())))
    return failure();
  if (failed(verifyTMAMode(*this, isIm2Col, getCoord(), getOffsets())))
    return failure();
  if (getMulticast() && !hasCGABroadcast(resultType))
    return emitOpError(
        "multicast requires the shared layout to broadcast across CTAs");
  return success();
}

Value AsyncTMACopyGlobalToLocalOp::getPredicateOperand() { return getPred(); }

void AsyncTMACopyGlobalToLocalOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type AsyncTMACopyGlobalToLocalOp::getPredicateOperandTypeLike() {
  return getPred().getType();
}

// -- AsyncTMACopyLocalToGlobalOp --
LogicalResult AsyncTMACopyLocalToGlobalOp::verify() {
  if (failed(verifyTMACachePolicy(*this, getCachePolicyAttr())))
    return failure();
  // Store ops only support TILED mode
  if (failed(verifyAsyncTMACoords(*this, getCoord(), getDesc().getType(),
                                  /*isIm2Col=*/false)))
    return failure();
  MemDescType srcType = getSrc().getType();
  if (failed(verifyDescriptorLoadStoreOp(*this, getDesc().getType(), srcType)))
    return failure();
  return verifyAsyncTMAStoreOp(*this, getDesc(), srcType);
}

// -- AsyncTMAReduceOp --
LogicalResult AsyncTMAReduceOp::verify() {
  // Reduce ops only support TILED mode
  if (failed(verifyAsyncTMACoords(*this, getCoord(), getDesc().getType(),
                                  /*isIm2Col=*/false)))
    return failure();
  MemDescType srcType = getSrc().getType();
  if (failed(verifyDescriptorLoadStoreOp(*this, getDesc().getType(), srcType)))
    return failure();
  if (failed(verifyAsyncTMAStoreOp(*this, getDesc(), srcType)))
    return failure();
  Type elementType = getDesc().getType().getElementType();
  if (!isSupportedReduceKind(getKind(), elementType))
    return emitOpError("unsupported reduce kind ")
           << stringifyDescriptorReduceKind(getKind()) << " for element type "
           << elementType;
  return success();
}

// -- AsyncTMAGatherOp --
LogicalResult AsyncTMAGatherOp::canonicalize(AsyncTMAGatherOp op,
                                             PatternRewriter &rewriter) {
  return eraseIfPredicateIsFalse(op, rewriter);
}

LogicalResult AsyncTMAGatherOp::verify() {
  if (failed(verifyTMACachePolicy(*this, getCachePolicyAttr())))
    return failure();
  auto resultType = getResult().getType();
  if (failed(verifyAsyncTMALoadOp(*this, getDesc().getType(), getBarrier(),
                                  resultType)))
    return failure();
  // `tile::gather4` does not support fp4_padded operands.
  if (isFp4Padded(getResult().getType().getEncoding()))
    return emitOpError("does not support fp4_padded operands");
  if (getMulticast() && !hasCGABroadcast(resultType))
    return emitOpError(
        "multicast requires the shared layout to broadcast across CTAs");
  return verifyAsyncTMAGatherScatterOp(
      *this, getDesc().getType().getSignlessBlockType(), resultType,
      getXOffsets().getType());
}

Value AsyncTMAGatherOp::getPredicateOperand() { return getPred(); }

void AsyncTMAGatherOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type AsyncTMAGatherOp::getPredicateOperandTypeLike() {
  return getPred().getType();
}

// -- AsyncTMAScatter --
LogicalResult AsyncTMAScatterOp::verify() {
  if (failed(verifyTMACachePolicy(*this, getCachePolicyAttr())))
    return failure();
  auto srcType = getSrc().getType();
  if (failed(verifyAsyncTMAStoreOp(*this, getDesc(), srcType)))
    return failure();
  return verifyAsyncTMAGatherScatterOp(
      *this, getDesc().getType().getSignlessBlockType(), srcType,
      getXOffsets().getType());
}

// -- TCGen5MMAOp --

// barrier-and-pred := `,` ssa-value `[` ssa-value `]`
// barriers-and-preds := (barrier-and-pred)*
static ParseResult
parseBarriersAndPreds(OpAsmParser &p,
                      SmallVectorImpl<OpAsmParser::UnresolvedOperand> &barriers,
                      SmallVectorImpl<OpAsmParser::UnresolvedOperand> &preds) {
  while (succeeded(p.parseOptionalComma())) {
    if (p.parseOperand(barriers.emplace_back()) || p.parseLSquare() ||
        p.parseOperand(preds.emplace_back()) || p.parseRSquare())
      return failure();
  }
  return success();
}
static void printBarriersAndPreds(OpAsmPrinter &p, Operation *op,
                                  OperandRange barriers, OperandRange preds) {
  assert(barriers.size() == preds.size());
  for (auto [barrier, pred] : llvm::zip(barriers, preds)) {
    p << ", " << barrier << '[' << pred << ']';
  }
}

// token := `[` (ssa-value (`,` ssa-value)*)? `]`
// dep-operand := token?
static ParseResult
parseToken(OpAsmParser &p, std::optional<OpAsmParser::UnresolvedOperand> &dep,
           Type &token) {
  if (failed(p.parseOptionalLSquare()))
    return success();
  token = p.getBuilder().getType<AsyncTokenType>();
  if (succeeded(p.parseOptionalRSquare()))
    return success();
  if (p.parseOperand(dep.emplace()) || p.parseRSquare())
    return failure();
  return success();
}
static void printToken(OpAsmPrinter &p, Operation *op, Value dep, Type token) {
  if (!token)
    return;
  p << '[';
  if (dep)
    p << dep;
  p << ']';
}

namespace {
enum class MMADTypeKind { tf32, f16, f8f6f4, i8 };
} // namespace

static std::string strMMADTypeKind(MMADTypeKind kind) {
  switch (kind) {
  case MMADTypeKind::tf32:
    return "tf32";
  case MMADTypeKind::f16:
    return "f16";
  case MMADTypeKind::f8f6f4:
    return "f8f6f4";
  case MMADTypeKind::i8:
    return "i8";
  }
  llvm_unreachable("unknown mma dtype kind");
}

static std::optional<std::pair<MMADTypeKind, SmallVector<Type>>>
getMMAv5DTypeKindAndAcc(Type t) {
  MLIRContext *ctx = t.getContext();
  // https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-kind-shapes
  if (t.isF32()) {
    return {{MMADTypeKind::tf32, {Float32Type::get(ctx)}}};
  }
  if (t.isF16()) {
    return {
        {MMADTypeKind::f16, {Float16Type::get(ctx), Float32Type::get(ctx)}}};
  }
  if (t.isBF16()) {
    return {{MMADTypeKind::f16, {Float32Type::get(ctx)}}};
  }
  // TODO: float6 and explicit float4 types are not supported yet.
  // FIXME: i8 is used to represent float4 types.
  if (isa<FloatType>(t) && llvm::is_contained(std::array<unsigned, 3>{4, 6, 8},
                                              t.getIntOrFloatBitWidth())) {
    return {
        {MMADTypeKind::f8f6f4, {Float16Type::get(ctx), Float32Type::get(ctx)}}};
  }
  if (t.isInteger(8)) {
    return {{MMADTypeKind::i8, {IntegerType::get(ctx, 32)}}};
  }
  return std::nullopt;
}

static LogicalResult verifyMMADType(Operation *op, Type a, Type b, Type d) {
  auto akind = getMMAv5DTypeKindAndAcc(a);
  auto bkind = getMMAv5DTypeKindAndAcc(b);
  if (!akind)
    return op->emitOpError("unsupported LHS operand dtype: ") << a;
  if (!bkind)
    return op->emitOpError("unsupported RHS operand dtype: ") << b;
  if (akind->first != bkind->first) {
    return op->emitOpError(
               "LHS and RHS operand dtypes kinds don't match: LHS kind is ")
           << strMMADTypeKind(akind->first) << " but RHS kind is "
           << strMMADTypeKind(bkind->first);
  }
  if (!llvm::is_contained(akind->second, d) ||
      !llvm::is_contained(bkind->second, d)) {
    InFlightDiagnostic diag =
        op->emitOpError("unsupported accumulator dtype for operand types ")
        << a << " and " << b << ", accumulator dtype is " << d
        << " but must be one of [";
    llvm::interleaveComma(akind->second, diag, [&](Type t) { diag << t; });
    diag << "]";
    return diag;
  }
  return success();
}

static Type getMMAFormatType(MLIRContext *ctx, ScaleDotElemType scaleType) {
  switch (scaleType) {
  case ScaleDotElemType::E4M3:
    return Float8E4M3FNType::get(ctx);
  case ScaleDotElemType::E5M2:
    return Float8E5M2Type::get(ctx);
  case ScaleDotElemType::E2M3:
    return Float6E2M3FNType::get(ctx);
  case ScaleDotElemType::E3M2:
    return Float6E3M2FNType::get(ctx);
  case ScaleDotElemType::E2M1:
    return Float4E2M1FNType::get(ctx);
  case ScaleDotElemType::BF16:
    return BFloat16Type::get(ctx);
  case ScaleDotElemType::FP16:
    return Float16Type::get(ctx);
  }
  llvm_unreachable("Unsupported type.");
}

Type TCGen5MMAOp::getAElementType() {
  return getAType() ? getMMAFormatType(getContext(), *getAType())
                    : getA().getType().getElementType();
}

Type TCGen5MMAOp::getBElementType() {
  return getBType() ? getMMAFormatType(getContext(), *getBType())
                    : getB().getType().getElementType();
}

static LogicalResult verifyMMAOperandPacking(Operation *op, MemDescType mem,
                                             Type type) {
  auto enc = dyn_cast<NVMMASharedEncodingAttr>(mem.getEncoding());
  if ((enc && enc.getPadding() == NVMmaPadding::B6P2x16) ||
      NVMMASharedEncodingAttr::isPackedFp6(mem.getEncoding()) !=
          isa<Float6E2M3FNType, Float6E3M2FNType>(type))
    return op->emitOpError("FP6 MMA operands require b6x16_p32 storage and an "
                           "explicit FP6 format");
  return success();
}

bool TCGen5MMAOp::verifyDims() {
  int64_t storedK = getA().getType().getDimSize(1);
  int64_t logicalK = getB().getType().getDimSize(0);
  if (getSparsityMetadata()) {
    auto elem = getAElementType();
    auto shape =
        elem.isF16() || elem.isBF16() ? kF16Sparse2To4 : kFp8Sparse2To4;
    return shape.matches(storedK, logicalK);
  }
  return storedK == logicalK;
}

// The instruction consumes one packed tile, including when the descriptor is a
// subview of a larger TMEM allocation. Extra allocation padding after the tile
// is legal, but an interleaved tile or padding between columns is not.
static bool isPackedSparseTmemTile(MemDescType type) {
  auto enc = dyn_cast<TensorMemoryEncodingAttr>(type.getEncoding());
  if (!enc || enc.getTwoCTAs() || getNumCTAs(enc) != 1)
    return false;
  auto *ctx = type.getContext();
  auto dims = standardOutDimNames(ctx, 2);
  auto tile =
      LinearLayout::identity1D(128, StringAttr::get(ctx, "row"), dims[0]) *
      LinearLayout::identity1D(type.getDimSize(1), StringAttr::get(ctx, "col"),
                               dims[1]);
  return divideLeft(toLinearLayout(type), tile).has_value();
}

static LogicalResult verifySparseTile(MMAv5OpInterface mma,
                                      int64_t wordsPerRow) {
  auto module = mma->getParentOfType<ModuleOp>();
  if (module->hasAttr(triton::gpu::AttrTargetName)) {
    auto cc = getNVIDIAComputeCapability(module);
    if (cc != 100 && cc != 103)
      return mma->emitOpError("sparse MMA requires SM100 or SM103");
  }
  auto acc = mma.getAccumulator().getType();
  auto accLayout = dyn_cast<TensorMemoryEncodingAttr>(acc.getEncoding());
  if (!accLayout || acc.getDimSize(0) != 128 || accLayout.getBlockM() != 128 ||
      accLayout.getTwoCTAs() || getNumCTAs(accLayout) != 1)
    return mma->emitOpError(
        "sparse MMA requires one 128-row, single-CTA accumulator tile");

  auto a = mma.getA().getType();
  if (isa<TensorMemorySpaceAttr>(a.getMemorySpace()) &&
      !isPackedSparseTmemTile(a))
    return mma->emitOpError(
        "sparse MMA requires packed 128-row TMEM storage for A");

  auto sparsityMetadata = mma.getSparsityMetadata().getType();
  if (!sparsityMetadata.getElementType().isInteger(32) ||
      sparsityMetadata.getShape() != ArrayRef<int64_t>({128, wordsPerRow}) ||
      !isPackedSparseTmemTile(sparsityMetadata))
    return mma->emitOpError("sparsity metadata must be a packed 128x")
           << wordsPerRow << " i32 TMEM tile";
  return success();
}

LogicalResult TCGen5MMAOp::verify() {
  if (failed(verifyTcgen05Target(getOperation())))
    return failure();
  for (auto barrier : getBarriers()) {
    if (failed(verifyCompletionBarrierLayout(getOperation(), barrier)))
      return failure();
  }
  Type atype = getAElementType();
  Type btype = getBElementType();
  for (auto [mem, type, format] :
       {std::tuple{getA().getType(), atype, getAType()},
        std::tuple{getB().getType(), btype, getBType()}}) {
    if (failed(verifyMMAOperandPacking(*this, mem, type)))
      return failure();
    if (format &&
        (!isa<Float6E2M3FNType, Float6E3M2FNType, Float8E4M3FNType,
              Float8E5M2Type>(type) ||
         (!mem.getElementType().isInteger(8) && mem.getElementType() != type)))
      return emitOpError(
          "explicit MMA format must match the FP6 or FP8 operand storage");
  }
  Type dtype = getD().getType().getElementType();
  if (failed(verifyMMADType(*this, atype, btype, dtype)))
    return failure();

  if (getSparsityMetadata()) {
    bool fp16 = atype.isF16() || atype.isBF16();
    bool fp8 = isa<Float8E4M3FNType, Float8E5M2Type>(atype) &&
               isa<Float8E4M3FNType, Float8E5M2Type>(btype);
    if (!(fp16 && atype == btype) && !fp8)
      return emitOpError(
          "sparse MMA requires matching FP16 or BF16 inputs, or FP8 inputs");
    if (failed(verifySparseTile(*this, fp16 ? 1 : 2)))
      return failure();
  }
  auto kind = getMMAv5DTypeKindAndAcc(atype)->first;
  int64_t minK = kind == MMADTypeKind::tf32  ? 8
                 : kind == MMADTypeKind::f16 ? 16
                                             : 32;
  int64_t k = getA().getType().getDimSize(1);
  if (k < minK)
    return emitOpError("K dimension must be at least ")
           << minK << " for " << atype << " operands, but got " << k;

  auto aEnc = getA().getType().getEncoding();
  if (!isa<NVMMASharedEncodingAttr, SharedLinearEncodingAttr,
           TensorMemoryEncodingAttr>(aEnc))
    return emitOpError(
        "LHS operand must have a NVMMAShared or TensorMemory encoding");
  auto bEnc = getB().getType().getEncoding();
  if (!isa<NVMMASharedEncodingAttr, SharedLinearEncodingAttr>(bEnc))
    return emitOpError("RHS operand must have a NVMMAShared encoding");
  auto retType = getD().getType();
  auto retEnc = cast<TensorMemoryEncodingAttr>(retType.getEncoding());

  // Check colStride of TMEM operands
  if (auto tmem = dyn_cast<TensorMemoryEncodingAttr>(aEnc)) {
    if (tmem.getColStride() != 1)
      return emitOpError("The col stride of the LHS operand must be 1");
    if (tmem.getFp4Padded())
      return emitOpError(
          "fp4_padded tensor memory LHS is only supported by scaled MMA");
  }
  if (retEnc.getColStride() != 32 / retType.getElementTypeBitWidth())
    return emitOpError("The col stride of the return operand must be 32 / ")
           << retType.getElementTypeBitWidth() << " but got "
           << retEnc.getColStride();
  auto aCGA = getCGALayout(aEnc).getLinearLayout();
  auto bCGA = getCGALayout(bEnc).getLinearLayout();
  auto outDims = standardOutDimNames(getContext(), 2);
  if (aCGA.getOutDimSize(outDims[1]) != 1) {
    return emitOpError("LHS CTASplit along K should be 1, but got ")
           << aCGA.getOutDimSize(outDims[1]);
  }
  if (bCGA.getOutDimSize(outDims[0]) != 1) {
    return emitOpError("RHS CTASplit along K should be 1, but got ")
           << bCGA.getOutDimSize(outDims[0]);
  }

  auto kBlock = StringAttr::get(getContext(), "block");
  if (getTwoCtas()) {
    if (bCGA.getBasis(kBlock, 0) != ArrayRef{0, 1} &&
        bCGA.getBasis(kBlock, 0) != ArrayRef{0, 0}) {
      return emitOpError("twoCTA mode expects the first basis of the "
                         "cga_layout of the RHS to be [0, 1] or [0, 0]");
    }
  }
  if (auto tmemEnc = dyn_cast<TensorMemoryEncodingAttr>(aEnc)) {
    if (tmemEnc.getTwoCTAs() != getTwoCtas()) {
      return emitOpError("The LHS operand's encoding must have twoCTA=")
             << getTwoCtas() << " to be used in a "
             << (getTwoCtas() ? "twoCTA" : "non-twoCTA") << " kernel";
    }
  }

  auto aLayout = toLinearLayoutIgnoringPadding(getA().getType());
  auto bLayout = toLinearLayoutIgnoringPadding(getB().getType());
  auto dLayout = toLinearLayout(getD().getType());
  auto log2nCTAs = dLayout.getInDimSizeLog2(kBlock);
  for (int i = 0; i < log2nCTAs; i++) {
    std::vector<int32_t> basis = {aLayout.getBasis(kBlock, i, outDims[0]),
                                  bLayout.getBasis(kBlock, i, outDims[1])};
    if (getTwoCtas() && i == 0) {
      basis[1] = 0;
    }
    if (dLayout.getBasis(kBlock, i) != ArrayRef<int32_t>(basis)) {
      return emitOpError("expected block basis ")
             << basis << " at result index " << i << ", but got "
             << dLayout.getBasis(kBlock, i);
    }
  }
  return success();
}

void TCGen5MMAOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  if (getSparsityMetadata())
    effects.emplace_back(MemoryEffects::Read::get(),
                         &getSparsityMetadataMutable()[0], TensorMemory::get());
  // The op reads the accumulator if `useD` is not known to be false.
  APInt useD;
  if (!matchPattern(getUseD(), m_ConstantInt(&useD)) || !useD.isZero()) {
    effects.emplace_back(MemoryEffects::Read::get(), &getDMutable(),
                         TensorMemory::get());
  }
  effects.emplace_back(MemoryEffects::Write::get(), &getDMutable(),
                       TensorMemory::get());

  if (isa<SharedMemorySpaceAttr>(getA().getType().getMemorySpace())) {
    effects.push_back(
        makeShared<MemoryEffects::Read>(&getAMutable(), SharedKind::Async));

  } else {
    effects.emplace_back(MemoryEffects::Read::get(), &getAMutable(),
                         TensorMemory::get());
  }
  effects.push_back(
      makeShared<MemoryEffects::Read>(&getBMutable(), SharedKind::Async));
  for (auto &barrierMutable : getBarriersMutable())
    effects.push_back(
        makeShared<MemoryEffects::Write>(&barrierMutable, SharedKind::Barrier));
}

Value TCGen5MMAOp::useAccumulator() { return getUseD(); }

void TCGen5MMAOp::setUseAccumulator(Value flag) {
  getUseDMutable().assign(flag);
}

ValueRange TCGen5MMAOp::getCompletionBarriers() { return getBarriers(); }
ValueRange TCGen5MMAOp::getCompletionBarrierPreds() {
  return getBarrierPreds();
}

static void appendMulticastDesc(SmallVectorImpl<Value> &descs,
                                TypedValue<MemDescType> desc) {
  descs.push_back(desc);
}

SmallVector<Value> TCGen5MMAOp::getCompletionDescs() {
  SmallVector<Value> descs;
  if (getMulticast()) {
    appendMulticastDesc(descs, getA());
    appendMulticastDesc(descs, getB());
  }
  return descs;
}

void TCGen5MMAOp::addCompletionBarrier(Value barrier, Value pred) {
  getBarrierPredsMutable().append(pred);
  getBarriersMutable().append(barrier);
}

TypedValue<MemDescType> TCGen5MMAOp::getAccumulator() { return getD(); }

void TCGen5MMAOp::setAccumulator(Value accum) { getDMutable().assign(accum); }

Value TCGen5MMAOp::getPredicate() { return getPred(); }

void TCGen5MMAOp::setPredicate(Value pred) { getPredMutable().assign(pred); }

Value TCGen5MMAOp::getPredicateOperand() { return getPredicate(); }

void TCGen5MMAOp::setPredicateOperand(Value pred) { setPredicate(pred); }

Type TCGen5MMAOp::getPredicateOperandTypeLike() { return getPred().getType(); }

void TCGen5MMAOp::build(OpBuilder &builder, OperationState &state, Type token,
                        Value a, Value b, Value d, Value accDep, Value useD,
                        Value pred, bool twoCtas, bool multicast,
                        ValueRange barriers, ValueRange barrierPreds,
                        bool isAsync, bool isUnsigned,
                        ScaleDotElemTypeAttr aType,
                        ScaleDotElemTypeAttr bType) {
  if (!barriers.empty()) {
    isAsync = true;
  }
  build(builder, state, token, a, b, d, accDep, useD, pred, barriers,
        barrierPreds, Value(), isAsync ? builder.getUnitAttr() : UnitAttr(),
        twoCtas ? builder.getUnitAttr() : UnitAttr(),
        multicast ? builder.getUnitAttr() : UnitAttr(),
        isUnsigned ? builder.getUnitAttr() : UnitAttr(), aType, bType);
}

bool TCGen5MMAOp::isAsync() { return getIsAsync(); }

// -- TCGen5CommitOp --
LogicalResult TCGen5CommitOp::canonicalize(TCGen5CommitOp op,
                                           PatternRewriter &rewriter) {
  return eraseIfPredicateIsFalse(op, rewriter);
}

LogicalResult TCGen5CommitOp::verify() {
  if (failed(verifyTcgen05Target(getOperation())))
    return failure();
  auto module = (*this)->getParentOfType<ModuleOp>();
  if (getEarlyARelease() && module->hasAttr(gpu::AttrTargetName) &&
      !TargetFeatures::fromModuleOp(module).supportsEarlyARelease())
    return emitOpError("Early A release requires Rubin");
  auto numDescs = getDescs().size();
  if (numDescs > 4)
    return emitOpError("expected 0 to 4 descriptors, got ") << numDescs;
  if (failed(verifyCompletionBarrierLayout(getOperation(), getBarrier())))
    return failure();
  return success();
}

Value TCGen5CommitOp::getPredicateOperand() { return getPred(); }

void TCGen5CommitOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type TCGen5CommitOp::getPredicateOperandTypeLike() {
  return IntegerType::get(getContext(), 1);
}

// -- TCGen5MMAScaledOp --

static Type getScaledMMAOperandType(Type elementType,
                                    ScaleDotElemType scaleType) {
  if (scaleType != ScaleDotElemType::E2M3 &&
      scaleType != ScaleDotElemType::E3M2 && isa<FloatType>(elementType))
    return elementType;
  return getMMAFormatType(elementType.getContext(), scaleType);
}

static bool isScaledMMATransposed(MemDescType type, bool isLhs) {
  auto shared = getNvmmaSmemAttrs(type);
  return shared && (isLhs ? shared->transposed : !shared->transposed);
}

static LogicalResult verifyScaledLHSOperand(Operation *op, Type elementType,
                                            TensorMemoryEncodingAttr encoding,
                                            ScaleDotElemType aType,
                                            ScaleDotElemType bType) {
  if (aType == ScaleDotElemType::E2M1) {
    if (!elementType.isInteger(8) && !isa<PackedFloat4E2M1Type>(elementType))
      return op->emitOpError("expected e2m1 LHS operand to have i8 storage");
    if (encoding.getFp4Padded() &&
        !llvm::is_contained({ScaleDotElemType::E4M3, ScaleDotElemType::E5M2},
                            bType))
      return op->emitOpError("can only use fp4_padded LHS when RHS is float8");
    if (llvm::is_contained({ScaleDotElemType::E4M3, ScaleDotElemType::E5M2},
                           bType) &&
        !encoding.getFp4Padded())
      return op->emitOpError(
          "expected e2m1 LHS operand to be fp4_padded when RHS is float8");
    return success();
  }

  if (isa<Float8E4M3FNType, Float8E5M2Type>(elementType)) {
    if (!llvm::is_contained({ScaleDotElemType::E4M3, ScaleDotElemType::E5M2},
                            aType)) {
      return op->emitOpError(
          "expected float8 LHS operand to have e4m3 or e5m2 format");
    }
    return success();
  }

  return op->emitOpError("unsupported LHS operand type for scaled MMA");
}

static LogicalResult verifyScaleEncoding(TCGen5MMAScaledOp op,
                                         MemDescType scaleType, bool isA) {
  if (!isa<TensorMemorySpaceAttr>(scaleType.getMemorySpace()))
    return success();
  auto shapePerCTA = getShapePerCTA(scaleType);
  assert(shapePerCTA.size() >= 2);
  int64_t rowsPerCTA = shapePerCTA[shapePerCTA.size() - 2];
  int64_t scalesPerCTA = shapePerCTA.back();
  // The ordering is relevant only when there are multiple 128x4 scale blocks
  // from both MN and K dimensions.
  bool isOrderRelevant = rowsPerCTA > 128 && scalesPerCTA > 4;
  auto encoding =
      dyn_cast<TensorMemoryScalesEncodingAttr>(scaleType.getEncoding());
  if (!encoding) {
    if (!isOrderRelevant)
      return success();
    return op.emitOpError() << (isA ? "A" : "B")
                            << " scales in tensor memory must use "
                               "#ttng.tensor_memory_scales_encoding";
  }
  if (!isOrderRelevant &&
      encoding.getBlockRepOrder() == TensorMemoryScalesBlockRepOrder::MN_THEN_K)
    return success();

  auto aScaleType = cast<MemDescType>(op.getAScale().getType());
  auto bScaleType = cast<MemDescType>(op.getBScale().getType());
  auto expectedOrder = getTensorMemoryScalesBlockRepOrder(
      op.getOperation(), isA, op.getAType(), op.getBType(),
      aScaleType.getElementType(), bScaleType.getElementType());
  if (encoding.getBlockRepOrder() != expectedOrder) {
    StringRef operandName = isA ? "A" : "B";
    StringRef expectedOrderName =
        expectedOrder == TensorMemoryScalesBlockRepOrder::K_THEN_MN ? "kThenMn"
                                                                    : "mnThenK";
    return op.emitOpError()
           << operandName
           << " scales in tensor memory must use "
              "#ttng.tensor_memory_scales_encoding<blockRepOrder = "
           << expectedOrderName << ">";
  }
  return success();
}

LogicalResult TCGen5MMAScaledOp::verify() {
  if (failed(verifyTcgen05Target(getOperation())))
    return failure();
  for (auto barrier : getBarriers()) {
    if (failed(verifyCompletionBarrierLayout(getOperation(), barrier)))
      return failure();
  }
  Type atype =
      getScaledMMAOperandType(getA().getType().getElementType(), getAType());
  Type btype =
      getScaledMMAOperandType(getB().getType().getElementType(), getBType());
  for (auto [mem, type] : {std::pair{getA().getType(), atype},
                           std::pair{getB().getType(), btype}}) {
    if (failed(verifyMMAOperandPacking(*this, mem, type)))
      return failure();
  }
  Type dtype = getD().getType().getElementType();
  if (failed(verifyMMADType(*this, atype, btype, dtype)))
    return failure();
  auto enc = cast<TensorMemoryEncodingAttr>(getD().getType().getEncoding());
  if (enc.getBlockM() != 128)
    return emitOpError("only supports instruction shape blockM=128");
  if (auto lhsEnc =
          dyn_cast<TensorMemoryEncodingAttr>(getA().getType().getEncoding())) {
    if (failed(verifyScaledLHSOperand(getOperation(),
                                      getA().getType().getElementType(), lhsEnc,
                                      getAType(), getBType())))
      return failure();
  }
  auto aScaleType = cast<MemDescType>(getAScale().getType());
  auto bScaleType = cast<MemDescType>(getBScale().getType());
  int64_t k = getBlockK();
  if (getSparsityMetadata()) {
    if (getAType() != ScaleDotElemType::E2M1 ||
        getBType() != ScaleDotElemType::E2M1 ||
        !isa<Float8E4M3FNType>(aScaleType.getElementType()) ||
        !isa<Float8E4M3FNType>(bScaleType.getElementType()))
      return emitOpError("sparse scaled MMA requires NVFP4 operands");
    if (!dtype.isF32())
      return emitOpError("sparse NVFP4 requires an f32 accumulator");
    for (MemDescType operand : {getA().getType(), getB().getType()}) {
      Type elem = operand.getElementType();
      if (!elem.isInteger(8) && !isa<PackedFloat4E2M1Type>(elem))
        return emitOpError("sparse NVFP4 requires packed byte operands");
      if (isa<SharedMemorySpaceAttr>(operand.getMemorySpace())) {
        auto attrs = getNvmmaSmemAttrs(operand);
        if (!attrs || attrs->fp4Padded)
          return emitOpError("sparse NVFP4 requires unpadded shared operands");
      }
    }
    if (aScaleType.getShape() != ArrayRef<int64_t>({128, 4}) ||
        bScaleType.getShape() != ArrayRef<int64_t>({getBlockN(), 4}) ||
        !isa<TensorMemoryScalesEncodingAttr>(aScaleType.getEncoding()) ||
        !isa<TensorMemoryScalesEncodingAttr>(bScaleType.getEncoding()))
      return emitOpError(
          "expected E4M3 tensor memory scales per 32 logical K values");
    // A 32-row block of four B scales occupies one column. A second
    // instruction narrower than 64 would start inside the same column or
    // at an odd column, neither of which is a valid scale operand address.
    unsigned instrN = getMMAv5InstructionN(getD().getType());
    if (instrN < 64 && instrN < getBlockN())
      return emitOpError(
          "repeated sparse NVFP4 instructions require N >= 64 for B scales");
    if (failed(verifySparseTile(*this, /*wordsPerRow=*/2)))
      return failure();
  }
  int64_t minK = 32;
  if (getAType() == ScaleDotElemType::E2M1 &&
      getBType() == ScaleDotElemType::E2M1) {
    // Match getMXFPKind in MMAv5.cpp: only mxf8f6f4 supports transpose.
    bool transposed = isScaledMMATransposed(getA().getType(), /*isLhs=*/true) ||
                      isScaledMMATransposed(getB().getType(), /*isLhs=*/false);
    bool isUE4M3 = isa<Float8E4M3FNType>(aScaleType.getElementType()) &&
                   isa<Float8E4M3FNType>(bScaleType.getElementType());
    bool isUE5M3 = aScaleType.getElementType().isInteger(8) &&
                   bScaleType.getElementType().isInteger(8) &&
                   aScaleType.getShape().back() * 16 == k &&
                   bScaleType.getShape().back() * 16 == k;
    if (transposed && (isUE4M3 || isUE5M3))
      return emitOpError("mxf4nvf4 does not support transposed operands");
    minK = transposed ? 32 : 64;
  }
  if (k < minK)
    return emitOpError("K dimension must be at least ")
           << minK << " for this scaled MMA, but got " << k;

  if (failed(verifyScaleEncoding(*this, aScaleType, /*isA=*/true)) ||
      failed(verifyScaleEncoding(*this, bScaleType, /*isA=*/false)))
    return failure();

  unsigned mmaSizeN = getMMAv5InstructionN(getD().getType());
  // A padded accumulator has no CGA split along N.
  if (isa<TensorMemorySpaceAttr>(bScaleType.getMemorySpace()) &&
      mmaSizeN > getD().getType().getDimSize(1) &&
      mmaSizeN > bScaleType.getDimSize(0)) {
    if (bScaleType.getRank() != 2)
      return emitOpError("expected rank-2 B scales for MMA with padded N");
    if (bScaleType.getDimSize(0) != bScaleType.getAllocShape()[0])
      return emitOpError(
          "cannot expand the row dimension of a B scale subview");
    auto dims = standardOutDimNames(getContext(), 2);
    auto scaleEncoding = bScaleType.getEncoding();
    auto allocShape =
        dropPipeliningDim(bScaleType.getAllocShape(), scaleEncoding);
    auto expectedType =
        MemDescType::get({mmaSizeN, allocShape[1]}, bScaleType.getElementType(),
                         scaleEncoding, bScaleType.getMemorySpace());
    if (getTmemAllocSizes(bScaleType).numRows <
            getTmemAllocSizes(expectedType).numRows ||
        ensureLayoutNotLargerThan(toLinearLayout(expectedType), dims,
                                  allocShape) !=
            toLinearLayout(allocShape, scaleEncoding))
      return emitOpError("B scale layout does not reserve the rows required by "
                         "the MMA instruction");
  }
  return success();
}

void TCGen5MMAScaledOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  if (getSparsityMetadata())
    effects.emplace_back(MemoryEffects::Read::get(),
                         &getSparsityMetadataMutable()[0], TensorMemory::get());
  // The op reads the accumulator if `useD` is not known to be false.
  APInt useD;
  if (!matchPattern(getUseD(), m_ConstantInt(&useD)) || !useD.isZero()) {
    effects.emplace_back(MemoryEffects::Read::get(), &getDMutable(),
                         TensorMemory::get());
  }
  effects.emplace_back(MemoryEffects::Write::get(), &getDMutable(),
                       TensorMemory::get());

  if (isa<SharedMemorySpaceAttr>(getA().getType().getMemorySpace())) {
    effects.push_back(
        makeShared<MemoryEffects::Read>(&getAMutable(), SharedKind::Async));

  } else {
    effects.emplace_back(MemoryEffects::Read::get(), &getAMutable(),
                         TensorMemory::get());
  }
  effects.push_back(
      makeShared<MemoryEffects::Read>(&getBMutable(), SharedKind::Async));
  effects.emplace_back(MemoryEffects::Read::get(), &getAScaleMutable(),
                       TensorMemory::get());
  effects.emplace_back(MemoryEffects::Read::get(), &getBScaleMutable(),
                       TensorMemory::get());
  for (auto &barrierMutable : getBarriersMutable())
    effects.push_back(
        makeShared<MemoryEffects::Write>(&barrierMutable, SharedKind::Barrier));
}

bool TCGen5MMAScaledOp::verifyDims() {
  int64_t storedK = getStoredAK();
  int64_t logicalK = getBlockK();
  if (getSparsityMetadata())
    return kNvfp4Sparse4To8.matches(storedK, logicalK);
  return storedK == logicalK;
}

bool TCGen5MMAScaledOp::verifyOutputDims() {
  auto shape = getD().getType().getShape();
  int aMdim = getBlockM();
  int bNdim = getBlockN();
  return aMdim == shape[shape.size() - 2] && bNdim == shape.back();
}

Value TCGen5MMAScaledOp::useAccumulator() { return getUseD(); }

void TCGen5MMAScaledOp::setUseAccumulator(Value flag) {
  getUseDMutable().assign(flag);
}

ValueRange TCGen5MMAScaledOp::getCompletionBarriers() { return getBarriers(); }
ValueRange TCGen5MMAScaledOp::getCompletionBarrierPreds() {
  return getBarrierPreds();
}

SmallVector<Value> TCGen5MMAScaledOp::getCompletionDescs() {
  SmallVector<Value> descs;
  if (getMulticast()) {
    appendMulticastDesc(descs, getA());
    appendMulticastDesc(descs, getB());
    appendMulticastDesc(descs, getAScale());
    appendMulticastDesc(descs, getBScale());
  }
  return descs;
}

void TCGen5MMAScaledOp::addCompletionBarrier(Value barrier, Value pred) {
  getBarrierPredsMutable().append(pred);
  getBarriersMutable().append(barrier);
}

TypedValue<MemDescType> TCGen5MMAScaledOp::getAccumulator() { return getD(); }

void TCGen5MMAScaledOp::setAccumulator(Value accum) {
  getDMutable().assign(accum);
}

Value TCGen5MMAScaledOp::getPredicate() { return getPred(); }

void TCGen5MMAScaledOp::setPredicate(Value pred) {
  getPredMutable().assign(pred);
}

Value TCGen5MMAScaledOp::getPredicateOperand() { return getPredicate(); }

void TCGen5MMAScaledOp::setPredicateOperand(Value pred) { setPredicate(pred); }

Type TCGen5MMAScaledOp::getPredicateOperandTypeLike() {
  return getPred().getType();
}

int64_t TCGen5MMAScaledOp::getBlockM() {
  ArrayRef<int64_t> shape = getA().getType().getShape();
  int64_t blockM = shape[shape.size() - 2];
  bool transA = isScaledMMATransposed(getA().getType(), /*isLhs=*/true);
  if (this->getAType() == ScaleDotElemType::E2M1 && transA)
    blockM *= 2;
  return blockM;
}

int64_t TCGen5MMAScaledOp::getBlockN() {
  ArrayRef<int64_t> shape = getB().getType().getShape();
  int64_t blockN = shape[shape.size() - 1];
  bool transB = isScaledMMATransposed(getB().getType(), /*isLhs=*/false);
  if (this->getBType() == ScaleDotElemType::E2M1 && transB)
    blockN *= 2;
  return blockN;
}

int64_t TCGen5MMAScaledOp::getBlockK() {
  int64_t k = getB().getType().getDimSize(0);
  if (getBType() == ScaleDotElemType::E2M1 &&
      !isScaledMMATransposed(getB().getType(), /*isLhs=*/false))
    k *= 2;
  return k;
}

int64_t TCGen5MMAScaledOp::getStoredAK() {
  int64_t k = getA().getType().getDimSize(1);
  if (getAType() == ScaleDotElemType::E2M1 &&
      !isScaledMMATransposed(getA().getType(), /*isLhs=*/true))
    k *= 2;
  return k;
}

void TCGen5MMAScaledOp::build(OpBuilder &builder, OperationState &state,
                              Type token, Value a, Value b, Value d,
                              Value accDep, Value aScale, Value bScale,
                              ScaleDotElemType aType, ScaleDotElemType bType,
                              Value useD, Value pred, ValueRange barriers,
                              ValueRange barrierPreds, bool twoCTAs,
                              bool isAsync, bool multicast) {
  MLIRContext *ctx = builder.getContext();
  if (!barriers.empty()) {
    isAsync = true;
  }
  build(builder, state, token, a, b, d, accDep, aScale, bScale,
        ScaleDotElemTypeAttr::get(ctx, aType),
        ScaleDotElemTypeAttr::get(ctx, bType), useD, pred, barriers,
        barrierPreds, Value(), twoCTAs ? builder.getUnitAttr() : UnitAttr(),
        multicast ? builder.getUnitAttr() : UnitAttr(),
        isAsync ? builder.getUnitAttr() : UnitAttr());
}

bool TCGen5MMAScaledOp::isAsync() { return getIsAsync(); }

// -- TMEMWaitOp --
LogicalResult TMEMWaitOp::verify() {
  return verifyTcgen05Target(getOperation());
}

// -- TMEMStoreOp --
static LogicalResult verifyTMEMOperand(Operation *op, RankedTensorType type,
                                       MemDescType memdesc, StringRef regName) {
  if (type.getRank() != 2)
    return op->emitOpError(regName) << " must be a 2D tensor";
  if (!type.getEncoding())
    return success();
  if (gpu::lookupNumWarps(op) < 4)
    return op->emitOpError(regName)
           << " register layout must have at least 4 warps";

  if (isDistributedLayoutTMemCompatible(op, type, memdesc))
    return success();

  // If it failed, give the user a hint
  SmallVector<DistributedEncodingTrait> layouts =
      getTmemCompatibleLayouts(op, type, memdesc);

  InFlightDiagnostic diag = op->emitOpError(regName);
  diag.attachNote() << "Got: " << type.getEncoding();
  for (Attribute layout : layouts)
    diag.attachNote() << "potential TMEM layout: " << layout;
  return diag;
}

LogicalResult TMEMStoreOp::canonicalize(TMEMStoreOp op,
                                        PatternRewriter &rewriter) {
  return eraseIfPredicateIsFalse(op, rewriter);
}

LogicalResult TMEMStoreOp::verify() {
  if (failed(verifyTcgen05Target(getOperation())))
    return failure();
  if (!isa<triton::nvidia_gpu::TensorMemoryEncodingAttr,
           TensorMemoryScalesEncodingAttr>(getDst().getType().getEncoding()))
    return emitOpError("should use tensor memory encoding.");
  if (!getDst().getType().getMutableMemory()) {
    return emitOpError("Cannot store into an immutable alloc");
  }
  if (failed(verifyTMEMOperand(*this, getSrc().getType(), getDst().getType(),
                               "source")))
    return failure();
  return triton::gpu::verifyMemoryOpTypes(*this, getSrc().getType(),
                                          getDst().getType());
}

Value TMEMStoreOp::getPredicateOperand() { return getPred(); }

void TMEMStoreOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type TMEMStoreOp::getPredicateOperandTypeLike() { return getPred().getType(); }

// -- TMEMLoadOp --
LogicalResult TMEMLoadOp::verify() {
  if (failed(verifyTcgen05Target(getOperation())))
    return failure();
  if (!isa<triton::nvidia_gpu::TensorMemorySpaceAttr>(
          getSrc().getType().getMemorySpace()))
    return emitOpError("source must be a tensor memory buffer.");
  if (!isa<triton::nvidia_gpu::TensorMemoryEncodingAttr>(
          getSrc().getType().getEncoding()))
    return emitOpError("should use tensor memory encoding.");
  if (failed(verifyTMEMOperand(*this, getType(), getSrc().getType(), "result")))
    return failure();

  // Validate reduction-related attributes
  auto redOp = getRedOp();
  bool hasRed = getRed() != nullptr;
  bool useAbs = getAbs().value_or(false);
  bool useNaN = getNaN().value_or(false);

  // redOp and red result must be consistent
  if (redOp && !hasRed)
    return emitOpError("redOp is set but 'red' result is not present");
  if (hasRed && !redOp)
    return emitOpError("'red' result is present but redOp is not set");

  // abs and NaN require redOp
  if (useAbs && !redOp)
    return emitOpError("'abs' requires 'redOp' to be set");
  if (useNaN && !redOp)
    return emitOpError("'NaN' requires 'redOp' to be set");

  // abs and NaN require floating-point element type
  Type elemTy = getSrc().getType().getElementType();
  if (useAbs && !elemTy.isF32())
    return emitOpError("'abs' requires floating-point element type (f32)");
  if (useNaN && !elemTy.isF32())
    return emitOpError("'NaN' requires floating-point element type (f32)");

  // Validate reduction conditions
  if (redOp) {
    auto maxnreg = getContextualMaxNReg(*this);
    if (!supportsTMemLoadReduce(getType(), getSrc().getType(), maxnreg,
                                [&]() { return emitOpError(); }))
      return failure();
  }

  return triton::gpu::verifyMemoryOpTypes(*this, getSrc().getType(), getType());
}

// -- TMEMAllocOp --
LogicalResult TMEMAllocOp::verify() {
  if (failed(verifyTcgen05Target(getOperation())))
    return failure();
  if (!isa<TensorMemoryEncodingAttr, TensorMemoryScalesEncodingAttr>(
          getType().getEncoding()))
    return emitOpError("should use tensor memory encoding");
  if (getSrc() &&
      failed(verifyTMEMOperand(*this, getSrc().getType(), getType(), "source")))
    return failure();
  return triton::gpu::verifyAllocOp(*this, getSrc(), getType());
}

void TMEMAllocOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  Operation *op = getOperation();
  // If allocation is immutable, mark it as no side effect allow things like
  // CSE, DCE to work in early compiler passes.
  // After the memory offset is computed, we attach the true side effect to the
  // op.
  if (!getType().getMutableMemory() && !op->hasAttr("tensor_memory_col_offset"))
    return;
  OpResult alloc = getOperation()->getOpResult(0);
  effects.emplace_back(MemoryEffects::Allocate::get(), alloc,
                       TensorMemory::get());
  if (getSrc())
    effects.emplace_back(MemoryEffects::Write::get(), alloc,
                         TensorMemory::get());
}

// -- TMEMCopyOp --
Value TMEMCopyOp::getPredicateOperand() { return getPred(); }

void TMEMCopyOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type TMEMCopyOp::getPredicateOperandTypeLike() {
  return IntegerType::get(getContext(), 1);
}

LogicalResult TMEMCopyOp::verify() {
  if (failed(verifyTcgen05Target(getOperation())))
    return failure();
  if (!isa<triton::gpu::SharedMemorySpaceAttr>(
          getSrc().getType().getMemorySpace()))
    return emitOpError("The source must be a shared memory buffer");

  auto srcTy = cast<triton::gpu::MemDescType>(getSrc().getType());
  auto dstTy = cast<triton::gpu::MemDescType>(getDst().getType());
  if (srcTy.getShape() != dstTy.getShape())
    return emitOpError("source shape ")
           << srcTy.getShape() << " must match destination shape "
           << dstTy.getShape();

  if (!getDst().getType().getMutableMemory()) {
    return emitOpError("Cannot copy into an immutable alloc");
  }
  auto sharedEnc =
      dyn_cast<triton::gpu::SharedEncodingTrait>(srcTy.getEncoding());
  if (sharedEnc.getAlignment() < 16) {
    return emitOpError("Source must have at least 16-byte alignment to be "
                       "representable in a matrix descriptor.");
  }
  auto shmemLl = toLinearLayout(srcTy);
  auto tmemLl = toLinearLayout(dstTy);

  auto kBlock = StringAttr::get(srcTy.getContext(), "block");
  auto cvt = tmemLl.invertAndCompose(shmemLl);
  if (!cvt.isTrivialOver(kBlock))
    return emitOpError("The source and destination must have the same cga "
                       "layout. Got source: ")
           << shmemLl.toString() << " and destination: " << tmemLl.toString();

  // Fp4 we could lift if we needed
  auto nvmmaEnc =
      dyn_cast<triton::gpu::NVMMASharedEncodingAttr>(srcTy.getEncoding());
  if (nvmmaEnc && (nvmmaEnc.getTransposed() || nvmmaEnc.isPaddedFp4())) {
    return emitOpError("The source should not be transposed or padded");
  }
  if (isa<TensorMemoryScalesEncodingAttr>(getDst().getType().getEncoding())) {
    if (nvmmaEnc && nvmmaEnc.getSwizzlingByteWidth() != 0) {
      return emitOpError("The source should not be swizzled for now");
    }
  } else {
    if (getSrc().getType().getShape() != getDst().getType().getShape()) {
      return emitOpError(
          "The source and destination must have the same shape.");
    }
    auto tmemEnc = dyn_cast<triton::nvidia_gpu::TensorMemoryEncodingAttr>(
        getDst().getType().getEncoding());
    if (!tmemEnc) {
      return emitOpError("Incorrect tmem layout.");
    }
    if (tmemEnc.getBlockM() != 128) {
      return emitOpError("Tmem layout must have blockM=128.");
    }
    if (nvmmaEnc && nvmmaEnc.getSwizzlingByteWidth() == 0) {
      return emitOpError("Source layout should be swizzled.");
    }
    // When we lift this, we should make sure we handle unpacked cleanly
    if (getIntOrFloatOrPtrBitWidth(srcTy.getElementType()) != 32) {
      return emitOpError("Source element type should be 32-bit.");
    }
    auto kCol = StringAttr::get(getContext(), "col");
    auto colBases = tmemLl.getBases().lookup(kCol);
    auto firstHole = llvm::find_if(colBases, [](ArrayRef<int32_t> basis) {
      return llvm::all_of(basis,
                          [](int32_t component) { return component == 0; });
    });
    if (std::distance(colBases.begin(), firstHole) < 2)
      return emitOpError("The destination must have at least 128 contiguous "
                         "bits per TMEM row.");
  }
  // Given that we want to support flexible input SMEM shapes, kinds of shape
  // checking we can do here are limited. For simplicity, shape checking is
  // omitted.
  return success();
}

// -- TMEMSubSliceOp --
LogicalResult TMEMSubSliceOp::verify() {
  if (failed(verifyTcgen05Target(getOperation())))
    return failure();
  auto srcTy = cast<triton::gpu::MemDescType>(getSrc().getType());
  auto dstTy = cast<triton::gpu::MemDescType>(getResult().getType());
  if (!isa<TensorMemorySpaceAttr>(srcTy.getMemorySpace()))
    return emitOpError("The source must be a tensor memory buffer.");
  if (!isa<TensorMemorySpaceAttr>(dstTy.getMemorySpace()))
    return emitOpError("The destination must be a tensor memory buffer.");
  if (srcTy.getElementType() != dstTy.getElementType())
    return emitOpError(
        "The source and result must have the same element type.");
  if (srcTy.getEncoding() != dstTy.getEncoding())
    return emitOpError("The source and result must have the same encoding.");
  if (srcTy.getAllocShape() != dstTy.getAllocShape())
    return emitOpError("The source and result must have the same alloc shape.");
  if (srcTy.getRank() != dstTy.getRank() ||
      (srcTy.getRank() != 2 && srcTy.getRank() != 3))
    return emitOpError("The source and result must both be 2D or 3D tensor "
                       "memory buffers.");
  auto dim = getDim();
  if (dim < 0 || dim >= srcTy.getRank())
    return emitOpError("The slice dimension must be within the descriptor "
                       "rank.");
  for (int axis = 0; axis < srcTy.getRank(); ++axis)
    if (axis != dim && dstTy.getDimSize(axis) != srcTy.getDimSize(axis))
      return emitOpError("The result must have the same size as the source in "
                         "the dimensions that are not being sliced.");
  auto srcShape = srcTy.getShape();
  auto dstShape = dstTy.getShape();
  auto offset = getOffset();
  if (offset < 0 || int64_t(offset) + dstShape[dim] > srcShape[dim]) {
    return emitError("The split offset may not exceed the source shape");
  }

  if (srcTy.getRank() == 3 && dim == 0)
    return success();

  srcShape = dropPipeliningDim(srcShape, srcTy.getEncoding());
  dstShape = dropPipeliningDim(dstShape, dstTy.getEncoding());
  dim -= srcTy.getRank() - srcShape.size();
  auto srcLL = toLinearLayout(srcTy);
  if (offset & (dstShape[dim] - 1)) {
    // An unaligned slice can carry through the logical bits between its
    // lowest set offset bit and the highest bit changed by the slice. For
    // example, an N-slice at offset 208 with size 256 spans [208, 463], so
    // it needs consecutive [0, 16], [0, 32], ..., [0, 256] bases in one
    // physical TMEM address dimension. The other set offset bits contribute
    // only to the translated base pointer.
    unsigned firstBit = llvm::countr_zero(static_cast<uint32_t>(offset));
    uint64_t last = uint64_t(offset) + dstShape[dim] - 1;
    unsigned lastBit = llvm::Log2_64(uint64_t(offset) ^ last);
    unsigned numBits = lastBit - firstBit + 1;
    auto hasContiguousBases = [&](StringAttr inDim) {
      const auto &bases = srcLL.getBases().lookup(inDim);
      for (unsigned start = 0; start + numBits <= bases.size(); ++start) {
        bool contiguous = true;
        for (unsigned bit = 0; bit < numBits; ++bit) {
          const auto &basis = bases[start + bit];
          contiguous &= basis[1 - dim] == 0 &&
                        basis[dim] == (int64_t{1} << (firstBit + bit));
        }
        if (contiguous)
          return true;
      }
      return false;
    };
    auto kRow = StringAttr::get(getContext(), "row");
    auto kCol = StringAttr::get(getContext(), "col");
    if (!hasContiguousBases(kRow) && !hasContiguousBases(kCol))
      return emitError("The split offset may not touch the tile");
  }
  auto isTrimmed = [&](ArrayRef<int32_t> basis) {
    return basis[dim] >= dstShape[dim];
  };
  auto kBlock = StringAttr::get(getContext(), "block");
  if (llvm::any_of(srcLL.getBases().lookup(kBlock), isTrimmed))
    return emitOpError("The result may not be sliced across CTAs.");

  auto dims = standardOutDimNames(getContext(), 2);
  auto logical = static_cast<int32_t>(offset);
  SmallVector<std::pair<StringAttr, int32_t>> logicalOffset = {
      {dims[0], dim == 0 ? logical : 0}, {dims[1], dim == 1 ? logical : 0}};
  auto rowCol = srcLL.pseudoinvert().apply(logicalOffset);
  if (uint64_t(rowCol[1].second) * srcTy.getElementTypeBitWidth() % 32 != 0)
    return emitOpError(
        "The split offset must be 32-bit aligned in tensor memory.");

  return success();
}

void TMEMSubSliceOp::build(OpBuilder &builder, OperationState &state,
                           Value alloc, int offset, int size, int dim) {
  auto allocTy = cast<triton::gpu::MemDescType>(alloc.getType());
  SmallVector<int64_t> shape(allocTy.getShape());
  shape[dim] = size;
  auto subsliceType = allocTy.cloneWith(shape, allocTy.getElementType());
  build(builder, state, subsliceType, alloc, offset, dim);
}

// -- TensormapCreateOp --
LogicalResult TensormapCreateOp::verify() {
  auto rank = getBoxDim().size();
  if (getGlobalDim().size() != rank) {
    return emitError("Rank mismatch for global dim. Got ")
           << getGlobalDim().size() << " but expected " << rank;
  }
  if (getGlobalStride().size() + 1 != rank) {
    return emitError("Rank mismatch for global stride. Got ")
           << getGlobalStride().size() << " but expected " << rank - 1;
  }
  if (getElementStride().size() != rank) {
    return emitError("Rank mismatch for element stride. Got ")
           << getElementStride().size() << " but expected " << rank;
  }
  return success();
}

// -- CLCTryCancelSyncOp --
LogicalResult CLCTryCancelSyncOp::verify() {
  auto tensorType = dyn_cast<RankedTensorType>(getResponse().getType());
  if (!tensorType || tensorType.getRank() != 1)
    return emitOpError("response must be a rank-one tensor");
  if (tensorType.getShape() != ArrayRef<int64_t>{2})
    return emitOpError("response must have shape [2]");
  if (!tensorType.getElementType().isInteger(64))
    return emitOpError("response element type must be i64");
  return success();
}

// -- CLCTryCancelOp --
static LogicalResult verifyCLCResultMemdesc(Location loc, MemDescType desc) {
  auto int_ty = dyn_cast<IntegerType>(desc.getElementType());
  if (!int_ty || int_ty.getWidth() != 64) {
    return emitError(loc)
           << "Expected CLC result buffer to have type int64, but got"
           << desc.getElementType();
  }
  auto layout = desc.getEncoding();
  auto rank = desc.getRank();
  if (rank != 1 || desc.getDimSize(0) != 2) {
    return emitError(loc) << "Expected CLC result buffer to have rank 1 and a "
                             "single dimension equal to 2, but got "
                          << desc.getShape() << ".";
  }
  if (!isContiguousSharedMemoryLayout(desc))
    return emitError(loc)
           << "CLC result buffer must have a contiguous shared-memory layout "
              "without subviews";
  auto cgaLayout = getCGALayout(layout);
  auto kBlock = StringAttr::get(cgaLayout.getContext(), "block");
  if (!llvm::all_of(cgaLayout.getLinearLayout().getBases().lookup(kBlock),
                    [](const auto &basis) {
                      return llvm::all_of(basis,
                                          [](auto base) { return base == 0; });
                    }))
    return emitError(loc) << "Expected CLC result buffer cga_layout bases to "
                             "be all zeros. Got "
                          << formatCGALayout(cgaLayout);
  return success();
}

LogicalResult CLCTryCancelOp::verify() {
  if (failed(verifyCLCResultMemdesc(getLoc(), getResult().getType())))
    return failure();
  return verifyCompletionBarrierLayout(getOperation(), getMbarrier());
}

TypedValue<MemDescType> CLCTryCancelOp::getBarrier() { return getMbarrier(); }

LogicalResult CLCLoadResultOp::verify() {
  return verifyCLCResultMemdesc(getLoc(), getSrc().getType());
}

SmallVector<uint16_t> getCTABroadcastMasks(bool twoCTAs, ValueRange descs) {
  SmallVector<uint16_t> broadcastMasks;
  if (!descs.empty()) {
    auto kBlock = StringAttr::get(descs.front().getContext(), "block");
    for (Value desc : descs) {
      auto descTy = cast<gpu::MemDescType>(desc.getType());
      uint16_t broadcastBits =
          toLinearLayout(descTy).getFreeVariableMasks().lookup(kBlock);
      if (twoCTAs)
        broadcastBits |= 1;
      if (broadcastBits)
        broadcastMasks.push_back(broadcastBits);
    }
  } else if (twoCTAs) {
    broadcastMasks.push_back(1);
  }
  return broadcastMasks;
}

TMAMulticastMaskEncoding getTMAMulticastMaskEncoding(int numCTAs,
                                                     uint16_t broadcastBits) {
  uint32_t varyingBits = broadcastBits & (numCTAs - 1);
  return {(numCTAs - 1u) ^ varyingBits, getGroupZeroMask(varyingBits)};
}

} // namespace nvidia_gpu
} // namespace triton
} // namespace mlir

#define GET_OP_CLASSES
#include "triton/Dialect/TritonNvidiaGPU/IR/Ops.cpp.inc"
