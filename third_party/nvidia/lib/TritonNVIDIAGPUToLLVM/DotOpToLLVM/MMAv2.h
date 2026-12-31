#ifndef TRITON_NVIDIA_DOT_OP_TO_LLVM_MMAV2_H
#define TRITON_NVIDIA_DOT_OP_TO_LLVM_MMAV2_H

#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "triton/Dialect/Triton/IR/OpInterfaces.h"
#include <array>
#include <map>

namespace mlir {
class LLVMTypeConverter;
class ConversionPatternRewriter;
} // namespace mlir

namespace mlir::triton::NVIDIA::mmaV2 {

using ValueTableV2 = std::map<std::array<int, 3>, Value>;

// Per-thread MMA operand register counts along m, n, k. Registers hold 32 bits,
// or 64 bits for fp64. For m16n8k32 with i8 inputs, the counts are {2, 1, 2},
// with four i8 elements per register.
struct NumRegisters {
  int m;
  int n;
  int k;
};

// Base indices into the per-thread A/B tiles for one MMA.
// BaseOffset::m = NumRegisters.m * m where 0 <= m < repM.
// (Similarly for n and k.)
struct BaseOffset {
  int m;
  int n;
  int k;
};

ValueTableV2 getMmaOperandTable(const LLVMTypeConverter *typeConverter,
                                Location loc,
                                ConversionPatternRewriter &rewriter,
                                ArrayRef<Value> uniqueElems, int batch,
                                int repOuter, int repK, RankedTensorType type,
                                const NumRegisters &numRegisters,
                                bool padFP4 = false);

std::array<SmallVector<Value>, 2>
getMmaInputs(Location loc, ConversionPatternRewriter &rewriter, int batch,
             const BaseOffset &base, const NumRegisters &numRegisters,
             Type operandTy, const ValueTableV2 &ha, const ValueTableV2 &hb);

Value emitMma(Location loc, ConversionPatternRewriter &rewriter, Type resultTy,
              ValueRange a, ValueRange b, ValueRange c, ArrayRef<int64_t> shape,
              std::optional<NVVM::MMAIntOverflow> overflow,
              std::array<NVVM::MMATypes, 2> types);

LogicalResult convertByteDot(DotOpInterface op, Value a, Value b, Value c,
                             bool aSigned, bool bSigned,
                             const LLVMTypeConverter *typeConverter,
                             ConversionPatternRewriter &rewriter);

} // namespace mlir::triton::NVIDIA::mmaV2

#endif
