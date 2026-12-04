#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LogicalResult.h"

#include "triton/Dialect/Triton/IR/OpInterfaces.h"
#include "triton/Dialect/Triton/IR/Types.h"

namespace mlir {
namespace triton {

LogicalResult eraseIfPredicateIsFalse(PredicatedOpInterface op,
                                      PatternRewriter &rewriter) {
  Value pred = op.getPredicateOperand();
  if (op->getNumResults() || !pred || !matchPattern(pred, m_Zero()))
    return failure();
  rewriter.eraseOp(op);
  return success();
}

namespace impl {

LogicalResult verifyTransposeOpInterface(Operation *op) {
  TransposeOpInterface transposeOp = cast<TransposeOpInterface>(op);
  auto rank = cast<ShapedType>(transposeOp.getSrc().getType()).getRank();
  auto order = transposeOp.getOrder();
  if (static_cast<size_t>(rank) != order.size()) {
    return op->emitError(
        "order must have the same size as the rank of the operand and result");
  }

  SmallVector<int32_t, 8> sortedOrder(order);
  llvm::sort(sortedOrder);
  for (int32_t i = 0; i < sortedOrder.size(); i++) {
    if (sortedOrder[i] != i) {
      return op->emitError("order must be a permutation of [0, ..., rank - 1]");
    }
  }

  return success();
}

// Packing and sparsity can change the stored dimensions, so each dot op
// checks its logical reduction and output dimensions.
LogicalResult verifyDotOpInterface(Operation *op) {
  DotOpInterface dotOp = cast<mlir::triton::DotOpInterface>(op);

  if (dotOp->getNumOperands() < 3)
    return dotOp->emitOpError("expected at least 3 operands");
  auto aTy = cast<ShapedType>(dotOp->getOperand(0).getType());
  auto bTy = cast<ShapedType>(dotOp->getOperand(1).getType());
  auto cTy = cast<ShapedType>(dotOp->getOperand(2).getType());
  auto aShape = aTy.getShape();
  auto bShape = bTy.getShape();
  auto cShape = cTy.getShape();
  // Check if all 3d or all 2d
  if (aShape.size() != 2 && aShape.size() != 3)
    return dotOp->emitOpError("expected operands to be 2d or 3d");
  if (aShape.size() != bShape.size() || aShape.size() != cShape.size())
    return dotOp->emitOpError("expected all operands to have the same rank");

  // A's last dimension and B's second-to-last must have the same logical K.
  // Counting stored matrix values, dense dots require aK == bK. Sparse A stores
  // half the values, so sparse dots require 2 * aK == bK.
  if (!dotOp.verifyDims())
    return dotOp->emitOpError("incompatible reduction dimensions");

  // Check the batch dimension
  if (aShape.size() == 3 && (aShape[0] != cShape[0] || bShape[0] != cShape[0]))
    return dotOp->emitOpError(
        "expected matching batch dimensions for A, B and the result");
  // Check the output shape
  if (!dotOp.verifyOutputDims())
    return dotOp->emitOpError(
        "expected output dimensions to match logical M from A and N from B");
  return success();
}

} // namespace impl
} // namespace triton
} // namespace mlir
