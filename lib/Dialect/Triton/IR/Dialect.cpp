#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Interfaces.h"
#include "triton/Dialect/Triton/IR/Types.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/TypeSwitch.h"

#include "triton/Dialect/Triton/IR/AttrInterfaces.cpp.inc"
#include "triton/Dialect/Triton/IR/Dialect.cpp.inc"
#include "triton/Dialect/Triton/IR/OpInterfaces.cpp.inc"

using namespace mlir;
using namespace mlir::triton;

#define GET_ATTRDEF_CLASSES
#include "triton/Dialect/Triton/IR/AttrDefs.cpp.inc"

//===----------------------------------------------------------------------===//
// TritonDialect Dialect Interfaces
//===----------------------------------------------------------------------===//

namespace {

class TritonCachePolicyInterface : public DialectCachePolicyInterface {
public:
  using DialectCachePolicyInterface::DialectCachePolicyInterface;

  LogicalResult verifyCachePolicy(
      Attribute cachePolicy, CachePolicyOperation operation,
      function_ref<InFlightDiagnostic()> emitError) const override {
    auto policy = dyn_cast<CachePolicyAttr>(cachePolicy);
    if (!policy)
      return emitError() << "unsupported Triton cache policy attribute "
                         << cachePolicy;
    return verifyCacheModifier(policy.getCacheModifier(), operation, emitError);
  }
};

} // namespace

bool TritonInlinerInterface::isLegalToInline(Operation *call,
                                             Operation *callable,
                                             bool wouldBeCloned) const {
  auto funcOp = dyn_cast<triton::FuncOp>(callable);
  if (!funcOp)
    return true;
  if (funcOp->hasAttr("noinline"))
    return !funcOp->getAttrOfType<BoolAttr>("noinline").getValue();
  return true;
}

/// Handle the given inlined terminator by replacing it with a new operation
/// as necessary.
void TritonInlinerInterface::handleTerminator(Operation *op,
                                              Block *newDest) const {
  // Only return needs to be handled here.
  auto returnOp = dyn_cast<triton::ReturnOp>(op);
  if (!returnOp)
    return;

  // Replace the return with a branch to the dest.
  OpBuilder builder(op);
  mlir::cf::BranchOp::create(builder, op->getLoc(), newDest,
                             returnOp.getOperands());
  op->erase();
}

/// Handle the given inlined terminator by replacing it with a new operation
/// as necessary.
void TritonInlinerInterface::handleTerminator(Operation *op,
                                              ValueRange valuesToRepl) const {
  // Only return needs to be handled here.
  auto returnOp = cast<triton::ReturnOp>(op);

  // Replace the values directly with the return operands.
  assert(returnOp.getNumOperands() == valuesToRepl.size());
  for (const auto &it : llvm::enumerate(returnOp.getOperands()))
    valuesToRepl[it.index()].replaceAllUsesWith(it.value());
}

Value TritonInlinerInterface::handleResult(OpBuilder &builder, Operation *call,
                                           Operation *, Value result,
                                           DictionaryAttr) const {
  // Multi-result calls carry hints on per-result tt.annotate operations.
  if (call->getNumResults() != 1)
    return result;

  SmallVector<NamedAttribute> hints;
  static constexpr llvm::StringLiteral hintAttrs[] = {
      "tt.divisibility", "tt.contiguity", "tt.constancy"};
  for (StringRef attrName : hintAttrs) {
    if (Attribute attr = call->getDiscardableAttr(attrName))
      hints.emplace_back(builder.getStringAttr(attrName), attr);
  }
  if (hints.empty())
    return result;

  auto annotate = AnnotateOp::create(builder, result.getLoc(), result);
  annotate->setAttrs(builder.getDictionaryAttr(hints));

  // Multi-block inlining uses a fresh continuation block argument for the
  // call result. The annotation already dominates its uses.
  if (auto arg = dyn_cast<BlockArgument>(result);
      arg && arg.getOwner() == builder.getInsertionBlock())
    return annotate.getResult();

  // In the single-block case, handleTerminator forwards the return operand
  // to the call's users. Annotate that operand without rewriting other uses
  // of the underlying value, which may precede the annotation.
  auto returnOp = cast<ReturnOp>(builder.getInsertionBlock()->getTerminator());
  assert(returnOp.getNumOperands() == 1 && returnOp->getOperand(0) == result);
  returnOp->setOperand(0, annotate.getResult());
  return result;
}

void TritonDialect::initialize() {
  registerTypes();

  addAttributes<
#define GET_ATTRDEF_LIST
#include "triton/Dialect/Triton/IR/AttrDefs.cpp.inc"
      >();

  addOperations<
#define GET_OP_LIST
#include "triton/Dialect/Triton/IR/Ops.cpp.inc"
      >();

  // We can also add interface here.
  addInterfaces<TritonCachePolicyInterface>();
  addInterfaces<TritonInlinerInterface>();
}

Operation *TritonDialect::materializeConstant(OpBuilder &builder,
                                              Attribute value, Type type,
                                              Location loc) {
  return arith::ConstantOp::materialize(builder, value, type, loc);
}
