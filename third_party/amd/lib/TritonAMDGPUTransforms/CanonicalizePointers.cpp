#include "TritonAMDGPUTransforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Iterators.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/DiscardableAttributes.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetOperations.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/LogicalResult.h"
#include <utility>

#define DEBUG_TYPE "tritonamdgpu-canonicalize-pointers"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace tt = mlir::triton;

namespace mlir {

#define GEN_PASS_DEF_TRITONAMDGPUCANONICALIZEPOINTERS
#include "TritonAMDGPUTransforms/Passes.h.inc"

// -----------------------------------------------------------------------------
// Pointer canonicalizer utility class
// -----------------------------------------------------------------------------
// This class iterates through the argument of the `funcOp`, if the argument is
// a pointer, starts a walk through its transitive uses to build a in-memory
// data structure to record the current offset to that pointer. Only when the
// pointer is really loaded/stored we materialize the base pointer with the
// offset.
//
// Let's suppose that `arg0` is a pointer. The algorithm works like that:
//
// a) At the beginning the offset is a tensor initialized to zero, and we
//    associate with `%arg0` a `FatPtr{basePtr=%arg0, offset=0}`. Through the
//    algorithm `FatPtr.basePtr` represents the scalar base pointer (all the
//    uniform updates will go into that) and `FatPtr.offset` represents the
//    tensor offset (all the non-uniform updates will go into that)
//
//
// b) Follow the pointer through the IR. When we meet:
//    `%ptr = tt.addptr(%arg0, %offset)`
//
//    Isolate the uniform and the non-uniform contributions of %offset =
//    (%u_offset, %nu_offset) and update the scalar pointer and the tensor
//    offset
//    ```
//    %s_ptr = addi(%fatPoniters[ptr].basePtr, %u_offset)
//    %t_offset = addi(%fatPoniters[ptr].offset, %nu_offset)
//    %fatPointers[%ptr0] = FatPtr{base=%s_ptr, offset=%t_offset}
//    ```
// c) When we meet the `tt.load(%ptr)` or `tt.store(%ptr)` instructions,
//    replace that instruction with:
//    `%t_ptr = tt.splat(%fatPointers[%ptr].basePtr)
//    `%fat_ptr = tt.addptr(%t_ptr, %fatPointers[ptr].offset)`
//    `%data = tt.load(%fat_ptr)`
//
//    However, if the ptr pointing to a smaller-tensor, it's handled in
//    different way. See following for details.
//
// Please note that `%offset` might be a 32bit or 64bit integer. If
// we can, we would like to use 32 bit integers. This can happen under
// certain conditions:
//
// a) We can determine that the offset cannot overflow. In this case, we can
//    downcast the pointer just before emitting the load
// b) We know that the underlying memory size can be expressed as a 32 bit
//    value. In this case we can simply start with a 32bit offset and downcast
//    if we ever meet 64 bit operations (because we know that the offset can be
//    contained in 32 bits)
//
// JIT specialized function arguments pointing to small-tensor
// -----------------------------------------------------------
// In the context of this pass, we call a tensor "small-tensor" if its size is
// is not greater than 2G. The JIT machinery specializes kernel pointer
// arguments depending on if they are bound to small-tensors or not. If a
// specialized argument is bound to small-tensors, it will be associated with
// "tt.pointer_range=32" attribute. Hereinafter, we call such pointers as
// small-tensor-pointer.
//
// Small-tensor-pointers are canonicalized in different way. For example, given
// input like this:
//   %p1 = tt.addptr %p0, %ofst
//    ...
//   %p2 = tt.addptr %p1, %ofst2
//
// It will be canonicalized into following. Compared to the canonicalization
// for non-small-tensor-pointer, small-tensor-pointer canonicalization tries to
// update the offset in an attempt to reveal the original base of the underlying
// tensor, while the non-small-tensor-pointer canonicalization is to
// aggressively advance pointer (by the amount of uniform) on the fly.
//
//   %p1 = tt.addptr %p0, %ofst
//    ...
//   %p2 = tt.addptr %p0, (%ofst2 + %ofst)
//
// The rationale is three-fold:
//  - Correctness
//    Let ptr, ofst denote the base and offset, and let U and NU denote the
//    uniform and non-uniform parts of the offset. Consider an address
//    expression E1:
//         ptr + int64(U + NU)                     ---- E1
//    The transformation for non-small-tensor-pointer is to turn E1 into E2
//    as following, with new base and offset being "ptr + int64(U)" and
//    int64(NU), respectively.
//        (ptr + int64(U)) + int64(NU)             ---- E2
//    Note that E1 is not necessarily equals to E2 if U and NU are 32-bit
//    quantities! Consider an 32-bit offset expression
//          (0x2000000 + 0x4000000*((-32) + x1)), where x1 in [32, 40],
//    the uniform part is U = 0x2000000 - 0x4000000*32 = -0x7e000000, and
//    the non-uniform part is NU = 0x4000000*x1
//
//    Although NU start to overflow where x1 >= 32, (N + NU) can still fit in
//    32-bit, meaning E1 is always correct. However, in the case of E2, NU
//    overflow and is mistakenly signed extended to negative value!
//
//    This is bit tricky, please see https://github.com/ROCm/triton/issues/830
//    for details.
//
//  - To expose opportunities for buffer-ops optimization. When this pass see
//    a global memory operation with base pointer pointing to small-tensor,
//    it can safely convert it into a buffer-op without examining if the offset
//    is a non-negative value.
//
//  - Since memory operation of the same tensor share the same base, it
//    will make basic-AA work easier.
//

namespace {

// Extend `offset` into `toType` using a arith.extsi operation
Value createExtSIOffset(RewriterBase &rewriter, Location loc, Value offset,
                        Type toType) {
  if (auto tensorType = dyn_cast<RankedTensorType>(offset.getType())) {
    auto shape = tensorType.getShape();
    auto newTensorType =
        RankedTensorType::get(shape, toType, tensorType.getEncoding());
    return rewriter.createOrFold<arith::ExtSIOp>(loc, newTensorType, offset);
  }
  return rewriter.createOrFold<arith::ExtSIOp>(loc, toType, offset);
}

// Narrow `offset` into `toType` using a arith.trunci operation
Value createTruncIOffset(RewriterBase &rewriter, Location loc, Value offset,
                         Type toType) {
  Type elementType = getElementTypeOrSelf(offset);
  if (elementType.isInteger(32))
    return offset;

  if (auto tensorType = dyn_cast<RankedTensorType>(offset.getType())) {
    auto shape = tensorType.getShape();
    auto newTensorType =
        RankedTensorType::get(shape, toType, tensorType.getEncoding());
    return rewriter.createOrFold<arith::TruncIOp>(loc, newTensorType, offset);
  }
  return rewriter.createOrFold<arith::TruncIOp>(loc, toType, offset);
}

using ScalarToSplatMap = llvm::SmallMapVector<std::pair<Value, Type>, Value, 8>;

// Helper function to determine if the given `op` is a constant tensor and in
// that case return the scalar value.
std::optional<Value>
maybeGetOrCreateScalarConstant(RewriterBase &rewriter, Location loc, Value expr,
                               ScalarToSplatMap *scalarToSplatMap = nullptr) {
  Operation *op = expr.getDefiningOp();

  // Check for splatness
  if (auto splatOp = dyn_cast_or_null<tt::SplatOp>(op)) {
    if (scalarToSplatMap) {
      auto key = std::pair(splatOp.getSrc(), splatOp.getType());
      (*scalarToSplatMap)[key] = expr;
    }
    return splatOp.getSrc();
  }

  // Check for constant
  DenseIntElementsAttr constVal;
  if (auto constOp = dyn_cast_or_null<arith::ConstantOp>(op)) {
    Value val = constOp.getResult();
    if (matchPattern(val, m_Constant(&constVal)) && constVal.isSplat())
      return arith::ConstantOp::create(rewriter, loc,
                                       constVal.getSplatValue<IntegerAttr>());
  }

  // Check for block arguments
  if (auto blockArg = dyn_cast_or_null<BlockArgument>(expr)) {
    Type type = blockArg.getType();
    if (!isa<RankedTensorType>(type))
      return blockArg;
  }

  return {};
}

bool isScalarIntConst(Value v) {
  auto constOp = v.getDefiningOp<mlir::arith::ConstantOp>();
  if (!constOp)
    return false;

  return TypeSwitch<Attribute, bool>(constOp.getValue())
      .Case<IntegerAttr>([](auto intAttr) { return true; })
      .Default([](auto) { return false; });
}

bool isScalarIntZero(Value v) {
  auto constOp = v.getDefiningOp<mlir::arith::ConstantOp>();
  if (!constOp)
    return false;

  return TypeSwitch<Attribute, bool>(constOp.getValue())
      .Case<IntegerAttr>(
          [](auto intAttr) { return intAttr.getValue().isZero(); })
      .Default([](auto) { return false; });
}

bool isTensorIntZero(Value v) {
  if (!getElementTypeOrSelf(v).isInteger())
    return false;
  if (auto splatOp = v.getDefiningOp<tt::SplatOp>())
    return isScalarIntZero(splatOp.getSrc());
  return isZeroFillConst(v);
}

bool isIntZero(Value v) { return isTensorIntZero(v) || isScalarIntZero(v); }

Type getWiderElementIntType(Value v1, Value v2) {
  auto t1 = getElementTypeOrSelf(v1);
  auto t2 = getElementTypeOrSelf(v2);

  assert(t1.isIntOrIndex() && t2.isIntOrIndex() && "expect int type");
  return t1.getIntOrFloatBitWidth() > t2.getIntOrFloatBitWidth() ? t1 : t2;
}

Value createCastOffset(RewriterBase &rewriter, Location loc, Value offset,
                       Type toType) {
  auto offsetTyBits = getElementTypeOrSelf(offset).getIntOrFloatBitWidth();
  auto toTyBits = toType.getIntOrFloatBitWidth();

  if (offsetTyBits == toTyBits)
    return offset;

  if (offsetTyBits < toTyBits)
    return createExtSIOffset(rewriter, loc, offset, toType);

  return createTruncIOffset(rewriter, loc, offset, toType);
}

// Returns v1 + v2, both v1 and v2 must be of the same kind, i.e. both are
// scalars or both are tensors.
Value createAddOffsetsOfSameKind(RewriterBase &rewriter, Location loc, Value v1,
                                 Value v2) {
  auto resultTy = getWiderElementIntType(v1, v2);

  if (isIntZero(v1))
    return createCastOffset(rewriter, loc, v2, resultTy);

  if (isIntZero(v2))
    return createCastOffset(rewriter, loc, v1, resultTy);

  v1 = createCastOffset(rewriter, loc, v1, resultTy);
  v2 = createCastOffset(rewriter, loc, v2, resultTy);

  return rewriter.createOrFold<arith::AddIOp>(loc, v1, v2);
}

Value createAddUniformAndNonUniform(RewriterBase &rewriter, Location loc,
                                    Value uniform, Value nonUniform) {
  auto resultTy = getWiderElementIntType(uniform, nonUniform);

  if (isScalarIntZero(uniform))
    return createCastOffset(rewriter, loc, nonUniform, resultTy);

  auto castUniform = createCastOffset(rewriter, loc, uniform, resultTy);
  auto castNonUniform = createCastOffset(rewriter, loc, nonUniform, resultTy);

  Value uniformSplat =
      tt::SplatOp::create(rewriter, loc, castNonUniform.getType(), castUniform);

  if (isTensorIntZero(nonUniform))
    return uniformSplat;

  return rewriter.createOrFold<arith::AddIOp>(loc, uniformSplat,
                                              castNonUniform);
}

// Narrowing logic
// For now we allow to narrow down to 32 bits only in the following case:
// - `baseOffset` is 32-bits and `addOffset`(64-bits) is zero
bool canNarrowOffset(Value baseOffset, Value addOffset) {
  Type addOffsetType = getElementTypeOrSelf(addOffset);
  auto baseSplatOp = baseOffset.getDefiningOp<tt::SplatOp>();
  return baseSplatOp && addOffsetType.isInteger(32);
}

// Create a zero tensor with a given `type`
Value createTensorZero(RewriterBase &rw, Location loc, RankedTensorType type) {
  mlir::Attribute zeroAttr = rw.getZeroAttr(type.getElementType());
  auto zeroDenseAttr = DenseElementsAttr::get(type, zeroAttr);
  return arith::ConstantOp::create(rw, loc, zeroDenseAttr);
}

std::pair<Value, Value>
createDecomposeOffsetFromExpr(RewriterBase &rewriter, Location loc, Value expr,
                              int64_t bitness,
                              ScalarToSplatMap *scalarToSplatMap = nullptr);
// Offset extraction logic for an addition op:
// decompose(A+B) = {U(A)+U(B), NU(A)+NU(B)}
std::pair<Value, Value>
createDecomposeOffsetFromAdd(RewriterBase &rewriter, Location loc, Value expr,
                             int64_t bitness,
                             ScalarToSplatMap *scalarToSplatMap = nullptr) {
  auto addOp = expr.getDefiningOp<arith::AddIOp>();
  auto [uniformOffsetL, nonUniformOffsetL] = createDecomposeOffsetFromExpr(
      rewriter, loc, addOp.getLhs(), bitness, scalarToSplatMap);
  auto [uniformOffsetR, nonUniformOffsetR] = createDecomposeOffsetFromExpr(
      rewriter, loc, addOp.getRhs(), bitness, scalarToSplatMap);
  Value uniformAdd =
      createAddOffsetsOfSameKind(rewriter, loc, uniformOffsetL, uniformOffsetR);
  Value nonUniformAdd = createAddOffsetsOfSameKind(
      rewriter, loc, nonUniformOffsetL, nonUniformOffsetR);
  return {uniformAdd, nonUniformAdd};
}

// Offset extraction logic for a multiplication op:
// decompose(A*B) = {U(A)*U(B), NU(A)*NU(B)+NU(B)*U(A)+U(A)*NU(B)}
std::pair<Value, Value>
createDecomposeOffsetFromMul(RewriterBase &rewriter, Location loc, Value expr,
                             int64_t bitness,
                             ScalarToSplatMap *scalarToSplatMap = nullptr) {
  auto mulOp = expr.getDefiningOp<arith::MulIOp>();
  auto [uniformOffsetL, nonUniformOffsetL] = createDecomposeOffsetFromExpr(
      rewriter, loc, mulOp.getLhs(), bitness, scalarToSplatMap);
  auto [uniformOffsetR, nonUniformOffsetR] = createDecomposeOffsetFromExpr(
      rewriter, loc, mulOp.getRhs(), bitness, scalarToSplatMap);
  Value uniformMul =
      arith::MulIOp::create(rewriter, loc, uniformOffsetL, uniformOffsetR);

  Value uniformOffsetLSplat = tt::SplatOp::create(
      rewriter, loc, nonUniformOffsetL.getType(), uniformOffsetL);
  Value uniformOffsetRSplat = tt::SplatOp::create(
      rewriter, loc, nonUniformOffsetR.getType(), uniformOffsetR);

  Value nonUNonU = arith::MulIOp::create(rewriter, loc, nonUniformOffsetL,
                                         nonUniformOffsetR);
  Value nonUU = arith::MulIOp::create(rewriter, loc, uniformOffsetLSplat,
                                      nonUniformOffsetR);
  Value uNonU = arith::MulIOp::create(rewriter, loc, nonUniformOffsetL,
                                      uniformOffsetRSplat);

  Value tmp = arith::AddIOp::create(rewriter, loc, nonUNonU, nonUU);
  Value nonUniformMul = arith::AddIOp::create(rewriter, loc, tmp, uNonU);
  return {uniformMul, nonUniformMul};
}

std::pair<Value, Value>
createDecomposeOffsetFromExpr(RewriterBase &rewriter, Location loc, Value expr,
                              int64_t bitness,
                              ScalarToSplatMap *scalarToSplatMap) {

  // Base case 1: it is a splat. Return the scalar constant as the uniform part
  if (auto scalarConst = maybeGetOrCreateScalarConstant(rewriter, loc, expr,
                                                        scalarToSplatMap)) {
    auto tensorZero =
        createTensorZero(rewriter, loc, cast<RankedTensorType>(expr.getType()));
    return {*scalarConst, tensorZero};
  }

  // Base case 2: block argument. Since it is not a scalar constant, it must be
  // a tensor. Note that this means we won't be able to decompose across loop
  // boundaries (TODO: giuseros).
  if (llvm::isa<BlockArgument>(expr)) {
    Value scalarZero = arith::ConstantIntOp::create(
        rewriter, loc, static_cast<int64_t>(0), static_cast<unsigned>(bitness));
    return {scalarZero, expr};
  }

  auto offsets =
      llvm::TypeSwitch<Operation *, std::pair<Value, Value>>(
          expr.getDefiningOp())
          .Case<tt::BroadcastOp>([&](auto broadcastOp) {
            auto [uniform, nonUniform] = createDecomposeOffsetFromExpr(
                rewriter, loc, broadcastOp.getSrc(), bitness, scalarToSplatMap);
            auto broadcastNonUniform = tt::BroadcastOp::create(
                rewriter, loc, broadcastOp.getType(), nonUniform);
            return std::make_pair(uniform, broadcastNonUniform);
          })
          .Case<tt::ExpandDimsOp>([&](auto expandOp) {
            auto [uniform, nonUniform] = createDecomposeOffsetFromExpr(
                rewriter, loc, expandOp.getSrc(), bitness, scalarToSplatMap);
            auto expandNonUniform = tt::ExpandDimsOp::create(
                rewriter, loc, nonUniform, expandOp.getAxis());
            return std::make_pair(uniform, expandNonUniform);
          })
          .Case<tt::ReshapeOp>([&](auto reshapeOp) {
            auto [uniform, nonUniform] = createDecomposeOffsetFromExpr(
                rewriter, loc, reshapeOp.getSrc(), bitness, scalarToSplatMap);
            Value reshapeNonUniform = tt::ReshapeOp::create(
                rewriter, loc, reshapeOp.getType(), nonUniform,
                reshapeOp.getEfficientLayout());
            return std::make_pair(uniform, reshapeNonUniform);
          })
          .Case<arith::AddIOp>([&](Operation *op) {
            return createDecomposeOffsetFromAdd(rewriter, loc, expr, bitness,
                                                scalarToSplatMap);
          })
          .Case<arith::MulIOp>([&](Operation *op) {
            return createDecomposeOffsetFromMul(rewriter, loc, expr, bitness,
                                                scalarToSplatMap);
          })
          .Default([&](Operation *op) {
            // Base case 3: it is not a supported operation. We assume no
            // uniform part
            Value scalarZero = arith::ConstantIntOp::create(
                rewriter, loc, static_cast<int64_t>(0),
                static_cast<unsigned>(bitness));
            return std::make_pair(scalarZero, expr);
          });

  return offsets;
}

static const std::string kPtrCanonPrefix = "__amdpointercanonicalize.";
static const std::string kSCFThenRewrittenAttr =
    kPtrCanonPrefix + "scf-then-rewritten__";
static const std::string kSCFElseRewrittenAttr =
    kPtrCanonPrefix + "scf-else-rewritten__";
static const std::string kSCFIfOpYieldFatPtrOffsets =
    kPtrCanonPrefix + "scf-if-yield-fatptr-offsets__";

/// This struct is basically a thin wrapper over DenseMap<fatPtr, fatPtrAttrs>
/// where fatPtr == (base, offset) and fatPtrAttrs is itself a map of (name,
/// attribute).
/// It is used to associate metadata/attributes with the canonicalized fat
/// pointers, such as `tt.pointer_range` and whether operations involving them
/// can be narrowed (`canNarrow`).
struct FatPointers {
  struct FatPtrAttrs {
    FatPtrAttrs(const FatPtrAttrs &other) = default;
    FatPtrAttrs &operator=(const FatPtrAttrs &other) = default;
    // for map default insert
    FatPtrAttrs() = default;

    static FatPtrAttrs intersect(const FatPtrAttrs &lhs,
                                 const FatPtrAttrs &rhs) {
      FatPtrAttrs result;
      result.canNarrow = lhs.canNarrow && rhs.canNarrow;
      result.isSmallTensor = lhs.isSmallTensor && rhs.isSmallTensor;
      for (const auto &attr : lhs.attributes) {
        auto it = rhs.attributes.find(attr.first);
        if (it != rhs.attributes.end() && it->second == attr.second)
          result.attributes[attr.first] = attr.second;
      }
      return result;
    }

    llvm::SmallMapVector<StringRef, Attribute, 2> attributes;
    bool isSmallTensor = false;
    bool canNarrow = false;
  };

  using KeyT = std::pair<Value, Value>;
  using ValueT = FatPtrAttrs;
  using ValuePtrT = std::unique_ptr<FatPtrAttrs>;
  using DenseMapT = DenseMap<KeyT, ValuePtrT>;

  void collectFatPointerAttributes(const KeyT &k);
  ValueT &operator[](const KeyT &k) {
    if (!pointerAttrs.contains(k)) {
      pointerAttrs[k] = std::make_unique<ValueT>();
      collectFatPointerAttributes(k);
    }
    return *pointerAttrs[k];
  }

  ValueT &operator[](KeyT &&k) {
    if (!pointerAttrs.contains(k)) {
      pointerAttrs[k] = std::make_unique<ValueT>();
      collectFatPointerAttributes(k);
    }
    return *pointerAttrs[k];
  }

  template <typename T>
  using const_arg_type_t = typename llvm::const_pointer_or_const_ref<T>::type;
  const ValueT &at(const_arg_type_t<KeyT> k) const {
    // this is redundant - DenseMap will assert the same thing - but better to
    // have our own message
    assert(pointerAttrs.contains(k) &&
           "expected fatPtrs to contain remapped fat pointer");
    return *pointerAttrs.at(k);
  }

  bool contains(const KeyT &k) { return pointerAttrs.contains(k); }

private:
  DenseMapT pointerAttrs;
};

// TODO(max): reconsider this approach, specifically how narrowing and
// attributes are propagated starting from a tt.ptr.
void FatPointers::collectFatPointerAttributes(const KeyT &k) {
  auto [base, offset] = k;
  // The hints of a tt.annotate base describe the base alone; do not copy them
  // onto pointers derived from it.
  while (auto annotateOp = base.getDefiningOp<tt::AnnotateOp>())
    base = annotateOp.getSrc();
  // If it is the i-th block argument, then look if the operation defined some
  // _argi attribute and add it to the fat pointer attributes
  if (auto arg = dyn_cast<BlockArgument>(base)) {
    // If the value is a block parameter, the operation can specify
    // an attribute for the given parameter by using `tt.property_argi`
    // where `argi` refers to the arg number of the given parameter.
    // So we need to iterate through the property, find the right one
    // and push the property onto the pointers attributes.
    auto op = arg.getOwner()->getParentOp();
    for (NamedAttribute namedAttr : op->getAttrs()) {
      StringAttr attrName = namedAttr.getName();
      std::string argSuffix =
          llvm::formatv("_arg{0}", arg.getArgNumber()).str();
      if (!attrName.strref().ends_with(argSuffix))
        continue;

      auto newAttrName = attrName.strref().drop_back(argSuffix.size());
      pointerAttrs[k]->attributes[newAttrName] = namedAttr.getValue();
      // Propagate the argument to the offset if it is also a block
      // argument
      if (auto offsetArg = dyn_cast<BlockArgument>(offset))
        op->setAttr(
            llvm::formatv("{0}_arg{1}", newAttrName, offsetArg.getArgNumber())
                .str(),
            namedAttr.getValue());
    }
    return;
  }

  // Otherwise add the attributes of the base to the fat pointer
  for (auto baseAttr : base.getDefiningOp()->getAttrs())
    pointerAttrs[k]->attributes[baseAttr.getName()] = baseAttr.getValue();
}

Value createTensorPointer(RewriterBase &rewriter, Value basePtr, Value offset,
                          Location loc,
                          const FatPointers::FatPtrAttrs &fatPtrAttrs) {
  auto tensorType = dyn_cast<RankedTensorType>(offset.getType());

  // Scalar case: we only need to `tt.addptr %basePtr, %offset`
  if (!tensorType) {
    auto addPtrOp =
        tt::AddPtrOp::create(rewriter, loc, basePtr.getType(), basePtr, offset);
    for (const auto &attribute : fatPtrAttrs.attributes)
      addPtrOp->setAttr(attribute.first, attribute.second);
    return addPtrOp.getResult();
  }

  // Tensor case: splat the scalar pointer and add the (tensor) offset:
  // ```
  //    %tensorBasePtr = tt.splat %basePtr
  //    %tensorPtr = tt.addptr %tensorBasePtr, %offset
  // ```
  ArrayRef<int64_t> offsetShape = tensorType.getShape();
  auto tensorPtrType = RankedTensorType::get(offsetShape, basePtr.getType(),
                                             tensorType.getEncoding());
  if (fatPtrAttrs.canNarrow &&
      getElementTypeOrSelf(offset).getIntOrFloatBitWidth() > 32)
    offset = createTruncIOffset(rewriter, loc, offset, rewriter.getI32Type());

  tt::SplatOp tensorPtr =
      tt::SplatOp::create(rewriter, loc, tensorPtrType, basePtr);
  tt::AddPtrOp addPtrOp =
      tt::AddPtrOp::create(rewriter, loc, tensorPtrType, tensorPtr, offset);

  for (const auto &attribute : fatPtrAttrs.attributes)
    addPtrOp->setAttr(attribute.first, attribute.second);
  return addPtrOp.getResult();
}

/// Flatten the given value ranges into a single vector of values.
static SmallVector<Value> flattenValues(ArrayRef<ValueRange> values) {
  SmallVector<Value> result;
  for (const ValueRange &vals : values)
    llvm::append_range(result, vals);
  return result;
}

/// Assert that the given value range contains a single value and return it.
static Value getSingleValue(ValueRange values) {
  assert(values.size() == 1 && "expected single value");
  return values.front();
}

/// This is convenience class (that is a copy-paste of some of
/// OpConversionPattern) that keeps track of (and removes from) opToRewrite
/// after successful matchAndRewrite_ calls; subclasses must define
/// matchAndRewrite_ just as that would for conventional OpConversionPatterns.
template <typename SourceOp>
struct PointerCanonicalizationPattern : ConversionPattern {
  using OneToNOpAdaptor =
      typename SourceOp::template GenericAdaptor<ArrayRef<ValueRange>>;

  PointerCanonicalizationPattern(MLIRContext *context,
                                 llvm::SetVector<Operation *> &opsToRewrite,
                                 FatPointers &fatPtrs,
                                 llvm::SmallPtrSet<Block *, 8> &convertedBlocks,
                                 PatternBenefit benefit = 1)
      : ConversionPattern(SourceOp::getOperationName(), benefit, context),
        fatPtrs(fatPtrs), opToRewrite(opsToRewrite),
        convertedBlocks(convertedBlocks) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<ValueRange> operands,
                  ConversionPatternRewriter &rewriter) const override {
    auto sourceOp = cast<SourceOp>(op);
    if (failed(matchAndRewrite_(sourceOp, OneToNOpAdaptor(operands, sourceOp),
                                rewriter)))
      return failure();
    opToRewrite.remove(op);
    return success();
  }

  virtual LogicalResult
  matchAndRewrite_(SourceOp op, OneToNOpAdaptor adaptor,
                   ConversionPatternRewriter &rewriter) const = 0;

  FatPointers &fatPtrs;
  llvm::SetVector<Operation *> &opToRewrite;
  llvm::SmallPtrSet<Block *, 8> &convertedBlocks;
};

/// splat integer offset, keep base
class ConvertSplatOp : public PointerCanonicalizationPattern<tt::SplatOp> {
public:
  using PointerCanonicalizationPattern::PointerCanonicalizationPattern;

  LogicalResult
  matchAndRewrite_(tt::SplatOp splatOp, OneToNOpAdaptor adaptor,
                   ConversionPatternRewriter &rewriter) const override {
    ValueRange remappedOperands = adaptor.getSrc();
    if (remappedOperands.size() != 2) {
      // some prior op materialized the fat ptr, e.g.:
      // %3 = tt.bitcast %2
      // %4 = tt.splat %3
      return success();
    }
    Value fatPtrBase = remappedOperands[0];
    Value fatPtrOffset = remappedOperands[1];
    if (!llvm::isa<tt::PointerType>(fatPtrBase.getType()))
      return rewriter.notifyMatchFailure(splatOp,
                                         "non tt.ptr base unimplemented");
    if (!llvm::isa<IntegerType>(fatPtrOffset.getType()))
      return rewriter.notifyMatchFailure(splatOp,
                                         "non-integer offset unimplemented");

    RankedTensorType outType = splatOp.getResult().getType();
    auto newOffsetType = RankedTensorType::get(
        outType.getShape(), fatPtrOffset.getType(), outType.getEncoding());
    tt::SplatOp offset = tt::SplatOp::create(rewriter, splatOp.getLoc(),
                                             newOffsetType, fatPtrOffset);
    rewriter.replaceOpWithMultiple(splatOp, {{fatPtrBase, offset}});
    fatPtrs[{fatPtrBase, offset}] = fatPtrs.at({fatPtrBase, fatPtrOffset});

    return success();
  }
};

/// Broadcast offset, keep base.
class ConvertBroadcastOp
    : public PointerCanonicalizationPattern<tt::BroadcastOp> {
public:
  using PointerCanonicalizationPattern::PointerCanonicalizationPattern;

  LogicalResult
  matchAndRewrite_(tt::BroadcastOp broadcastOp, OneToNOpAdaptor adaptor,
                   ConversionPatternRewriter &rewriter) const override {
    ValueRange remappedOperands = adaptor.getSrc();
    if (remappedOperands.size() != 2) {
      // some prior op materialized the fat ptr, e.g.:
      // %3 = tt.bitcast %2
      // %4 = tt.broadcast %3
      return success();
    }

    Value fatPtrBase = remappedOperands[0];
    Value fatPtrOffset = remappedOperands[1];
    if (!llvm::isa<tt::PointerType>(fatPtrBase.getType()))
      return rewriter.notifyMatchFailure(broadcastOp,
                                         "non tt.ptr base unimplemented");
    auto offsetType = dyn_cast<RankedTensorType>(fatPtrOffset.getType());
    if (!offsetType)
      return rewriter.notifyMatchFailure(broadcastOp,
                                         "non-tensor offset unimplemented");

    auto outType =
        dyn_cast<RankedTensorType>(broadcastOp.getResult().getType());
    auto newOffsetType = RankedTensorType::get(
        outType.getShape(), offsetType.getElementType(), outType.getEncoding());
    tt::BroadcastOp newOffset = tt::BroadcastOp::create(
        rewriter, broadcastOp.getLoc(), newOffsetType, fatPtrOffset);
    rewriter.replaceOpWithMultiple(broadcastOp, {{fatPtrBase, newOffset}});
    fatPtrs[{fatPtrBase, newOffset}] = fatPtrs.at({fatPtrBase, fatPtrOffset});
    return success();
  }
};

/// Three cases:
/// 1. If it is a scalar pointer update -> bump only the base pointer;
/// 2. Constant tensor offset -> bump only the offset
/// 3. Non-constant tensor offset -> decompose parent(offset) into uniform and
/// non-uniform components.
class ConvertAddPtrOp : public PointerCanonicalizationPattern<tt::AddPtrOp> {
public:
  using PointerCanonicalizationPattern::PointerCanonicalizationPattern;

  LogicalResult
  matchAndRewrite_(tt::AddPtrOp addPtrOp, OneToNOpAdaptor adaptor,
                   ConversionPatternRewriter &rewriter) const override {
    ValueRange remappedPtr = adaptor.getPtr();
    if (remappedPtr.size() != 2) {
      // some prior op materialized the fat ptr, e.g.:
      // %3 = tt.bitcast %2
      // %4 = tt.addptr %3
      return success();
    }
    ValueRange nonRemappedOffset = adaptor.getOffset();
    if (nonRemappedOffset.size() != 1)
      return rewriter.notifyMatchFailure(
          addPtrOp, "expected AddPtrOp Offset to have not have been remapped");
    Value fatPtrBase = remappedPtr[0];
    Value fatPtrOffset = remappedPtr[1];
    Value origOffset = nonRemappedOffset[0];
    Location curLoc = addPtrOp.getLoc();

    RewriterBase::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(addPtrOp);

    if (fatPtrs.at({fatPtrBase, fatPtrOffset}).isSmallTensor)
      return rewriteSmallTensorPtr(addPtrOp, adaptor, rewriter);

    // Query all discardable attributes that we want to preserve
    std::array<StringRef, 3> propagateList{"tt.divisibility", "tt.contiguity",
                                           "tt.constancy"};
    SmallVector<NamedAttribute> propagatedAttrs =
        tt::filterDiscardableAttrs(addPtrOp.getOperation(), propagateList);
    auto currPtrTy = llvm::dyn_cast<RankedTensorType>(addPtrOp.getType());
    int currPtrRank = currPtrTy ? currPtrTy.getRank() : 1;
    auto doSetDiscardableAttrs = [&](tt::AddPtrOp newAddPtrOp) {
      auto newPtrTy = llvm::dyn_cast<RankedTensorType>(newAddPtrOp.getType());
      int newPtrRank = newPtrTy ? newPtrTy.getRank() : 1;
      if (newPtrRank == currPtrRank)
        newAddPtrOp->setDiscardableAttrs(propagatedAttrs);
    };

    // If it is a scalar pointer update, simply bump the base pointer
    if (llvm::isa<tt::PointerType>(addPtrOp.getPtr().getType())) {
      assert(llvm::isa<IntegerType>(origOffset.getType()) &&
             "expected offset to be integer type");
      auto newAddPtrOp = tt::AddPtrOp::create(
          rewriter, curLoc, fatPtrBase.getType(), fatPtrBase, origOffset);
      doSetDiscardableAttrs(newAddPtrOp);

      rewriter.replaceOpWithMultiple(addPtrOp, {{newAddPtrOp, fatPtrOffset}});
      fatPtrs[{newAddPtrOp, fatPtrOffset}] =
          fatPtrs.at({fatPtrBase, fatPtrOffset});
      return success();
    }

    assert(llvm::isa<RankedTensorType>(addPtrOp.getPtr().getType()) &&
           "expected Ptr to be RankedTensorType type");

    // Early exit for the case of a constant tensor
    if (auto scalarConst =
            maybeGetOrCreateScalarConstant(rewriter, curLoc, origOffset)) {
      tt::AddPtrOp newAddPtrOp = tt::AddPtrOp::create(
          rewriter, curLoc, fatPtrBase.getType(), fatPtrBase, *scalarConst);
      doSetDiscardableAttrs(newAddPtrOp);

      rewriter.replaceOpWithMultiple(addPtrOp, {{newAddPtrOp, fatPtrOffset}});
      // If we are updating the tensor pointer with a constant value, we can
      // propagate the attributes of the tensor pointer to the fat pointer.
      fatPtrs[{newAddPtrOp, fatPtrOffset}] =
          fatPtrs.at({fatPtrBase, fatPtrOffset});
      return success();
    }

    int64_t bitness = llvm::cast<RankedTensorType>(origOffset.getType())
                          .getElementTypeBitWidth();
    auto [uniformOffset, nonUniformOffset] =
        createDecomposeOffsetFromExpr(rewriter, curLoc, origOffset, bitness);

    auto newAddPtrOp = tt::AddPtrOp::create(
        rewriter, curLoc, fatPtrBase.getType(), fatPtrBase, uniformOffset);
    doSetDiscardableAttrs(newAddPtrOp);

    // Vector offset update (if any): bump the tensor offset
    bool canNarrow = fatPtrs.at({fatPtrBase, fatPtrOffset}).canNarrow;
    bool propagateAtrs = true;
    Value newOffset = fatPtrOffset;
    if (!isTensorIntZero(nonUniformOffset)) {
      Type addPtrOffsetType = getElementTypeOrSelf(nonUniformOffset);
      Type fatPtrOffsetType = getElementTypeOrSelf(fatPtrOffset);
      assert(addPtrOffsetType.isIntOrIndex() &&
             fatPtrOffsetType.isIntOrIndex() &&
             "expected both addPtrOffsetType and fatPtrOffsetType to be int or "
             "index type");
      canNarrow = canNarrow && canNarrowOffset(fatPtrOffset, nonUniformOffset);
      // Upcast or downcast the offset accordingly
      unsigned addPtrOffsetTypeWidth = addPtrOffsetType.getIntOrFloatBitWidth();
      unsigned fatPtrOffsetTypeWidth = fatPtrOffsetType.getIntOrFloatBitWidth();
      if (addPtrOffsetTypeWidth < fatPtrOffsetTypeWidth)
        nonUniformOffset = createExtSIOffset(rewriter, curLoc, nonUniformOffset,
                                             fatPtrOffsetType);
      else if (addPtrOffsetTypeWidth > fatPtrOffsetTypeWidth)
        nonUniformOffset = createTruncIOffset(
            rewriter, curLoc, nonUniformOffset, fatPtrOffsetType);

      newOffset = createAddOffsetsOfSameKind(rewriter, curLoc, nonUniformOffset,
                                             fatPtrOffset);
      propagateAtrs = false;
    }

    rewriter.replaceOpWithMultiple(addPtrOp, {{newAddPtrOp, newOffset}});
    auto nextFatPtr = std::pair{newAddPtrOp.getResult(), newOffset};
    fatPtrs[nextFatPtr].canNarrow = canNarrow;
    if (propagateAtrs)
      fatPtrs[nextFatPtr].attributes =
          fatPtrs.at({fatPtrBase, fatPtrOffset}).attributes;
    return success();
  }

private:
  LogicalResult
  rewriteSmallTensorPtr(tt::AddPtrOp addPtrOp, OneToNOpAdaptor adaptor,
                        ConversionPatternRewriter &rewriter) const {
    ValueRange remappedPtr = adaptor.getPtr();
    ValueRange nonRemappedOffset = adaptor.getOffset();

    assert(remappedPtr.size() == 2 && nonRemappedOffset.size() == 1 &&
           "expected to be satisfied in caller "
           "ConvertAddPtrOp::matchAndRewrite_");

    Value fatPtrBase = remappedPtr[0];
    Value fatPtrOffset = remappedPtr[1];
    Value origOffset = nonRemappedOffset[0];
    Location curLoc = addPtrOp.getLoc();

    RewriterBase::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(addPtrOp);

    const auto &oldAttr = fatPtrs.at({fatPtrBase, fatPtrOffset});

    LDBG("smal-tensor addPtr: " << addPtrOp);
    LDBG("   - isSmallTensor: " << oldAttr.isSmallTensor);
    LDBG("   - with originl offset: " << origOffset);
    LDBG("   - fatPtr base: " << fatPtrBase);
    LDBG("   - fatPtr offst: " << fatPtrOffset);

    // This loop goes over all offset expressions and try to decompose them
    // into uniform and non-uniform parts, and accumulte these two parts
    // respectively.
    //
    // Each iteration decompose the given offset expression into 3 categories
    //  - uniform value
    //  - non-uniform value
    //  - const-tensors value, i.e. a tensor whose elements are equal.

    Value offsetExprs[] = {fatPtrOffset, origOffset};

    SmallVector<Value> uniforms;
    SmallVector<Value> nonUniforms;
    SmallVector<std::pair</*tensor*/ Value, /*element*/ Value>> splatTensors;

    ScalarToSplatMap scalarToSplatMap;

    for (auto offsetIter : offsetExprs) {
      Type offsetType = offsetIter.getType();
      if (offsetType.isIntOrIndex()) {
        // case 1: The offset value is a scalar.
        //
        // Note that we cannot unify this case with case-3 because
        // createDecomposeOffsetFromExpr() cannot handle scalar value.
        //
        uniforms.push_back(offsetIter);
      } else if (auto scalarConst = maybeGetOrCreateScalarConstant(
                     rewriter, curLoc, offsetIter, &scalarToSplatMap)) {
        // case 2: origOffset is a constant tensor (all elements are equal).
        splatTensors.push_back(std::pair(offsetIter, *scalarConst));
      } else {
        // case 3: No trick we can make on this offset component, just
        // decomopose it into two parts.
        auto bitness =
            llvm::cast<RankedTensorType>(offsetType).getElementTypeBitWidth();
        auto [uniformOffset, nonUniformOffset] = createDecomposeOffsetFromExpr(
            rewriter, curLoc, offsetIter, bitness, &scalarToSplatMap);

        uniforms.push_back(uniformOffset);
        nonUniforms.push_back(nonUniformOffset);
      }
    }
    // Note: uniforms could be empty, and hence subsequent uniformSum could be
    // none. Accumulate the uniform offsets and non-unform offsets.
    Value uniformSum;
    Value nonUniformSum;
    while (true) {
      for (auto uniformValue : uniforms) {
        if (!uniformSum)
          uniformSum = uniformValue;
        else
          uniformSum = createAddOffsetsOfSameKind(rewriter, curLoc, uniformSum,
                                                  uniformValue);
      }

      // Accumulate the uniform offsets
      for (auto noUniformValue : nonUniforms) {
        if (!nonUniformSum)
          nonUniformSum = noUniformValue;
        else
          nonUniformSum = createAddOffsetsOfSameKind(
              rewriter, curLoc, nonUniformSum, noUniformValue);
      }

      // Each element in splatTensors can be added as a scalar (uniform) or as
      // a tensor (non-uniform). Care must taken to avoid generating
      // duplicated splat operation.
      // e.g. Consider an element in splatTensors: sx = tt.spalt(x)
      //
      // If we blindly add "x" to uniformSum:
      //  - if uniformSum is 0, then we have to generate dup=tt.splat(x),
      //    before it is added to the non-uniforum part. Note that the
      //    expression "dup" and "sx" are redundant.
      //  - if the uniformSum is not 0, then it's desirable to add this
      //    const-tensor as scalar.
      //
      if (splatTensors.empty())
        break;

      bool asScalar = uniformSum && isScalarIntConst(uniformSum) &&
                      !isScalarIntZero(uniformSum);
      // To decide if splat(constant) contribute as a scalar or a tensor.
      if (asScalar) {
        // The asScalar was set to true based on heuristic. However, it may be
        // illegal to do so. The condition splatTensors.size() != 0
        // indicates that final offset must be a tensor. We have to contribute
        // splatTensors as tensor to make sure the resulting offset has right
        // type!
        if (nonUniforms.empty())
          asScalar = false;
      }

      LDBG("   -- consider const-tensor as uniform: " << asScalar);
      nonUniforms.clear();
      uniforms.clear();
      for (auto [tensor, scalar] : splatTensors) {
        if (asScalar)
          uniforms.push_back(scalar);
        else
          nonUniforms.push_back(tensor);
      }
      splatTensors.clear();
    }

    LDBG("   -- new uniform offset: " << uniformSum);
    LDBG("   -- new non-uniform offset: " << nonUniformSum);

    // Ensure uniformSum has a value, even if it's just zero
    if (!uniformSum) {
      auto offsetType = fatPtrOffset.getType();
      auto bitness = offsetType.isIntOrIndex()
                         ? offsetType.getIntOrFloatBitWidth()
                         : llvm::cast<RankedTensorType>(offsetType)
                               .getElementTypeBitWidth();
      uniformSum = arith::ConstantIntOp::create(rewriter, curLoc, 0, bitness);
    }

    // Add uniform and non-uniform quantities together to be a new offset.
    assert(uniformSum && "uniformSum should have value, even if it is 0");
    Value newOffset;
    if (!nonUniformSum)
      newOffset = uniformSum;
    else {
      // Try to reruse existing splat(uniform) value.
      auto maybeSplat = scalarToSplatMap.lookup(
          std::pair(uniformSum, nonUniformSum.getType()));
      if (maybeSplat)
        newOffset = createAddOffsetsOfSameKind(rewriter, curLoc, maybeSplat,
                                               nonUniformSum);
      else
        newOffset = createAddUniformAndNonUniform(rewriter, curLoc, uniformSum,
                                                  nonUniformSum);
    }

    if (getElementTypeOrSelf(newOffset).getIntOrFloatBitWidth() > 32) {
      newOffset = createTruncIOffset(rewriter, curLoc, newOffset,
                                     rewriter.getI32Type());
    }

    // If the newOffset is not created in this function, chances are it could
    // already be mapped to another value, say y. In that case, we need to
    // use y instead of newOffset. Otherwise, consider the following sequence,
    // this operation (op1) feeds its result to op2 as the operand0. When op2
    // is visited, the framework will associate the op2.operand0, via
    // OneToNOpAdaptor, with <fatPtrBase, y> instead of <fatPtrBase, newOffset>.
    //
    //   op1: r = this-addPtr ...
    //   op2:   = op r, ...
    //
    // If we were using <fatPtrBase, newOffset> to set an entry in fatPtrs, we
    // would not be able to lookup the entry when op2 is visited, as it will
    // use index <fatPtrBase, y>.
    if (auto remapped = rewriter.getRemappedValue(newOffset);
        (remapped != nullptr) && (remapped != newOffset))
      newOffset = remapped;

    LDBG("   -- new offset: " << newOffset);

    rewriter.replaceOpWithMultiple(addPtrOp, {{fatPtrBase, newOffset}});

    auto nextFatPtr = std::pair{fatPtrBase, newOffset};
    fatPtrs[nextFatPtr] = oldAttr;
    fatPtrs[nextFatPtr].canNarrow = false;

    return success();
  }
};

/// Slice only offset and keep base - i.e.,
/// slice(fatPtrBase, fatPtrOffset) -> (fatPtrBase, slice(fatPtrOffset))
class ConvertExtractSliceOp
    : public PointerCanonicalizationPattern<tt::amdgpu::ExtractSliceOp> {
public:
  using PointerCanonicalizationPattern::PointerCanonicalizationPattern;

  LogicalResult
  matchAndRewrite_(tt::amdgpu::ExtractSliceOp extractSliceOp,
                   OneToNOpAdaptor adaptor,
                   ConversionPatternRewriter &rewriter) const override {
    ValueRange remappedOperands = adaptor.getSource();
    if (remappedOperands.size() != 2)
      return success();

    Value fatPtrBase = remappedOperands[0];
    Value fatPtrOffset = remappedOperands[1];
    if (!llvm::isa<tt::PointerType>(fatPtrBase.getType()))
      return rewriter.notifyMatchFailure(extractSliceOp,
                                         "non tt.ptr base unimplemented");

    auto fatPtrOffsetTy = dyn_cast<RankedTensorType>(fatPtrOffset.getType());
    if (!fatPtrOffsetTy)
      return rewriter.notifyMatchFailure(
          extractSliceOp, "non RankedTensorType offset unimplemented");

    Location loc = extractSliceOp->getLoc();
    RankedTensorType resultType = extractSliceOp.getResult().getType();
    auto slicedOffsetsTy = RankedTensorType::get(
        resultType.getShape(), fatPtrOffsetTy.getElementType(),
        resultType.getEncoding());
    Value slicedOffsets = tt::amdgpu::ExtractSliceOp::create(
        rewriter, loc, Type{slicedOffsetsTy}, Value{fatPtrOffset},
        extractSliceOp.getStaticOffsetsAttr());

    rewriter.replaceOpWithMultiple(extractSliceOp,
                                   {{fatPtrBase, slicedOffsets}});
    fatPtrs[{fatPtrBase, slicedOffsets}] =
        fatPtrs.at({fatPtrBase, fatPtrOffset});

    return success();
  }
};

/// Rewrite init args and result type and bb args.
class ConvertSCFForOp : public PointerCanonicalizationPattern<scf::ForOp> {
  using PointerCanonicalizationPattern::PointerCanonicalizationPattern;

public:
  LogicalResult
  matchAndRewrite_(scf::ForOp forOp, OneToNOpAdaptor adaptor,
                   ConversionPatternRewriter &rewriter) const override {
    SmallVector<size_t> valRangeLens;
    ArrayRef<ValueRange> remappedInits = adaptor.getInitArgs();
    for (ValueRange remappedInit : remappedInits)
      valRangeLens.push_back(remappedInit.size());

    // rewrite the body bb args
    Block *oldBodyBlock = forOp.getBody();
    auto oldTypes = oldBodyBlock->getArgumentTypes();
    TypeConverter::SignatureConversion sigConversion(oldTypes.size());
    // handle the 0th arg which is the induction var
    sigConversion.addInputs(0, {oldTypes[0]});
    for (unsigned i = 1, e = oldTypes.size(); i != e; ++i) {
      SmallVector<Type> remappedInitTypes =
          llvm::to_vector(remappedInits[i - 1].getTypes());
      sigConversion.addInputs(i, remappedInitTypes);
    }
    auto newBodyBlock =
        rewriter.applySignatureConversion(oldBodyBlock, sigConversion);

    // propagate fatPtrAttrs to bb arg fatPtrs in for body bb
    // skip iv at index 0
    int offset = 1;
    for (auto operands : remappedInits) {
      if (operands.size() == 2) {
        fatPtrs[{newBodyBlock->getArgument(offset),
                 newBodyBlock->getArgument(offset + 1)}] =
            fatPtrs.at({operands[0], operands[1]});
      }
      offset += operands.size();
    }

    SmallVector<Value> initArgs = flattenValues(adaptor.getInitArgs());
    auto newForOp = scf::ForOp::create(
        rewriter, forOp.getLoc(), getSingleValue(adaptor.getLowerBound()),
        getSingleValue(adaptor.getUpperBound()),
        getSingleValue(adaptor.getStep()), initArgs);

    newForOp->setAttrs(forOp->getAttrs());
    rewriter.eraseBlock(newForOp.getBody());
    rewriter.inlineRegionBefore(forOp.getRegion(), newForOp.getRegion(),
                                newForOp.getRegion().end());

    SmallVector<ValueRange> packedRets;
    for (unsigned i = 0, offset = 0; i < valRangeLens.size(); i++) {
      size_t len = valRangeLens[i];
      assert(offset < newForOp->getNumResults() &&
             "expected offset to be within bounds of results");
      ValueRange mappedValue = newForOp->getResults().slice(offset, len);
      // propagate fatPtrs
      if (mappedValue.size() == 2) {
        assert(remappedInits[i].size() == 2 &&
               "expected corresponding inits to be a remapped fat ptr");
        fatPtrs[{mappedValue[0], mappedValue[1]}] =
            fatPtrs.at({remappedInits[i][0], remappedInits[i][1]});
      }
      packedRets.push_back(mappedValue);
      offset += len;
    }

    rewriter.replaceOpWithMultiple(forOp, packedRets);

    return success();
  }
};

/// Rewrite with new remapped operands but also if the scf.yield is inside of
/// scf.if (possibly) annotate the scf.if.
class ConvertSCFYieldOp : public PointerCanonicalizationPattern<scf::YieldOp> {
public:
  using PointerCanonicalizationPattern::PointerCanonicalizationPattern;

  LogicalResult
  matchAndRewrite_(scf::YieldOp yieldOp, OneToNOpAdaptor adaptor,
                   ConversionPatternRewriter &rewriter) const override {
    ArrayRef<ValueRange> remappedYields = adaptor.getOperands();
    SmallVector<Value> newYieldedValues = flattenValues(remappedYields);
    // have to mutate here because otherwise scf.if, scf.for, and scf.while will
    // get confused about which yield is the "correct" yield (since there will
    // be two of them before the rewriter DCEs)
    rewriter.modifyOpInPlace(yieldOp, [&]() {
      yieldOp.getResultsMutable().clear();
      yieldOp.getResultsMutable().append(newYieldedValues);
    });

    // rewriting a parent op from a child op isn't a great idea but there's no
    // other to indicate to the parent IfOp that the result type can now be
    // rewritten and not before.
    if (auto ifOp = dyn_cast<scf::IfOp>(yieldOp->getParentOp())) {
      rewriter.modifyOpInPlace(ifOp, [&] {
        ifOp->setDiscardableAttr(ifOp.thenBlock() == yieldOp->getBlock()
                                     ? kSCFThenRewrittenAttr
                                     : kSCFElseRewrittenAttr,
                                 rewriter.getUnitAttr());
      });
      // set indices of fatPtrs so that IfOp can propagate canNarrow to
      // result users
      int offset = 0;
      SmallVector<int64_t> fatPtrOffsets;
      for (auto operands : remappedYields) {
        if (operands.size() == 2)
          fatPtrOffsets.push_back(offset);
        offset += operands.size();
      }
      if (!fatPtrOffsets.empty())
        yieldOp->setDiscardableAttr(
            kSCFIfOpYieldFatPtrOffsets,
            rewriter.getDenseI64ArrayAttr(fatPtrOffsets));
    }

    return success();
  }
};

/// Simple here means each block arg is replaced 1-1 with the remapped operand
/// types (e.g., scf.for does not use this helper because scf.for needs to skip
/// the 0th bb arg, the induction var).
static void convertSimpleBlockSignature(
    Block *oldBlock, ArrayRef<ValueRange> remappedOperands,
    ConversionPatternRewriter &rewriter, FatPointers &fatPtrs,
    llvm::SmallPtrSet<Block *, 8> &convertedBlocks) {
  // Skip blocks already expanded by a prior predecessor; just update fatPtrs.
  Block *newBlock = oldBlock;
  if (!convertedBlocks.contains(oldBlock)) {
    auto oldBlockTypes = oldBlock->getArgumentTypes();
    TypeConverter::SignatureConversion blockSigConversion(oldBlockTypes.size());
    for (unsigned i = 0, e = oldBlockTypes.size(); i != e; ++i) {
      SmallVector<Type> remappedInitTypes =
          llvm::to_vector(remappedOperands[i].getTypes());
      blockSigConversion.addInputs(i, remappedInitTypes);
    }
    newBlock = rewriter.applySignatureConversion(oldBlock, blockSigConversion);
    convertedBlocks.insert(newBlock);
  }

  int offset = 0;
  for (auto operands : remappedOperands) {
    if (operands.size() == 2) {
      assert(fatPtrs.contains({operands[0], operands[1]}) &&
             "expected fatPtrs to contain existing (op0, op1) fat pointer");
      fatPtrs[{newBlock->getArgument(offset),
               newBlock->getArgument(offset + 1)}] =
          fatPtrs.at({operands[0], operands[1]});
    }
    offset += operands.size();
  }
}

/// Rewrite init_args, result type, before region bb args, after region bb args.
class ConvertSCFWhileOp : public PointerCanonicalizationPattern<scf::WhileOp> {
public:
  using PointerCanonicalizationPattern::PointerCanonicalizationPattern;
  LogicalResult
  matchAndRewrite_(scf::WhileOp whileOp, OneToNOpAdaptor adaptor,
                   ConversionPatternRewriter &rewriter) const override {
    SmallVector<size_t> valRangeLens;
    ArrayRef<ValueRange> remappedInits = adaptor.getInits();
    for (ValueRange remappedInit : remappedInits)
      valRangeLens.push_back(remappedInit.size());

    convertSimpleBlockSignature(whileOp.getBeforeBody(), remappedInits,
                                rewriter, fatPtrs, convertedBlocks);
    convertSimpleBlockSignature(whileOp.getAfterBody(), remappedInits, rewriter,
                                fatPtrs, convertedBlocks);

    SmallVector<Value> initArgs = flattenValues(remappedInits);
    SmallVector<Type> resultTypes = llvm::map_to_vector(
        llvm::make_filter_range(
            initArgs, [](Value v) { return !v.getType().isInteger(1); }),
        [](Value v) { return v.getType(); });
    auto newWhileOp =
        scf::WhileOp::create(rewriter, whileOp.getLoc(), resultTypes, initArgs);

    newWhileOp->setAttrs(whileOp->getAttrs());
    rewriter.inlineRegionBefore(whileOp.getBefore(), newWhileOp.getBefore(),
                                newWhileOp.getBefore().end());
    rewriter.inlineRegionBefore(whileOp.getAfter(), newWhileOp.getAfter(),
                                newWhileOp.getAfter().end());

    SmallVector<ValueRange> packedRets;
    for (unsigned i = 0, offset = 0; i < valRangeLens.size(); i++) {
      // skip %cond
      if (remappedInits[i].size() == 1 &&
          remappedInits[i].getType()[0].isInteger(1))
        continue;
      size_t len = valRangeLens[i];
      assert(offset < newWhileOp->getNumResults() &&
             "expected offset to be within bounds of results");
      ValueRange mappedValue = newWhileOp->getResults().slice(offset, len);
      // propagate fatPtrs
      if (mappedValue.size() == 2) {
        assert(remappedInits[i].size() == 2 &&
               "expected corresponding inits to be a remapped fat ptr");
        fatPtrs[{mappedValue[0], mappedValue[1]}] =
            fatPtrs.at({remappedInits[i][0], remappedInits[i][1]});
      }
      packedRets.push_back(mappedValue);
      offset += len;
    }

    rewriter.replaceOpWithMultiple(whileOp, packedRets);

    return success();
  }
};

/// Rewrite with new operands.
class ConvertSCFConditionOp
    : public PointerCanonicalizationPattern<scf::ConditionOp> {
public:
  using PointerCanonicalizationPattern::PointerCanonicalizationPattern;
  LogicalResult
  matchAndRewrite_(scf::ConditionOp condOp, OneToNOpAdaptor adaptor,
                   ConversionPatternRewriter &rewriter) const override {
    SmallVector<Value> newArgs = flattenValues(adaptor.getArgs());
    // have to mutate here because otherwise scf.while will
    // get confused about which condition is the "correct" condition (since
    // there will be two of them before the rewriter DCEs)
    rewriter.modifyOpInPlace(condOp, [&]() {
      condOp.getArgsMutable().clear();
      condOp.getArgsMutable().append(newArgs);
    });
    return success();
  }
};

/// Rewrite operands for both true dest and false dest.
class ConvertCFCondBranch
    : public PointerCanonicalizationPattern<cf::CondBranchOp> {
public:
  using PointerCanonicalizationPattern::PointerCanonicalizationPattern;
  LogicalResult
  matchAndRewrite_(cf::CondBranchOp branchOp, OneToNOpAdaptor adaptor,
                   ConversionPatternRewriter &rewriter) const override {
    ArrayRef<ValueRange> remappedTrueOperands = adaptor.getTrueDestOperands();
    ArrayRef<ValueRange> remappedFalseOperands = adaptor.getFalseDestOperands();
    SmallVector<Value> trueOperands = flattenValues(remappedTrueOperands);
    SmallVector<Value> falseOperands = flattenValues(remappedFalseOperands);

    auto newOp = cf::CondBranchOp::create(
        rewriter, branchOp.getLoc(), branchOp.getCondition(),
        branchOp.getTrueDest(), trueOperands, branchOp.getFalseDest(),
        falseOperands);

    convertSimpleBlockSignature(branchOp.getTrueDest(), remappedTrueOperands,
                                rewriter, fatPtrs, convertedBlocks);
    convertSimpleBlockSignature(branchOp.getFalseDest(), remappedFalseOperands,
                                rewriter, fatPtrs, convertedBlocks);

    rewriter.replaceOp(branchOp, newOp);
    return success();
  }
};

/// Rewrite select(fatPtrTrue, fatPtrFalse) ->
///   (
///     select(fatPtrTrueBase, fatPtrTrueOffset),
///     select(fatPtrFalseBase, fatPtrFalseOffset)
///    )
///
/// Note, this should only be reached after both
/// operands have already been rewritten because DialectConversion walks
/// PreOrder in order ForwardDominance order: see
/// https://github.com/llvm/llvm-project/blob/58389b220a9354ed6c34bdb9310a35165579c5e3/mlir/lib/Transforms/Utils/DialectConversion.cpp#L2702
class ConvertArithSelectOp
    : public PointerCanonicalizationPattern<arith::SelectOp> {
public:
  using PointerCanonicalizationPattern::PointerCanonicalizationPattern;
  LogicalResult
  matchAndRewrite_(arith::SelectOp selectOp, OneToNOpAdaptor adaptor,
                   ConversionPatternRewriter &rewriter) const override {

    ValueRange fatPtrFalse = adaptor.getFalseValue();
    ValueRange fatPtrTrue = adaptor.getTrueValue();

    assert((fatPtrTrue.size() == 1 || fatPtrTrue.size() == 2) &&
           "expected 1 or 2 element fatPtrTrue");
    assert((fatPtrFalse.size() == 1 || fatPtrFalse.size() == 2) &&
           "expected 1 or 2 element fatPtrFalse");
    if (fatPtrTrue.size() == 1 && fatPtrFalse.size() == 1)
      return success();
    if (fatPtrTrue.size() != 2 || fatPtrFalse.size() != 2) {
      // Asymmetric case: one arm is already a materialized pointer, the other
      // is still a (base, offset) pair. Route the (base, offset) side through
      // createTensorPointer so the scalar base is splatted before combining
      // with a tensor offset; a raw tt.addptr would fail TT_AddPtrOp's
      // TypesMatchWith verifier here.
      auto materialize = [&](ValueRange fatPtr) -> Value {
        if (fatPtr.size() == 1)
          return getSingleValue(fatPtr);
        return createTensorPointer(rewriter, fatPtr[0], fatPtr[1],
                                   selectOp.getLoc(),
                                   fatPtrs.at({fatPtr[0], fatPtr[1]}));
      };
      Value trueOp = materialize(fatPtrTrue);
      Value falseOp = materialize(fatPtrFalse);
      auto newSelectOp = arith::SelectOp::create(
          rewriter, selectOp.getLoc(), selectOp.getType(),
          selectOp.getCondition(), trueOp, falseOp);
      rewriter.replaceOp(selectOp, newSelectOp);
      return success();
    }

    // If both have been traversed, then we can rewrite select of pointers as a
    // select of base and offset
    Value cond = selectOp.getCondition();
    Value baseTrue = fatPtrTrue[0], offsetTrue = fatPtrTrue[1];
    Value baseFalse = fatPtrFalse[0], offsetFalse = fatPtrFalse[1];

    // A tensor condition can't select between differing scalar bases, so
    // materialize both arms and select the full tensor pointers instead.
    if (isa<RankedTensorType>(cond.getType()) && baseTrue != baseFalse) {
      Value truePtr =
          createTensorPointer(rewriter, baseTrue, offsetTrue, selectOp.getLoc(),
                              fatPtrs.at({baseTrue, offsetTrue}));
      Value falsePtr = createTensorPointer(
          rewriter, baseFalse, offsetFalse, selectOp.getLoc(),
          fatPtrs.at({baseFalse, offsetFalse}));
      rewriter.replaceOp(selectOp,
                         arith::SelectOp::create(rewriter, selectOp.getLoc(),
                                                 cond, truePtr, falsePtr));
      return success();
    }

    // Select base and offset separately. Reuse the base when both arms share
    // it, so only the offset needs a select.
    Value newBase = baseTrue;
    if (baseTrue != baseFalse)
      newBase = arith::SelectOp::create(rewriter, selectOp.getLoc(), cond,
                                        baseTrue, baseFalse);
    Value newOffset = arith::SelectOp::create(rewriter, selectOp.getLoc(), cond,
                                              offsetTrue, offsetFalse);

    rewriter.replaceOpWithMultiple(selectOp, {{newBase, newOffset}});
    fatPtrs[{newBase, newOffset}] = FatPointers::FatPtrAttrs::intersect(
        fatPtrs.at({baseTrue, offsetTrue}),
        fatPtrs.at({baseFalse, offsetFalse}));

    return success();
  }
};

static SmallVector<int64_t> getYieldFatPtrOffsets(scf::YieldOp yieldOp) {
  SmallVector<int64_t> offsets;
  auto attr = yieldOp->getDiscardableAttr(kSCFIfOpYieldFatPtrOffsets);
  if (!attr)
    return offsets;
  auto indices = llvm::dyn_cast<DenseI64ArrayAttr>(attr);
  assert(indices && "expected fat ptr indices to be a DenseI64ArrayAttr");
  llvm::append_range(offsets, indices.asArrayRef());
  return offsets;
}

/// Rewrite result type only after both arms have been visited.
/// We contrive this to happen, even though DialectConversion does a PreOrder
/// walk, by checking for two attributes in the ConversionTarget
/// ("then_rewritten", and "else_rewritten").
class ConvertSCFIfOp : public PointerCanonicalizationPattern<scf::IfOp> {
public:
  using PointerCanonicalizationPattern::PointerCanonicalizationPattern;
  LogicalResult
  matchAndRewrite_(scf::IfOp ifOp, OneToNOpAdaptor adaptor,
                   ConversionPatternRewriter &rewriter) const override {
    bool withElseRegion = ifOp.getNumRegions() > 1;

    // A select between different bases under a tensor condition materializes
    // a full tensor of pointers (see ConvertArithSelectOp), so one arm's
    // yield can carry a plain pointer where the other arm still carries a
    // (base, offset) pair. Materialize the fat side of each such result so
    // both yields agree; consumers accept materialized pointers already.
    if (withElseRegion) {
      scf::YieldOp thenYield = ifOp.thenYield();
      scf::YieldOp elseYield = ifOp.elseYield();
      SmallVector<int64_t> thenOffsets = getYieldFatPtrOffsets(thenYield);
      SmallVector<int64_t> elseOffsets = getYieldFatPtrOffsets(elseYield);

      SmallVector<Value> thenOperands;
      SmallVector<Value> elseOperands;
      SmallVector<int64_t> normalizedOffsets;
      bool mixed = false;
      int64_t thenIdx = 0;
      int64_t elseIdx = 0;
      for (unsigned r = 0, e = ifOp.getNumResults(); r != e; ++r) {
        bool thenFat = llvm::is_contained(thenOffsets, thenIdx);
        bool elseFat = llvm::is_contained(elseOffsets, elseIdx);
        assert((!(thenFat || elseFat) ||
                isa<tt::PointerType>(
                    getElementTypeOrSelf(ifOp.getResult(r).getType()))) &&
               "fat ptr yield for a non-pointer result");
        if (thenFat != elseFat) {
          mixed = true;
          auto materialize = [&](scf::YieldOp yieldOp, int64_t start) {
            Value base = yieldOp.getOperand(start);
            Value offset = yieldOp.getOperand(start + 1);
            OpBuilder::InsertionGuard guard(rewriter);
            rewriter.setInsertionPoint(yieldOp);
            return createTensorPointer(rewriter, base, offset, yieldOp.getLoc(),
                                       fatPtrs.at({base, offset}));
          };
          thenOperands.push_back(thenFat ? materialize(thenYield, thenIdx)
                                         : thenYield.getOperand(thenIdx));
          elseOperands.push_back(elseFat ? materialize(elseYield, elseIdx)
                                         : elseYield.getOperand(elseIdx));
        } else {
          if (thenFat)
            normalizedOffsets.push_back(thenOperands.size());
          thenOperands.push_back(thenYield.getOperand(thenIdx));
          elseOperands.push_back(elseYield.getOperand(elseIdx));
          if (thenFat) {
            thenOperands.push_back(thenYield.getOperand(thenIdx + 1));
            elseOperands.push_back(elseYield.getOperand(elseIdx + 1));
          }
        }
        thenIdx += thenFat ? 2 : 1;
        elseIdx += elseFat ? 2 : 1;
      }

      if (mixed) {
        auto resetYield = [&](scf::YieldOp yieldOp, ArrayRef<Value> operands) {
          rewriter.modifyOpInPlace(yieldOp, [&] {
            yieldOp.getResultsMutable().clear();
            yieldOp.getResultsMutable().append(operands);
            if (normalizedOffsets.empty())
              yieldOp->removeDiscardableAttr(kSCFIfOpYieldFatPtrOffsets);
            else
              yieldOp->setDiscardableAttr(
                  kSCFIfOpYieldFatPtrOffsets,
                  rewriter.getDenseI64ArrayAttr(normalizedOffsets));
          });
        };
        resetYield(thenYield, thenOperands);
        resetYield(elseYield, elseOperands);
      }
    }

#ifndef NDEBUG
    if (withElseRegion) {
      assert(ifOp.thenYield().getOperandTypes() ==
                 ifOp.elseYield().getOperandTypes() &&
             "ifOp types must match in both arms");
      if (auto thenFatPtrIndxs = ifOp.thenYield()->getDiscardableAttr(
              kSCFIfOpYieldFatPtrOffsets)) {
        assert(ifOp.elseYield()->hasAttr(kSCFIfOpYieldFatPtrOffsets) &&
               "expected then yield to report fat ptr indices");
        auto elseFatPtrIndxs =
            ifOp.elseYield()->getDiscardableAttr(kSCFIfOpYieldFatPtrOffsets);
        assert(elseFatPtrIndxs &&
               "expected else fat ptr indices as well as then fat ptr indices");

        DenseI64ArrayAttr thenIdxs =
            llvm::dyn_cast<DenseI64ArrayAttr>(thenFatPtrIndxs);
        DenseI64ArrayAttr elseIdxs =
            llvm::dyn_cast<DenseI64ArrayAttr>(elseFatPtrIndxs);
        assert(bool(thenIdxs) && bool(elseIdxs) &&
               "expected else fat ptr index attrs to be DenseI64ArrayAttr");
        for (auto [i, j] :
             llvm::zip(thenIdxs.asArrayRef(), elseIdxs.asArrayRef())) {
          assert(i == j &&
                 "expected thenFatPtrIndxs and elseFatPtrIndxs to agree");
          assert(i < ifOp.thenYield().getNumOperands() &&
                 i + 1 < ifOp.thenYield().getNumOperands() &&
                 "expected idx to be within bounds of IfOp's results");
        }
      }
    }
#endif

    auto newIfOp = scf::IfOp::create(rewriter, ifOp.getLoc(),
                                     ifOp.thenYield().getOperandTypes(),
                                     ifOp.getCondition(), withElseRegion);
    rewriter.inlineBlockBefore(ifOp.thenBlock(), newIfOp.thenBlock(),
                               newIfOp.thenBlock()->begin());
    if (withElseRegion)
      rewriter.inlineBlockBefore(ifOp.elseBlock(), newIfOp.elseBlock(),
                                 newIfOp.elseBlock()->begin());

    // Note only the `then` yield here is considered because this whole pass is
    // effectively 1:N type conversion and thus only the types are important
    // (and for `scf.if` the types along both `then`/`else` branches must be the
    // same).
    SmallVector<int64_t> yieldPtrOffsets =
        getYieldFatPtrOffsets(newIfOp.thenYield());
    for (int64_t idx : yieldPtrOffsets) {
      Value thenFatPtrBase = newIfOp.thenYield().getOperand(idx);
      Value thenFatPtrOffset = newIfOp.thenYield().getOperand(idx + 1);
      const auto &thenAttrs = fatPtrs.at({thenFatPtrBase, thenFatPtrOffset});
      if (withElseRegion) {
        Value elseFatPtrBase = newIfOp.elseYield().getOperand(idx);
        Value elseFatPtrOffset = newIfOp.elseYield().getOperand(idx + 1);
        const auto &elseAttrs = fatPtrs.at({elseFatPtrBase, elseFatPtrOffset});
        fatPtrs[{newIfOp.getResult(idx), newIfOp.getResult(idx + 1)}] =
            FatPointers::FatPtrAttrs::intersect(thenAttrs, elseAttrs);
      } else {
        fatPtrs[{newIfOp.getResult(idx), newIfOp.getResult(idx + 1)}] =
            thenAttrs;
      }
    }

    ResultRange results = newIfOp.getResults();
    SmallVector<ValueRange> replacements;
    SetVector<int64_t> ptrIndices(yieldPtrOffsets.begin(),
                                  yieldPtrOffsets.end());
    int64_t idx = 0;
    for (; idx < newIfOp.getNumResults();) {
      if (ptrIndices.contains(idx)) {
        replacements.push_back(results.slice(idx, 2));
        idx += 2;
      } else {
        replacements.push_back(results.slice(idx, 1));
        idx += 1;
      }
    }
    rewriter.replaceOpWithMultiple(ifOp, replacements);

    return success();
  }
};

/// Rewrite the non-cond operands and the signature of the dest bb.
class ConvertCFBranch : public PointerCanonicalizationPattern<cf::BranchOp> {
public:
  using PointerCanonicalizationPattern::PointerCanonicalizationPattern;
  LogicalResult
  matchAndRewrite_(cf::BranchOp branchOp, OneToNOpAdaptor adaptor,
                   ConversionPatternRewriter &rewriter) const override {
    ArrayRef<ValueRange> remappedDestOperands = adaptor.getDestOperands();
    SmallVector<Value> trueOperands = flattenValues(remappedDestOperands);

    auto newOp = cf::BranchOp::create(rewriter, branchOp.getLoc(),
                                      branchOp.getDest(), trueOperands);
    convertSimpleBlockSignature(branchOp.getDest(), remappedDestOperands,
                                rewriter, fatPtrs, convertedBlocks);
    rewriter.replaceOp(branchOp, newOp);
    return success();
  }
};

/// Rewrite to expand(base, offset) -> base, expand(offset)
class ConvertExpandDims
    : public PointerCanonicalizationPattern<tt::ExpandDimsOp> {
public:
  using PointerCanonicalizationPattern::PointerCanonicalizationPattern;
  LogicalResult
  matchAndRewrite_(tt::ExpandDimsOp expandOp, OneToNOpAdaptor adaptor,
                   ConversionPatternRewriter &rewriter) const override {
    ValueRange remappedOperands = adaptor.getSrc();
    if (remappedOperands.size() != 2)
      return success();
    Value fatPtrBase = remappedOperands[0];
    if (!llvm::isa<tt::PointerType>(fatPtrBase.getType()))
      return rewriter.notifyMatchFailure(
          expandOp, "only scalar base currently supported");
    Value fatPtrOffset = remappedOperands[1];

    RankedTensorType result =
        llvm::cast<RankedTensorType>(expandOp->getResultTypes().front());
    if (!llvm::isa<tt::PointerType>(result.getElementType()))
      return rewriter.notifyMatchFailure(
          expandOp, "expected expand_dim result to be tensor of tt.ptr");

    RankedTensorType newResult = RankedTensorType::get(
        result.getShape(),
        llvm::cast<RankedTensorType>(fatPtrOffset.getType()).getElementType(),
        result.getEncoding());
    auto newOffset =
        tt::ExpandDimsOp::create(rewriter, expandOp.getLoc(), newResult,
                                 fatPtrOffset, adaptor.getAxis());
    rewriter.replaceOpWithMultiple(expandOp, {{fatPtrBase, newOffset}});
    fatPtrs[{fatPtrBase, newOffset}] = fatPtrs.at({fatPtrBase, fatPtrOffset});

    return success();
  }
};

/// Rewrite reshape(base, offset) -> base, reshape(offset).
class ConvertReshape : public PointerCanonicalizationPattern<tt::ReshapeOp> {
public:
  using PointerCanonicalizationPattern::PointerCanonicalizationPattern;
  LogicalResult
  matchAndRewrite_(tt::ReshapeOp reshapeOp, OneToNOpAdaptor adaptor,
                   ConversionPatternRewriter &rewriter) const override {
    ValueRange remappedOperands = adaptor.getSrc();
    if (remappedOperands.size() != 2)
      return success();
    Value fatPtrBase = remappedOperands[0];
    if (!llvm::isa<tt::PointerType>(fatPtrBase.getType()))
      return rewriter.notifyMatchFailure(
          reshapeOp, "only scalar base currently supported");
    Value fatPtrOffset = remappedOperands[1];

    RankedTensorType result =
        llvm::cast<RankedTensorType>(reshapeOp->getResultTypes().front());
    if (!llvm::isa<tt::PointerType>(result.getElementType()))
      return rewriter.notifyMatchFailure(
          reshapeOp, "expected reshape result to be tensor of tt.ptr");

    RankedTensorType newResult = RankedTensorType::get(
        result.getShape(),
        llvm::cast<RankedTensorType>(fatPtrOffset.getType()).getElementType(),
        result.getEncoding());
    auto newOffset =
        tt::ReshapeOp::create(rewriter, reshapeOp.getLoc(), newResult,
                              fatPtrOffset, reshapeOp.getEfficientLayout());
    rewriter.replaceOpWithMultiple(reshapeOp, {{fatPtrBase, newOffset}});
    fatPtrs[{fatPtrBase, newOffset}] = fatPtrs.at({fatPtrBase, fatPtrOffset});

    return success();
  }
};

/// convert integer offset, keep base
class ConvertConvertLayoutOp
    : public PointerCanonicalizationPattern<tt::gpu::ConvertLayoutOp> {
public:
  using PointerCanonicalizationPattern::PointerCanonicalizationPattern;

  LogicalResult
  matchAndRewrite_(tt::gpu::ConvertLayoutOp cvtOp, OneToNOpAdaptor adaptor,
                   ConversionPatternRewriter &rewriter) const override {
    ValueRange remappedOperands = adaptor.getSrc();
    if (remappedOperands.size() != 2) {
      // some prior op materialized the fat ptr, e.g.:
      // %3 = tt.bitcast %2
      // %4 = tt.splat %3
      return success();
    }
    Value fatPtrBase = remappedOperands[0];
    Value fatPtrOffset = remappedOperands[1];
    if (!llvm::isa<tt::PointerType>(fatPtrBase.getType())) {
      return rewriter.notifyMatchFailure(cvtOp,
                                         "non tt.ptr base unimplemented");
    }
    auto offsetTensorTy = dyn_cast<RankedTensorType>(fatPtrOffset.getType());
    if (!offsetTensorTy) {
      return rewriter.notifyMatchFailure(
          cvtOp, "non RankedTensorType offset unimplemented");
    }

    RankedTensorType outType = cvtOp.getResult().getType();
    auto newOffsetType = RankedTensorType::get(outType.getShape(),
                                               offsetTensorTy.getElementType(),
                                               outType.getEncoding());
    tt::gpu::ConvertLayoutOp cvtOffset = tt::gpu::ConvertLayoutOp::create(
        rewriter, cvtOp.getLoc(), newOffsetType, fatPtrOffset);
    rewriter.replaceOpWithMultiple(cvtOp, {{fatPtrBase, cvtOffset}});
    fatPtrs[{fatPtrBase, cvtOffset}] = fatPtrs.at({fatPtrBase, fatPtrOffset});

    return success();
  }
};

/// tt.annotate attaches compiler hints to its operand. The hints describe the
/// whole pointer (base + offset), so they carry over to the base only while
/// the offset is zero and the annotated value is the scalar base itself, e.g.
/// tl.multiple_of on a pointer argument. Otherwise forward the fat pointer and
/// drop the hints.
class ConvertAnnotateOp
    : public PointerCanonicalizationPattern<tt::AnnotateOp> {
public:
  using PointerCanonicalizationPattern::PointerCanonicalizationPattern;

  LogicalResult
  matchAndRewrite_(tt::AnnotateOp annotateOp, OneToNOpAdaptor adaptor,
                   ConversionPatternRewriter &rewriter) const override {
    ValueRange remappedOperands = adaptor.getSrc();
    if (remappedOperands.size() != 2) {
      // Some prior op materialized the pointer; the hints still apply to it.
      auto newOp = tt::AnnotateOp::create(rewriter, annotateOp.getLoc(),
                                          remappedOperands[0]);
      newOp->setAttrs(annotateOp->getAttrDictionary());
      rewriter.replaceOpWithMultiple(annotateOp, {{newOp}});
      return success();
    }
    Value fatPtrBase = remappedOperands[0];
    Value fatPtrOffset = remappedOperands[1];
    if (annotateOp.getType() != fatPtrBase.getType() ||
        !isIntZero(fatPtrOffset)) {
      rewriter.replaceOpWithMultiple(annotateOp, {{fatPtrBase, fatPtrOffset}});
      return success();
    }

    auto newBase =
        tt::AnnotateOp::create(rewriter, annotateOp.getLoc(), fatPtrBase);
    newBase->setAttrs(annotateOp->getAttrDictionary());
    rewriter.replaceOpWithMultiple(annotateOp, {{newBase, fatPtrOffset}});
    fatPtrs[{newBase, fatPtrOffset}] = fatPtrs.at({fatPtrBase, fatPtrOffset});
    return success();
  }
};

template <typename SourceOp, int PtrLikeIdx = 0>
class MaterializeFatPointer : public PointerCanonicalizationPattern<SourceOp> {
public:
  using PointerCanonicalizationPattern<
      SourceOp>::PointerCanonicalizationPattern;

  LogicalResult matchAndRewrite_(
      SourceOp op,
      typename PointerCanonicalizationPattern<SourceOp>::OneToNOpAdaptor
          adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (!llvm::isa<tt::PointerType>(
            getElementTypeOrSelf(op->getOperandTypes()[PtrLikeIdx])))
      return rewriter.notifyMatchFailure(op,
                                         "expected operand to be pointer-like");
    ValueRange fatPtr = adaptor.getOperands()[PtrLikeIdx];
    if (fatPtr.size() != 2) {
      // some prior op materialized the fat ptr, e.g.:
      // %3 = tt.bitcast %2
      // %4 = tt.load %3
      return success();
    }

    Value fatPtrBase = fatPtr[0];
    Value fatPtrOffset = fatPtr[1];
    Location curLoc = op.getLoc();

    const FatPointers::FatPtrAttrs &fatPtrAttrs =
        this->fatPtrs.at({fatPtrBase, fatPtrOffset});
    SmallVector<Value> operands = op->getOperands();
    operands[PtrLikeIdx] = createTensorPointer(
        rewriter, fatPtrBase, fatPtrOffset, curLoc, fatPtrAttrs);

    if (op->getNumResults())
      rewriter.replaceOpWithNewOp<SourceOp>(
          op, op->getResultTypes(), ValueRange{operands}, op.getProperties(),
          op->getDiscardableAttrDictionary().getValue());
    else
      rewriter.replaceOpWithNewOp<SourceOp>(
          op, TypeRange{}, ValueRange{operands}, op.getProperties(),
          op->getDiscardableAttrDictionary().getValue());
    return success();
  }
};

template <typename SourceOp>
class MaterializeFatPointerVariadic
    : public PointerCanonicalizationPattern<SourceOp> {
public:
  using PointerCanonicalizationPattern<
      SourceOp>::PointerCanonicalizationPattern;

  LogicalResult matchAndRewrite_(
      SourceOp op,
      typename PointerCanonicalizationPattern<SourceOp>::OneToNOpAdaptor
          adaptor,
      ConversionPatternRewriter &rewriter) const override {
    Location curLoc = op.getLoc();
    SmallVector<Value> operands = op->getOperands();
    for (auto [i, maybeFatPtr] : llvm::enumerate(adaptor.getOperands())) {
      if (maybeFatPtr.size() != 2)
        continue;
      Value fatPtrBase = maybeFatPtr[0];
      Value fatPtrOffset = maybeFatPtr[1];

      const FatPointers::FatPtrAttrs &fatPtrAttrs =
          this->fatPtrs.at({fatPtrBase, fatPtrOffset});
      Value newPtr = createTensorPointer(rewriter, fatPtrBase, fatPtrOffset,
                                         curLoc, fatPtrAttrs);
      operands[i] = newPtr;
    }

    rewriter.replaceOpWithNewOp<SourceOp>(
        op, op->getResultTypes(), ValueRange{operands}, op.getProperties(),
        op->getDiscardableAttrDictionary().getValue());
    return success();
  }
};

static const std::string kInitFuncArgsRewritten =
    kPtrCanonPrefix + "init-func-ptr-args";
/// tt.func gets rewritten differently from all the other ops - the op itself is
/// not rewritten. What is rewritten are all tt.ptr args are rewritten (all
/// uses) to be %1 = unrealize_cast(%arg0: tt.ptr, c0: i32) -> tt.ptr. This
/// unrealized_cast is then (possibly) materialized in the second pass
/// (ConvertUnimplementedOpUnrealizedCasts) if it wasn't DCEd (via a user
/// extracting the tt.ptr and c0 operands).
struct InitFuncPtrArgs : OpRewritePattern<tt::FuncOp> {
  InitFuncPtrArgs(MLIRContext *context, FatPointers &fatPtrs,
                  bool enableLargeTensorPtrCanon_)
      : OpRewritePattern(context, 0), fatPtrs(fatPtrs),
        enableLargeTensorPtrCanon(enableLargeTensorPtrCanon_) {}

  LogicalResult matchAndRewrite(tt::FuncOp newOp,
                                PatternRewriter &rewriter) const override {
    if (newOp->hasAttr(kInitFuncArgsRewritten))
      return failure();

    rewriter.setInsertionPointToStart(&newOp.getBody().front());
    for (auto [idx, arg] : llvm::enumerate(newOp.getArguments())) {
      // The pointer argument needs to be a scalar
      if (!isa<tt::PointerType>(arg.getType()))
        continue;

      unsigned bitness = 64;
      if (auto pointerRangeAttr =
              newOp.getArgAttrOfType<IntegerAttr>(idx, "tt.pointer_range"))
        bitness = pointerRangeAttr.getInt();

      LDBG(idx << "-th argument: " << arg << ", bitness: " << bitness);
      if (!enableLargeTensorPtrCanon && (bitness == 64)) {
        LDBG("Do not init argument of large-tensor pointer: " << arg);
        continue;
      }

      Value zeroOffset = arith::ConstantIntOp::create(
          rewriter, newOp.getLoc(), static_cast<int64_t>(0), bitness);
      auto dummyCast = UnrealizedConversionCastOp::create(
          rewriter, arg.getLoc(), TypeRange{arg.getType()},
          ValueRange{arg, zeroOffset});
      rewriter.replaceAllUsesExcept(arg, dummyCast.getResult(0), dummyCast);
      fatPtrs[{arg, zeroOffset}].canNarrow = true;
      if (bitness != 64)
        fatPtrs[{arg, zeroOffset}].isSmallTensor = true;
    }

    newOp->setDiscardableAttr(kInitFuncArgsRewritten, rewriter.getUnitAttr());
    return success();
  }

  FatPointers &fatPtrs;
  bool enableLargeTensorPtrCanon;
};

/// No-op to make conversion framework happy.
class ConvertReturnOp : public PointerCanonicalizationPattern<tt::ReturnOp> {
public:
  using PointerCanonicalizationPattern::PointerCanonicalizationPattern;

  LogicalResult
  matchAndRewrite_(tt::ReturnOp returnOp, OneToNOpAdaptor adaptor,
                   ConversionPatternRewriter &rewriter) const override {
    auto returns = flattenValues(adaptor.getSrcs());
    rewriter.replaceOpWithNewOp<tt::ReturnOp>(returnOp, TypeRange{}, returns);
    return success();
  }
};

class ConvertFuncOpArgsUnrealizedCasts
    : public PointerCanonicalizationPattern<UnrealizedConversionCastOp> {
public:
  using PointerCanonicalizationPattern::PointerCanonicalizationPattern;

  LogicalResult
  matchAndRewrite_(UnrealizedConversionCastOp castOp, OneToNOpAdaptor adaptor,
                   ConversionPatternRewriter &rewriter) const override {
    if (castOp.use_empty()) {
      castOp->getParentOfType<tt::FuncOp>().emitRemark(
          "expected at least 1 use of unrealized_cast");
      return success();
    }
    // Exhaustive checking we're converting ONLY unrealized_casts inserted (by
    // the 1:N conversion) in InitFuncPtrArgs.
    ArrayRef<ValueRange> remappedOperands = adaptor.getOperands();
    if (remappedOperands.size() != 2 || remappedOperands[0].size() != 1 ||
        remappedOperands[1].size() != 1)
      return rewriter.notifyMatchFailure(
          castOp, "expected CastOp to have already been remapped");
    Value fatPtrBase = remappedOperands[0][0];
    if (!llvm::isa<BlockArgument>(fatPtrBase) ||
        !llvm::isa<tt::FuncOp>(fatPtrBase.getParentBlock()->getParentOp()) ||
        !llvm::isa<tt::PointerType>(fatPtrBase.getType()))
      return rewriter.notifyMatchFailure(
          castOp,
          "expected CastOp first operand to be tt.ptr block arg of tt.func");
    Value fatPtrOffset = remappedOperands[1][0];
    if (llvm::isa<BlockArgument>(fatPtrOffset) ||
        !llvm::isa<arith::ConstantOp>(fatPtrOffset.getDefiningOp()))
      return rewriter.notifyMatchFailure(
          castOp, "expected CastOp second operand to be arith.constant");
    OpFoldResult maybeScalar = getAsOpFoldResult(fatPtrOffset);
    auto maybeAttr = llvm::dyn_cast<mlir::Attribute>(maybeScalar);

    if (auto integerAttr =
            llvm::dyn_cast_or_null<mlir::IntegerAttr>(maybeAttr)) {
      if (integerAttr.getValue() == 0) {
        rewriter.replaceOpWithMultiple(castOp, {{fatPtrBase, fatPtrOffset}});
        return success();
      }
    }
    return rewriter.notifyMatchFailure(
        castOp,
        "expected CastOp second operand to be arith.constant with value 0");
  }
};

class ConvertUnimplementedOpUnrealizedCasts
    : public PointerCanonicalizationPattern<UnrealizedConversionCastOp> {
public:
  using PointerCanonicalizationPattern::PointerCanonicalizationPattern;

  LogicalResult
  matchAndRewrite_(UnrealizedConversionCastOp castOp, OneToNOpAdaptor adaptor,
                   ConversionPatternRewriter &rewriter) const override {
    if (castOp.use_empty()) {
      castOp.erase();
      return success();
    }
    ArrayRef<ValueRange> remappedOperands = adaptor.getOperands();
    if (remappedOperands.size() != 2)
      return rewriter.notifyMatchFailure(
          castOp, "expected CastOp to have already been remapped");
    Value fatPtrBase = remappedOperands[0][0];
    Value fatPtrOffset = remappedOperands[1][0];
    if (!llvm::isa<tt::PointerType>(fatPtrBase.getType()))
      return rewriter.notifyMatchFailure(castOp,
                                         "non tt.ptr base unimplemented");

    rewriter.setInsertionPointAfter(castOp);

    // shortcut if offset == 0, no need for addptr
    OpFoldResult maybeScalar = getAsOpFoldResult(fatPtrOffset);
    auto maybeAttr = llvm::dyn_cast<mlir::Attribute>(maybeScalar);
    if (auto integerAttr =
            llvm::dyn_cast_or_null<mlir::IntegerAttr>(maybeAttr)) {
      if (integerAttr.getValue() == 0) {
        rewriter.replaceAllUsesWith(castOp.getResult(0), fatPtrBase);
        rewriter.eraseOp(castOp);
        return success();
      }
    }

    const FatPointers::FatPtrAttrs &fatPtrAttrs =
        fatPtrs.at({fatPtrBase, fatPtrOffset});
    auto newPtr = createTensorPointer(rewriter, fatPtrBase, fatPtrOffset,
                                      castOp.getLoc(), fatPtrAttrs);
    rewriter.replaceAllUsesWith(newPtr, fatPtrBase);
    rewriter.eraseOp(castOp);
    return success();
  }
};

} // anonymous namespace

/// The pass structure/action is roughly:
///
/// 1. Perform an approximate sparse dataflow analysis to find all transitive
/// uses for `tt.func` args that are `tt.ptr`s; legalize only these ops;
/// 2. Rewrite all operations' `use`s and `result`s to be `(%baseptr,
/// %offsetptr)` using `ConversionPattern`s that takes the new
/// `OneToNOpAdaptor`, which automatically forwards both `%baseptr` and
/// `%offsetptr` through `adaptor.getOperands()`[^3];
/// 3. Clean up remaining `unrealized_casts` (currently only handling one
/// category of such remaining casts but can be extended to handle all; see
/// bullet 1 in TODOs).
struct TritonAMDGPUCanonicalizePointersPass
    : impl::TritonAMDGPUCanonicalizePointersBase<
          TritonAMDGPUCanonicalizePointersPass> {
  using Base::Base;

  void runOnOperation() override;
};

/// Forward slice == transitive use
/// This is a port/adaptation of upstream's getForwardSliceImpl
/// that operates on values instead of ops so that we can track tt.ptr through
/// the operands/args of region ops like scf.for/scf.while.
/// It also handles scf.if in a special way because scf.if does not have
/// operands.
///
/// TODO(max): this is still just a heuristic approximation to a "dataflow
/// analysis" that "understands" the relationship between each operands and
/// results for each op (i.e., whether fat ptrs are actually propagated).
static void
getForwardSliceImpl(OpOperand *use, Operation *op,
                    SetVector<Operation *> *forwardSlice,
                    llvm::SmallPtrSetImpl<OpOperand *> &visitedUses) {
  assert(use && op && "expected both use and op to be valid pointers");
  assert(use->getOwner() == op && "expected use's owner to be op");

  if (!llvm::isa<tt::PointerType>(getElementTypeOrSelf(use->get().getType())))
    return;

  // Merged pointer paths can reach the same use exponentially many times.
  // Track uses rather than operations: different operands of a loop or branch
  // lead to different block arguments whose uses must all be visited.
  if (!visitedUses.insert(use).second)
    return;

  // verbose because you can't construct <OpOperand*> from <OpOperand&>
  SmallVector<OpOperand *> nextUses;
  auto addUses = [&nextUses](const Value::use_range &uses) {
    for (auto &use : uses)
      nextUses.emplace_back(&use);
  };

  // all of this is necessary because both the LoopLikeInterface and
  // BranchOpInterface are bad...
  auto addBlockArgUses = [&use, &addUses](
                             const Block::BlockArgListType &blockArgs,
                             unsigned argOffset = 0, unsigned useOffset = 0) {
    for (auto arg : blockArgs) {
      if (arg.getArgNumber() - argOffset == use->getOperandNumber() - useOffset)
        addUses(arg.getUses());
    }
  };

  if (auto whileLoop = llvm::dyn_cast<scf::WhileOp>(op)) {
    addBlockArgUses(whileLoop.getBeforeArguments());
    addBlockArgUses(whileLoop.getAfterArguments());
  } else if (auto forLoop = llvm::dyn_cast<scf::ForOp>(op)) {
    addBlockArgUses(forLoop.getRegionIterArgs(), forLoop.getNumInductionVars(),
                    forLoop.getNumControlOperands());
  } else if (auto branchOp = llvm::dyn_cast<cf::BranchOp>(op)) {
    addBlockArgUses(branchOp.getDest()->getArguments());
  } else if (auto condBranchOp = llvm::dyn_cast<cf::CondBranchOp>(op)) {
    // the 0th operand of cf.cond_br is the condition
    addBlockArgUses(condBranchOp.getTrueDest()->getArguments(), /*argOffset*/ 0,
                    /*useOffset*/ 1);
    addBlockArgUses(condBranchOp.getFalseDest()->getArguments(),
                    /*argOffset*/ 0, /*useOffset*/ 1);
  } else if (auto yield = llvm::dyn_cast<scf::YieldOp>(op)) {
    forwardSlice->insert(yield);
    if (auto ifOp = llvm::dyn_cast<scf::IfOp>(yield->getParentOp()))
      op = ifOp;
  }

  for (auto result : op->getResults())
    addUses(result.getUses());

  for (OpOperand *nextUse : nextUses) {
    auto owner = nextUse->getOwner();
    getForwardSliceImpl(nextUse, owner, forwardSlice, visitedUses);
  }

  forwardSlice->insert(op);
}

void TritonAMDGPUCanonicalizePointersPass::runOnOperation() {
  LLVM_DEBUG({
    llvm::dbgs() << "before tritonamdgpu-canonicalize-pointers\n";
    getOperation()->getParentOfType<ModuleOp>()->dump();
    llvm::dbgs() << "\n";
  });

  auto func = getOperation();
  auto walkResult = func->walk<WalkOrder::PreOrder>([](ub::PoisonOp op) {
    op.emitRemark("skipping canonicalize-pointers due to ub.poison");
    return WalkResult::interrupt();
  });
  if (walkResult.wasInterrupted())
    return;

  FatPointers fatPrs;
  PatternRewriter rewriter(&getContext());
  // Convert tt.func; %1 = unrealize_cast(%arg0: tt.ptr, c0: i32) -> tt.ptr
  InitFuncPtrArgs pat(&getContext(), fatPrs, enableLargeTensorPtrCanon);
  if (failed(pat.matchAndRewrite(func, rewriter)))
    return signalPassFailure();

  llvm::SetVector<Operation *> opsToRewrite;
  llvm::SmallPtrSet<OpOperand *, 32> visitedUses;
  for (auto [idx, arg] : llvm::enumerate(func.getArguments())) {
    if (!llvm::isa<tt::PointerType>(arg.getType()))
      continue;

    int64_t bitness = 64;
    if (auto pointerRangeAttr =
            func.getArgAttrOfType<IntegerAttr>(idx, "tt.pointer_range"))
      bitness = pointerRangeAttr.getInt();

    if (!enableLargeTensorPtrCanon && (bitness == 64)) {
      LDBG("ignore " << idx << "-th argument of large-tensor ptr: " << arg);
      continue;
    }

    // NB: reusing the same SetVector invalidates the topo order implied by
    // getForwardSlice
    for (auto &use : arg.getUses())
      getForwardSliceImpl(&use, use.getOwner(), &opsToRewrite, visitedUses);
  }

  ConversionConfig config;
  config.buildMaterializations = false;
  config.allowPatternRollback = false;
  ConversionTarget target(getContext());
  auto isLegal = [&opsToRewrite](Operation *op) {
    if (auto ifOp = llvm::dyn_cast<scf::IfOp>(op)) {
      // This is the only hack in the entire pass; on first traversal,
      // `scf.if` will be walked over, but we do not want to rewrite it yet
      // because the `yields` in the then/else regions haven't been rewritten
      // yet (and those `yields` tell us the final result types of the
      // `scf.if`). Therefore, we check for these attributes and if they're
      // absent then the `scf.if` is legal. Once both `yields` have been
      // rewritten (the corresponding attributes have been added), we report the
      // `scf.if` as illegal, and it will be rewritten (the pattern will fire).
      return !(ifOp->hasAttr(kSCFThenRewrittenAttr) &&
               ifOp->hasAttr(kSCFElseRewrittenAttr));
    }
    return !opsToRewrite.contains(op);
  };

  target.addDynamicallyLegalDialect<tt::TritonDialect>(isLegal);
  target.addDynamicallyLegalDialect<triton::gpu::TritonGPUDialect>(isLegal);
  target.addDynamicallyLegalDialect<scf::SCFDialect>(isLegal);
  target.addDynamicallyLegalDialect<cf::ControlFlowDialect>(isLegal);
  target.addDynamicallyLegalDialect<arith::ArithDialect>(isLegal);
  target.addDynamicallyLegalDialect<triton::amdgpu::TritonAMDGPUDialect>(
      isLegal);

  // Tracks blocks whose signature has been expanded; prevents double-conversion
  // when a block has multiple predecessors.
  llvm::SmallPtrSet<Block *, 8> convertedBlocks;

  // Rewrite the rest of the ops.
  // Note we *do not* declare unrealized_cast an illegal op here in order that
  // the whole conversion passes, even if there are tt ops that we do not
  // currently support (their operands will be handled by
  // ConvertUnimplementedOpUnrealizedCasts below). Note we *do* add
  // ConvertFuncOpArgsUnrealizedCasts because that is necessary for
  // "initializing" the chain of fat pointers starting from tt.func tt.ptr args.
  RewritePatternSet patterns(&getContext());
  patterns.add<
      ConvertFuncOpArgsUnrealizedCasts, ConvertAnnotateOp, ConvertBroadcastOp,
      ConvertSplatOp, ConvertConvertLayoutOp, ConvertAddPtrOp,
      ConvertExtractSliceOp, MaterializeFatPointer<tt::AtomicLoadOp>,
      MaterializeFatPointer<tt::AtomicCASOp>,
      MaterializeFatPointer<tt::AtomicPollOp>,
      MaterializeFatPointer<tt::AtomicRMWOp>,
      MaterializeFatPointer<tt::amdgpu::GlobalReduceOp>,
      MaterializeFatPointer<tt::AtomicStoreOp>,
      MaterializeFatPointer<tt::BitcastOp>, MaterializeFatPointer<tt::LoadOp>,
      MaterializeFatPointer<triton::gpu::AsyncCopyGlobalToLocalOp>,
      MaterializeFatPointer<tt::PtrToIntOp>, MaterializeFatPointer<tt::StoreOp>,
      MaterializeFatPointer<tt::MakeTensorDescOp>,
      MaterializeFatPointerVariadic<tt::CallOp>,
      MaterializeFatPointerVariadic<tt::ExternElementwiseOp>,
      MaterializeFatPointerVariadic<tt::ElementwiseInlineAsmOp>,
      MaterializeFatPointerVariadic<tt::PrintOp>, ConvertSCFForOp,
      ConvertExpandDims, ConvertReshape, ConvertSCFYieldOp, ConvertSCFIfOp,
      ConvertSCFConditionOp, ConvertSCFWhileOp, ConvertCFCondBranch,
      ConvertCFBranch, ConvertArithSelectOp, ConvertReturnOp>(
      patterns.getContext(), opsToRewrite, fatPrs, convertedBlocks);
  if (failed(applyPartialConversion(func, target, std::move(patterns), config)))
    return signalPassFailure();

  // Rewrite any lingering unrealized_casts that *should* only be the result of
  // unsupported ops.
  target.addIllegalOp<UnrealizedConversionCastOp>();
  patterns.clear();
  patterns.add<ConvertUnimplementedOpUnrealizedCasts>(
      patterns.getContext(), opsToRewrite, fatPrs, convertedBlocks);
  if (failed(applyPartialConversion(func, target, std::move(patterns), config)))
    return signalPassFailure();

  func->walk<WalkOrder::PreOrder>([](Operation *op) {
    for (auto attr : op->getDiscardableAttrs()) {
      if (attr.getName().strref().starts_with(kPtrCanonPrefix))
        op->removeDiscardableAttr(attr.getName());
    }
  });

  LDBG("Remove some dead ops:");
  func->walk<WalkOrder::PostOrder, ReverseIterator>([](Operation *op) {
    if (!op->use_empty())
      return;
    if (isOpTriviallyDead(op)) {
      LDBG("Remove op:" << *op);
      op->erase();
    }
  });
  LDBG("Done");
}

} // namespace mlir
