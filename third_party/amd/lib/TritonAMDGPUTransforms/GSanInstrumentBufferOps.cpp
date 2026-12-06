#include "GSanBufferAccess.h"
#include "TritonAMDGPUTransforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"

namespace mlir {

#define GEN_PASS_DEF_TRITONAMDGPUGSANINSTRUMENTBUFFEROPS
#include "TritonAMDGPUTransforms/Passes.h.inc"

namespace tt = mlir::triton;
namespace tti = mlir::triton::instrument;
namespace amdgpu = mlir::triton::amdgpu;

namespace {

// The base and bound of a buffer op, or an error.
FailureOr<amdgpu::GSanBufferBase> getBufferBase(Operation *op, Value base) {
  auto bufferBase = amdgpu::findGSanBufferBase(base);
  if (::mlir::failed(bufferBase))
    op->emitError("GSan cannot find the amdg.make_buffer_desc of the buffer "
                  "descriptor; it must be built in the same function (not "
                  "passed as an argument, loop-carried, or selected), so that "
                  "GSan knows its base and bound");
  return bufferBase;
}

// The tensor of global addresses a buffer atomic accesses, and the mask of the
// elements it actually accesses.
struct BufferAccess {
  Value ptr;
  Value mask;
};

// See GSanBufferAccess.h for the footprint of buffer ops. A masked-off element
// gets an out-of-bounds offset in the lowering, and an out-of-bounds one is
// dropped by the hardware, so neither accesses memory. The stride, cache
// policy, and (non-atomic) scope of a buffer op affect neither which bytes are
// accessed nor synchronization.
// Atomic replacements must access the entire element or none of it, so active
// partially in-bounds elements are rejected on gfx950 before issuing a
// global atomic. gfx1250 drops the whole element, so use its full bound.
BufferAccess buildAtomicAccess(OpBuilder &b, Location loc,
                               amdgpu::GSanBufferBase base, Value offsets,
                               Value soffset, Value userMask, Type elemTy,
                               bool fullAtomicBounds) {
  auto offsetsTy = cast<RankedTensorType>(offsets.getType());
  int64_t elemBytes = amdgpu::getGSanBufferElemBytes(elemTy);
  Value bytes =
      amdgpu::buildGSanBufferOffsets(b, loc, offsets, soffset, elemBytes).bytes;
  auto i64TensorTy = cast<RankedTensorType>(bytes.getType());

  auto i64Splat = [&](int64_t value) -> Value {
    return arith::ConstantOp::create(
        b, loc,
        DenseElementsAttr::get(i64TensorTy, b.getI64IntegerAttr(value)));
  };
  int64_t boundBytes =
      fullAtomicBounds ? elemBytes : std::min<int64_t>(elemBytes, 4);
  Value end = arith::AddIOp::create(b, loc, bytes, i64Splat(boundBytes));
  Value bound =
      amdgpu::buildGSanBufferBound(b, loc, i64TensorTy, base.numRecords);
  Value mask =
      arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ule, end, bound);
  if (userMask)
    mask = arith::AndIOp::create(b, loc, userMask, mask);

  if (elemBytes > 4 && !fullAtomicBounds) {
    // The original buffer access checks each dword separately. A global
    // atomic cannot preserve a partial access, including with a dynamic bound.
    // Check the user mask too: masked partial elements remain supported.
    Value fullEnd = arith::AddIOp::create(b, loc, bytes, i64Splat(elemBytes));
    Value fullMask = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ule,
                                           fullEnd, bound);
    Value trueTensor = arith::ConstantOp::create(
        b, loc,
        DenseElementsAttr::get(offsetsTy.clone(b.getI1Type()),
                               b.getBoolAttr(true)));
    Value inactive = arith::XOrIOp::create(b, loc, mask, trueTensor);
    Value safe = arith::OrIOp::create(b, loc, inactive, fullMask);
    tt::AssertOp::create(
        b, loc, safe,
        "GSan on AMD does not support partially in-bounds buffer atomics");
    mask = fullMask;
    if (userMask)
      mask = arith::AndIOp::create(b, loc, userMask, mask);
  }

  Value ptrs = amdgpu::buildGSanBufferPointers(b, loc, base.ptr, bytes, elemTy);
  return {ptrs, mask};
}

Type getElementType(Value tensor) {
  return cast<RankedTensorType>(tensor.getType()).getElementType();
}

bool isSupportedElementType(Type elemTy) {
  return elemTy.isIntOrFloat() || isa<tt::PackedFloat4E2M1Type>(elemTy);
}

struct TritonAMDGPUGSanInstrumentBufferOpsPass
    : impl::TritonAMDGPUGSanInstrumentBufferOpsBase<
          TritonAMDGPUGSanInstrumentBufferOpsPass> {
  void runOnOperation() override {
    ModuleOp mod = getOperation();
    SmallVector<Operation *> bufferOps;
    mod.walk([&](Operation *op) {
      if (isa<amdgpu::BufferLoadOp, amdgpu::BufferStoreOp,
              amdgpu::BufferAtomicRMWOp, amdgpu::BufferAtomicCASOp,
              amdgpu::BufferAtomicLoadOp, amdgpu::BufferAtomicStoreOp>(op))
        bufferOps.push_back(op);
    });
    if (bufferOps.empty())
      return;

    // Hints for the checks of loads and stores, computed before rewriting.
    tt::ModuleAxisInfoAnalysis axisInfo(mod);
    DenseMap<Operation *, amdgpu::GSanBufferMergeHints> hints;
    bool failed = false;
    for (Operation *op : bufferOps) {
      Value base, offsets, soffset, mask, data;
      if (auto load = dyn_cast<amdgpu::BufferLoadOp>(op)) {
        std::tie(base, offsets, soffset, mask, data) =
            std::tuple{load.getPtr(), load.getOffsets(), load.getSoffset(),
                       load.getMask(), load.getResult()};
      } else if (auto store = dyn_cast<amdgpu::BufferStoreOp>(op)) {
        std::tie(base, offsets, soffset, mask, data) =
            std::tuple{store.getPtr(), store.getOffsets(), store.getSoffset(),
                       store.getMask(), store.getValue()};
      } else {
        continue;
      }
      auto bufferBase = getBufferBase(op, base);
      if (::mlir::failed(bufferBase)) {
        failed = true;
        continue;
      }
      Type elemTy = getElementType(data);
      if (!isSupportedElementType(elemTy))
        continue;
      hints[op] = amdgpu::computeGSanBufferMergeHints(
          axisInfo, *bufferBase, offsets, soffset, mask,
          amdgpu::getGSanBufferElemBytes(elemTy));
    }
    if (failed)
      return signalPassFailure();

    for (Operation *op : bufferOps) {
      if (::mlir::failed(instrument(op, hints)))
        failed = true;
    }
    if (failed)
      signalPassFailure();
  }

  // The element type of `data`, or fails with an error.
  FailureOr<Type> getCheckedElementType(Operation *op, Value data) {
    Type elemTy = getElementType(data);
    if (!isSupportedElementType(elemTy)) {
      op->emitError("GSan cannot check a buffer op on elements of type ")
          << elemTy;
      return failure();
    }
    return elemTy;
  }

  // Checks the global accesses of a buffer load or store before it.
  LogicalResult instrumentLoadStore(
      OpBuilder &b, Operation *op, Value base, Value offsets, Value soffset,
      Value mask, Value data, bool isStore,
      const DenseMap<Operation *, amdgpu::GSanBufferMergeHints> &hints) {
    auto bufferBase = getBufferBase(op, base);
    if (::mlir::failed(bufferBase))
      return failure();
    auto elemTy = getCheckedElementType(op, data);
    if (::mlir::failed(elemTy))
      return failure();
    for (amdgpu::GSanBufferCheck check :
         amdgpu::buildGSanBufferChecks(b, op->getLoc(), *bufferBase, offsets,
                                       soffset, mask, *elemTy, hints.at(op)))
      tti::ExperimentalGSanTensorAccessOp::create(b, op->getLoc(), check.ptr,
                                                  check.mask, isStore);
    return success();
  }

  // Builds the access of the atomic `op`, or fails with an error.
  FailureOr<BufferAccess> getAtomicAccess(OpBuilder &b, Operation *op,
                                          Value base, Value offsets,
                                          Value soffset, Value mask,
                                          Value data) {
    auto bufferBase = getBufferBase(op, base);
    if (::mlir::failed(bufferBase))
      return failure();
    auto elemTy = getCheckedElementType(op, data);
    if (::mlir::failed(elemTy))
      return failure();
    auto target = op->getParentOfType<ModuleOp>()->getAttrOfType<StringAttr>(
        "ttg.target");
    bool fullAtomicBounds =
        target && target.getValue().starts_with("hip:gfx1250");
    return buildAtomicAccess(b, op->getLoc(), *bufferBase, offsets, soffset,
                             mask, *elemTy, fullAtomicBounds);
  }

  LogicalResult
  instrument(Operation *op,
             const DenseMap<Operation *, amdgpu::GSanBufferMergeHints> &hints) {
    OpBuilder b(op);
    Location loc = op->getLoc();
    if (auto load = dyn_cast<amdgpu::BufferLoadOp>(op))
      return instrumentLoadStore(b, op, load.getPtr(), load.getOffsets(),
                                 load.getSoffset(), load.getMask(),
                                 load.getResult(), /*isStore=*/false, hints);
    if (auto store = dyn_cast<amdgpu::BufferStoreOp>(op))
      return instrumentLoadStore(b, op, store.getPtr(), store.getOffsets(),
                                 store.getSoffset(), store.getMask(),
                                 store.getValue(), /*isStore=*/true, hints);
    // GSan atomics perform the user atomic themselves, so the buffer atomic
    // is replaced (it becomes a global atomic). Inherent attributes such as
    // the operand segment sizes belong to the buffer op and are not copied.
    // A dropped (masked-off or out-of-bounds) element of a buffer atomic
    // reads zero on the hardware, while a GSan atomic leaves it undefined, so
    // results are selected to keep that behavior.
    auto replaceWithResult = [&](Operation *newOp, Value mask) {
      newOp->setDiscardableAttrs(op->getDiscardableAttrDictionary());
      if (op->getNumResults() == 0) {
        op->erase();
        return;
      }
      Value result = newOp->getResult(0);
      Value zero = arith::ConstantOp::create(
          b, loc, cast<TypedAttr>(b.getZeroAttr(result.getType())));
      result = arith::SelectOp::create(b, loc, mask, result, zero);
      op->getResult(0).replaceAllUsesWith(result);
      op->erase();
    };
    if (auto rmw = dyn_cast<amdgpu::BufferAtomicRMWOp>(op)) {
      auto access =
          getAtomicAccess(b, op, rmw.getPtr(), rmw.getOffsets(),
                          /*soffset=*/Value(), rmw.getMask(), rmw.getValue());
      if (::mlir::failed(access))
        return failure();
      replaceWithResult(tti::ExperimentalGSanAtomicRMWOp::create(
                            b, loc, rmw.getType(), rmw.getAtomicRmwOp(),
                            access->ptr, rmw.getValue(), access->mask,
                            rmw.getSem(), rmw.getScope()),
                        access->mask);
      return success();
    }
    if (auto cas = dyn_cast<amdgpu::BufferAtomicCASOp>(op)) {
      // Buffer CAS has no user mask, but its out-of-bounds lanes still must
      // not access memory.
      auto access = getAtomicAccess(b, op, cas.getPtr(), cas.getOffsets(),
                                    /*soffset=*/Value(),
                                    /*mask=*/Value(), cas.getVal());
      if (::mlir::failed(access))
        return failure();
      replaceWithResult(tti::ExperimentalGSanAtomicCASOp::create(
                            b, loc, cas.getType(), access->ptr, cas.getCmp(),
                            cas.getVal(), access->mask, cas.getSem(),
                            cas.getScope()),
                        access->mask);
      return success();
    }
    if (auto atomicLoad = dyn_cast<amdgpu::BufferAtomicLoadOp>(op)) {
      auto access =
          getAtomicAccess(b, op, atomicLoad.getPtr(), atomicLoad.getOffsets(),
                          atomicLoad.getSoffset(), atomicLoad.getMask(),
                          atomicLoad.getResult());
      if (::mlir::failed(access))
        return failure();
      // Documented: masked-off and out-of-bounds elements read zero.
      replaceWithResult(tti::ExperimentalGSanAtomicLoadOp::create(
                            b, loc, atomicLoad.getType(), access->ptr,
                            access->mask, atomicLoad.getSem(),
                            atomicLoad.getScope()),
                        access->mask);
      return success();
    }
    auto atomicStore = cast<amdgpu::BufferAtomicStoreOp>(op);
    auto access =
        getAtomicAccess(b, op, atomicStore.getPtr(), atomicStore.getOffsets(),
                        atomicStore.getSoffset(), atomicStore.getMask(),
                        atomicStore.getValue());
    if (::mlir::failed(access))
      return failure();
    replaceWithResult(tti::ExperimentalGSanAtomicStoreOp::create(
                          b, loc, access->ptr, atomicStore.getValue(),
                          access->mask, atomicStore.getSem(),
                          atomicStore.getScope()),
                      access->mask);
    return success();
  }
};

} // namespace

} // namespace mlir
