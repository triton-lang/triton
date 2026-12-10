#include "GSanBufferAccess.h"
#include "TritonAMDGPUTransforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"
#include "llvm/ADT/TypeSwitch.h"

namespace mlir {

#define GEN_PASS_DEF_TRITONAMDGPUGSANINSTRUMENT
#include "TritonAMDGPUTransforms/Passes.h.inc"

namespace tt = mlir::triton;
namespace tti = mlir::triton::instrument;
namespace ttg = mlir::triton::gpu;
namespace amdgpu = mlir::triton::amdgpu;

namespace {

//===----------------------------------------------------------------------===//
// Rejection of operations GSan cannot check
//===----------------------------------------------------------------------===//

// Global-memory operations that GSan instruments (here, or in the shared
// GSan pass), plus operations whose global-memory effects are not user data
// accesses (debug output, GSan's own runtime calls). amdg.make_buffer_desc is
// pure, so it is never rejected.
bool isHandledByGSan(Operation *op) {
  if (isa<tt::LoadOp, tt::StoreOp, tt::AtomicRMWOp, tt::AtomicCASOp,
          tt::AtomicLoadOp, tt::AtomicStoreOp, tt::AtomicPollOp, tt::PrintOp,
          tt::AssertOp, ttg::AsyncCopyGlobalToLocalOp,
          amdgpu::AsyncCopyLocalToGlobalOp>(op))
    return true;
  if (isa<amdgpu::BufferLoadOp, amdgpu::BufferStoreOp,
          amdgpu::BufferAtomicRMWOp, amdgpu::BufferAtomicCASOp,
          amdgpu::BufferAtomicLoadOp, amdgpu::BufferAtomicStoreOp>(op))
    return true;
  return isa<tt::instrument::TritonInstrumentDialect>(op->getDialect());
}

// Returns the kinds of memory an op reads or writes: global memory (data GSan
// must check) and/or an unspecified resource (e.g. non-pure inline assembly).
struct MemoryAccess {
  bool global = false;
  bool unknown = false;
};

MemoryAccess getMemoryAccess(Operation *op) {
  MemoryAccess access;
  // These access global memory but declare no memory effects.
  if (isa<amdgpu::MaskedLoadOp, amdgpu::MaskedStoreOp>(op)) {
    access.global = true;
    return access;
  }
  auto iface = dyn_cast<MemoryEffectOpInterface>(op);
  if (!iface)
    return access;
  SmallVector<MemoryEffects::EffectInstance> effects;
  iface.getEffects(effects);
  for (const MemoryEffects::EffectInstance &e : effects) {
    if (!isa<MemoryEffects::Read, MemoryEffects::Write>(e.getEffect()))
      continue;
    if (e.getResource() == tt::GlobalMemory::get())
      access.global = true;
    else if (e.getResource() == SideEffects::DefaultResource::get())
      access.unknown = true;
  }
  return access;
}

// Warp specialization, explicit warp pipelining, and local (named, completion,
// conditional, and cluster) barriers, which GSan does not support yet. The
// barriers touch shared memory only, so the global-memory check misses them.
bool usesLocalSynchronization(Operation *op) {
  if (isa<ttg::WarpSpecializeOp, amdgpu::InitBarrierOp, amdgpu::WaitBarrierOp,
          amdgpu::ArriveBarrierOp, amdgpu::AsyncCopyMbarrierArriveOp,
          amdgpu::CondBarrierOp, amdgpu::ClusterBarrierArriveOp,
          amdgpu::ClusterBarrierWaitOp>(op))
    return true;
  return op->hasAttr("triton.warp_pipeline.stage") ||
         op->hasAttr("triton.warp_pipeline.pipelined_for");
}

// Reports an error for each operation GSan cannot check, and a warning for
// each operation whose memory accesses GSan cannot see.
LogicalResult rejectUnsupported(ModuleOp mod) {
  bool failed = false;
  mod.walk([&](Operation *op) {
    if (usesLocalSynchronization(op)) {
      op->emitError("GSan on AMD does not support warp specialization, warp "
                    "pipelining, or local barriers yet");
      failed = true;
      return;
    }
    if (isHandledByGSan(op))
      return;
    MemoryAccess access = getMemoryAccess(op);
    if (access.global) {
      op->emitError("GSan on AMD cannot check global-memory operation '")
          << op->getName()
          << "'; it would escape race detection (GSan instruments only "
             "supported loads, stores, atomics, and direct async copies on "
             "AMD)";
      failed = true;
    } else if (access.unknown) {
      op->emitWarning("GSan cannot see memory accesses of '")
          << op->getName() << "'; any global-memory access it makes is "
          << "not race-checked";
    }
  });
  return failure(failed);
}

//===----------------------------------------------------------------------===//
// Buffer loads, stores, and direct async copies
//===----------------------------------------------------------------------===//

FailureOr<amdgpu::GSanBufferBase> getBufferBase(Operation *op, Value base) {
  auto bufferBase = amdgpu::findGSanBufferBase(base);
  if (::mlir::failed(bufferBase))
    op->emitError("GSan cannot find the amdg.make_buffer_desc of the buffer "
                  "descriptor; it must be built in the same function (not "
                  "passed as an argument, loop-carried, or selected), so that "
                  "GSan knows its base and bound");
  return bufferBase;
}

Type getElementType(Value tensor) {
  return cast<RankedTensorType>(tensor.getType()).getElementType();
}

FailureOr<Type> checkElementType(Operation *op, Type elemTy) {
  if (!elemTy.isIntOrFloat() && !isa<tt::PackedFloat4E2M1Type>(elemTy))
    return op->emitError("GSan cannot check a buffer op on elements of type ")
           << elemTy;
  return elemTy;
}

// Checks the global accesses of a buffer load or store before it.
LogicalResult instrumentBufferAccess(Operation *op, Value base, Value offsets,
                                     Value soffset, Value mask, Type elemTy,
                                     bool isStore,
                                     tt::ModuleAxisInfoAnalysis &axisInfo) {
  auto bufferBase = getBufferBase(op, base);
  if (failed(bufferBase))
    return failure();
  if (failed(checkElementType(op, elemTy)))
    return failure();
  int64_t elemBytes = amdgpu::getGSanBufferElemBytes(elemTy);

  OpBuilder b(op);
  amdgpu::GSanBufferMergeHints hints = amdgpu::computeGSanBufferMergeHints(
      axisInfo, *bufferBase, offsets, soffset, mask, elemBytes);
  for (amdgpu::GSanBufferCheck check : amdgpu::buildGSanBufferChecks(
           b, op->getLoc(), *bufferBase, offsets, soffset, mask, elemTy, hints))
    tti::ExperimentalGSanTensorAccessOp::create(b, op->getLoc(), check.ptr,
                                                check.mask, isStore);
  return success();
}

//===----------------------------------------------------------------------===//
// Buffer atomics
//===----------------------------------------------------------------------===//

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
// Atomic replacements must access the entire element or none of it. gfx1250
// drops the whole element, so use its full bound.
BufferAccess buildAtomicAccess(OpBuilder &b, Location loc,
                               amdgpu::GSanBufferBase base, Value offsets,
                               Value soffset, Value userMask, Type elemTy) {
  int64_t elemBytes = amdgpu::getGSanBufferElemBytes(elemTy);
  Value bytes =
      amdgpu::buildGSanBufferOffsets(b, loc, offsets, soffset, elemBytes).bytes;
  auto i64TensorTy = cast<RankedTensorType>(bytes.getType());

  Value bound =
      amdgpu::buildGSanBufferBound(b, loc, i64TensorTy, base.numRecords);
  Value mask = amdgpu::buildInBoundsMask(
      b, loc, bytes, amdgpu::buildGSanI64Splat(b, loc, i64TensorTy, elemBytes),
      bound, userMask);

  Value ptrs = amdgpu::buildGSanBufferPointers(b, loc, base.ptr, bytes, elemTy);
  return {ptrs, mask};
}

// Builds the access of the atomic `op`, or fails with an error.
FailureOr<BufferAccess> getAtomicAccess(OpBuilder &b, Operation *op, Value base,
                                        Value offsets, Value soffset,
                                        Value mask, Value data) {
  auto bufferBase = getBufferBase(op, base);
  if (failed(bufferBase))
    return failure();
  auto elemTy = checkElementType(op, getElementType(data));
  if (failed(elemTy))
    return failure();
  return buildAtomicAccess(b, op->getLoc(), *bufferBase, offsets, soffset, mask,
                           *elemTy);
}

// Replaces the buffer atomic `op` with a GSan atomic, which performs the user
// atomic itself (as a global atomic).
LogicalResult instrumentAtomic(Operation *op) {
  OpBuilder b(op);
  Location loc = op->getLoc();
  // Inherent attributes such as the operand segment sizes belong to the buffer
  // op and are not copied. A dropped (masked-off or out-of-bounds) element of
  // a buffer atomic reads zero on the hardware, while a GSan atomic leaves it
  // undefined, so results are selected to keep that behavior.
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
        getAtomicAccess(b, op, rmw.getPtr(), rmw.getOffsets(), rmw.getSoffset(),
                        rmw.getMask(), rmw.getValue());
    if (failed(access))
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
    auto access =
        getAtomicAccess(b, op, cas.getPtr(), cas.getOffsets(), cas.getSoffset(),
                        /*mask=*/Value(), cas.getVal());
    if (failed(access))
      return failure();
    replaceWithResult(tti::ExperimentalGSanAtomicCASOp::create(
                          b, loc, cas.getType(), access->ptr, cas.getCmp(),
                          cas.getVal(), access->mask, cas.getSem(),
                          cas.getScope()),
                      access->mask);
    return success();
  }
  if (auto atomicLoad = dyn_cast<amdgpu::BufferAtomicLoadOp>(op)) {
    auto access = getAtomicAccess(
        b, op, atomicLoad.getPtr(), atomicLoad.getOffsets(),
        atomicLoad.getSoffset(), atomicLoad.getMask(), atomicLoad.getResult());
    if (failed(access))
      return failure();
    // Buffer atomic loads read zero in dropped lanes.
    replaceWithResult(tti::ExperimentalGSanAtomicLoadOp::create(
                          b, loc, atomicLoad.getType(), access->ptr,
                          access->mask, atomicLoad.getSem(),
                          atomicLoad.getScope()),
                      access->mask);
    return success();
  }
  auto atomicStore = cast<amdgpu::BufferAtomicStoreOp>(op);
  auto access = getAtomicAccess(
      b, op, atomicStore.getPtr(), atomicStore.getOffsets(),
      atomicStore.getSoffset(), atomicStore.getMask(), atomicStore.getValue());
  if (failed(access))
    return failure();
  replaceWithResult(tti::ExperimentalGSanAtomicStoreOp::create(
                        b, loc, access->ptr, atomicStore.getValue(),
                        access->mask, atomicStore.getSem(),
                        atomicStore.getScope()),
                    access->mask);
  return success();
}

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

struct TritonAMDGPUGSanInstrumentPass
    : impl::TritonAMDGPUGSanInstrumentBase<TritonAMDGPUGSanInstrumentPass> {
  void runOnOperation() override {
    ModuleOp mod = getOperation();
    // Instrumentation would only add errors about operations that are
    // rejected anyway.
    if (failed(rejectUnsupported(mod)))
      return signalPassFailure();

    SmallVector<Operation *> accesses, atomics;
    mod.walk([&](Operation *op) {
      if (isa<amdgpu::BufferLoadOp, amdgpu::BufferStoreOp,
              amdgpu::AsyncCopyLocalToGlobalOp>(op))
        accesses.push_back(op);
      else if (isa<amdgpu::BufferAtomicRMWOp, amdgpu::BufferAtomicCASOp,
                   amdgpu::BufferAtomicLoadOp, amdgpu::BufferAtomicStoreOp>(op))
        atomics.push_back(op);
    });
    if (accesses.empty() && atomics.empty())
      return;

    // Loads, stores, and copies keep their operands, so the analysis of the
    // unmodified module serves all of them. Atomics, which are replaced, are
    // instrumented last and need no analysis.
    tt::ModuleAxisInfoAnalysis axisInfo(mod);
    bool failed = false;
    for (Operation *op : accesses) {
      LogicalResult result =
          TypeSwitch<Operation *, LogicalResult>(op)
              .Case([&](amdgpu::BufferLoadOp load) {
                return instrumentBufferAccess(
                    op, load.getPtr(), load.getOffsets(), load.getSoffset(),
                    load.getMask(), getElementType(load.getResult()),
                    /*isStore=*/false, axisInfo);
              })
              .Case([&](amdgpu::BufferStoreOp store) {
                return instrumentBufferAccess(
                    op, store.getPtr(), store.getOffsets(), store.getSoffset(),
                    store.getMask(), getElementType(store.getValue()),
                    /*isStore=*/true, axisInfo);
              })
              .Default([&](Operation *op) {
                auto copy = cast<amdgpu::AsyncCopyLocalToGlobalOp>(op);
                OpBuilder b(copy);
                tti::ExperimentalGSanTensorAccessOp::create(
                    b, copy.getLoc(), copy.getDst(), copy.getMask(),
                    /*isStore=*/true);
                return success();
              });
      if (::mlir::failed(result))
        failed = true;
    }
    for (Operation *op : atomics) {
      if (::mlir::failed(instrumentAtomic(op)))
        failed = true;
    }
    if (failed)
      signalPassFailure();
  }
};

} // namespace

} // namespace mlir
