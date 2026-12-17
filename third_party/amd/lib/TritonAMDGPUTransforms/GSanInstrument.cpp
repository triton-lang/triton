#include "TritonAMDGPUTransforms/Passes.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"

namespace mlir {

#define GEN_PASS_DEF_TRITONAMDGPUGSANINSTRUMENT
#include "TritonAMDGPUTransforms/Passes.h.inc"

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace amdgpu = mlir::triton::amdgpu;

namespace {

//===----------------------------------------------------------------------===//
// Rejection of operations GSan cannot check
//===----------------------------------------------------------------------===//

// Global-memory operations that GSan instruments (in the shared GSan pass),
// plus operations whose global-memory effects are not user data accesses
// (debug output, GSan's own runtime calls).
bool isHandledByGSan(Operation *op) {
  if (isa<tt::LoadOp, tt::StoreOp, tt::AtomicRMWOp, tt::AtomicCASOp,
          tt::AtomicLoadOp, tt::AtomicStoreOp, tt::AtomicPollOp, tt::PrintOp,
          tt::AssertOp>(op))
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
             "loads, stores, and atomics on AMD)";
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
// Pass
//===----------------------------------------------------------------------===//

struct TritonAMDGPUGSanInstrumentPass
    : impl::TritonAMDGPUGSanInstrumentBase<TritonAMDGPUGSanInstrumentPass> {
  void runOnOperation() override {
    if (failed(rejectUnsupported(getOperation())))
      return signalPassFailure();
  }
};

} // namespace

} // namespace mlir
