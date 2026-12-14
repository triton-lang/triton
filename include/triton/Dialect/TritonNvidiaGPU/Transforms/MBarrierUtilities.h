#pragma once

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Dialect/TritonGPU/IR/Types.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace mlir::triton::nvidia_gpu {

// Synchronous stores and allocation initializers use the replica store layout.
bool isCrossCTALoadStore(::mlir::triton::gpu::MemDescType memDescTy,
                         ::mlir::RankedTensorType regTy, bool isStore = false);

bool isCrossCTAGatherScatter(::mlir::triton::gpu::MemDescType memDescTy,
                             ::mlir::RankedTensorType regTy, unsigned axis);

// Return false only for known CTA-local shared or tensor memory accesses.
// Unknown users can forward a descriptor. Completion mbarriers have their
// own routing.
bool mayHaveCrossCTAAccess(Operation *op);

/// Completion decrements the transaction count in bytes.
bool completesTransactions(Operation *op);

// Checks routing of explicit mbarrier operands; callers check barrier-layout
// broadcast separately. Requires the module's two-CTA mode to be resolved.
bool hasCrossCTAMBarrierUse(gpu::MBarrierOpInterface op);

bool requiresCrossCTAMBarrierInitSync(
    FunctionOpInterface funcOp, Value barrier, int numCTAs,
    llvm::function_ref<bool(Value)> aliasesBarrier);

} // namespace mlir::triton::nvidia_gpu
