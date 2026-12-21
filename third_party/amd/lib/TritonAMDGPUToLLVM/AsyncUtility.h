#ifndef TRITON_THIRD_PARTY_AMD_LIB_TRITONAMDGPUTOLLVM_ASYNCUTILITY_H_
#define TRITON_THIRD_PARTY_AMD_LIB_TRITONAMDGPUTOLLVM_ASYNCUTILITY_H_

#include "mlir/IR/BuiltinOps.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace mlir::triton::AMD {
class TargetInfo;
// Annotates LocalLoadOps with ttg.amdg.syncedViaAsyncWait=true if they are
// synced by an AsyncWait.
void annotateLocalLoadsSyncedViaAsyncWait(ModuleOp mod);

// Getter for the annotation applied by annotateLocalLoadsSyncedViaAsyncWait
bool isSyncedViaAsyncWait(Operation *localLoadOp);

// Async loads into LDS mask redundant threads either by branching around the
// load or by giving them an out-of-range LDS address, which the hardware drops.
bool globalLoadToLdsMasksViaLdsAddress(bool supportsDirectToLdsScatter,
                                       RankedTensorType ptrType, bool hasMask);
bool bufferLoadToLdsMasksViaLdsAddress(RankedTensorType ptrType, bool hasOther);

// Finds the largest supported vecSize smaller than maxVecSize. Returns 0 if
// there is none
unsigned
fitToValidDirectToLdsVecSize(unsigned maxVecSize, unsigned elemBitwidth,
                             const triton::AMD::TargetInfo &targetInfo);

} // namespace mlir::triton::AMD

#endif // TRITON_THIRD_PARTY_AMD_LIB_TRITONAMDGPUTOLLVM_ASYNCUTILITY_H_
