#ifndef TRITON_CONVERSION_TRITONGPU_TO_LLVM_WARPSPECIALIZEUTILITY_H
#define TRITON_CONVERSION_TRITONGPU_TO_LLVM_WARPSPECIALIZEUTILITY_H

#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "triton/Conversion/TritonGPUToLLVM/TargetInfoBase.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/SetVector.h"
#include <functional>
#include <optional>

namespace mlir {
namespace triton {

// Forward declaration
class TritonLLVMIRRewriter;

//===----------------------------------------------------------------------===//
// lowerWarpSpecializeBarriers
//===----------------------------------------------------------------------===//

class WarpSpecializeBarrierHelper {
public:
  virtual ~WarpSpecializeBarrierHelper() = default;

  virtual bool isBarrierOp(Operation *op) const = 0;
  virtual bool isBarrierHandleOp(Operation *op) const { return false; }
  virtual Type getBarrierHandleType(MLIRContext *ctx) const = 0;
  virtual FailureOr<Value>
  getBarrierHandle(TritonLLVMIRRewriter &b,
                   std::optional<unsigned> partitionIdx) = 0;
  virtual void createBarrier(TritonLLVMIRRewriter &b, unsigned numWarps,
                             Value handle) = 0;
  LogicalResult createBarrier(TritonLLVMIRRewriter &b, unsigned numWarps,
                              std::optional<unsigned> partitionIdx);
};

// Assign hardware barriers to each warp group and rewrite warp group barriers
// into named barrier instructions. There is a maximum number of named barriers.
LogicalResult
lowerWarpSpecializeBarriers(ModuleOp module,
                            WarpSpecializeBarrierHelper &barrierHelper);

//===----------------------------------------------------------------------===//
// convertOpTypes
//===----------------------------------------------------------------------===//

/// Convert operand types, region argument types, and result types of a
/// an operation using the provided type converter. This is used for
/// WarpSpecializeOp and related operations during lowering to LLVM.
void convertOpTypes(Operation *op, const TypeConverter &typeConverter);

//===----------------------------------------------------------------------===//
// elideTrivialCaptures
//===----------------------------------------------------------------------===//

/// Attempt to eliminate captures by rematerializing trivial computations into
/// each partition region.
void elideTrivialCaptures(LLVM::LLVMFuncOp func,
                          ArrayRef<gpu::WarpSpecializeOp> wsOps);

//===----------------------------------------------------------------------===//
// lowerWarpSpecializeCommon
//===----------------------------------------------------------------------===//

/// Phase indicator for register reallocation during warp specialization.
enum class RegisterReallocPhase {
  SwitchLoopStart,       // Reallocate at the beginning of switch loop
  WorkerPartitionStart,  // Reallocate at worker partition region start
  WorkerPartitionEnd,    // Reallocate at worker partition region end
  DefaultPartitionStart, // Reallocate at default partition region start
  DefaultPartitionEnd    // Reallocate at default partition region end
};

/// Callbacks for backend-specific operations during warp specialization
/// lowering.
struct WarpSpecializeCallbacks {
  /// Create a barrier to synchronize threads across the whole CTA
  std::function<void(TritonLLVMIRRewriter &, unsigned barIdx)> createAllBarrier;

  /// Reallocate registers.
  /// regionNumber is only used for WorkerPartitionStart and WorkerPartitionEnd
  /// phases.
  std::function<void(TritonLLVMIRRewriter &, gpu::WarpSpecializeOp,
                     RegisterReallocPhase, unsigned regionNumber)>
      reallocRegisters;

  /// For direct dispatch, each partition uses the register adjustment of its
  /// representative. An empty map or a -1 entry requires no adjustment.
  SmallVector<int32_t> workerRegisterPartitions;

  /// Select thread zero on targets supporting predicated stores.
  std::function<Value(TritonLLVMIRRewriter &)> createWriterPredicate;
};

/// A single site can dispatch directly if every returning path executes it
/// once.
bool canDirectDispatch(ArrayRef<gpu::WarpSpecializeOp> wsOps);

/// Number of state bytes a naturally aligned store can publish at start.
unsigned getWorkerStateStoreWidth(IntegerAttr offset, unsigned size,
                                  unsigned start = 0);

/// Common implementation of warp specialize lowering.
/// Uses callbacks for backend-specific barrier and register reallocation
/// operations.
LogicalResult lowerWarpSpecializeCommon(
    LLVM::LLVMFuncOp func, ArrayRef<gpu::WarpSpecializeOp> wsOps, bool direct,
    Block *switchLoop, Value tid, Value wid, unsigned defaultNumWarps,
    unsigned totalNumWarps, const TargetInfoBase &targetInfo,
    const WarpSpecializeCallbacks &callbacks, unsigned switchLoopBarrierIdx);

} // namespace triton
} // namespace mlir

#endif // TRITON_CONVERSION_TRITONGPU_TO_LLVM_WARPSPECIALIZEUTILITY_H
