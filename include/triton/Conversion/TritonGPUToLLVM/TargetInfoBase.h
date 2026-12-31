#ifndef TRITON_CONVERSION_TRITONGPU_TO_LLVM_TARGETINFOBASE_H
#define TRITON_CONVERSION_TRITONGPU_TO_LLVM_TARGETINFOBASE_H

#include "mlir/IR/Location.h"
#include "mlir/IR/Value.h"
#include "triton/Tools/GenericSwizzling.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include <functional>
#include <memory>
#include <utility>

namespace mlir {
class ModuleOp;
class RewriterBase;
class ValueRange;

namespace triton {
class ReduceOp;
enum class MemSyncScope : uint32_t;
enum class ProgramIDDim : uint32_t;

namespace gpu {
enum class AddrSpace : uint32_t;
} // namespace gpu

class TargetInfoBase {
public:
  using Factory = std::function<std::unique_ptr<TargetInfoBase>(ModuleOp)>;

  // Register during backend initialization, before running compiler passes.
  static void registerFactory(StringRef target, Factory factory);

  // Returns null when the module has no registered target.
  static std::unique_ptr<TargetInfoBase> fromModuleOp(ModuleOp moduleOp);

  virtual bool supportMaximumMinimum() const = 0;

  virtual Value getClusterCTAId(RewriterBase &rewriter, Location loc) const = 0;

  virtual Value ballot(RewriterBase &rewriter, Location loc, Type type,
                       Value cmp) const = 0;

  // Return a monotonically increasing wall-clock value in nanoseconds.
  virtual Value getGlobalTimer(RewriterBase &rewriter, Location loc) const = 0;

  // Return the LLVM synchronization scope for an atomic operation.
  virtual StringRef getAtomicSyncScope(MemSyncScope scope) const = 0;

  virtual unsigned getMaxAtomicLoadStoreVectorSize(unsigned bitWidth) const {
    return 1;
  }

  // Emit a relaxed atomic load of a scalar or vector, aligned to its full size.
  // A null predicate enables all threads; a false predicate suppresses the
  // memory access and leaves the result unspecified.
  virtual Value loadRelaxed(RewriterBase &rewriter, Location loc, Value ptr,
                            Type valueTy, Value pred,
                            MemSyncScope scope) const = 0;

  // Emit a relaxed atomic store with the same alignment and predication rules.
  virtual void storeRelaxed(RewriterBase &rewriter, Location loc, Value ptr,
                            Value value, Value pred,
                            MemSyncScope scope) const = 0;
  // Release in every thread/warp before the CTA or cluster barrier that
  // precedes a release atomic at `scope`; the atomic itself may run in a single
  // thread after that barrier. Targets whose release by one thread does not
  // cover global writes made earlier by other warps must release this thread's
  // writes at `scope` here.
  virtual void releaseBeforeAtomicBarrier(Location loc, RewriterBase &rewriter,
                                          MemSyncScope scope) const {}
  // Acquire in every thread/warp after the CTA or cluster barrier that follows
  // an acquire atomic, or that hands out its result; the atomic itself may run
  // in a single thread before that barrier. Targets whose acquire by one thread
  // does not cover later global reads by other warps must acquire here.
  virtual void acquireAfterAtomicBarrier(Location loc,
                                         RewriterBase &rewriter) const {}

  // Emit a block/CTA level barrier that guarantees visibility for the
  // target address space
  virtual void barrier(Location loc, RewriterBase &rewriter,
                       triton::gpu::AddrSpace targets) const = 0;
  // Emit a cluster-level barrier when supported. Defaults to CTA barrier.
  virtual void clusterBarrier(Location loc, RewriterBase &rewriter,
                              Operation *sourceOp) const = 0;
  // Insert a warp syncronization barrier that also guarantees local address
  // space visibility at warp level when supported by the backend.
  // Backends that do not support warp-level barriers should conservatively
  // emit a block-level barrier with local address space visibility.
  virtual void warpSync(Location loc, RewriterBase &rewriter) const = 0;

  // Store/load a value from shared memory, either in the same CTA or, if
  // `ctaId` is non-null, in another CTA in the same group.
  //
  // A target that does not support cross-CTA transfers will assert if ctaId is
  // non-null.
  //
  // Assumes the address is aligned to the width of `val`. Set mayBeRedundant
  // unless at most one participating thread writes each physical address.
  virtual void storeDShared(RewriterBase &rewriter, Location loc, Value ptr,
                            Value ctaId, Value val, Value pred,
                            bool mayBeRedundant = false) const = 0;
  virtual Value loadDShared(RewriterBase &rewriter, Location loc, Value ptr,
                            Value ctaId, Type elemTy, Value pred,
                            Operation *localLoadOp = nullptr) const = 0;

  void storeShared(RewriterBase &rewriter, Location loc, Value ptr, Value val,
                   Value pred, bool mayBeRedundant = false) const {
    storeDShared(rewriter, loc, ptr, /*ctaId=*/Value(), val, pred,
                 mayBeRedundant);
  }
  Value loadShared(RewriterBase &rewriter, Location loc, Value ptr, Type elemTy,
                   Value pred) const {
    return loadDShared(rewriter, loc, ptr, /*ctaId=*/Value(), elemTy, pred);
  }

  virtual Value shuffleXor(RewriterBase &rewriter, Location loc, Value val,
                           int i) const = 0;
  // Return the shuffled value and whether the source lane is in bounds.
  virtual std::pair<Value, Value> shuffleUp(RewriterBase &rewriter,
                                            Location loc, Value val,
                                            int delta) const = 0;
  virtual std::pair<Value, Value> shuffleDown(RewriterBase &rewriter,
                                              Location loc, Value val,
                                              int delta) const = 0;
  virtual Value shuffleIdx(RewriterBase &rewriter, Location loc, Value val,
                           int i) const = 0;
  virtual Value shuffleIdx(RewriterBase &rewriter, Location loc, Value val,
                           Value i) const = 0;

  virtual Value permute(RewriterBase &rewriter, Location loc, Value a, Value b,
                        Value selector) const = 0;

  virtual Value programId(RewriterBase &rewriter, Location loc,
                          ModuleOp moduleOp, ProgramIDDim axis) const = 0;

  // reduceLaneIdMask identifies lane-ID bits reduced by this step.
  // broadcastLaneIdMask identifies zero lane bases in this step's layout.
  virtual bool warpReduce(RewriterBase &rewriter, Location loc,
                          SmallVector<Value> &acc, triton::ReduceOp op,
                          unsigned reduceLaneIdMask,
                          unsigned broadcastLaneIdMask) const = 0;

  // Emits LLVM code with |rewriter| to print a message following the given
  // format from the device. |formatStrStart| is the pointer to the start of
  // the format string global variable; |args| are the arguments to fill
  // placeholders in the format string.
  virtual void printf(RewriterBase &rewriter, Value formatStrStart,
                      int formatStrByteCount, ValueRange args,
                      ArrayRef<bool> isSigned = {}) const = 0;

  // Emits LLVM code with |rewriter| to print a message, particularly useful for
  // backend debug. |msg| is the message to print, |args| are the arguments to
  // fill placeholders in the |msg|.
  // NOTE: This function is used for backend debug. DO NOT DELETE.
  // Example use: targetInfo.printf(rewriter,"index: %d, value: %f", {index,
  // value});
  virtual void printf(RewriterBase &rewriter, StringRef msg, ValueRange args,
                      ArrayRef<bool> isSigned = {}) const = 0;

  // Emits LLVM code with |rewriter| to perform assertion failure with the given
  // |message| from the given |func| in |file|.
  virtual void assertFail(RewriterBase &rewriter, Location loc,
                          StringRef message, StringRef file, StringRef func,
                          int line) const = 0;

  // Returns true if the target does not abort the kernel in |assertFail| and
  // requires |assertTrap| to be emitted instead. The trap is emitted after a
  // block-wide barrier so that all failing threads finish reporting first.
  virtual bool requiresAssertTrap() const { return false; }

  // Emits LLVM code with |rewriter| to abort the kernel after a failed
  // assertion. Only called if |requiresAssertTrap| returns true.
  virtual void assertTrap(RewriterBase &rewriter, Location loc) const = 0;

  virtual int getSharedMemoryBanks(int32_t vecBitwidth) const { return 32; }

  virtual int getSharedAddressSpace() const = 0;

  virtual int getAddressSpace(Attribute addressSpace) const = 0;

  virtual bool supportVectorizedAtomics() const = 0;
  virtual bool supportNativeBF16AtomicAdd() const { return false; }

  virtual bool supportLdMatrix() const { return false; }
  virtual bool supportStMatrix() const { return false; }
  virtual bool supportLdStMatrixB8() const { return false; }
  virtual bool supportBitwidth16Elementwise() const { return false; }
  virtual bool supportBitwidth32Elementwise() const { return false; }
  virtual bool supportsTcgen05() const { return false; }

  // Returns the preferred arity of the in-thread reduction tree for the given
  // combiner operation. The default is 2 (binary tree). Targets that have
  // native ternary instructions (e.g. AMD v_maximum3/v_minimum3) can return 3
  // to generate a ternary reduction tree that maps directly to hardware.
  virtual unsigned getReductionTreeArity(Operation *combinerOp) const {
    return 2;
  }
  // Whether to use three interleaved register chains for a Boolean reduction.
  virtual bool preferThreePredicateChains() const { return false; }
  virtual bool isCuda() const { return false; }

  // Returns the shared memory partition size in bytes. A value of 0 means
  // shared memory is not partitioned.
  virtual size_t getSharedMemoryPartitionSize() const { return 0; }

  // Returns bases of lanes {LoadBases, StoreBases} that are active in a
  // single hardware cycle for shared memory loads and stores.
  virtual std::pair<gpu::LocalMemOpTile, gpu::LocalMemOpTile>
  getSharedLdStTiles(int32_t vecBitwidth) const {
    return {{}, {}};
  }

  virtual ~TargetInfoBase() {}
};
} // namespace triton
} // namespace mlir
#endif // TRITON_CONVERSION_TRITONGPU_TO_LLVM_TARGETINFOBASE_H
