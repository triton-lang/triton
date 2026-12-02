#ifndef TRITONINSTRUMENT_FUNCTIONBUILDER_H
#define TRITONINSTRUMENT_FUNCTIONBUILDER_H

#include "triton/Dialect/TritonInstrument/IR/Utility.h"

#include <string>
#include <variant>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

namespace mlir {
class ImplicitLocOpBuilder;
class ModuleOp;
class Operation;
class RankedTensorType;
class Type;
class Value;
} // namespace mlir

namespace mlir::triton {
class FuncOp;

namespace instrument {
std::string mangleType(Type t);

class ManglingArgs {
public:
  using Arg = std::variant<Type, uint64_t, std::string>;

  ManglingArgs() = default;
  ManglingArgs(const ManglingArgs &) = default;
  ManglingArgs(ManglingArgs &&) = default;
  ManglingArgs &operator=(const ManglingArgs &) = default;
  ManglingArgs &operator=(ManglingArgs &&) = default;

  ManglingArgs(std::initializer_list<Arg> args) : args(args) {}

  ~ManglingArgs() = default;

  template <typename T> void append(T arg) { args.push_back(arg); }

  template <typename T> void append(ArrayRef<T> arg) {
    for (auto &a : arg) {
      args.push_back(a);
    }
  }

  void append(ManglingArgs &other) {
    args.append(other.args.begin(), other.args.end());
  }

  std::string mangleArg(Arg arg) const {
    if (auto type = std::get_if<Type>(&arg)) {
      return std::string("_") + mangleType(*type);
    } else if (auto intVal = std::get_if<uint64_t>(&arg)) {
      return std::string("_I") + std::to_string(*intVal);
    } else if (auto stringVal = std::get_if<std::string>(&arg)) {
      return *stringVal;
    }
    llvm_unreachable("Unsupported argument type");
  }

  std::string mangle(std::string baseName, int numWarps) const {
    std::string name = "__triton_consan_";
    name += baseName;
    name += "_nw" + std::to_string(numWarps);
    for (auto arg : args)
      name += mangleArg(arg);
    return name;
  }

private:
  SmallVector<Arg> args;
};

class FunctionBuilder {
public:
  FunctionBuilder(ModuleOp module, AuxDataMap &auxData)
      : module(module), auxData(auxData) {}

  // OR the per-thread gather or scatter CTA masks across the issuing partition.
  Value createGatherScatterCTAMask(ImplicitLocOpBuilder &b,
                                   gpu::MemDescType memDesc, Value indices,
                                   Value mask, unsigned axis);

  // Create a function that fills a global tensor with a scalar value.
  void createFillGlobalTensorCall(ImplicitLocOpBuilder &b, Value ptr,
                                  RankedTensorType type, Value scalar);
  // Verify that each non-atomic local scatter value reached its destination.
  void createVerifyLocalScatterDestinationsCall(ImplicitLocOpBuilder &b,
                                                Value destination,
                                                Value indices, Value values,
                                                unsigned axis);
  // setWaiting: mark the base thread as waiting on the given barrier phase and
  // record that phase for deadlock detection.
  void createSetWaitingCall(ImplicitLocOpBuilder &b, Value mbar, int thread,
                            Value phase, Value pred, Operation *insertPoint);
  // clearWaiting: clear the waiting flag and stored phase for the base thread.
  void createClearWaitingCall(ImplicitLocOpBuilder &b, Value mbar, int thread,
                              Value pred, Operation *insertPoint);
  // setActiveMask: reset the live base-thread mask for the next
  // warp-specialize region.
  void createSetActiveMaskCall(ImplicitLocOpBuilder &b, int activeMask,
                               Operation *insertPoint);
  // retireActiveThread: remove a base thread from the live mask after it
  // reaches its warp-specialize terminator.
  void createRetireActiveThreadCall(ImplicitLocOpBuilder &b, int thread,
                                    Operation *insertPoint);
  // clusterBarrierRendezvous: model a cluster barrier as an arrive-and-wait on
  // a virtual entry in the ordinary ConSan barrier tables. The completing
  // arrival publishes cluster visibility for non-relaxed barriers. The call
  // returns only after the virtual barrier phase changes or a deadlock is
  // reported.
  void createClusterBarrierRendezvousCall(ImplicitLocOpBuilder &b,
                                          int barrierIdx, int thread,
                                          uint64_t threadPeersMask,
                                          bool partitionScoped,
                                          bool publishVisibility,
                                          Operation *insertPoint);
  // clusterBarrierArrive: record the current CTA's arrival at a split cluster
  // barrier. The last arrival completes the phase and records a pending
  // completion for base thread 0 of every CTA. For CTAs executing a
  // warp_specialize op, it also records one for each worker partition's base
  // thread. `cause` is appended to the failure messages.
  void createClusterBarrierArriveCall(ImplicitLocOpBuilder &b, int barrierIdx,
                                      int thread, Operation *insertPoint,
                                      StringRef cause = {});
  // clusterBarrierWait: poll until the base thread consumes a pending
  // completion of a split cluster barrier or a deadlock is reported.
  void createClusterBarrierWaitCall(ImplicitLocOpBuilder &b, int barrierIdx,
                                    int thread, Operation *insertPoint);
  // enterClusterBarrierScope: before warp_specialize, copy base thread 0's
  // pending completion state to the `numThreads` base threads representing the
  // current CTA's default region and worker partitions. Track subsequent
  // completions separately for these threads.
  // Must be called while holding the ConSan lock.
  void createEnterClusterBarrierScopeCall(ImplicitLocOpBuilder &b,
                                          int barrierIdx, int numThreads,
                                          Operation *insertPoint);
  // exitClusterBarrierScope: after warp_specialize, verify that the current
  // CTA's default region and worker partitions agree on whether a completion is
  // pending. Preserve that state in base thread 0 and resume tracking
  // completions only in that thread.
  void createExitClusterBarrierScopeCall(ImplicitLocOpBuilder &b,
                                         int barrierIdx,
                                         Operation *insertPoint);
  // checkAllActiveWaiting: return whether unfinished threads across the
  // cluster are not all waiting on matching barrier phases.
  Value createCheckAllActiveWaitingCall(ImplicitLocOpBuilder &b, Value pred,
                                        Operation *insertPoint);
  // verifyBarrierCanInit: ensure the barrier is currently invalidated before
  // initializing it again.
  void createVerifyBarrierCanInitCall(ImplicitLocOpBuilder &b, Value mbar,
                                      Value pred, Operation *insertPoint,
                                      Value recipientCTAs);
  // verifyBarrierInitialized: ensure the barrier has been initialized and not
  // invalidated before it is used.
  void createVerifyBarrierInitializedCall(ImplicitLocOpBuilder &b, Value mbar,
                                          Value pred, Operation *insertPoint,
                                          Value recipientCTAs);
  // verifyBarrierMemoryAvailable: reject ordinary shared-memory accesses that
  // overlap initialized barrier storage.
  void createVerifyBarrierMemoryAvailableCall(ImplicitLocOpBuilder &b,
                                              Value barrierCTAs, Value pred,
                                              Operation *insertPoint);
  // initBarrierState: Initialize the tracked barrier state to phase 0 and set
  // both the initial and current arrival counts. A zero state denotes an
  // invalidated/uninitialized barrier.
  void createInitBarrierStateCall(ImplicitLocOpBuilder &b, Value mbar,
                                  int count, Value pred,
                                  Operation *insertPoint);
  // invalidateBarrierState: verify the barrier is initialized with no active
  // waiters, then clear its lifecycle state, waiting bits, and saved frontiers.
  void createInvalidateBarrierStateCall(ImplicitLocOpBuilder &b, Value mbar,
                                        Value pred, Operation *insertPoint);
  // invalidateBarrierStorage: clear an active barrier overwritten by an
  // ordinary store, including its saved visibility frontiers.
  void createInvalidateBarrierStorageCall(ImplicitLocOpBuilder &b,
                                          Value barrierCTAs, Value pred,
                                          Operation *insertPoint);
  // verifyAndUpdateBarrierState: Validate barrier initialization, an arrive
  // count, and a tx-count delta using one snapshot of the tracked barrier
  // state. Preserve independent initialization and underflow assertions and
  // do not modify invalid state.
  void createVerifyAndUpdateBarrierStateCall(ImplicitLocOpBuilder &b,
                                             Value mbar, int count, Value pred,
                                             Operation *insertPoint,
                                             Value recipientCTAs,
                                             int txCount = 0);
  // publishWriteVisibility: publish the writing threads for a buffer and clear
  // its obsolete write tracking, read visibility, and read tracking.
  void createPublishWriteVisibilityCall(ImplicitLocOpBuilder &b,
                                        Value bufferMask, uint64_t threadMask,
                                        Value pred, MemType memType,
                                        Operation *insertPoint,
                                        Value effectCTAs);
  // setReadVisibility: record the actual reader in the visibility columns of
  // each observer, including any synthetic peers.
  // bufferIndex is optional and requires a proven one-hot bufferMask.
  void createSetReadVisibilityCall(ImplicitLocOpBuilder &b, Value bufferMask,
                                   int reader, uint64_t observerMask,
                                   Value pred, MemType memType,
                                   Operation *insertPoint, Value effectCTAs,
                                   Value bufferIndex = nullptr);
  // trackVisibleAccesses: snapshot the available read and write visibility
  // frontiers into their independent tracking tables for the barrier's current
  // phase.
  void createTrackVisibleAccessesCall(ImplicitLocOpBuilder &b, Value mbar,
                                      int thread, Value pred, MemType memType,
                                      Operation *insertPoint, Value barrierCTAs,
                                      Value readBufferMask = nullptr);
  // trackBarrierWriteForBuffer: mark a specific buffer as tracked by the
  // barrier's current phase in the write-tracking table.
  void createTrackBarrierWriteForBufferCall(ImplicitLocOpBuilder &b, Value mbar,
                                            Value bufferMask, Value pred,
                                            MemType memType,
                                            Operation *insertPoint,
                                            Value barrierCTAs,
                                            Value effectCTAs);
  void createTrackAsyncCopiesForBarrierCall(ImplicitLocOpBuilder &b, Value mbar,
                                            int thread, Value pred,
                                            Operation *insertPoint,
                                            Value barrierCTAs);
  // transferVisibleAccesses: transfer the requested barrier phase's
  // independently tracked write and read visibility to all threads in
  // threadMask.
  void createTransferVisibleAccessesCall(ImplicitLocOpBuilder &b, Value mbar,
                                         Value phase, uint64_t threadMask,
                                         Value pred, MemType memType,
                                         Operation *insertPoint);
  // verifyWriteVisibility: ensure the thread either sees the latest write or no
  // other thread is writing the buffer.
  void createVerifyWriteVisibilityCall(ImplicitLocOpBuilder &b,
                                       Value bufferMask, int thread,
                                       StringRef operandName, Value pred,
                                       MemType memType, Operation *insertPoint,
                                       Value effectCTAs);
  // verifyReadVisibility: ensure all reads from the buffer are visible to the
  // thread.
  void createVerifyReadVisibilityCall(ImplicitLocOpBuilder &b, Value bufferMask,
                                      int thread, StringRef operandName,
                                      Value pred, MemType memType,
                                      Operation *insertPoint, Value effectCTAs);
  // copyWriteVisibility: replicate the write visibility bit of sourceThread to
  // every destination thread in destMask.
  void createCopyWriteVisibilityCall(ImplicitLocOpBuilder &b, int sourceThread,
                                     uint64_t destMask, Value pred,
                                     MemType memType, Operation *insertPoint);
  // copyReadVisibility: replicate the read visibility row of sourceThread to
  // every destination thread in destMask.
  void createCopyReadVisibilityCall(ImplicitLocOpBuilder &b, int sourceThread,
                                    uint64_t destMask, Value pred,
                                    MemType memType, Operation *insertPoint);
  // publishCTAVisibility: make read, write, and shared-memory proxy visibility
  // observed by sourceMask visible to destMask in the current CTA.
  void createPublishCTAVisibilityCall(ImplicitLocOpBuilder &b,
                                      uint64_t sourceMask, uint64_t destMask,
                                      MemType memType, Operation *insertPoint);
  // publishClusterVisibility: after a non-relaxed cluster barrier, make the
  // participating threads' synchronous facts visible across the cluster. A
  // top-level barrier includes every thread; a warp-specialized barrier is
  // scoped to its partition and peer thread classes.
  void createPublishClusterVisibilityCall(ImplicitLocOpBuilder &b, Value pred,
                                          int thread, uint64_t threadPeersMask,
                                          bool partitionScoped, MemType memType,
                                          Operation *insertPoint);
  // setProxyAccess: record a generic-proxy access by the current base thread
  // and invalidate prior proxy-fence coverage for that source and access kind.
  void createSetProxyAccessCall(ImplicitLocOpBuilder &b, Value bufferMask,
                                int thread, bool isWrite, Value pred,
                                Operation *insertPoint, Value effectCTAs,
                                Value bufferIndex = {});
  // fenceProxyAccesses: mark all generic accesses visible to the current base
  // thread as covered by fence.proxy.async. A CTA fence covers the current
  // buffer row; a cluster fence covers every cluster buffer row.
  void createFenceProxyAccessesCall(ImplicitLocOpBuilder &b, int thread,
                                    bool cluster, Value pred,
                                    Operation *insertPoint);
  // trackProxyAccesses: snapshot the current base thread's packed generic
  // access/fence frontier into the barrier's current phase tracking row.
  void createTrackProxyAccessesCall(ImplicitLocOpBuilder &b, Value mbar,
                                    int thread, Value pred,
                                    Operation *insertPoint, Value barrierCTAs);
  // trackProxyAccessesForBuffer: snapshot the current base thread's packed
  // generic access/fence frontier for shared-memory regions fully contained
  // in buffer. This is used by async-proxy writes that complete a barrier:
  // waiting on that barrier orders only the bytes written by the operation.
  void createTrackProxyAccessesForBufferCall(
      ImplicitLocOpBuilder &b, Value mbar, Value bufferMask, int thread,
      Value pred, Operation *insertPoint, Value barrierCTAs, Value effectCTAs);
  // completeBarrierWait: merge the requested barrier phase's proxy frontier
  // and clear the issuing base thread's waiting flag and phase.
  void createCompleteBarrierWaitCall(ImplicitLocOpBuilder &b, Value mbar,
                                     Value phase, int thread, Value pred,
                                     Operation *insertPoint);
  // verifyProxyAccess: assert that every conflicting generic-proxy access
  // visible to the issuing base thread has crossed fence.proxy.async.
  void createVerifyProxyAccessCall(ImplicitLocOpBuilder &b, Value bufferMask,
                                   int thread, bool isWrite,
                                   StringRef operandName, Value pred,
                                   Operation *insertPoint, Value effectCTAs);
  // copyProxyAccesses: copy a parent base thread's packed proxy frontier to
  // warp-specialization partition threads.
  void createCopyProxyAccessesCall(ImplicitLocOpBuilder &b, int sourceThread,
                                   uint64_t destMask, Value pred,
                                   Operation *insertPoint);
  // publishClusterProxyAccesses: publish packed generic access and fence facts
  // across the cluster. A warp-specialized barrier only updates the
  // participating base-thread column.
  void createPublishClusterProxyAccessesCall(ImplicitLocOpBuilder &b,
                                             Value pred, int thread,
                                             bool partitionScoped,
                                             Operation *insertPoint);
  // stageAccessForCommit: mark the buffer as staged (value -1) in the
  // outstanding commit table for this thread.
  void createStageAccessForCommitCall(ImplicitLocOpBuilder &b, Value bufferMask,
                                      int thread, Value pred, MemType memType,
                                      CommitKind::Kind commitKind,
                                      Operation *insertPoint);
  // commitAccesses: convert staged entries to 1 and increment outstanding
  // commits greater than zero for the committing thread.
  void createCommitAccessesCall(ImplicitLocOpBuilder &b, int thread, Value pred,
                                CommitKind::Kind commitKind,
                                Operation *insertPoint);
  // clearOutstandingCommitsTransferWrites: clear entries farther than
  // outstandingNum from the thread and set write visibility for threads in
  // transferThreadMask. If includeStaged is true, also clear staged entries,
  // which have not been committed to a group yet.
  void createClearOutstandingCommitsTransferWritesCall(
      ImplicitLocOpBuilder &b, int thread, uint64_t transferThreadMask,
      int outstandingNum, Value pred, CommitKind::Kind commitKind,
      MemType memType, Operation *insertPoint, bool includeStaged = false);
  // clearOutstandingCommitsTransferReads: clear entries farther than
  // outstandingNum from the thread and set read visibility for threads in
  // transferThreadMask. If includeStaged is true, also clear staged entries,
  // which have not been committed to a group yet.
  void createClearOutstandingCommitsTransferReadsCall(
      ImplicitLocOpBuilder &b, int thread, uint64_t transferThreadMask,
      int outstandingNum, Value pred, CommitKind::Kind commitKind,
      MemType memType, Operation *insertPoint, bool includeStaged = false);
  // clearOutstandingCommitsTransferBoth: clear entries farther than
  // outstandingNum from the thread and set both write and read visibility
  // for threads in transferThreadMask.
  // If only one visibility table exists, update that table.
  // If includeStaged is true, also clear staged entries, which have not been
  // committed to a group yet.
  void createClearOutstandingCommitsTransferBothCall(
      ImplicitLocOpBuilder &b, int thread, uint64_t transferThreadMask,
      int outstandingNum, Value pred, CommitKind::Kind commitKind,
      MemType memType, Operation *insertPoint, bool includeStaged = false);
  // checkOutstandingCommits: assert that the outstanding commit row for the
  // buffer is zero before the access described by pendingAccessType.
  // When excludeSelf is true, the calling thread's own column is masked out
  // so that only other partitions' outstanding commits are checked.
  void createCheckOutstandingCommitsCall(
      ImplicitLocOpBuilder &b, Value bufferMask, int thread,
      StringRef pendingAccessType, Value pred, MemType memType,
      CommitKind::Kind commitKind, Operation *insertPoint, Value effectCTAs,
      bool excludeSelf = false);

private:
  void createInvalidateBarrierStateCallImpl(ImplicitLocOpBuilder &b,
                                            Value selectedBarriers, Value pred,
                                            Operation *insertPoint,
                                            bool allowUninitialized);

  void createClearBarrierStorageTrackingCall(ImplicitLocOpBuilder &b,
                                             Value selectedBarriers, Value pred,
                                             Operation *insertPoint);

  void createClearOutstandingCommitsTransferCall(
      ImplicitLocOpBuilder &b, int thread, uint64_t transferThreadMask,
      int outstandingNum, Value pred, CommitKind::Kind commitKind,
      MemType memType, Operation *insertPoint, bool includeStaged,
      bool transferWrites, bool transferReads);

  void createTrackProxyAccessesCallImpl(ImplicitLocOpBuilder &b, Value mbar,
                                        int thread, Value pred,
                                        Operation *insertPoint,
                                        Value barrierCTAs, Value bufferMask,
                                        Value effectCTAs);

  ModuleOp module;
  AuxDataMap &auxData;
  DenseMap<Region *, Value> gatherScatterScratch;
};

} // namespace instrument
} // namespace mlir::triton

#endif
