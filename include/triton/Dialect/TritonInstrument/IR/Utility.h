#ifndef TRITONINSTRUMENT_UTILITY_H
#define TRITONINSTRUMENT_UTILITY_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "triton/Analysis/BufferRegion.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonInstrument/IR/ConSanConstants.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"
#include "triton/Tools/LinearLayout.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/MathExtras.h"

#include <array>

namespace mlir::triton::gpu {
class GlobalScratchAllocOp;
}

namespace mlir::triton::instrument {
class ConSanTargetHooks;
class FunctionBuilder;

constexpr int numMemTypes = getMaxEnumValForMemType() + 1;

constexpr int MAX_NUM_BASE_THREADS = 16;

namespace CommitKind {
enum Kind {
  None = -1,
  AsyncCp = 0,
  Wgmma,
  TmaStore,
  AsyncCpRead,
  NumCommitKinds
};
} // namespace CommitKind

// -- ConSan capture-count constants -----------------------------------------
// Each constant corresponds to specific passToWarpSpecialize() calls in
// populateAndPassToWarpSpecialize().  Keep in sync with that function and
// with estimateConSanCaptureCount() below.

// writeVisibility + readVisibility per active memory type.
constexpr int kCapturesPerMemType = 2;

// proxyAccessVisibility, plus proxyAccessTracking when mbarriers are present.
constexpr int kProxyFenceBaseCaptures = 1;
constexpr int kProxyFenceBarrierCaptures = 1;

// barrierStates + waiting + activeMasks (only when tracked rendezvous exist).
constexpr int kBarrierBaseCaptures = 3;

// writeTracking + readTracking per active memory type (only when barriers
// exist and the memory type has buffers).
constexpr int kBarrierTrackingCapturesPerMemType = 2;

// The lock variable (always present).
constexpr int kFixedCaptures = 1;

// Size in bytes of each capture (a global-scratch pointer).
constexpr int kCaptureSizeBytes = 8;

/// Estimate the number of WarpSpecialize captures that the
/// ConcurrencySanitizer pass will add via passToWarpSpecialize().
/// \p numActiveMemTypes  Number of memory types with buffers.
/// \p hasMBarriers       Whether mbarriers exist in the module.
/// \p hasClusterBarriers Whether cluster barriers exist in the module.
/// \p numCommitKinds     Number of distinct commit kinds required.
inline int estimateConSanCaptureCount(int numActiveMemTypes, bool hasMBarriers,
                                      bool hasClusterBarriers,
                                      int numCommitKinds,
                                      bool hasAsyncProxyFenceTracking,
                                      bool directed) {
  int perMemType = kCapturesPerMemType * numActiveMemTypes;
  int barrierCaptures =
      hasMBarriers || hasClusterBarriers ? kBarrierBaseCaptures : 0;
  if (hasMBarriers)
    barrierCaptures += kBarrierTrackingCapturesPerMemType * numActiveMemTypes;
  int proxyFenceCaptures =
      hasAsyncProxyFenceTracking
          ? kProxyFenceBaseCaptures +
                (hasMBarriers ? kProxyFenceBarrierCaptures : 0)
          : 0;
  if (hasMBarriers && hasAsyncProxyFenceTracking && directed)
    barrierCaptures += 2;
  return perMemType + barrierCaptures + proxyFenceCaptures + kFixedCaptures +
         numCommitKinds;
}

enum class DirectedFence { Release, Acquire };
std::optional<DirectedFence> getDirectedFence(Operation *op);
bool hasDirectedHandoff(ModuleOp module);
bool tracksLoadSeparately(Operation *op);

void createAssertInThread(ImplicitLocOpBuilder &b, Value condition,
                          StringRef message);
// Strides are in elements; an empty list uses contiguous column-major storage.
Operation *createStoreScratchMemory(OpBuilder &b, Location loc, Value alloc,
                                    Value tensor, RankedTensorType tensorType,
                                    bool currentCTAOnly = false,
                                    Value storeMask = nullptr,
                                    ArrayRef<int64_t> strides = {});
Value createLoadScratchMemory(OpBuilder &b, Location loc, Value alloc,
                              RankedTensorType tensorType,
                              ArrayRef<int64_t> strides = {});
gpu::GlobalScratchAllocOp
createThirdPartyScratchAlloc(OpBuilder &b, Location loc, Type ptrType,
                             int64_t sizeInBytes, int64_t alignment,
                             bool sharedClusterState = false);
Region *getClusterBarrierGroupRegion(Operation *op);
RankedTensorType getSlicedTensorType(RankedTensorType tensorType,
                                     ArrayRef<int> keptDims, Type elementType);
Value reshapeAndBroadcast(OpBuilder &b, Location loc, Value tensor,
                          ArrayRef<int> keptDims, RankedTensorType dstType);
RankedTensorType getIntTensorType(Region *region, ArrayRef<int64_t> shape,
                                  unsigned bitWidth);
TypedValue<RankedTensorType> createConstIntTensor(OpBuilder &builder,
                                                  Location loc, int64_t val,
                                                  RankedTensorType tensorType,
                                                  bool isSigned = false);
// Logical bytes per CTA, excluding allocation padding.
uint32_t getSharedBytesPerCTA(Value buf);
// Permute a CTA bitset by XORing each CTA ID with the translation.
uint32_t translateXorMask(uint32_t mask, uint32_t translation, int numCTAs);
FuncOp getEntryPoint(ModuleOp module);

inline Value maybeAnd(ImplicitLocOpBuilder &b, Value lhs, Value rhs) {
  if (!lhs)
    return rhs;
  if (!rhs)
    return lhs;
  return arith::AndIOp::create(b, lhs, rhs);
}

struct ValueType {
  Value value;
  Type type;

  ValueType() = default;
  ValueType(Value value, Type type) : value(value), type(type) {}
  ValueType(std::pair<Value, Type> value)
      : value(value.first), type(value.second) {}
};

struct BufferStateCandidate {
  uint32_t baseOffset = 0;
  llvm::SmallBitVector mask;
  uint32_t ctaMask = 0;
};

struct BufferStateCandidates {
  SmallVector<BufferStateCandidate, 2> cases;
  bool unknown = false;
};

struct SharedMemoryAccess {
  Value buffer;
  LinearLayout conversion;
  uint32_t multicastMask;
};

std::optional<SharedMemoryAccess> getSharedMemoryAccess(Operation *op);

struct BufferAccessRegion {
  uint32_t candidateCTAs;
  unsigned issuer;
  triton::BufferRegion region;

  bool operator<(const BufferAccessRegion &other) const {
    return std::tie(region.baseOffset, candidateCTAs, issuer, region) <
           std::tie(other.region.baseOffset, other.candidateCTAs, other.issuer,
                    other.region);
  }
};

// Map from IR region to ConSan auxiliary data.
//
// Aux data is created in the entry function and then either rematerialized or
// captured into warp-specialize partition regions. Each map member below is
// keyed by the IR region that owns the value visible at an instrumentation
// insertion point. For scratch-backed state, ValueType::value is the scratch
// pointer and ValueType::type is the logical tensor type loaded from/stored to
// that pointer. For tensor descriptors and constants, ValueType::value is the
// tensor itself and ValueType::type is its type.
struct AuxDataMap {
  struct ThreadLayout {
    int numBaseThreads = 1;
    int numBaseThreadSlots = 1;
    int tmaThreadOffset = -1;
    int tcThreadOffset = -1;
    int tcAReadThreadOffset = -1;
    int clcThreadOffset = -1;
    int asyncCopyMbarrierArriveThreadOffset = -1;
    int totalNumThreads = 1;
    int numThreadSlots = 1;

    bool hasTMAThreads() const { return tmaThreadOffset >= 0; }
    bool hasTCThreads() const { return tcThreadOffset >= 0; }
    bool hasTCAReadThreads() const { return tcAReadThreadOffset >= 0; }
    bool hasCLCThreads() const { return clcThreadOffset >= 0; }
    bool hasAsyncCopyMbarrierArriveThreads() const {
      return asyncCopyMbarrierArriveThreadOffset >= 0;
    }
  };

  struct RegionToValueMap {
    DenseMap<Region *, ValueType> values;
    ValueType at(Region *region) {
      if (!values.contains(region)) {
        assert(false && "Region not found in AuxDataMap");
      }
      return values[region];
    }
    ValueType at(Operation *op) {
      return at(getEnclosingParitionOrFunctionRegion(op));
    }
    void insert(Region *region, ValueType value) { values[region] = value; }
    bool empty() const { return values.empty(); }

  private:
    Region *getEnclosingParitionOrFunctionRegion(Operation *op);
  };

  // Shape notation:
  //   C = CTAs in the cluster.
  //   Cbar, Cbuf, Cthr, Cmask = CTA dimensions qualifying barriers, buffers,
  //       threads, and thread masks respectively. Each has extent C.
  //   S = optional slot for ordinary writes (0) and async loads (1), used
  //       for shared memory when tracking cluster loads.
  //   B = tracked buffers for one memory type, power-of-two padded.
  //   K = tracked mbarriers and virtual cluster rendezvous slots,
  //       power-of-two padded.
  //   T = logical ConSan thread bit slots used by this module, power-of-two
  //       padded for the distributed layout.
  //   P = base-thread columns used by commit and proxy state, power-of-two
  //       padded.
  //   F = mbarrier phase parity slots, with extent 2.
  //   V = visibility mask width: 32 bits for at most 32 logical threads,
  //       otherwise 64 bits.
  //
  // Storage notation:
  //   tensor  = distributed tensor value.
  //   scratch = pointer to shared-cluster global scratch memory.

  // tensor, <K x i64>
  // Packed descriptors for tracked mbarrier allocations. Barriers are shared
  // memory descriptors.
  RegionToValueMap barriers;
  llvm::SmallPtrSet<Operation *, 8> conditionalWaits;

  // scratch, <Cbar x K x i64>
  // Packed barrier lifecycle state. Zero means invalid/uninitialized. Bit 0 is
  // phase, bits [1..20] are the initial arrival count, bits [21..40] are the
  // current arrival count, and bits [41..61] hold a signed tx-count.
  // Bit 63 reserves slots while hardware reports are resolved. awaitReports
  // tests this flag by comparing the entire packed i64 word with signed zero.
  RegionToValueMap barrierStates;

  // scratch, <Cbuf x B x Cmask [x S] x iV>
  // Per-memory-type write frontier. Bit i means logical ConSan thread i can see
  // the latest write to the buffer row.
  RegionToValueMap writeVisibility[numMemTypes];

  // scratch, <Cbuf x B x Cbar x K [x S] x F x i8>
  // Per-memory-type buffer/barrier/phase map for writes that a barrier tracks.
  RegionToValueMap writeTracking[numMemTypes];

  // scratch, <Cbuf x B x Cthr x T x Cmask x iV>
  // Per-memory-type read frontier. For each buffer and logical thread lane, the
  // value is a bitmask of reads visible to that lane's thread.
  RegionToValueMap readVisibility[numMemTypes];

  // scratch, <Cbuf x B x Cbar x K x Cmask x F x iV>
  // Per-memory-type buffer/barrier/phase map for read visibility masks that a
  // barrier tracks.
  RegionToValueMap readTracking[numMemTypes];

  // scratch, <Cbuf x B x Cthr x P x Cmask x i64>
  // Generic-proxy shared-memory accesses visible to each base thread. The low
  // 16 bits contain source base-thread ids that have written the buffer; bits
  // [16..31] track readers. The high 32 bits contain the respective subsets
  // covered by fence.proxy.async on the path to that consumer. CTA dimensions
  // distinguish source and consumer CTAs.
  RegionToValueMap proxyAccessVisibility;

  // [storage CTA, buffer, observer CTA]. For the current local generic
  // write, keep four partition masks: its writer, partitions that released
  // it and partitions that waited on its publication or acquired it.
  RegionToValueMap directedVisibility;
  // [storage CTA, buffer, barrier CTA, barrier, phase]. Independent of
  // ordinary tracking so arrivals of either kind can accumulate in a phase.
  RegionToValueMap directedTracking;

  // scratch, <Cbuf x B x Cbar x K x Cmask x F x i64>
  // Phase-specific barrier publication table for packed proxyAccessVisibility
  // state.
  RegionToValueMap proxyAccessTracking;

  // scratch, <C x B x P x i8>
  // Per-commit-kind outstanding commit counters for shared-memory buffers.
  // Entries are 0 for none, -1 for staged but uncommitted, and positive for a
  // committed access with an outstanding-group distance.
  // With async-copy mbarriers, -2 retains a completed copy's issuer for later
  // barrier arrivals. Visibility distinguishes completed from pending copies.
  // Just one C dimension as ampere async_copy, WGMMA and TMA store are
  // intra-CTA.
  RegionToValueMap commits[CommitKind::NumCommitKinds];
  bool hasAsyncCopyMbarriers = false;

  // State-lane plans and analysis-derived runtime-base, state-mask, and CTA
  // cases for each memdesc. bufferRegions preserves the ordered region list
  // used to build each plan so static scratch can select its mask directly.
  triton::BufferStatePlan bufferStatePlans[numMemTypes];
  SmallVector<triton::BufferRegion> bufferRegions[numMemTypes];
  DenseMap<Value, BufferStateCandidates> bufferCandidates[numMemTypes];
  // Operation-specific footprints retain the correlation between an issuing
  // CTA, each physical target, and the selected descriptor candidate.
  DenseMap<std::pair<Operation *, Value>, SmallVector<BufferAccessRegion>>
      bufferAccessRegions;

  // Shared-memory state lanes occupied by each physical mbarrier. Virtual
  // cluster barriers have no storage and therefore do not appear here.
  SmallVector<llvm::SmallBitVector> barrierBufferMasks;

  // scratch pointer, i32
  // Shared-cluster lock used to serialize ConSan instrumentation updates.
  RegionToValueMap lock;
  // The initial release stores zero before any warp group can acquire the lock.
  Operation *lockInitialization = nullptr;

  // Snapshot the original operations before instrumentation splits blocks
  // for cluster rendezvous and introduces sanitizer-internal barriers.
  SmallVector<std::pair<Operation *, BarrierStages>> operations;

  // Virtual barrier slot for each cluster-barrier lowering resource. Cluster
  // barriers outside warp specialization share the entry-region slot; each
  // warp-specialize region has its own slot.
  DenseMap<Region *, int> clusterBarrierSlots;

  // scratch, <Cbar x K x Cthr x i32>
  // Deadlock-detection bitfield. Each base thread uses two bits: waiting flag
  // and stored phase.
  RegionToValueMap waiting;

  // scratch, <C x i32>
  // Deadlock-detection bitfield. Outside warp specialization this is 1; inside
  // it, set bits denote base threads that have not yet reached their
  // terminator.
  RegionToValueMap activeMasks;

  // Dense logical-thread numbering for this module. Base threads are always
  // present; TMA/TC/CLC peer ranges are added only when the module uses them.
  ThreadLayout threadLayout;

  bool hasAsyncProxyFenceTracking = false;

  LogicalResult populateAndPassToWarpSpecialize(ModuleOp module,
                                                triton::FuncOp entryPoint,
                                                FunctionBuilder &funcBuilder,
                                                const ConSanTargetHooks &hooks);

  // Insert cluster synchronization at startup to make initialized ConSan state
  // visible to all CTAs. Call after instrumentation so ConSan does not
  // instrument the generated operations.
  void createStartupClusterBarrier(const ConSanTargetHooks &hooks);

  int getClusterBarrierSlot(Operation *op) const;

  // Resolve a registered access to its candidate index and shared state mask.
  std::pair<unsigned, llvm::SmallBitVector>
  getBufferAccessState(const BufferAccessRegion &access,
                       const BufferStateCandidates &candidates) const;

private:
  // Cluster synchronization at startup is inserted after this operation.
  // Null for single-CTA kernels. For multi-CTA kernels, cleared once the
  // synchronization has been inserted.
  Operation *startupClusterBarrierAnchor = nullptr;

  LogicalResult
  getBuffersAndBarriers(ModuleOp module, triton::FuncOp entryPoint,
                        SmallVector<triton::BufferRegion> &barrierRegions,
                        const ConSanTargetHooks &hooks);
  void passToWarpSpecialize(triton::FuncOp func, ValueType value,
                            RegionToValueMap &map, int &captureCounter,
                            int64_t &captureBytes);
  void createInWarpSpecialize(
      triton::FuncOp func, RegionToValueMap &map,
      std::function<ValueType(ImplicitLocOpBuilder &)> createFn);
};

} // namespace mlir::triton::instrument

#endif // TRITONINSTRUMENT_UTILITY_H
