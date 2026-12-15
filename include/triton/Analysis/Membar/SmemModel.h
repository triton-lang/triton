#ifndef TRITON_ANALYSIS_MEMBAR_SMEMMODEL_H
#define TRITON_ANALYSIS_MEMBAR_SMEMMODEL_H

// Shared-memory fields of OpModel (see Node in CFGBuilder.h).
// Compare the earlier access's exit with the later access's entry for storage
// hazards. For thread ordering, intersect the earlier pending mask with
// the later joins mask.
//
// cfg.nodes[i].effects               OpModel
// ├── arrivalMode                    ArrivalMode   Scalar | PerWarp | Either
// │                                                Either lets placement choose
// └── shared                         SMemData
//     ├── accesses                   SmallVector<SMemAccess, 0>
//     │   └── [j]                    SMemAccess
//     │       ├── entry              Kind          Exposed to earlier ops
//     │       │                                    Read | Write
//     │       ├── exit               Kind          Exposed to later ops
//     │       │                                    None | Read | Write
//     │       ├── isMBarrier         bool          Mbarrier protocol access
//     │       ├── isMMAOperandA      bool          Covered by early A release
//     │       ├── completion         Completion    How the access finishes
//     │       ├── warpLayout         const SMemWarpLayout*  Warp per element
//     │       ├── issuer             Operation*    Op that issued this access
//     │       ├── footprint          const BufferRegionFootprint*
//     │       │                      Possible bytes and CTAs, including padding
//     │       └── relative           RelativeAddress
//     │           ├── index          const BufferIndexExpr*
//     │           │                  Slot, e.g. (p + 1) % 3
//     │           └── subslice       const Subslice*
//     │               ├── source     mlir::Value        Descriptor being sliced
//     │               ├── offsets    ArrayRef<int32_t>  First element per axis
//     │               └── shape      ArrayRef<int64_t>  Element count per axis
//     └── threads                    ThreadEffects
//         ├── pending                uint8_t       Effects left pending at exit
//         └── joins                  uint8_t       Earlier effects to order
//
// Relative coordinates can prove disjointness within one SSA binding.
// A null index or subslice disables only that proof.
// ThreadEffects combines issuer masks (Thread0, WarpLeaders, Warp0Leader)
// with SharedCompletion, GlobalCompletion and PeerWait.

#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/BufferIndexAnalysis.h"
#include "triton/Analysis/BufferRegion.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Tools/LinearLayout.h"
#include "llvm/ADT/Hashing.h"
#include <compare>
#include <cstdint>
#include <functional>
#include <memory>

namespace mlir {

namespace triton::membar {

// A source can require a rendezvous independently of storage overlap.
// Summaries union the effects on each side of an operation.
struct ThreadEffects {
  enum : uint8_t {
    // Each participant in a release publishes its own earlier work.
    // Thread and warp numbers are relative to the executing partition.
    // The elected lane of warp zero can differ from thread zero.
    Thread0 = 1 << 0,
    WarpLeaders = Thread0 | (1 << 1), // Lane zero of every warp.
    Warp0Leader = 1 << 2,             // Elected lane of the first warp.
    // Use all issuer bits when the issuing lanes are unknown.
    AnyIssuer = WarpLeaders | Warp0Leader,
    SharedCompletion = 1 << 3, // Join before shared accesses and global writes.
    GlobalCompletion = 1 << 4, // Join before global accesses and kernel exit.
    Completions = SharedCompletion | GlobalCompletion,
    PeerWait = 1 << 5,   // A peer notification can advance the counter phase.
    PeerInit = 1 << 6,   // Publish the hardware counter before a peer signal.
    ShadowInit = 1 << 7, // Publish GSan's global shadow before a peer arrival.
  };

  // Effects left pending when the operation exits.
  uint8_t pending = 0;
  // Earlier effects that require a rendezvous before this operation.
  // Only a publication adds issuer bits to this mask.
  // FixedSync records the barriers the operation itself provides.
  uint8_t joins = 0;

  void merge(ThreadEffects other) {
    pending |= other.pending;
    joins |= other.joins;
  }
  bool operator==(const ThreadEffects &) const = default;
};

struct SMemAccess;

} // namespace triton::membar

/// Exempt overlapping accesses that commute or are already ordered. The
/// exemption must hold even across a backedge or call entry.
using MembarFilterFn =
    std::function<bool(const triton::membar::SMemAccess &,
                       const triton::membar::SMemAccess &, Allocation &)>;

namespace triton::membar {

struct FixedSync;

struct SMemWarpLayout {
  Type descriptor;
  LinearLayout elementToWarp;
};

struct SMemAccess {
  // A write subsumes a read of the same bytes for hazard detection.
  enum Kind : uint8_t { None, Read, Write };
  // Exposed to predecessors and successors respectively. An internal
  // rendezvous separates the first scratch write from the final read.
  Kind entry, exit;
  // Scratch can be local at entry and read by peers at exit.
  bool entryCrossCTA = false;
  bool exitCrossCTA = false;
  // A transfer can signal a counter and access a separate payload.
  bool isMBarrier = false;
  // An early tcgen05 commit completes only the shared reads of A.
  bool isMMAOperandA = false;
  // How the access finishes, independently of whether it touches a counter.
  enum class Completion : uint8_t { Synchronous, MBarrier, OtherAsync };
  Completion completion = Completion::Synchronous;
  // A synchronous access can have a unique issuing warp for each element.
  const SMemWarpLayout *warpLayout = nullptr;
  // Null for implicit scratch, which is synchronous.
  Operation *issuer = nullptr;
  // The footprint covers every possible origin across loop iterations,
  // retaining the memory space, CTA, partition, subview and padding.
  // BufferRegionAnalysis outlives the accesses that borrow it. A null
  // footprint imposes no restriction on physical overlap.
  const BufferRegionFootprint *footprint = nullptr;
  // Relative slot and subslice coordinates are valid in one SSA binding.
  RelativeAddress relative;

  // The caller supplies physical storage in its own coordinate system.
  static SMemAccess fromDescriptor(Operation *op, const MemoryAccess &effect,
                                   RelativeAddress relative);
  bool sameWarp(const SMemAccess &sink, bool rebound) const;
  bool hasStorageHazard(const SMemAccess &sink, ViewFilter filter = {},
                        Operation *sourceAllocation = nullptr) const;
  bool conflicts(const SMemAccess &sink, const MembarFilterFn &filter,
                 Allocation &allocation, bool rebound) const;
  auto operator<=>(const SMemAccess &) const = default;
};

struct SMemData {
  // Shared bytes the operation reads or writes, including implicit scratch.
  SmallVector<SMemAccess, 0> accesses;
  // What the issuing threads leave pending and what earlier work they need
  // to observe.
  ThreadEffects threads;

  // Keep even uninitialized local_alloc nodes to detect new lifetimes.
  bool allocates = false;
  // An ordinary arrival may wake another warp role or CTA.
  bool peerArrival = false;
  // GSan publishes the matching counter's global shadow.
  const BufferRegionFootprint *shadowCounter = nullptr;

  bool operator==(const SMemData &) const = default;
};

// A notification can target a peer through the op's routing or the layout
// of the particular counter it signals.
bool mayCrossCTABarrier(gpu::MBarrierOpInterface op, Value barrier);
bool mayCrossCTA(Operation *op, const MemoryAccess &access);
bool hasRegionLocalUses(Value root);
bool isOpaqueCall(Operation *op);

// Memory spaces in which this operation can observe pending completions.
uint8_t joinedCompletions(Operation *op);

// Which pipeline receives new work from this op. Standalone commits and
// waits refer to earlier work and return None.
enum class AsyncPipeline {
  None,
  MBarrierTx, // TMA loads, st.async and CLC decrement the mbarrier byte count.
  TCGen5,     // MMA and TMEM copies.
  CpAsync,    // Global-to-shared copies issued by cp.async.
  BulkStore,  // TMA and bulk stores share the same async group queue.
  WGMMA,
};
AsyncPipeline getAsyncPipeline(Operation *op);

/// Describes shared-memory accesses and synchronization for one operation.
class SMemModel {
public:
  enum class Mode { AllEffects, SynchronizationOnly, Cluster };

  SMemModel(Allocation &allocation, BufferRegionAnalysis &regions, Mode mode)
      : allocation(allocation), regions(regions), mode(mode),
        bufferIndexAnalysis(
            cast<FunctionOpInterface>(allocation.getOperation())) {}

  /// Describe one operation with each footprint in its allocation frame.
  /// SynchronizationOnly records fixed barriers, including scratch rendezvous.
  SMemData describe(Operation *op, FixedSync &fixed,
                    ArrayRef<MemoryAccess> accesses);
  const BufferIndexAnalysis &getBufferIndexAnalysis() const {
    return bufferIndexAnalysis;
  }

private:
  const SMemWarpLayout *getWarpLayout(Operation *op);
  bool isRegionLocal(Value value);
  bool mayNotifyPeer(Operation *op, ArrayRef<MemoryAccess> accesses);
  ThreadEffects getThreadEffects(Operation *op, bool hasScratch,
                                 ArrayRef<MemoryAccess> accesses);

  // Scratch belongs to the function. Descriptor footprints are module-wide.
  Allocation &allocation;
  BufferRegionAnalysis &regions;
  // Standalone TMEM placement only needs the fixed synchronization stages.
  Mode mode;
  // Owns the slot expressions and subslice records borrowed by this
  // function's nodes.
  BufferIndexAnalysis bufferIndexAnalysis;
  // A counter confined to this region cannot advance a peer's phase.
  DenseMap<Value, bool> regionLocalAllocations;

  struct LocalLoadStoreInfo {
    static unsigned getHashValue(const gpu::LocalLoadStore &transfer) {
      return llvm::hash_combine(transfer.memTy, transfer.regTy,
                                transfer.isStore);
    }
    static bool isEqual(const gpu::LocalLoadStore &a,
                        const gpu::LocalLoadStore &b) {
      return a == b;
    }
  };
  DenseMap<gpu::LocalLoadStore, std::unique_ptr<SMemWarpLayout>,
           LocalLoadStoreInfo>
      warpLayouts;
};

} // namespace triton::membar

} // namespace mlir

#endif // TRITON_ANALYSIS_MEMBAR_SMEMMODEL_H
