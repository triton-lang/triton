#ifndef TRITON_ANALYSIS_MEMBAR_TMEMMODEL_H
#define TRITON_ANALYSIS_MEMBAR_TMEMMODEL_H

// Tensor-memory fields of OpModel (see Node in CFGBuilder.h).
// The earlier op's issue and the later op's boundary can require ordering
// even when the two ops access disjoint words.
//
// clang-format off
// cfg.nodes[i].effects               OpModel
// ├── arrivalMode                    ArrivalMode   Scalar | PerWarp | Either
// └── tensor                         TMemData
//     ├── accesses                   SmallVector<TMemAccess, 0>
//     │   └── [j]                    TMemAccess
//     │       ├── footprint          const BufferRegionFootprint*
//     │       ├── isWrite            bool                 True if the op may write
//     │       ├── mmaOperand         Type                 Pipelined accumulator or scale
//     │       ├── pipeline           Pipeline             None | Conditional | Unconditional
//     │       └── wordToWarp         const LinearLayout*  Issuing warp per word, if known
//     ├── issue                      TMemData::Issue      None | Native | Opaque
//     ├── boundary                   TMemData::Boundary   None | WaitAll | Publish | WaitNonLocal
//     ├── nonLocal                   bool                 Another role can access these words
//     └── observesPeer               bool                 Can observe a publication by a peer
// clang-format on
//
// For a native TMEM store followed by a load
//
// store.observe(load, rebound)        TMemData::Dependency
// ├── None     Disjoint words or pipelined accesses within one warp.
// ├── Warp     Same-warp reducing load. WaitStore suffices.
// └── Region   Warps may differ. WaitStore, release, synchronize and acquire.
//
// For a pipelined load(tile) followed by an unconditional store(tile),
// observe returns Covered if tile keeps the same binding and each word
// stays in the same warp. The load's walk stops at the store because
// the store's WaitStore also orders the load.
//
// For a nonlocal store followed by a release mbarrier arrival:
// Each warp executes WaitStore and a release fence. A scalar arrival needs
// bar.sync. For per-warp arrivals, bar.warp.sync joins each warp's lanes.
// Relaxed arrivals and waits require explicit fences for a TMEM handoff.

#include "triton/Analysis/BufferRegion.h"
#include <cstdint>
#include <memory>
#include <optional>

namespace mlir {
class ModuleOp;
class RankedTensorType;
namespace triton {
class LinearLayout;
}
} // namespace mlir

namespace mlir::triton::membar {

struct FixedSync;
enum class SyncKind;

struct TMemAccess {
  // Packed elements and reused allocations can touch the same 32-bit word.
  // A null footprint may overlap any word.
  const BufferRegionFootprint *footprint;
  // Overlapping accesses conflict when at least one writes.
  bool isWrite;
  // Only matching accumulator or scale layouts can use the MMA pipeline.
  Type mmaOperand;
  // Conditional transfers can be predicated off or optimized away. Only an
  // unconditional transfer can cover an earlier transfer's completion.
  enum class Pipeline : uint8_t { None, Conditional, Unconditional };
  Pipeline pipeline = Pipeline::None;
  // Compare issuers for each overlapping word to detect cross-warp handoffs.
  // Null means that a unique warp per word could not be proven.
  const LinearLayout *wordToWarp = nullptr;

  bool sameWarp(const TMemAccess &other, bool sameBinding) const;
  bool operator==(const TMemAccess &) const = default;
};

struct TMemData {
  enum class Issue : uint8_t {
    None,   // MMA and copies complete through their own mbarriers.
    Native, // TMEM loads and stores complete through tcgen05.wait.
    Opaque, // Inline asm may use multiple warps and descriptors.
  };
  enum class Boundary : uint8_t {
    None,
    // Each warp finishes its pending accesses to TMEM.
    WaitAll,
    // A role or cluster rendezvous can hand off completed transfers.
    Publish,
    // Order accesses that may cross regions before signaling peers.
    WaitNonLocal,
  };
  enum class Dependency { None, Warp, Region, Covered };

  // MMA and copies can still conflict with an earlier transfer.
  SmallVector<TMemAccess, 0> accesses;
  // Determines how to complete and publish this operation's accesses.
  Issue issue = Issue::None;
  // Handoffs can require ordering without touching the same words.
  Boundary boundary = Boundary::None;
  // Both native transfers and MMA/copy can consume a peer's publication.
  bool nonLocal = false;
  bool observesPeer = false;

  std::optional<SyncKind> firstAction() const;
  // Called only for a producer with a first action.
  Dependency observe(const TMemData &sink, bool rebound) const;
  bool operator==(const TMemData &) const = default;
};

bool usesTensorMemory(ModuleOp module);

// These target rules describe TMEM instruction effects and word ownership.
class TMemModel {
public:
  TMemModel(ModuleOp module, BufferRegionAnalysis &regions);
  ~TMemModel();
  TMemData describe(Operation *op, FixedSync &fixed,
                    ArrayRef<MemoryAccess> accesses);

private:
  const LinearLayout *getWordToWarp(RankedTensorType regTy,
                                    gpu::MemDescType memTy);
  bool isRegionLocal(const BufferRegionFootprint *footprint) const;

  // Footprints use module coordinates to capture overlap across calls.
  BufferRegionAnalysis &regions;
  // Each allocation's owning region, or null if its uses may cross regions.
  SmallVector<std::pair<const BufferRegionFootprint *, Region *>> allocations;
  // The register and descriptor types determine the warp map. Nodes borrow
  // it across insertions into this cache.
  DenseMap<std::pair<Type, Type>, std::unique_ptr<LinearLayout>> warpMaps;
};

} // namespace mlir::triton::membar

#endif // TRITON_ANALYSIS_MEMBAR_TMEMMODEL_H
