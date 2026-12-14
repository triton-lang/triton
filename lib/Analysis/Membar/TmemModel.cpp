#include "triton/Analysis/Membar/TmemModel.h"
#include "triton/Analysis/Membar/CFGBuilder.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/TensorMemoryUtils.h"

#include "mlir/IR/Matchers.h"

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::nvidia_gpu;

namespace mlir::triton::membar {

TMemModel::TMemModel(ModuleOp module, BufferRegionAnalysis &regions)
    : regions(regions) {
  module.walk([&](TMEMAllocOp alloc) {
    Value root = alloc.getResult();
    // A noinline function can execute in more than one warp role.
    Region *owner = isKernel(alloc->getParentOfType<FunctionOpInterface>()) &&
                            hasRegionLocalUses(root)
                        ? alloc->getParentRegion()
                        : nullptr;
    allocations.emplace_back(regions.getFootprint(root), owner);
  });
}

bool TMemModel::isRegionLocal(const BufferRegionFootprint *footprint) const {
  // Every allocation that may reuse these words must have the same owner.
  Region *region =
      footprint->regionInfo.views.begin()->allocation->getParentRegion();
  return llvm::none_of(allocations, [&](const auto &allocation) {
    auto [other, owner] = allocation;
    return owner != region && mayOverlap(footprint, other);
  });
}

TMemModel::~TMemModel() = default;

static uint32_t getWarp(const LinearLayout &wordToWarp, uint32_t address) {
  auto dims = llvm::to_vector<2>(wordToWarp.getInDimNames());
  return wordToWarp
      .apply({{dims[0], int32_t(address >> 16)},
              {dims[1], int32_t(address & 0xffff)}})
      .front()
      .second;
}

bool TMemAccess::sameWarp(const TMemAccess &other, bool sameBinding) const {
  if (!wordToWarp || !other.wordToWarp)
    return false;
  // One SSA binding selects the same origin for both transfers.
  bool sameMap = *wordToWarp == *other.wordToWarp;
  if (sameBinding && sameMap)
    return true;
  // Both transfers in the placement graph execute in the same warp role.
  for (const auto &a : footprint->regionInfo.views)
    for (const auto &b : other.footprint->regionInfo.views) {
      assert(a.allocationFrame && a.allocationFrame == b.allocationFrame &&
             "TMEM allocations share a module frame");
      assert(!a.affineCTAOffset && !b.affineCTAOffset &&
             "TMEM views do not shift CTA coordinates");
      if (sameMap && a.region.baseOffset == b.region.baseOffset)
        continue;
      for (const auto &[cta, addresses] : a.region.ctaAddresses)
        for (const auto &[otherCTA, otherAddresses] : b.region.ctaAddresses) {
          if (cta != otherCTA)
            continue;
          auto overlap = addresses.intersection(otherAddresses);
          // Descriptor offsets use integer addition.
          for (uint32_t address : overlap) {
            if (getWarp(*wordToWarp, address - a.region.baseOffset) !=
                getWarp(*other.wordToWarp, address - b.region.baseOffset))
              return false;
          }
        }
    }
  return true;
}

const LinearLayout *TMemModel::getWordToWarp(RankedTensorType regTy,
                                             gpu::MemDescType memTy) {
  auto [it, inserted] = warpMaps.try_emplace({regTy, memTy});
  if (!inserted)
    return it->second.get();
  auto layout = computeTMemLdStLayout(regTy, memTy);
  assert(succeeded(layout) && "TMEM layout must have been verified");
  auto *ctx = regTy.getContext();
  auto row = StringAttr::get(ctx, "row");
  auto col = StringAttr::get(ctx, "col");

  // Match the footprint's 32-bit words. Packed elements may share a word.
  unsigned bitwidth = memTy.getElementTypeBitWidth();
  unsigned elementsPerWord = 32 / bitwidth;
  auto rows = layout->getOutDimSize(row);
  auto cols = layout->getOutDimSize(col) / elementsPerWord;
  auto toWords = LinearLayout::identity1D(rows, row, row) *
                 LinearLayout::zeros1D(elementsPerWord, col, col) *
                 LinearLayout::identity1D(cols, col, col);
  auto owners = getWarpOwners(layout->compose(toWords));
  if (owners)
    it->second = std::make_unique<LinearLayout>(std::move(*owners));
  return it->second.get();
}

static bool isTensorMemory(Value value) {
  auto memDescType = dyn_cast<gpu::MemDescType>(value.getType());
  return memDescType &&
         isa<TensorMemorySpaceAttr>(memDescType.getMemorySpace());
}

bool usesTensorMemory(ModuleOp module) {
  if (auto size = module->getAttrOfType<IntegerAttr>("ttg.tensor_memory_size"))
    return size.getInt() != 0;
  // Standalone Membar can run before allocation attaches the module size.
  return module
      .walk([](Operation *op) {
        bool usesTMEM = isa<TMEMAllocOp>(op) ||
                        llvm::any_of(op->getOperands(), isTensorMemory);
        return usesTMEM ? WalkResult::interrupt() : WalkResult::advance();
      })
      .wasInterrupted();
}

// PTX 9.7.18.6.2 pipelines same-warp accesses to accumulators and scales.
// A merged A read and accumulator write still needs separate ordering.
static Type getMMAOperandType(Operation *op, Value value) {
  auto type = cast<gpu::MemDescType>(value.getType());
  if (isa<TensorMemoryScalesEncodingAttr>(type.getEncoding()) &&
      isa<TMEMCopyOp, TCGen5MMAScaledOp>(op))
    return type;
  if (auto mma = dyn_cast<MMAv5OpInterface>(op);
      mma && value == mma.getAccumulator() && value != mma.getA())
    return type;
  return {};
}

TMemData TMemModel::describe(Operation *op, FixedSync &fixed,
                             ArrayRef<MemoryAccess> accesses) {
  // A wait observes a phase. Its dependencies only keep allocations live.
  // All other SharedKind::Barrier accesses can signal a peer.
  if (isa<WaitBarrierOp>(op))
    return {};
  if (auto wait = dyn_cast<TMEMWaitOp>(op)) {
    SyncKind kind = wait.getKind() == TMEMWaitKind::LOAD ? SyncKind::WaitLoad
                                                         : SyncKind::WaitStore;
    fixed.after |= coverage(kind);
    return {};
  }
  using Boundary = TMemData::Boundary;
  TMemData data;
  // Each warp role has its own CFG. Finish transfers before launch and join.
  // A paired MMA can read the peer's TMEM after a strong cluster barrier.
  // Ordinary CTA barriers, shared-memory fences and copy-group waits can
  // leave TMEM transfers pending until a conflict or publication.
  auto cluster = dyn_cast<ClusterBarrierOp>(op);
  auto atomic = dyn_cast<AtomicOpInterface>(op);
  if (isa<gpu::WarpSpecializeOp, gpu::WarpYieldOp, gpu::WarpReturnOp>(op) ||
      (cluster && !cluster.getRelaxed()))
    data.boundary = Boundary::WaitAll;
  else if (isOpaqueCall(op) ||
           (atomic &&
            (atomic.getMemSemantic() == MemSemantic::RELEASE ||
             atomic.getMemSemantic() == MemSemantic::ACQUIRE_RELEASE)))
    data.boundary = Boundary::WaitNonLocal;
  for (const MemoryAccess &access : accesses)
    if (access.isShared(gpu::SharedKind::Barrier))
      data.boundary = Boundary::WaitNonLocal;
    else if (!access.isShared())
      data.accesses.push_back({regions.getFootprint(access.value),
                               access.isWrite,
                               getMMAOperandType(op, access.value)});
  if (data.accesses.empty() || isa<MMAv5OpInterface, TMEMCopyOp>(op))
    return data;

  using Pipeline = TMemAccess::Pipeline;
  Pipeline pipeline;
  RankedTensorType regTy;
  if (auto load = dyn_cast<TMEMLoadOp>(op)) {
    regTy = load.getType();
    // A later optimization can remove a dead load, even in ptxas.
    pipeline = load.getRedOp() ? Pipeline::None : Pipeline::Conditional;
  } else if (auto store = dyn_cast<TMEMStoreOp>(op)) {
    regTy = store.getSrc().getType();
    pipeline = matchPattern(store.getPred(), m_One()) ? Pipeline::Unconditional
                                                      : Pipeline::Conditional;
  } else if (auto alloc = dyn_cast<TMEMAllocOp>(op)) {
    regTy = alloc.getSrc().getType();
    pipeline = Pipeline::Unconditional;
  } else {
    data.issue = TMemData::Issue::Opaque;
    return data;
  }
  auto &access = llvm::getSingleElement(data.accesses);
  data.issue = TMemData::Issue::MayCrossRegions;
  access.pipeline = pipeline;
  if (access.footprint) {
    auto memTy = cast<gpu::MemDescType>(
        llvm::getSingleElement(accesses).value.getType());
    access.wordToWarp = getWordToWarp(regTy, memTy);
    if (isRegionLocal(access.footprint))
      data.issue = TMemData::Issue::RegionLocal;
  }
  return data;
}

std::optional<SyncKind> TMemData::firstAction() const {
  if (issue == Issue::None)
    return std::nullopt;
  if (issue == Issue::Opaque)
    return SyncKind::RegionBarrier;
  return llvm::getSingleElement(accesses).isWrite ? SyncKind::WaitStore
                                                  : SyncKind::WaitLoad;
}

TMemData::Dependency TMemData::observe(const TMemData &sink,
                                       bool rebound) const {
  if (sink.boundary == Boundary::WaitNonLocal && issue != Issue::RegionLocal)
    return Dependency::Region;
  if (sink.boundary == Boundary::WaitAll && issue != Issue::Opaque)
    return Dependency::Warp;
  using Pipeline = TMemAccess::Pipeline;
  for (const auto &a : accesses)
    for (const auto &b : sink.accesses) {
      if (!a.hasStorageHazard(b))
        continue;
      // getFootprint gives each SSA descriptor a distinct identity when its
      // geometry is known. A backedge or call can rebind it to another view.
      bool sameBinding = !rebound && a.footprint == b.footprint;
      if (!a.sameWarp(b, sameBinding))
        return Dependency::Region;
      // Only native, single-descriptor transfers have a warp map.
      // PTX 9.7.18.6.2 orders st -> ld, ld -> st and st -> st in one warp.
      if (a.pipeline == Pipeline::None || b.pipeline == Pipeline::None)
        return Dependency::Warp;
      // An unconditional store to the same binding overwrites every word in
      // its issuing warp. Ordering that store covers both publication and
      // later conflicts, even if the descriptor is rebound afterwards.
      if (sameBinding && b.pipeline == Pipeline::Unconditional)
        return Dependency::Covered;
    }
  return Dependency::None;
}

} // namespace mlir::triton::membar
