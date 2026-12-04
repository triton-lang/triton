#include "triton/Analysis/Membar/TmemModel.h"
#include "triton/Analysis/Membar/CFGBuilder.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/TensorMemoryUtils.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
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

bool TMemAccess::sameWarp(const TMemAccess &other) const {
  if (!wordToWarp || !other.wordToWarp)
    return false;
  // Both transfers in the placement graph execute in the same warp role.
  for (const auto &a : footprint->regionInfo.views)
    for (const auto &b : other.footprint->regionInfo.views) {
      assert(a.allocationFrame && a.allocationFrame == b.allocationFrame &&
             "TMEM allocations share a module frame");
      assert(!a.affineCTAOffset && !b.affineCTAOffset &&
             "TMEM views do not shift CTA coordinates");
      if (a.region.baseOffset == b.region.baseOffset &&
          *wordToWarp == *other.wordToWarp)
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

bool TMemAccess::pipelinesWith(const TMemAccess &next) const {
  // PTX 9.7.18.6.2 orders st -> ld, ld -> st and st -> st in one warp.
  return pipeline != Pipeline::None && next.pipeline != Pipeline::None &&
         (isWrite || next.isWrite);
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

namespace {

static bool isTensorMemory(Value value) {
  auto memDescType = dyn_cast<gpu::MemDescType>(value.getType());
  return memDescType &&
         isa<TensorMemorySpaceAttr>(memDescType.getMemorySpace());
}

static TMemData::Boundary getTMemBoundary(Operation *op) {
  using Boundary = TMemData::Boundary;
  // Assumptions do not publish pending TMEM accesses.
  if (isa<LLVM::AssumeOp>(op))
    return Boundary::None;
  // Keep transfers pending across warp and CTA barriers, mbarrier waits,
  // and counter initialization or invalidation.
  if (isa<gpu::BarrierOp, WaitBarrierOp, InitBarrierOp, InvalBarrierOp>(op))
    return Boundary::None;
  // Roles have separate CFGs. Complete transfers before launch and join.
  if (isa<gpu::WarpSpecializeOp, gpu::WarpYieldOp, gpu::WarpReturnOp>(op))
    return Boundary::WaitAll;
  // A following 2CTA MMA needs completion before the cluster rendezvous.
  if (auto barrier = dyn_cast<ClusterBarrierOp>(op))
    return barrier.getRelaxed() ? Boundary::None : Boundary::WaitAll;
  if (auto atomic = dyn_cast<AtomicOpInterface>(op))
    if (atomic.getMemSemantic() == MemSemantic::RELEASE ||
        atomic.getMemSemantic() == MemSemantic::ACQUIRE_RELEASE)
      return Boundary::WaitNonLocal;
  if (auto barrier = dyn_cast<gpu::MBarrierOpInterface>(op))
    return barrier.getBarriers().empty() ? Boundary::None
                                         : Boundary::WaitNonLocal;
  // Global loads and prefetches do not publish earlier TMEM accesses.
  if (isa<triton::LoadOp, PrefetchBulkOp>(op))
    return Boundary::None;
  // Shared-memory fences and copy-group waits do not publish TMEM accesses.
  if (isa<FenceAsyncSharedOp, FenceMBarrierInitReleaseClusterOp,
          gpu::AsyncCommitGroupOp, gpu::AsyncWaitOp, TMAStoreWaitOp>(op))
    return Boundary::None;

  auto memory = dyn_cast<MemoryEffectOpInterface>(op);
  if (!memory)
    return Boundary::WaitNonLocal;
  SmallVector<MemoryEffects::EffectInstance> effects;
  memory.getEffects(effects);
  // Opaque effects can hide synchronization in inline assembly or externs.
  bool publishes = llvm::any_of(effects, [](const auto &effect) {
    return isa<SideEffects::DefaultResource>(effect.getResource());
  });
  return publishes ? Boundary::WaitNonLocal : Boundary::None;
}

} // namespace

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

TMemData TMemModel::describe(Operation *op, FixedSync &fixed,
                             ArrayRef<MemoryAccess> accesses) {
  // A verified scalar callback cannot access or publish TMEM.
  if (isa<MapElementwiseOp>(op))
    return {};
  if (auto wait = dyn_cast<TMEMWaitOp>(op)) {
    SyncKind kind = wait.getKind() == TMEMWaitKind::LOAD ? SyncKind::WaitLoad
                                                         : SyncKind::WaitStore;
    fixed.after |= coverage(kind);
    return {};
  }
  TMemData data;
  data.boundary = getTMemBoundary(op);
  for (const MemoryAccess &access : accesses)
    if (isTensorMemory(access.value))
      data.accesses.push_back(
          {regions.getFootprint(access.value), access.isWrite});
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

TMemData::Scope TMemData::observe(const TMemData &sink, State &state) const {
  Scope required = Scope::None;
  if (state != State::Covered) {
    if (sink.boundary == Boundary::WaitNonLocal && issue != Issue::RegionLocal)
      return Scope::Region;
    if (sink.boundary == Boundary::WaitAll && issue != Issue::Opaque)
      required = Scope::Warp;
  }
  // A later issue with the same publication obligations can cover this
  // one if it orders every access. Direct hazards still need checking.
  bool coversAll = state == State::Pending && issue == sink.issue;
  for (const auto &a : accesses) {
    bool covered = false;
    for (const auto &b : sink.accesses) {
      bool conflict = a.isWrite || b.isWrite;
      bool pipeline = a.pipelinesWith(b);
      if ((!conflict && !pipeline) || !mayOverlap(a.footprint, b.footprint))
        continue;
      if (!a.sameWarp(b)) {
        if (conflict)
          return Scope::Region;
      } else if (pipeline) {
        // getFootprint gives each SSA descriptor a distinct identity.
        covered |= b.pipeline == TMemAccess::Pipeline::Unconditional &&
                   a.footprint == b.footprint;
      } else {
        required = Scope::Warp;
      }
    }
    coversAll &= covered;
  }
  if (coversAll)
    state = State::Covered;
  return required;
}

} // namespace mlir::triton::membar
