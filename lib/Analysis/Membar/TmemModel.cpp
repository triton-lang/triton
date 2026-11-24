#include "triton/Analysis/Membar/TmemModel.h"
#include "triton/Analysis/Membar/CFGBuilder.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/TensorMemoryUtils.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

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
  if (!footprint)
    return false;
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
          (wordToWarp == other.wordToWarp || *wordToWarp == *other.wordToWarp))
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
  if (!regTy.getEncoding())
    return nullptr;
  auto [it, inserted] = warpMaps.try_emplace({regTy, memTy});
  if (!inserted)
    return it->second.get();
  auto layout = computeTMemLdStLayout(regTy, memTy);
  assert(succeeded(layout) && "TMEM layout must have been verified");
  auto *ctx = regTy.getContext();
  auto warp = StringAttr::get(ctx, "warp");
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
  auto accesses = layout->compose(toWords);

  // Complete the image after the real inputs so the inverse prefers them.
  auto padding = StringAttr::get(ctx, "padding");
  auto completion = LinearLayout::identity1D(rows, padding, row) *
                    LinearLayout::identity1D(cols, padding, col);
  auto padded = accesses.concatIns(completion);
  assert(padded.getTotalInDimSizeLog2() + padded.getTotalOutDimSizeLog2() <=
             64 &&
         "TMEM ownership inverse must fit in a 64-column matrix");
  auto warps = padded.pseudoinvert().sublayout({row, col}, {warp});
  // A non-surjective inverse hides other warps accessing the same word.
  // TMEM waits only order accesses within their issuing warp.
  if (!warps.isSurjective())
    return nullptr;
  it->second = std::make_unique<LinearLayout>(std::move(warps));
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
  // An acquire does not publish earlier TMEM accesses. Keep them pending.
  if (isa<WaitBarrierOp>(op))
    return Boundary::None;
  // Defer completion at CTA barriers until a hazard or boundary needs it.
  // Complete each warp's accesses before its rendezvous, retaining
  // dependencies on other warps for later hazards and publications.
  if (auto barrier = dyn_cast<gpu::BarrierOp>(op))
    return barrier.isWarp() ? Boundary::WaitAll : Boundary::None;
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
  if (auto barrier = dyn_cast<gpu::MBarrierOpInterface>(op)) {
    if (isa<InitBarrierOp, InvalBarrierOp>(op))
      return Boundary::WaitAll;
    return barrier.getBarriers().empty() ? Boundary::None
                                         : Boundary::WaitNonLocal;
  }
  // Global loads and prefetches do not publish earlier TMEM accesses.
  if (isa<triton::LoadOp, PrefetchBulkOp>(op))
    return Boundary::None;
  // Shared-memory fences and copy-group waits do not publish TMEM accesses.
  if (isa<FenceAsyncSharedOp, FenceMBarrierInitReleaseClusterOp,
          gpu::AsyncCommitGroupOp, gpu::AsyncWaitOp, TMAStoreWaitOp>(op))
    return Boundary::None;

  auto memory = dyn_cast<MemoryEffectOpInterface>(op);
  if (!memory)
    return isMemoryEffectFree(op) ? Boundary::None : Boundary::WaitNonLocal;
  SmallVector<MemoryEffects::EffectInstance> effects;
  memory.getEffects(effects);
  // Opaque effects can hide synchronization in inline assembly or externs.
  bool publishes = llvm::any_of(effects, [](const auto &effect) {
    return !effect.getValue() &&
           isa<SideEffects::DefaultResource>(effect.getResource());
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

  RankedTensorType regTy;
  if (auto load = dyn_cast<TMEMLoadOp>(op))
    regTy = load.getType();
  else if (auto store = dyn_cast<TMEMStoreOp>(op))
    regTy = store.getSrc().getType();
  else if (auto alloc = dyn_cast<TMEMAllocOp>(op))
    regTy = alloc.getSrc().getType();
  else {
    data.issue = TMemData::Issue::Opaque;
    return data;
  }
  auto &access = llvm::getSingleElement(data.accesses);
  auto memTy =
      cast<gpu::MemDescType>(llvm::getSingleElement(accesses).value.getType());
  if (access.footprint)
    access.wordToWarp = getWordToWarp(regTy, memTy);
  data.issue = isRegionLocal(access.footprint)
                   ? TMemData::Issue::RegionLocal
                   : TMemData::Issue::MayCrossRegions;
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

TMemData::Scope TMemData::observe(const TMemData &sink) const {
  if (issue == Issue::None)
    return Scope::None;
  // A scalar release needs the completion of all participating warps.
  if (sink.boundary == Boundary::WaitNonLocal && issue != Issue::RegionLocal)
    return Scope::Region;
  for (const auto &a : accesses)
    for (const auto &b : sink.accesses)
      if ((a.isWrite || b.isWrite) && mayOverlap(a.footprint, b.footprint)) {
        // Only native transfers have warp maps and each names one descriptor.
        return a.sameWarp(b) ? Scope::Warp : Scope::Region;
      }
  if (sink.boundary == Boundary::WaitAll && isTransfer())
    return Scope::Warp;
  return Scope::None;
}

} // namespace mlir::triton::membar
