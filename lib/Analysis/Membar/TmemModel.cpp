#include "triton/Analysis/Membar/TmemModel.h"
#include "triton/Analysis/Membar/CFGBuilder.h"
#include "triton/Analysis/Membar/Dependencies.h"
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

// PTX 9.7.18.6.2. A read of A cannot use the accumulator's D -> C
// pipeline, even when the two operands use the same descriptor.
static Type getPipelinedOperand(Operation *op, Value value) {
  auto type = cast<gpu::MemDescType>(value.getType());
  if (isa<TensorMemoryScalesEncodingAttr>(type.getEncoding()) &&
      isa<TMEMCopyOp, TCGen5MMAScaledOp>(op))
    return type;
  auto mma = dyn_cast<MMAv5OpInterface>(op);
  if (mma && value == mma.getAccumulator() && value != mma.getA())
    return type;
  return {};
}

// A successful primary-phase poll observes the same completion as a
// blocking wait. The consumer can be on the exit path of a polling loop.
static Value getWaitBarrier(Operation *op) {
  if (auto wait = dyn_cast<WaitBarrierOp>(op))
    return wait.getAlloc();
  if (auto poll = dyn_cast<BarrierTestWaitReportOp>(op))
    return poll.getAlloc();
  return {};
}

TMemData TMemModel::describe(Operation *op, FixedSync &fixed,
                             ArrayRef<MemoryAccess> accesses) {
  // Relaxed mbarriers only track phase progress. The caller supplies any
  // TMEM fences. Wait dependencies only keep allocations live.
  if (auto wait = dyn_cast<WaitBarrierOp>(op);
      wait && wait.getSem() == MemSemantic::RELAXED)
    return {};
  if (auto arrive = dyn_cast<ArriveBarrierOp>(op);
      arrive && arrive.getSem() == MemSemantic::RELAXED)
    return {};
  if (getWaitBarrier(op))
    return {.observesPeer = true};
  if (auto wait = dyn_cast<TMEMWaitOp>(op)) {
    SyncKind kind = wait.getKind() == TMEMWaitKind::LOAD ? SyncKind::WaitLoad
                                                         : SyncKind::WaitStore;
    fixed.after |= coverage(kind);
    return {};
  }
  using Boundary = TMemData::Boundary;
  TMemData data;
  if (auto fence = dyn_cast<TCGen5FenceOp>(op)) {
    fixed.after |=
        bit(fence.getBefore() ? SyncKind::TMemRelease : SyncKind::TMemAcquire);
    // Complete pending native loads and stores before a publishing
    // fence. A warp-local drain neither joins warps nor completes MMA.
    if (fence.getBefore())
      data.boundary = Boundary::WaitAll;
    return data;
  }
  // Each warp role has its own CFG. Finish transfers before launch and join.
  // A paired MMA can read the peer's TMEM after a strong cluster barrier.
  // Ordinary CTA barriers, shared-memory fences and copy-group waits can
  // leave TMEM transfers pending until a conflict or publication.
  auto cluster = dyn_cast<ClusterBarrierOp>(op);
  auto atomic = dyn_cast<AtomicOpInterface>(op);
  if (isa<gpu::WarpSpecializeOp, gpu::WarpYieldOp, gpu::WarpReturnOp>(op) ||
      (cluster && !cluster.getRelaxed())) {
    data.boundary = Boundary::Publish;
    data.observesPeer = isa<gpu::WarpSpecializeOp, ClusterBarrierOp>(op);
  } else if (atomic) {
    auto sem = atomic.getMemSemantic();
    data.observesPeer =
        sem == MemSemantic::ACQUIRE || sem == MemSemantic::ACQUIRE_RELEASE;
    if (sem == MemSemantic::RELEASE || sem == MemSemantic::ACQUIRE_RELEASE)
      data.boundary = Boundary::WaitNonLocal;
  } else if (isOpaqueCall(op)) {
    data.boundary = Boundary::WaitNonLocal;
  }
  for (const MemoryAccess &access : accesses)
    if (access.isShared(gpu::SharedKind::Barrier))
      data.boundary = Boundary::WaitNonLocal;
    else if (!access.isShared())
      data.accesses.push_back({regions.getFootprint(access.value),
                               access.isWrite,
                               getPipelinedOperand(op, access.value)});
  if (data.accesses.empty())
    return data;
  data.nonLocal = llvm::any_of(data.accesses, [&](const TMemAccess &access) {
    return !access.footprint || !isRegionLocal(access.footprint);
  });
  if (isa<MMAv5OpInterface, TMEMCopyOp>(op))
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
    data.nonLocal = true;
    return data;
  }
  auto &access = llvm::getSingleElement(data.accesses);
  data.issue = TMemData::Issue::Native;
  access.pipeline = pipeline;
  if (access.footprint) {
    auto memTy = cast<gpu::MemDescType>(
        llvm::getSingleElement(accesses).value.getType());
    access.wordToWarp = getWordToWarp(regTy, memTy);
  }
  return data;
}

std::optional<SyncKind> TMemData::firstAction() const {
  if (issue == Issue::None)
    return std::nullopt;
  // Assembly completes its own async instructions. Its first compiler-side
  // action for a handoff is the release itself, without a native ld/st wait.
  if (issue == Issue::Opaque)
    return SyncKind::TMemRelease;
  return llvm::getSingleElement(accesses).isWrite ? SyncKind::WaitStore
                                                  : SyncKind::WaitLoad;
}

TMemData::Dependency TMemData::observe(const TMemData &sink,
                                       bool rebound) const {
  if (sink.boundary == Boundary::WaitNonLocal && nonLocal)
    return Dependency::Region;
  if (sink.boundary == Boundary::Publish ||
      (sink.boundary == Boundary::WaitAll && issue == Issue::Native))
    return Dependency::Warp;
  using Pipeline = TMemAccess::Pipeline;
  for (const auto &a : accesses)
    for (const auto &b : sink.accesses) {
      if ((!a.isWrite && !b.isWrite) || !mayOverlap(a.footprint, b.footprint))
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

namespace {

// Two copies do not pipeline with one another. An intervening MMA connects
// the two pipelines only for the scale words it is guaranteed to read.
bool hasFullScaleRead(TMEMCopyOp copy, Operation *overwrite) {
  auto scales = copy.getDst();
  for (Operation *user : scales.getUsers()) {
    auto mma = dyn_cast<TCGen5MMAScaledOp>(user);
    if (!mma || user->getBlock() != copy->getBlock() ||
        !copy->isBeforeInBlock(user) || !matchPattern(mma.getPred(), m_One()))
      continue;
    // A path leaving the block (including a backedge) passes the read.
    if (overwrite->getBlock() == copy->getBlock() &&
        copy->isBeforeInBlock(overwrite) && !user->isBeforeInBlock(overwrite))
      continue;
    auto shape = gpu::getShapePerCTA(scales.getType());
    auto mn = gpu::getShapePerCTA(mma.getD().getType());
    bool block16 =
        mma.getAType() == ScaleDotElemType::E2M1 &&
        mma.getBType() == ScaleDotElemType::E2M1 &&
        mma.getAScale().getType().getShape().back() * 16 == mma.getBlockK() &&
        mma.getBScale().getType().getShape().back() * 16 == mma.getBlockK();
    if (shape.back() * (block16 ? 16 : 32) == mma.getBlockK() &&
        ((mma.getAScale() == scales && shape.front() == mn[0]) ||
         (mma.getBScale() == scales && shape.front() == mn[1])))
      return true;
  }
  return false;
}

bool needsAcquire(const Node<OpModel> &issue, const Node<OpModel> &use) {
  for (const auto &a : issue.effects.tensor.accesses)
    for (const auto &b : use.effects.tensor.accesses) {
      if (!a.isWrite && !b.isWrite)
        continue;
      bool pipelined = issue.body == use.body && a.mmaOperand &&
                       a.mmaOperand == b.mmaOperand;
      if (pipelined && isa<TMEMCopyOp>(issue.op) && isa<TMEMCopyOp>(use.op))
        pipelined = hasFullScaleRead(cast<TMEMCopyOp>(issue.op), use.op);
      if (mayOverlap(a.footprint, b.footprint,
                     [&](const auto &x, const auto &y) {
                       return !pipelined || !x.hasSameOrigin(y);
                     }))
        return true;
    }
  return false;
}

} // namespace

SmallVector<Demand> discoverTMemCompletions(const MembarCFG<OpModel> &cfg,
                                            BufferRegionAnalysis &regions) {
  // A commit completes the issuer's earlier MMA and copy operations. A
  // software arrival can instead forward work observed at an earlier wait.
  // Keep these edges separate so a commit never forwards unrelated waits.
  struct Wait {
    unsigned id;
    const BufferRegionFootprint *counter;
    SmallVector<unsigned, 2> uses;
    SmallVector<unsigned, 2> relays;
    SmallVector<unsigned, 2> incoming;
  };
  struct Signal {
    SmallVector<unsigned, 2> consumers;
    SmallVector<unsigned, 2> producers;
  };
  auto counter = [&](Value value) {
    return regions.getKernelFootprint(regions.getFootprint(value));
  };
  SmallVector<Wait> waits;
  SmallVector<unsigned> issues;
  for (auto [id, node] : llvm::enumerate(cfg.nodes)) {
    // An explicitly fenced relaxed endpoint can relay a completion.
    // Its fixed fence satisfies that end of the demand, leaving the solver
    // to supply the ordered endpoint's fence.
    if (Value bar = getWaitBarrier(node.op);
        bar &&
        (node.effects.tensor.observesPeer || hasExplicitTMemFence(node.op)))
      waits.push_back({unsigned(id), counter(bar)});
    else if (isa<MMAv5OpInterface, TMEMCopyOp>(node.op))
      issues.push_back(id);
  }
  if (issues.empty() || waits.empty())
    return {};

  // Match physical slots across views, calls and warp role arguments. An
  // unknown descriptor can match any slot. Within a single CTA and role,
  // a later phase cannot notify an earlier wait unless a backedge reaches it.
  DenseMap<unsigned, Signal> signals;
  for (auto [id, node] : llvm::enumerate(cfg.nodes)) {
    if (!isa<MMAv5OpInterface, TCGen5CommitOp, ArriveBarrierOp,
             BarrierExpectOp>(node.op))
      continue;
    // Only a publishing arrival can forward an earlier completion.
    if (isa<ArriveBarrierOp>(node.op) &&
        node.effects.tensor.boundary == TMemData::Boundary::None &&
        !hasExplicitTMemFence(node.op))
      continue;
    if (auto commit = dyn_cast<TCGen5CommitOp>(node.op);
        commit && commit.getEarlyARelease())
      continue; // Only the shared A read is complete.
    auto bars = cast<gpu::MBarrierOpInterface>(node.op).getBarriers();
    if (bars.empty())
      continue;
    llvm::SmallDenseSet<unsigned> later;
    bool singleCTA = gpu::lookupNumCTAs(node.op) == 1;
    if (singleCTA)
      walkEdges(cfg, node, 0u,
                [&](unsigned at, unsigned, bool) -> std::optional<unsigned> {
                  if (getWaitBarrier(cfg.nodes[at].op))
                    later.insert(at);
                  return 0;
                });
    for (Value bar : bars) {
      auto *slot = counter(bar);
      for (auto [index, wait] : llvm::enumerate(waits)) {
        if (singleCTA && node.body == cfg.nodes[wait.id].body &&
            !later.contains(wait.id))
          continue;
        if (mayOverlap(slot, wait.counter, BufferRegionView::sameAllocation)) {
          signals[id].consumers.push_back(index);
          wait.incoming.push_back(id);
        }
      }
    }
  }
  // A launch publishes to workers, and a worker return publishes to the
  // parent. Each rendezvous is both a signal and a wait at the same CFG
  // point. Add them after counter matching since neither uses an mbarrier.
  for (auto [id, node] : llvm::enumerate(cfg.nodes)) {
    if (!isa<gpu::WarpSpecializeOp, gpu::WarpReturnOp>(node.op))
      continue;
    signals[id].consumers.push_back(waits.size());
    waits.push_back({unsigned(id), nullptr});
    waits.back().incoming.push_back(id);
  }

  // Keep the signal as a vertex in both directions. Expanding every
  // producer/consumer pair here can make the relay graph cubic.
  for (auto [index, wait] : llvm::enumerate(waits)) {
    auto relay = [&](unsigned id) {
      auto it = signals.find(id);
      if (it == signals.end())
        return;
      wait.relays.push_back(id);
      it->second.producers.push_back(index);
    };
    const auto &source = cfg.nodes[wait.id];
    bool launch = isa<gpu::WarpSpecializeOp>(source.op);
    walkEdges(
        cfg, source, 0u,
        [&](unsigned id, unsigned,
            bool canExitWorker) -> std::optional<unsigned> {
          const auto &node = cfg.nodes[id];
          // A parent wait follows the default warps. Only the launch's
          // own wait can enter a new worker partition.
          if (node.inWorker != (launch || canExitWorker))
            return std::nullopt;
          if (isa<gpu::WarpReturnOp>(node.op)) {
            // The parent already observes completions it passed in.
            if (!launch)
              relay(id);
            return std::nullopt;
          }
          if (!node.effects.tensor.accesses.empty())
            wait.uses.push_back(id);
          if (isa<ArriveBarrierOp, BarrierExpectOp, gpu::WarpSpecializeOp>(
                  node.op))
            relay(id);
          return 0;
        });
  }

  SmallVector<Demand> demands;
  DenseSet<std::pair<unsigned, unsigned>> emitted;
  for (unsigned id : issues) {
    const auto &issue = cfg.nodes[id];
    llvm::SmallSetVector<unsigned, 8> reached, needed;
    llvm::SmallDenseSet<unsigned> reachedSignals, neededSignals;
    auto notify = [&](unsigned at) {
      auto it = signals.find(at);
      if (it != signals.end() && reachedSignals.insert(at).second)
        reached.insert(it->second.consumers.begin(),
                       it->second.consumers.end());
    };
    // An attached commit covers the MMA itself as well as earlier issues.
    notify(id);
    walkEdges(cfg, issue, 0u,
              [&](unsigned at, unsigned, bool) -> std::optional<unsigned> {
                const auto &node = cfg.nodes[at];
                if (issue.inWorker != node.inWorker)
                  return std::nullopt;
                if (isa<MMAv5OpInterface, TCGen5CommitOp>(node.op))
                  notify(at);
                return 0;
              });

    // Follow relays to a fixed point, then retain only paths ending in an
    // overlapping access. A relay need not touch tensor memory itself.
    for (unsigned i = 0; i < reached.size(); ++i) {
      unsigned index = reached[i];
      const Wait &wait = waits[index];
      for (unsigned use : wait.uses)
        if (needsAcquire(issue, cfg.nodes[use])) {
          if (emitted.insert({wait.id, use}).second)
            demands.push_back({wait.id, use, SyncKind::TMemAcquire});
          needed.insert(index);
        }
      for (unsigned signal : wait.relays)
        notify(signal);
    }
    // Reachability is issue-specific even when the demand was already
    // emitted for another issue. Only trace relays on this issue's paths.
    for (unsigned i = 0; i < needed.size(); ++i)
      for (unsigned signal : waits[needed[i]].incoming) {
        if (!neededSignals.insert(signal).second)
          continue;
        for (unsigned prev : signals.at(signal).producers) {
          if (!reached.contains(prev))
            continue;
          unsigned source = waits[prev].id;
          if (emitted.insert({source, signal}).second)
            demands.push_back(
                {source, signal, SyncKind::TMemAcquire, Path::TMemRelease});
          needed.insert(prev);
        }
      }
  }
  coalesceDemands(demands);
  return demands;
}

} // namespace mlir::triton::membar
