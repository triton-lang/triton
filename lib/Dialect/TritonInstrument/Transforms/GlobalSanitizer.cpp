#include "triton/Dialect/TritonInstrument/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "triton/Analysis/Alias.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"
#include "triton/Dialect/TritonInstrument/IR/Utility.h"
#include "triton/Dialect/TritonInstrument/Transforms/GSanInstrumentHooks.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/TypeSwitch.h"

#include <optional>

namespace mlir::triton::instrument {

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttng = mlir::triton::nvidia_gpu;

#define GEN_PASS_DEF_TRITONINSTRUMENTGLOBALSANITIZER
#include "triton/Dialect/TritonInstrument/Transforms/Passes.h.inc"

static llvm::StringMap<GSanInstrumentHooksFactory> &getGSanHooksRegistry() {
  static llvm::StringMap<GSanInstrumentHooksFactory> registry;
  return registry;
}

void registerGSanInstrumentHooks(llvm::StringRef key,
                                 GSanInstrumentHooksFactory factory) {
  getGSanHooksRegistry()[key] = std::move(factory);
}

std::unique_ptr<GSanInstrumentHooks>
createGSanInstrumentHooks(llvm::StringRef key) {
  auto it = getGSanHooksRegistry().find(key);
  if (it != getGSanHooksRegistry().end())
    return it->second();
  return nullptr;
}

namespace {

static constexpr const char kGSanGlobalStateArgAttr[] = "tti.gsan_global_state";
static constexpr const char kGSanLaunchTableArgAttr[] = "tti.gsan_launch_table";
static constexpr const char kGSanLaunchIndexArgAttr[] = "tti.gsan_launch_index";
static constexpr const char kGSanMBarrierScratchArgAttr[] =
    "tti.gsan_mbarrier_scratch";
static constexpr const char kDisableSetMaxRegisterAttr[] =
    "tti.disable_setmaxregister";
static constexpr int64_t kGSanClusterBarrierScratchBytes = 128;
static constexpr int64_t kGSanMBarrierTableHeaderBytes = 16;
static constexpr int64_t kGSanMBarrierRecordBytes = 176;

// Whether this CTA is the one with the `broadcastMask` rank bits clear.
static Value isMulticastLeader(ImplicitLocOpBuilder &b, Value ctaId,
                               uint32_t broadcastMask) {
  Value replica = arith::AndIOp::create(
      b, ctaId, arith::ConstantIntOp::create(b, broadcastMask, 32));
  return arith::CmpIOp::create(b, arith::CmpIPredicate::eq, replica,
                               arith::ConstantIntOp::create(b, 0, 32));
}

static Value predicateMulticastLeader(ImplicitLocOpBuilder &b, Value pred,
                                      Value ctaId, uint32_t broadcastMask) {
  return arith::AndIOp::create(b, pred,
                               isMulticastLeader(b, ctaId, broadcastMask));
}

static void instrumentAsyncTMALoad(ttng::AsyncTMACopyGlobalToLocalOp op) {
  ImplicitLocOpBuilder b(op.getLoc(), op);
  Value pred = op.getPred();
  Value result;
  if (isa<ttng::TensorDescIm2ColType>(op.getDesc().getType())) {
    result = op.getResult();
    if (op.getMulticast()) {
      auto layout =
          ttg::toLinearLayoutIgnoringPadding(op.getResult().getType());
      auto mask =
          layout.getFreeVariableMasks().lookup(b.getStringAttr("block"));
      Value ctaId = ExperimentalClusterCTAIdOp::create(b, b.getLoc());
      pred = predicateMulticastLeader(b, pred, ctaId, mask);
    }
  }
  ExperimentalGSanTensorDescAccessOp::create(
      b, b.getLoc(), op.getDesc(), op.getCoord(), op.getOffsets(), result, pred,
      /*isStore=*/false);
}

static void instrumentAsyncBulkCopy(Operation *op, ttg::MemDescType sharedTy,
                                    Value pointer, int numBytes, Value pred,
                                    bool leaderOnly, bool isStore) {
  // Each issuing CTA accesses one contiguous row. Pass its exact byte range to
  // the runtime instead of materializing a tensor of source pointers.
  ImplicitLocOpBuilder b(op->getLoc(), op);
  auto copyLayout = ttng::getBulkCopyLayout(sharedTy);
  Value ctaId = ExperimentalClusterCTAIdOp::create(b, b.getLoc());
  Value sourceOffset = arith::ConstantIntOp::create(b, 0, 32);
  unsigned stride = numBytes;
  for (unsigned bit = 1; bit <= copyLayout.splitMask; bit <<= 1) {
    if (!(copyLayout.splitMask & bit))
      continue;
    Value set = arith::AndIOp::create(b, ctaId,
                                      arith::ConstantIntOp::create(b, bit, 32));
    Value index = arith::DivUIOp::create(
        b, set, arith::ConstantIntOp::create(b, bit, 32));
    Value delta = arith::MulIOp::create(
        b, index, arith::ConstantIntOp::create(b, stride, 32));
    sourceOffset = arith::AddIOp::create(b, sourceOffset, delta);
    stride *= 2;
  }
  Value issuerPred = pred;
  if (leaderOnly)
    issuerPred =
        predicateMulticastLeader(b, pred, ctaId, copyLayout.broadcastMask);
  auto ptrTy = tt::PointerType::get(b.getI8Type());
  Value ptr = tt::BitcastOp::create(b, ptrTy, pointer);
  ptr = tt::AddPtrOp::create(b, ptrTy, ptr, sourceOffset);
  if (isStore)
    ExperimentalGSanStoreRangeOp::create(b, ptr, numBytes, issuerPred);
  else
    ExperimentalGSanLoadRangeOp::create(b, ptr, numBytes, issuerPred);
}

static void instrumentAsyncTMAStore(Operation *op, Value descValue,
                                    ValueRange coords) {
  OpBuilder builder(op);
  ExperimentalGSanTensorDescAccessOp::create(
      builder, op->getLoc(), descValue, coords, /*offsets=*/ValueRange{},
      /*result=*/Value{}, /*pred=*/Value{}, /*isStore=*/true);
}

static void instrumentAsyncTMAReduce(ttng::AsyncTMAReduceOp op) {
  OpBuilder builder(op);
  ExperimentalGSanAtomicTensorDescAccessOp::create(
      builder, op.getLoc(), op.getDesc(), op.getCoord(), MemSemantic::RELAXED,
      MemSyncScope::GPU);
}

static void instrumentAtomicPoll(tt::AtomicPollOp op) {
  OpBuilder builder(op);
  builder.setInsertionPointAfter(op);
  ExperimentalGSanAtomicPollOp::create(builder, op.getLoc(), op.getPtr(),
                                       op.getResult(), op.getSem(),
                                       op.getScope());
  // instrumentClusterBarrierEquivalents synchronizes multi-CTA polls.
  if (ttg::lookupNumCTAs(op) == 1)
    ttg::BarrierOp::create(builder, op.getLoc(), ttg::AddrSpace::Local);
}

static void instrumentAsyncTMAGather(ttng::AsyncTMAGatherOp op) {
  OpBuilder builder(op);
  ExperimentalGSanIndexedTensorDescAccessOp::create(
      builder, op.getLoc(), op.getDesc(), op.getXOffsets(), op.getYOffset(),
      op.getPred(), /*isStore=*/false);
}

static void instrumentAsyncTMAScatter(ttng::AsyncTMAScatterOp op) {
  OpBuilder builder(op);
  ExperimentalGSanIndexedTensorDescAccessOp::create(
      builder, op.getLoc(), op.getDesc(), op.getXOffsets(), op.getYOffset(),
      /*pred=*/Value{}, /*isStore=*/true);
}

static Value getValueForOp(Operation *op, Value value) {
  auto partitions = op->getParentOfType<ttg::WarpSpecializePartitionsOp>();
  if (!partitions)
    return value;

  auto captures = partitions.getExplicitCaptures();
  auto capture = llvm::find(captures, value);
  unsigned captureIdx = std::distance(captures.begin(), capture);
  if (capture == captures.end()) {
    partitions->insertOperands(captureIdx, value);
    for (Region &region : partitions.getPartitionRegions())
      region.addArgument(value.getType(), op->getLoc());
  }

  Region *partitionRegion = op->getParentRegion();
  while (partitionRegion->getParentOp() != partitions.getOperation())
    partitionRegion = partitionRegion->getParentRegion();
  return partitionRegion->getArgument(captureIdx);
}

static Value getFuncArgumentWithAttr(tt::FuncOp func, StringRef attrName) {
  for (unsigned i = 0; i < func.getNumArguments(); ++i) {
    if (func.getArgAttr(i, attrName))
      return func.getArgument(i);
  }
  llvm_unreachable("missing attributed GSan function argument");
}

struct MBarrierArrivalInfo {
  Value barrier;
  Value pred;
  int32_t count;
  SmallVector<int32_t> multicastMasks;
  bool multicast;
  int32_t sourceBroadcastMask;
  bool publishClock;
};

static Value trueValue(OpBuilder &builder, Location loc) {
  return arith::ConstantIntOp::create(builder, loc, 1, 1);
}

static Value andPredicates(OpBuilder &builder, Location loc, Value lhs,
                           Value rhs) {
  if (!lhs)
    return rhs;
  if (!rhs)
    return lhs;
  return arith::AndIOp::create(builder, loc, lhs, rhs);
}

static SmallVector<int32_t> getMMACompletionMulticastMasks(ValueRange descs,
                                                           bool twoCTAs) {
  SmallVector<int32_t> masks;
  for (uint16_t mask : ttng::getCTABroadcastMasks(twoCTAs, descs))
    masks.push_back(mask);
  return masks;
}

// All warps of a CTA already share a GSan clock. Only cluster-scoped
// releases and acquires can transfer clocks between CTAs. An omitted scope
// defaults to CTA, independently of the physical barrier address.
template <typename Op> static bool transfersClusterClock(Op op) {
  return op.getScope() == ttng::MBarrierScope::CLUSTER &&
         op.getSem() != MemSemantic::RELAXED;
}

static SmallVector<MBarrierArrivalInfo>
getMBarrierArrivals(Operation *op, OpBuilder &builder) {
  SmallVector<MBarrierArrivalInfo> arrivals;
  Location loc = op->getLoc();
  int numCTAs = ttg::lookupNumCTAs(op);

  if (auto arrive = dyn_cast<ttng::ArriveBarrierOp>(op)) {
    Value pred = arrive.getPred() ? arrive.getPred() : trueValue(builder, loc);
    SmallVector<int32_t> multicastMasks;
    bool multicast = false;
    int32_t sourceBroadcastMask = 0;
    if (arrive.isMulticast()) {
      multicastMasks.push_back(arrive.getMulticastCTA());
      multicast = true;
    } else if (std::optional<uint32_t> fromCTA = arrive.getFromCTA();
               fromCTA && *fromCTA != static_cast<uint32_t>(numCTAs - 1)) {
      uint32_t broadcastMask = ~*fromCTA & (numCTAs - 1);
      multicastMasks.push_back(broadcastMask);
      multicast = true;
      sourceBroadcastMask = broadcastMask;
    }
    arrivals.push_back(
        {arrive.getBarrier(), pred, static_cast<int32_t>(arrive.getCount()),
         std::move(multicastMasks), multicast, sourceBroadcastMask,
         /*publishClock=*/transfersClusterClock(arrive)});
    return arrivals;
  }

  // arrive.expect_tx has implicit CTA scope.
  if (auto expect = dyn_cast<ttng::BarrierExpectOp>(op)) {
    Value pred = expect.getPred();
    SmallVector<int32_t> multicastMasks;
    bool multicast = false;
    int32_t sourceBroadcastMask = 0;
    if (std::optional<uint32_t> fromCTA = expect.getFromCTA();
        fromCTA && *fromCTA != static_cast<uint32_t>(numCTAs - 1)) {
      uint32_t broadcastMask = ~*fromCTA & (numCTAs - 1);
      multicastMasks.push_back(broadcastMask);
      multicast = true;
      sourceBroadcastMask = broadcastMask;
    }
    arrivals.push_back({expect.getBarrier(), pred, /*count=*/1,
                        std::move(multicastMasks), multicast,
                        sourceBroadcastMask, /*publishClock=*/false});
    return arrivals;
  }

  if (auto mma = dyn_cast<ttng::MMAv5OpInterface>(op)) {
    bool twoCTAs = mma.getTwoCtas();
    auto masks =
        getMMACompletionMulticastMasks(mma.getCompletionDescs(), twoCTAs);
    for (auto [barrier, barrierPred] : llvm::zip(
             mma.getCompletionBarriers(), mma.getCompletionBarrierPreds())) {
      Value pred = andPredicates(builder, loc, mma.getPredicate(), barrierPred);
      arrivals.push_back({barrier, pred, /*count=*/1, masks,
                          /*multicast=*/!masks.empty(),
                          /*sourceBroadcastMask=*/twoCTAs ? 1 : 0,
                          /*publishClock=*/false});
    }
    return arrivals;
  }

  if (auto commit = dyn_cast<ttng::TCGen5CommitOp>(op)) {
    bool twoCTAs = ttng::getModuleTwoCTAs(op);
    auto masks = getMMACompletionMulticastMasks(commit.getDescs(), twoCTAs);
    bool multicast = !masks.empty();
    Value pred = commit.getPred() ? commit.getPred() : trueValue(builder, loc);
    arrivals.push_back({commit.getBarrier(), pred, /*count=*/1,
                        std::move(masks), multicast,
                        /*sourceBroadcastMask=*/twoCTAs ? 1 : 0,
                        /*publishClock=*/false});
  }
  return arrivals;
}

static FailureOr<int64_t> getMBarrierCapacity(ModuleOp module) {
  SmallVector<Value> barriers;
  module.walk(
      [&](ttng::InitBarrierOp op) { barriers.push_back(op.getAlloc()); });
  if (barriers.empty())
    return 0;

  auto solver = createDataFlowSolver();
  auto *analysis = solver->load<SharedMemoryAliasAnalysis>();
  if (failed(solver->initializeAndRun(module)))
    return failure();

  // The runtime retains a table entry for every distinct barrier address, even
  // after invalidation. Count the underlying allocations once, since a single
  // init in a loop can dynamically index every barrier in an allocation.
  DenseSet<Value> allocations;
  for (Value barrier : barriers) {
    const auto &aliases = analysis->getLatticeElement(barrier)->getValue();
    allocations.insert(aliases.getAllocs().begin(), aliases.getAllocs().end());
  }
  int64_t capacity = 0;
  for (Value allocation : allocations)
    capacity += cast<ttg::MemDescType>(allocation.getType()).getNumElements();
  return capacity;
}

static void
instrumentMBarrierOps(ModuleOp module,
                      const DenseMap<tt::FuncOp, Value> &scratchMap) {
  SmallVector<Operation *> ops;
  module.walk([&](Operation *op) { ops.push_back(op); });
  for (Operation *op : ops) {
    auto func = op->getParentOfType<tt::FuncOp>();
    auto scratchIt = scratchMap.find(func);
    if (scratchIt == scratchMap.end())
      continue;
    Value scratch = getValueForOp(op, scratchIt->second);

    if (auto init = dyn_cast<ttng::InitBarrierOp>(op)) {
      OpBuilder builder(op);
      builder.setInsertionPointAfter(op);
      auto barrierTy = init.getAlloc().getType();
      int32_t expectedCount =
          static_cast<int32_t>(init.getCount() * ttg::lookupNumCTAs(op) /
                               barrierTy.getNumElements());
      ExperimentalGSanMBarrierInitOp::create(builder, op->getLoc(), scratch,
                                             init.getBarrier(), expectedCount);
      continue;
    }

    if (auto wait = dyn_cast<ttng::WaitBarrierOp>(op)) {
      OpBuilder builder(op);
      builder.setInsertionPointAfter(op);
      Value pred =
          wait.getPred() ? wait.getPred() : trueValue(builder, op->getLoc());
      ExperimentalGSanMBarrierWaitOp::create(
          builder, op->getLoc(), scratch, wait.getBarrier(), wait.getPhase(),
          pred, /*acquireClock=*/transfersClusterClock(wait));
      ttg::BarrierOp::create(builder, op->getLoc(), ttg::AddrSpace::Local);
      continue;
    }

    OpBuilder builder(op);
    auto arrivals = getMBarrierArrivals(op, builder);
    if (arrivals.empty())
      continue;
    for (const MBarrierArrivalInfo &arrival : arrivals) {
      auto masks = builder.getDenseI32ArrayAttr(arrival.multicastMasks);
      ExperimentalGSanMBarrierArriveOp::create(
          builder, op->getLoc(), scratch, arrival.barrier, arrival.pred,
          arrival.count, masks, arrival.multicast, arrival.sourceBroadcastMask,
          arrival.publishClock);
    }
    if (llvm::any_of(arrivals, [](const MBarrierArrivalInfo &arrival) {
          return arrival.publishClock;
        })) {
      // Publish before the hardware arrival and hold every thread in the
      // current partition until the elected thread has finished writing the
      // release. Completion-only signals do not need this synchronization.
      ttg::BarrierOp::create(builder, op->getLoc(), ttg::AddrSpace::Local);
    }
  }
}

struct ClusterSyncPoint {
  Operation *op;
  bool before;
  bool materializeBarrier;
  // CTA-rank bits over which only the CTA with these bits clear acquires the
  // other CTAs' clocks, on targets whose cluster barriers do not acquire.
  // Zero when every CTA acquires.
  uint32_t issuerBroadcastMask = 0;
};

// CTA-rank bits over which a multi-CTA atomic is replicated. Only the CTA
// with these bits clear issues the atomic, so only it needs the other CTAs'
// clocks for its release.
static uint32_t getAtomicIssuerBroadcastMask(tt::AtomicOpInterface atomic) {
  auto tensorTy = dyn_cast<RankedTensorType>(atomic.getPtr().getType());
  // Scalar and descriptor atomics in multi-CTA kernels only occur on NVIDIA,
  // whose cluster barriers acquire in every CTA.
  if (!tensorTy)
    return 0;
  auto masks = ttg::toLinearLayout(tensorTy).getFreeVariableMasks();
  return masks.lookup(StringAttr::get(atomic->getContext(), "block"));
}

static void
instrumentClusterBarrierEquivalents(ModuleOp module,
                                    const GSanInstrumentHooks &hooks) {
  DenseMap<Region *, SmallVector<ClusterSyncPoint>> pointsByGroup;
  SmallVector<Region *> groups;
  auto addPoint = [&](Operation *op, bool before, bool materializeBarrier,
                      uint32_t issuerBroadcastMask = 0) {
    Region *group = getClusterBarrierGroupRegion(op);
    auto [it, inserted] = pointsByGroup.try_emplace(group);
    if (inserted)
      groups.push_back(group);
    it->second.push_back({op, before, materializeBarrier, issuerBroadcastMask});
  };

  SmallVector<Operation *> ops;
  module.walk([&](Operation *op) { ops.push_back(op); });
  for (Operation *op : ops) {
    if (auto barrier = dyn_cast<ttng::ClusterBarrierOp>(op)) {
      if (!barrier.getRelaxed())
        addPoint(op, /*before=*/false, /*materializeBarrier=*/false);
      continue;
    }

    if (isa<tt::AtomicPollOp>(op))
      continue;
    if (isa<ExperimentalGSanAtomicPollOp>(op)) {
      // Every CTA joins the poll's clock after the runtime records it.
      if (ttg::lookupNumCTAs(op) > 1)
        addPoint(op, /*before=*/false, /*materializeBarrier=*/true);
      continue;
    }

    if (auto atomic = dyn_cast<tt::AtomicOpInterface>(op)) {
      if (ttg::lookupNumCTAs(op) == 1)
        continue;
      auto stages = tt::getAtomicBarrierStages(
          atomic.getMemSemantic(), tt::atomicResultHasCTABroadcast(op));
      if (stages.beforeMemoryEffects)
        addPoint(op, /*before=*/true, /*materializeBarrier=*/true,
                 getAtomicIssuerBroadcastMask(atomic));
      if (stages.afterMemoryEffects || stages.betweenMemoryEffects) {
        addPoint(op, /*before=*/false, /*materializeBarrier=*/true);
      }
      continue;
    }

    if (ttng::needsClusterBarrier(op))
      addPoint(op, /*before=*/false, /*materializeBarrier=*/true);
  }

  for (Region *group : groups) {
    auto &points = pointsByGroup[group];
    Location loc = points.front().op->getLoc();
    Block &entry = group->front();
    OpBuilder initBuilder(&entry, entry.begin());
    Type ptrTy = tt::PointerType::get(initBuilder.getI8Type());
    Value scratch = createThirdPartyScratchAlloc(
        initBuilder, loc, ptrTy, kGSanClusterBarrierScratchBytes,
        /*alignment=*/16, /*sharedClusterState=*/true);
    ExperimentalGSanClusterBarrierInitOp::create(initBuilder, loc, scratch);
    hooks.createClusterBarrier(initBuilder, loc, /*relaxed=*/true);

    for (const ClusterSyncPoint &point : points) {
      OpBuilder syncBuilder(point.op);
      if (!point.before)
        syncBuilder.setInsertionPointAfter(point.op);
      Value acquire;
      if (point.issuerBroadcastMask && !hooks.clusterBarriersAcquire()) {
        ImplicitLocOpBuilder b(point.op->getLoc(), syncBuilder);
        Value ctaId = ExperimentalClusterCTAIdOp::create(b, b.getLoc());
        acquire = isMulticastLeader(b, ctaId, point.issuerBroadcastMask);
      }
      if (point.materializeBarrier)
        hooks.createClusterBarrier(syncBuilder, point.op->getLoc(),
                                   /*relaxed=*/false);
      ExperimentalGSanClusterBarrierSyncOp::create(
          syncBuilder, point.op->getLoc(), scratch, acquire);
      hooks.createClusterBarrier(syncBuilder, point.op->getLoc(),
                                 /*relaxed=*/false);
    }
  }
}

class GlobalSanitizerPass
    : public impl::TritonInstrumentGlobalSanitizerBase<GlobalSanitizerPass> {
public:
  using Base::Base;

  void getDependentDialects(DialectRegistry &registry) const override {
    Base::getDependentDialects(registry);
    if (auto hooks = createGSanInstrumentHooks(target))
      hooks->getDependentDialects(registry);
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto hooks = createGSanInstrumentHooks(target);
    if (!hooks) {
      module.emitError("no GSan hooks registered for target '")
          << target << "'";
      return signalPassFailure();
    }
    OpBuilder builder(module);
    Type gsanStatePtrTy = tt::PointerType::get(builder.getI8Type());
    Type launchTablePtrTy = tt::PointerType::get(builder.getI8Type());
    Type launchIndexTy = builder.getI64Type();
    DenseSet<StringRef> calledFuncs;
    module.walk(
        [&](tt::CallOp callOp) { calledFuncs.insert(callOp.getCallee()); });
    int64_t mBarrierCapacity = 0;
    if (ttg::lookupNumCTAs(module) > 1) {
      auto capacity = getMBarrierCapacity(module);
      if (failed(capacity)) {
        signalPassFailure();
        return;
      }
      mBarrierCapacity = *capacity;
    }
    const bool instrumentMBarriers = mBarrierCapacity > 0;
    DenseMap<tt::FuncOp, Value> mbarrierScratch;

    SmallVector<tt::FuncOp> funcs;
    module.walk([&](tt::FuncOp func) { funcs.push_back(func); });
    for (tt::FuncOp func : funcs) {
      bool isEntry = !calledFuncs.contains(func.getSymName());
      auto funcTy = func.getFunctionType();
      SmallVector<Type> inputTys(funcTy.getInputs().begin(),
                                 funcTy.getInputs().end());
      if (instrumentMBarriers && !isEntry)
        inputTys.push_back(gsanStatePtrTy);
      inputTys.push_back(gsanStatePtrTy);
      inputTys.push_back(launchTablePtrTy);
      inputTys.push_back(launchIndexTy);
      func.setType(FunctionType::get(module.getContext(), inputTys,
                                     funcTy.getResults()));

      SmallVector<std::pair<BlockArgument, StringRef>> hiddenArgs;
      auto addHiddenArg = [&](Type type, StringRef attrName) {
        BlockArgument arg = func.getBody().addArgument(type, func.getLoc());
        hiddenArgs.emplace_back(arg, attrName);
      };
      if (instrumentMBarriers && !isEntry)
        addHiddenArg(gsanStatePtrTy, kGSanMBarrierScratchArgAttr);
      addHiddenArg(gsanStatePtrTy, kGSanGlobalStateArgAttr);
      addHiddenArg(launchTablePtrTy, kGSanLaunchTableArgAttr);
      addHiddenArg(launchIndexTy, kGSanLaunchIndexArgAttr);
      SmallVector<Attribute> newArgAttrs;
      if (auto argAttrs = func.getAllArgAttrs())
        newArgAttrs.append(argAttrs.begin(), argAttrs.end());
      while (newArgAttrs.size() < func.getNumArguments()) {
        newArgAttrs.push_back(DictionaryAttr::get(module.getContext()));
      }
      if (!newArgAttrs.empty())
        func.setAllArgAttrs(newArgAttrs);
      for (auto [arg, attrName] : hiddenArgs)
        func.setArgAttr(arg.getArgNumber(), attrName, builder.getUnitAttr());
      if (instrumentMBarriers && !isEntry) {
        mbarrierScratch.try_emplace(
            func, getFuncArgumentWithAttr(func, kGSanMBarrierScratchArgAttr));
      }

      if (isEntry) {
        OpBuilder b(&func.front(), func.front().begin());
        ExperimentalGSanInitOp::create(b, func.getLoc());
        if (instrumentMBarriers) {
          int64_t scratchBytes = kGSanMBarrierTableHeaderBytes +
                                 mBarrierCapacity * kGSanMBarrierRecordBytes;
          Value scratch = createThirdPartyScratchAlloc(
              b, func.getLoc(), gsanStatePtrTy, scratchBytes,
              /*alignment=*/16, /*sharedClusterState=*/true);
          ExperimentalGSanMBarrierTableInitOp::create(b, func.getLoc(), scratch,
                                                      mBarrierCapacity);
          hooks->createClusterBarrier(b, func.getLoc(), /*relaxed=*/true);
          mbarrierScratch.try_emplace(func, scratch);
        }
        func.walk([&](tt::ReturnOp returnOp) {
          OpBuilder returnBuilder(returnOp);
          ExperimentalGSanKernelExitOp::create(returnBuilder,
                                               returnOp.getLoc());
        });
      }
    }

    SmallVector<tt::CallOp> callOps;
    module.walk([&](tt::CallOp op) { callOps.push_back(op); });
    for (tt::CallOp callOp : callOps) {
      auto caller = callOp->getParentOfType<tt::FuncOp>();
      assert(caller && caller.getNumArguments() >= 3 &&
             "expected triton.call to be nested under a Triton function");

      SmallVector<Value> operands(callOp.getOperands().begin(),
                                  callOp.getOperands().end());
      Value gsanState =
          getFuncArgumentWithAttr(caller, kGSanGlobalStateArgAttr);
      Value launchTable =
          getFuncArgumentWithAttr(caller, kGSanLaunchTableArgAttr);
      Value launchIndex =
          getFuncArgumentWithAttr(caller, kGSanLaunchIndexArgAttr);
      if (instrumentMBarriers) {
        auto scratchIt = mbarrierScratch.find(caller);
        assert(scratchIt != mbarrierScratch.end() &&
               "missing GSan mbarrier scratch for caller");
        operands.push_back(
            getValueForOp(callOp.getOperation(), scratchIt->second));
      }
      operands.push_back(getValueForOp(callOp.getOperation(), gsanState));
      operands.push_back(getValueForOp(callOp.getOperation(), launchTable));
      operands.push_back(getValueForOp(callOp.getOperation(), launchIndex));

      OpBuilder b(callOp);
      auto newCallOp =
          tt::CallOp::create(b, callOp.getLoc(), callOp.getCallee(),
                             callOp.getResultTypes(), operands);
      newCallOp->setAttrs(callOp->getAttrs());
      callOp->replaceAllUsesWith(newCallOp->getResults());
      callOp.erase();
    }

    module.walk([&](Operation *op) {
      IRRewriter b(op);
      mlir::TypeSwitch<Operation *>(op)
          .Case([&](ttng::FenceAsyncGlobalOp op) {
            b.setInsertionPointAfter(op);
            ExperimentalGSanFenceAsyncGlobalOp::create(b, op.getLoc());
          })
          .Case([&](tt::LoadOp op) {
            ExperimentalGSanTensorAccessOp::create(
                b, op.getLoc(), op.getPtr(), op.getMask(), /*isStore=*/false);
          })
          .Case([&](tt::StoreOp op) {
            ExperimentalGSanTensorAccessOp::create(
                b, op.getLoc(), op.getPtr(), op.getMask(), /*isStore=*/true);
          })
          .Case([&](tt::AtomicLoadOp op) {
            auto newOp = ExperimentalGSanAtomicLoadOp::create(
                b, op.getLoc(), op.getType(), op.getPtr(), op.getMask(),
                op.getSem(), op.getScope());
            newOp->setAttrs(op->getAttrs());
            b.replaceOp(op, newOp);
          })
          .Case([&](tt::AtomicStoreOp op) {
            auto newOp = ExperimentalGSanAtomicStoreOp::create(
                b, op.getLoc(), op.getPtr(), op.getValue(), op.getMask(),
                op.getSem(), op.getScope());
            newOp->setAttrs(op->getAttrs());
            b.replaceOp(op, newOp);
          })
          .Case([&](ttg::AsyncCopyGlobalToLocalOp op) {
            ExperimentalGSanTensorAccessOp::create(
                b, op.getLoc(), op.getSrc(), op.getMask(), /*isStore=*/false);
          })
          .Case([&](ttng::AsyncTMACopyGlobalToLocalOp op) {
            instrumentAsyncTMALoad(op);
          })
          .Case([&](ttng::AsyncBulkCopyGlobalToLocalOp op) {
            instrumentAsyncBulkCopy(op, op.getDst().getType(), op.getSrc(),
                                    op.getNumBytesPerCTA(), op.getPred(),
                                    op.getMulticast(), /*isStore=*/false);
          })
          .Case([&](ttng::AsyncBulkCopyLocalToGlobalOp op) {
            instrumentAsyncBulkCopy(op, op.getSrc().getType(), op.getDst(),
                                    op.getNumBytesPerCTA(), op.getPred(),
                                    /*leaderOnly=*/true, /*isStore=*/true);
          })
          .Case(
              [&](ttng::AsyncTMAGatherOp op) { instrumentAsyncTMAGather(op); })
          .Case([&](ttng::AsyncTMACopyLocalToGlobalOp op) {
            instrumentAsyncTMAStore(op, op.getDesc(), op.getCoord());
          })
          .Case(
              [&](ttng::AsyncTMAReduceOp op) { instrumentAsyncTMAReduce(op); })
          .Case([&](ttng::AsyncTMAScatterOp op) {
            instrumentAsyncTMAScatter(op);
          })
          .Case([&](tt::AtomicRMWOp op) {
            auto newOp = ExperimentalGSanAtomicRMWOp::create(
                b, op.getLoc(), op.getType(), op.getAtomicRmwOp(), op.getPtr(),
                op.getVal(), op.getMask(), op.getSem(), op.getScope());
            newOp->setAttrs(op->getAttrs());
            b.replaceOp(op, newOp);
          })
          .Case([&](tt::AtomicCASOp op) {
            auto newOp = ExperimentalGSanAtomicCASOp::create(
                b, op.getLoc(), op.getType(), op.getPtr(), op.getCmp(),
                op.getVal(), /*mask=*/Value(), op.getSem(), op.getScope());
            newOp->setAttrs(op->getAttrs());
            b.replaceOp(op, newOp);
          })
          .Case([&](tt::AtomicPollOp op) { instrumentAtomicPoll(op); })
          .Case([&](tt::GridDependencyWaitOp op) {
            b.setInsertionPointAfter(op);
            ExperimentalGSanGridDependencyWaitOp::create(b, op.getLoc());
          })
          .Case([&](ttg::WarpSpecializeOp op) {
            op->setAttr(kDisableSetMaxRegisterAttr, builder.getUnitAttr());
          });
    });

    if (instrumentMBarriers)
      instrumentMBarrierOps(module, mbarrierScratch);
    instrumentClusterBarrierEquivalents(module, *hooks);
  }
};

} // namespace

} // namespace mlir::triton::instrument
