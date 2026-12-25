#include "Utilities.h"
#include "lib/Dialect/TritonGPU/Transforms/WarpSpecialization/PartitionAttrs.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Support/DebugStringHelper.h"
#include "mlir/Transforms/Passes.h"
#include "nvidia/include/Dialect/NVWS/IR/Dialect.h"
#include "nvidia/include/Dialect/NVWS/Transforms/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/OpInterfaces.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Partition.h"
#include "triton/Dialect/TritonGPU/Transforms/PartitionBuilder.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/Schedule.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/TMAUtilities.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace triton {

#define GEN_PASS_DEF_NVWSINSERTAREF
#include "nvidia/include/Dialect/NVWS/Transforms/Passes.h.inc"

namespace {

using namespace mlir;
using namespace triton::gpu;
using namespace triton::nvidia_gpu;
using namespace triton::nvws;

struct ProducedValueInfo {
  SetVector<int> partitions;
  Value result;
};

static bool isSubset(const SetVector<int> &ids,
                     const SetVector<int> &superset) {
  return llvm::all_of(ids, [&](int id) { return superset.contains(id); });
}

SmallVector<ProducedValueInfo> getProducedValues(Operation *op) {
  SmallVector<ProducedValueInfo> producedValues;

  if (!hasPartition(op))
    return {};

  // For ops without regions, all results share the same partition IDs
  auto partitionOutputs = op->getNumRegions() == 0
                              ? SmallVector<SetVector<int>, 4>(
                                    op->getNumResults(), getPartitionIds(op))
                              : getPartitionOutputs(op);

  for (auto result : op->getResults()) {
    if (isa<AsyncTokenType>(result.getType()))
      continue;
    producedValues.push_back(
        {partitionOutputs[result.getResultNumber()], result});
  }

  return producedValues;
};

template <typename AllocOp, typename LoadOp>
std::optional<std::pair<AllocOp, LoadOp>> isLoadAndAlloc(Value result) {
  auto alloc = result.getDefiningOp<AllocOp>();
  if (!alloc || !alloc.getSrc())
    return std::nullopt;
  if (auto load = alloc.getSrc().template getDefiningOp<LoadOp>();
      load && getPartitionIds(alloc) == getPartitionIds(load)) {
    // if alloc and load are in different partitions, they are treated as two
    // different producer operations.
    return std::make_pair(alloc, load);
  }
  return std::nullopt;
}

// if result is defined by descriptor_load followed by alloc, return the alloc
// and the load ops as a pair.
template <typename AllocOp> auto isDescLoadAndAlloc(Value result) {
  auto match = isLoadAndAlloc<AllocOp, triton::DescriptorOpInterface>(result);
  if (!match)
    return match;
  // The load is fused into the alloc's aref and erased. Its uses in other
  // partitions are rewired to the aref, but another use in the load's own
  // partitions (e.g. a second alloc) would be left dangling. Leave such allocs
  // to the generic local_alloc path, which keeps the load.
  auto [alloc, load] = *match;
  SetVector<int> loadPartitions = getPartitionIds(load);
  for (OpOperand &use : load->getResult(0).getUses()) {
    Operation *user = use.getOwner();
    if (user == alloc.getOperation() || !hasPartition(user))
      continue;
    if (llvm::all_of(getPartitionIds(&use),
                     [&](int id) { return loadPartitions.contains(id); }))
      return decltype(match)();
  }
  return match;
}

template <typename AllocOp> auto isGlobalLoadAndAlloc(Value result) {
  return isLoadAndAlloc<AllocOp, triton::LoadOp>(result);
}

static triton::nvidia_gpu::CLCTryCancelSyncOp getCLCTryCancel(Value result) {
  auto alloc = result.getDefiningOp<LocalAllocOp>();
  return alloc && alloc.getSrc()
             ? alloc.getSrc()
                   .getDefiningOp<triton::nvidia_gpu::CLCTryCancelSyncOp>()
             : triton::nvidia_gpu::CLCTryCancelSyncOp();
}

RankedTensorType getTensorTypeFromScalar(OpBuilder &builder, Value scalar) {
  auto mod = scalar.getParentRegion()->getParentOfType<ModuleOp>();
  auto nWarps = lookupNumWarps(mod);
  auto threadsPerWarp = triton::gpu::TritonGPUDialect::getThreadsPerWarp(mod);
  int CTAs = triton::gpu::TritonGPUDialect::getNumCTAs(mod);
  Attribute encoding = getDefaultBlockedEncoding(builder.getContext(), {1},
                                                 nWarps, threadsPerWarp, CTAs);
  return RankedTensorType::get({1}, scalar.getType(), encoding);
}

ArefCreateOp createAref(OpBuilder &builder, ProducedValueInfo &producedValue) {
  auto result = producedValue.result;

  auto getDescriptorBackedMemDescType =
      [](Value result, triton::DescriptorOpInterface descOp) {
        auto allocTy = cast<MemDescType>(result.getType());
        auto tensorType =
            cast<RankedTensorType>(descOp->getResult(0).getType());
        auto encoding =
            getEncodingFromDescriptor(descOp, tensorType, descOp.getDesc());
        return MemDescType::get(
            tensorType.getShape(), tensorType.getElementType(), encoding,
            allocTy.getMemorySpace(), allocTy.getMutableMemory());
      };

  auto getSmemDescType = [](RankedTensorType tensorType, Value tensorResult) {
    Attribute SharedMemorySpace =
        SharedMemorySpaceAttr::get(tensorType.getContext());
    Attribute encoding = tensorResult && tensorResult.getDefiningOp()
                             ? getSharedEncoding(tensorResult.getDefiningOp())
                             : getSharedEncoding(tensorType);
    auto memDescType =
        MemDescType::get(tensorType.getShape(), tensorType.getElementType(),
                         encoding, SharedMemorySpace);
    return memDescType;
  };

  MemDescType memDescType;
  if (auto opt = isDescLoadAndAlloc<LocalAllocOp>(result)) {
    memDescType = getDescriptorBackedMemDescType(result, opt->second);
  } else if (result.getDefiningOp<LocalAllocOp>()) {
    memDescType = dyn_cast<MemDescType>(result.getType());
  } else if (auto tensorType = dyn_cast<RankedTensorType>(result.getType())) {
    memDescType = getSmemDescType(tensorType, result);
  } else if (isa<FloatType, IntegerType>(result.getType())) {
    auto tensorType = getTensorTypeFromScalar(builder, result);
    memDescType = getSmemDescType(tensorType, Value());
  } else {
    std::string msg = "createAref: unsupported produced value type: " +
                      mlir::debugString(result.getType());
    llvm::report_fatal_error(msg.c_str());
  }

  auto clc = getCLCTryCancel(result);
  int depth = clc ? 2 : 1;
  MemDescType arefBufType = getMultiBufferedType(memDescType, depth);
  assert(isa<SharedMemorySpaceAttr>(arefBufType.getMemorySpace()));
  auto loc = result.getLoc();
  std::optional<int32_t> alignment =
      clc ? std::optional<int32_t>(16) : std::nullopt;
  auto alloc =
      triton::nvws::createAlloc(builder, loc, arefBufType, Value(), alignment);
  return createArefCreateOp(builder, {arefBufType}, {alloc->getResult(0)}, loc);
}

int getTxCount(Operation *descOp) {
  auto getTensorTypeAndDesc =
      [](Operation *op) -> std::pair<RankedTensorType, Value> {
    if (auto loadOp = dyn_cast<triton::DescriptorLoadOp>(op)) {
      return {loadOp.getType(), loadOp.getDesc()};
    } else if (auto gatherOp = dyn_cast<triton::DescriptorGatherOp>(op)) {
      return {gatherOp.getType(), gatherOp.getDesc()};
    } else {
      llvm_unreachable("Unsupported operation type");
    }
  };
  auto [tensorType, desc] = getTensorTypeAndDesc(descOp);
  auto encoding = getEncodingFromDescriptor(descOp, tensorType, desc);
  auto shapePerCTA = getShapePerCTA(encoding, tensorType.getShape());
  return product(shapePerCTA) *
         getIntOrFloatOrPtrBitWidth(tensorType.getElementType()) / 8;
}

void createNVWSDescriptorLoadOp(OpBuilder &builder, Operation *ttDescLoadOp,
                                Value dataBuf,
                                SetVector<int> const &producerPartitions,
                                Location loc) {
  auto txCount = getTxCount(ttDescLoadOp);
  if (auto descLoad = dyn_cast<triton::DescriptorLoadOp>(ttDescLoadOp)) {
    auto newDescLoad = triton::nvws::DescriptorLoadOp::create(
        builder, loc, descLoad.getDesc(), descLoad.getIndices(), txCount,
        dataBuf, descLoad.getCachePolicyAttr());
    newDescLoad->setAttrs(descLoad->getAttrs());
    setPartition(newDescLoad, producerPartitions);
  } else if (auto descGather =
                 dyn_cast<triton::DescriptorGatherOp>(ttDescLoadOp)) {
    auto newDescGather = triton::nvws::DescriptorGatherOp::create(
        builder, loc, descGather.getDesc(), descGather.getXOffsets(),
        descGather.getYOffset(), txCount, dataBuf);
    newDescGather->setAttrs(descGather->getAttrs());
    setPartition(newDescGather, producerPartitions);
  } else {
    llvm_unreachable("unknown descriptor op.");
  }
}

void createNVWSCLCTryCancelOp(OpBuilder &builder,
                              triton::nvidia_gpu::CLCTryCancelSyncOp clc,
                              Value dataBuf,
                              const SetVector<int> &producerPartitions,
                              StageCluster stageCluster) {
  triton::gpu::createInto<nvws::CLCTryCancelOp>(
      builder, clc.getLoc(), producerPartitions, stageCluster, dataBuf);
}

StageCluster getStageClusterForProducer(Value producedValue) {
  if (auto arg = dyn_cast<BlockArgument>(producedValue)) {
    Value prevProducedValue;
    do {
      prevProducedValue = producedValue;
      auto terminator = arg.getOwner()->getTerminator();
      if (!isa<scf::YieldOp>(terminator)) {
        return {};
      }
      auto loop = cast<LoopLikeOpInterface>(arg.getOwner()->getParentOp());
      auto firstLane =
          arg.getOwner()->getNumArguments() - loop.getRegionIterArgs().size();
      producedValue = terminator->getOperand(arg.getArgNumber() - firstLane);
      arg = dyn_cast<BlockArgument>(producedValue);
    } while (arg && prevProducedValue != producedValue);
  }

  if (auto opt = isDescLoadAndAlloc<LocalAllocOp>(producedValue)) {
    return getStageCluster(opt->second);
  } else if (auto opt = isGlobalLoadAndAlloc<LocalAllocOp>(producedValue)) {
    return getStageCluster(opt->second);
  } else if (auto op = producedValue.getDefiningOp()) {
    return getStageCluster(op);
  } else {
    return {};
  }
}

SmallVector<Operation *> createArefPut(OpBuilder &builder, ArefCreateOp aref,
                                       ProducedValueInfo producedValue) {
  auto loc = producedValue.result.getLoc();
  auto arefBufType = cast<MemDescType>(aref.getBuffers()[0].getType());
  Value result = producedValue.result;
  Type dataBufType = getBufferViewType(arefBufType, /*mutable*/ true);
  StageCluster stageCluster = getStageClusterForProducer(result);

  // elect a partition to put result into aref-buffer
  SetVector<int> producerPartitions;
  producerPartitions.insert(producedValue.partitions.front());

  Type token{builder.getType<AsyncTokenType>()};
  auto putEnterOp = triton::gpu::createInto<ArefPutEnterOp>(
      builder, loc, producerPartitions, stageCluster, aref,
      TypeRange{dataBufType}, token);
  auto dataBuf = putEnterOp.getBuffers()[0];

  auto producerKind = AsyncOp::NONE;
  SmallVector<Operation *> staleOps;
  if (auto opt = isDescLoadAndAlloc<LocalAllocOp>(result)) {
    auto [alloc, descOp] = *opt;
    createNVWSDescriptorLoadOp(builder, descOp, dataBuf, producerPartitions,
                               loc);
    producerKind = AsyncOp::TMALoad;
    staleOps.push_back(alloc);
    staleOps.push_back(descOp);
  } else if (isGlobalLoadAndAlloc<LocalAllocOp>(result)) {
    llvm_unreachable("cpasync not supported yet");
  } else if (auto alloc = result.getDefiningOp<LocalAllocOp>()) {
    if (auto clc = getCLCTryCancel(result)) {
      createNVWSCLCTryCancelOp(builder, clc, dataBuf, producerPartitions,
                               stageCluster);
      producerKind = AsyncOp::CLC;
      staleOps.push_back(alloc);
      staleOps.push_back(clc);
    } else {
      triton::gpu::createInto<LocalStoreOp>(builder, loc, producerPartitions,
                                            stageCluster, alloc.getSrc(),
                                            dataBuf);
      staleOps.push_back(alloc);
    }
  } else if (auto tensorType = dyn_cast<RankedTensorType>(result.getType())) {
    if (auto descOp = result.getDefiningOp<triton::DescriptorOpInterface>()) {
      createNVWSDescriptorLoadOp(builder, descOp, dataBuf, producerPartitions,
                                 loc);
      producerKind = AsyncOp::TMALoad;
      staleOps.push_back(descOp);
    } else if (auto loadOp = result.getDefiningOp<triton::LoadOp>()) {
      llvm_unreachable("cpasync not supported yet");
    } else {
      triton::gpu::createInto<LocalStoreOp>(builder, loc, producerPartitions,
                                            stageCluster, result, dataBuf);
      producerKind = AsyncOp::NONE;
    }
  } else if (isa<FloatType, IntegerType>(result.getType())) {
    auto tensorType = getTensorTypeFromScalar(builder, result);
    auto splatOp = triton::gpu::createInto<triton::SplatOp>(
        builder, loc, producerPartitions, stageCluster, tensorType, result);
    triton::gpu::createInto<LocalStoreOp>(builder, loc, producerPartitions,
                                          stageCluster, splatOp, dataBuf);
    producerKind = AsyncOp::NONE;
  } else {
    std::string msg = "createArefPut: unsupported produced value type: " +
                      mlir::debugString(result.getType());
    llvm::report_fatal_error(msg.c_str());
  }

  triton::gpu::createInto<ArefPutExitOp>(
      builder, loc, producerPartitions, stageCluster, aref,
      putEnterOp.getToken(),
      builder.getArrayAttr(SmallVector<Attribute>{
          AsyncOpAttr::get(aref.getContext(), producerKind)}));

  return staleOps;
};

SetVector<Operation *>
getTransitiveConsumers(Operation *op,
                       SetVector<int> const &consumerPartitions) {
  SetVector<Operation *> opConsumers;
  auto isMemDesc = [](auto res) { return isa<MemDescType>(res.getType()); };
  for (auto &use : op->getUses()) {
    if (llvm::count_if(use.getOwner()->getResults(), isMemDesc) > 0) {
      // Recurse into consumers of memdesc ops, since the liveness of the
      // produced value extends beyond such ops.
      auto consumers =
          getTransitiveConsumers(use.getOwner(), consumerPartitions);
      opConsumers.insert(consumers.begin(), consumers.end());
    } else {
      if (isSubset(getPartitionIds(&use), consumerPartitions)) {
        opConsumers.insert(use.getOwner());
        // If an op is defined before an inner loop and used inside, the loop
        // itself should be considered as an additional consumer. This is
        // necessary for persistent attention, where the load of Q is done
        // before the inner loop.
        opConsumers.insert(
            op->getBlock()->findAncestorOpInBlock(*use.getOwner()));
      }
    }
  }
  return opConsumers;
}

SmallVector<Operation *>
getTransitiveConsumers(const SetVector<Value> &results,
                       SetVector<int> const &consumerPartitions) {
  SetVector<Operation *> opSet;
  for (auto result : results) {
    if (isa<BlockArgument>(result)) {
      for (auto &use : result.getUses()) {
        if (isSubset(getPartitionIds(&use), consumerPartitions)) {
          opSet.insert(use.getOwner());
        }
      }
    } else {
      auto consumers =
          getTransitiveConsumers(result.getDefiningOp(), consumerPartitions);
      opSet.insert(consumers.begin(), consumers.end());
    }
  }
  return SmallVector<Operation *>{opSet.begin(), opSet.end()};
}

SmallVector<Attribute> getConsumerAsyncOpKinds(ArrayRef<Operation *> consumers,
                                               MLIRContext *ctx) {
  SetVector<AsyncOp> kindSet;
  for (auto consumer : consumers) {
    if (isa<scf::ForOp, scf::WhileOp>(consumer) && consumers.size() > 1) {
      // In this case, a getExit is placed after the consumer loop. The
      // corresponding async kind attributes should be determined from other
      // consumer ops in the loop.
      continue;
    }
    if (isa<WarpGroupDotOp>(consumer)) {
      kindSet.insert(AsyncOp::WGMMA);
    } else if (isa<MMAv5OpInterface>(consumer)) {
      kindSet.insert(AsyncOp::TC5MMA);
    } else {
      kindSet.insert(AsyncOp::NONE);
    }
  }

  SmallVector<Attribute> kindAttrs;
  for (auto kind : kindSet) {
    kindAttrs.push_back(AsyncOpAttr::get(ctx, kind));
  }

  return kindAttrs;
}

std::pair<StageCluster, StageCluster>
getEnterAndExitStageClustersOfUses(const SetVector<Value> &producedResults,
                                   std::function<bool(Operation *)> filterUse,
                                   scf::ForOp forOp) {
  CoarseSchedule coarseSchedule;
  if (!forOp || failed(coarseSchedule.deSerialize(forOp)) ||
      producedResults.empty()) {
    return std::make_pair(std::nullopt, std::nullopt);
  }

  SmallVector<Operation *> ops;
  for (auto res : producedResults) {
    if (auto blockArg = dyn_cast<BlockArgument>(res)) {
      // If the producer is a block argument, this means we need to communicate
      // iteration arguments from the producer partition in the previous
      // iteration to the consumer partition in the current iteration. There
      // must be only one produced result in this case.
      assert(producedResults.size() == 1);
      auto block = blockArg.getOwner();
      auto forOp = cast<scf::ForOp>(block->getParentOp());
      auto opnd = forOp.getYieldedValues()[blockArg.getArgNumber() - 1];
      auto op = opnd.getDefiningOp();
      auto stageCluster = getStageCluster(op);
      return std::make_pair(stageCluster, stageCluster);
    }
    auto op = res.getDefiningOp();
    // Look through aref.phi to the actual scheduled consumer.
    auto users = getTopLevelUsersInLoop(op, forOp, filterUse);
    auto phi = llvm::find_if(
        users, [](Operation *user) { return isa<ArefPhiOp>(user); });
    if (phi != users.end())
      op = *phi;
    ops.push_back(op);
  }

  auto firstOp =
      triton::getFirstUseOfPipelinedOp(ops, forOp, coarseSchedule, filterUse);
  auto lastOp =
      triton::getLastUseOfPipelinedOp(ops, forOp, coarseSchedule, filterUse);
  if (!firstOp || !lastOp) {
    // The only consumer can be the loop yield: the value escapes the loop
    // without a scheduled use. Anchor the get to the producer's stage cluster,
    // like the block-argument (loop-carried) path above.
    auto stageCluster = getStageCluster(ops.front());
    return std::make_pair(stageCluster, stageCluster);
  }

  return std::make_pair(getStageCluster(firstOp), getStageCluster(lastOp));
}

void createArefGet(OpBuilder &builder, Operation *loop, ArefCreateOp aref,
                   const SetVector<Value> &results,
                   const SetVector<int> &remotePartitions,
                   const SetVector<int> &consumerPartitions,
                   SmallVector<OpOperand *> &uses) {
  OpBuilder::InsertionGuard g(builder);
  // The vector "results" contains either
  // 1. One of local_load(desc_load()) or desc_load()
  // 2. Both of them
  // In the second case, we only need to emit one enter / exit since we know
  // that the two results are used by consumers in the same partition group.
  assert(results.size() == 1 || results.size() == 2);
  auto loc = results[0].getLoc();
  bool hasMemDesc = llvm::any_of(
      results, [](Value result) { return isa<MemDescType>(result.getType()); });
  SetVector<int> getPartitions =
      hasMemDesc ? consumerPartitions : remotePartitions;
  bool hasLocalConsumers = getPartitions.size() != consumerPartitions.size();

  scf::ForOp scheduledLoop;
  loop->walk([&](scf::ForOp op) {
    if (op->hasAttr(mlir::triton::kScheduledMaxStageAttrName))
      scheduledLoop = op;
  });

  auto filterUse = [&](Operation *user) {
    if (!hasPartition(user))
      return false;
    auto partitions = getPartitionIds(user);
    return partitions.getArrayRef() == consumerPartitions.getArrayRef();
  };

  // Filter results to include only those defined inside the scheduled loop
  // (if any). This is done because otherwise the result might not have its
  // last use (in either direction) inside the scheduled loop and we will not be
  // able to get `stageClusterEnter` and/or `stageClusterExit`.
  SetVector<Value> resultsInScheduledLoop;
  for (Value v : results) {
    if (Operation *defOp = v.getDefiningOp()) {
      if (scheduledLoop && scheduledLoop->isAncestor(defOp))
        resultsInScheduledLoop.insert(v);
    }
  }

  auto stageClusterEnterExit = getEnterAndExitStageClustersOfUses(
      resultsInScheduledLoop, filterUse, scheduledLoop);
  auto stageClusterEnter = stageClusterEnterExit.first;
  auto stageClusterExit = stageClusterEnterExit.second;
  auto clc = getCLCTryCancel(results[0]);
  if (clc) {
    auto markerAlloc = cast<LocalAllocOp>(results[0].getDefiningOp());
    auto markerLoad = cast<nvidia_gpu::CLCLoadResultOp>(
        *markerAlloc.getResult().getUsers().begin());
    stageClusterEnter = stageClusterExit = getStageCluster(markerLoad);
  }

  auto arefBufType = cast<MemDescType>(aref.getOperand(0).getType());
  Type bufferType = getBufferViewType(arefBufType, /*mutable*/ false);
  Type tokenType = builder.getType<AsyncTokenType>();
  auto getEnterOp = triton::gpu::createInto<ArefGetEnterOp>(
      builder, loc, getPartitions, stageClusterEnter, aref,
      TypeRange{bufferType}, tokenType);

  auto consumers = getTransitiveConsumers(results, consumerPartitions);
  assert(consumers.size() > 0);
  auto asyncKinds = getConsumerAsyncOpKinds(consumers, aref.getContext());
  Value dataBuf = getEnterOp.getBuffers()[0];
  Value token = getEnterOp.getToken();

  Operation *exitInsertPointAfter = nullptr;

  auto replaceUses = [&](Value result, Value remote) {
    Value replacement = remote;
    if (hasLocalConsumers) {
      replacement = triton::gpu::createInto<ArefPhiOp>(
          builder, loc, consumerPartitions, stageClusterEnter, result.getType(),
          result, remote);
    }

    for (auto use : uses)
      if (use->get() == result)
        use->set(replacement);
  };

  for (auto result : results) {
    if (auto localAlloc = result.getDefiningOp<LocalAllocOp>()) {
      if (clc) {
        auto markerLoad = cast<nvidia_gpu::CLCLoadResultOp>(
            *localAlloc.getResult().getUsers().begin());
        markerLoad.getSrcMutable().set(dataBuf);
        exitInsertPointAfter = markerLoad;
      } else {
        // local_alloc communication propagates a different remote memdesc type,
        // so it cannot form a same-typed aref.phi for overlapping consumers.
        assert(!hasLocalConsumers &&
               "expected local_alloc consumers to be fully remote");
        auto callback = [&](Operation *oldOp, Operation *newOp) {
          auto oldPartitions = getPartitionIds(oldOp);
          // The replacement must not shrink the partition set: a merged group
          // widens it to the union of the overlapping remote sets.
          assert(llvm::all_of(oldPartitions, [&](int id) {
            return remotePartitions.contains(id);
          }));
          setPartition(newOp, remotePartitions);
        };
        replaceUsesAndPropagateType(builder, localAlloc, dataBuf, callback);
      }
    } else if (isa<RankedTensorType>(result.getType())) {
      auto localLoadOp = triton::gpu::createInto<LocalLoadOp>(
          builder, loc, remotePartitions, stageClusterEnter, result.getType(),
          dataBuf);
      replaceUses(result, localLoadOp.getResult());
      if (dataBuf.hasOneUse()) {
        // If there is only one consumer for dataBuf, it is localLoadOp created
        // above, and we hit this code path, the empty barrier can be released
        // after local load.
        exitInsertPointAfter = localLoadOp;
      }
    } else if (isa<FloatType, IntegerType>(result.getType())) {
      auto tensorType = getTensorTypeFromScalar(builder, result);
      auto localLoadOp = triton::gpu::createInto<LocalLoadOp>(
          builder, loc, remotePartitions, stageClusterEnter, tensorType,
          dataBuf);
      auto scalar = triton::gpu::createInto<triton::UnsplatOp>(
          builder, loc, remotePartitions, stageClusterEnter, localLoadOp);
      replaceUses(result, scalar);
      exitInsertPointAfter = localLoadOp;
    } else {
      std::string msg = "createArefGet: unsupported produced value type: " +
                        mlir::debugString(result.getType());
      llvm::report_fatal_error(msg.c_str());
    }
  }

  if (exitInsertPointAfter == nullptr) {
    PostDominanceInfo dom(loop);
    exitInsertPointAfter = findNearestCommonPostDominator(consumers, dom);
  }

  builder.setInsertionPointAfter(exitInsertPointAfter);

  triton::gpu::createInto<ArefGetExitOp>(builder, loc, getPartitions,
                                         stageClusterExit, aref, token,
                                         builder.getArrayAttr(asyncKinds));
};

Operation *getEarliestUserInBlock(Block *block, ArrayRef<OpOperand *> uses) {
  OpOperand *use =
      *llvm::min_element(uses, [block](OpOperand *lhs, OpOperand *rhs) {
        auto lhsOwner = block->findAncestorOpInBlock(*lhs->getOwner());
        auto rhsOwner = block->findAncestorOpInBlock(*rhs->getOwner());
        return lhsOwner->isBeforeInBlock(rhsOwner);
      });
  return block->findAncestorOpInBlock(*use->getOwner());
}

bool insertArefs(OpBuilder &builder, LoopLikeOpInterface loop, Block *block,
                 ProducedValueInfo producedValue) {
  // Group uses of local_alloc(desc_load()) or desc_load() results by consumer
  // partitions.
  struct ConsumerGroup {
    SetVector<int> consumers;
    SetVector<Value> results;
    SmallVector<OpOperand *> uses;
    // Consumer partitions that do not contain the producer.
    SetVector<int> remote;
    bool hasLocalConsumer = false;
    bool hasMemDesc = false;
  };
  SmallVector<ConsumerGroup> consumerGroups;
  auto processResultUses = [&](Value result) {
    for (auto &use : result.getUses()) {
      auto user = use.getOwner();
      // Do not recursively communicate through the aref.phi boundary.
      if (isa<ArefPhiOp>(user))
        continue;
      // Ignore uses outside warp specialization.
      if (!hasPartition(user))
        continue;
      auto userPartitions = getPartitionIds(&use);
      bool hasRemoteConsumer = llvm::any_of(userPartitions, [&](int id) {
        return !producedValue.partitions.contains(id);
      });
      if (hasRemoteConsumer) {
        auto it =
            llvm::find_if(consumerGroups, [&](const ConsumerGroup &group) {
              return group.consumers.getArrayRef() ==
                     userPartitions.getArrayRef();
            });
        if (it == consumerGroups.end()) {
          consumerGroups.push_back({userPartitions, {}, {}});
          it = std::prev(consumerGroups.end());
          for (int id : userPartitions) {
            if (producedValue.partitions.contains(id))
              it->hasLocalConsumer = true;
            else
              it->remote.insert(id);
          }
        }
        it->results.insert(result);
        it->uses.push_back(&use);
        it->hasMemDesc |= isa<MemDescType>(result.getType());
      }
    }
  };

  processResultUses(producedValue.result);

  if (auto opt = isDescLoadAndAlloc<LocalAllocOp>(producedValue.result)) {
    // Process the register use as well
    auto alloc = opt->first;
    processResultUses(alloc.getSrc());
  }

  if (consumerGroups.empty()) {
    return false;
  }

  ArefCreateOp aref;
  {
    OpBuilder::InsertionGuard g(builder);
    auto wsLoop = getOuterWSLoop(loop);
    builder.setInsertionPoint(wsLoop);
    aref = createAref(builder, producedValue);
  }

  auto staleOps = createArefPut(builder, aref, producedValue);

  // Consumer groups that fetch into overlapping remote partition sets must
  // share one get: otherwise a partition can contain two get enters for the
  // same aref and AssignStagePhase advances the stage/phase counter twice,
  // although the producer writes one slot per iteration. MemDesc groups merge
  // only when every group is fully remote: local_alloc communication cannot
  // form an aref.phi.
  SmallVector<ConsumerGroup> mergedGroups;
  for (ConsumerGroup &group : consumerGroups)
    mergedGroups.push_back(group);

  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t i = 0; i < mergedGroups.size() && !changed; ++i) {
      for (size_t j = i + 1; j < mergedGroups.size(); ++j) {
        // Never mix memdesc and non-memdesc groups: their get buffer
        // propagation paths differ.
        if (mergedGroups[i].hasMemDesc != mergedGroups[j].hasMemDesc)
          continue;
        if (mergedGroups[i].hasMemDesc && (mergedGroups[i].hasLocalConsumer ||
                                           mergedGroups[j].hasLocalConsumer))
          continue;
        bool overlaps = llvm::any_of(mergedGroups[i].remote, [&](int id) {
          return mergedGroups[j].remote.contains(id);
        });
        if (!overlaps)
          continue;
        auto &dst = mergedGroups[i];
        auto &src = mergedGroups[j];
        dst.remote.insert(src.remote.begin(), src.remote.end());
        dst.hasLocalConsumer |= src.hasLocalConsumer;
        dst.results.insert(src.results.begin(), src.results.end());
        dst.uses.append(src.uses.begin(), src.uses.end());
        // A memdesc group's consumer set is only updated here; a fully remote
        // group's set equals its remote set.
        dst.consumers.insert(src.consumers.begin(), src.consumers.end());
        mergedGroups.erase(mergedGroups.begin() + j);
        changed = true;
        break;
      }
    }
  }

  for (ConsumerGroup &group : mergedGroups) {
    // A group with local consumers needs a phi whose partition set is the
    // producer set union the remote set, per ArefPhiOp's invariant. A fully
    // remote group fetches directly into the remote partitions.
    if (!group.hasMemDesc) {
      if (group.hasLocalConsumer) {
        group.consumers = producedValue.partitions;
        group.consumers.insert(group.remote.begin(), group.remote.end());
      } else {
        group.consumers = group.remote;
      }
    }
    OpBuilder::InsertionGuard g(builder);
    auto earliestUser = getEarliestUserInBlock(block, group.uses);
    builder.setInsertionPoint(earliestUser);
    createArefGet(builder, loop, aref, group.results, group.remote,
                  group.consumers, group.uses);
  }

  for (auto op : staleOps) {
    op->erase();
  }

  return true;
}

} // namespace

class NVWSArefInsertion
    : public triton::impl::NVWSInsertArefBase<NVWSArefInsertion> {
public:
  void runOnFunction(triton::FuncOp func) {
    SmallVector<LoopLikeOpInterface> loops;
    func.walk([&](LoopLikeOpInterface loop) {
      if (isa<scf::ForOp, scf::WhileOp>(loop.getOperation()) &&
          loop->hasAttr(triton::kWarpSpecializeAttrName) &&
          hasPartition(loop)) {
        loops.push_back(loop);
      }
    });

    for (LoopLikeOpInterface loop : loops) {
      loop->walk([&](LoopLikeOpInterface carriedLoop) {
        if (!isa<scf::ForOp, scf::WhileOp>(carriedLoop.getOperation()))
          return;

        // Communicate loop-carried values from the producer partition in the
        // previous iteration to consumers in the current iteration.
        auto body = &carriedLoop.getLoopRegions().back()->front();
        auto args = body->getArguments().take_back(
            carriedLoop.getRegionIterArgs().size());
        for (auto [lane, arg] : llvm::enumerate(args)) {
          if (isa<RankedTensorType, FloatType, IntegerType>(arg.getType())) {
            auto producerPartition = getPartitionOutputs(carriedLoop)[lane];
            ProducedValueInfo producedValue{producerPartition, arg};
            OpBuilder builder(carriedLoop);
            builder.setInsertionPointToStart(body);
            insertArefs(builder, loop, body, producedValue);
          }
        }
      });

      // To handle cases where desc_load result in registers is used as is in
      // addition to being consumed by local_alloc op, we process
      // local_alloc(desc_load()) first, followed by remaining register uses of
      // desc_load results.
      SmallVector<Operation *> memoryOps;
      loop->walk([&](Operation *op) {
        if (op->getNumResults() > 0 &&
            (isDescLoadAndAlloc<LocalAllocOp>(op->getResult(0)) ||
             isa<LocalAllocOp>(op))) {
          memoryOps.push_back(op);
        }
      });

      for (auto op : memoryOps) {
        auto producedValues = getProducedValues(op);
        for (auto producedValue : producedValues) {
          OpBuilder builder(op);
          insertArefs(builder, loop, op->getBlock(), producedValue);
        }
      }

      // handle non-tmem ops in the loop, including uses of desc_load results.
      loop->walk([&](Operation *op) {
        if (op == loop ||
            isa<MMAv5OpInterface, TMEMAllocOp, TMEMStoreOp,
                ::mlir::triton::nvidia_gpu::CLCTryCancelSyncOp,
                nvidia_gpu::CLCLoadResultOp, nvidia_gpu::CLCIsCanceledOp,
                nvidia_gpu::CLCGetProgramIdOp>(op)) {
          return WalkResult::advance();
        }
        auto producedValues = getProducedValues(op);
        for (auto producedValue : producedValues) {
          OpBuilder builder(op);
          builder.setInsertionPointAfter(op);
          insertArefs(builder, loop, op->getBlock(), producedValue);
        }
        return WalkResult::advance();
      });
    }
  }

  void runOnOperation() override {
    getOperation().walk([&](triton::FuncOp func) { runOnFunction(func); });
  }
};

} // namespace triton
} // namespace mlir
