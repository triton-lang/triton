#include "triton/Conversion/TritonInstrumentToLLVM/GSanTargetHooks.h"
#include "PatternTritonGPUOpToLLVM.h"
#include "TargetInfo.h"
#include "python/triton/experimental/gsan/src/GSan.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"

namespace mlir::triton::AMD {
namespace {

constexpr unsigned kPrivateAddrSpace = 5;

class AMDGSanTargetHooks : public GSanTargetHooks {
public:
  explicit AMDGSanTargetHooks(const TargetInfo &targetInfo)
      : targetInfo(targetInfo) {}

  // Allocas must be in the private address space, and are placed in the entry
  // block so they stay static.
  Value createArgBuffer(ConversionPatternRewriter &rewriter, Location loc,
                        Type ty) const override {
    auto *ctx = rewriter.getContext();
    Value buffer;
    {
      RewriterBase::InsertionGuard guard(rewriter);
      auto funcOp = rewriter.getInsertionBlock()
                        ->getParentOp()
                        ->getParentOfType<FunctionOpInterface>();
      if (!funcOp)
        funcOp = cast<FunctionOpInterface>(
            rewriter.getInsertionBlock()->getParentOp());
      rewriter.setInsertionPointToStart(&funcOp.getFunctionBody().front());
      TritonLLVMOpBuilder b(loc, rewriter);
      buffer =
          LLVM::AllocaOp::create(rewriter, loc, ptr_ty(ctx, kPrivateAddrSpace),
                                 ty, b.i32_val(1), /*alignment=*/0);
    }
    TritonLLVMOpBuilder b(loc, rewriter);
    return b.addrspacecast(ptr_ty(ctx), buffer);
  }

  // Keep synchronization visible to warp-specialization lowering. Its default
  // group initializes the block clock before the dispatch barrier releases
  // worker regions. Runtime-internal whole-CTA barriers would wait for workers
  // already parked in the dispatch loop, so only the leader calls the runtime,
  // as a one-thread block (gsan::kLeaderOnlyBarrierId).
  void emitInitCall(ConversionPatternRewriter &rewriter, Location loc,
                    LLVM::LLVMFuncOp func, ValueRange launchArgs,
                    ValueRange trailingArgs, int numThreads) const override {
    keepSharedMemoryAllocated(rewriter, loc);
    emitLeaderCall(rewriter, loc, func, launchArgs, trailingArgs);
  }

  // Any wave may have written slot state under a workgroup-scope lock, so
  // every wave releases at GPU scope before the leader publishes and frees the
  // slot (the next owner may run on another XCD).
  void emitStreamClockCall(ConversionPatternRewriter &rewriter, Location loc,
                           LLVM::LLVMFuncOp func, ValueRange launchArgs,
                           ValueRange trailingArgs,
                           int numThreads) const override {
    TritonLLVMOpBuilder b(loc, rewriter);
    targetInfo.releaseBeforeAtomicBarrier(loc, rewriter, MemSyncScope::GPU);
    b.barrier(triton::gpu::AddrSpace::Local);
    emitLeaderCall(rewriter, loc, func, launchArgs, trailingArgs);
    b.barrier(triton::gpu::AddrSpace::Local);
  }

  // Lanes of a wave cannot spin on each other's locks, so lanes with `pred`
  // run the body one at a time (a "waterfall" over a ballot of pending lanes).
  SmallVector<Value> emitLockedLaneRegion(
      ConversionPatternRewriter &rewriter, Location loc, Value pred,
      TypeRange resultTys,
      llvm::function_ref<SmallVector<Value>()> body) const override {
    auto *ctx = rewriter.getContext();
    TritonLLVMOpBuilder b(loc, rewriter);
    Value initPending = pred ? pred : b.true_val();
    // Seed with zero, not undef: results are temporally divergent, and an
    // undef seed lets uniformity analysis treat them as uniform, so the
    // backend keeps one copy and drops the per-lane values.
    SmallVector<Value> initResults;
    for (Type ty : resultTys)
      initResults.push_back(LLVM::ZeroOp::create(rewriter, loc, ty));

    // prev -> header(pending, results) -> check -> crit -> header
    //                                \-> exit(results)  \-> header
    Block *prevBlock = rewriter.getInsertionBlock();
    Block *exitBlock = prevBlock->splitBlock(rewriter.getInsertionPoint());
    SmallVector<Value> results;
    for (Type ty : resultTys)
      results.push_back(exitBlock->addArgument(ty, loc));

    SmallVector<Type> headerArgTys{i1_ty};
    headerArgTys.append(resultTys.begin(), resultTys.end());
    SmallVector<Location> headerArgLocs(headerArgTys.size(), loc);
    Block *headerBlock =
        rewriter.createBlock(exitBlock, headerArgTys, headerArgLocs);
    Block *checkBlock = rewriter.createBlock(exitBlock);
    Block *critBlock = rewriter.createBlock(exitBlock);

    rewriter.setInsertionPointToEnd(prevBlock);
    SmallVector<Value> initArgs{initPending};
    initArgs.append(initResults);
    LLVM::BrOp::create(rewriter, loc, initArgs, headerBlock);

    rewriter.setInsertionPointToEnd(headerBlock);
    Value pending = headerBlock->getArgument(0);
    SmallVector<Value> carried(headerBlock->getArguments().drop_front());
    unsigned waveSize = triton::gpu::lookupThreadsPerWarp(rewriter);
    Type maskTy = IntegerType::get(ctx, waveSize);
    Value pendingMask = targetInfo.ballot(rewriter, loc, maskTy, pending);
    Value anyPending = b.icmp_ne(pendingMask, b.int_val(waveSize, 0));
    LLVM::CondBrOp::create(rewriter, loc, anyPending, checkBlock, ValueRange{},
                           exitBlock, carried);

    rewriter.setInsertionPointToEnd(checkBlock);
    Value leader = LLVM::CountTrailingZerosOp::create(rewriter, loc, maskTy,
                                                      pendingMask, false);
    leader = waveSize > 32 ? b.trunc(i32_ty, leader) : leader;
    Value isLeader = b.icmp_eq(getLaneId(rewriter, loc), leader);
    SmallVector<Value> notLeaderArgs{pending};
    notLeaderArgs.append(carried);
    LLVM::CondBrOp::create(rewriter, loc, isLeader, critBlock, ValueRange{},
                           headerBlock, notLeaderArgs);

    rewriter.setInsertionPointToEnd(critBlock);
    SmallVector<Value> bodyResults = body();
    assert(bodyResults.size() == resultTys.size());
    SmallVector<Value> doneArgs{b.false_val()};
    doneArgs.append(bodyResults);
    LLVM::BrOp::create(rewriter, loc, doneArgs, headerBlock);

    rewriter.setInsertionPointToStart(exitBlock);
    return results;
  }

  bool supportsUserAtomicRMW(RMWOp rmwOp, MemSemantic sem) const override {
    return matchAtomicOp(rmwOp) && getMemoryOrdering(sem);
  }

  Value emitUserAtomicRMW(ConversionPatternRewriter &rewriter, Location loc,
                          Type valueElemTy, Value ptr, Value val, RMWOp rmwOp,
                          MemSemantic sem, MemSyncScope scope,
                          Value pred) const override {
    auto binOp = matchAtomicOp(rmwOp);
    auto ordering = getMemoryOrdering(sem);
    if (!binOp || !ordering)
      llvm_unreachable("supportsUserAtomicRMW rejects this atomic RMW");
    StringRef syncScope = targetInfo.getAtomicSyncScope(scope);
    TritonLLVMOpBuilder b(loc, rewriter);
    return emitPredicated(rewriter, loc, pred, ValueRange{b.undef(valueElemTy)},
                          [&] {
                            unsigned alignment =
                                valueElemTy.getIntOrFloatBitWidth() / 8;
                            Value old = LLVM::AtomicRMWOp::create(
                                rewriter, loc, *binOp, ptr, val, *ordering,
                                syncScope, alignment);
                            return SmallVector<Value>{old};
                          })
        .front();
  }

  Value emitUserAtomicCAS(ConversionPatternRewriter &rewriter, Location loc,
                          Type valueElemTy, Value ptr, Value cmp, Value val,
                          MemSemantic sem, MemSyncScope scope,
                          Value pred) const override {
    TritonLLVMOpBuilder b(loc, rewriter);
    StringRef syncScope = targetInfo.getAtomicSyncScope(scope);
    auto successOrdering = *getMemoryOrdering(sem);
    // A failed CAS still reads, so keep acquire semantics on failure.
    bool hasAcquire =
        sem == MemSemantic::ACQUIRE || sem == MemSemantic::ACQUIRE_RELEASE;
    auto failureOrdering = hasAcquire ? LLVM::AtomicOrdering::acquire
                                      : LLVM::AtomicOrdering::monotonic;
    unsigned nBits = valueElemTy.getIntOrFloatBitWidth();
    Type intTy = IntegerType::get(rewriter.getContext(), nBits);
    Value cmpInt = valueElemTy == intTy ? cmp : b.bitcast(cmp, intTy);
    Value valInt = valueElemTy == intTy ? val : b.bitcast(val, intTy);
    Value oldInt =
        emitPredicated(rewriter, loc, pred, ValueRange{b.undef(intTy)}, [&] {
          auto cas = LLVM::AtomicCmpXchgOp::create(
              rewriter, loc, ptr, cmpInt, valInt, successOrdering,
              failureOrdering, syncScope, /*alignment=*/nBits / 8);
          return SmallVector<Value>{b.extract_val(intTy, cas, 0)};
        }).front();
    return valueElemTy == intTy ? oldInt : b.bitcast(oldInt, valueElemTy);
  }

  // Descriptors are SSA structs, including positioned bounds and pred. Spill
  // the current value at the access site so loops and branches retain their
  // dynamic descriptor state without tracing defining operations.
  Value materializeDescriptorArg(ConversionPatternRewriter &rewriter,
                                 Location loc, Value desc) const override {
    Value storage = createArgBuffer(rewriter, loc, desc.getType());
    TritonLLVMOpBuilder b(loc, rewriter);
    b.store(desc, storage);
    return storage;
  }

  // TDM gathers and scatters move whole rows of any 2-D block.
  bool isSupportedIndexedDescriptorBlock(
      ArrayRef<int64_t> blockShape) const override {
    return blockShape.size() == 2;
  }

  // Each CTA of a multi-CTA kernel issues a TDM copy for its own slice of the
  // block, and checks that slice.
  GSanDescriptorCTASlice
  getDescriptorCTASlice(ConversionPatternRewriter &rewriter, Location loc,
                        TensorDescType descTy, int numCTAs) const override {
    if (numCTAs == 1)
      return {{}, llvm::to_vector(descTy.getShape())};
    auto layout = triton::gpu::toLinearLayoutIgnoringPadding(
        descTy.getShape(), descTy.getSharedLayout());
    auto block = rewriter.getStringAttr("block");
    auto cga = layout.sublayout({block}, to_vector(layout.getOutDimNames()));
    auto offsets =
        applyLinearLayout(loc, rewriter, cga,
                          {{block, targetInfo.getClusterCTAId(rewriter, loc)}});
    return {
        llvm::map_to_vector(offsets, [](auto offset) { return offset.second; }),
        triton::gpu::getShapePerCTA(descTy.getSharedLayout(),
                                    descTy.getShape())};
  }

  std::pair<Value, int>
  getDescriptorCheckWarp(ConversionPatternRewriter &rewriter, Location loc,
                         int numWarps, int numCTAs) const override {
    return {getLaneAndWarpId(rewriter, loc).second, numWarps};
  }

  // Cluster arrive/wait on AMD is execution-only, with no memory fence. After
  // the representative CTA stores replicated data and the cluster barrier, a
  // replicated load in another CTA is unordered with that store and may read
  // stale data; checking each reading CTA reports this race.
  bool checksReplicatedLoadsPerCTA() const override { return true; }

private:
  // AMD LDS is static: an empty side-effecting asm references global_smem so
  // LLVM keeps the GSan LDS reservation, which limits residency.
  void keepSharedMemoryAllocated(ConversionPatternRewriter &rewriter,
                                 Location loc) const {
    auto *ctx = rewriter.getContext();
    auto funcOp = rewriter.getInsertionBlock()
                      ->getParentOp()
                      ->getParentOfType<FunctionOpInterface>();
    if (!funcOp)
      funcOp = cast<FunctionOpInterface>(
          rewriter.getInsertionBlock()->getParentOp());
    TritonLLVMOpBuilder b(loc, rewriter);
    Value smem = b.ptrtoint(i32_ty, LLVM::getStackPointer(rewriter, funcOp));
    LLVM::InlineAsmOp::create(
        rewriter, loc, LLVM::LLVMVoidType::get(ctx), ValueRange{smem},
        /*asm_string=*/"", /*constraints=*/"s",
        /*has_side_effects=*/true, /*is_align_stack=*/false,
        LLVM::TailCallKind::None, /*convergent=*/false,
        LLVM::AsmDialectAttr::get(ctx, LLVM::AsmDialect::AD_ATT),
        /*operand_attrs=*/ArrayAttr::get(ctx, {}));
  }

  void emitLeaderCall(ConversionPatternRewriter &rewriter, Location loc,
                      LLVM::LLVMFuncOp func, ValueRange launchArgs,
                      ValueRange trailingArgs) const {
    TritonLLVMOpBuilder b(loc, rewriter);
    Value leader = b.icmp_eq(getThreadId(rewriter, loc), b.i32_val(0));
    SmallVector<Value> args(launchArgs);
    args.append({b.i32_val(0), b.i32_val(1),
                 b.i32_val(static_cast<int32_t>(gsan::kLeaderOnlyBarrierId))});
    args.append(trailingArgs.begin(), trailingArgs.end());
    emitPredicated(rewriter, loc, leader, ValueRange{}, [&] {
      b.call(func, args);
      return SmallVector<Value>{};
    });
  }

  const TargetInfo &targetInfo;
};

} // namespace

std::unique_ptr<GSanTargetHooks>
createGSanTargetHooks(const TargetInfo &targetInfo) {
  return std::make_unique<AMDGSanTargetHooks>(targetInfo);
}

} // namespace mlir::triton::AMD
