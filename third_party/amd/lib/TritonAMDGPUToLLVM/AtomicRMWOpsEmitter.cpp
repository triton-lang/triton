#include "Utility.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include "AtomicRMWOpsEmitter.h"

using namespace triton::AMD;

namespace {

Value generateI32DppMove(RewriterBase &rewriter, Value val, int dppCtrl,
                         int rowMask = 0b1111,  // enable all rows
                         int bankMask = 0b1111, // enable all banks
                         bool boundCtrl = false) {
  assert(val.getType().isInteger(32));
  auto loc = val.getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Value old = b.i32_val(0);
  auto dppMovOp = ROCDL::DPPUpdateOp::create(
      rewriter, loc, i32_ty, old, val, dppCtrl, rowMask, bankMask, boundCtrl);
  return dppMovOp.getResult();
}

Value shiftLeftI32ByDpp(RewriterBase &rewriter, Value val) {
  return generateI32DppMove(rewriter, val, 0x101); // shift left
}

Value shiftRightI32ByDpp(RewriterBase &rewriter, Value val) {
  return generateI32DppMove(rewriter, val, 0x111); // shift right 1 lane
}

// Returns the integer type of a ballot result: i32 for wave32, i64 for wave64.
Type getBallotType(RewriterBase &rewriter) {
  return int_ty(mlir::triton::gpu::lookupThreadsPerWarp(rewriter));
}

// Returns the number of set bits in the wave-sized `mask` as an i32.
Value genPopcount(RewriterBase &rewriter, Value mask) {
  auto loc = mask.getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Value cnt = LLVM::CtPopOp::create(rewriter, loc, mask.getType(), mask);
  return mask.getType().isInteger(32) ? cnt : b.trunc(i32_ty, cnt);
}

Value genReadFirstLane(RewriterBase &rewriter, Value v) {
  auto loc = v.getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  std::string intrinsic = "llvm.amdgcn.readfirstlane";
  return LLVM::createLLVMIntrinsicCallOp(rewriter, loc, intrinsic, i32_ty, v)
      ->getResult(0);
}

Value genPermute(RewriterBase &rewriter, Value v, Value dst) {
  auto loc = v.getLoc();
  std::string intrinsic = "llvm.amdgcn.ds.permute";
  return LLVM::createLLVMIntrinsicCallOp(rewriter, loc, intrinsic, i32_ty,
                                         ValueRange{dst, v})
      ->getResult(0);
}

Value genBPermute(RewriterBase &rewriter, Value v, Value dst) {
  auto loc = v.getLoc();
  std::string intrinsic = "llvm.amdgcn.ds.bpermute";
  return LLVM::createLLVMIntrinsicCallOp(rewriter, loc, intrinsic, i32_ty,
                                         ValueRange{dst, v})
      ->getResult(0);
}

template <typename Generator, typename... Values>
Value genI32TiledOp(RewriterBase &rewriter, Generator genCall, Value argToSplit,
                    Values... args) {
  auto loc = argToSplit.getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Type ty = argToSplit.getType();
  size_t tySize = ty.getIntOrFloatBitWidth();
  size_t i32Size = i32_ty.getIntOrFloatBitWidth();
  size_t count = tySize / i32Size;
  assert(tySize % i32Size == 0 && count > 0 &&
         "Unalligned types are not supported yet.");
  Type i32VecValTy = vec_ty(i32_ty, count);
  Value vec = b.undef(i32VecValTy);
  Value valCasted = b.bitcast(argToSplit, i32VecValTy);
  for (int i = 0; i < count; i++) {
    Value subVal = b.extract_element(i32_ty, valCasted, b.i32_val(i));
    Value result = genCall(rewriter, subVal, args...);
    vec = b.insert_element(i32VecValTy, vec, result, b.i32_val(i));
  }
  return b.bitcast(vec, ty);
}

// Returns the number of set bits in the wave-sized `mask` that belong to lanes
// lower than the current one.
Value genMbcnt(RewriterBase &rewriter, Value mask) {
  auto loc = mask.getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  bool isWave32 = mask.getType().isInteger(32);
  Value maskLo = isWave32 ? mask : b.trunc(i32_ty, mask);
  Value mbcntLoRes =
      ROCDL::MbcntLoOp::create(rewriter, loc, i32_ty, maskLo, b.i32_val(0),
                               /*arg_attrs=*/{}, /*res_attrs=*/{});
  if (isWave32)
    return mbcntLoRes;
  Value maskHi = b.trunc(i32_ty, b.lshr(mask, b.i64_val(32)));
  return ROCDL::MbcntHiOp::create(rewriter, loc, i32_ty, maskHi, mbcntLoRes,
                                  /*arg_attrs=*/{}, /*res_attrs=*/{});
}
} // namespace

namespace mlir::LLVM::AMD {

Value AtomicRMWEmitter::emitAtomicRMW(RewriterBase &rewriter, Value rmwPtr,
                                      Value valElem, Value rmwMask,
                                      bool enableIntraWaveReduce) const {
  auto loc = rmwPtr.getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Type retType = valElem.getType();
  Value undefVal = b.undef(retType);
  // Build blocks to bypass the atomic instruction for ~rmwMask.
  auto *curBlock = rewriter.getInsertionBlock();
  auto *endBlock = curBlock->splitBlock(rewriter.getInsertionPoint());
  auto *atomicBlock = rewriter.createBlock(
      curBlock->getParent(), std::next(Region::iterator(curBlock)));
  endBlock->addArgument({retType}, {loc});

  rewriter.setInsertionPointToEnd(curBlock);

  // intraWave reduce optimization for atomic ops needs all active threads
  // at the beginning of a wave. This is achieved as:
  // 1. Ballot the mask; each active lane's destination is the number of
  //    active lanes below it (mbcnt), and inactive lanes go to the last lane.
  // 2. Call ds_permute to move active lanes to the beginning of a wave.
  // 3. Update mask of each lane: lane < number of active lanes.
  if (enableIntraWaveReduce) {
    Value maskFlag =
        targetInfo.ballot(rewriter, loc, getBallotType(rewriter), rmwMask);
    Value waveSize =
        b.i32_val(mlir::triton::gpu::lookupThreadsPerWarp(rewriter));
    Value idx = b.select(rmwMask, genMbcnt(rewriter, maskFlag),
                         b.sub(waveSize, b.i32_val(1)));
    idx = b.mul(idx, b.i32_val(4));
    valElem = genI32TiledOp(rewriter, genPermute, valElem, idx);
    Value castedAddr = b.ptrtoint(i64_ty, rmwPtr);
    castedAddr = genI32TiledOp(rewriter, genPermute, castedAddr, idx);
    rmwPtr = b.inttoptr(rmwPtr.getType(), castedAddr);

    // update mask
    Value numActiveLanes = genPopcount(rewriter, maskFlag);

    Value laneID = b.urem(getThreadId(rewriter, loc), waveSize);
    rmwMask = b.icmp_ult(laneID, numActiveLanes);
  }

  LLVM::CondBrOp::create(rewriter, loc, rmwMask, atomicBlock, endBlock,
                         undefVal);

  rewriter.setInsertionPointToEnd(atomicBlock);
  Value atom =
      enableIntraWaveReduce
          ? atomicIntraWaveReduce(rewriter, rmwPtr, valElem, binOp, memOrder,
                                  scopeStr.c_str())
          : LLVM::AtomicRMWOp::create(rewriter, loc, binOp, rmwPtr, valElem,
                                      memOrder, scopeStr.c_str())
                .getResult();

  LLVM::BrOp::create(rewriter, loc, atom, endBlock);
  rewriter.setInsertionPointToStart(endBlock);

  return endBlock->getArgument(0);
}

Value AtomicRMWEmitter::emitPairedAtomicForEvenTID(RewriterBase &rewriter,
                                                   Value rmwPtr, Value valElem,
                                                   Value rmwMask) const {
  auto loc = rmwPtr.getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Value i64Ones = b.i64_val(~uint64_t(0));
  Value isOddI32 = b.urem(getThreadId(rewriter, loc), b.i32_val(2));
  // First check if odd threads hold adjacent ptrs to even ones.
  Value castedAddr = b.ptrtoint(i64_ty, rmwPtr);
  // Set casted addr to all ones if the thread is disabled.
  castedAddr = b.select(rmwMask, castedAddr, i64Ones);

  Type valueElemTy = valElem.getType();
  Type packF16Ty = vec_ty(valueElemTy, 2);

  // Move %val to left neighbour to proceed packed atomic further.
  Value packedVal = b.null(packF16Ty);
  packedVal = b.insert_element(packF16Ty, packedVal, valElem, isOddI32);
  // Pack to i32 type to simplify transaction.
  packedVal = b.bitcast(packedVal, i32_ty);
  // Zero operands for disabled threads to make addition no op.
  packedVal = b.select(rmwMask, packedVal, b.i32_val(0));
  Value dppMoveRes = shiftLeftI32ByDpp(rewriter, packedVal);
  Value operand = b.bitcast(b.or_(packedVal, dppMoveRes), packF16Ty);

  Value rightNeighbourAddr =
      genI32TiledOp(rewriter, shiftLeftI32ByDpp, castedAddr);

  // Packing optimization only supported if following conditions are true:
  // 1. address is aligned by 4 bytes
  // 2. right neighbour has adjacent address
  // 3. both threads are active
  Value isAligned = b.icmp_eq(b.urem(castedAddr, b.i64_val(4)), b.i64_val(0));
  Value neighbourAddrAdjacent = b.icmp_eq(
      rightNeighbourAddr,
      b.add(castedAddr, b.i64_val(valueElemTy.getIntOrFloatBitWidth() / 8)));
  Value neighbourEnabled = b.icmp_ne(i64Ones, rightNeighbourAddr);
  Value bothEnabled = b.and_(neighbourEnabled, rmwMask);
  Value enablePackedOpt =
      b.and_(b.and_(isAligned, bothEnabled), neighbourAddrAdjacent);

  // Enable only the even threads.
  Value anyEnabled = b.or_(neighbourEnabled, rmwMask);
  // If one of the threads is disabled, use the neighbour's addr.
  rightNeighbourAddr =
      b.select(neighbourEnabled, rightNeighbourAddr, castedAddr);
  castedAddr = b.select(rmwMask, castedAddr, rightNeighbourAddr);

  rmwMask = b.and_(anyEnabled, b.icmp_eq(isOddI32, b.i32_val(0)));

  // Unpack results back
  Value rightNeighbourPtr = b.inttoptr(rmwPtr.getType(), rightNeighbourAddr);
  rmwPtr = b.inttoptr(rmwPtr.getType(), castedAddr);

  Value undefVal = b.undef(packF16Ty);
  // Build blocks to bypass the atomic instruction for ~rmwMask.
  auto *curBlock = rewriter.getInsertionBlock();
  auto *endBlock = curBlock->splitBlock(rewriter.getInsertionPoint());
  auto *atomicBlock = rewriter.createBlock(
      curBlock->getParent(), std::next(Region::iterator(curBlock)));
  endBlock->addArgument({packF16Ty}, {loc});

  rewriter.setInsertionPointToEnd(curBlock);
  LLVM::CondBrOp::create(rewriter, loc, rmwMask, atomicBlock, endBlock,
                         undefVal);

  rewriter.setInsertionPointToEnd(atomicBlock);

  // Determine on the runtime what atomic intrinsic to execute:
  // packed or regular.
  auto *packedBlock = atomicBlock->splitBlock(rewriter.getInsertionPoint());
  auto *regularBlock = rewriter.createBlock(
      atomicBlock->getParent(), std::next(Region::iterator(atomicBlock)));
  rewriter.setInsertionPointToEnd(atomicBlock);
  LLVM::CondBrOp::create(rewriter, loc, enablePackedOpt, packedBlock,
                         regularBlock);

  // Fill out the regular block, where we issue two atomic ops.
  rewriter.setInsertionPointToEnd(regularBlock);
  Value pairedOperand0 = b.extract_element(valueElemTy, operand, b.i32_val(0));
  Value pairedOperand1 = b.extract_element(valueElemTy, operand, b.i32_val(1));
  Value atomNonVec0 = LLVM::AtomicRMWOp::create(
      rewriter, loc, binOp, rmwPtr, pairedOperand0, memOrder, scopeStr.c_str());
  Value atomNonVec1 =
      LLVM::AtomicRMWOp::create(rewriter, loc, binOp, rightNeighbourPtr,
                                pairedOperand1, memOrder, scopeStr.c_str());
  Value packedRes = b.undef(packF16Ty);
  packedRes = b.insert_element(packF16Ty, packedRes, atomNonVec0, b.i32_val(0));
  packedRes = b.insert_element(packF16Ty, packedRes, atomNonVec1, b.i32_val(1));
  LLVM::BrOp::create(rewriter, loc, packedRes, endBlock);

  // Start to fill out the packed block.
  rewriter.setInsertionPointToEnd(packedBlock);

  Value atom = LLVM::AtomicRMWOp::create(rewriter, loc, binOp, rmwPtr, operand,
                                         memOrder, scopeStr.c_str());

  LLVM::BrOp::create(rewriter, loc, atom, endBlock);

  rewriter.setInsertionPointToStart(endBlock);
  Value atomRes = endBlock->getArgument(0);
  // Return packed to i32 result after atomic operation back from
  // master lane.
  auto packedRet = b.bitcast(atomRes, i32_ty);
  Value dppMovRes = shiftRightI32ByDpp(rewriter, packedRet);
  // Unpack results back
  Value unpackedDppRes = b.bitcast(dppMovRes, packF16Ty);
  atomRes = b.insert_element(
      packF16Ty, atomRes,
      b.extract_element(valueElemTy, unpackedDppRes, b.i32_val(1)),
      b.i32_val(1));
  return b.extract_element(valueElemTy, atomRes,
                           b.urem(getThreadId(rewriter, loc), b.i32_val(2)));
}

Value AtomicRMWEmitter::atomicIntraWaveReduce(RewriterBase &rewriter,
                                              Value rmwPtr, Value operand,
                                              LLVM::AtomicBinOp opKind,
                                              LLVM::AtomicOrdering memOrdering,
                                              StringRef scope) const {
  // This approach minimizes intra-warp thread contention when accessing
  // global memory pointers. It is particularly advantageous for certain ISA
  // families, such as CDNA3. The algorithm follows these steps:
  // 1. Analyze thread groups and their relative positions:
  // 1.1. Consider groups of threads sharing identical pointers using
  //      `readfirstlane` and ballot `intrinsics`.
  // 1.2. Compute parameters to form contiguous groups and further optimize
  //      them.
  // 1.3. Disable threads that have already been processed.
  // 1.4. If thread was not considered, jump to `1.1.`.
  // 2. Form contiguous groups:
  //    Use `permute` instructions to organize threads within the wavefront
  //    into continuous groups.
  // 4. Reduce Groups to Leader threads:
  //    Apply `bpermute` and operation-specific arithmetic based on the
  //    opKind to consolidate group data into leader threads.
  // 5. Perform global atomic operations by leader threads.
  auto loc = operand.getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Type operandElemType = operand.getType();
  Type origPtrType = rmwPtr.getType();

  rmwPtr = b.ptrtoint(i64_ty, rmwPtr);

  auto *curBlock = rewriter.getInsertionBlock();
  auto *atomicBlock = curBlock->splitBlock(rewriter.getInsertionPoint());
  atomicBlock->addArgument(i64_ty, loc);
  atomicBlock->addArgument(operandElemType, loc);
  auto *initLoop = rewriter.createBlock(curBlock->getParent(),
                                        std::next(Region::iterator(curBlock)));

  rewriter.setInsertionPointToEnd(curBlock);

  int waveSize = mlir::triton::gpu::lookupThreadsPerWarp(rewriter);

  // check how many adjacent address are in the wave
  Value elemSize = b.i64_val(operandElemType.getIntOrFloatBitWidth() / 8);
  Type ballotTy = getBallotType(rewriter);
  Value rightNeighbourAddr;
  if (targetInfo.supportDppBroadcast()) {
    // wave_shl:1. generateI32DppMove passes 0 as the DPP `old` operand, and
    // with boundCtrl=false a lane whose right neighbour is out of range or
    // inactive gets that 0, so it never matches.
    rightNeighbourAddr = genI32TiledOp(rewriter, generateI32DppMove, rmwPtr,
                                       0x130, 0xF, 0xF, false);
  } else {
    // Wave shifts are GFX9-only DPP controls. shuffleDown makes the last lane
    // read itself, so it never matches; the last active lane may read an
    // inactive lane, which can only change this heuristic count by one.
    rightNeighbourAddr = targetInfo.shuffleDown(rewriter, loc, rmwPtr, 1).first;
  }
  Value isNeighbour = b.icmp_eq(rightNeighbourAddr, b.add(rmwPtr, elemSize));
  Value neighbourFlag = targetInfo.ballot(rewriter, loc, ballotTy, isNeighbour);
  Value numNeighbours = genPopcount(rewriter, neighbourFlag);
  // Heuristic that atomic_add is optimizated only if the number of
  // neighbouring addresses in a wave is less than half the wave size.
  // TODO: Calculate actual number of difference addresses in a wave.
  Value optAtomic = b.icmp_ult(numNeighbours, b.i32_val(waveSize / 2));

  LLVM::CondBrOp::create(rewriter, loc, optAtomic, initLoop, atomicBlock,
                         ValueRange({rmwPtr, operand}));
  rewriter.setInsertionPointToEnd(initLoop);

  auto *afterLoopBlock = initLoop->splitBlock(rewriter.getInsertionPoint());
  afterLoopBlock->addArgument(i32_ty, loc);    // idx
  afterLoopBlock->addArgument(i32_ty, loc);    // cnt
  afterLoopBlock->addArgument(int_ty(1), loc); // isLeader

  auto *loopBody = rewriter.createBlock(initLoop->getParent(),
                                        std::next(Region::iterator(initLoop)));
  loopBody->addArgument(i32_ty, loc);

  rewriter.setInsertionPointToEnd(initLoop);
  LLVM::BrOp::create(rewriter, loc, b.i32_val(0), loopBody);

  // Greed search of same addr within wavefront. Also collect auxiliary
  // information about relative position:
  // - idx in a group + base laneId. This param is required to form
  // continuous
  //   groups further;
  // - cnt of remaining threads in a group after current thread;
  // - leadership status of the current thread.
  rewriter.setInsertionPointToEnd(loopBody);
  // `readfirstlane` considers only enabled threads
  Value chosen = genI32TiledOp(rewriter, genReadFirstLane, rmwPtr);
  // this flag is required to disable thread if we have already checked its
  // pointer
  Value done = b.icmp_eq(chosen, rmwPtr);
  Value mask = targetInfo.ballot(rewriter, loc, ballotTy, done);
  Value start = loopBody->getArgument(0);
  Value cnt = genPopcount(rewriter, mask);
  Value idx = genMbcnt(rewriter, mask);
  Value base = b.add(start, cnt);
  Value leader = b.icmp_eq(idx, b.i32_val(0));
  cnt = b.sub(cnt, idx);
  idx = b.add(idx, start);
  LLVM::CondBrOp::create(rewriter, loc, done, afterLoopBlock,
                         ValueRange({idx, cnt, leader}), loopBody,
                         ValueRange({base}));

  rewriter.setInsertionPointToEnd(afterLoopBlock);

  Value idxRes = afterLoopBlock->getArgument(0);
  Value cntRes = afterLoopBlock->getArgument(1);
  Value leaderRes = afterLoopBlock->getArgument(2);
  Value idxScaledForPermute = b.mul(idxRes, b.i32_val(4));

  // Make groups continuous
  rmwPtr = genI32TiledOp(rewriter, genPermute, rmwPtr, idxScaledForPermute);
  operand = genI32TiledOp(rewriter, genPermute, operand, idxScaledForPermute);
  // Actualize auxiliary info as well
  Value packedRoleInfo = genI32TiledOp(
      rewriter, genPermute,
      b.or_(b.zext(i32_ty, leaderRes),
            b.or_(idxScaledForPermute, b.shl(cntRes, b.i32_val(8)))),
      idxScaledForPermute);
  idxScaledForPermute = packedRoleInfo;
  cntRes = b.and_(b.lshr(packedRoleInfo, b.i32_val(8)), b.i32_val(0xff));
  leaderRes = b.icmp_ne(b.and_(packedRoleInfo, b.i32_val(1)), b.i32_val(0));

  auto *afterRedBlock =
      afterLoopBlock->splitBlock(rewriter.getInsertionPoint());
  afterRedBlock->addArgument(operandElemType, loc);
  auto *partialReductionBlock = rewriter.createBlock(
      afterLoopBlock->getParent(), std::next(Region::iterator(afterLoopBlock)));
  rewriter.setInsertionPointToEnd(afterLoopBlock);
  Value reductionCond =
      b.icmp_ne(targetInfo.ballot(rewriter, loc, ballotTy,
                                  b.icmp_ne(cntRes, b.i32_val(1))),
                b.int_val(ballotTy.getIntOrFloatBitWidth(), 0));
  LLVM::CondBrOp::create(rewriter, loc, reductionCond, partialReductionBlock,
                         afterRedBlock, operand);
  rewriter.setInsertionPointToEnd(partialReductionBlock);

  auto performOp = [&](Value res, Value v) -> Value {
    switch (opKind) {
    case LLVM::AtomicBinOp::_and:
      return b.and_(res, v);
    case LLVM::AtomicBinOp::_or:
      return b.or_(res, v);
    case LLVM::AtomicBinOp::_xor:
      return b.xor_(res, v);
    case LLVM::AtomicBinOp::add:
      return b.add(res, v);
    case LLVM::AtomicBinOp::fadd:
      return b.fadd(res, v);
    case LLVM::AtomicBinOp::max:
      return b.smax(v, res);
    case LLVM::AtomicBinOp::umax:
      return b.umax(v, res);
    case LLVM::AtomicBinOp::min:
      return b.smin(v, res);
    case LLVM::AtomicBinOp::umin:
      return b.umin(v, res);
    case LLVM::AtomicBinOp::xchg:
      return v;
    default:
      llvm_unreachable("Unsupported atomic binary operation.");
    }
  };
  Value acc = operand;
  // Reduce to leader thread
  for (int i = waveSize / 2; i != 0; i /= 2) {
    Value tmp = genI32TiledOp(rewriter, genBPermute, acc,
                              b.add(idxScaledForPermute, b.i32_val(i * 4)));
    acc = b.select(b.icmp_ult(b.i32_val(i), cntRes), performOp(acc, tmp), acc);
  }

  LLVM::BrOp::create(rewriter, loc, acc, afterRedBlock);
  rewriter.setInsertionPointToEnd(afterRedBlock);

  auto *endBlock = afterRedBlock->splitBlock(rewriter.getInsertionPoint());
  endBlock->addArgument(operandElemType, loc);
  rewriter.setInsertionPointToEnd(afterRedBlock);
  Value leaderCond = leaderRes;
  Value defaultRes = b.undef(operandElemType);
  LLVM::CondBrOp::create(rewriter, loc, leaderCond, atomicBlock,
                         ValueRange({rmwPtr, afterRedBlock->getArgument(0)}),
                         endBlock, ValueRange({defaultRes}));
  rewriter.setInsertionPointToEnd(atomicBlock);
  // Utilize global atomic only by leader threads
  Value addr = atomicBlock->getArgument(0);
  Value atomAddr = b.inttoptr(origPtrType, addr);
  Value atom = LLVM::AtomicRMWOp::create(rewriter, loc, opKind, atomAddr,
                                         atomicBlock->getArgument(1),
                                         memOrdering, scope);
  LLVM::BrOp::create(rewriter, loc, atom, endBlock);
  rewriter.setInsertionPointToStart(endBlock);

  return endBlock->getArgument(0);
}

} // namespace mlir::LLVM::AMD
