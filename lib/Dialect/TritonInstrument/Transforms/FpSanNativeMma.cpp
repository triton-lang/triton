#include "FpSanNativeMma.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"
#include "triton/Dialect/TritonInstrument/IR/FpSan.h"
#include "triton/Dialect/TritonInstrument/Transforms/FpSanNvidia.h"
#include "triton/Tools/LayoutUtils.h"

namespace mlir::triton::instrument {
namespace ttg = mlir::triton::gpu;
namespace ttng = mlir::triton::nvidia_gpu;

namespace {

// The last MMA commits all the products issued by the same warp. Require
// the private, single-arrival completion barrier and its unconditional wait
// in every iteration, so no other user can observe a partial product.
// Capture the whole lifecycle before inserting any operations around the MMA.
struct PrivateBarrier {
  ttng::InitBarrierOp init;
  ttng::WaitBarrierOp wait;
  ttng::InvalBarrierOp end;
};

template <typename Op>
std::optional<PrivateBarrier> matchPrivateBarrier(Op mma) {
  if (!mma.getIsAsync() || mma.getBarriers().size() != 1 ||
      mma.getBarrierPreds().size() != 1 ||
      !matchPattern(mma.getBarrierPreds()[0], m_One()))
    return {};
  Value bar = mma.getBarriers()[0];
  auto alloc = bar.getDefiningOp<ttg::LocalAllocOp>();
  auto init = dyn_cast_or_null<ttng::InitBarrierOp>(mma->getPrevNode());
  auto wait = dyn_cast_or_null<ttng::WaitBarrierOp>(mma->getNextNode());
  auto end = wait ? dyn_cast_or_null<ttng::InvalBarrierOp>(wait->getNextNode())
                  : nullptr;
  if (alloc && alloc->getBlock() == mma->getBlock() && bar.hasNUses(4) &&
      init && init.getAlloc() == bar && init.getCount() == 1 && wait &&
      wait.getAlloc() == bar && !wait.getPred() &&
      matchPattern(wait.getPhase(), m_Zero()) && end && end.getAlloc() == bar)
    return PrivateBarrier{init, wait, end};
  return {};
}

bool isPrivateInput(ttg::LocalAllocOp alloc, Block *body) {
  return alloc && alloc->getBlock() == body && alloc.getSrc() &&
         alloc->hasOneUse() && !alloc.getType().getMutableMemory() &&
         alloc->getDiscardableAttrs().empty();
}

bool isByte(Type type) { return isa<Float8E4M3FNType, Float8E5M2Type>(type); }

// Return the value of useD on entry if all subsequent iterations accumulate.
Value initialUseD(scf::ForOp loop, Value useD) {
  if (matchPattern(useD, m_One()))
    return useD;
  auto arg = dyn_cast<BlockArgument>(useD);
  if (!arg || arg.getOwner() != loop.getBody() || !arg.getArgNumber())
    return {};
  unsigned i = arg.getArgNumber() - 1;
  if (!matchPattern(loop.getBody()->getTerminator()->getOperand(i), m_One()))
    return {};
  return loop.getInitArgs()[i];
}

// Keep the packed result typed as bits. The digits represent real half
// values and must not be instrumented as floating-point arithmetic.
SmallVector<Value> getDigits(OpBuilder &b, Location loc, Value x,
                             bool unsignedLow = false) {
  auto ints = cast<RankedTensorType>(x.getType());
  auto half = ints.clone(b.getF16Type());
  if (ints.getElementType().isInteger(8)) {
    auto pairs = ElementwiseInlineAsmOp::create(
        b, loc, TypeRange{ints.clone(b.getI16Type())}, expandSignedBytesPTX,
        "=r,=r,r", true, 4, ValueRange{x});
    return {BitcastOp::create(b, loc, half, pairs.getResult()[0])};
  }
  // For longer dots, balance x = lo + 256 * hi by taking lo = int8(x).
  // Both digits are in [-128,128] and exact in f16.
  // Form two halves at a time. Flipping byte sign bits biases each digit
  // by 128. Insert the bytes as mantissas of 1024 (0x6400, spacing 1)
  // and subtract 1152. Add the sign of lo to hi before subtracting.
  static constexpr char balanced[] = "{ .reg .b32 x, lo, hi, carry, bias; "
                                     "xor.b32 x, $2, 0x80808080; "
                                     "prmt.b32 lo, x, 0x64646464, 0x4240; "
                                     "prmt.b32 hi, x, 0x64646464, 0x4341; "
                                     "and.b32 carry, $2, 0x00800080; "
                                     "shr.u32 carry, carry, 7; "
                                     "add.u32 hi, hi, carry; "
                                     "mov.b32 bias, 0x64806480; "
                                     "sub.f16x2 $0, lo, bias; "
                                     "sub.f16x2 $1, hi, bias; }";
  auto digits = ElementwiseInlineAsmOp::create(
      b, loc, TypeRange{ints, ints}, unsignedLow ? splitI16PTX : balanced,
      "=r,=r,r", true, 2, ValueRange{x});
  SmallVector<Value> halves;
  for (Value digit : digits.getResult())
    halves.push_back(BitcastOp::create(b, loc, half, digit));
  return halves;
}

// Use register inputs directly. For prefetched tiles, read the same stage
// at the original MMA, after the pipeline's wait.
ttg::LocalAllocOp inputStorage(Value input, Block *body) {
  auto type = cast<ttg::MemDescType>(input.getType());
  auto enc = dyn_cast<ttg::NVMMASharedEncodingAttr>(type.getEncoding());
  if (!enc || enc.isPaddedFp6() || type.getRank() != 2)
    return {};
  // The conversion packs one 32-bit word per group of elements per thread.
  unsigned pack = 32 / type.getElementType().getIntOrFloatBitWidth();
  if (auto alloc = input.getDefiningOp<ttg::LocalAllocOp>()) {
    if (!isPrivateInput(alloc, body) ||
        ttg::getTotalElemsPerThread(alloc.getSrc().getType()) % pack != 0)
      return {};
    return alloc;
  }
  auto stage = input.getDefiningOp<ttg::MemDescIndexOp>();
  if (!stage)
    return {};
  auto alloc = stage.getSrc().getDefiningOp<ttg::LocalAllocOp>();
  if (!alloc || alloc.getSrc() || alloc->hasAttr("allocation.offset"))
    return {};
  // Read an existing cp.async stage at the original point of consumption.
  // Reject other writers, in particular those using the asynchronous proxy.
  for (Operation *user : alloc.getResult().getUsers()) {
    if (isa<ttg::LocalDeallocOp>(user))
      continue;
    auto view = dyn_cast<ttg::MemDescIndexOp>(user);
    if (!view || !llvm::all_of(view->getUsers(), [](Operation *use) {
          return isa<ttg::AsyncCopyGlobalToLocalOp, ttng::TCGen5MMAOp,
                     ttng::WaitBarrierOp>(use);
        }))
      return {};
  }
  return alloc;
}

ttg::MemDescType sharedType(RankedTensorType type, ArrayRef<unsigned> order,
                            bool mut = false) {
  auto ctx = type.getContext();
  auto cga = ttg::getCGALayout(type.getEncoding());
  auto shared = ttg::NVMMASharedEncodingAttr::get(
      ctx, type.getShape(), order, cga, type.getElementType(), false);
  return ttg::MemDescType::get(type.getShape(), type.getElementType(), shared,
                               ttg::SharedMemorySpaceAttr::get(ctx), mut);
}

struct Digits {
  ttg::MemDescType memory;
  SmallVector<Value> values;
};

Digits prepareDigits(OpBuilder &b, Location loc, Value payload,
                     ArrayRef<unsigned> order, bool unsignedLow = false) {
  auto type = cast<RankedTensorType>(payload.getType());
  return {sharedType(type.clone(b.getF16Type()), order, true),
          getDigits(b, loc, payload, unsignedLow)};
}

Digits prepareOperand(OpBuilder &b, Location loc, Value input,
                      ArrayRef<unsigned> order) {
  auto type = cast<ttg::MemDescType>(input.getType());
  Value raw;
  if (auto alloc = input.getDefiningOp<ttg::LocalAllocOp>()) {
    raw = alloc.getSrc();
  } else {
    SmallVector<unsigned> size(2, 1);
    size[order[0]] = 128 / type.getElementType().getIntOrFloatBitWidth();
    auto layout = ttg::BlockedEncodingAttr::get(b.getContext(), type.getShape(),
                                                size, order, 4, 32, 1);
    auto reg =
        RankedTensorType::get(type.getShape(), type.getElementType(), layout);
    raw = ttg::LocalLoadOp::create(b, loc, reg, input);
  }
  auto reg = cast<RankedTensorType>(raw.getType());
  auto ints = reg.clone(b.getIntegerType(reg.getElementTypeBitWidth()));
  Value payload = ExperimentalFPSanEmbedOp::create(b, loc, ints, raw);
  return prepareDigits(b, loc, payload, order);
}

Value i32(OpBuilder &b, Location loc, int32_t value) {
  return arith::ConstantIntOp::create(b, loc, value, 32);
}

// Each term is indexed by its left and right digit. A single stack makes
// the readout loop small. For 64 rows, use two stacks of two so the TMEM
// allocator can place them in different row halves of the same columns.
struct Products {
  ttg::MemDescType tile;
  SmallVector<Value> stacks;
  unsigned depth;

  Value at(OpBuilder &b, Location loc, Value stack, Value index) const {
    if (depth == 1)
      return stack;
    return ttg::MemDescIndexOp::create(b, loc, tile, stack, index);
  }

  void issue(OpBuilder &b, Location loc, ArrayRef<Value> lhs,
             ArrayRef<Value> rhs, Value accumulate, Value barrier,
             bool twoCTAs = false) const {
    Value yes = arith::ConstantIntOp::create(b, loc, 1, 1);
    unsigned i = 0;
    assert(lhs.size() * rhs.size() == stacks.size() * depth);
    for (Value a : lhs) {
      for (Value rhsDigit : rhs) {
        Value d = at(b, loc, stacks[i / depth], i32(b, loc, i % depth));
        auto product = ttng::TCGen5MMAOp::create(b, loc, Type(), a, rhsDigit, d,
                                                 Value(), accumulate, yes);
        product.setTwoCtas(twoCTAs);
        product.setIsAsync(true);
        if (++i == stacks.size() * depth)
          product.addCompletionBarrier(barrier, yes);
      }
    }
  }

  // Reconstruct the dot modulo 2^32. Loop over the stack to share the
  // large TMEM reads, conversions and integer adds in the generated code.
  Value addTo(OpBuilder &b, Location loc, Value sum, Value strip = {},
              bool biased = false) const {
    auto ints = cast<RankedTensorType>(sum.getType());
    auto read = [&](Value stack, Value index = Value()) -> Value {
      if (strip) {
        // The stack was split into consecutive column strips. Walk
        // the same strip of each product, preserving digit order.
        auto count =
            cast<ttg::MemDescType>(stack.getType()).getShape().front() / depth;
        index = arith::AddIOp::create(
            b, loc, strip,
            arith::MulIOp::create(b, loc, index, i32(b, loc, count)));
      }
      Value d = at(b, loc, stack, index);
      return ttng::TMEMLoadOp::create(b, loc, ints.clone(b.getF32Type()), d)
          .getResult();
    };
    if (depth == 1) {
      assert(!biased);
      Value part = arith::FPToSIOp::create(b, loc, ints, read(stacks.front()));
      return arith::AddIOp::create(b, loc, sum, part);
    }

    // Keep the conversion and weighted add together. This gives the assembler
    // one IMAD per element and avoids expanding a shift and add for every
    // register in the LLVM optimizer.
    auto add = [&](Value acc, Value product, Value weight) {
      // For integral x in [-2^22, 2^22], the bits of 1.5 * 2^23 + x
      // are exactly 0x4b400000 + x. The caller cancels the bias in the seed.
      const char *code = biased
                             ? "{ .reg .b32 x; add.rn.f32 x, $1, 0f4b400000; "
                               "mad.lo.u32 $0, x, $2, $3; }"
                             : "{ .reg .b32 x; cvt.rzi.s32.f32 x, $1; "
                               "mad.lo.u32 $0, x, $2, $3; }";
      Value weights = SplatOp::create(b, loc, ints, weight);
      return ElementwiseInlineAsmOp::create(b, loc, TypeRange{ints}, code,
                                            "=r,r,r,r", true, 1,
                                            ValueRange{product, weights, acc})
          .getResult()
          .front();
    };

    auto loop = scf::ForOp::create(b, loc, i32(b, loc, 0), i32(b, loc, depth),
                                   i32(b, loc, 1), ValueRange{sum});
    b.setInsertionPointToStart(loop.getBody());
    Value j = loop.getInductionVar();
    // Each high digit contributes a factor of 256. For a single
    // four-entry stack the shifts are 0, 8, 8 and 16.
    Value bytes = depth == 4 ? math::CtPopOp::create(b, loc, j).getResult() : j;
    Value bits = i32(b, loc, 8);
    Value shift = arith::MulIOp::create(b, loc, bytes, bits);
    Value weight = arith::ShLIOp::create(b, loc, i32(b, loc, 1), shift);
    Value next = add(loop.getRegionIterArg(0), read(stacks.front(), j), weight);
    if (stacks.size() == 2) {
      Value high = arith::ShLIOp::create(b, loc, weight, bits);
      next = add(next, read(stacks.back(), j), high);
    }
    scf::YieldOp::create(b, loc, next);
    b.setInsertionPointAfter(loop);
    return loop.getResult(0);
  }
};

Products allocateProducts(OpBuilder &b, Location loc, ttg::MemDescType type,
                          unsigned count) {
  auto shape = type.getShape();
  unsigned n = count == 4 && shape[0] == 64 ? 2 : 1;
  Products result{type, {}, count / n};
  auto storage = type;
  if (result.depth != 1)
    storage = ttg::MemDescType::get({result.depth, shape[0], shape[1]},
                                    type.getElementType(), type.getEncoding(),
                                    type.getMemorySpace(), true);
  for (unsigned i = 0; i < n; ++i)
    result.stacks.push_back(
        ttng::TMEMAllocOp::create(b, loc, storage, Type(), Value())
            .getResult());
  return result;
}

// Check the storage that the rewrite will replace before changing the IR.
struct Inputs {
  int64_t k;
  unsigned products;
};

std::optional<Inputs> matchInputs(ttng::TCGen5MMAOp mma, int64_t m, int64_t n) {
  auto a = inputStorage(mma.getA(), mma->getBlock());
  auto b = inputStorage(mma.getB(), mma->getBlock());
  auto lhs = mma.getA().getType(), rhs = mma.getB().getType();
  auto elem = lhs.getElementType();
  bool wide = elem.isF16() || elem.isBF16();
  if (!a || !b || mma.getAType() || mma.getBType() ||
      (wide ? rhs.getElementType() != elem
            : !isByte(elem) || !isByte(rhs.getElementType())))
    return {};
  int64_t k = lhs.getShape()[1];
  if (k < 16 || k > 128 || !llvm::isPowerOf2_64(k) || lhs.getShape()[0] != m ||
      rhs.getShape() != ArrayRef<int64_t>({k, n}))
    return {};
  return Inputs{k, wide ? 4u : 1u};
}

bool isPrivateTmemInput(ttng::TMEMAllocOp alloc, Block *body) {
  return alloc && alloc->getBlock() == body && alloc.getSrc() &&
         !alloc.getToken() && alloc->hasOneUse() &&
         !alloc.getResult().getType().getMutableMemory() &&
         alloc->getDiscardableAttrs().empty();
}

bool isMXOperand(ttg::MemDescType type, ScaleDotElemType format, int64_t rows,
                 int64_t k, bool lhs) {
  int64_t width = format == ScaleDotElemType::E2M1 ? k / 2 : k;
  SmallVector<int64_t> shape = lhs ? SmallVector<int64_t>{rows, width}
                                   : SmallVector<int64_t>{width, rows};
  if (type.getShape() != ArrayRef<int64_t>(shape))
    return false;
  Type elem = type.getElementType();
  switch (format) {
  case ScaleDotElemType::E2M1:
    return elem.isInteger(8);
  case ScaleDotElemType::E4M3:
    return isa<Float8E4M3FNType>(elem);
  case ScaleDotElemType::E5M2:
    return isa<Float8E5M2Type>(elem);
  default:
    return false;
  }
}

std::optional<Inputs> matchInputs(ttng::TCGen5MMAScaledOp mma, int64_t m,
                                  int64_t n) {
  int64_t k = mma.getBlockK();
  Block *body = mma->getBlock();
  auto validScale = [&](Value value, int64_t rows) {
    auto type = cast<ttg::MemDescType>(value.getType());
    return type.getElementType().isInteger(8) &&
           type.getShape() == ArrayRef<int64_t>({rows, k / 32}) &&
           isPrivateTmemInput(value.getDefiningOp<ttng::TMEMAllocOp>(), body);
  };
  auto a = mma.getA(), b = mma.getB();
  if (k < 32 || k > 128 || !llvm::isPowerOf2_64(k) ||
      !isMXOperand(a.getType(), mma.getAType(), m, k, true) ||
      !isMXOperand(b.getType(), mma.getBType(), n, k, false) ||
      !validScale(mma.getAScale(), m) || !validScale(mma.getBScale(), n) ||
      !(isPrivateInput(a.getDefiningOp<ttg::LocalAllocOp>(), body) ||
        isPrivateTmemInput(a.getDefiningOp<ttng::TMEMAllocOp>(), body)) ||
      !isPrivateInput(b.getDefiningOp<ttg::LocalAllocOp>(), body))
    return {};
  return Inputs{k, 4};
}

// Restrict this path to one private, full TMEM tile. Four such products
// fit in 512 columns. The backend checks peak storage after rewriting.
template <typename Op> std::optional<Inputs> matchTile(ModuleOp mod, Op mma) {

  auto type = mma.getD().getType();
  auto enc = dyn_cast<ttng::TensorMemoryEncodingAttr>(type.getEncoding());
  auto shape = type.getShape();
  if (!enc || enc.getColStride() != 1 || enc.getBlockM() != shape[0] ||
      enc.getBlockN() != shape[1] || shape[1] > 128 || shape[1] < 16 ||
      (shape[0] != 64 && shape[0] != 128) || type.getAllocShape() != shape)
    return {};
  auto inputs = matchInputs(mma, shape[0], shape[1]);
  if (!inputs)
    return {};
  auto check = mod.walk([&](Operation *op) {
    if ((isa<ttng::MMAv5OpInterface>(op) && op != mma.getOperation()) ||
        isa<ttng::TCGen5CommitOp, ttg::WarpSpecializeOp, CallOp>(op))
      return WalkResult::interrupt();
    if ((isa<ttg::LocalAllocOp>(op) && op->hasAttr("allocation.offset")) ||
        (isa<ttng::TMEMAllocOp>(op) &&
         (op->hasAttr("tensor_memory_col_offset") ||
          op->hasAttr("tensor_memory_row_offset"))))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (check.wasInterrupted())
    return {};
  return inputs;
}

// Allocate outside the issue loop, but store after its wait. Keep any
// TMEM input buffers out of the subsequent software emulation pass.
SmallVector<Value> storeDigits(PatternRewriter &rw, Location loc,
                               scf::ForOp loop, const Digits &digits,
                               SmallVectorImpl<Value> &native) {
  SmallVector<Value> buffers;
  bool tmem = isa<ttng::TensorMemorySpaceAttr>(digits.memory.getMemorySpace());
  for (Value value : digits.values) {
    Value mem;
    {
      OpBuilder::InsertionGuard guard(rw);
      rw.setInsertionPoint(loop);
      if (tmem) {
        mem = ttng::TMEMAllocOp::create(rw, loc, digits.memory, Type(), Value())
                  .getResult();
        native.push_back(mem);
      } else {
        mem = ttg::LocalAllocOp::create(rw, loc, digits.memory, Value());
      }
    }
    if (tmem) {
      Value yes = arith::ConstantIntOp::create(rw, loc, 1, 1);
      ttng::TMEMStoreOp::create(rw, loc, mem, value, yes);
    } else {
      ttg::LocalStoreOp::create(rw, loc, value, mem);
    }
    buffers.push_back(mem);
  }
  return buffers;
}

// One barrier and one set of digit buffers serve a nonempty loop. Each
// iteration computes the next digits in registers while the previous
// tensor core operations consume the buffers. Wait only at the overwrite.
// The normal shared-store to MMA synchronization keeps the next issue
// behind every warp's wait. Drain the last issue before invalidation.
SmallVector<Value> issueLoop(PatternRewriter &rw, Location loc, scf::ForOp loop,
                             const Products &products, const Digits &lhs,
                             const Digits &rhs, Value accumulate,
                             bool pair = false) {
  Value bar, one;
  {
    OpBuilder::InsertionGuard guard(rw);
    rw.setInsertionPoint(loop);
    auto ctx = rw.getContext();
    int ctas = pair ? 2 : 1;
    auto enc = ttg::SwizzledSharedEncodingAttr::get(
        ctx, 1, 1, 1, {0}, ttg::CGAEncodingAttr::get1DLayout(ctx, ctas));
    auto type =
        ttg::MemDescType::get({ctas}, rw.getI64Type(), enc,
                              ttg::SharedMemorySpaceAttr::get(ctx), true);
    bar = ttg::LocalAllocOp::create(rw, loc, type, Value());
    ttng::InitBarrierOp::create(rw, loc, bar, 1);
    one = i32(rw, loc, 1);
  }

  // The original IV can start below zero and have a non-unit step.
  // Unsigned distance fits i32 even if the loop crosses zero.
  auto index = [&](Value x) -> Value {
    Value delta = arith::SubIOp::create(rw, loc, x, loop.getLowerBound());
    return arith::DivUIOp::create(rw, loc, delta, loop.getStep());
  };
  Value iv = loop.getInductionVar();
  Value previous = arith::SubIOp::create(rw, loc, index(iv), one);
  Value phase = arith::AndIOp::create(rw, loc, previous, one);
  Value active = arith::CmpIOp::create(rw, loc, arith::CmpIPredicate::ne, iv,
                                       loop.getLowerBound());
  auto wait =
      ttng::WaitBarrierOp::create(rw, loc, bar, phase, active, ValueRange{});

  SmallVector<Value> native(products.stacks);
  auto a = storeDigits(rw, loc, loop, lhs, native);
  auto b = storeDigits(rw, loc, loop, rhs, native);
  wait.getDepsMutable().append(a);
  wait.getDepsMutable().append(b);
  if (pair)
    ttng::ClusterBarrierOp::create(rw, loc);
  products.issue(rw, loc, a, b, accumulate, bar, pair);

  rw.setInsertionPointAfter(loop);
  Value last = arith::SubIOp::create(rw, loc, loop.getUpperBound(), one);
  Value finalPhase = arith::AndIOp::create(rw, loc, index(last), one);
  ttng::WaitBarrierOp::create(rw, loc, bar, finalPhase, Value(),
                              wait.getDeps());
  if (pair)
    ttng::ClusterBarrierOp::create(rw, loc);
  ttng::InvalBarrierOp::create(rw, loc, bar);
  return native;
}

SmallVector<Value> issuePrivate(PatternRewriter &rw, ttng::TCGen5MMAOp mma,
                                const Products &products, Value more) {
  Location loc = mma.getLoc();
  auto lhs = prepareOperand(rw, loc, mma.getA(), {1, 0});
  auto rhs = prepareOperand(rw, loc, mma.getB(), {0, 1});
  return issueLoop(rw, loc, cast<scf::ForOp>(mma->getParentOp()), products, lhs,
                   rhs, more);
}

Value selectScale(PatternRewriter &rw, Location loc, Value input, Value group,
                  bool lhs) {
  Value raw = input.getDefiningOp<ttng::TMEMAllocOp>().getSrc();
  auto type = cast<RankedTensorType>(raw.getType());
  auto shape = type.getShape();
  unsigned groups = shape[1];
  auto layout = ttg::BlockedEncodingAttr::get(rw.getContext(), shape,
                                              {1, groups}, {1, 0}, 4, 32, 1);
  auto row = RankedTensorType::get({shape[0], 1}, rw.getI8Type(), layout);
  raw = ttg::ConvertLayoutOp::create(rw, loc, type.cloneWithEncoding(layout),
                                     raw);
  Value indices = SplatOp::create(rw, loc, row.clone(rw.getI32Type()), group);
  Value scale = GatherOp::create(rw, loc, row, raw, indices, 1, true);
  if (!lhs)
    scale = TransOp::create(rw, loc, scale, {1, 0});
  return scale;
}

SmallVector<Value> issuePrivate(PatternRewriter &rw,
                                ttng::TCGen5MMAScaledOp mma,
                                const Products &products, Value more) {
  Location loc = mma.getLoc();

  Value a = mma.getA();
  if (auto alloc = a.getDefiningOp<ttng::TMEMAllocOp>()) {
    auto ty = cast<RankedTensorType>(alloc.getSrc().getType());
    a = ttg::LocalAllocOp::create(rw, loc, sharedType(ty, {1, 0}),
                                  alloc.getSrc());
  }
  Value zero = i32(rw, loc, 0);
  auto loop = scf::ForOp::create(
      rw, loc, zero, i32(rw, loc, mma.getBlockK() / 32), i32(rw, loc, 1));
  rw.setInsertionPointToStart(loop.getBody());
  Value group = loop.getInductionVar();
  Value next =
      arith::CmpIOp::create(rw, loc, arith::CmpIPredicate::ne, group, zero);
  more = arith::OrIOp::create(rw, loc, more, next);
  auto prepare = [&](Value desc, Value scales, bool lhs) {
    unsigned axis = lhs ? 1 : 0;
    SmallVector<unsigned> order{axis, 1 - axis}, size(2, 1);
    size[axis] = 32;
    SmallVector<int64_t> shape(
        cast<ttg::MemDescType>(desc.getType()).getShape());
    shape[axis] = 32;
    auto layout = ttg::BlockedEncodingAttr::get(rw.getContext(), shape, size,
                                                order, 4, 32, 1);
    auto type = RankedTensorType::get(shape, rw.getI16Type(), layout);
    Value scale = selectScale(rw, loc, scales, group, lhs);
    Value payload =
        loadScaledPayload(rw, mma, lhs, desc, zero, group, type, scale);
    return prepareDigits(rw, loc, payload, order);
  };
  auto lhs = prepare(a, mma.getAScale(), true);
  auto rhs = prepare(mma.getB(), mma.getBScale(), false);
  return issueLoop(rw, loc, loop, products, lhs, rhs, more);
}

template <typename Op>
SmallVector<Value> lowerLoop(PatternRewriter &rw, Op mma,
                             ttng::TMEMStoreOp init, ttng::TMEMLoadOp load) {
  auto mod = mma->template getParentOfType<ModuleOp>();
  auto loop = dyn_cast<scf::ForOp>(mma->getParentOp());
  if (!loop || ttg::lookupNumWarps(mma->getParentRegion()) != 4 ||
      mma.getTwoCtas() || mma.getMulticast() ||
      init.getSrc().getType() != load.getResult().getType())
    return {};
  auto barrier = matchPrivateBarrier(mma);
  if (!barrier)
    return {};
  auto inputs = matchTile(mod, mma);
  if (!inputs)
    return {};
  Value useD = initialUseD(loop, mma.getUseD());
  if (!useD || !loop.getInductionVar().getType().isInteger(32) ||
      loop.getUnsignedCmp())
    return {};
  OpBuilder::InsertionGuard guard(rw);
  auto loc = mma.getLoc();
  auto out = load.getResult().getType();
  auto ints = out.clone(rw.getI32Type());
  rw.setInsertionPoint(loop);
  Value seed = ExperimentalFPSanEmbedOp::create(rw, loc, ints, init.getSrc());
  if (!matchPattern(useD, m_One())) {
    Value zero = arith::ConstantOp::create(rw, loc, rw.getZeroAttr(ints));
    Value empty =
        arith::CmpIOp::create(rw, loc, arith::CmpIPredicate::sge,
                              loop.getLowerBound(), loop.getUpperBound());
    Value useSeed = arith::OrIOp::create(rw, loc, useD, empty);
    seed = arith::SelectOp::create(rw, loc, useSeed, seed, zero);
  }
  // Thread all original iter_args (including any pipeline state) through
  // the groups unchanged. Only the digit accumulators reset at a boundary.
  SmallVector<Value> state(loop.getInitArgs());
  state.push_back(seed);
  // Widen the group induction variable. Its step and clipped end can
  // overflow i32 even when all of the original loop indices fit.
  auto extend = [&](Value v) {
    return arith::ExtSIOp::create(rw, loc, rw.getI64Type(), v);
  };
  auto narrow = [&](Value v) {
    return arith::TruncIOp::create(rw, loc, rw.getI32Type(), v);
  };
  Value lower = extend(loop.getLowerBound()),
        upper = extend(loop.getUpperBound());
  Value count =
      arith::ConstantIntOp::create(rw, loc, maxExactK / inputs->k, 64);
  Value step = arith::MulIOp::create(rw, loc, extend(loop.getStep()), count);
  auto groups = scf::ForOp::create(rw, loc, lower, upper, step, state);
  for (auto [old, next] :
       llvm::zip(loop.getResults(), groups.getResults().drop_back()))
    old.replaceAllUsesWith(next);
  rw.setInsertionPointToStart(groups.getBody());
  Value start = groups.getInductionVar();
  Value stop = arith::MinSIOp::create(
      rw, loc, arith::AddIOp::create(rw, loc, start, step), upper);
  start = narrow(start);
  stop = narrow(stop);
  loop->moveBefore(groups.getBody(), groups.getBody()->end());
  loop.getLowerBoundMutable().assign(start);
  loop.getUpperBoundMutable().assign(stop);
  loop.getInitArgsMutable().assign(groups.getRegionIterArgs().drop_back());
  rw.setInsertionPoint(loop);
  auto products =
      allocateProducts(rw, loc, mma.getD().getType(), inputs->products);
  rw.setInsertionPoint(mma);
  Value more = arith::CmpIOp::create(rw, loc, arith::CmpIPredicate::ne,
                                     loop.getInductionVar(), start);
  auto native = issuePrivate(rw, mma, products, more);
  rw.eraseOp(barrier->init);
  rw.eraseOp(barrier->wait);
  rw.eraseOp(barrier->end);
  rw.eraseOp(mma);
  rw.setInsertionPointToEnd(groups.getBody());
  Value sum = products.addTo(rw, loc, groups.getRegionIterArgs().back());
  SmallVector<Value> results(loop.getResults());
  results.push_back(sum);
  scf::YieldOp::create(rw, loc, results);
  rw.setInsertionPoint(load);
  rw.replaceOpWithNewOp<ExperimentalFPSanUnembedOp>(load, out,
                                                    groups.getResults().back());
  rw.eraseOp(init);
  return native;
}

// Across iterations only a single row tile can keep its digit planes
// live. A fixed trip count gives paired CTAs identical flush points.
// The first group inherits the original seed. Subsequent groups always
// add to the last published integer result.
struct Publication {
  Value useD;
  Value accumulate;
  Value publish;
};

static Publication planPublication(PatternRewriter &rw,
                                   ttng::MMAv5OpInterface mma, int64_t k) {
  Publication each{mma.useAccumulator(), {}, {}};
  auto loop = cast<scf::ForOp>(mma->getParentOp());
  auto iv = loop.getInductionVar();
  auto end = getConstantIntValue(loop.getUpperBound());
  if (!iv.getType().isInteger(32) || loop.getUnsignedCmp() ||
      !matchPattern(loop.getLowerBound(), m_Zero()) ||
      !matchPattern(loop.getStep(), m_One()) || !end || *end <= 1 ||
      k >= maxExactK)
    return each;
  Value seed = initialUseD(loop, mma.useAccumulator());
  if (!seed)
    return each;
  Location loc = mma.getLoc();
  auto cmp = [&](arith::CmpIPredicate pred, Value x, Value y) -> Value {
    return arith::CmpIOp::create(rw, loc, pred, x, y);
  };
  // Supported K sizes and maxExactK are powers of two.
  using P = arith::CmpIPredicate;
  Value mask = i32(rw, loc, maxExactK / k - 1);
  Value phase = arith::AndIOp::create(rw, loc, iv, mask);
  Value more = cmp(P::ne, phase, i32(rw, loc, 0));
  Value last = cmp(P::eq, iv, i32(rw, loc, *end - 1));
  return {arith::OrIOp::create(rw, loc, seed, cmp(P::ugt, iv, mask)), more,
          arith::OrIOp::create(rw, loc, last, cmp(P::eq, phase, mask))};
}

} // namespace

SmallVector<Value> tryLowerNativeMma(PatternRewriter &rw, Operation *op,
                                     ttng::TMEMStoreOp init,
                                     ttng::TMEMLoadOp load) {
  if (auto mma = dyn_cast<ttng::TCGen5MMAOp>(op))
    return lowerLoop(rw, mma, init, load);
  if (auto mma = dyn_cast<ttng::TCGen5MMAScaledOp>(op))
    return lowerLoop(rw, mma, init, load);
  return {};
}

// A partition consumes one input tile and must publish the exact integer
// result before it releases that tile. Use the same bounded products as
// private loops, with one group per MMA and up to 128 rows per CTA.
bool supportsPartitionProducts(ttng::MMAv5OpInterface mma, bool lhsUnit) {
  auto a = mma.getA().getType(), b = mma.getB().getType(),
       d = mma.getAccumulator().getType();
  bool pair = mma.getTwoCtas();
  unsigned ctas = pair ? 2 : 1;
  if (ttg::lookupNumCTAs(mma) != ctas || a.getRank() != 2 || b.getRank() != 2 ||
      d.getRank() != 2 ||
      !isa<ttg::SharedMemorySpaceAttr>(a.getMemorySpace()) ||
      !isa<ttg::SharedMemorySpaceAttr>(b.getMemorySpace()) ||
      !d.getElementType().isF32() ||
      !isa<ttng::TensorMemoryEncodingAttr>(d.getEncoding()))
    return false;
  int64_t m = d.getShape()[0], n = d.getShape()[1];
  auto rows = ttg::getCGALayout(a.getEncoding()),
       cols = ttg::getCGALayout(b.getEncoding());
  if (rows != ttg::getCGALayout(d.getEncoding()) ||
      rows.getCTASplitNum() != SmallVector<unsigned>({ctas, 1}) ||
      cols.getCTASplitNum() != SmallVector<unsigned>({1, ctas}))
    return false;
  if (isa<ttng::TCGen5MMAOp>(mma.getOperation())) {
    int64_t k = a.getShape()[1];
    if (pair || mma.getMulticast() || (m != 64 && m != 128) || n < 32 ||
        n > 128 || !llvm::isPowerOf2_64(n) || k < 16 || k > maxExactK ||
        k % 16 || !llvm::isPowerOf2_64(k) || a.getShape()[0] != m ||
        b.getShape() != ArrayRef<int64_t>({k, n}) ||
        (!a.getElementType().isF16() && !a.getElementType().isBF16()) ||
        a.getElementType() != b.getElementType())
      return false;
    return true;
  }
  auto scaled = dyn_cast<ttng::TCGen5MMAScaledOp>(mma.getOperation());
  // Forwarding the scale copy also moves its reads into the MMA.
  // Keep that optimization limited to unconditional operations.
  if (!scaled || !matchPattern(mma.getPredicate(), m_One()) ||
      !isByte((lhsUnit ? a : b).getElementType()))
    return false;
  int64_t k = scaled.getBlockK();
  auto scaleMatches = [&](ttg::MemDescType scale, int64_t extent) {
    return scale.getElementType().isInteger(8) &&
           scale.getShape() == ArrayRef<int64_t>({extent, k / 32});
  };
  // A row tile must stay local to its original CTA. Splitting a
  // taller two-CTA input would change the bit that selects the CTA.
  if ((pair && m != 256) || m % 128 || (n != 128 && !(pair && n == 256)) ||
      k < 32 || k > maxExactK || !llvm::isPowerOf2_64(k) ||
      !isMXOperand(a, scaled.getAType(), m, k, true) ||
      !isMXOperand(b, scaled.getBType(), n, k, false) ||
      !scaleMatches(scaled.getAScale().getType(), m) ||
      !scaleMatches(scaled.getBScale().getType(), n))
    return false;
  return true;
}

SmallVector<Value> emitPartitionProducts(
    PatternRewriter &rw, ttng::MMAv5OpInterface mma, bool delayPublication,
    function_ref<Value(bool, Value, Value, RankedTensorType)> load,
    function_ref<void(Value, Value, Value, Value)> store) {
  auto scaled = dyn_cast<ttng::TCGen5MMAScaledOp>(mma.getOperation());
  int64_t width = scaled ? 32 : 16;
  int64_t k = scaled ? scaled.getBlockK() : mma.getA().getType().getShape()[1];
  auto ctx = rw.getContext();
  auto loc = mma.getLoc();
  bool pair = mma.getTwoCtas();
  unsigned ctas = pair ? 2 : 1;
  auto dst = mma.getAccumulator().getType();
  int64_t m = std::min<int64_t>(128 * ctas, dst.getShape()[0]),
          n = dst.getShape()[1];
  auto cga = ttg::getCGALayout(dst.getEncoding());
  auto tmem = ttng::TensorMemorySpaceAttr::get(ctx);
  auto type = [&](int64_t width, Type elem, bool mut) {
    auto enc =
        ttng::TensorMemoryEncodingAttr::get(ctx, m / ctas, width, 1, cga, pair);
    return ttg::MemDescType::get({m, width}, elem, enc, tmem, mut);
  };
  auto regs = [](ttg::MemDescType mem) {
    return RankedTensorType::get(mem.getShape(), mem.getElementType(),
                                 ttng::getDefaultLayoutForTmemLdSt(mem, 4));
  };
  Value zero = i32(rw, loc, 0);
  auto loop = [&](int bound, int step) {
    auto op = scf::ForOp::create(rw, loc, zero, i32(rw, loc, bound),
                                 i32(rw, loc, step));
    rw.setInsertionPointToStart(op.getBody());
    return op;
  };
  Publication schedule{mma.useAccumulator(), {}, {}};
  if (delayPublication && m == dst.getShape()[0])
    schedule = planPublication(rw, mma, k);
  // The biased conversion needs every partial sum in [-2^22, 2^22].
  // A short dot can also afford unsigned low digits, saving a carry.
  // For scaled products the unit-scale operand is a signed byte.
  // Grouped products can span several dots and use balanced digits.
  auto fitsBias = [&](int lhs, int rhs) {
    return !schedule.publish && int64_t(k) * lhs * rhs <= (1 << 22);
  };
  bool biased = fitsBias(128, 128);
  bool unsignedLow = fitsBias(255, scaled ? 128 : 255);
  auto rows = loop(dst.getShape()[0], m);
  Value row = rows.getInductionVar();
  auto products = [&] {
    OpBuilder::InsertionGuard guard(rw);
    if (schedule.publish)
      rw.setInsertionPoint(mma->getParentOp());
    return allocateProducts(rw, loc, type(n, rw.getF32Type(), true),
                            scaled ? 2 : 4);
  }();
  auto groups = loop(k / width, 1);
  Value group = groups.getInductionVar();
  auto prepare = [&](bool lhs) {
    Value desc = lhs ? mma.getA() : mma.getB();
    auto layout =
        ttg::getCGALayout(cast<ttg::MemDescType>(desc.getType()).getEncoding());
    SmallVector<int64_t> shape{lhs ? m : width, lhs ? width : n};
    unsigned axis = lhs ? 1 : 0;
    SmallVector<unsigned> order{axis, 1 - axis}, size(2, 1);
    size[axis] = scaled ? 32 : 8;
    auto enc =
        ttg::BlockedEncodingAttr::get(ctx, shape, size, order, 4, 32, layout);
    auto tile = RankedTensorType::get(shape, rw.getI16Type(), enc);
    Value offset = lhs ? row : zero;
    Value payload = load(lhs, offset, group, tile);
    if (!scaled || !lhs || pair)
      return prepareDigits(rw, loc, payload, order, unsignedLow);
    // On one CTA there is room alongside D in TMEM. This saves scarce
    // shared storage in kernels with several prefetched stages.
    auto mem = type(32, rw.getF16Type(), true);
    Digits result{mem, getDigits(rw, loc, payload, unsignedLow)};
    for (Value &digit : result.values)
      digit = ttg::ConvertLayoutOp::create(rw, loc, regs(mem), digit);
    return result;
  };
  auto lhs = prepare(true);
  auto rhs = prepare(false);
  Value more =
      arith::CmpIOp::create(rw, loc, arith::CmpIPredicate::ne, group, zero);
  if (schedule.accumulate)
    more = arith::OrIOp::create(rw, loc, more, schedule.accumulate);
  auto native = issueLoop(rw, loc, groups, products, lhs, rhs, more, pair);

  if (schedule.publish) {
    auto active = scf::IfOp::create(rw, loc, schedule.publish, false);
    rw.setInsertionPointToStart(active.thenBlock());
  }
  // Each stack owns the same rows across contiguous TMEM columns,
  // including the half-row allocations for M=64. Split only the columns
  // to bound register pressure when reconstructing the result.
  int stripWidth = n >= 128 && m >= 128 ? 32 : 16;
  assert(n % stripWidth == 0 && "product strips must cover all columns");
  auto strip = type(stripWidth, rw.getF32Type(), true);
  auto view =
      ttg::MemDescType::get({products.depth * (n / stripWidth), m, stripWidth},
                            rw.getF32Type(), strip.getEncoding(), tmem, true);
  Products sliced{strip, {}, products.depth};
  for (Value stack : products.stacks)
    sliced.stacks.push_back(
        ttg::MemDescReinterpretOp::create(rw, loc, view, stack));
  auto columns = loop(n / stripWidth, 1);
  Value j = columns.getInductionVar();
  auto ints = regs(strip).clone(rw.getI32Type());
  // Cancel the bias once, weighted by the sum of the place values.
  uint32_t weights = scaled ? 257 : 257 * 257;
  uint32_t correction = biased ? 0u - 0x4b400000u * weights : 0u;
  Value seed = arith::ConstantOp::create(
      rw, loc, DenseElementsAttr::get(ints, rw.getI32IntegerAttr(correction)));
  Value sum = sliced.addTo(rw, loc, seed, j, biased);
  Value col = arith::MulIOp::create(rw, loc, j, i32(rw, loc, stripWidth));
  store(row, col, sum, schedule.useD);
  // Finish reading all products before reusing their storage.
  rw.setInsertionPointAfter(columns);
  ttg::BarrierOp::create(rw, loc, ttg::AddrSpace::Local);
  rw.setInsertionPointAfter(rows);
  return native;
}

} // namespace mlir::triton::instrument
