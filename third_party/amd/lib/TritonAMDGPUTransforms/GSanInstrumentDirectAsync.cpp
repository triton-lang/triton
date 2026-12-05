#include "GSanBufferAccess.h"
#include "TritonAMDGPUTransforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"

namespace mlir {

#define GEN_PASS_DEF_TRITONAMDGPUGSANINSTRUMENTDIRECTASYNC
#include "TritonAMDGPUTransforms/Passes.h.inc"

namespace tt = mlir::triton;
namespace tti = mlir::triton::instrument;
namespace ttg = mlir::triton::gpu;
namespace amdgpu = mlir::triton::amdgpu;

namespace {

// Recover an element's position within the issued dword.  Blocked layouts
// enumerate contiguous per-lane registers along their fastest dimension;
// require the offset and mask facts used by the lowering to permit at least
// a dword there.  This also supports unaligned scalar offsets: grouping is
// relative to the vector start, not the absolute global address.
FailureOr<Value> getSubwordPosition(amdgpu::BufferLoadToLocalOp op,
                                    OpBuilder &b, int64_t elemBytes,
                                    tt::ModuleAxisInfoAnalysis &axisInfo) {
  auto ty = cast<RankedTensorType>(op.getOffsets().getType());
  auto blocked = dyn_cast<ttg::BlockedEncodingAttr>(ty.getEncoding());
  int64_t pack = 4 / elemBytes;
  if (!blocked)
    return op.emitError("GSan sub-dword buffer async copies require a blocked "
                        "layout with provably contiguous dword groups");
  unsigned dim = blocked.getOrder()[0];
  const auto *offsetInfo = axisInfo.getAxisInfo(op.getOffsets());
  const auto *maskInfo =
      op.getMask() ? axisInfo.getAxisInfo(op.getMask()) : nullptr;
  if (blocked.getSizePerThread()[dim] < pack || ty.getShape()[dim] < pack ||
      (!offsetInfo || std::max<int64_t>(offsetInfo->getContiguity(dim),
                                        op.getContiguity()) < pack) ||
      (op.getMask() && (!maskInfo || maskInfo->getConstancy(dim) < pack)))
    return op.emitError(
        "GSan sub-dword buffer async copies require provably "
        "contiguous, uniformly masked dword groups in each lane");

  // Slice away every other dimension, then restore singleton dimensions to
  // broadcast the logical coordinate over the original blocked tensor.
  auto encoding = cast<ttg::DistributedEncodingTrait>(blocked);
  SmallVector<unsigned> sliced;
  for (int d = ty.getRank() - 1; d >= 0; --d) {
    if (d == dim)
      continue;
    encoding = cast<ttg::DistributedEncodingTrait>(
        ttg::SliceEncodingAttr::get(b.getContext(), d, encoding));
    sliced.push_back(d);
  }
  auto rangeTy =
      RankedTensorType::get({ty.getShape()[dim]}, b.getI32Type(), encoding);
  Value position =
      tt::MakeRangeOp::create(b, op.getLoc(), rangeTy, 0, ty.getShape()[dim]);
  for (unsigned d : llvm::reverse(sliced))
    position = tt::ExpandDimsOp::create(b, op.getLoc(), position, d);
  position = tt::BroadcastOp::create(b, op.getLoc(), ty, position);
  auto constant = [&](int64_t value) -> Value {
    return arith::ConstantOp::create(
        b, op.getLoc(), DenseElementsAttr::get(ty, b.getI32IntegerAttr(value)));
  };
  position = arith::RemUIOp::create(b, op.getLoc(), position, constant(pack));
  return arith::MulIOp::create(b, op.getLoc(), position, constant(elemBytes))
      .getResult();
}

LogicalResult instrumentBufferCopy(amdgpu::BufferLoadToLocalOp op,
                                   tt::ModuleAxisInfoAnalysis &axisInfo) {
  auto base = amdgpu::findGSanBufferBase(op.getPtr());
  if (failed(base))
    return op.emitError("GSan direct async copies require a buffer descriptor "
                        "defined by amdg.make_buffer_desc; opaque, selected, "
                        "and loop-carried descriptors are unsupported");
  Type elemTy = cast<tt::PointerType>(base->ptr.getType()).getPointeeType();
  if (!elemTy.isIntOrFloat() && !isa<tt::PackedFloat4E2M1Type>(elemTy))
    return op.emitError("GSan cannot check direct buffer copies of ") << elemTy;
  int64_t elemBytes = amdgpu::getGSanBufferElemBytes(elemTy);
  if (elemBytes > 4 && elemBytes % 4 != 0)
    return op.emitError("GSan direct buffer copies require whole dwords for "
                        "elements wider than four bytes");

  // Hints are derived from the operands before this copy is instrumented.
  amdgpu::GSanBufferMergeHints hints = amdgpu::computeGSanBufferMergeHints(
      axisInfo, *base, op.getOffsets(), op.getSoffset(), op.getMask(),
      elemBytes);
  OpBuilder b(op);
  Value dwordPosition;
  if (elemBytes < 4) {
    auto position = getSubwordPosition(op, b, elemBytes, axisInfo);
    if (failed(position))
      return failure();
    dwordPosition = *position;
  }
  for (amdgpu::GSanBufferCheck check : amdgpu::buildGSanBufferChecks(
           b, op.getLoc(), *base, op.getOffsets(), op.getSoffset(),
           op.getMask(), elemTy, hints, dwordPosition))
    tti::ExperimentalGSanTensorAccessOp::create(b, op.getLoc(), check.ptr,
                                                check.mask,
                                                /*isStore=*/false);
  return success();
}

struct TritonAMDGPUGSanInstrumentDirectAsyncPass
    : impl::TritonAMDGPUGSanInstrumentDirectAsyncBase<
          TritonAMDGPUGSanInstrumentDirectAsyncPass> {
  void runOnOperation() override {
    SmallVector<Operation *> copies;
    getOperation().walk([&](Operation *op) {
      if (isa<amdgpu::BufferLoadToLocalOp, amdgpu::AsyncCopyLocalToGlobalOp>(
              op))
        copies.push_back(op);
    });
    if (copies.empty())
      return;
    bool failed = false;
    tt::ModuleAxisInfoAnalysis axisInfo(getOperation());
    for (Operation *op : copies) {
      if (auto copy = dyn_cast<amdgpu::BufferLoadToLocalOp>(op)) {
        if (::mlir::failed(instrumentBufferCopy(copy, axisInfo)))
          failed = true;
      } else if (auto copy = dyn_cast<amdgpu::AsyncCopyLocalToGlobalOp>(op)) {
        OpBuilder b(copy);
        tti::ExperimentalGSanTensorAccessOp::create(
            b, copy.getLoc(), copy.getDst(), copy.getMask(), /*isStore=*/true);
      }
    }
    if (failed)
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir
