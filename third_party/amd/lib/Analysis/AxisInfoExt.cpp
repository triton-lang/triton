#include "third_party/amd/include/Analysis/AxisInfoExt.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"
#include <numeric>

namespace mlir::triton::AMD {

namespace {
class ExtractSliceOpAxisInfoVisitor : public AxisInfoVisitor {
public:
  using AxisInfoVisitor::AxisInfoVisitor;

  AxisInfo
  getAxisInfo(Operation *op,
              ArrayRef<const dataflow::Lattice<AxisInfo> *> operands) final {
    auto extractSlice = cast<amdgpu::ExtractSliceOp>(op);
    auto offsetsAttr = extractSlice.getStaticOffsetsAttr();
    auto outputShape = extractSlice.getResult().getType().getShape();

    assert(extractSlice->getNumOperands() == operands.size());
    auto srcInfo = operands[0]->getValue();

    auto contiguity = srcInfo.getContiguity();
    auto divisibility = srcInfo.getDivisibility();
    auto constancy = srcInfo.getConstancy();
    auto constant = srcInfo.getConstantValue();
    SmallVector<int64_t> newContiguity;
    SmallVector<int64_t> newDivisibility;
    SmallVector<int64_t> newConstancy;
    const int rank = contiguity.size();
    for (int dim = 0; dim < rank; ++dim) {
      int64_t offset = offsetsAttr[dim];

      // newContiguity: When extracting at an offset, contiguous groups may be
      // split. If the offset aligns with contiguity boundaries (offset %
      // contiguity == 0), contiguity is preserved. Otherwise, the new
      // contiguity is the gcd of the offset and source contiguity.
      // Also capped by the output shape.
      int64_t newContig = std::gcd(offset, contiguity[dim]);
      newContig = std::min(newContig, outputShape[dim]);
      newContiguity.push_back(newContig);

      // newDivisibility: The first element of each contiguous group shifts by
      // the offset. If original first element was divisible by D, the new first
      // element (at original_first + offset) is divisible by gcd(D, offset).
      int64_t offsetInContigTile = offset % contiguity[dim];
      int64_t newDiv = std::gcd(divisibility[dim], offsetInContigTile);
      newDivisibility.push_back(newDiv);

      // newConstancy is computed with same rules as contiguity.
      int64_t newConst = std::gcd(offset, constancy[dim]);
      newConst = std::min(newConst, outputShape[dim]);
      newConstancy.push_back(newConst);
    }
    return AxisInfo(newContiguity, newDivisibility, newConstancy, constant);
  }

  virtual bool match(Operation *op) final {
    return isa<amdgpu::ExtractSliceOp>(op);
  }
};

// A buffer descriptor is as aligned as its base pointer, which buffer ops use
// to vectorize accesses through it.
class MakeBufferDescOpAxisInfoVisitor : public AxisInfoVisitor {
public:
  using AxisInfoVisitor::AxisInfoVisitor;

  AxisInfo
  getAxisInfo(Operation *op,
              ArrayRef<const dataflow::Lattice<AxisInfo> *> operands) final {
    return operands[0]->getValue();
  }

  virtual bool match(Operation *op) final {
    return isa<amdgpu::MakeBufferDescOp>(op);
  }
};

// As for tt.load, the result of a buffer load repeats wherever all of its
// tensor operands repeat: the offsets, mask, other and a tensor soffset. A
// tensor soffset is uniform across lanes but can differ between the registers
// of a thread. The base pointer, or buffer descriptor, and stride are scalars.
//
// This applies to the non-atomic amdg.buffer_load only. buffer_atomic_load,
// buffer_atomic_rmw and buffer_atomic_cas also return tensors, but elements
// with equal addresses can still read different values: an RMW or CAS can see
// an earlier update to its own address, and an atomic load is used to poll.
// Their results must stay pessimistic, so do not match BufferOpInterface here.
class BufferLoadOpAxisInfoVisitor : public AxisInfoVisitor {
public:
  using AxisInfoVisitor::AxisInfoVisitor;

  AxisInfo
  getAxisInfo(Operation *op,
              ArrayRef<const dataflow::Lattice<AxisInfo> *> operands) final {
    int rank = cast<RankedTensorType>(op->getResult(0).getType()).getRank();
    AxisInfo::DimVectorT contiguity(rank, 1), divisibility(rank, 1),
        constancy(rank, 0);
    for (auto [operand, info] : llvm::zip_equal(op->getOperands(), operands)) {
      if (!isa<RankedTensorType>(operand.getType()))
        continue;
      const AxisInfo &operandInfo = info->getValue();
      assert(operandInfo.getRank() == rank &&
             "buffer_load tensor operand rank must match the result rank");
      for (int d = 0; d < rank; ++d)
        constancy[d] = std::gcd(constancy[d], operandInfo.getConstancy(d));
    }
    return AxisInfo(contiguity, divisibility, constancy);
  }

  bool match(Operation *op) final { return isa<amdgpu::BufferLoadOp>(op); }
};
} // namespace

AxisInfoAnalysisExt::AxisInfoAnalysisExt(DataFlowSolver &solver)
    : triton::AxisInfoAnalysis(solver) {
  visitors.append<ExtractSliceOpAxisInfoVisitor>();
  visitors.append<MakeBufferDescOpAxisInfoVisitor>();
  visitors.append<BufferLoadOpAxisInfoVisitor>();
}

triton::AxisInfoAnalysis *
AxisInfoAnalysisExt::loadAnalysis(DataFlowSolver *solver) {
  return solver->load<AxisInfoAnalysisExt>();
}

} // namespace mlir::triton::AMD
