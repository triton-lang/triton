/*
 * Copyright (c) 2023 NVIDIA Corporation & Affiliates. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/TritonGPUInterfaces.h"
#include "triton/Tools/Sys/GetEnv.h"

#include <numeric>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/TargetInfoBase.h"
#include "triton/Dialect/Triton/IR/Interfaces.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/NvmmaSmemAttrs.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/TensorMemoryUtils.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"

#include <cmath>

#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.cpp.inc"

using namespace mlir;
using namespace mlir::triton::gpu;
using namespace mlir::triton::nvidia_gpu;

namespace mlir {
namespace triton {
namespace nvidia_gpu {

namespace {

LinearLayout tensorMemoryToLinearLayout(ArrayRef<int64_t> shape,
                                        TensorMemoryEncodingAttr encoding) {
  // [Zeros in TMEM LinearLayouts]
  // If there is a zero in bases rows=32,64 this means that there is
  // broadcasting, i.e. the same tensor element is duplicated in different
  // addressable blocks If the zero is in any other row/col (i.e. within a given
  // warp-addressable tmem space) it means it is not defined

  // We model packed layouts as having the rows/cols dimensions of bitWidth=16
  // This means that a layout with unpacked=True is the same as one with
  // unpacked=False
  assert(shape.size() == 2);
  auto *ctx = encoding.getContext();
  auto kRow = StringAttr::get(ctx, "row");
  auto kCol = StringAttr::get(ctx, "col");
  auto dims = standardOutDimNames(ctx, 2);
  auto cgaLayout = encoding.getCGALayout();
  bool isM64TwoCTA = encoding.getBlockM() == 64 && encoding.getTwoCTAs();

  auto blockM = encoding.getBlockM();
  int32_t blockN = encoding.getBlockN();
  assert(blockM == 64 || blockM == 128);
  LinearLayout tile =
      LinearLayout::zeros1D(encoding.getColStride(), kCol, dims[1]);

  LinearLayout colLayout;
  if (encoding.getFp4Padded()) {
    // The physical low column bit selects the real/padded half, so the logical
    // column bits start one bit later than they do for dense TMEM layouts.
    colLayout *= LinearLayout::zeros1D(2, kCol, dims[1]);
  }
  colLayout *= LinearLayout::identity1D(
      llvm::divideCeil(blockN, isM64TwoCTA ? 2 : 1), kCol, dims[1]);

  if (blockM == 64 && !encoding.getTwoCTAs()) {
    tile *= LinearLayout::identity1D(16, kRow, dims[0]) * colLayout;
    auto bases = tile.getBases();
    auto shapePerCTA = getShapePerCTA(cgaLayout.getCTASplitNum(), shape);
    if (shapePerCTA[0] > blockM) {
      bases[kRow].push_back({64, 0});
    } else {
      bases[kRow].push_back({0, blockN});
    }
    bases[kRow].push_back({16, 0});
    bases[kRow].push_back({32, 0});
    tile = LinearLayout(std::move(bases), dims);
  } else {
    tile *= LinearLayout::identity1D(blockM, kRow, dims[0]) * colLayout;
    if (isM64TwoCTA) {
      auto bases = tile.getBases();
      bases[kRow].push_back({0, blockN / 2});
      tile = LinearLayout(std::move(bases), dims);
    }
  }
  return combineCtaCgaWithShape(tile, cgaLayout, shape);
}

LinearLayout
tensorMemoryScalesToLinearLayout(ArrayRef<int64_t> shape,
                                 TensorMemoryScalesEncodingAttr encoding) {
  assert(shape.size() == 2);
  auto *ctx = encoding.getContext();
  auto kRow = StringAttr::get(ctx, "row");
  auto kCol = StringAttr::get(ctx, "col");
  auto dims = standardOutDimNames(ctx, 2);
  auto cgaLayout = encoding.getCGALayout();
  auto shapePerCTA = getShapePerCTA(cgaLayout.getCTASplitNum(), shape);

  // https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-mma-scale-factor-a-layout-1x
  auto tile = LinearLayout::identity1D(32, kRow, dims[0]) *
              // Broadcasting along 'warps'
              LinearLayout::zeros1D(4, kRow, dims[0]) *
              LinearLayout::identity1D(4, kCol, dims[1]) *
              LinearLayout::identity1D(2, kCol, dims[0]);
  if (shapePerCTA[0] > tile.getOutDimSize(dims[0])) {
    // Pair adjacent 64x4 pieces before applying blockRepOrder.
    tile *= LinearLayout::identity1D(2, kCol, dims[0]);
  }

  if (encoding.getBlockRepOrder() == TensorMemoryScalesBlockRepOrder::K_THEN_MN)
    tile = tile.transposeOuts({dims[1], dims[0]});
  return combineCtaCgaWithShape(tile, cgaLayout, shape);
}

struct TritonNvidiaGPUTensorMemoryInterface : DialectTensorMemoryInterface {
  using DialectTensorMemoryInterface::DialectTensorMemoryInterface;

  bool supportsEncoding(Attribute encoding) const override {
    return isa<TensorMemoryEncodingAttr, TensorMemoryScalesEncodingAttr>(
        encoding);
  }

  bool isMemorySpace(Attribute memorySpace) const override {
    return isa<TensorMemorySpaceAttr>(memorySpace);
  }

  SideEffects::Resource *getMemoryResource() const override {
    return TensorMemory::get();
  }

  LinearLayout toLinearLayout(ArrayRef<int64_t> shape,
                              Attribute encoding) const override {
    if (auto enc = dyn_cast<TensorMemoryEncodingAttr>(encoding))
      return tensorMemoryToLinearLayout(shape, enc);
    return tensorMemoryScalesToLinearLayout(
        shape, cast<TensorMemoryScalesEncodingAttr>(encoding));
  }

  LinearLayout toLinearLayout(MemDescType type) const override {
    // TMEM is unswizzled: trim the allocation layout to the logical subview.
    auto shape = dropPipeliningDim(type.getShape(), type.getEncoding());
    auto allocShape =
        dropPipeliningDim(type.getAllocShape(), type.getEncoding());
    auto ll = gpu::toLinearLayout(allocShape, type.getEncoding());
    auto outDims = llvm::to_vector(ll.getOutDimNames());
    ll = ensureLayoutNotLargerThan(ll, outDims, shape);

    auto kCol = StringAttr::get(type.getContext(), "col");
    unsigned minCols = 32 / type.getElementTypeBitWidth();
    // Keep padding declared by a complete allocation.
    unsigned nCols =
        shape == allocShape
            ? ll.getInDimSize(kCol)
            : 1u << llvm::bit_width(getInputBasisMask(ll, kCol, outDims));
    return ll.resizeInDim(kCol, std::max(minCols, nCols));
  }

  LogicalResult
  verifyRank(Attribute encoding, ArrayRef<int64_t> shape,
             function_ref<InFlightDiagnostic()> emitError) const override {
    if (isa<TensorMemoryEncodingAttr>(encoding)) {
      if (shape.size() != 2 && shape.size() != 3)
        return emitError() << "rank must be 2 or 3";
    } else if (shape.size() != 2) {
      return emitError() << "tensor-memory scale descriptors must have rank 2; "
                         << "got " << shape.size();
    }
    return success();
  }

  LogicalResult verifyDescriptor(
      Attribute encoding, Attribute memorySpace, Type elementType,
      ArrayRef<int64_t> shape, ArrayRef<int64_t> allocShape,
      function_ref<InFlightDiagnostic()> emitError) const override {
    if (!isa<TensorMemorySpaceAttr>(memorySpace))
      return emitError() << "memorySpace must be TensorMemorySpace";
    unsigned bitwidth = getIntOrFloatOrPtrBitWidth(elementType);
    if (auto enc = dyn_cast<TensorMemoryEncodingAttr>(encoding)) {
      if (bitwidth < 8)
        return emitError() << "tensor-memory element type bit width must be at "
                              "least 8; got "
                           << bitwidth;
      if (bitwidth * enc.getColStride() > 32) {
        return emitError()
               << "bitwidth * colStride must be less than or equal to 32. Got "
               << bitwidth << " and " << enc.getColStride();
      }
      auto ctaSplit = enc.getCGALayout().getCTASplitNum();
      auto blockN = std::min<int32_t>(enc.getBlockN(), shape.back());
      if (shape[shape.size() - 2] < enc.getBlockM() * ctaSplit[0] ||
          shape[shape.size() - 1] < blockN * ctaSplit[1]) {
        return emitError() << "the tensor shape must be at least "
                           << enc.getBlockM() * ctaSplit[0] << "x"
                           << blockN * ctaSplit[1] << ". Got " << shape;
      }
      return success();
    }
    auto enc = cast<TensorMemoryScalesEncodingAttr>(encoding);
    if (allocShape.size() != 2) {
      return emitError() << "Scales don't currently support multibuffering";
    }
    if (bitwidth != 8) {
      return emitError() << "bitwidth must be 8";
    }
    // TMEM stores require 16 independently addressable rows per CTA.
    auto shapePerCTA = getShapePerCTA(enc, allocShape);
    if (shapePerCTA[0] < 16)
      return emitError() << "tensor-memory scale allocations require at least "
                            "16 rows per CTA; got "
                         << shapePerCTA[0];
    return success();
  }

  LogicalResult verifyReinterpretRows(
      MemDescType srcTy, MemDescType dstTy, const LinearLayout &srcAllocation,
      const LinearLayout &dstAllocation,
      function_ref<InFlightDiagnostic()> emitError) const override {
    auto srcAlloc = getTmemAllocSizes(srcTy);
    auto dstAlloc = getTmemAllocSizes(dstTy);
    if (dstAlloc.numRows > srcAlloc.numRows)
      return emitError() << "result tensor-memory row footprint ("
                         << dstAlloc.numRows << ") exceeds the source view ("
                         << srcAlloc.numRows << ")";

    auto row = StringAttr::get(srcTy.getContext(), "row");
    auto srcLogicalDims = llvm::to_vector(srcAllocation.getOutDimNames());
    auto dstLogicalDims = llvm::to_vector(dstAllocation.getOutDimNames());
    uint64_t allocationRows =
        getInputBasisMask(srcAllocation, row, srcLogicalDims);
    uint64_t visibleRows =
        getInputBasisMask(toLinearLayout(srcTy), row, srcLogicalDims);
    uint64_t destinationRows =
        getInputBasisMask(dstAllocation, row, dstLogicalDims);
    if (destinationRows & (allocationRows & ~visibleRows))
      return emitError()
             << "result accesses tensor-memory rows outside the source subview";
    return success();
  }

  LogicalResult
  verifyIndex(MemDescType src, MemDescType dst,
              function_ref<InFlightDiagnostic()> emitError) const override {
    if (isa<TensorMemoryEncodingAttr>(src.getEncoding()) &&
        (src.getRank() != 3 || dst.getRank() != 2))
      return emitError() << "only 3D -> 2D subviews are supported for "
                            "TensorMemoryEncodingAttr";
    return success();
  }
};

} // namespace

LogicalResult
CachePolicyAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                        triton::CacheModifier cacheModifier,
                        CacheEvictionPriority l1, CacheEvictionPriority primary,
                        CacheEvictionPriority secondary, FloatAttr fraction,
                        IntegerAttr prefetchSize) {
  using Priority = CacheEvictionPriority;
  if (cacheModifier != triton::CacheModifier::NONE && l1 != Priority::NONE)
    return emitError()
           << "cache modifier cannot be combined with an L1 eviction priority";

  if (primary == Priority::NO_ALLOCATE)
    return emitError() << "invalid L2 primary eviction priority '"
                       << stringifyCacheEvictionPriority(primary) << "'";

  if (primary != Priority::NONE) {
    if (secondary == Priority::NONE || !fraction)
      return emitError() << "L2 policy requires l2_secondary and l2_fraction";
    if (secondary != Priority::EVICT_FIRST &&
        secondary != Priority::EVICT_UNCHANGED)
      return emitError() << "invalid L2 secondary eviction priority '"
                         << stringifyCacheEvictionPriority(secondary) << "'";
    double value = fraction.getValueAsDouble();
    if (!fraction.getType().isF32() || !std::isfinite(value) || value <= 0.0 ||
        value > 1.0)
      return emitError() << "L2 fraction must be a finite f32 in (0, 1]";
  } else if (secondary != Priority::NONE || fraction) {
    return emitError() << "l2_secondary and l2_fraction require l2_primary";
  }

  if (prefetchSize) {
    int64_t size = prefetchSize.getInt();
    if (!prefetchSize.getType().isInteger(32) ||
        (size != 64 && size != 128 && size != 256))
      return emitError() << "L2 prefetch size must be 64, 128, or 256";
  }
  return success();
}

namespace {

FailureOr<gpu::CGAEncodingAttr> parseCGALayoutRankTwo(AsmParser &parser) {
  Attribute attr;
  if (parser.parseAttribute(attr).failed())
    return failure();
  if (auto cgaAttr = gpu::parseCGAAttr(parser, attr, /*rank=*/2))
    return *cgaAttr;
  return failure();
}

void printCGALayoutRankTwo(AsmPrinter &printer, gpu::CGAEncodingAttr cgaAttr) {
  gpu::printCGAAttr(printer, cgaAttr);
}

} // namespace

TensorMemoryScalesBlockRepOrder getTensorMemoryScalesBlockRepOrder(
    Operation *op, bool isA, ScaleDotElemType aType, ScaleDotElemType bType,
    Type aScaleElemType, Type bScaleElemType) {
  ModuleOp mod = op->getParentOfType<ModuleOp>();
  auto targetAttr = mod->getAttrOfType<StringAttr>(gpu::AttrTargetName);
  bool isRubin = targetAttr && targetAttr.getValue() == "cuda:107";
  // Rubin NVFP4 uses different orders for A and B:
  // A scales must advance along K before the next M tile, while B scales keep
  // the default order that advances along N before the next K tile.
  bool isRubinNVFP4xNVFP4 = isRubin && aType == ScaleDotElemType::E2M1 &&
                            bType == ScaleDotElemType::E2M1 &&
                            isa<Float8E4M3FNType>(aScaleElemType) &&
                            isa<Float8E4M3FNType>(bScaleElemType);
  return (isRubinNVFP4xNVFP4 && isA)
             ? TensorMemoryScalesBlockRepOrder::K_THEN_MN
             : TensorMemoryScalesBlockRepOrder::MN_THEN_K;
}

TMemAllocation getTmemAllocSizes(MemDescType memDescType) {
  auto *ctx = memDescType.getContext();
  auto S = [&](StringRef str) { return StringAttr::get(ctx, str); };
  auto kRow = S("row");
  auto kCol = S("col");
  // Remove multibuffering if present and preserve any tensor-memory subview.
  auto ll = toLinearLayout(memDescType);
  auto bitwidth = memDescType.getElementTypeBitWidth();
  int nRow = ll.getInDimSize(kRow);
  int nCol = llvm::divideCeil(ll.getInDimSize(kCol) * bitwidth, 32);
  // If we have just one 16xcol block per warp, we don't allocate 128 rows
  // we use 64 rows instead.
  // We could generalise this to when we have more zeros in the layout, but
  // the allocator does not support this yet
  if (ll.getBasis(kRow, llvm::Log2_32(16)) == ArrayRef{0, 0}) {
    nRow /= 2;
  }
  // If multibuffering is present, we need to allocate more cols
  if (memDescType.getRank() > 2) {
    assert(memDescType.getRank() == 3);
    nCol *= memDescType.getDimSize(0);
  }
  return {nRow, nCol};
}

uint32_t getTMemSubSliceOffset(MemDescType memDescType, int32_t offset,
                               int32_t dim) {
  auto layoutShape =
      dropPipeliningDim(memDescType.getAllocShape(), memDescType.getEncoding());
  if (memDescType.getRank() == 3 && dim == 0) {
    auto layout = toLinearLayout(layoutShape, memDescType.getEncoding());
    auto colDim = StringAttr::get(memDescType.getContext(), "col");
    return offset * llvm::divideCeil(layout.getInDimSize(colDim) *
                                         memDescType.getElementTypeBitWidth(),
                                     32);
  }

  dim -= memDescType.getRank() - layoutShape.size();
  auto llInv = toLinearLayout(memDescType).pseudoinvert();
  auto dimNames = llvm::to_vector(llInv.getInDimNames());
  SmallVector<std::pair<StringAttr, int32_t>> logicalOffsets;
  logicalOffsets.reserve(dimNames.size());
  for (auto dim : dimNames)
    logicalOffsets.push_back({dim, 0});
  logicalOffsets[dim].second = offset;

  auto rowCol = llInv.apply(logicalOffsets);
  uint32_t bitwidth = memDescType.getElementTypeBitWidth();
  uint32_t offsetRow = rowCol[0].second;
  uint32_t offsetCol = rowCol[1].second * bitwidth / 32;
  return offsetCol | offsetRow << 16;
}

LinearLayout getTileLayout(MLIRContext *ctx, TMemAccessAtom atom, bool unpacked,
                           bool withWarp) {
  auto str_attr = [&](StringRef str) { return StringAttr::get(ctx, str); };
  auto kReg = str_attr("register");
  auto kLane = str_attr("lane");
  auto kWarp = str_attr("warp");
  auto kRow = str_attr("row");
  auto kCol = str_attr("col");
  // Set the output order to be kRow, kCol and the input order to be kReg first
  LinearLayout tile = LinearLayout({{kReg, {}}, {kLane, {}}}, {kRow, kCol});
  // Each register moves 32/bitwidth (= 2) columns when unpacked
  if (unpacked) {
    tile *= LinearLayout::zeros1D(1, kReg, kCol, 2);
  }
  if (atom == TMemAccessAtom::I32x32b) {
    tile *= LinearLayout::identity1D(32, kLane, kRow);
  } else if (atom == TMemAccessAtom::I16x32bx2) {
    tile *= LinearLayout::identity1D(16, kLane, kRow);
  } else if (atom == TMemAccessAtom::I16x64b) {
    LinearLayout::BasesT bases;
    bases[kLane] = std::vector<std::vector<int32_t>>{
        {8, 0}, {0, 1}, {1, 0}, {2, 0}, {4, 0}};
    tile *= LinearLayout(std::move(bases), {kRow, kCol});
  } else if (atom == TMemAccessAtom::I16x128b) {
    tile *= LinearLayout::identity1D(4, kLane, kCol) *
            LinearLayout::identity1D(8, kLane, kRow) *
            LinearLayout::identity1D(2, kReg, kRow);
  } else if (atom == TMemAccessAtom::I16x256b) {
    tile *= LinearLayout::identity1D(2, kReg, kCol) *
            LinearLayout::identity1D(4, kLane, kCol) *
            LinearLayout::identity1D(8, kLane, kRow) *
            LinearLayout::identity1D(2, kReg, kRow);
  } else {
    llvm_unreachable("Unsupported TMEM access atom");
  }
  if (withWarp) {
    auto nCol = tile.getOutDimSize(kCol);
    auto bases = tile.getBases();
    bases[kWarp].push_back({32, 0});
    bases[kWarp].push_back({64, 0});
    tile = LinearLayout(std::move(bases), {{kRow, 128}, {kCol, nCol}}, false);
  }
  return tile;
}

static std::optional<LinearLayout>
getDistributedLayoutForTmemLdSt(const LinearLayout &ll, TMemAccessAtom atom,
                                unsigned numWarps, int bitwidth) {
  auto dims = to_vector(ll.getOutDimNames());
  assert(dims.size() == 2);
  auto rowColDims = to_vector(ll.getInDimNames());
  auto *ctx = dims[0].getContext();
  // This code is dual to the one in lowerTMemLdSt
  if (bitwidth != 32) {
    auto kReg = StringAttr::get(ctx, "register");
    auto [bestContig, quot] =
        factorMaximalIdentityPrefix(ll, rowColDims[1], dims[1], 32 / bitwidth);

    // Pack contiguous elements
    // This works to pack b8 or b16 into b32 but also b8 into b16 and recurse
    if (bestContig > 1) {
      auto ret = getDistributedLayoutForTmemLdSt(quot, atom, numWarps,
                                                 bitwidth * bestContig);
      if (!ret)
        return ret;
      auto castbbitwidth = LinearLayout::identity1D(bestContig, kReg, dims[1]);
      return castbbitwidth * ret.value();
    }
    if (auto maybeQuot = divideLeft(
            ll, LinearLayout::zeros1D(32 / bitwidth, rowColDims[1], dims[1]) *
                    LinearLayout::identity1D(2, rowColDims[1], dims[1]));
        bitwidth == 16 && maybeQuot) {
      // Unpacked case
      auto ret =
          getDistributedLayoutForTmemLdSt(*maybeQuot, atom, numWarps, 32);
      if (!ret)
        return ret;
      auto castbbitwidth = LinearLayout::identity1D(2, kReg, dims[1]);
      return castbbitwidth * ret.value();
    } else if (auto maybeQuot =
                   divideLeft(ll, LinearLayout::zeros1D(
                                      32 / bitwidth, rowColDims[1], dims[1]))) {
      // Software padding
      assert(maybeQuot);
      return getDistributedLayoutForTmemLdSt(*maybeQuot, atom, numWarps, 32);
    } else if (ll.getInDimSize(rowColDims[1]) == 1) {
      // Software padding with just one column
      return getDistributedLayoutForTmemLdSt(ll, atom, numWarps, 32);
    } else {
      // This can fail for fp4_padded layouts as we don't support implicit
      // padding and unpadding upon load yet.
      return std::nullopt;
    }
  }
  // getTileLayout returns the layout for a bitwidth of 32
  assert(bitwidth == 32);
  auto tile = getTileLayout(ctx, atom, false, /*withWarp=*/false);
  // Plan:
  // tile: register, lane -> row, cols
  // ll: row, cols -> dim0, dim1
  // We extend the tile to have the right vectorisation + warps and
  // the result is given by
  // ll o tile : register, lane, warp -> dim0, dim1

  auto nColsTile = tile.getOutDimSize(rowColDims[1]);
  auto nColsLL = ll.getInDimSize(rowColDims[1]);
  auto nColsMissing = nColsLL / nColsTile;
  if (nColsMissing == 0) {
    return std::nullopt;
  }
  auto kReg = StringAttr::get(ctx, "register");
  auto kLane = StringAttr::get(ctx, "lane");
  auto kWarp = StringAttr::get(ctx, "warp");
  auto kBlock = StringAttr::get(ctx, "block");
  bool instr32Rows = atom == TMemAccessAtom::I32x32b;
  bool layout16Rows =
      ll.getBasis(rowColDims[0], llvm::Log2_32(16)) == ArrayRef{0, 0};

  // We are choosing the distributed layout (ll o tile). In the lowering
  // we will do ll^{-1} o (ll o tile) and we expect to get tile back.
  // For this to be possible, ll should accept a left-inverse, that is, it
  // should be injective
  // In less fancy words, we look for the `comp` layout not to have any zero
  // basis as that would disallow the resulting layout to be left-divisible by
  // the tile
  auto trivialBlock = LinearLayout::identity1D(1, kBlock, kBlock);
  auto comp = (tile * trivialBlock)
                  .compose(ll)
                  .sublayout({kReg, kLane}, to_vector(ll.getOutDimNames()));
  if (instr32Rows) {
    // We will use 16x32bx2 instruction for lane=16 so we remove the last lane
    // basis
    comp = comp.resizeInDim(kLane, comp.getInDimSize(kLane) / 2);
  }
  if (!comp.isInjective())
    return std::nullopt;

  // Fit the warp bases either tiling on the RHS or in row=16
  StringAttr row16;
  // If we need to fit something (the instruction does not cover it
  // and the layout has 32 rows) we first try to fit a warp, and if we
  // can't we fit a register
  if (!instr32Rows && !layout16Rows) {
    if (numWarps > 4) {
      row16 = kWarp;
    } else {
      row16 = kReg;
    }
  }

  // We reserve enough columns to fit in the warps
  int warpsToTile = numWarps / ((row16 == kWarp) ? 8 : 4);
  // Cap warps to tile above by nColsMissing. The rest go to broadcasting
  int warpBroadcast = warpsToTile / std::min(nColsMissing, warpsToTile);
  warpsToTile /= warpBroadcast;
  nColsMissing /= warpsToTile;

  if (nColsMissing > 1) {
    if (instr32Rows && layout16Rows) {
      // If the lane 16 would load repeated data, instead we make it load half
      // of the data via the 16x32bx2 instruction
      tile = divideLeft(tile, LinearLayout::identity1D(2, kLane, rowColDims[0]))
                 .value();
      tile *= LinearLayout::identity1D(nColsMissing / 2, kReg, rowColDims[1]) *
              LinearLayout::identity1D(2, kLane, rowColDims[1]);

    } else {
      tile *= LinearLayout::identity1D(nColsMissing, kReg, rowColDims[1]);
    }
  }

  // add the warp bases. The M=64 + 2CTA case has already been handled
  auto bases = tile.getBases();
  auto &warpBases = bases[kWarp];
  warpBases.push_back({32, 0});
  warpBases.push_back({64, 0});

  if (row16) {
    bases[row16].push_back({16, 0});
  }
  tile = LinearLayout(std::move(bases),
                      {{rowColDims[0], 128},
                       {rowColDims[1], tile.getOutDimSize(rowColDims[1])}},
                      false);
  tile *= LinearLayout::identity1D(warpsToTile, kWarp, rowColDims[1]);
  tile *= LinearLayout::zeros1D(warpBroadcast, kWarp, rowColDims[1]);
  // Add CTAs as a trivial map
  auto nCTAs = ll.getInDimSize(kBlock);
  tile *= LinearLayout::identity1D(nCTAs, kBlock, kBlock);
  assert(tile.getOutDimSize(rowColDims[1]) == ll.getInDimSize(rowColDims[1]));

  auto ret = tile.compose(ll);
  return ret;
}

std::optional<LinearLayout>
getDistributedLayoutForTmemLdSt(gpu::MemDescType memType, TMemAccessAtom atom,
                                unsigned numWarps) {
  assert(memType.getMemorySpace() ==
         TensorMemorySpaceAttr::get(memType.getContext()));
  assert(numWarps >= 4 && llvm::isPowerOf2_32(numWarps) &&
         "numWarps must be a power of 2 and >= 4");
  assert(atom != TMemAccessAtom::I16x32bx2 &&
         "This layout is inferred sometimes for the 32x32b atom");
  auto ll = toLinearLayout(memType);
  auto bitwidth = memType.getElementTypeBitWidth();
  return getDistributedLayoutForTmemLdSt(ll, atom, numWarps, bitwidth);
}

DistributedEncodingTrait getDefaultLayoutForTmemLdSt(gpu::MemDescType memType,
                                                     unsigned numWarps) {
  auto *ctx = memType.getContext();
  auto layout = getDistributedLayoutForTmemLdSt(
      memType, TMemAccessAtom::I32x32b, numWarps);
  assert(layout);
  return LinearEncodingAttr::get(ctx, std::move(*layout));
}

std::optional<DistributedEncodingTrait>
getTmemLoadLayoutSplitLongM(RankedTensorType tensorType, MemDescType memType,
                            int numWarps) {
  if (numWarps != 8)
    return std::nullopt;

  std::optional<LinearLayout> layout = getDistributedLayoutForTmemLdSt(
      memType, TMemAccessAtom::I32x32b, numWarps);
  if (!layout)
    return std::nullopt;
  auto ret = std::move(*layout);

  // Optimisation for reductions:
  // We can map lane=16 to any dimension, and it will be lowered to 32x16bx2.
  // As such, if we have 8 warps and the basis warp=4 is mapped to a different
  // dimension than warp=1, warp=2, and lane=16 is mapped to the same dimension
  // as the first two warp bases, we can swap warp=4 and lane=16.
  // Generally, we don't want warp=4 to have data on a different dimension to
  // dim=1 and dim=2
  auto *ctx = tensorType.getContext();
  auto kLane = StringAttr::get(ctx, "lane");
  auto kWarp = StringAttr::get(ctx, "warp");
  auto dims = to_vector(ret.getOutDimNames());

  // In most cases this is going to be dim=0, but the optimization
  // also applies for scales where we may be able to have the layout
  // replicated across warps
  for (int dim : {0, 1}) {
    auto w1dim = ret.getBasis(kWarp, 0, dims[dim]) == 0;
    auto w2dim = ret.getBasis(kWarp, 1, dims[dim]) == 0;
    auto w4dim = ret.getBasis(kWarp, 2, dims[dim]) == 0;
    auto l16dim = ret.getBasis(kLane, 4, dims[dim]) == 0;
    if (l16dim != w4dim && w1dim == w2dim && w1dim == l16dim) {
      auto bases = ret.getBases();
      std::swap(bases[kWarp][2], bases[kLane][4]);
      return LinearEncodingAttr::get(
          tensorType.getContext(),
          LinearLayout(std::move(bases), ret.getOutDims(), ret.isSurjective()));
    }
  }
  return std::nullopt;
}

SmallVector<DistributedEncodingTrait>
getTmemCompatibleLayouts(Operation *op, RankedTensorType tensorType,
                         MemDescType memType) {
  int numWarps = lookupNumWarps(op);
  assert(numWarps % 4 == 0);
  SmallVector<DistributedEncodingTrait> layouts;
  for (auto atom : {TMemAccessAtom::I32x32b, TMemAccessAtom::I16x256b,
                    TMemAccessAtom::I16x128b, TMemAccessAtom::I16x64b}) {
    auto ll = getDistributedLayoutForTmemLdSt(memType, atom, numWarps);
    if (ll) {
      layouts.push_back(LinearEncodingAttr::get(tensorType.getContext(),
                                                std::move(ll.value())));
    }
  }
  // Small hack until we generalise isDistributedLayoutTMemCompatible
  auto ll = getTmemLoadLayoutSplitLongM(tensorType, memType, numWarps);
  if (ll) {
    layouts.push_back(ll.value());
  }
  return layouts;
}

// Verify if the distributed layout can be mapped onto tensor memory.
bool isDistributedLayoutTMemCompatible(Operation *op,
                                       RankedTensorType tensorType,
                                       gpu::MemDescType memType) {
  auto maxnreg = getContextualMaxNReg(op);
  return succeeded(computeTMemLdStEncodingInfo(tensorType, memType, maxnreg));
}

LogicalResult TensorMemoryEncodingAttr::verify(
    function_ref<InFlightDiagnostic()> emitError, unsigned blockM,
    unsigned blockN, unsigned colStride, gpu::CGAEncodingAttr cgaLayout,
    bool twoCTAs, bool fp4Padded) {
  if (cgaLayout.getRank() != 2) {
    return emitError() << "CGALayout must have rank 2";
  }
  if (twoCTAs) {
    auto kBlock = StringAttr::get(cgaLayout.getContext(), "block");
    auto cgaLL = cgaLayout.getLinearLayout();
    if (cgaLL.getInDimSizeLog2(kBlock) == 0 ||
        cgaLL.getBasis(kBlock, 0) != ArrayRef{1, 0}) {
      return emitError()
             << "twoCTAs layout requires the first CGALayout block basis to "
                "be [1, 0]";
    }
  }
  if (blockM != 64 && blockM != 128) {
    return emitError() << "blockM must be 64 or 128 but got " << blockM;
  }
  if (!llvm::isPowerOf2_32(blockN)) {
    return emitError() << "blockN must be a power of 2 but got " << blockN;
  }
  if (blockN > kMaxTMemBlockN)
    return emitError() << "blockN must be less than or equal to "
                       << kMaxTMemBlockN << " but got " << blockN;
  // The two 64-row halves each span blockN / 2 columns.
  if (twoCTAs && blockM == 64 && blockN == 1)
    return emitError()
           << "two-CTA tensor memory with blockM=64 requires blockN >= 2";
  if (!(colStride == 1 || colStride == 2 || colStride == 4)) {
    return emitError() << "colStride must be 1, 2, or 4 but got "
                       << "but got " << colStride;
  }
  if (fp4Padded && colStride != 1) {
    return emitError() << "fp4Padded tensor memory layout requires colStride "
                          "1 but got "
                       << colStride;
  }
  return success();
}

LogicalResult TensorMemoryScalesEncodingAttr::verify(
    function_ref<InFlightDiagnostic()> emitError,
    gpu::CGAEncodingAttr cgaLayout, TensorMemoryScalesBlockRepOrder) {
  if (cgaLayout.getRank() != 2) {
    return emitError() << "CGALayout must have rank 2";
  }
  return success();
}

unsigned getMMAv5InstructionN(MemDescType type) {
  auto encoding = cast<TensorMemoryEncodingAttr>(type.getEncoding());
  unsigned n = encoding.getBlockN();
  if (type.getShape().back() < type.getAllocShape().back())
    n = std::min<unsigned>(n, getShapePerCTA(type).back());
  return n;
}

bool areTMemRowsAligned(MemDescType lhs, MemDescType acc) {
  auto row = StringAttr::get(lhs.getContext(), "row");
  auto a = toLinearLayout(lhs);
  auto d = toLinearLayout(acc);
  auto enc = lhs.getEncoding();
  auto aAlloc =
      toLinearLayout(dropPipeliningDim(lhs.getAllocShape(), enc), enc);
  // Row bases are (M, K) for A and (M, N) for D. Bits outside the
  // descriptor shape become zero.
  //
  // blockM  twoCTAs  row 16 (bit 4)            row 64 (bit 6)
  //     64    false  (64, 0) or (0, blockN)    (32, 0)
  //     64     true  (16, 0)                   (0, blockN / 2)
  //    128    false  (16, 0)                   (64, 0)
  //    128     true  (16, 0)                   (64, 0)
  //
  // 1. a16[1] == 0. As K advances, A must stay in the same 16-row
  //    half as the D tile it accumulates into.
  // 2. a16 == d16. A and D must switch halves together as M advances.
  //    This also forces d16[1] == 0, since the same A tile feeds each N tile.
  // 3. a64[0] == d64[0]. Row 64 must select the same M bit in A and D.
  //    With two CTAs and blockM=64, D can use row 64 to split N within
  //    one MMA.
  // 4. aAlloc64[1] == 0. With blockM=64, a one-CTA MMA reads one 16-row
  //    half per warp. A slice can select that half. A two-CTA MMA reads
  //    both 64-row halves and needs the same A values in each. A K slice
  //    can hide a nonzero row-64 basis without copying any data, so check
  //    the K component in the allocation layout.
  auto a16 = a.getBasis(row, 4);
  return a16[1] == 0 && a16 == d.getBasis(row, 4) &&
         a.getBasis(row, 6)[0] == d.getBasis(row, 6)[0] &&
         aAlloc.getBasis(row, 6)[1] == 0;
}

LogicalResult impl::verifyMMAv5Op(Operation *op) {
  auto itf = cast<MMAv5OpInterface>(op);
  auto aType = itf.getA().getType();
  auto bType = itf.getB().getType();
  auto dType = itf.getAccumulator().getType();
  auto barriers = itf.getCompletionBarriers();
  if (barriers.size() != itf.getCompletionBarrierPreds().size())
    return op->emitOpError("expected one predicate per completion barrier");
  if (!itf.isAsync() && !barriers.empty())
    return op->emitOpError("The op is synchronous but a barrier is present.");
  auto encoding = dyn_cast<TensorMemoryEncodingAttr>(dType.getEncoding());
  if (!encoding || aType.getRank() != 2 || bType.getRank() != 2 ||
      dType.getRank() != 2 ||
      !isa<NVMMASharedEncodingAttr, SharedLinearEncodingAttr,
           SwizzledSharedEncodingAttr>(bType.getEncoding()) ||
      cast<LayoutEncodingTrait>(aType.getEncoding()).getRank() != 2 ||
      cast<LayoutEncodingTrait>(bType.getEncoding()).getRank() != 2 ||
      (!bType.getElementType().isIntOrFloat() &&
       !isa<PackedFloat4E2M1Type>(bType.getElementType())))
    return op->emitOpError("expected rank-2 MMA operands, a shared-memory RHS, "
                           "and a tensor-memory accumulator");
  if (encoding.getFp4Padded())
    return op->emitOpError("accumulator layout must not be fp4_padded");
  if (failed(verifyLocalSharedSubview(op, aType, "A")) ||
      failed(verifyLocalSharedSubview(op, bType, "B")))
    return failure();

  if (aType.getElementType().isF32()) {
    auto aAttrs = isa<NVMMASharedEncodingAttr, SharedLinearEncodingAttr>(
                      aType.getEncoding())
                      ? getNvmmaSmemAttrs(aType)
                      : std::nullopt;
    auto bAttrs = getNvmmaSmemAttrs(bType);
    if ((aAttrs && aAttrs->transposed) || (bAttrs && !bAttrs->transposed))
      return op->emitOpError(
          "transposed float32 shared-memory operands require "
          "unsupported 32-byte swizzle atomicity");
  }

  if (isa<TensorMemoryEncodingAttr>(aType.getEncoding()) &&
      !areTMemRowsAligned(aType, dType))
    return op->emitOpError(
        "requires compatible TMEM row layouts for the LHS and accumulator");
  if (encoding.getTwoCTAs() != itf.getTwoCtas())
    return op->emitOpError("accumulator layout must match the MMA CTA group");

  auto *ctx = op->getContext();
  auto dims = standardOutDimNames(ctx, 2);
  unsigned ctaGroupSize = itf.getTwoCtas() ? 2 : 1;
  unsigned n = getMMAv5InstructionN(dType);
  if (n < 8 * ctaGroupSize || n > 256)
    return op->emitOpError("MMA instruction N must be between ")
           << 8 * ctaGroupSize << " and 256; got " << n;

  int64_t nPerCTA = getShapePerCTA(dType)[1];
  auto scaled = dyn_cast<TCGen5MMAScaledOp>(op);
  bool bIsFp4 = scaled && scaled.getBType() == ScaleDotElemType::E2M1;
  if (itf.getTwoCtas()) {
    // [Note: numRepN > 1 and two_ctas]
    // Consider, just as an example, num_ctas=16, and a huge tile of shape
    // MNK = 512x64x2048
    // This is an example of layout with numRepN=2 and two_ctas=true:
    // Layout RHS:
    // #ttg.memdesc<64x2048xf16,
    //   #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true,
    //                      elementBitWidth = 16,
    //                      CGALayout = [[0, 1], [0, 2], [0, 4], [0, 0]]}>>
    //
    // As a LinearLayout:
    // offset = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 1], [8, 2],
    //           [16, 4], [0, 8], [0, 16], [0, 32], [0, 64], [0, 128], [32, 0]]
    // block = [[0, 256], [0, 512], [0, 1024], [0, 0]]
    //
    // The issue is that the data from the CTA1 should be next to that of the
    // first part of the instruction. Now, the max instruction size is 128x256,
    // so the layout we should use is
    // offset = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 1], [8, 2],
    //           [16, 4], [0, 8], [0, 16], [0, 32], [0, 64], [0, 256], [32, 0]]
    // block = [[0, 128], [0, 512], [0, 1024], [0, 0]]
    // (note how we swapped the bases [0, 256] and [0, 128])
    // The issue with this layout is that it breaks the invariant that the
    // CGALayout splits the CGA tile into contiguous CTA tiles,
    // i.e. total_layout = cta_layout * cga_layout.
    // This is used all over the place, to the point that for all legacy layouts
    // we represent the CGALayout as the `cga_layout` we have to multiply on the
    // right.
    // We could allow with a bit of effort SharedLinearLayouts that did not
    // divide on the right by a CGALayout, but for now we throw a lovely error.
    if (nPerCTA > n)
      return op->emitOpError(
          "two-CTA MMA requires a single instruction along N");
    auto bLayout = toLinearLayout(bType);
    auto block = StringAttr::get(ctx, "block");
    if (bLayout.getInDimSize(block) < 2)
      return op->emitOpError("B layout must contain a CTA pair");
    unsigned bCtaOffset = bLayout.getBasis(block, 0, dims[1]);
    if (bIsFp4) {
      auto attrs = getNvmmaSmemAttrs(bType);
      if (!attrs)
        return op->emitOpError(
            "B shared-memory layout is not compatible with MMA");
      if (!attrs->transposed)
        bCtaOffset *= 2;
    }
    unsigned expectedN = n / 2 < nPerCTA ? n / 2 : 0;
    if (bCtaOffset != expectedN)
      return op->emitOpError("B CTA layout does not match MMA instruction N = ")
             << n;
  }

  if (nPerCTA < n) {
    auto bLayout = toLinearLayout(bType).pseudoinvert();
    for (auto [dim, size] : llvm::zip_equal(dims, bType.getShape()))
      bLayout = bLayout.resizeInDim(dim, size);
    auto attrsAndCore =
        getNvmmaSmemAttrs(bLayout, bType.getElementTypeBitWidth());
    if (!attrsAndCore)
      return op->emitOpError(
          "B shared-memory layout is not compatible with MMA");
    const auto &[attrs, coreLayout] = *attrsAndCore;
    unsigned requiredN = n / ctaGroupSize;
    if (bIsFp4 && !attrs.transposed)
      requiredN /= 2;
    if (requiredN > bType.getDimSize(1) &&
        bType.getDimSize(1) != bType.getAllocShape().back())
      return op->emitOpError(
          "cannot expand the N dimension of a shared-memory subview");
    if (bType.getShape() !=
            dropPipeliningDim(bType.getAllocShape(), bType.getEncoding()) &&
        !getReps(bLayout, coreLayout))
      return op->emitOpError(
          "overlapping MMA core matrices require a complete allocation");
    if (requiredN > std::max(bLayout.getInDimSize(dims[1]),
                             coreLayout.getInDimSize(dims[1])) &&
        (attrs.swizzlingByteWidth != 0 ||
         bLayout.getInDimSize(dims[1]) > coreLayout.getInDimSize(dims[1])))
      return op->emitOpError(
                 "B shared-memory layout does not support MMA instruction N = ")
             << n;
  }

  // Complete allocations already have the declared instruction layout.
  auto allocShape = dropPipeliningDim(dType.getAllocShape(), encoding);
  if (dType.getShape() == allocShape)
    return success();

  auto instrEncoding = TensorMemoryEncodingAttr::get(
      ctx, encoding.getBlockM(), n, encoding.getColStride(),
      encoding.getCGALayout(), encoding.getTwoCTAs());
  SmallVector<int64_t> instrShape = {encoding.getBlockM(), n};
  auto expected = ensureLayoutNotLargerThan(
      toLinearLayout(dType.getShape(), instrEncoding), dims, instrShape);
  auto actual = ensureLayoutNotLargerThan(toLinearLayout(allocShape, encoding),
                                          dims, instrShape);
  auto col = StringAttr::get(ctx, "col");
  if (expected.getInDimSize(col) > actual.getInDimSize(col) ||
      expected.resizeInDim(col, actual.getInDimSize(col)) != actual)
    return op->emitOpError(
               "accumulator layout does not match MMA instruction N = ")
           << n;
  return success();
}

} // namespace nvidia_gpu
} // namespace triton
} // namespace mlir

//===----------------------------------------------------------------------===//
// Attribute methods
//===----------------------------------------------------------------------===//
#define GET_ATTRDEF_CLASSES
#include "triton/Dialect/TritonNvidiaGPU/IR/OpsEnums.cpp.inc"
#include "triton/Dialect/TritonNvidiaGPU/IR/TritonNvidiaGPUAttrDefs.cpp.inc"

//===----------------------------------------------------------------------===//
// Type methods
//===----------------------------------------------------------------------===//
#define GET_TYPEDEF_CLASSES
#include "triton/Dialect/TritonNvidiaGPU/IR/Types.cpp.inc"

//===----------------------------------------------------------------------===//
// TensorDescIm2ColType Printer/Parser
//===----------------------------------------------------------------------===//
// Format: !ttng.tensordesc_im2col<64x128xf16>
//         !ttng.tensordesc_im2col<64x128xf16, #shared>
Type TensorDescIm2ColType::parse(AsmParser &parser) {
  if (failed(parser.parseLess()))
    return Type();

  SmallVector<int64_t> shape;
  if (failed(parser.parseDimensionList(shape, /*allowDynamic=*/false)))
    return Type();

  Type elementType;
  if (failed(parser.parseType(elementType)))
    return Type();

  Attribute sharedLayout;
  if (succeeded(parser.parseOptionalComma())) {
    if (failed(parser.parseAttribute(sharedLayout)))
      return Type();
  }

  if (failed(parser.parseGreater()))
    return Type();

  Location loc = parser.getEncodedSourceLoc(parser.getCurrentLocation());
  return TensorDescIm2ColType::getChecked(loc, parser.getContext(), shape,
                                          elementType, sharedLayout);
}

void TensorDescIm2ColType::print(AsmPrinter &printer) const {
  printer << "<";
  for (auto dim : getShape())
    printer << dim << "x";
  printer << getElementType();
  if (getSharedLayout())
    printer << ", " << getSharedLayout();
  printer << ">";
}

//===----------------------------------------------------------------------===//
// TensorDescIm2ColType Verifier
//===----------------------------------------------------------------------===//
LogicalResult
TensorDescIm2ColType::verify(function_ref<InFlightDiagnostic()> emitError,
                             ArrayRef<int64_t> shape, Type elementType,
                             Attribute sharedLayout) {
  if (shape.size() != 2) {
    return emitError()
           << "TensorDescIm2ColType requires rank-2 shape, got rank "
           << shape.size();
  }
  return success();
}

namespace {
//===----------------------------------------------------------------------===//
// Cache Policy Interface
//===----------------------------------------------------------------------===//
class TritonNvidiaGPUCachePolicyInterface
    : public triton::DialectCachePolicyInterface {
public:
  using DialectCachePolicyInterface::DialectCachePolicyInterface;

  LogicalResult verifyCachePolicy(
      Attribute cachePolicy, triton::CachePolicyOperation operation,
      function_ref<InFlightDiagnostic()> emitError) const override {
    auto policy = dyn_cast<CachePolicyAttr>(cachePolicy);
    if (!policy)
      return emitError() << "unsupported NVIDIA cache policy attribute "
                         << cachePolicy;
    return triton::verifyCacheModifier(policy.getCacheModifier(), operation,
                                       emitError);
  }
};

//===----------------------------------------------------------------------===//
// Verify Tensor/MemDesc Layout Interface
//===----------------------------------------------------------------------===//
class TritonNvidiaGPUVerifyTensorLayoutInterface
    : public triton::DialectVerifyTensorLayoutInterface {
public:
  using DialectVerifyTensorLayoutInterface::DialectVerifyTensorLayoutInterface;

  LogicalResult verifyTensorLayout(
      Attribute layout, RankedTensorType rankedTy, Operation *op,
      function_ref<InFlightDiagnostic()> makeErr) const override {
    Dialect *dialect =
        op->getContext()->getOrLoadDialect<triton::gpu::TritonGPUDialect>();
    auto *verifyLayoutInterface =
        dyn_cast<triton::DialectVerifyTensorLayoutInterface>(dialect);
    if (!verifyLayoutInterface)
      return makeErr() << "Could not access TritonGPU layout verifier.";
    return verifyLayoutInterface->verifyTensorLayout(layout, rankedTy, op,
                                                     makeErr);
  }

  LogicalResult verifyMemDescLayout(
      Attribute layout, Type type, Operation *op,
      function_ref<InFlightDiagnostic()> makeErr) const override {
    Dialect *dialect =
        op->getContext()->getOrLoadDialect<triton::gpu::TritonGPUDialect>();
    auto *verifyLayoutInterface =
        dyn_cast<triton::DialectVerifyTensorLayoutInterface>(dialect);
    if (!verifyLayoutInterface)
      return makeErr() << "Could not access TritonGPU layout verifier.";
    return verifyLayoutInterface->verifyMemDescLayout(layout, type, op,
                                                      makeErr);
  }
};

//===----------------------------------------------------------------------===//
// ASM Interface (i.e.: alias)
//===----------------------------------------------------------------------===//
class TritonGPUOpAsmInterface : public OpAsmDialectInterface {
public:
  using OpAsmDialectInterface::OpAsmDialectInterface;

  AliasResult getAlias(Attribute attr, raw_ostream &os) const override {
    if (auto sharedAttr = mlir::dyn_cast<TensorMemoryEncodingAttr>(attr)) {
      os << "tmem";
      return AliasResult::FinalAlias;
    }
    if (mlir::isa<TensorMemoryScalesEncodingAttr>(attr)) {
      os << "tmem_scales";
      return AliasResult::FinalAlias;
    }
    return OpAsmDialectInterface::getAlias(attr, os);
  }
};

struct DivFByConstant : public OpRewritePattern<arith::DivFOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::DivFOp op,
                                PatternRewriter &rewriter) const override {
    if (!isa<Float32Type, RankedTensorType>(op.getType()) ||
        !getElementTypeOrSelf(op.getType()).isF32())
      return failure();

    auto targetInfo =
        triton::TargetInfoBase::fromModuleOp(op->getParentOfType<ModuleOp>());
    if (!targetInfo || !targetInfo->isCuda())
      return failure();

    // This range keeps both the denominator and its reciprocal normal.
    auto inRange = [](APFloat value) {
      value.clearSign();
      return value >= APFloat(0x1p-126f) && value <= APFloat(0x1p126f);
    };
    APFloat denominator(0.0f);
    DenseFPElementsAttr denominators;
    Value divisor = op.getRhs();
    if (matchPattern(op.getRhs(), m_ConstantFloat(&denominator))) {
      if (!inRange(denominator))
        return failure();
      if (isa<RankedTensorType>(op.getType()))
        divisor = arith::ConstantOp::create(
            rewriter, op.getLoc(),
            rewriter.getFloatAttr(rewriter.getF32Type(), denominator));
    } else if (!matchPattern(op.getRhs(), m_Constant(&denominators)) ||
               !llvm::all_of(denominators.getValues<APFloat>(), inRange)) {
      return failure();
    }

    auto one = arith::ConstantOp::create(
        rewriter, op.getLoc(), rewriter.getOneAttr(divisor.getType()));
    Value reciprocal = triton::ApproxDivFOp::create(
        rewriter, op.getLoc(), divisor.getType(), one, divisor);
    if (reciprocal.getType() != op.getType())
      reciprocal = triton::SplatOp::create(rewriter, op.getLoc(), op.getType(),
                                           reciprocal);
    rewriter.replaceOpWithNewOp<arith::MulFOp>(op, op.getLhs(), reciprocal);
    return success();
  }
};

} // namespace

//===----------------------------------------------------------------------===//

void TritonNvidiaGPUDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "triton/Dialect/TritonNvidiaGPU/IR/TritonNvidiaGPUAttrDefs.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "triton/Dialect/TritonNvidiaGPU/IR/Ops.cpp.inc"
      >();
  addTypes<
#define GET_TYPEDEF_LIST
#include "triton/Dialect/TritonNvidiaGPU/IR/Types.cpp.inc"
      >();
  addInterfaces<TritonNvidiaGPUCachePolicyInterface>();
  addInterfaces<TritonNvidiaGPUTensorMemoryInterface>();
  addInterfaces<TritonNvidiaGPUVerifyTensorLayoutInterface>();
  addInterfaces<TritonGPUOpAsmInterface>();
  addInterfaces<TritonInlinerInterface>();
}

void TritonNvidiaGPUDialect::getCanonicalizationPatterns(
    RewritePatternSet &patterns) const {
  patterns.add<DivFByConstant>(getContext());
}

// verify TritonNvidiaGPU ops
LogicalResult
TritonNvidiaGPUDialect::verifyOperationAttribute(Operation *op,
                                                 NamedAttribute attr) {
  // TODO: fill this.
  return success();
}
