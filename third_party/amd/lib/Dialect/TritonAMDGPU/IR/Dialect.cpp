/*
 * Copyright (c) 2024, Advanced Micro Devices, Inc. All rights reserved.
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
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "third_party/amd/backend/include/TDMCommon.h"
#include "third_party/amd/include/Utils/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Interfaces.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/FormatVariadic.h"
#include <limits>
#include <numeric>
#include <optional>

// clang-format off
#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "Dialect/TritonAMDGPU/IR/Dialect.cpp.inc"
// clang-format on

#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/TargetFeatures.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/Utility/CommonUtils.h"

using namespace mlir;
using namespace mlir::triton::amdgpu;
using mlir::triton::gpu::PartitionedSharedEncodingAttr;

namespace {
// Lets the AMD-specific cache policy attributes sit in the `cachePolicy` slot
// of memory ops.
class TritonAMDGPUCachePolicyInterface
    : public triton::DialectCachePolicyInterface {
public:
  using DialectCachePolicyInterface::DialectCachePolicyInterface;

  LogicalResult verifyCachePolicy(
      Attribute cachePolicy, triton::CachePolicyOperation operation,
      function_ref<InFlightDiagnostic()> emitError) const override {
    if (isa<CachePolicyGfx9Attr>(cachePolicy))
      return success();
    if (auto gfx12Policy = dyn_cast<CachePolicyGfx12Attr>(cachePolicy)) {
      // TH 3 means last use for loads but write-back for stores.
      if (gfx12Policy.getTemporal() == TemporalHintGfx12::LastUse &&
          operation != triton::CachePolicyOperation::Load)
        return emitError() << "the last_use temporal hint is only valid for "
                              "loads";
      return success();
    }
    return emitError() << "unsupported AMDGPU cache policy attribute "
                       << cachePolicy;
  }
};
} // namespace

void mlir::triton::amdgpu::TritonAMDGPUDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "Dialect/TritonAMDGPU/IR/TritonAMDGPUAttrDefs.cpp.inc"
      >();

  addTypes<
#define GET_TYPEDEF_LIST
#include "Dialect/TritonAMDGPU/IR/TritonAMDGPUTypes.cpp.inc"
      >();

  addOperations<
#define GET_OP_LIST
#include "Dialect/TritonAMDGPU/IR/Ops.cpp.inc"
      >();

  addInterfaces<TritonInlinerInterface>();
  addInterfaces<TritonAMDGPUCachePolicyInterface>();
}

#include "Dialect/TritonAMDGPU/IR/TritonAMDGPUEnums.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "Dialect/TritonAMDGPU/IR/TritonAMDGPUAttrDefs.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "Dialect/TritonAMDGPU/IR/TritonAMDGPUTypes.cpp.inc"

namespace mlir::triton::amdgpu {
int64_t getBufferOpElemBytes(Type elemTy) {
  return std::max(8, getIntOrFloatOrPtrBitWidth(elemTy)) / 8;
}

Type getBufferElementType(Type base) {
  if (auto desc = dyn_cast<BufferDescType>(base))
    return desc.getElementType();
  return triton::getPointeeType(base);
}

bool elementTypeMatchesBufferBase(Type value, Type base) {
  if (auto desc = dyn_cast<BufferDescType>(base))
    return getElementTypeOrSelf(value) == desc.getElementType();
  return triton::elementTypeMatchesPointee(value, base);
}
} // namespace mlir::triton::amdgpu

#define GET_OP_CLASSES
#include "Dialect/TritonAMDGPU/IR/Ops.cpp.inc"
#include "Dialect/TritonAMDGPU/IR/TritonAMDGPUOpInterfaces.cpp.inc"

namespace mlir::triton::amdgpu {

namespace {

std::string getStringFromCoords(mlir::triton::AMD::ElemLocationKey coords) {
  std::string result;
  llvm::raw_string_ostream os(result);
  os << "[";
  llvm::interleaveComma(coords, os,
                        [&](const auto &coord) { os << coord.second; });
  os << "]";
  return os.str();
}

LogicalResult verifyTDMTileSize(Operation *op, ArrayRef<int64_t> tileShape) {
  constexpr int64_t maxSize = std::numeric_limits<uint16_t>::max();
  for (auto [axis, size] : llvm::enumerate(tileShape)) {
    if (size > maxSize)
      return op->emitOpError("TDM tile dimension ")
             << axis << " (" << size << ") exceeds maximum size of " << maxSize;
  }
  return success();
}

LogicalResult verifyTDMDescriptor(Operation *op,
                                  triton::TensorDescType descTy) {
  auto shape = descTy.getShape();
  if (shape.empty() || shape.size() > 5)
    return op->emitOpError("TDM supports 1D to 5D descriptors");
  if (llvm::any_of(shape, [](int64_t dim) { return dim <= 0; }))
    return op->emitOpError("TDM block dimensions must be positive");
  if (auto layout = descTy.getSharedLayout()) {
    auto shared = dyn_cast<gpu::SharedEncodingTrait>(layout);
    if (!shared || cast<gpu::LayoutEncodingTrait>(layout).getRank() !=
                       descTy.getShape().size())
      return op->emitOpError("TDM descriptor shared layout rank must match "
                             "the descriptor rank");
  }
  unsigned bitWidth = getIntOrFloatOrPtrBitWidth(descTy.getElementType());
  // The data-size field has two bits and encodes log2(bytes per element).
  if (bitWidth != 8 && bitWidth != 16 && bitWidth != 32 && bitWidth != 64)
    return op->emitOpError("TDM requires 8-, 16-, 32-, or 64-bit elements");
  return success();
}

// Compare logical views, not allocation sizes: a subview cannot use the
// storage outside its bounds even when the underlying allocation is larger.
// Loads may fill a smaller contiguous block, checked separately by
// verifyTDMBlockFitsSharedMemory.
LogicalResult verifyTDMBuffer(Operation *op, triton::TensorDescType descTy,
                              gpu::MemDescType smemTy,
                              std::optional<int64_t> numRows = std::nullopt) {
  if (!isa<gpu::SharedMemorySpaceAttr>(smemTy.getMemorySpace()))
    return op->emitOpError("TDM buffer must be in shared memory");
  if (descTy.getSignlessBlockType().getElementType() != smemTy.getElementType())
    return op->emitOpError(
        "TDM descriptor and buffer element types must match");

  if (cast<gpu::LayoutEncodingTrait>(smemTy.getEncoding()).getRank() !=
      smemTy.getRank())
    return op->emitOpError(
        "TDM buffer must not have an unsliced pipeline dimension; "
        "select an individual pipeline buffer before the transfer");

  auto shape = descTy.getShape();
  if (numRows) {
    // Gather/scatter transfer one shared row per index. Use a subview when
    // transferring only part of a larger allocation.
    if (smemTy.getRank() != 2 || smemTy.getShape()[0] != *numRows ||
        smemTy.getShape()[1] != shape[1])
      return op->emitOpError(
          "TDM gather/scatter buffer shape must match the index count "
          "and descriptor column count");
  } else {
    // Rank reduction may only remove leading unit dimensions. Loads check
    // block bounds and contiguity separately instead of requiring equality.
    while (shape.size() > smemTy.getRank() && shape.front() == 1)
      shape = shape.drop_front();
    bool isLoad =
        isa<AsyncTDMCopyGlobalToLocalOp, AsyncTDMFusedCopyGlobalToLocalOp>(op);
    if (shape.size() != smemTy.getRank() ||
        (!isLoad && shape != smemTy.getShape()))
      return op->emitOpError("TDM buffer shape must match the descriptor block "
                             "shape, up to leading unit dimensions");
  }
  return success();
}

// Require the standard row-major mapping from offsets to coordinates.
bool isCanonicalRowMajor(gpu::PaddedSharedEncodingAttr layout) {
  auto ll = layout.getLinearComponent();
  auto dims = llvm::to_vector(ll.getOutDimNames());
  auto shape = llvm::to_vector_of<int64_t>(ll.getOutDimSizes());
  auto perCTA = gpu::getShapePerCTA(layout, shape);
  auto order =
      llvm::to_vector(llvm::reverse(llvm::seq<unsigned>(shape.size())));
  auto offset = StringAttr::get(layout.getContext(), "offset");
  return ll.sublayout({offset}, dims)
      .equalIgnoringOutDimSizes(
          triton::identityStandardND(
              offset, llvm::to_vector_of<unsigned>(perCTA), order)
              .transposeOuts(dims));
}

// Whether `enc` over `shape` is row-major per CTA. The TDM lowerings write each
// warp's tile row-major from a layout-derived start (see getTDMWriteLayout), so
// this is conservative for layouts that only permute whole warp tiles. `order`
// lists the fastest dimension first; dimensions of size 1 per CTA are ignored.
bool isTDMRowMajorLayout(Attribute enc, ArrayRef<int64_t> shape) {
  if (auto padded = dyn_cast<gpu::PaddedSharedEncodingAttr>(enc))
    return isCanonicalRowMajor(padded);
  auto order = gpu::getOrder(cast<gpu::SharedEncodingTrait>(enc), shape);
  auto shapePerCTA = gpu::getShapePerCTA(enc, shape);
  llvm::erase_if(order, [&](unsigned dim) { return shapePerCTA[dim] == 1; });
  return llvm::is_sorted(order, std::greater<unsigned>{});
}

// Verify the descriptor and allocation carry a consistent TDM shared layout
LogicalResult verifyTDMLayoutConsistency(Operation *op,
                                         triton::TensorDescType descTy,
                                         gpu::MemDescType smemTy) {
  Attribute descLayout = descTy.getSharedLayout();
  if (!descLayout)
    return success();
  Attribute allocLayout = smemTy.getEncoding();

  bool compatible = descLayout == allocLayout;
  // Rank-reducing descriptor accesses drop leading unit dimensions from the
  // allocation, so the two swizzled encodings have different ranks even though
  // they describe the same LDS layout. Compare their layouts of the block, with
  // the dropped dimensions removed from the descriptor's. The block may cover
  // only part of the allocation, which verifyTDMBlockFitsSharedMemory and
  // verifyTDMSharedMemorySubview check against the allocation's layout.
  ArrayRef<int64_t> blockShape = descTy.getShape();
  int descRank = blockShape.size();
  int allocRank = smemTy.getRank();
  int numDropped = descRank - allocRank;
  auto allocSwizzled =
      llvm::dyn_cast<gpu::SwizzledSharedEncodingAttr>(allocLayout);
  if (numDropped > 0 &&
      llvm::isa<gpu::SwizzledSharedEncodingAttr>(descLayout) && allocSwizzled &&
      allocSwizzled.getRank() == smemTy.getRank() &&
      llvm::all_of(blockShape.take_front(numDropped),
                   [](int64_t dim) { return dim == 1; })) {
    LinearLayout descLL = gpu::toLinearLayout(blockShape, descLayout);
    for (int i = 0; i < numDropped; ++i)
      descLL = triton::removeStandardDim(descLL, 0);
    compatible = descLL == gpu::toLinearLayout(
                               blockShape.drop_front(numDropped), allocLayout);
  }
  // Padded layouts must match in both padding and coordinate mapping, after
  // projecting away only leading unit dimensions.
  auto descPad = llvm::dyn_cast<gpu::PaddedSharedEncodingAttr>(descLayout);
  auto allocPad = llvm::dyn_cast<gpu::PaddedSharedEncodingAttr>(allocLayout);
  if (!compatible && descPad && allocPad && numDropped >= 0 &&
      llvm::all_of(blockShape.take_front(numDropped),
                   [](int64_t dim) { return dim == 1; }) &&
      descPad.getIntervals() == allocPad.getIntervals() &&
      descPad.getPaddings() == allocPad.getPaddings()) {
    auto descLL = descPad.getLinearComponent();
    for (int i = 0; i < numDropped; ++i)
      descLL = triton::removeStandardDim(descLL, 0);
    compatible = descLL == allocPad.getLinearComponent();
    if (!compatible &&
        isa<AsyncTDMGatherOp, AsyncTDMScatterOp, AsyncTDMCopyGlobalToLocalOp,
            AsyncTDMFusedCopyGlobalToLocalOp, AsyncTDMCopyLocalToGlobalOp>(
            op)) {
      // Gather/scatter use one buffer row per index, independently of the
      // descriptor's row count. Loads may fill a contiguous prefix of rows;
      // stores may read full-row subviews of a larger allocation.
      // These are allowed for canonical row-major mappings with matching
      // padding and CTA distribution. Only loads may differ in column count;
      // bounds and contiguity are checked separately.
      auto descShape = llvm::to_vector_of<int64_t>(descLL.getOutDimSizes());
      auto allocShape = llvm::to_vector_of<int64_t>(
          allocPad.getLinearComponent().getOutDimSizes());
      bool sameColumns =
          ArrayRef(descShape).drop_front() == ArrayRef(allocShape).drop_front();
      bool isLoad =
          isa<AsyncTDMCopyGlobalToLocalOp, AsyncTDMFusedCopyGlobalToLocalOp>(
              op);
      bool sameCTA = descPad.getCGALayout() == allocPad.getCGALayout();
      if (isLoad && numDropped > 0) {
        auto allocLL = allocPad.getLinearComponent();
        auto kBlock = StringAttr::get(op->getContext(), "block");
        sameCTA =
            descLL.sublayout({kBlock}, llvm::to_vector(descLL.getOutDimNames()))
                .equalIgnoringOutDimSizes(allocLL.sublayout(
                    {kBlock}, llvm::to_vector(allocLL.getOutDimNames())));
      }
      compatible = (sameColumns || isLoad) && isCanonicalRowMajor(descPad) &&
                   isCanonicalRowMajor(allocPad) && sameCTA;
    }
  }

  if (!compatible)
    return op->emitOpError("shared layout of the tensor descriptor (")
           << descLayout
           << ") is inconsistent with the shared memory allocation layout ("
           << allocLayout
           << "); TDM accesses shared memory through the descriptor's layout, "
              "so the allocation must describe the same physical layout, up to "
              "leading unit dimensions dropped by a rank-reducing access";
  return success();
}

// The order in which TDM writes each CTA's part of a block of `shape`:
// row-major, whatever the order of the shared layout `enc`.
LinearLayout getTDMWriteLayout(Attribute enc, ArrayRef<int64_t> shape) {
  auto shapePerCTA =
      llvm::to_vector_of<unsigned>(gpu::getShapePerCTA(enc, shape));
  SmallVector<unsigned> rowMajor(shape.size());
  std::iota(rowMajor.rbegin(), rowMajor.rend(), 0);
  return gpu::combineCtaCgaWithShape(
      identityStandardND(StringAttr::get(enc.getContext(), "offset"),
                         shapePerCTA, rowMajor),
      gpu::getCGALayout(enc), shape);
}

// TDM transfers each CTA's region as consecutive row-major elements before
// layout padding, starting at the region's origin in the allocation.
LogicalResult verifyTDMContiguousRegion(
    function_ref<InFlightDiagnostic()> emitError, StringRef region,
    Attribute enc, ArrayRef<int64_t> shape, ArrayRef<int64_t> allocShape) {
  auto fail = [&](auto &&...msg) -> LogicalResult {
    if (emitError)
      (emitError() << ... << msg);
    return failure();
  };
  if (shape == allocShape)
    return success();
  bool padded = isa<gpu::PaddedSharedEncodingAttr>(enc);
  if (!padded && !isa<gpu::SwizzledSharedEncodingAttr>(enc))
    return fail("TDM only supports a ", region,
                " of a swizzled or padded shared layout");
  MLIRContext *ctx = enc.getContext();
  auto kOffset = StringAttr::get(ctx, "offset");
  auto kBlock = StringAttr::get(ctx, "block");
  LinearLayout allocLayout =
      gpu::toLinearLayoutIgnoringPadding(allocShape, enc);
  // Map each (offset, block) that TDM writes for the region to its location in
  // the allocation, before padding. TDM addresses each CTA's part of the region
  // from that CTA's base, so only offsets within a CTA can differ.
  LinearLayout viewToAlloc =
      getTDMWriteLayout(enc, shape).invertAndCompose(allocLayout);
  if (!viewToAlloc.isIdentityOnOutDim(kBlock) ||
      !viewToAlloc.sublayoutIsZero({kBlock}, {kOffset}))
    return fail("the ", region, " is sliced across CTAs");
  for (int i = 0; i < viewToAlloc.getInDimSizeLog2(kOffset); ++i)
    if (viewToAlloc.getBasis(kOffset, i, kOffset) != (int64_t(1) << i))
      return fail("TDM requires the ", region,
                  " to be contiguous in the allocation");
  return success();
}

LogicalResult verifyTDMSharedMemorySubview(Operation *op,
                                           gpu::MemDescType smemTy) {
  auto emitSubviewError = [&]() {
    return op->emitOpError("TDM cannot access the shared memory subview ")
           << smemTy << ": ";
  };
  Attribute enc = smemTy.getEncoding();
  return verifyTDMContiguousRegion(
      emitSubviewError, "subview", enc,
      gpu::dropPipeliningDim(smemTy.getShape(), enc),
      gpu::dropPipeliningDim(smemTy.getAllocShape(), enc));
}

// TDM loads the descriptor block into the start of the shared memory.
// Rank-reducing loads drop leading unit dimensions of the block from the shared
// memory shape. Loads may fill only the start of the shared memory with a
// smaller block, which must then be a contiguous region of the allocation like
// a subview.
LogicalResult verifyTDMBlockFitsSharedMemory(Operation *op,
                                             triton::TensorDescType descTy,
                                             gpu::MemDescType smemTy) {
  ArrayRef<int64_t> blockShape = descTy.getShape();
  ArrayRef<int64_t> smemShape = smemTy.getShape();
  auto emitMismatchError = [&]() {
    return op->emitOpError("shared memory shape (")
           << smemShape << ") must match the TDM block shape (" << blockShape
           << "), up to leading unit dimensions dropped from the block";
  };
  if (smemShape.size() > blockShape.size() ||
      !llvm::all_of(blockShape.drop_back(smemShape.size()),
                    [](int64_t dim) { return dim == 1; }))
    return emitMismatchError();
  ArrayRef<int64_t> blockDims = blockShape.take_back(smemShape.size());
  if (blockDims == smemShape)
    return success();
  for (auto [blockDim, smemDim] : llvm::zip_equal(blockDims, smemShape))
    if (blockDim > smemDim)
      return op->emitOpError("TDM block shape (")
             << blockShape << ") exceeds the shared memory shape (" << smemShape
             << ")";
  Attribute enc = smemTy.getEncoding();
  auto emitBlockError = [&]() {
    return op->emitOpError("TDM cannot load the block (")
           << blockShape << ") into the start of the shared memory " << smemTy
           << ": ";
  };
  return verifyTDMContiguousRegion(
      emitBlockError, "partial block", enc,
      gpu::dropPipeliningDim(blockDims, enc),
      gpu::dropPipeliningDim(smemTy.getAllocShape(), enc));
}

// A subview that is exactly one logical piece of a partitioned buffer
// (numGroups 1; one piece along partitionDim, full extent elsewhere) behaves as
// a single-base buffer: the subview lowering rotates the bases so bases[0] is
// the selected piece, and the TDM load lowering maps the piece's coordinates to
// partition 0, i.e. bases[0]. Return the view's type with the inner partition
// layout so it is verified like a plain buffer; return a null type otherwise.
static gpu::MemDescType getSinglePieceView(gpu::MemDescType smemTy) {
  auto part =
      dyn_cast<gpu::PartitionedSharedEncodingAttr>(smemTy.getEncoding());
  if (!part || part.getNumGroups() != 1)
    return {};
  auto shape = smemTy.getShape();
  auto alloc = smemTy.getAllocShape();
  if (shape.size() != alloc.size()) // leading pipelining dim: not handled
    return {};
  unsigned dim = part.getPartitionDim();
  // Pieces repeat within each CTA (the subview lowering selects them from the
  // per-CTA shape). With partitionDim split across CTAs, a view sized like one
  // piece of the whole allocation is not one piece of any CTA: not handled.
  if (gpu::getShapePerCTA(part, alloc)[dim] != alloc[dim])
    return {};
  for (unsigned i = 0; i < shape.size(); ++i) {
    int64_t want =
        i == dim ? alloc[i] / (int64_t)part.getNumLogicalPieces() : alloc[i];
    if (shape[i] != want)
      return {};
  }
  return gpu::MemDescType::get(
      shape, smemTy.getElementType(), part.getPartitionLayout(),
      smemTy.getMemorySpace(), smemTy.getMutableMemory());
}

// Verify the TDM layout constraints common to all TDM ops
LogicalResult
verifyTDMCommonLayout(Operation *op, triton::TensorDescType descTy,
                      gpu::MemDescType smemTy,
                      std::optional<int64_t> numRows = std::nullopt) {
  if (failed(verifyTDMDescriptor(op, descTy)))
    return failure();
  Attribute originalEnc = smemTy.getEncoding();

  // Only the load lowerings handle one piece of a partitioned buffer.
  if (isa<AsyncTDMCopyGlobalToLocalOp, AsyncTDMFusedCopyGlobalToLocalOp>(op)) {
    if (auto single = getSinglePieceView(smemTy)) {
      // The load lowering applies the layout only at each warp's start and
      // writes the rest of the warp's tile row-major, so it cannot place
      // elements that the layout orders otherwise.
      if (!isTDMRowMajorLayout(single.getEncoding(), single.getShape()))
        return op->emitOpError(
            "TDM load into one piece of a partitioned buffer requires a "
            "row-major layout");
      smemTy = single;
    }
  }

  if (auto partitioned =
          dyn_cast<gpu::PartitionedSharedEncodingAttr>(smemTy.getEncoding())) {
    auto shapePerCTA = gpu::getShapePerCTA(smemTy);
    unsigned dim = partitioned.getPartitionDim();
    if (shapePerCTA[dim] % partitioned.getNumLogicalPieces() != 0)
      return op->emitOpError(
          "partitioned TDM shape per CTA must be divisible by "
          "numLogicalPieces along partitionDim");
  }

  auto swizzledEnc =
      llvm::dyn_cast<gpu::SwizzledSharedEncodingAttr>(smemTy.getEncoding());
  if (swizzledEnc && swizzledEnc.getMaxPhase() != 1)
    return op->emitOpError("TDM does not support swizzling");

  if (failed(verifyTDMLayoutConsistency(op, descTy, smemTy)))
    return failure();

  if (failed(verifyTDMSharedMemorySubview(op, smemTy)))
    return failure();

  // TDM transfers each tile in row-major order. When the transfer covers the
  // entire non-partitioned buffer, check that the shared layout is row-major.
  if (isa<gpu::SwizzledSharedEncodingAttr, gpu::PaddedSharedEncodingAttr>(
          originalEnc)) {
    Attribute enc = smemTy.getEncoding();
    auto shape = gpu::dropPipeliningDim(smemTy.getShape(), enc);
    auto allocShape = gpu::dropPipeliningDim(smemTy.getAllocShape(), enc);
    auto dropLeadingUnitDims = [](ArrayRef<int64_t> dims) {
      return dims.drop_while([](int64_t d) { return d == 1; });
    };
    auto blockShape = llvm::to_vector(descTy.getShape());
    // Gather/scatter transfer one row per index, not the descriptor's rows.
    if (numRows)
      blockShape[0] = *numRows;
    bool blockCoversBuffer =
        dropLeadingUnitDims(blockShape) == dropLeadingUnitDims(shape);
    if (shape == allocShape && blockCoversBuffer &&
        !isTDMRowMajorLayout(enc, shape))
      return op->emitOpError("TDM requires a row-major shared layout when the "
                             "block covers the whole buffer");
  }

  return success();
}

LogicalResult verifyTDMGatherScatterLayout(Operation *op,
                                           RankedTensorType indexTy,
                                           gpu::MemDescType smemTy,
                                           StringRef opName,
                                           StringRef sharedValueName) {
  auto shapePerCTA = triton::gpu::getShapePerCTA(smemTy);
  auto sharedOrder = triton::gpu::getOrder(
      cast<triton::gpu::SharedEncodingTrait>(smemTy.getEncoding()),
      shapePerCTA);
  if (sharedOrder[0] != sharedOrder.size() - 1)
    return op->emitOpError("TDM ")
           << opName << " only supports row-major shared order";

  if (!indexTy.getEncoding())
    return success();

  auto indexLL = triton::gpu::toLinearLayout(indexTy);
  auto kLane = StringAttr::get(op->getContext(), "lane");
  auto kBlock = StringAttr::get(op->getContext(), "block");
  auto freeVarMasks = indexLL.getFreeVariableMasks();
  unsigned laneFreeMask = freeVarMasks.lookup(kLane);
  unsigned numLanes = indexLL.getInDimSize(kLane);
  if (laneFreeMask != numLanes - 1)
    return op->emitOpError(
        "index layout distributes values across lanes, which is "
        "incompatible with the warp-level TDM instruction. Change layout "
        "to broadcast the same indices to all lanes in a warp.");

  auto sharedLL = triton::gpu::toLinearLayoutIgnoringPadding(smemTy);
  auto kDim0 = StringAttr::get(op->getContext(), "dim0");
  auto indexBlockIt = indexLL.getBases().find(kBlock);
  auto sharedBlockIt = sharedLL.getBases().find(kBlock);
  bool indexHasBlockBasis =
      indexBlockIt != indexLL.getBases().end() && !indexBlockIt->second.empty();
  bool sharedHasBlockBasis = sharedBlockIt != sharedLL.getBases().end() &&
                             !sharedBlockIt->second.empty();

  if (indexHasBlockBasis != sharedHasBlockBasis)
    return op->emitOpError("TDM ")
           << opName << " index and " << sharedValueName
           << " layout must both have a block basis or neither have a block "
              "basis";
  if (indexHasBlockBasis) {
    auto indexRowCGA = indexLL.sublayout({kBlock}, {kDim0});
    auto sharedRowCGA = sharedLL.sublayout({kBlock}, {kDim0});
    if (!indexRowCGA.equalIgnoringOutDimSizes(sharedRowCGA))
      return op->emitOpError("TDM ")
             << opName
             << " index and shared encoding must have the same block basis "
                "for the row dimension";
  }

  return success();
}

// A v_cvt_scalef32 group applies one scale to `groupSize` register-consecutive
// output values. Check that the first `groupSize` register in-dims of the scale
// layout are all broadcast (zero), i.e. the whole group maps to a single scale.
bool groupSharesSingleScale(const LinearLayout &scaleLL, StringAttr kRegister,
                            int64_t groupSize) {
  assert(llvm::isPowerOf2_64(groupSize));
  if (scaleLL.getInDimSizeLog2(kRegister) < llvm::Log2_64(groupSize))
    return false;
  auto outDims = llvm::to_vector(scaleLL.getOutDimNames());
  return scaleLL.resizeInDim(kRegister, /*newSize=*/groupSize)
      .sublayoutIsZero({kRegister}, outDims);
}

// A v_cvt_scalef32 group converts `groupSize` register-consecutive values with
// a single intrinsic. Check that those values are consecutive along one tensor
// axis, and that the thread holds whole groups.
LogicalResult verifyRegisterConsecutiveGroups(Operation *op,
                                              RankedTensorType type,
                                              int64_t groupSize) {
  assert(llvm::isPowerOf2_64(groupSize));
  if (!type.getEncoding())
    return success();
  if (gpu::getUniqueElemsPerThread(type) % groupSize != 0)
    return op->emitOpError() << "requires a multiple of " << groupSize
                             << " unique values per thread";

  auto notConsecutive = [&]() {
    return op->emitOpError()
           << "requires groups of " << groupSize
           << " register-consecutive values along one tensor axis";
  };

  LinearLayout layout = gpu::toLinearLayout(type);
  auto kRegister = StringAttr::get(op->getContext(), "register");
  if (layout.getInDimSizeLog2(kRegister) < llvm::Log2_64(groupSize))
    return notConsecutive();

  // The first register group must cover an aligned segment along one tensor
  // axis. Other input bits can move or permute the segment without splitting
  // it.
  auto outDims = llvm::to_vector(layout.getOutDimNames());
  LinearLayout group =
      layout.sublayout({kRegister}, outDims).resizeInDim(kRegister, groupSize);
  auto isIdentityAlong = [&](StringAttr dim) {
    LinearLayout identity = LinearLayout::identity1D(groupSize, kRegister, dim);
    return divideLeft(group, identity).has_value();
  };
  if (!llvm::any_of(outDims, isIdentityAlong))
    return notConsecutive();
  return success();
}

std::optional<TargetFeatures> getModuleTargetFeatures(Operation *op) {
  auto module = op->getParentOfType<ModuleOp>();
  if (!module)
    return std::nullopt;
  return TargetFeatures::tryFromModuleOp(module);
}

std::optional<TargetFeatures> getScaledUpcastTarget(Operation *op) {
  auto features = getModuleTargetFeatures(op);
  if (!features || !features->supportsHwScaledUpcast())
    return std::nullopt;
  return features;
}

LogicalResult verifyScaledUpcastScaleType(Operation *op,
                                          RankedTensorType scaleTy,
                                          const TargetFeatures &features) {
  if (!features.supportsCvtPkScalePk8() ||
      scaleTy.getElementType().isInteger(8) ||
      isa<Float8E8M0FNUType>(scaleTy.getElementType()))
    return success();
  return op->emitOpError()
         << "v_cvt_scale_pk8 requires a raw E8M0 scale in i8, but got "
         << scaleTy.getElementType();
}

// The v_cvt_scale_pk8 lowering upcasts 8 register-consecutive fp4 values with a
// single scale, check that 8 elements in the scale layout are all broadcasts.
bool pk8GroupSharesSingleScale(const LinearLayout &scaleLL,
                               StringAttr kRegister) {
  return groupSharesSingleScale(scaleLL, kRegister, /*groupSize=*/8);
}

// Validates the output/scale shape relationship and returns the number of
// output elements each scale covers along the scaled axis (>= 1), or nullopt if
// the shapes are incompatible. A block of 1 means the scales are expanded to
// the output shape; anything larger means compact scales.
std::optional<int64_t> scaledUpcastFp4ScaleBlock(ScaledUpcastFp4Op op) {
  auto outputShape = op.getOutput().getType().getShape();
  auto scaleShape = op.getScale().getType().getShape();
  int64_t axis = op.getAxis();
  if (axis < 0 || axis >= static_cast<int64_t>(outputShape.size()))
    return std::nullopt;
  if (outputShape.size() != scaleShape.size())
    return std::nullopt;
  int64_t outputAxis = outputShape[axis];
  int64_t scaleAxis = scaleShape[axis];
  if (scaleAxis <= 0 || outputAxis % scaleAxis != 0)
    return std::nullopt;

  return outputAxis / scaleAxis;
}

// Derives the scale layout for `op` given the encoding of its output.
FailureOr<LinearLayout>
inferScaleLayoutForOp(ScaledUpcastFp4Op op, Attribute outputEnc,
                      function_ref<InFlightDiagnostic()> emitError = nullptr) {
  if (!outputEnc || !isa<gpu::LayoutEncodingTrait>(outputEnc)) {
    if (emitError)
      emitError() << "output must carry a distributed layout encoding";
    return failure();
  }
  auto outputLL =
      gpu::toLinearLayout(op.getOutput().getType().getShape(),
                          cast<gpu::LayoutEncodingTrait>(outputEnc));
  return inferScaledUpcastFp4ScaleLayout(
      outputLL, op.getScale().getType().getShape(), op.getAxis(), emitError);
}

std::optional<Attribute>
inferScaledUpcastFp4ScaleEncoding(ScaledUpcastFp4Op op, Attribute outputEnc) {
  auto scaleBlock = scaledUpcastFp4ScaleBlock(op);
  if (!scaleBlock)
    return std::nullopt;
  // Expanded scales have the same axis extent as the output and reuse
  // outputEnc.
  if (*scaleBlock == 1)
    return outputEnc;
  auto scaleLL = inferScaleLayoutForOp(op, outputEnc);
  if (failed(scaleLL))
    return std::nullopt;
  return gpu::LinearEncodingAttr::get(outputEnc.getContext(),
                                      std::move(*scaleLL));
}

LogicalResult verifyScaledUpcastFp4ScaleLayout(ScaledUpcastFp4Op op) {
  RankedTensorType scaleTy = op.getScale().getType();
  auto scaleEnc = scaleTy.getEncoding();
  auto outputEnc = op.getOutput().getType().getEncoding();
  if (!scaleEnc != !outputEnc)
    return op.emitError()
           << "scale and output must both have an encoding, or neither";
  if (!scaleEnc)
    return success();

  auto expectedLL =
      inferScaleLayoutForOp(op, outputEnc, [&]() { return op.emitError(); });
  if (failed(expectedLL))
    return failure();

  // Reduce the scale encoding to one register per distinct scale, so the
  // comparison matches up to redundant register broadcasting (a thread may keep
  // one register per distinct scale rather than replicating it across every
  // output register it covers).
  auto kRegister = StringAttr::get(op.getContext(), "register");
  auto scaleLL = gpu::toLinearLayout(scaleTy.getShape(),
                                     cast<gpu::LayoutEncodingTrait>(scaleEnc))
                     .removeZeroBasesAlongDim(kRegister);
  if (scaleLL != *expectedLL)
    return op.emitError()
           << "scale encoding is not compatible with the inferred scale layout";
  return success();
}

template <typename OpT>
std::optional<int64_t> scaledDowncastScaleBlock(OpT op) {
  auto outputShape = op.getOutput().getType().getShape();
  auto scaleShape = op.getScale().getType().getShape();
  int64_t axis = op.getAxis();
  if (axis < 0 || axis >= static_cast<int64_t>(outputShape.size()) ||
      outputShape.size() != scaleShape.size())
    return std::nullopt;
  for (int64_t dim = 0; dim < static_cast<int64_t>(outputShape.size()); ++dim) {
    if (dim != axis && outputShape[dim] != scaleShape[dim])
      return std::nullopt;
  }
  if (scaleShape[axis] <= 0 || outputShape[axis] % scaleShape[axis] != 0)
    return std::nullopt;
  return outputShape[axis] / scaleShape[axis];
}

template <typename OpT>
std::optional<Attribute> inferScaledDowncastScaleEncoding(OpT op,
                                                          Attribute outputEnc) {
  auto elementsPerScale = scaledDowncastScaleBlock(op);
  if (!elementsPerScale || !outputEnc ||
      !isa<gpu::LayoutEncodingTrait>(outputEnc))
    return std::nullopt;
  // Expanded scales have the same axis extent so we can reuse outputEnc
  if (*elementsPerScale == 1)
    return outputEnc;

  auto outputLL =
      gpu::toLinearLayout(op.getOutput().getType().getShape(),
                          cast<gpu::LayoutEncodingTrait>(outputEnc));
  auto compact =
      OpT::computeScaleLayout(outputLL, op.getAxis(), *elementsPerScale);
  if (!compact)
    return std::nullopt;
  auto kRegister = StringAttr::get(op.getContext(), "register");
  return gpu::LinearEncodingAttr::get(
      op.getContext(), compact->removeZeroBasesAlongDim(kRegister));
}

// Verifies that the scale's shape and layout fit the output and the target's
// v_cvt_scalef32 groups. Sizes are in dst elements: a packed fp4 element is one
// i8 holding two fp4 values.
template <typename OpT>
LogicalResult verifyScaledDowncastScaleLayout(OpT op, int64_t packFactor,
                                              StringRef valueName) {
  auto countOf = [](int64_t count, StringRef noun) {
    return (Twine(count) + " " + noun + (count == 1 ? "" : "s")).str();
  };
  auto scaleTy = op.getScale().getType();
  auto outputTy = op.getOutput().getType();
  auto scaleEnc = scaleTy.getEncoding();
  auto outputEnc = outputTy.getEncoding();
  if (!scaleEnc != !outputEnc)
    return op.emitError()
           << "scale and output must both have an encoding, or neither";
  if (!scaleEnc)
    return success();

  std::optional<int64_t> groupSize;
  if (auto features = getModuleTargetFeatures(op)) {
    groupSize = features->getScaledDowncastGroupSize(packFactor);
    if (!groupSize)
      return op.emitError() << "scaled downcast requires a CDNA4 or CDNA5 "
                               "target, but the module targets "
                            << features->getArch();
  }

  auto elementsPerBlock = scaledDowncastScaleBlock(op);
  if (!elementsPerBlock)
    return op.emitError() << "scale shape is not compatible with the output "
                             "shape along the scaled axis";
  if (groupSize && *elementsPerBlock % *groupSize != 0) {
    InFlightDiagnostic diag = op.emitError();
    diag << "each scale block along the scaled axis must cover a multiple of "
         << countOf(*groupSize * packFactor, valueName);
    if (packFactor > 1)
      diag << " (" << countOf(*groupSize, "packed byte") << ")";
    diag << ", but got " << countOf(*elementsPerBlock * packFactor, valueName);
    if (packFactor > 1)
      diag << " (" << countOf(*elementsPerBlock, "packed byte") << ")";
    return diag << " per scale";
  }

  // The lowering converts each thread's unique values, so form groups after
  // dropping registers that repeat an element.
  auto kRegister = StringAttr::get(op.getContext(), "register");
  auto outputLL = gpu::toLinearLayout(outputTy.getShape(),
                                      cast<gpu::LayoutEncodingTrait>(outputEnc))
                      .removeZeroBasesAlongDim(kRegister);
  auto compact =
      OpT::computeScaleLayout(outputLL, op.getAxis(), *elementsPerBlock);
  if (!compact)
    return op.emitError() << "the scale block along the scaled axis must be a "
                             "power of two";

  // The lowering zero-pads a thread with fewer values than a group, so those
  // values only need to share one scale.
  if (groupSize &&
      !groupSharesSingleScale(
          *compact, kRegister,
          std::min<int64_t>(*groupSize, compact->getInDimSize(kRegister))))
    return op.emitError() << "each v_cvt_scalef32 group of "
                          << countOf(*groupSize * packFactor, valueName)
                          << " must share a single scale, but the layout "
                             "places a thread's group in more than one scale "
                             "block";

  auto actualLayout =
      gpu::toLinearLayout(scaleTy.getShape(),
                          cast<gpu::LayoutEncodingTrait>(scaleEnc))
          .removeZeroBasesAlongDim(kRegister);
  auto expectedLayout = compact->removeZeroBasesAlongDim(kRegister);
  if (actualLayout != expectedLayout)
    return op.emitError()
           << "scale encoding is not compatible with the inferred scale "
              "layout\nexpected: "
           << expectedLayout.toString()
           << "\nactual: " << actualLayout.toString();
  return success();
}

template <typename OpT>
LogicalResult verifyScaledDowncastScaleShapeAndAxis(OpT op,
                                                    RankedTensorType outputTy,
                                                    RankedTensorType scaleTy) {
  auto outputShape = outputTy.getShape();
  auto scaleShape = scaleTy.getShape();
  if (outputShape.size() != scaleShape.size())
    return op.emitError() << "scale and output must have the same rank";

  int64_t axis = op.getAxis();
  int64_t rank = outputTy.getRank();
  if (axis < 0 || axis >= rank)
    return op.emitError() << "axis out of range: " << axis << " for rank "
                          << rank;

  for (int64_t dim = 0; dim < rank; ++dim) {
    if (dim == axis)
      continue;
    if (outputShape[dim] != scaleShape[dim])
      return op.emitError()
             << "scale and output must match on non-axis dimensions";
  }
  if (scaleShape[axis] <= 0 || outputShape[axis] % scaleShape[axis] != 0)
    return op.emitError() << "expected output.shape[axis] to be divisible by "
                             "scale.shape[axis], but got output["
                          << axis << "]=" << outputShape[axis] << ", scale["
                          << axis << "]=" << scaleShape[axis];
  return success();
}

} // namespace

FailureOr<LinearLayout>
inferScaledUpcastFp4ScaleLayout(const LinearLayout &outputLL,
                                ArrayRef<int64_t> scaleShape, int64_t axis,
                                function_ref<InFlightDiagnostic()> emitError) {
  auto *ctx = outputLL.getOutDimNames().begin()->getContext();
  auto fail = [&](const llvm::Twine &reason) {
    if (emitError)
      emitError() << reason;
    return failure();
  };

  int64_t rank = outputLL.getNumOutDims();
  if (axis < 0 || axis >= rank ||
      rank != static_cast<int64_t>(scaleShape.size()))
    return fail("scaled axis or scale rank is out of range for the output");

  auto axisDim = StringAttr::get(ctx, llvm::formatv("dim{0}", axis).str());
  if (!outputLL.hasOutDim(axisDim))
    return fail("output layout has no dimension for the scaled axis");

  int64_t outputExtent = outputLL.getOutDimSize(axisDim);
  int64_t scaleExtent = scaleShape[axis];
  if (scaleExtent <= 0 || outputExtent % scaleExtent != 0)
    return fail("expected output.shape[axis] to be divisible by "
                "scale.shape[axis]");

  // An `elementsPerScale` of 1 means the scales are expanded to the output
  // shape; anything larger means compact scales.
  int64_t elementsPerScale = outputExtent / scaleExtent;
  auto scaleLL =
      ScaledUpcastFp4Op::computeScaleLayout(outputLL, axis, elementsPerScale);
  if (!scaleLL)
    return fail("could not derive a scale layout from the output layout");

  auto kRegister = StringAttr::get(ctx, "register");
  // Compact scales: the 8 register-consecutive fp4 of a v_cvt_scale_pk8 group
  // must share a single scale; otherwise the lowering has no single held scale
  // to apply to the group (e.g. a group that spans two scale blocks along the
  // scaled axis, or one that crosses rows of a non-scaled dim).
  if (elementsPerScale > 1 && !pk8GroupSharesSingleScale(*scaleLL, kRegister))
    return fail("the 8 elements of a v_cvt_scale_pk8 group would not share a "
                "single scale; the scaled axis must place 8 register-"
                "consecutive elements within one scale block");

  // Drop the broadcast register bases so the layout keeps a single register per
  // distinct scale value.
  return scaleLL->removeZeroBasesAlongDim(kRegister);
}

// Derive the layout of a scale tensor from an output layout. A compact scale
// holds a single value per `elementsPerScale` consecutive output elements
// along `axis`, so the scale that an output element at coordinate `k` needs is
// `scale[..., k / elementsPerScale, ...]`, i.e. the output coordinate with its
// low `log2(elementsPerScale)` bits dropped (right-shifted). Output positions
// that fall inside the same scale tile map to the same scale and so collapse to
// broadcast (zero) bases along the scaled axis. `elementsPerScale` must be a
// power of two.
std::optional<LinearLayout>
computeScaledCastScaleLayout(const LinearLayout &outputLayout, int64_t axis,
                             int64_t elementsPerScale) {
  // For expanded scales the scale layout is the same as the output layout.
  if (elementsPerScale == 1)
    return outputLayout;
  if (elementsPerScale <= 0 || !llvm::isPowerOf2_64(elementsPerScale))
    return std::nullopt;

  auto ctx = outputLayout.getOutDimNames().begin()->getContext();
  auto axisDim = StringAttr::get(ctx, llvm::formatv("dim{0}", axis).str());

  if (!outputLayout.hasOutDim(axisDim) ||
      outputLayout.getOutDimSize(axisDim) % elementsPerScale != 0)
    return std::nullopt;

  // Build a `divisor` map from output coordinates to scale coordinates that
  // floor-divides (right shift) the scaled axis by `elementsPerScale` and
  // leaves every other dimension unchanged (identity).
  LinearLayout scaleDivisor = LinearLayout::empty();
  for (StringAttr outDim : outputLayout.getOutDimNames()) {
    int32_t size = outputLayout.getOutDimSize(outDim);
    if (outDim != axisDim) {
      scaleDivisor *= LinearLayout::identity1D(size, outDim, outDim);
      continue;
    }

    // floor-divide the scaled axis by elementsPerScale: drop the low
    // log2(elementsPerScale) bits, shift the remaining bits down.
    scaleDivisor *=
        LinearLayout::zeros1D(elementsPerScale, outDim, outDim) *
        LinearLayout::identity1D(size / elementsPerScale, outDim, outDim);
  }

  // Compose the divisor with the output layout to get the scale layout. For
  // each input it yields the scale coordinate that the output element at that
  // input needs.
  return outputLayout.compose(scaleDivisor);
}

std::optional<LinearLayout>
ScaledUpcastFp4Op::computeScaleLayout(const LinearLayout &outputLayout,
                                      int64_t axis, int64_t elementsPerScale) {
  return computeScaledCastScaleLayout(outputLayout, axis, elementsPerScale);
}

std::optional<LinearLayout>
ScaledDowncastFp4Op::computeScaleLayout(const LinearLayout &outputLayout,
                                        int64_t axis, int64_t pairsPerScale) {
  return computeScaledCastScaleLayout(outputLayout, axis, pairsPerScale);
}

std::optional<LinearLayout> ScaledDowncastFp8Op::computeScaleLayout(
    const LinearLayout &outputLayout, int64_t axis, int64_t elementsPerScale) {
  return computeScaledCastScaleLayout(outputLayout, axis, elementsPerScale);
}

LogicalResult ExtractSliceOp::verify() {
  // Basic type/rank checks.
  auto srcTypeVal = getSource().getType();
  auto dstTypeVal = getResult().getType();
  auto srcTy = mlir::cast<RankedTensorType>(srcTypeVal);
  auto dstTy = mlir::cast<RankedTensorType>(dstTypeVal);

  auto srcElm = getElementTypeOrSelf(srcTy);
  auto resElm = getElementTypeOrSelf(dstTy);
  if (srcElm != resElm)
    return emitError("result element type must match source element type");
  if (srcTy.getRank() != dstTy.getRank())
    return emitError("result rank must be equal to source rank");

  // Per-dimension shape/offset checks
  auto srcShape = srcTy.getShape();
  auto dstShape = dstTy.getShape();
  auto offsets = getStaticOffsets();
  size_t rank = srcShape.size();

  auto failDim = [&](StringRef msg, int i) -> LogicalResult {
    return emitError(msg) << " at dimension " << i;
  };

  for (size_t i = 0; i < rank; ++i) {
    if (offsets[i] < 0)
      return failDim("offset must be non-negative", i);
    if (dstShape[i] > srcShape[i])
      return failDim("result shape cannot exceed source shape", i);
    if (offsets[i] + dstShape[i] > srcShape[i])
      return failDim("invalid offset", i);
  }

  auto linearLayoutSrc = triton::gpu::toLinearLayout(srcTy);
  auto linearLayoutDst = triton::gpu::toLinearLayout(dstTy);
  auto ctx = srcTy.getContext();

  auto getBases = [&](StringRef name) {
    auto key = StringAttr::get(ctx, name);
    return std::pair{linearLayoutSrc.getBases().lookup(key),
                     linearLayoutDst.getBases().lookup(key)};
  };

  StringAttr kReg = StringAttr::get(ctx, "register");
  auto dstRegBases = linearLayoutDst.getBases().lookup(kReg);

  int dstRegCount = 1 << dstRegBases.size();
  SmallVector<Value> resultVals;

  // Algorithm:
  // 1. for every dst register
  // 2.   get dst element coordinates relative to tile start
  // 3.   add coordinates of tile start relative to parent tensor
  // 4.   check if exists source register which holds dst value

  // 1. for every dst register
  for (int regId = 0; regId < dstRegCount; ++regId) {
    // 2.   get dst element coordinates relative to tile start
    auto elemCoords = mlir::triton::AMD::getElemCoordinatesFromRegisters(
        linearLayoutDst, regId, ctx);
    // 3.   add coordinates of tile start relative to parent tensor

    for (int i = 0; i < rank; ++i)
      elemCoords[i].second += offsets[i];

    // 4.   check if exists source register which holds dst value
    std::optional<int> srcReg = mlir::triton::AMD::getRegFromCoordinates(
        linearLayoutSrc, elemCoords, ctx);

    if (!srcReg.has_value()) {
      std::string msg;
      llvm::raw_string_ostream os(msg);
      os << "No source register holds the element for destination index "
         << getStringFromCoords(elemCoords);
      return emitError(os.str());
    }
  }

  auto [laneSrc, laneDst] = getBases("lane");
  auto [warpSrc, warpDst] = getBases("warp");
  if (laneSrc != laneDst || warpSrc != warpDst) {
    return emitError("Lane and warp dim basis must match between source and "
                     "destination layout.");
  }

  return success();
}

// This pattern optimizes the combination of extract_slice and concat
// operations. When extract_slice is used to extract a portion that exactly
// matches one of the original tensors concatenated by a concat operation, we
// can eliminate extract_slice op and use the original tensor directly.
struct CanonicalizeExtractSliceAndConcat
    : public mlir::OpRewritePattern<amdgpu::ExtractSliceOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(amdgpu::ExtractSliceOp op,
                  PatternRewriter &rewriter) const override {
    // Try to match preceding Concat op
    auto concatOp = op.getSource().getDefiningOp<amdgpu::ConcatOp>();
    if (!concatOp)
      return failure();

    auto offset = op.getStaticOffsets();
    auto sliceResult = op.getResult();
    auto sliceResultType = sliceResult.getType();
    RankedTensorType dstType =
        cast<RankedTensorType>(concatOp.getResult().getType());
    auto dstShape = dstType.getShape();

    auto concatItem = concatOp.getSources().front();
    auto concatItemType = dyn_cast<RankedTensorType>(concatItem.getType());
    if (!concatItemType)
      return failure();

    if (sliceResultType != concatItemType)
      return failure();

    // Calculate which concat operand contains our slice
    auto srcShape = concatItemType.getShape();
    auto rank = srcShape.size();
    for (auto [dimOffset, dimSize] : llvm::zip_equal(offset, srcShape)) {
      if (dimOffset % dimSize != 0)
        return failure();
    }
    std::vector<unsigned> defaultOrder(rank);
    std::iota(defaultOrder.rbegin(), defaultOrder.rend(), 0);

    // Convert multidimensional offset to concat operand index
    auto multiDimSrcIdx = LLVM::AMD::multiDimElementwise<int64_t, int64_t>(
        offset, srcShape, std::divides<unsigned>());
    auto srcToDstShape = LLVM::AMD::multiDimElementwise<int64_t, int64_t>(
        dstShape, srcShape, std::divides<unsigned>());
    auto linearSrcIdx =
        mlir::LLVM::linearize(multiDimSrcIdx, srcToDstShape, defaultOrder);

    // Replace extract_slice with the concat operand
    assert(linearSrcIdx < concatOp->getNumOperands() &&
           "concat index must be in bounds");
    Value concreteConcatItem = concatOp->getOperand(linearSrcIdx);
    rewriter.replaceOp(op, concreteConcatItem);

    return success();
  }
};

void ExtractSliceOp::getCanonicalizationPatterns(
    mlir::RewritePatternSet &patterns, mlir::MLIRContext *context) {
  patterns.add<CanonicalizeExtractSliceAndConcat>(context);
}

LogicalResult InThreadTransposeOp::verify() {
  auto srcTy = getSrc().getType();
  auto dstTy = getResult().getType();
  if (srcTy.getElementType() != dstTy.getElementType()) {
    return emitOpError("Expect input and output tensor to have same dtype");
  }

  auto shape = srcTy.getShape();
  if (shape != dstTy.getShape()) {
    return emitOpError("Expect equal input and output shapes");
  }

  if (shape.size() != 2) {
    return emitOpError("Expect 2d tensor");
  }

  auto srcEncoding = dyn_cast<BlockedEncodingAttr>(srcTy.getEncoding());
  if (!srcEncoding) {
    return emitOpError("Expect input tensor in Blocked encoding");
  }

  auto expectedLinearLayout = deduceOutputLayout(shape, srcEncoding);
  auto dstLinearLayout = triton::gpu::toLinearLayout(dstTy);
  if (dstLinearLayout != expectedLinearLayout) {
    return emitOpError(
        "Expect output layout to be transposed per thread: " +
        expectedLinearLayout.toString() +
        "\nGot following dst layout: " + dstLinearLayout.toString());
  }
  return success();
}

LinearLayout
InThreadTransposeOp::deduceOutputLayout(ArrayRef<int64_t> shape,
                                        gpu::BlockedEncodingAttr srcEncoding) {
  auto srcLL = srcEncoding.toLinearLayout(shape);
  SmallVector<unsigned> newRegOrder(srcEncoding.getOrder());
  int rank = shape.size();
  assert(rank == 2 && "InThreadTransposeOp do not support non 2d tensors yet");
  std::swap(newRegOrder[rank - 2], newRegOrder[rank - 1]);

  // Make in-register transposed tile
  SmallVector<unsigned> sizePerThread{srcEncoding.getSizePerThread()};
  // Trim sizePerThread to tensor shape,
  // to ensure deduced layout does not refer to elements outside of tensor
  for (int i = 0; i < rank; ++i) {
    sizePerThread[i] =
        std::min(sizePerThread[i], static_cast<unsigned>(shape[i]));
  }
  auto ctx = srcEncoding.getContext();
  auto regDimName = StringAttr::get(ctx, "register");
  auto inThreadTransposedTile =
      identityStandardND(regDimName, sizePerThread, newRegOrder);
  // make sure basis in same order as in srcLayout
  SmallVector<StringAttr> outDimNames(srcLL.getOutDimNames());
  inThreadTransposedTile = inThreadTransposedTile.transposeOuts(outDimNames);

  // Copy original bases, and replace register tile with transposed one
  LinearLayout::BasesT bases = srcLL.getBases();
  auto &regBase = *bases.find(regDimName);
  int regBasesTransposed = inThreadTransposedTile.getInDimSizeLog2(regDimName);
  for (int baseIdx = 0; baseIdx < regBasesTransposed; ++baseIdx)
    regBase.second[baseIdx] =
        inThreadTransposedTile.getBasis(regDimName, baseIdx);

  LinearLayout transposedLL(bases, SmallVector<StringAttr>(outDimNames));
  return transposedLL;
}

LogicalResult ScaledUpcastFp4Op::verify() {
  RankedTensorType inputTy = getInput().getType();
  RankedTensorType outputTy = getOutput().getType();
  RankedTensorType scaleTy = getScale().getType();
  auto outputShape = outputTy.getShape();
  auto scaleShape = scaleTy.getShape();
  if (outputShape.size() != scaleShape.size())
    return emitError() << "scale and output must have the same rank";

  int64_t axis = getAxis();
  int64_t rank = outputTy.getRank();
  if (axis < 0 || axis >= rank)
    return emitError() << "axis out of range: " << getAxis() << " for rank "
                       << rank;

  for (int64_t dim = 0; dim < rank; ++dim) {
    if (dim == axis)
      continue;
    if (outputShape[dim] != scaleShape[dim])
      return emitError()
             << "scale and output must match on non-axis dimensions";
  }
  if (scaleShape[axis] <= 0 || outputShape[axis] % scaleShape[axis] != 0)
    return emitError() << "expected output.shape[axis] to be divisible by "
                          "scale.shape[axis], but got output["
                       << axis << "]=" << outputShape[axis] << ", scale["
                       << axis << "]=" << scaleShape[axis];

  if (failed(verifyScaledUpcastFp4ScaleLayout(*this)))
    return failure();

  if (failed(mlir::triton::gpu::Fp4ToFpOp::verifyFp4ToFp(*this, inputTy,
                                                         outputTy, getAxis())))
    return failure();

  auto features = getScaledUpcastTarget(*this);
  if (!features)
    return success();
  if (failed(verifyScaledUpcastScaleType(*this, scaleTy, *features)))
    return failure();
  return verifyRegisterConsecutiveGroups(*this, outputTy, /*groupSize=*/8);
}

Attribute ScaledUpcastFp4Op::inferDstEncoding(unsigned opIdx,
                                              Attribute srcEnc) {
  // The layout of scale is either identical to the output or a quotient along
  // the scaled axis (compact scales).
  if (opIdx == 1) {
    auto scaleEnc = inferScaledUpcastFp4ScaleEncoding(*this, srcEnc);
    return scaleEnc.value_or(Attribute());
  }
  Attribute dstEnc;
  auto shape = getOutput().getType().getShape();

  auto iface =
      srcEnc.getDialect()
          .getRegisteredInterface<triton::DialectInferLayoutInterface>();
  // Given the fp4 operand is packed, we can reuse the infer utility of
  // Fp4ToFpOp
  auto result =
      iface->inferFp4ToFpOpEncoding(shape, getAxis(), srcEnc, dstEnc,
                                    /*fwdInference*/ true, std::nullopt);
  assert(succeeded(result));
  return dstEnc;
}

Attribute ScaledUpcastFp4Op::inferSrcEncoding(unsigned opIdx,
                                              Attribute dstEnc) {
  // The layout of scale is either identical to the output or a quotient along
  // the scaled axis (compact scales).
  if (opIdx == 1) {
    auto scaleEnc = inferScaledUpcastFp4ScaleEncoding(*this, dstEnc);
    return scaleEnc.value_or(Attribute());
  }
  Attribute srcEnc;
  auto shape = getOutput().getType().getShape();

  auto iface =
      dstEnc.getDialect()
          .getRegisteredInterface<triton::DialectInferLayoutInterface>();
  // Given the fp4 operand is packed, we can reuse the infer utility of
  // Fp4ToFpOp
  if (succeeded(iface->inferFp4ToFpOpEncoding(shape, getAxis(), dstEnc, srcEnc,
                                              /*fwdInference*/ false,
                                              std::nullopt))) {
    return srcEnc;
  }
  return {};
}

LogicalResult ScaledDowncastFp4Op::verify() {
  RankedTensorType inputTy = getInput().getType();
  RankedTensorType outputTy = getOutput().getType();
  RankedTensorType scaleTy = getScale().getType();
  if (failed(verifyScaledDowncastScaleShapeAndAxis(*this, outputTy, scaleTy)))
    return failure();

  if (failed(verifyScaledDowncastScaleLayout(*this, /*packFactor=*/2,
                                             /*valueName=*/"fp4 value")))
    return failure();

  // Reuse fp4tofp verifier for packed/unpacked relationship
  return mlir::triton::gpu::Fp4ToFpOp::verifyFp4ToFp(*this, outputTy, inputTy,
                                                     getAxis());
}

Attribute ScaledDowncastFp4Op::inferDstEncoding(unsigned opIdx,
                                                Attribute srcEnc) {
  // The scale layout is a quotient of the output along the scaled axis
  if (opIdx == 1) {
    if (auto scaleEnc = inferScaledDowncastScaleEncoding(*this, srcEnc))
      return *scaleEnc;
    return {};
  }
  // opIdx == 0: infer the packed output encoding from the unpacked input.
  Attribute dstEnc;
  auto shape = getInput().getType().getShape();

  auto iface =
      srcEnc.getDialect()
          .getRegisteredInterface<triton::DialectInferLayoutInterface>();
  if (succeeded(iface->inferFp4ToFpOpEncoding(shape, getAxis(), srcEnc, dstEnc,
                                              /*fwdInference=*/false,
                                              std::nullopt))) {
    return dstEnc;
  }
  return {};
}

Attribute ScaledDowncastFp4Op::inferSrcEncoding(unsigned opIdx,
                                                Attribute dstEnc) {
  // The scale layout is a quotient of the output along the scaled axis
  if (opIdx == 1) {
    if (auto scaleEnc = inferScaledDowncastScaleEncoding(*this, dstEnc)) {
      return *scaleEnc;
    }
  }
  // opIdx == 0: infer the unpacked input encoding from the packed output.
  Attribute srcEnc;
  auto shape = getInput().getType().getShape();

  auto iface =
      dstEnc.getDialect()
          .getRegisteredInterface<triton::DialectInferLayoutInterface>();
  if (succeeded(iface->inferFp4ToFpOpEncoding(shape, getAxis(), dstEnc, srcEnc,
                                              /*fwdInference=*/true,
                                              std::nullopt))) {
    return srcEnc;
  }
  return {};
}

Attribute ScaledUpcastFp8Op::inferDstEncoding(unsigned opIdx,
                                              Attribute srcEnc) {
  return srcEnc;
}

Attribute ScaledUpcastFp8Op::inferSrcEncoding(unsigned opIdx,
                                              Attribute dstEnc) {
  return dstEnc;
}

LogicalResult ScaledUpcastFp8Op::verify() {
  auto features = getScaledUpcastTarget(*this);
  if (!features)
    return success();
  // Strict arch has no Block16 support. To use native instructions, lane
  // pairs n and n+16 must have the same scale value. Otherwise, lowering
  // handles it.
  if (features->supportsCvtPkScalePk8Upcast() &&
      !features->supportsCvtPkScalePk8Block16()) {
    RankedTensorType scaleTy = getScale().getType();
    LinearLayout scaleLL = triton::gpu::toLinearLayout(scaleTy);
    auto kLane = StringAttr::get(scaleTy.getContext(), "lane");
    constexpr int kLane16Pos = 4;
    bool broadcast = scaleLL.getInDimSizeLog2(kLane) <= kLane16Pos;
    if (!broadcast) {
      ArrayRef<int32_t> basis16 = scaleLL.getBasis(kLane, kLane16Pos);
      broadcast = llvm::all_of(basis16, [](int32_t v) { return v == 0; });
    }
    if (!broadcast)
      return success();
  }
  if (failed(
          verifyScaledUpcastScaleType(*this, getScale().getType(), *features)))
    return failure();
  int64_t groupSize = features->supportsCvtPkScalePk8() ? 8 : 4;
  return verifyRegisterConsecutiveGroups(*this, getOutput().getType(),
                                         groupSize);
}

LogicalResult ScaledDowncastFp8Op::verify() {
  RankedTensorType inputTy = getInput().getType();
  RankedTensorType outputTy = getOutput().getType();
  RankedTensorType scaleTy = getScale().getType();
  auto inputShape = inputTy.getShape();
  auto outputShape = outputTy.getShape();

  // fp8 downcast is elementwise: input and output share shape (and encoding).
  if (inputShape != outputShape)
    return emitError() << "input and output must have the same shape";
  if (inputTy.getEncoding() != outputTy.getEncoding())
    return emitError() << "input and output must have the same encoding";
  if (failed(verifyScaledDowncastScaleShapeAndAxis(*this, outputTy, scaleTy)))
    return failure();

  return verifyScaledDowncastScaleLayout(*this, /*packFactor=*/1,
                                         /*valueName=*/"fp8 value");
}

Attribute ScaledDowncastFp8Op::inferDstEncoding(unsigned opIdx,
                                                Attribute srcEnc) {
  if (opIdx == 1) {
    if (auto scaleEnc = inferScaledDowncastScaleEncoding(*this, srcEnc))
      return *scaleEnc;
    return {};
  }
  return srcEnc;
}

Attribute ScaledDowncastFp8Op::inferSrcEncoding(unsigned opIdx,
                                                Attribute dstEnc) {
  if (opIdx == 1) {
    if (auto scaleEnc = inferScaledDowncastScaleEncoding(*this, dstEnc)) {
      return *scaleEnc;
    }
  }
  return dstEnc;
}

LogicalResult ConcatOp::verify() {
  auto sources = getSources();
  auto result = getResult();

  auto srcType = cast<RankedTensorType>(sources.front().getType());
  auto dstType = cast<RankedTensorType>(result.getType());

  auto srcShape = srcType.getShape();
  auto dstShape = dstType.getShape();
  unsigned rank = srcShape.size();

  // 1) Shape related checks.
  if (rank != dstShape.size())
    return emitError()
           << "Source and destination tensors must have the same rank.";

  unsigned numTiles = 1;
  for (int i = 0; i < rank; ++i) {
    if (dstShape[i] % srcShape[i] != 0)
      return emitError() << "Source and destination tensor shapes don't match.";
    numTiles *= dstShape[i] / srcShape[i];
  }

  if (numTiles != sources.size())
    return emitError() << "Number of source tiles (" << sources.size()
                       << ") doesn't match required count (" << numTiles
                       << ").";

  // 2) Check that all sources have same type and element type match.
  for (auto src : sources) {
    auto curr = dyn_cast<RankedTensorType>(src.getType());
    if (curr != srcType)
      return emitError() << "All sources must have identical tensor types.";
  }

  if (dstType.getElementType() != srcType.getElementType())
    return emitError()
           << "Element types of sources and destination must match.";

  auto linearLayoutSrc = triton::gpu::toLinearLayout(srcType);
  auto linearLayoutDst = triton::gpu::toLinearLayout(dstType);
  auto ctx = srcType.getContext();

  auto getBases = [&](StringRef name) {
    auto key = StringAttr::get(ctx, name);
    return std::pair{linearLayoutSrc.getBases().lookup(key),
                     linearLayoutDst.getBases().lookup(key)};
  };

  auto srcToDstShape = LLVM::AMD::multiDimElementwise<int64_t, int64_t>(
      dstShape, srcShape, std::divides<unsigned>());
  std::vector<unsigned> defaultOrder(rank);
  std::iota(defaultOrder.rbegin(), defaultOrder.rend(), 0);

  StringAttr kReg = StringAttr::get(ctx, "register");
  auto dstRegBases = linearLayoutDst.getBases().lookup(kReg);
  int dstRegCount = 1 << dstRegBases.size();

  // Algorithm:
  // 1. for all elements in dst tensor
  // 2.   get dst value location in tensor
  // 3.   find, which input tile holds the dst value
  // 4.   subtract dst coordinates and start coordinates of the tile
  // 5.   check if exist source register which holds dst value

  // 1. for all elements in dst tensor
  for (int regId = 0; regId < dstRegCount; ++regId) {
    // 2.   get dst value location in tensor
    auto elemCoords = mlir::triton::AMD::getElemCoordinatesFromRegisters(
        linearLayoutDst, regId, ctx);
    auto elemCoordsArray = llvm::to_vector(llvm::make_second_range(elemCoords));

    // 3.   find, which input tile holds the dst value
    auto multiDimOperandIdx = LLVM::AMD::multiDimElementwise<int32_t, int64_t>(
        elemCoordsArray, srcShape, std::divides<unsigned>());

    // 4.   subtract dst coordinates and start coordinates of the tile

    for (int dim = 0; dim < rank; ++dim)
      elemCoords[dim].second -= multiDimOperandIdx[dim] * srcShape[dim];

    std::optional<int> srcReg = mlir::triton::AMD::getRegFromCoordinates(
        linearLayoutSrc, elemCoords, ctx);
    // 5.   check if exist source register which holds dst value

    if (!srcReg.has_value()) {
      auto coordsStr = getStringFromCoords(elemCoords);
      std::string msg =
          "No source register holds the element for destination index " +
          coordsStr;
      return emitError(msg);
    }
  }

  auto [laneSrc, laneDst] = getBases("lane");
  auto [warpSrc, warpDst] = getBases("warp");
  if (laneSrc != laneDst || warpSrc != warpDst) {
    return emitError("Lane and warp dim basis must match between source and "
                     "destination layout.");
  }

  return success();
}

// The legacy cache modifiers imply an architecture-specific scope, so they
// can't be combined with an explicit `scope`.
static LogicalResult
verifyBufferAccessPolicy(Operation *op, Attribute cachePolicy,
                         std::optional<triton::MemSyncScope> scope,
                         triton::CachePolicyOperation operation) {
  if (failed(triton::verifyCachePolicy(op, cachePolicy, operation)))
    return failure();
  if (scope && isa_and_nonnull<triton::CachePolicyAttr>(cachePolicy))
    return op->emitOpError("a cache modifier can't be combined with scope");
  // On gfx12, TH 3 at system scope encodes a cache bypass, not last use.
  if (auto gfx12Policy = dyn_cast_if_present<CachePolicyGfx12Attr>(cachePolicy);
      gfx12Policy && gfx12Policy.getTemporal() == TemporalHintGfx12::LastUse &&
      scope == triton::MemSyncScope::SYSTEM)
    return op->emitOpError(
        "the last_use temporal hint can't be combined with the sys scope");
  return success();
}

// TDM ops take a gfx12 cache policy and scope like buffer ops, or a legacy
// cache modifier, which implies its own scope.
static LogicalResult
verifyTDMAccessPolicy(Operation *op, triton::CacheModifier cache,
                      Attribute cachePolicy,
                      std::optional<triton::MemSyncScope> scope,
                      triton::CachePolicyOperation operation) {
  if (cache != triton::CacheModifier::NONE && (cachePolicy || scope))
    return op->emitOpError(
        "a cache modifier can't be combined with a cache policy or scope");
  return verifyBufferAccessPolicy(op, cachePolicy, scope, operation);
}

LogicalResult MakeBufferDescOp::verify() {
  if (triton::getAddressSpace(getBase().getType()) !=
      triton::PtrAddrSpace::Global)
    return emitOpError("requires a global address space base");
  return success();
}

// A tensor scalar offset gives each element its own value, so it must match
// the offsets element for element.
static LogicalResult verifyBufferScalarOffset(Operation *op, Value soffset,
                                              Value offsets) {
  if (soffset && isa<RankedTensorType>(soffset.getType()) &&
      soffset.getType() != offsets.getType())
    return op->emitOpError(
        "a tensor soffset must have the type of the offsets");
  return success();
}

LogicalResult BufferLoadOp::verify() {
  if (failed(
          verifyBufferScalarOffset(getOperation(), getSoffset(), getOffsets())))
    return failure();
  return verifyBufferAccessPolicy(getOperation(), getCachePolicyAttr(),
                                  getScope(),
                                  triton::CachePolicyOperation::Load);
}

LogicalResult BufferLoadToLocalOp::verify() {
  if (failed(verifyBufferAccessPolicy(getOperation(), getCachePolicyAttr(),
                                      getScope(),
                                      triton::CachePolicyOperation::Load)))
    return failure();

  auto mod = getOperation()->getParentOfType<ModuleOp>();
  if (!mod)
    return success();

  TargetFeatures features = TargetFeatures::fromModuleOp(mod);
  if (features.getArch().empty() || features.supportsBufferLoadToLocal())
    return success();
  return emitError() << "BufferLoadToLocal unsupported on target architecture";
}

// A buffer write's scalar base must be global memory (address space 1).
// A descriptor's base is checked when the descriptor is made.
static LogicalResult verifyBufferWriteBase(Operation *op, Value ptr) {
  if (isa<BufferDescType>(ptr.getType()))
    return success();
  if (triton::getAddressSpace(ptr.getType()) != triton::PtrAddrSpace::Global)
    return op->emitOpError("buffer writes require a global address space base");
  return success();
}

LogicalResult BufferStoreOp::verify() {
  if (failed(
          verifyBufferScalarOffset(getOperation(), getSoffset(), getOffsets())))
    return failure();
  if (failed(verifyBufferAccessPolicy(getOperation(), getCachePolicyAttr(),
                                      getScope(),
                                      triton::CachePolicyOperation::Store)))
    return failure();
  return verifyBufferWriteBase(getOperation(), getPtr());
}

static LogicalResult verifyBufferAtomicLoadStoreType(Operation *op, Type ptr) {
  Type elementTy = getBufferElementType(ptr);
  if (!elementTy.isIntOrFloat())
    return op->emitOpError("only supports integer and floating-point elements");
  unsigned bitWidth = elementTy.getIntOrFloatBitWidth();
  if (bitWidth < 8 || bitWidth > 64)
    return op->emitOpError("only supports elements of 8 to 64 bits");
  return success();
}

LogicalResult BufferAtomicLoadOp::verify() {
  if (getSem() != triton::MemSemantic::ACQUIRE &&
      getSem() != triton::MemSemantic::RELAXED)
    return emitOpError("only supports acquire and relaxed semantics");
  if (failed(
          verifyBufferScalarOffset(getOperation(), getSoffset(), getOffsets())))
    return failure();
  return verifyBufferAtomicLoadStoreType(getOperation(), getPtr().getType());
}

LogicalResult BufferAtomicStoreOp::verify() {
  if (getSem() != triton::MemSemantic::RELEASE &&
      getSem() != triton::MemSemantic::RELAXED)
    return emitOpError("only supports release and relaxed semantics");
  if (failed(
          verifyBufferScalarOffset(getOperation(), getSoffset(), getOffsets())))
    return failure();
  if (failed(verifyBufferWriteBase(getOperation(), getPtr())))
    return failure();
  return verifyBufferAtomicLoadStoreType(getOperation(), getPtr().getType());
}

LogicalResult BufferAtomicRMWOp::verify() {
  if (failed(
          verifyBufferScalarOffset(getOperation(), getSoffset(), getOffsets())))
    return failure();
  return verifyBufferWriteBase(getOperation(), getPtr());
}

LogicalResult BufferAtomicCASOp::verify() {
  if (failed(
          verifyBufferScalarOffset(getOperation(), getSoffset(), getOffsets())))
    return failure();
  return verifyBufferWriteBase(getOperation(), getPtr());
}

LogicalResult LocalLoadPackedTransposedOp::verify() {
  auto srcTy = getSrc().getType();
  auto dstTy = getType();
  auto srcShape = srcTy.getShape();

  auto dotEnc = dyn_cast<DotOperandEncodingAttr>(dstTy.getEncoding());
  if (!dotEnc)
    return emitOpError("only works with DotOperandEncodingAttr dst encoding");

  auto order = triton::gpu::getOrder(srcTy);
  ArrayRef<unsigned> orderRef(order);
  bool isA = dotEnc.getOpIdx() == 0;

  // operand A: [0, 1] / [1, 2, 0]
  // operand B: [1, 0] / [2, 1, 0]
  bool hasBatchDim = srcShape.size() == 3;

  if (isA) {
    bool matchingOrderA =
        orderRef.equals({0, 1}) || (hasBatchDim && orderRef.equals({1, 2, 0}));
    if (!matchingOrderA)
      return emitOpError("Order of dimensions don't match expected");

    SmallVector<int64_t> srcShapeBasedOnDstA(dstTy.getShape());
    srcShapeBasedOnDstA[hasBatchDim ? 1 : 0] /= 2;
    srcShapeBasedOnDstA[hasBatchDim ? 2 : 1] *= 2;

    bool aDimMatch = srcShape.equals(ArrayRef(srcShapeBasedOnDstA));
    if (!aDimMatch)
      return emitOpError(
          "Input and output dimensions don't match after packing changes");
  } else {
    bool matchingOrderB =
        orderRef.equals({1, 0}) || (hasBatchDim && orderRef.equals({2, 1, 0}));
    if (!matchingOrderB)
      return emitOpError("Order of dimensions don't match expected");

    SmallVector<int64_t> srcShapeBasedOnDstB(dstTy.getShape());
    srcShapeBasedOnDstB[hasBatchDim ? 1 : 0] *= 2;
    srcShapeBasedOnDstB[hasBatchDim ? 2 : 1] /= 2;

    bool bDimMatch = srcShape.equals(ArrayRef(srcShapeBasedOnDstB));
    if (!bDimMatch)
      return emitOpError(
          "Input and output dimensions don't match after packing changes");
  }

  return success();
}

// This pattern removes a concatOp if it has a single input operand.
// This scenario can potentially happen as a result of ops refinement.
static mlir::LogicalResult
foldConcatOpFromSingleSource(amdgpu::ConcatOp op, PatternRewriter &rewriter) {
  auto sources = op.getSources();
  if (sources.size() == 1) {
    auto source = sources.front();
    auto result = op.getResult();
    result.replaceAllUsesWith(source);
    return success();
  }
  return failure();
}

void ConcatOp::getCanonicalizationPatterns(mlir::RewritePatternSet &patterns,
                                           mlir::MLIRContext *context) {
  patterns.add(foldConcatOpFromSingleSource);
}

namespace {

// C++ wrapper for the shared tdmGetWarpDistribution function.
SmallVector<unsigned> distributeTDMWarps(ArrayRef<int64_t> blockShape,
                                         int numWarps) {
  int numDims = blockShape.size();
  SmallVector<int> warps(numDims);
  tdmGetWarpDistribution(blockShape.data(), numDims, numWarps, warps.data());
  return SmallVector<unsigned>(warps.begin(), warps.end());
}

// Compute a warp distribution that respects LDS partition boundaries.
//
// The default distributeTDMWarps may assign a warp a chunk that spans
// multiple partitions along partitionDim. This function ensures each warp's
// chunk stays within a single partition piece.
//
// Algorithm:
//   1. Start with numLogicalPieces warps along partitionDim (one per piece).
//      If numWarps < numLogicalPieces, use all warps and emit multiple TDM
//      instructions.
//   2. Subdivide partition pieces along partitionDim (adding more warps), but
//      ONLY when partitionDim is not the innermost dimension.
//   3. Distribute remaining warps to non-partition, non-inner dimensions.
//
// The innermost dimension (numDims-1) is never subdivided beyond the initial
// partition assignment.  TDM writes data as a linear element stream with LDS
// padding applied every padInterval elements.  If the per-warp innermost
// extent differs from the inner layout's row width, padding boundaries in
// the linear stream won't align with the shared memory row structure.
//
// Returns: (warpsPerCTA, numTDMInstructions)
std::pair<SmallVector<unsigned>, unsigned>
distributePartitionedTDMWarps(ArrayRef<int64_t> blockShape, int numWarps,
                              PartitionedSharedEncodingAttr partitionedEnc) {
  unsigned numDims = blockShape.size();
  unsigned partitionDim = partitionedEnc.getPartitionDim();
  unsigned numLogicalPieces = partitionedEnc.getNumLogicalPieces();
  int64_t pieceSize =
      blockShape[partitionDim] / static_cast<int64_t>(numLogicalPieces);
  unsigned innerDim = numDims - 1;

  assert(partitionDim < numDims && "partitionDim out of range");
  assert(blockShape[partitionDim] % numLogicalPieces == 0 &&
         "block shape must be divisible by numLogicalPieces");

  unsigned warpsAlongPartition =
      std::gcd(static_cast<unsigned>(numWarps), numLogicalPieces);
  unsigned numTDMInstructions =
      llvm::divideCeil(numLogicalPieces, warpsAlongPartition);

  // Subdivide partition pieces to absorb more warps, but only when
  // partitionDim != innerDim.  Subdividing the innermost dimension would
  // make the per-warp row width narrower than the inner layout row,
  // misaligning TDM's linear padding with the shared memory row structure.
  int remainingWarps = numWarps / warpsAlongPartition;
  if (partitionDim != innerDim) {
    while (remainingWarps >= 2 &&
           pieceSize % ((warpsAlongPartition / numLogicalPieces) * 2) == 0 &&
           static_cast<int64_t>(warpsAlongPartition * 2) <=
               blockShape[partitionDim]) {
      warpsAlongPartition *= 2;
      remainingWarps /= 2;
    }
  }

  SmallVector<unsigned> warps(numDims, 1);
  warps[partitionDim] = warpsAlongPartition;

  // Distribute remaining warps to non-partition, non-inner dimensions.
  for (unsigned i = 0; i < numDims && remainingWarps > 1; ++i) {
    if (i == partitionDim || i == innerDim)
      continue;
    while (remainingWarps > 1 &&
           static_cast<int64_t>(warps[i] * 2) <= blockShape[i]) {
      warps[i] *= 2;
      remainingWarps /= 2;
    }
  }

  return {warps, numTDMInstructions};
}

} // namespace

int getTDMEffectiveWarps(int numWarps, std::optional<uint32_t> warpUsedHint) {
  return warpUsedHint ? static_cast<int>(llvm::popcount(*warpUsedHint))
                      : numWarps;
}

std::pair<SmallVector<unsigned>, unsigned>
distributeTDMWarpsAlignToPartition(ArrayRef<int64_t> blockShape, int numWarps,
                                   Attribute encoding) {
  if (auto partitionedEnc =
          dyn_cast_if_present<PartitionedSharedEncodingAttr>(encoding))
    return distributePartitionedTDMWarps(blockShape, numWarps, partitionedEnc);
  return {distributeTDMWarps(blockShape, numWarps), 1};
}

namespace {
// Axis-aligned warp hint rule (see triton-lang/triton#10056).
// Legal iff the active warps form a regular axis-aligned bit pattern: after
// anchoring at i0 (the lowest active warp), the varying warp-id bits span
// exactly log2(K) positions, so the set is selectable by one mask test.  The
// granular diagnostics in validateWarpUsedHint below mirror these checks.
bool isAxisAlignedWarpHint(uint32_t hint, int64_t numWarps) {
  if (!llvm::isPowerOf2_64(numWarps) || numWarps >= 32 || hint == 0)
    return false;

  // Bits above num_warps - 1 must be zero (no warp at those positions).
  uint32_t numWarpsMask = (uint32_t{1} << numWarps) - 1;
  if ((hint & ~numWarpsMask) != 0)
    return false;

  unsigned K = llvm::popcount(hint);
  if (!llvm::isPowerOf2_32(K))
    return false;

  unsigned i0 = llvm::countr_zero(hint);
  uint32_t support = 0;
  for (uint32_t mask = hint; mask != 0; mask &= mask - 1) {
    unsigned w = llvm::countr_zero(mask);
    support |= static_cast<uint32_t>(w ^ i0);
  }
  return static_cast<unsigned>(llvm::popcount(support)) == llvm::Log2_32(K);
}

// Validate `warp_used_hint` against the axis-aligned hint rule (see
// TritonAMDGPUOps.td).  Encoding-specific rules (e.g.
// PartitionedSharedEncoding) live in verify() since they need the result type.
LogicalResult validateWarpUsedHint(Operation *op, uint32_t hint,
                                   int64_t numWarps) {
  if (!llvm::isPowerOf2_64(numWarps))
    return op->emitOpError("num_warps must be a power of two when using "
                           "warp_used_hint, got ")
           << numWarps;

  if (numWarps >= 32)
    return op->emitOpError("num_warps must be less than 32 when using "
                           "warp_used_hint, got ")
           << numWarps;

  if (hint == 0)
    return op->emitOpError("warp_used_hint must have at least one bit set");

  // Bits above num_warps - 1 must be zero (no warp at those positions).
  uint32_t numWarpsMask = (uint32_t{1} << numWarps) - 1;
  if ((hint & ~numWarpsMask) != 0)
    return op->emitOpError("warp_used_hint = ")
           << llvm::formatv("{0:x}", hint)
           << " sets bits beyond num_warps = " << numWarps;

  unsigned K = llvm::popcount(hint);
  if (!llvm::isPowerOf2_32(K))
    return op->emitOpError("popcount(warp_used_hint) = ")
           << K << " must be a power of two (got hint "
           << llvm::formatv("{0:x}", hint) << ")";

  // Axis-aligned check delegated to isAxisAlignedWarpHint above.  All the
  // granular conditions have passed, so a false result here means specifically
  // that the active set is not axis-aligned.
  if (!isAxisAlignedWarpHint(hint, numWarps)) {
    unsigned logK = llvm::Log2_32(K);
    return op->emitOpError("warp_used_hint = ")
           << llvm::formatv("{0:x}", hint) << " is not axis-aligned: K = " << K
           << " active warps must span exactly log2(K) = " << logK
           << " warpId bit positions";
  }

  return success();
}

LogicalResult verifyTDMSharedMemoryEncoding(Operation *op,
                                            gpu::MemDescType smemTy) {
  auto enc = smemTy.getEncoding();
  auto paddedEnc = llvm::dyn_cast<gpu::PaddedSharedEncodingAttr>(enc);
  auto swizzledEnc = llvm::dyn_cast<gpu::SwizzledSharedEncodingAttr>(enc);

  // Check for PartitionedSharedEncodingAttr and validate its inner layout.
  auto partitionedEnc = llvm::dyn_cast<gpu::PartitionedSharedEncodingAttr>(enc);
  if (partitionedEnc) {
    auto partitionLayout = partitionedEnc.getPartitionLayout();
    auto innerSwizzled =
        llvm::dyn_cast<gpu::SwizzledSharedEncodingAttr>(partitionLayout);
    if (innerSwizzled && innerSwizzled.getMaxPhase() != 1)
      return op->emitOpError(
          "TDM does not support swizzling in partitioned layout");

    auto innerPadded =
        llvm::dyn_cast<gpu::PaddedSharedEncodingAttr>(partitionLayout);
    paddedEnc = innerPadded;
    if (!innerPadded && !innerSwizzled)
      return op->emitOpError(
          "Invalid inner layout for partitioned shared memory in TDM");
  }

  if (!paddedEnc && !swizzledEnc && !partitionedEnc)
    return op->emitOpError("Invalid shared memory layout for TDM");

  Type elementType = smemTy.getElementType();
  unsigned elementBitWidth = getIntOrFloatOrPtrBitWidth(elementType);
  if (paddedEnc) {
    if (paddedEnc.getIntervals().size() != 1)
      return op->emitOpError("TDM only supports a single padding interval");
    unsigned dwordSize = 32;
    for (auto [interval, padding] :
         llvm::zip(paddedEnc.getIntervals(), paddedEnc.getPaddings())) {
      auto intervalInDwords = interval * elementBitWidth / dwordSize;
      if (interval * elementBitWidth % dwordSize != 0 ||
          padding * elementBitWidth % dwordSize != 0)
        return op->emitOpError("TDM padding must be aligned to dwords");
      if (intervalInDwords > 256)
        return op->emitOpError(
            "TDM padding interval must be at most 256 dwords");
      if (intervalInDwords < 2)
        return op->emitOpError(
            "TDM padding interval must be at least 2 dwords");

      auto paddingInDwords = padding * elementBitWidth / dwordSize;
      if (paddingInDwords > 128)
        return op->emitOpError("TDM padding amount must be at most 128 dwords");
      if (paddingInDwords < 1)
        return op->emitOpError("TDM padding amount must be at least 1 dword");
    }
  }

  return success();
}

LogicalResult verifyTDMCopyTile(Operation *op, ArrayRef<int64_t> shape,
                                Attribute encoding,
                                std::optional<uint32_t> hint = std::nullopt,
                                unsigned storePadding = 0) {
  auto tile =
      encoding ? gpu::getShapePerCTA(encoding, shape) : llvm::to_vector(shape);
  int numWarps =
      getTDMEffectiveWarps(gpu::maybeLookupNumWarps(op).value_or(1), hint);
  auto [warps, numInstr] =
      distributeTDMWarpsAlignToPartition(tile, numWarps, encoding);
  if (numInstr > 1) {
    auto part = cast<PartitionedSharedEncodingAttr>(encoding);
    tile[part.getPartitionDim()] /= numInstr;
  }
  for (auto [size, count] : llvm::zip_equal(tile, warps))
    size /= count;
  tile.back() += storePadding;
  return verifyTDMTileSize(op, tile);
}

LogicalResult verifyPartitionedHintFitsSingleInstruction(
    Operation *op, gpu::MemDescType smemTy, uint32_t hint,
    std::optional<size_t> memberIdx = std::nullopt) {
  if (getSinglePieceView(smemTy))
    return success();
  auto partitionedEnc =
      llvm::dyn_cast<gpu::PartitionedSharedEncodingAttr>(smemTy.getEncoding());
  if (!partitionedEnc)
    return success();

  unsigned numLogicalPieces = partitionedEnc.getNumLogicalPieces();
  assert(numLogicalPieces > 0 &&
         "PartitionedSharedEncoding must have numLogicalPieces >= 1");
  unsigned K = llvm::popcount(hint);
  if (K % numLogicalPieces == 0)
    return success();

  InFlightDiagnostic diag =
      op->emitOpError("warp_used_hint with a partitioned shared encoding must "
                      "select K active warps such that numLogicalPieces "
                      "divides K so the copy fits in a single TDM instruction");
  if (memberIdx)
    diag << " (member " << *memberIdx << " got K = " << K
         << ", numLogicalPieces = " << numLogicalPieces << ")";
  else
    diag << " (got K = " << K << ", numLogicalPieces = " << numLogicalPieces
         << ", partitionDim = " << partitionedEnc.getPartitionDim() << ")";
  return failure();
}
} // namespace

LogicalResult AsyncTDMCopyGlobalToLocalOp::verify() {
  auto tensorDescTy = getDesc().getType();
  auto smemTy = getResult().getType();
  if (!smemTy.getMutableMemory())
    return emitOpError("Cannot store into immutable memory");

  if (failed(verifyTDMBuffer(getOperation(), tensorDescTy, smemTy)))
    return failure();

  if (failed(verifyTDMCommonLayout(getOperation(), tensorDescTy, smemTy)))
    return failure();

  if (failed(
          verifyTDMBlockFitsSharedMemory(getOperation(), tensorDescTy, smemTy)))
    return failure();

  if (failed(verifyTDMSharedMemoryEncoding(getOperation(), smemTy)))
    return failure();

  if (failed(verifyTDMAccessPolicy(getOperation(), getCache(),
                                   getCachePolicyAttr(), getScope(),
                                   triton::CachePolicyOperation::Load)))
    return failure();

  if (auto warpUsedHintAttr = getWarpUsedHintAttr()) {
    int numWarps = gpu::lookupNumWarps(*this);
    uint32_t hint = static_cast<uint32_t>(warpUsedHintAttr.getInt());
    if (failed(validateWarpUsedHint(getOperation(), hint, numWarps)))
      return failure();

    if (failed(verifyPartitionedHintFitsSingleInstruction(getOperation(),
                                                          smemTy, hint)))
      return failure();
  }

  return verifyTDMCopyTile(getOperation(), tensorDescTy.getShape(),
                           tensorDescTy.getSharedLayout(), getWarpUsedHint());
}

// -- AsyncCopyLocalToGlobalOp --
LogicalResult AsyncCopyLocalToGlobalOp::verify() {
  // Verify the source is local memory (shared memory)
  auto srcTy = getSrc().getType();
  if (!isa<gpu::SharedMemorySpaceAttr>(srcTy.getMemorySpace()))
    return emitOpError("source must be in shared memory");

  return verifyBufferAccessPolicy(getOperation(), getCachePolicyAttr(),
                                  getScope(),
                                  triton::CachePolicyOperation::Store);
}

LogicalResult AsyncTDMFusedCopyGlobalToLocalOp::verify() {
  size_t numMembers = getDescs().size();
  if (numMembers < 2 || numMembers > 4)
    return emitOpError("requires 2 to 4 members");

  if (getDests().size() != numMembers)
    return emitOpError(
        "requires the same number of descriptors and destinations");
  if (getWarpUsedHints().size() != numMembers)
    return emitOpError("requires one warp_used_hint per member");

  if (failed(verifyTDMAccessPolicy(getOperation(), getCache(),
                                   getCachePolicyAttr(), getScope(),
                                   triton::CachePolicyOperation::Load)))
    return failure();

  auto firstDescTy = cast<triton::TensorDescType>(getDescs().front().getType());
  unsigned rank = firstDescTy.getShape().size();
  uint32_t hintUnion = 0;
  int numWarps = gpu::lookupNumWarps(*this);
  for (auto [idx, member] :
       llvm::enumerate(llvm::zip(getDescs(), getDests(), getWarpUsedHints()))) {
    auto [desc, dest, hint] = member;
    auto tensorDescTy = cast<triton::TensorDescType>(desc.getType());
    auto smemTy = cast<gpu::MemDescType>(dest.getType());
    if (!smemTy.getMutableMemory())
      return emitOpError("Cannot store into immutable memory");
    if (failed(verifyTDMBuffer(getOperation(), tensorDescTy, smemTy)))
      return failure();
    if (failed(verifyTDMCommonLayout(getOperation(), tensorDescTy, smemTy)))
      return failure();
    if (failed(verifyTDMBlockFitsSharedMemory(getOperation(), tensorDescTy,
                                              smemTy)))
      return failure();
    if (failed(verifyTDMSharedMemoryEncoding(getOperation(), smemTy)))
      return failure();

    if (tensorDescTy.getShape().size() != rank)
      return emitOpError(
          "requires all member descriptors to have the same rank");

    uint32_t hintValue = static_cast<uint32_t>(hint);
    if (failed(validateWarpUsedHint(getOperation(), hintValue, numWarps)))
      return failure();

    if (hintUnion & hintValue)
      return emitOpError("requires pairwise-disjoint warp_used_hint values");
    hintUnion |= hintValue;

    if (failed(verifyPartitionedHintFitsSingleInstruction(
            getOperation(), smemTy, hintValue, idx)))
      return failure();
    if (failed(verifyTDMCopyTile(getOperation(), tensorDescTy.getShape(),
                                 tensorDescTy.getSharedLayout(), hintValue)))
      return failure();
  }

  return success();
}

LogicalResult AsyncTDMCopyLocalToGlobalOp::verify() {
  auto tensorDescTy = getDesc().getType();
  auto smemTy = getSrc().getType();

  // Until store lowering handles rank differences, require one shared memory
  // dimension per descriptor dimension.
  if (tensorDescTy.getShape().size() != smemTy.getRank())
    return emitOpError("TDM store requires the tensor descriptor and shared "
                       "memory source to have the same rank; rank-reducing "
                       "stores are not yet supported");

  if (failed(verifyTDMAccessPolicy(getOperation(), getCache(),
                                   getCachePolicyAttr(), getScope(),
                                   triton::CachePolicyOperation::Store)))
    return failure();

  if (failed(verifyTDMBuffer(getOperation(), tensorDescTy, smemTy)))
    return failure();

  if (failed(verifyTDMCommonLayout(getOperation(), tensorDescTy, smemTy)))
    return failure();

  auto enc = smemTy.getEncoding();
  auto partitionedEnc = llvm::dyn_cast<gpu::PartitionedSharedEncodingAttr>(enc);
  if (partitionedEnc) {
    if (failed(verifyTDMSharedMemoryEncoding(getOperation(), smemTy)))
      return failure();
    enc = partitionedEnc.getPartitionLayout();
  }
  auto paddedEnc = llvm::dyn_cast<gpu::PaddedSharedEncodingAttr>(enc);
  if (!paddedEnc && !llvm::isa<gpu::SwizzledSharedEncodingAttr>(enc))
    return emitOpError("Invalid shared memory layout for TDM");

  auto blockShape = tensorDescTy.getShape();
  if (paddedEnc) {
    // Check if we can apply the padding workaround, see the lowering to LLVM
    // for more details.
    auto intervals = paddedEnc.getIntervals();
    if (intervals.size() != 1)
      return emitOpError("TDM store only supports single interval paddings.");

    SmallVector<int64_t> shapePerCTA;
    if (partitionedEnc) {
      shapePerCTA = triton::gpu::getShapePerCTA(smemTy);
      if (partitionedEnc.getPartitionDim() == shapePerCTA.size() - 1)
        shapePerCTA.back() /= partitionedEnc.getNumLogicalPieces();
    } else {
      shapePerCTA = triton::gpu::getShapePerCTA(paddedEnc, blockShape);
    }
    if (intervals[0] != shapePerCTA.back())
      return emitOpError("TDM store padding is only supported when padding "
                         "interval equals the innermost block dimension (got "
                         "padInterval=")
             << intervals[0] << ", innermost dimension=" << shapePerCTA.back()
             << ")";
  }

  return verifyTDMCopyTile(getOperation(), smemTy.getShape(),
                           smemTy.getEncoding(), std::nullopt,
                           paddedEnc ? paddedEnc.getPaddings()[0] : 0);
}

LogicalResult AsyncTDMScatterOp::verify() {
  auto tensorDescTy = getDesc().getType();
  auto smemTy = getSrc().getType();

  // TDM scatter mode only supports 2D tensors
  auto blockShape = tensorDescTy.getShape();
  if (blockShape.size() != 2)
    return emitOpError("TDM scatter only supports 2D tensors, got ")
           << blockShape.size() << "D";
  if (failed(verifyTDMTileSize(getOperation(), blockShape)))
    return failure();

  if (failed(verifyBufferAccessPolicy(getOperation(), getCachePolicyAttr(),
                                      getScope(),
                                      triton::CachePolicyOperation::Store)))
    return failure();

  auto enc = smemTy.getEncoding();
  if (auto partitionedEnc =
          llvm::dyn_cast<gpu::PartitionedSharedEncodingAttr>(enc)) {
    if (failed(verifyTDMSharedMemoryEncoding(getOperation(), smemTy)))
      return failure();
    if (partitionedEnc.getPartitionDim() != 0)
      return emitOpError("NYI: TDM scatter only supports partitioning along "
                         "rows (partitionDim 0)");
    enc = partitionedEnc.getPartitionLayout();
  }
  if (!llvm::isa<gpu::PaddedSharedEncodingAttr>(enc) &&
      !llvm::isa<gpu::SwizzledSharedEncodingAttr>(enc))
    return emitOpError("Invalid shared memory layout for TDM");

  if (getIntOrFloatOrPtrBitWidth(smemTy.getElementType()) < 8)
    return emitOpError("TDM scatter requires element types of at least 8 bits");

  auto dstRowIndicesType = cast<RankedTensorType>(getDstRowIndices().getType());
  if (dstRowIndicesType.getRank() != 1)
    return emitOpError("dst_row_indices must be a 1D tensor");

  // Element type (i16 or i32) is already verified by ODS constraint
  // TensorOf<[I16, I32]>

  int64_t numIndices = dstRowIndicesType.getShape()[0];
  if (!llvm::isPowerOf2_64(numIndices))
    return emitOpError("dst_row_indices size must be a power of 2, got ")
           << numIndices;

  if (failed(verifyTDMBuffer(getOperation(), tensorDescTy, smemTy, numIndices)))
    return failure();

  if (failed(verifyTDMCommonLayout(getOperation(), tensorDescTy, smemTy,
                                   numIndices)))
    return failure();

  if (auto paddedEnc = llvm::dyn_cast<gpu::PaddedSharedEncodingAttr>(enc)) {
    // Check if we can apply the padding workaround, see the lowering to LLVM
    // for more details.
    auto intervals = paddedEnc.getIntervals();
    if (intervals.size() != 1)
      return emitOpError("TDM scatter only supports single interval paddings.");

    auto shapePerCTA = triton::gpu::getShapePerCTA(smemTy);
    if (intervals[0] != shapePerCTA.back())
      return emitOpError("TDM scatter padding is only supported when padding "
                         "interval equals the innermost block dimension (got "
                         "padInterval=")
             << intervals[0] << ", innermost dimension=" << shapePerCTA.back()
             << ")";
  }

  if (failed(verifyTDMGatherScatterLayout(getOperation(), dstRowIndicesType,
                                          smemTy, "scatter", "source")))
    return failure();

  return success();
}

LogicalResult AsyncTDMGatherOp::verify() {
  auto tensorDescTy = getDesc().getType();
  auto smemTy = getDst().getType();
  if (!smemTy.getMutableMemory())
    return emitOpError("Cannot store into immutable memory");

  // TDM gather mode only supports 2D tensors
  auto blockShape = tensorDescTy.getShape();
  if (blockShape.size() != 2)
    return emitOpError("TDM gather only supports 2D tensors, got ")
           << blockShape.size() << "D";
  if (failed(verifyTDMTileSize(getOperation(), blockShape)))
    return failure();

  if (failed(verifyBufferAccessPolicy(getOperation(), getCachePolicyAttr(),
                                      getScope(),
                                      triton::CachePolicyOperation::Load)))
    return failure();

  auto enc = smemTy.getEncoding();
  if (auto partitionedEnc =
          llvm::dyn_cast<gpu::PartitionedSharedEncodingAttr>(enc)) {
    if (failed(verifyTDMSharedMemoryEncoding(getOperation(), smemTy)))
      return failure();
    if (partitionedEnc.getPartitionDim() != 0)
      return emitOpError("NYI: TDM gather only supports partitioning along "
                         "rows (partitionDim 0)");
    enc = partitionedEnc.getPartitionLayout();
  }
  if (!llvm::isa<gpu::PaddedSharedEncodingAttr>(enc) &&
      !llvm::isa<gpu::SwizzledSharedEncodingAttr>(enc))
    return emitOpError("Invalid shared memory layout for TDM");

  if (getIntOrFloatOrPtrBitWidth(smemTy.getElementType()) < 8)
    return emitOpError("TDM gather requires element types of at least 8 bits");

  auto srcRowIndicesType = cast<RankedTensorType>(getSrcRowIndices().getType());
  if (srcRowIndicesType.getRank() != 1)
    return emitOpError("src_row_indices must be a 1D tensor");

  // Element type (i16 or i32) is already verified by ODS constraint
  // TensorOf<[I16, I32]>

  int64_t numIndices = srcRowIndicesType.getShape()[0];
  if (!llvm::isPowerOf2_64(numIndices))
    return emitOpError("src_row_indices size must be a power of 2, got ")
           << numIndices;

  if (failed(verifyTDMBuffer(getOperation(), tensorDescTy, smemTy, numIndices)))
    return failure();

  if (failed(verifyTDMCommonLayout(getOperation(), tensorDescTy, smemTy,
                                   numIndices)))
    return failure();

  if (auto paddedEnc = llvm::dyn_cast<gpu::PaddedSharedEncodingAttr>(enc)) {
    if (!(paddedEnc.getIntervals().size() == 1 &&
          paddedEnc.getPaddings().size() == 1))
      return emitOpError(
          "TDM gather does not support multiple interval-padding pairs");

    auto shapePerCTA = triton::gpu::getShapePerCTA(smemTy);
    if (shapePerCTA.back() % paddedEnc.getIntervals()[0] != 0)
      return emitOpError(
                 "TDM gather padding interval must divide the innermost "
                 "block dimension (got padInterval=")
             << paddedEnc.getIntervals()[0]
             << ", innermost dimension=" << shapePerCTA.back() << ")";
  }
  if (failed(verifyTDMGatherScatterLayout(getOperation(), srcRowIndicesType,
                                          smemTy, "gather", "destination")))
    return failure();

  return success();
}

LogicalResult ExtractTensorDescriptorFieldsOp::verify() {
  auto descTy = getDesc().getType();
  unsigned rank = descTy.getShape().size();
  if (rank < 1 || rank > 5 || getNumResults() != 2 * rank + 2)
    return emitOpError(
        "expected base, rank bounds, rank strides, and predicate for rank 1-5");
  auto ptrTy = dyn_cast<triton::PointerType>(getResult(0).getType());
  if (!ptrTy || ptrTy.getAddressSpace() != triton::PtrAddrSpace::Global ||
      ptrTy.getPointeeType() != descTy.getSignlessBlockType().getElementType())
    return emitOpError(
        "expected a global pointer to the descriptor element type");
  for (unsigned i = 1; i <= rank; ++i)
    if (!getResult(i).getType().isInteger(32) ||
        !getResult(rank + i).getType().isInteger(64))
      return emitOpError("expected i32 bounds and i64 element strides");
  if (!getResult(2 * rank + 1).getType().isInteger(32))
    return emitOpError("expected an i32 predicate");
  return success();
}

// -- UpdateTensorDescriptorOp --
LogicalResult UpdateTensorDescriptorOp::verify() {
  auto descTy = getDesc().getType();
  if (failed(verifyTDMDescriptor(getOperation(), descTy)))
    return failure();
  size_t rank = descTy.getShape().size();

  if (!getAddOffsets().empty() && getAddOffsets().size() != rank)
    return emitOpError("expected ")
           << rank << " add_offsets to match descriptor rank, got "
           << getAddOffsets().size();

  if (!getSetBounds().empty() && getSetBounds().size() != rank)
    return emitOpError("expected ")
           << rank << " set_bounds to match descriptor rank, got "
           << getSetBounds().size();

  // At least one mutation parameter must be provided -- a no-op update is
  // either a user mistake or should be folded by canonicalizer.
  if (getAddOffsets().empty() && getSetBounds().empty() && !getPred())
    return emitOpError("must provide at least one of add_offsets, set_bounds, "
                       "or pred");

  if (getClampBounds()) {
    if (getAddOffsets().empty())
      return emitOpError("clamp_bounds requires add_offsets");
    if (!getSetBounds().empty())
      return emitOpError("clamp_bounds and set_bounds are mutually exclusive");
  }

  return success();
}

// -- InitBarrierOp --
LogicalResult InitBarrierOp::verify() {
  if (getCount() < 1)
    return emitOpError("count must be greater than or equal to 1");
  return success();
}

TypedValue<gpu::MemDescType> InitBarrierOp::getBarrier() { return getAlloc(); }

// -- WaitBarrierOp --
TypedValue<gpu::MemDescType> WaitBarrierOp::getBarrier() { return getAlloc(); }

// -- ArriveBarrierOp --
LogicalResult ArriveBarrierOp::verify() {
  if (getCount() < 1)
    return emitOpError("count must be greater than or equal to 1");
  return success();
}

TypedValue<gpu::MemDescType> ArriveBarrierOp::getBarrier() {
  return getAlloc();
}

int getTDMPrefetchWidthInElem(Type elementType) {
  // Prefetches 256 bytes into L2
  const int bytesPerPrefetch = 256;
  return (bytesPerPrefetch * 8) / getIntOrFloatOrPtrBitWidth(elementType);
}

SmallVector<int64_t> getTDMPrefetchShape(triton::TensorDescType descType) {
  SmallVector<int64_t> shape(descType.getShape());
  shape.back() = ceil<int64_t>(
      shape.back(), getTDMPrefetchWidthInElem(descType.getElementType()));
  return shape;
}

namespace {

// Return descType's shared cga layout if available; otherwise returns
// broadcasting cga layout
LinearLayout getTDMPrefetchCGALayout(triton::TensorDescType descType,
                                     int numCTAs) {
  MLIRContext *ctx = descType.getContext();
  auto kBlock = StringAttr::get(ctx, "block");
  SmallVector<StringAttr> outDims =
      standardOutDimNames(ctx, descType.getShape().size());
  if (Attribute layout = descType.getSharedLayout()) {
    LinearLayout cga = cast<triton::gpu::LayoutEncodingTrait>(layout)
                           .getCGALayout()
                           .getLinearLayout();
    if (cga.getInDimSize(kBlock) == numCTAs)
      return cga;
  }
  return LinearLayout({{kBlock, {}}}, outDims) *
         LinearLayout::zeros1D(numCTAs, kBlock, outDims.front());
}

// Cooperative issue layout over the prefetch chunks of `descType`.
LinearLayout getCooperativePrefetchLayout(MLIRContext *ctx,
                                          triton::TensorDescType descType,
                                          int numWarps, int numLanes,
                                          int numCTAs) {
  auto kRegister = StringAttr::get(ctx, "register");
  auto kLane = StringAttr::get(ctx, "lane");
  auto kWarp = StringAttr::get(ctx, "warp");
  auto kBlock = StringAttr::get(ctx, "block");
  auto kPeer = StringAttr::get(ctx, "peer");
  LinearLayout cga = getTDMPrefetchCGALayout(descType, numCTAs);

  // The shape per CTA in prefetch chunks. CTAs that split one chunk get
  // zero CGA bases, so they become peers.
  SmallVector<int64_t> shape = getTDMPrefetchShape(descType);
  int rank = shape.size();
  SmallVector<StringAttr> outDims = standardOutDimNames(ctx, rank);
  cga = ensureLayoutNotLargerThan(cga, outDims, shape);
  SmallVector<unsigned> split(cga.getOutDimSizes());
  SmallVector<int64_t> shapePerCTA = triton::gpu::getShapePerCTA(split, shape);

  // Spread the chunks of one CTA over lanes, warps and registers, and give
  // each peer a contiguous part. With fewer chunks than threads, lanes repeat
  // rather than warps.
  LinearLayout flat = LinearLayout::empty();
  for (auto [size, dim] : llvm::reverse(llvm::zip(shapePerCTA, outDims)))
    flat *= LinearLayout::identity1D(size, kRegister, dim);
  auto isZero = [](ArrayRef<int32_t> basis) {
    return llvm::all_of(basis, [](int32_t v) { return v == 0; });
  };
  const auto &cgaBases = cga.getBases().lookup(kBlock);
  int numPeers = 1 << llvm::count_if(cgaBases, isZero);
  int flatSize = flat.getTotalInDimSize();
  int peerTake = std::min(numPeers, flatSize);
  int warpTake = std::min(numWarps, flatSize / peerTake);
  int laneTake = std::min(numLanes, flatSize / peerTake / warpTake);
  LinearLayout issue =
      flat.reshapeIns({{kLane, laneTake},
                       {kWarp, warpTake},
                       {kRegister, flatSize / peerTake / warpTake / laneTake},
                       {kPeer, peerTake}})
          .resizeInDim(kLane, numLanes)
          .resizeInDim(kWarp, numWarps)
          .resizeInDim(kPeer, numPeers)
          .transposeOuts(outDims);

  // Each CTA prefetches within its own CGA tile, and peers split that tile.
  // Keep the CTA order of the descriptor CGA layout.
  LinearLayout peerLayout =
      issue.renameInDim(kPeer, kBlock) * cga.removeZeroBasesAlongDim(kBlock);
  std::vector<std::vector<int32_t>> blockPerm;
  int nextPeer = 0;
  int nextTile = llvm::Log2_32(numPeers);
  for (const auto &basis : cgaBases)
    blockPerm.push_back({1 << (isZero(basis) ? nextPeer++ : nextTile++)});
  LinearLayout toCGAOrder =
      LinearLayout::identity1D(issue.getInDimSize(kRegister), kRegister,
                               kRegister) *
      LinearLayout::identity1D(numLanes, kLane, kLane) *
      LinearLayout::identity1D(numWarps, kWarp, kWarp) *
      LinearLayout({{kBlock, blockPerm}}, {kBlock});
  return toCGAOrder.compose(peerLayout);
}

} // namespace

Attribute getTDMPrefetchIssueEncoding(MLIRContext *ctx,
                                      triton::TensorDescType descType,
                                      int numWarps, int numLanes, int numCTAs) {
  return triton::gpu::LinearEncodingAttr::get(
      ctx,
      getCooperativePrefetchLayout(ctx, descType, numWarps, numLanes, numCTAs));
}

LogicalResult TDMPrefetchOp::verify() {
  if (failed(verifyTDMDescriptor(getOperation(), getDesc().getType())))
    return failure();
  auto blockShape = getDesc().getType().getShape();
  if (failed(verifyTDMTileSize(getOperation(), blockShape)))
    return failure();
  if (getIndices().size() != blockShape.size())
    return emitOpError("requires one index per descriptor dimension");
  return success();
}

// -- TDMPrefetchOp --
// This op optionally returns the prefetch offsets (testing-only). When
// `returnOffsets` is absent, it produces no results. When present, it yields an
// int64 tensor of the prefetch addresses relative to the tensor base. The
// tensor shape is:
//   [num_programs, block_shape[:-1], block_shape[-1] / elements_per_prefetch]
// i.e., the last dimension is scaled by how many elements fit in one 256-byte
// prefetch. Values are the byte offsets added to the base pointer for each
// prefetch instruction.
LogicalResult TDMPrefetchOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, ValueRange operands,
    DictionaryAttr attributes, PropertyRef properties, RegionRange regions,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  TDMPrefetchOp::Adaptor ad(operands, attributes, properties, regions);

  // If returnOffsets is not set the op will not return any results
  if (!ad.getReturnOffsets().has_value()) {
    return success();
  }

  auto descType = cast<triton::TensorDescType>(ad.getDesc().getType());

  // Lookup the module to get the number of threads per warp, number of warps
  // and number of CTAs
  ModuleOp mod;
  for (auto operand : operands) {
    if (auto op = operand.getDefiningOp()) {
      mod = op->getParentOfType<ModuleOp>();
      break;
    } else if (auto blockArg = dyn_cast<BlockArgument>(operand)) {
      auto parentOp = blockArg.getOwner()->getParentOp();
      if (parentOp) {
        mod = parentOp->getParentOfType<ModuleOp>();
        break;
      }
    }
  }
  assert(mod);

  auto threadsPerWarp = triton::gpu::TritonGPUDialect::getThreadsPerWarp(mod);
  auto numWarps = triton::gpu::lookupNumWarps(mod);
  auto numCTAs = triton::gpu::TritonGPUDialect::getNumCTAs(mod);

  auto enc = getTDMPrefetchIssueEncoding(context, descType, numWarps,
                                         threadsPerWarp, numCTAs);
  IntegerType i64Type = IntegerType::get(context, 64);
  auto tensorTy =
      RankedTensorType::get(getTDMPrefetchShape(descType), i64Type, enc);

  inferredReturnTypes.push_back(tensorTy);

  return success();
}

// -- ClusterBarrierArriveOp --
LogicalResult ClusterBarrierArriveOp::verify() {
  int numCTAs = triton::gpu::lookupNumCTAs(getOperation());
  if (numCTAs <= 1)
    return emitOpError("requires ttg.num-ctas > 1");
  return success();
}

// -- ClusterBarrierWaitOp --
LogicalResult ClusterBarrierWaitOp::verify() {
  int numCTAs = triton::gpu::lookupNumCTAs(getOperation());
  if (numCTAs <= 1)
    return emitOpError("requires ttg.num-ctas > 1");
  return success();
}

// -- PredicatedOpInterface implementations --

Value GlobalReduceOp::getPredicateOperand() { return getMask(); }
void GlobalReduceOp::setPredicateOperand(Value pred) {
  getMaskMutable().assign(pred);
}
Type GlobalReduceOp::getPredicateOperandTypeLike() {
  return getVal().getType();
}

Value BufferLoadOp::getPredicateOperand() { return getMask(); }
void BufferLoadOp::setPredicateOperand(Value pred) {
  getMaskMutable().assign(pred);
}
Type BufferLoadOp::getPredicateOperandTypeLike() {
  return getOffsets().getType();
}

Value BufferLoadToLocalOp::getPredicateOperand() { return getMask(); }
void BufferLoadToLocalOp::setPredicateOperand(Value pred) {
  getMaskMutable().assign(pred);
}
Type BufferLoadToLocalOp::getPredicateOperandTypeLike() {
  return getOffsets().getType();
}

Value BufferAtomicRMWOp::getPredicateOperand() { return getMask(); }
void BufferAtomicRMWOp::setPredicateOperand(Value pred) {
  getMaskMutable().assign(pred);
}
Type BufferAtomicRMWOp::getPredicateOperandTypeLike() {
  return getOffsets().getType();
}

Value BufferStoreOp::getPredicateOperand() { return getMask(); }
void BufferStoreOp::setPredicateOperand(Value pred) {
  getMaskMutable().assign(pred);
}
Type BufferStoreOp::getPredicateOperandTypeLike() {
  return getOffsets().getType();
}

Value AsyncCopyLocalToGlobalOp::getPredicateOperand() { return getMask(); }
void AsyncCopyLocalToGlobalOp::setPredicateOperand(Value pred) {
  getMaskMutable().assign(pred);
}
Type AsyncCopyLocalToGlobalOp::getPredicateOperandTypeLike() {
  return getDst().getType();
}

Value TDMPrefetchOp::getPredicateOperand() { return getPred(); }
void TDMPrefetchOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}
Type TDMPrefetchOp::getPredicateOperandTypeLike() {
  return IntegerType::get(getContext(), 1);
}

} // namespace mlir::triton::amdgpu
