#include "Dialect/NVGPU/IR/Dialect.h"
#include "PatternTritonGPUOpToLLVM.h"
#include "TritonNVIDIAGPUToLLVM/Passes.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/GPUToNVVM/GPUToNVVMPass.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Conversion/TritonGPUToLLVM/Passes.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/TypeConverter.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Value.h"

namespace mlir::triton {
#define GEN_PASS_DEF_CONVERTTRITONGPUTOLLVM
#include "TritonNVIDIAGPUToLLVM/Passes.h.inc"
} // namespace mlir::triton

using namespace mlir;
using namespace mlir::triton::NVIDIA;

namespace {

class NvidiaLLVMConversionTarget : public ConversionTarget {
public:
  explicit NvidiaLLVMConversionTarget(MLIRContext &ctx)
      : ConversionTarget(ctx) {
    // This base is shared by scoped partial conversions, so only list IR that
    // is valid throughout every phase of this pass.
    addLegalDialect<LLVM::LLVMDialect>();
    addLegalDialect<NVVM::NVVMDialect>();
    addLegalOp<ModuleOp, UnrealizedConversionCastOp>();
  }
};

class TritonLLVMConversionTarget : public NvidiaLLVMConversionTarget {
public:
  explicit TritonLLVMConversionTarget(MLIRContext &ctx)
      : NvidiaLLVMConversionTarget(ctx) {
    // CF is lowered after the axis-info-dependent patterns have finished.
    addLegalDialect<cf::ControlFlowDialect>();
    // The custom NVGPU dialect is LLVM-level IR lowered by a subsequent pass.
    addLegalDialect<triton::nvgpu::NVGPUDialect>();

    // Leave extension dialects (e.g., proton) unclassified so partial
    // conversion can preserve them for their own downstream lowering passes.
    addIllegalDialect<triton::TritonDialect, triton::gpu::TritonGPUDialect,
                      triton::nvidia_gpu::TritonNvidiaGPUDialect,
                      triton::instrument::TritonInstrumentDialect,
                      mlir::gpu::GPUDialect>();

    // Warp specialization and warp ID are lowered by subsequent passes.
    addLegalOp<triton::gpu::WarpIdOp, triton::gpu::WarpSpecializeOp,
               triton::gpu::WarpYieldOp,
               triton::gpu::WarpSpecializePartitionsOp,
               triton::gpu::WarpReturnOp>();
    // Preserve scope ancestry until memory lowering has finished.
    addLegalOp<triton::gpu::WarpScopeOp, triton::gpu::WarpScopeYieldOp>();
  }
};

// Memory lowering no longer needs scope ownership. Inline the CFG directly,
// forwarding yields through continuation block arguments.
void inlineWarpScopes(ModuleOp mod) {
  llvm::SmallVector<triton::gpu::WarpScopeOp> scopes;
  mod.walk<WalkOrder::PostOrder>(
      [&](triton::gpu::WarpScopeOp scope) { scopes.push_back(scope); });

  // Splitting blocks invalidates the walk's sibling iterators.
  IRRewriter rewriter(mod.getContext());
  for (auto scope : scopes) {
    Block *before = scope->getBlock();
    Block *after = rewriter.splitBlock(before, Block::iterator(scope));
    for (Type type : scope.getResultTypes())
      after->addArgument(type, scope.getLoc());

    for (Block &block : scope.getBody()) {
      if (auto yield =
              dyn_cast<triton::gpu::WarpScopeYieldOp>(block.getTerminator())) {
        rewriter.setInsertionPoint(yield);
        rewriter.replaceOpWithNewOp<cf::BranchOp>(yield, after,
                                                  yield.getValues());
      }
    }
    rewriter.mergeBlocks(&scope.getBody().front(), before);
    rewriter.inlineRegionBefore(scope.getBody(), after);
    rewriter.replaceOp(scope, after->getArguments());
  }
}

void createSharedMemoryGlobal(ModuleOp mod, LLVMTypeConverter &typeConverter) {
  OpBuilder builder(mod.getBodyRegion());
  Type elemTy = typeConverter.convertType(builder.getIntegerType(8));
  // A zero-sized array with external linkage represents dynamic shared memory.
  // Request 16-byte alignment because 4xi32 is the widest supported access.
  auto arrayTy = LLVM::LLVMArrayType::get(elemTy, 0);
  LLVM::GlobalOp::create(
      builder, mod.getLoc(), arrayTy, /*isConstant=*/false,
      LLVM::Linkage::External, "global_smem", /*value=*/Attribute(),
      /*alignment=*/16, static_cast<unsigned>(NVVM::NVVMMemorySpace::Shared));
}

void propagatePointerAlignment(ModuleOp mod) {
  Builder builder(mod.getContext());
  mod.walk([&](LLVM::LLVMFuncOp funcOp) {
    for (unsigned i = 0; i < funcOp.getNumArguments(); ++i) {
      // Only original Triton pointers carry this attribute, not descriptors.
      if (!funcOp.getArgAttr(i, "tt.pointee_type"))
        continue;
      auto attr = funcOp.getArgAttrOfType<IntegerAttr>(i, "tt.divisibility");
      if (!attr)
        continue;
      auto alignment = attr.getValue().getZExtValue();
      // AxisInfo gives poison pointer arguments a maximal divisor.
      if (alignment == 1 || alignment > llvm::Value::MaximumAlignment)
        continue;
      auto alignName = LLVM::LLVMDialect::getAlignAttrName();
      auto existing = funcOp.getArgAttrOfType<IntegerAttr>(i, alignName);
      if (!existing || existing.getValue().ult(alignment))
        funcOp.setArgAttr(i, alignName, builder.getI64IntegerAttr(alignment));
    }
  });
}

struct ConvertTritonGPUToLLVM
    : public triton::impl::ConvertTritonGPUToLLVMBase<ConvertTritonGPUToLLVM> {
  using ConvertTritonGPUToLLVMBase::ConvertTritonGPUToLLVMBase;

  ConvertTritonGPUToLLVM(int32_t computeCapability)
      : ConvertTritonGPUToLLVMBase({computeCapability}) {}
  ConvertTritonGPUToLLVM(int32_t computeCapability, int32_t ptxVersion,
                         bool conSan)
      : ConvertTritonGPUToLLVMBase({computeCapability, ptxVersion, conSan}) {}
  void runOnOperation() override;

private:
  LogicalResult lowerFunctions(ModuleOp mod, LLVMTypeConverter &typeConverter,
                               TargetInfo &targetInfo);
  void populateConversionPatterns(LLVMTypeConverter &typeConverter,
                                  RewritePatternSet &patterns,
                                  ModuleAxisInfoAnalysis &axisInfoAnalysis,
                                  TargetInfo &targetInfo);
  LogicalResult lowerTritonGPUOps(ModuleOp mod,
                                  LLVMTypeConverter &typeConverter,
                                  TargetInfo &targetInfo);
  LogicalResult lowerControlFlow(ModuleOp mod,
                                 LLVMTypeConverter &typeConverter);
  void finalizeModule(ModuleOp mod);
};

void ConvertTritonGPUToLLVM::runOnOperation() {
  MLIRContext *context = &getContext();
  ModuleOp mod = getOperation();
  TargetInfo targetInfo(computeCapability, ptxVersion);

  mlir::LowerToLLVMOptions option(context);
  option.overrideIndexBitwidth(32);
  TritonGPUToLLVMTypeConverter typeConverter(context, option, targetInfo);

  if (failed(lowerFunctions(mod, typeConverter, targetInfo))) {
    signalPassFailure();
    return;
  }

  // The shared-memory global must exist before call and return conversion so
  // those patterns can resolve each function's shared-memory base address.
  createSharedMemoryGlobal(mod, typeConverter);

  // CF was kept while ModuleAxisInfoAnalysis was in use.
  // Lower it after all axis-info-dependent patterns have finished.
  if (failed(lowerTritonGPUOps(mod, typeConverter, targetInfo)) ||
      failed(lowerControlFlow(mod, typeConverter))) {
    signalPassFailure();
    return;
  }

  finalizeModule(mod);

  // Fold temporary aggregate packing before the pass-boundary verifier walks
  // these large struct types. The normal verifier still checks the cleaned IR.
  RewritePatternSet patterns(mod.getContext());
  LLVM::InsertValueOp::getCanonicalizationPatterns(patterns, mod.getContext());
  GreedyRewriteConfig config;
  config.setUseTopDownTraversal(true);
  if (conSan)
    config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Normal);
  (void)applyPatternsGreedily(mod, std::move(patterns), config);
}

LogicalResult ConvertTritonGPUToLLVM::lowerFunctions(
    ModuleOp mod, LLVMTypeConverter &typeConverter, TargetInfo &targetInfo) {
  NvidiaLLVMConversionTarget target(*mod.getContext());
  target.addIllegalOp<triton::FuncOp>();
  RewritePatternSet patterns(mod.getContext());
  mlir::triton::populateFuncOpConversionPattern(
      typeConverter, patterns, targetInfo, patternBenefitDefault);
  return applyPartialConversion(mod, target, std::move(patterns));
}

void ConvertTritonGPUToLLVM::populateConversionPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    ModuleAxisInfoAnalysis &axisInfoAnalysis, TargetInfo &targetInfo) {
  const int benefit = patternBenefitPrioritizeOverLLVMConversions;
  mlir::triton::NVIDIA::populateConvertLayoutOpToLLVMPatterns(
      typeConverter, targetInfo, patterns, benefit);
  mlir::triton::NVIDIA::populateTensorMemorySubviewOpToLLVMPattern(
      typeConverter, patterns, patternBenefitNvidiaTensorCoreSubviewPattern);
  mlir::triton::NVIDIA::populateTMAToLLVMPatterns(
      typeConverter, targetInfo, axisInfoAnalysis, patterns, benefit);
  populateFPSanDotToLLVMPatterns(typeConverter, patterns, benefit);
  populateDotOpToLLVMPatterns(typeConverter, patterns, computeCapability,
                              benefit);
  populateElementwiseOpToLLVMPatterns(typeConverter, patterns, axisInfoAnalysis,
                                      computeCapability, targetInfo, benefit);
  populateClampFOpToLLVMPattern(typeConverter, patterns, axisInfoAnalysis,
                                computeCapability,
                                patternBenefitClampOptimizedPattern);
  populateLoadStoreOpToLLVMPatterns(typeConverter, targetInfo,
                                    computeCapability, patterns,
                                    axisInfoAnalysis, benefit);
  mlir::triton::populateReduceOpToLLVMPatterns(typeConverter, patterns,
                                               targetInfo, benefit);
  mlir::triton::populateScanOpToLLVMPatterns(typeConverter, patterns,
                                             targetInfo, benefit);
  mlir::triton::populateGatherOpToLLVMPatterns(typeConverter, patterns,
                                               targetInfo, benefit);
  populateBarrierOpToLLVMPatterns(typeConverter, patterns, benefit, targetInfo);
  populateClusterOpsToLLVMPatterns(typeConverter, patterns, benefit,
                                   targetInfo);
  mlir::triton::populateHistogramOpToLLVMPatterns(typeConverter, patterns,
                                                  targetInfo, benefit);
  mlir::triton::populatePrintOpToLLVMPattern(typeConverter, patterns,
                                             targetInfo, benefit);
  mlir::triton::populateControlFlowOpToLLVMPattern(typeConverter, patterns,
                                                   targetInfo, benefit);
  mlir::triton::NVIDIA::populateSPMDOpToLLVMPattern(typeConverter, patterns,
                                                    benefit);
  mlir::triton::populateSPMDOpToLLVMPattern(typeConverter, patterns, targetInfo,
                                            benefit);
  // TODO(thomas): this should probably be done in a separate step to not
  // interfere with our own lowering of arith ops. Add arith/math's patterns
  // to help convert scalar expression to LLVM.
  mlir::arith::populateCeilFloorDivExpandOpsPatterns(patterns);
  mlir::arith::populateArithToLLVMConversionPatterns(typeConverter, patterns);
  mlir::populateMathToLLVMConversionPatterns(typeConverter, patterns);
  mlir::populateGpuToNVVMConversionPatterns(typeConverter, patterns);
  mlir::ub::populateUBToLLVMConversionPatterns(typeConverter, patterns);
  mlir::triton::populateViewOpToLLVMPatterns(typeConverter, patterns, benefit);
  mlir::triton::populateAssertOpToLLVMPattern(typeConverter, patterns,
                                              targetInfo, benefit);
  mlir::triton::NVIDIA::populateMemoryOpToLLVMPatterns(
      typeConverter, targetInfo, patterns, axisInfoAnalysis, benefit);
  mlir::triton::NVIDIA::populateTensorMemoryOpToLLVMPattern(typeConverter,
                                                            patterns, benefit);
  mlir::triton::populateMakeRangeOpToLLVMPattern(typeConverter, targetInfo,
                                                 patterns, benefit);
  mlir::triton::NVIDIA::populateTCGen5MMAOpToLLVMPattern(
      typeConverter, patterns, benefit, targetInfo);
  mlir::triton::NVIDIA::populateFp4ToFpToLLVMPatterns(typeConverter, patterns,
                                                      targetInfo, benefit);
  mlir::triton::populateInstrumentationToLLVMPatterns(typeConverter, patterns,
                                                      targetInfo);
  // Keep this bitwise. Floating-point abs/copy-sign can change NaN payloads.
  auto copySign = [](ConversionPatternRewriter &rw, Location loc, Value bits,
                     Value sign) -> Value {
    // lop3(a, mask, b, 0xb8) selects b where mask is set and a elsewhere.
    return LLVM::InlineAsmOp::create(
               rw, loc, rw.getI32Type(), ValueRange{bits, sign},
               "lop3.b32 $0, $1, 0x80000000, $2, 0xb8;", "=r,r,r", false, false,
               LLVM::TailCallKind::None, false,
               LLVM::AsmDialectAttr::get(rw.getContext(),
                                         LLVM::AsmDialect::AD_ATT),
               ArrayAttr())
        .getResult(0);
  };
  mlir::triton::populateFpSanToLLVMPatterns(
      typeConverter, patterns, {copySign, /*packNarrowPayloads=*/true});
}

LogicalResult ConvertTritonGPUToLLVM::lowerTritonGPUOps(
    ModuleOp mod, LLVMTypeConverter &typeConverter, TargetInfo &targetInfo) {
  ModuleAxisInfoAnalysis axisInfoAnalysis(mod);
  // Infer all call sites before turning divisibility into an LLVM contract.
  propagatePointerAlignment(mod);
  RewritePatternSet patterns(mod.getContext());
  populateConversionPatterns(typeConverter, patterns, axisInfoAnalysis,
                             targetInfo);
  // The GSan patterns refer to the hooks until the conversion is applied.
  auto gsanHooks = NVIDIA::createGSanTargetHooks(targetInfo);
  mlir::triton::populateGSanToLLVMPatterns(
      typeConverter, patterns, axisInfoAnalysis, targetInfo, *gsanHooks);
  TritonLLVMConversionTarget target(*mod.getContext());
  return applyPartialConversion(mod, target, std::move(patterns));
}

LogicalResult
ConvertTritonGPUToLLVM::lowerControlFlow(ModuleOp mod,
                                         LLVMTypeConverter &typeConverter) {
  inlineWarpScopes(mod);
  MLIRContext *context = mod.getContext();
  NvidiaLLVMConversionTarget target(*context);
  target.addIllegalDialect<cf::ControlFlowDialect>();
  RewritePatternSet patterns(context);
  mlir::cf::populateControlFlowToLLVMConversionPatterns(typeConverter,
                                                        patterns);
  return applyPartialConversion(mod, target, std::move(patterns));
}

void ConvertTritonGPUToLLVM::finalizeModule(ModuleOp mod) {
  // Fold CTAId when there is only one CTA.
  if (triton::gpu::TritonGPUDialect::getNumCTAs(mod) == 1) {
    mod.walk([](triton::nvgpu::ClusterCTAIdOp id) {
      OpBuilder builder(id);
      Value zero = LLVM::createConstantI32(id->getLoc(), builder, 0);
      id.replaceAllUsesWith(zero);
    });
  }

  fixUpLoopAnnotation(mod);
  // Ensure warp-group code is isolated from above.
  makeAllWarpGroupsIsolatedFromAbove(mod);
}

} // anonymous namespace

namespace mlir::triton {

std::unique_ptr<OperationPass<ModuleOp>> createConvertTritonGPUToLLVMPass() {
  return std::make_unique<ConvertTritonGPUToLLVM>();
}
std::unique_ptr<OperationPass<ModuleOp>>
createConvertTritonGPUToLLVMPass(int32_t computeCapability) {
  return std::make_unique<ConvertTritonGPUToLLVM>(computeCapability);
}
std::unique_ptr<OperationPass<ModuleOp>>
createConvertTritonGPUToLLVMPass(int32_t computeCapability, int32_t ptxVersion,
                                 bool conSan) {
  return std::make_unique<ConvertTritonGPUToLLVM>(computeCapability, ptxVersion,
                                                  conSan);
}

} // namespace mlir::triton
