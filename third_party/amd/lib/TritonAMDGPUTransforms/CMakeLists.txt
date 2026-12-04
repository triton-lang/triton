add_triton_library(TritonAMDGPUTransforms
  AccelerateAMDMatmul.cpp
  BlockPingpong.cpp
  CanonicalizePointers.cpp
  CoalesceAsyncCopy.cpp
  ConSanAMD.cpp
  ConvertToBufferOps.cpp
  ConvertToTensorOps.cpp
  OptimizeBufferOpPtr.cpp
  OptimizeDescriptorEncoding.cpp
  OptimizeEpilogue.cpp
  OptimizeDotOperands.cpp
  HoistLayoutConversions.cpp
  SinkLayoutConversions.cpp
  PrepareIfCombining.cpp
  Pipeliner/Pipeline.cpp
  Pipeliner/ScheduleLoops.cpp
  Pipeliner/LowerLoops.cpp
  Pipeliner/LDSEncoding.cpp
  Pipeliner/StreamOps.cpp
  Pipeliner/TDMStoresPipeline.cpp
  MfmaGroup.cpp
  WmmaGroup.cpp
  InThreadTranspose.cpp
  FoldTrueCmpIOp.cpp
  FpSanitizer.cpp
  GSanBufferAccess.cpp
  GSanInstrumentBufferOps.cpp
  GSanInstrumentDirectAsync.cpp
  GSanRejectUnsupported.cpp
  GSanInstrumentTDM.cpp
  UpdateAsyncWaitCount.cpp
  Utility.cpp
  WarpPipeliner.cpp

  DEPENDS
  TritonAMDGPUIR
  TritonAMDGPUTransformsIncGen
  TritonGPUIR
  TritonAMDUtils
  TritonAMDAnalysis
  TritonInstrumentTransforms
  TritonInstrumentIR

  LINK_LIBS PUBLIC
  TritonAMDUtils
)

target_include_directories(TritonAMDGPUTransforms PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_include_directories(TritonAMDGPUTransforms PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/../../include)
