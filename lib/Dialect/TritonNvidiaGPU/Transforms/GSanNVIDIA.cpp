#include "triton/Dialect/TritonInstrument/Transforms/GSanInstrumentHooks.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/Passes.h"

namespace mlir::triton::nvidia_gpu {

namespace {

class NVIDIAGSanInstrumentHooks : public instrument::GSanInstrumentHooks {
public:
  bool clusterBarriersAcquire() const override { return true; }

  void createClusterBarrier(OpBuilder &builder, Location loc,
                            bool relaxed) const override {
    ClusterBarrierOp::create(builder, loc, relaxed);
  }
};

} // namespace

void registerGSanNVIDIAHooks() {
  instrument::registerGSanInstrumentHooks(
      "nvidia", [] { return std::make_unique<NVIDIAGSanInstrumentHooks>(); });
}

} // namespace mlir::triton::nvidia_gpu
