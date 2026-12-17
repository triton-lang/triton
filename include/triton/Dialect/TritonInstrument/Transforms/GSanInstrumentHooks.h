#ifndef TRITONINSTRUMENT_GSAN_INSTRUMENT_HOOKS_H
#define TRITONINSTRUMENT_GSAN_INSTRUMENT_HOOKS_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectRegistry.h"
#include "llvm/ADT/StringRef.h"
#include <functional>
#include <memory>

namespace mlir::triton::instrument {

// Target-specific pieces of the GlobalSanitizer instrumentation pass. Backends
// register an implementation under a key, which the pass's `target` option
// selects. The GSan lowering to LLVM has its own hooks (GSanTargetHooks).
class GSanInstrumentHooks {
public:
  virtual ~GSanInstrumentHooks() = default;

  // Register the dialects of the operations these hooks create.
  virtual void getDependentDialects(DialectRegistry &registry) const {}

  // Whether a cluster barrier makes every CTA acquire the writes that the
  // other CTAs released before it. If not, GSan has only the CTAs that issue
  // a multi-CTA release atomic acquire the other CTAs' clocks before it.
  virtual bool clusterBarriersAcquire() const = 0;

  // Create a barrier that every thread of every CTA in the cluster joins. The
  // GSan runtime orders its own state with device-scope atomics, so GSan only
  // needs these barriers to synchronize execution. `relaxed` selects an
  // execution-only form on targets whose cluster barriers also order memory.
  virtual void createClusterBarrier(OpBuilder &builder, Location loc,
                                    bool relaxed) const = 0;
};

using GSanInstrumentHooksFactory =
    std::function<std::unique_ptr<GSanInstrumentHooks>()>;
void registerGSanInstrumentHooks(llvm::StringRef key,
                                 GSanInstrumentHooksFactory factory);
std::unique_ptr<GSanInstrumentHooks>
createGSanInstrumentHooks(llvm::StringRef key);

} // namespace mlir::triton::instrument

#endif // TRITONINSTRUMENT_GSAN_INSTRUMENT_HOOKS_H
