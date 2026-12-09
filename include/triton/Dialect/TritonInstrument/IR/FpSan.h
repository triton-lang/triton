#ifndef TRITON_DIALECT_TRITONINSTRUMENT_IR_FPSAN_H
#define TRITON_DIALECT_TRITONINSTRUMENT_IR_FPSAN_H

#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace mlir::triton::instrument {

// On SM103, three exact fp16 products are faster than four integer MMAs.
// Use the same choice when tiling K and when lowering each tile.
inline bool preferFpSanHalfProducts(ModuleOp module) {
  auto target = module->getAttrOfType<StringAttr>(gpu::AttrTargetName);
  return target && target.getValue() == "cuda:103";
}

} // namespace mlir::triton::instrument

#endif
