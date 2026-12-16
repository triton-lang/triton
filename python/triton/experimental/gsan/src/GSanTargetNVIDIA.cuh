#pragma once

// NVIDIA target primitives for the GSan device runtime (CUDA device code).
// Included by GSanLibrary.cu after assert_msg is defined.

#include "GSan.h"

extern "C" GSAN_DEVICE void __assertfail(const char *assertion,
                                         const char *file, unsigned line,
                                         const char *function,
                                         __SIZE_TYPE__ charSize);

static GSAN_DEVICE inline void __assert_fail(const char *assertion,
                                             const char *file, unsigned line,
                                             const char *function) {
  __assertfail(assertion, file, line, function, sizeof(char));
}

namespace gsan {
namespace {

static constexpr uint32_t kWaveSize = 32;

GSAN_DEVICE uint32_t getLaneId() { return __nvvm_read_ptx_sreg_laneid(); }

GSAN_DEVICE uint32_t getSmId() { return __nvvm_read_ptx_sreg_smid(); }

GSAN_DEVICE void syncThreads(uint32_t barrierId, uint32_t numThreads) {
  asm volatile("barrier.sync %0, %1;"
               :
               : "r"(barrierId), "r"(numThreads)
               : "memory");
}

GSAN_DEVICE void atomicMaxRelaxedGpu(uint32_t *ptr, uint32_t value) {
  asm volatile("red.relaxed.gpu.max.u32 [%0], %1;"
               :
               : "l"(ptr), "r"(value)
               : "memory");
}

} // namespace
} // namespace gsan
