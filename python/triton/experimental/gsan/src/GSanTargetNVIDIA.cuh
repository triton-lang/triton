#pragma once

// NVIDIA target primitives for the GSan device runtime (CUDA device code).
// Included by GSanLibrary.cu after assert_msg is defined.

#include "GSan.h"
#include "TensorDesc.cuh"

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

// Lanes are independently scheduled and may spin on each other's locks, so
// load/store checks lock per lane.
static constexpr bool kWaveCooperativeTensorAccess = false;

// Whether the shared descriptor checks in GSanLibrary.cu use the async-proxy
// clock. TMA accesses run in the async proxy and need a proxy fence to observe
// earlier generic accesses of the same CTA.
static constexpr bool kDescAccessIsAsyncProxy = true;

// Descriptor accesses pass TMA tensor maps.
GSAN_DEVICE TensorDescInfo decodeTensorDesc(const void *descriptor, int rank,
                                            int bytesPerElem) {
  return decodeTMADesc(descriptor, rank, bytesPerElem);
}

GSAN_DEVICE uint64_t ballot(bool predicate) {
  return __nvvm_vote_ballot_sync(~0u, predicate);
}

// Short pause before retrying contended locks.
GSAN_DEVICE void backoff() { __nvvm_nanosleep(32); }

GSAN_DEVICE uint32_t getLaneId() { return __nvvm_read_ptx_sreg_laneid(); }

GSAN_DEVICE uint32_t getSmId() { return __nvvm_read_ptx_sreg_smid(); }

// Each SM is a fixed identity, so blocks need no entry or exit handshake.
GSAN_DEVICE void acquireBlockIdentity(GlobalState *globals, uint32_t threadIdx,
                                      uint32_t numThreads, uint32_t barrierId,
                                      Location loc) {}

GSAN_DEVICE void releaseBlockIdentity(GlobalState *globals,
                                      uint32_t threadIdx) {}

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

// Lanes of a warp make independent forward progress, so per-lane locking is
// safe as is.
template <typename F> GSAN_DEVICE void forEachLaneSerially(F &&f) { f(); }

} // namespace
} // namespace gsan
