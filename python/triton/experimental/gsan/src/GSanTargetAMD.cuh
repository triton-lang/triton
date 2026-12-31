#pragma once

// AMD target primitives for the GSan device runtime (freestanding amdgcn C++).
// Included by GSanLibrary.cu after assert_msg is defined.

#include "GSan.h"
#include "Hash.cuh"
#include "TensorDesc.cuh"

extern "C" {
GSAN_DEVICE __UINT64_TYPE__ __ockl_fprintf_stderr_begin();
GSAN_DEVICE __UINT64_TYPE__
__ockl_printf_append_string_n(__UINT64_TYPE__ msgDesc, const char *data,
                              __UINT64_TYPE__ length, __UINT32_TYPE__ isLast);
GSAN_DEVICE __UINT64_TYPE__ __ockl_printf_append_args(
    __UINT64_TYPE__ msgDesc, __UINT32_TYPE__ numArgs, __UINT64_TYPE__ value0,
    __UINT64_TYPE__ value1, __UINT64_TYPE__ value2, __UINT64_TYPE__ value3,
    __UINT64_TYPE__ value4, __UINT64_TYPE__ value5, __UINT64_TYPE__ value6,
    __UINT32_TYPE__ isLast);
// Generic bitcode calls target-specific intrinsics directly.
GSAN_DEVICE __UINT64_TYPE__ gsanDispatchId() __asm("llvm.amdgcn.dispatch.id");
GSAN_DEVICE __UINT64_TYPE__
    gsanRealtimeMessage(__UINT32_TYPE__) __asm("llvm.amdgcn.s.sendmsg.rtn.i64");
}

static GSAN_DEVICE __UINT64_TYPE__ gsanRealtime() {
  return gsanRealtimeMessage(131); // MSG_RTN_GET_REALTIME
}

static GSAN_DEVICE __UINT64_TYPE__ gsanStrlenWithNul(const char *s) {
  __UINT64_TYPE__ n = 0;
  while (s[n] != '\0')
    ++n;
  return n + 1;
}

static GSAN_DEVICE inline __UINT32_TYPE__ gsanLaneId() {
  return __builtin_amdgcn_mbcnt_lo(~0u, 0u);
}

// Kept out of line so the hostcall code is not duplicated at every check.
__attribute__((noinline, cold)) static GSAN_DEVICE void
gsanPrintAssert(const char *assertion, const char *file, unsigned line) {
  const char *fmt = "GSan device assertion failed: '%s' at %s:%u\n";
  auto desc = __ockl_fprintf_stderr_begin();
  desc = __ockl_printf_append_string_n(desc, fmt, gsanStrlenWithNul(fmt), 0);
  desc = __ockl_printf_append_string_n(desc, assertion,
                                       gsanStrlenWithNul(assertion), 0);
  desc = __ockl_printf_append_string_n(desc, file, gsanStrlenWithNul(file), 0);
  __ockl_printf_append_args(desc, 1, line, 0, 0, 0, 0, 0, 0, 1);
}

// Print the failure once per wave (lowest active lane) via hostcall, then
// trap. The trap aborts the process (HSA exception), so a failure is fatal.
// Use s_trap 2, not __builtin_trap: noreturn lets StructurizeCFG sink the trap
// past waterfall convergence points, which can hang.
static GSAN_DEVICE void __assert_fail(const char *assertion, const char *file,
                                      unsigned line, const char *function) {
  (void)function;
  __UINT64_TYPE__ exec = __builtin_amdgcn_read_exec();
  if (gsanLaneId() == static_cast<__UINT32_TYPE__>(__builtin_ctzll(exec)))
    gsanPrintAssert(assertion, file, line);
  __asm__ volatile("s_trap 2" ::: "memory");
}

namespace gsan {
namespace {

static constexpr uint32_t kWaveSize = 32;

// Lanes of a wave cannot spin on a lock held by another lane of the same wave,
// so load/store checks use tensorAccessCooperative.
static constexpr bool kWaveCooperativeTensorAccess = true;

// Every target defines kDescAccessIsAsyncProxy for the shared descriptor
// checks in GSanLibrary.cu. AMD has no async proxy: TDM accesses need no proxy
// fence to observe earlier generic accesses, so they use the generic clock.
static constexpr bool kDescAccessIsAsyncProxy = false;

// Descriptor accesses pass native TDM descriptors.
GSAN_DEVICE TDMDescInfo decodeTensorDesc(const void *descriptor, int rank,
                                         int bytesPerElem) {
  return decodeTDMDesc(descriptor, rank, bytesPerElem);
}

GSAN_DEVICE uint64_t ballot(bool predicate) {
  return __builtin_amdgcn_ballot_w32(predicate);
}

// Short pause before retrying contended locks.
GSAN_DEVICE void backoff() { __builtin_amdgcn_s_sleep(1); }

GSAN_DEVICE uint32_t getLaneId() { return gsanLaneId(); }

// Whole-workgroup barrier. The agent-scope fences publish every wave's block
// state writes device-wide, since the slot's next owner may run on another XCD.
GSAN_DEVICE void syncThreads(uint32_t barrierId, uint32_t numThreads) {
  (void)barrierId;
  (void)numThreads;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

GSAN_DEVICE void atomicMaxRelaxedGpu(uint32_t *ptr, uint32_t value) {
  __scoped_atomic_fetch_max(ptr, value, __ATOMIC_RELAXED,
                            __MEMORY_SCOPE_DEVICE);
}

// Run f() for every active lane, one lane at a time (a "waterfall"), for entry
// points that take blocking per-lane locks (see the GSanLibrary.cu header).
// The running lane is chosen from a ballot, so it is wave-uniform.
template <typename F> GSAN_DEVICE void forEachLaneSerially(F &&f) {
  uint32_t laneId = getLaneId();
  bool pending = true;
  while (true) {
    uint64_t mask = ballot(pending);
    if (mask == 0)
      break;
    if (laneId == static_cast<uint32_t>(__builtin_ctzll(mask))) {
      f();
      pending = false;
    }
  }
}

// Workgroup-uniform hash of a key that is unique among live blocks (AQL
// packet address, dispatch ID, workgroup ID). It only spreads blocks over the
// slot table; ownership comes from the CAS in acquireSlot.
GSAN_DEVICE uint32_t getSlotHint(uint32_t numSlots) {
  uint32_t h = 0x9747b28cu;
  h = hash_combine32(h, __builtin_amdgcn_workgroup_id_x());
  h = hash_combine32(h, __builtin_amdgcn_workgroup_id_y());
  h = hash_combine32(h, __builtin_amdgcn_workgroup_id_z());
  h = hash_combine32(
      h, static_cast<uint32_t>(
             reinterpret_cast<uint64_t>(__builtin_amdgcn_dispatch_ptr()) >> 6));
  h = hash_combine32(h, static_cast<uint32_t>(gsanDispatchId()));
  return hash_finalize32(h) % numSlots;
}

// The block's slot index, written by __triton_gsan_init before its final
// barrier and read by every later runtime call of the block. LDS is per
// workgroup, so all waves agree, and it moves with the block under CWSR.
[[clang::loader_uninitialized]] static
    __attribute__((address_space(3))) uint32_t gsanBlockSlot;

static constexpr uint64_t kSlotAcquireTimeoutTicks =
    20ull * 100 * 1000 * 1000; // 20 s of the 100 MHz realtime clock

// Called by one thread of the block at kernel entry. Waits while all slots
// are taken: slots are released by blocks that finish, which is enough as
// long as no kernel needs more co-resident blocks than there are slots. A
// kernel that does (e.g. blocks spinning on each other) fails with a
// diagnostic instead of hanging.
GSAN_DEVICE void acquireSlot(GlobalState *globals, Location loc) {
  auto *table = getSlotTable(globals);
  uint32_t numSlots = globals->numSms;
  uint32_t idx = getSlotHint(numSlots);
  uint64_t start = gsanRealtime();
  for (uint32_t probes = 1;; ++probes) {
    uint32_t expected = kSlotFree;
    if (__scoped_atomic_load_n(&table[idx].state, __ATOMIC_RELAXED,
                               __MEMORY_SCOPE_DEVICE) == kSlotFree &&
        __scoped_atomic_compare_exchange_n(
            &table[idx].state, &expected, kSlotTaken, false, __ATOMIC_ACQUIRE,
            __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE))
      break;
    idx = idx + 1 == numSlots ? 0 : idx + 1;
    if (probes % 64 == 0) {
      __builtin_amdgcn_s_sleep(8);
      assert_msg(loc, gsanRealtime() - start < kSlotAcquireTimeoutTicks,
                 "GSan slot table exhausted: no free slot for 20 s; more "
                 "co-resident blocks than TRITON_GSAN_NUM_SLOTS (kernels that "
                 "wait on other blocks are not supported)");
    }
  }
  auto &entry = table[idx];
  entry.workgroupId[0] = __builtin_amdgcn_workgroup_id_x();
  entry.workgroupId[1] = __builtin_amdgcn_workgroup_id_y();
  entry.workgroupId[2] = __builtin_amdgcn_workgroup_id_z();
  entry.dispatchPtr =
      reinterpret_cast<uint64_t>(__builtin_amdgcn_dispatch_ptr());
  entry.dispatchId = gsanDispatchId();
  gsanBlockSlot = idx;
}

// Called by one thread of the block after the final barrier at kernel exit.
// The release store hands the slot's thread state to the next owner.
GSAN_DEVICE void releaseSlot(GlobalState *globals) {
  __scoped_atomic_store_n(&getSlotTable(globals)[gsanBlockSlot].state,
                          kSlotFree, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
}

GSAN_DEVICE uint32_t getSmId() { return gsanBlockSlot; }

// Called by every thread of the block at kernel entry, before any use of the
// block's thread state.
GSAN_DEVICE void acquireBlockIdentity(GlobalState *globals, uint32_t threadIdx,
                                      uint32_t numThreads, uint32_t barrierId,
                                      Location loc) {
  // The runtime profile must match the kernel wave width.
  assert_msg(loc, __builtin_amdgcn_wavefrontsize() == kWaveSize,
             "GSan runtime wave size does not match the kernel");
  if (threadIdx == 0)
    acquireSlot(globals, loc);
  syncThreads(barrierId, numThreads);
}

// Called by every thread of the block at kernel exit, after a barrier that
// follows the block's last use of its thread state.
GSAN_DEVICE void releaseBlockIdentity(GlobalState *globals,
                                      uint32_t threadIdx) {
  if (threadIdx == 0)
    releaseSlot(globals);
}

} // namespace
} // namespace gsan
