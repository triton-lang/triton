#include <Python.h>

#include <algorithm>
#include <cassert>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>

#include "AllocatorPython.h"
#include "GSan.h"
#include "GSanDriver.h"

using namespace triton::cuda_allocator;

// #define GSAN_LOG_ALLOCATIONS
#ifdef GSAN_LOG_ALLOCATIONS
#define LOGF(...) printf(__VA_ARGS__);
#else
#define LOGF(...)
#endif

extern "C" {
void *gsanMalloc(ssize_t size, int device, void *stream);
void *gsanMallocWriteOnce(ssize_t size, int device, void *stream);
void gsanFree(void *ptr, ssize_t size, int device, void *stream);
}

namespace {
constexpr size_t kThreadStateHeaderSize =
    offsetof(gsan::ThreadState, vectorClock);

struct GSanConfig {
  int numGPUs = 1;
  int numParticipants = 0;
  int numThreads = 0;
  int clockBufferSize = 0;
  // HIP only: number of execution-identity slots per device; see kUsesSlots.
  int numSlots = 0;
  uint32_t rngSeed = 0;
  drv::HandleType shareableHandleType = drv::HandleType::PosixFileDescriptor;
  bool clockBufferSizeConfigured = false;
  bool numSlotsConfigured = false;
  bool rngSeedConfigured = false;
  bool shareableHandleTypeConfigured = false;
  int deviceRanks[gsan::kMaxGPUs] = {};
  bool configuredDeviceRanks[gsan::kMaxGPUs] = {};
  bool topologyConfigured = false;
  bool topologyFrozen = false;
};

struct AllocatorState {
  // User memory + shadow memory
  drv::Reservation reserve;
  uintptr_t reserveBaseAddress = 0;
  AllocNode treeRoots[gsan::kNumPools];

  // GSan global state
  drv::Reservation globalsReserve;
  uintptr_t globalStateAddress = 0;
  drv::Handle perDeviceHandles[gsan::kMaxGPUs] = {0};
  size_t perDeviceStateSize = 0;

  // Per device, drv::needsHostAccess queried once: 0 = not yet queried,
  // 1 = needed, 2 = not needed.
  int8_t hostAccessNeeded[gsan::kMaxGPUs] = {};
};

static AllocatorState *alloc = nullptr;
static GSanConfig config;
static std::mutex mut;

bool hasLiveAllocations() {
  if (alloc == nullptr)
    return false;
  for (const auto &root : alloc->treeRoots)
    if (root.maxFreeBlockSize != root.size)
      return true;
  return false;
}

drv::HandleType getRequestedShareableHandleType() {
  if (config.shareableHandleTypeConfigured)
    return config.shareableHandleType;

  return defaultShareableHandleType();
}

int getDeviceRankForCudaDevice(int device) {
  if (!config.topologyConfigured)
    return -1;
  if (device < 0 || device >= static_cast<int>(gsan::kMaxGPUs))
    return -1;
  if (!config.configuredDeviceRanks[device])
    return -1;
  return config.deviceRanks[device];
}

drv::Result ensureTopologyConfigured() {
  if (config.topologyConfigured)
    return drv::kSuccess;

  // Default topology assumes a single node with 1:1 mapping of device index to
  // GSan device ID.
  int cudaDeviceCount = 0;
  drv::Result err = drv::deviceCount(&cudaDeviceCount);
  if (err != drv::kSuccess)
    return err;
  if (cudaDeviceCount <= 0)
    return drv::kErrorNoDevice;
  if (cudaDeviceCount > static_cast<int>(gsan::kMaxGPUs))
    return drv::kErrorNotSupported;

  config.numGPUs = cudaDeviceCount;
  for (int cudaDevice = 0; cudaDevice < cudaDeviceCount; ++cudaDevice) {
    config.deviceRanks[cudaDevice] = cudaDevice;
    config.configuredDeviceRanks[cudaDevice] = true;
  }
  config.topologyConfigured = true;
  return drv::kSuccess;
}

size_t getShadowSize(size_t realMemSize, uintptr_t realAddress) {
  auto wordSize =
      cdiv(realMemSize,
           gsan::getShadowGranularity(realAddress, alloc->reserveBaseAddress));
  return wordSize *
         gsan::getShadowCellSize(realAddress, alloc->reserveBaseAddress);
}

// GlobalState stores the clock buffer size as a u16.
constexpr int kMaxClockBufferSize = std::numeric_limits<uint16_t>::max();
constexpr int kDefaultClockBufferSize = 1024;

#if defined(GSAN_BACKEND_HIP)
// On AMD, blocks may migrate between CUs (CWSR), so per-CU state is not
// exclusively owned. Each block instead claims an execution-identity slot from
// a slot table at kernel entry (see gsan::SlotEntry);
// GlobalState::numParticipants and config.numParticipants hold the slot count.
constexpr bool kUsesSlots = true;
#else
constexpr bool kUsesSlots = false;
#endif
// Upper bound for the default slot count. 512 slots is 2x the 256 CUs of an
// MI350X, where GSan's LDS reservation limits residency to one block per CU.
constexpr int kMaxDefaultNumSlots = 512;

// Bytes of runtime state per device: GlobalState, one ThreadState (with its
// vector clock and clock buffer) per SM/slot, and with slots the slot table.
// See the layout helpers in GSan.h.
size_t getPerDeviceStateSize(int numParticipants, int numThreads,
                             int clockBufferSize) {
  static_assert(alignof(gsan::GlobalState) >= alignof(gsan::ThreadState));
  static_assert(alignof(gsan::ThreadState) >= alignof(gsan::epoch_t));
  // Offsets from a (maximally aligned) per-device base of 0.
  if (kUsesSlots)
    return gsan::getSlotTableAddress(0, numParticipants, numThreads,
                                     clockBufferSize) +
           static_cast<size_t>(numParticipants) * sizeof(gsan::SlotEntry);
  return gsan::getThreadStateBaseAddress(0) +
         static_cast<size_t>(numParticipants) *
             gsan::getThreadStateStrideBytes(numThreads, clockBufferSize);
}

bool fitsPerDeviceState(int numParticipants, int numGPUs, int clockBufferSize) {
  return getPerDeviceStateSize(numParticipants, numParticipants * numGPUs,
                               clockBufferSize) <= gsan::kPerDeviceStateStride;
}

// Largest value in [lo, hi] satisfying `fits`, which must be monotonically
// non-increasing; lo - 1 if none does.
template <typename Fits> int largestFitting(int lo, int hi, Fits fits) {
  int best = lo - 1;
  while (lo <= hi) {
    int mid = lo + (hi - lo) / 2;
    if (fits(mid)) {
      best = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return best;
}

// Largest clock buffer size whose per-device state fits, or 0 if none does.
int getMaxClockBufferSize(int numParticipants, int numGPUs) {
  return std::max(0, largestFitting(1, kMaxClockBufferSize, [&](int clock) {
                    return fitsPerDeviceState(numParticipants, numGPUs, clock);
                  }));
}

// Parses TRITON_GSAN_CLOCK_BUFFER_SIZE into *clockBufferSize, or 0 if unset.
// Returns false and prints an error if the variable is invalid.
bool getClockBufferSizeFromEnv(int *clockBufferSize) {
  *clockBufferSize = 0;
  auto userClockSize = getenv("TRITON_GSAN_CLOCK_BUFFER_SIZE");
  if (userClockSize == nullptr)
    return true;
  int value = 0;
  const char *userClockSizeEnd = userClockSize + strlen(userClockSize);
  auto res = std::from_chars(userClockSize, userClockSizeEnd, value);
  if (res.ec != std::errc() || res.ptr != userClockSizeEnd || value <= 0 ||
      value > kMaxClockBufferSize) {
    fprintf(stderr,
            "Invalid TRITON_GSAN_CLOCK_BUFFER_SIZE value '%s': must be an "
            "integer in [1, %d]\n",
            userClockSize, kMaxClockBufferSize);
    return false;
  }
  *clockBufferSize = value;
  return true;
}

// Parses TRITON_GSAN_NUM_SLOTS into *numSlots, or 0 if unset. Returns false
// and prints an error if the variable is invalid.
bool getNumSlotsFromEnv(int *numSlots) {
  *numSlots = 0;
  auto userSlots = getenv("TRITON_GSAN_NUM_SLOTS");
  if (userSlots == nullptr)
    return true;
  int value = 0;
  const char *userSlotsEnd = userSlots + strlen(userSlots);
  auto res = std::from_chars(userSlots, userSlotsEnd, value);
  if (res.ec != std::errc() || res.ptr != userSlotsEnd || value <= 0) {
    fprintf(stderr,
            "Invalid TRITON_GSAN_NUM_SLOTS value '%s': must be a positive "
            "integer\n",
            userSlots);
    return false;
  }
  *numSlots = value;
  return true;
}

struct StateSizing {
  // Execution identities per device: SMs on CUDA, slots on HIP.
  int numParticipants = 0;
  int clockBufferSize = 0;
};

// Chooses the per-device execution-identity count and clock buffer size.
// `requestedParticipants` and `requestedClockBufferSize` are explicit values
// (from configure(), the environment, or on CUDA the SM count), or 0 to choose
// automatically. `minAutoParticipants` is the device's CU count, used with
// automatic slots. Limits, in priority order:
//   1. numGPUs * numParticipants <= kMaxThreads.
//   2. clockBufferSize in [1, kMaxClockBufferSize] (a u16 in GlobalState).
//   3. The per-device state, including any slot table, fits in
//      kPerDeviceStateStride.
// Explicit values are never changed; violating a limit is an error. Automatic
// values default to kDefaultClockBufferSize entries and
// min(kMaxDefaultNumSlots, kMaxThreads / numGPUs) slots. When the state does
// not fit, automatic slots shrink first, but not below the CU count, so every
// resident block can hold a slot; then the automatic clock buffer shrinks. An
// explicit clock buffer size may push automatic slots below the CU count.
// Returns false and fills `error` on failure.
bool chooseStateSizing(int numGPUs, int requestedParticipants,
                       int minAutoParticipants, int requestedClockBufferSize,
                       StateSizing *out, char *error, size_t errorSize) {
  const size_t stateMiB = gsan::kPerDeviceStateStride >> 20;
  if (requestedParticipants > 0) {
    if (static_cast<int64_t>(requestedParticipants) * numGPUs >
        gsan::kMaxThreads) {
      snprintf(error, errorSize,
               "%d devices x %d SMs/slots exceeds the %d thread-state limit",
               numGPUs, requestedParticipants, gsan::kMaxThreads);
      return false;
    }
    out->numParticipants = requestedParticipants;
    const int maxClock = getMaxClockBufferSize(requestedParticipants, numGPUs);
    if (requestedClockBufferSize > 0) {
      if (requestedClockBufferSize > maxClock) {
        snprintf(error, errorSize,
                 "GSan clock_buffer_size %d does not fit in %zu MiB of "
                 "runtime state per device for %d devices x %d SMs/slots; "
                 "use at most %d",
                 requestedClockBufferSize, stateMiB, numGPUs,
                 requestedParticipants, maxClock);
        return false;
      }
      out->clockBufferSize = requestedClockBufferSize;
      return true;
    }
    if (maxClock == 0) {
      snprintf(error, errorSize,
               "GSan runtime state for %d devices x %d SMs/slots does not "
               "fit in %zu MiB per device",
               numGPUs, requestedParticipants, stateMiB);
      return false;
    }
    // Large topologies cannot afford the default for every SM, so shrink it
    // to what fits rather than failing out of the box.
    out->clockBufferSize = std::min(kDefaultClockBufferSize, maxClock);
    return true;
  }

  // Automatic slots.
  const int maxSlots =
      std::min(kMaxDefaultNumSlots, gsan::kMaxThreads / numGPUs);
  if (maxSlots < 1) {
    snprintf(error, errorSize, "%d devices exceed the %d thread-state limit",
             numGPUs, gsan::kMaxThreads);
    return false;
  }
  const int minSlots = std::clamp(minAutoParticipants, 1, maxSlots);
  const int clock = requestedClockBufferSize > 0 ? requestedClockBufferSize
                                                 : kDefaultClockBufferSize;
  auto slotsFit = [&](int slots) {
    return fitsPerDeviceState(slots, numGPUs, clock);
  };
  int slots = largestFitting(minSlots, maxSlots, slotsFit);
  if (slots >= minSlots) {
    *out = {slots, clock};
    return true;
  }
  if (requestedClockBufferSize > 0) {
    slots = largestFitting(1, minSlots - 1, slotsFit);
    if (slots < 1) {
      snprintf(error, errorSize,
               "GSan clock_buffer_size %d does not fit in %zu MiB of runtime "
               "state per device for %d devices even with one slot",
               requestedClockBufferSize, stateMiB, numGPUs);
      return false;
    }
    *out = {slots, clock};
    return true;
  }
  const int maxClock = getMaxClockBufferSize(minSlots, numGPUs);
  if (maxClock == 0) {
    snprintf(error, errorSize,
             "GSan runtime state for %d devices x %d slots does not fit in "
             "%zu MiB per device",
             numGPUs, minSlots, stateMiB);
    return false;
  }
  *out = {minSlots, maxClock};
  return true;
}

AllocNode *findAllocation(uintptr_t address) {
  if (!gsan::isGsanManaged(address, alloc->reserveBaseAddress))
    return nullptr;
  return findNodeByAddress(
      &alloc->treeRoots[gsan::getPoolIndex(address, alloc->reserveBaseAddress)],
      address);
}

drv::Result getReserveAlignment(size_t &alignment) {
  // All pools share a reservation. Its base must satisfy the minimum mapping
  // granularity of every visible device, including devices first used later.
  alignment = 0;
  int numDevices = 0;
  drv::Result err = drv::deviceCount(&numDevices);
  if (err != drv::kSuccess)
    return err;
  const auto handleType = getRequestedShareableHandleType();
  for (int device = 0; device < numDevices; ++device) {
    size_t granularity = 0;
    err = drv::allocationGranularity(device, handleType, &granularity);
    if (err != drv::kSuccess)
      return err;
    alignment = std::max(alignment, granularity);
  }
  return drv::kSuccess;
}

int gsanEnsureInit() {
  if (alloc)
    return 0;

#if defined(GSAN_BACKEND_HIP)
  int runtimeVersion = 0;
  drv::Result versionErr = drv::runtimeVersion(&runtimeVersion);
  if (versionErr != drv::kSuccess) {
    printDriverError(versionErr);
    return -1;
  }
  if (!drv::isSupportedRuntimeVersion(runtimeVersion)) {
    fprintf(stderr,
            "gsan allocator: HIP runtime %d.%d.%d is not supported; GSan "
            "requires HIP %d.%d or newer, because older runtimes have virtual "
            "memory bugs that can leave shadow memory silently unmapped\n",
            runtimeVersion / 10000000, runtimeVersion / 100000 % 100,
            runtimeVersion % 100000, drv::kMinRuntimeVersion / 10000000,
            drv::kMinRuntimeVersion / 100000 % 100);
    return -1;
  }
#endif

  // Shadow translation is relative to the reservation base, so the pool
  // reservation only needs mapping granularity alignment.
  size_t alignment = 0;
  drv::Result err = getReserveAlignment(alignment);
  if (err != drv::kSuccess) {
    printDriverError(err);
    return -1;
  }
  drv::Reservation reserve;
  err = drv::addressReserve(&reserve, /*size*/ gsan::kReserveSize, alignment);
  if (err != drv::kSuccess) {
    printDriverError(err);
    return -1;
  }

  // Thread-state lookups mask addresses by kPerDeviceStateStride, so the
  // globals reservation is size-aligned. Check rather than trust the driver.
  drv::Reservation globalsReserve;
  err = drv::addressReserve(&globalsReserve,
                            /*size*/ gsan::kGlobalsReserveSize,
                            /*alignment*/ gsan::kGlobalsReserveSize);
  if (err != drv::kSuccess) {
    printDriverError(err);
    (void)drv::addressFree(reserve);
    return -1;
  }
  if (globalsReserve.base % gsan::kGlobalsReserveSize != 0) {
    fprintf(stderr, "gsan allocator: misaligned globals reservation\n");
    (void)drv::addressFree(globalsReserve);
    (void)drv::addressFree(reserve);
    return -1;
  }
  alloc = new AllocatorState();
  alloc->reserve = reserve;
  alloc->reserveBaseAddress = reserve.base;
  alloc->globalsReserve = globalsReserve;
  alloc->globalStateAddress = globalsReserve.base;
  const uintptr_t reserveBase = reserve.base;

  for (int i = 0; i < gsan::kNumPools; ++i) {
    bool writeOnce = (i & 1) != 0;
    int granularity = 1 << (i >> 1);
    auto *root = &alloc->treeRoots[i];
    root->virtualAddress =
        gsan::getRealBaseAddress(reserveBase, granularity, writeOnce);

    // Both physical mappings must fit in their respective half of the pool.
    auto shadowSize = gsan::kPoolReserveSize / 2;
    auto realSize =
        granularity * (shadowSize / gsan::getShadowCellSize(writeOnce));
    realSize = roundDownToPowerOfTwo(std::min(shadowSize, realSize));
    root->size = realSize;
    root->maxFreeBlockSize = realSize;
  }
  return 0;
}

drv::Result refreshConfigForDevice(int device) {
  if (alloc == nullptr)
    return drv::kErrorNotInitialized;

  config.topologyFrozen = true;
  drv::Result err = ensureTopologyConfigured();
  if (err != drv::kSuccess)
    return err;

  int deviceRank = getDeviceRankForCudaDevice(device);
  if (deviceRank < 0)
    return drv::kErrorInvalidDevice;

  int numCUs = 0;
  err = drv::multiprocessorCount(device, &numCUs);
  if (err != drv::kSuccess)
    return err;
  if (numCUs <= 0)
    return drv::kErrorInvalidValue;

  int requestedClockBufferSize = config.clockBufferSize;
  if (!config.clockBufferSizeConfigured &&
      !getClockBufferSizeFromEnv(&requestedClockBufferSize))
    return drv::kErrorInvalidValue;

  // CUDA uses one execution identity per SM; HIP uses explicit slots.
  int requestedParticipants = numCUs;
  if (kUsesSlots) {
    requestedParticipants = config.numSlots;
    if (!config.numSlotsConfigured &&
        !getNumSlotsFromEnv(&requestedParticipants))
      return drv::kErrorInvalidValue;
  }

  StateSizing sizing;
  char sizingError[256];
  if (!chooseStateSizing(config.numGPUs, requestedParticipants, numCUs,
                         requestedClockBufferSize, &sizing, sizingError,
                         sizeof(sizingError))) {
    fprintf(stderr, "gsan allocator: %s\n", sizingError);
    return drv::kErrorNotSupported;
  }
  // Report automatic choices that reduce race coverage.
  if (kUsesSlots &&
      ((requestedParticipants == 0 && sizing.numParticipants < numCUs) ||
       (requestedClockBufferSize == 0 &&
        sizing.clockBufferSize < kDefaultClockBufferSize)))
    fprintf(stderr,
            "gsan allocator: using %d runtime-state slots per device (%d "
            "CUs) and clock buffer size %d for %d devices (set num_slots, "
            "clock_buffer_size, TRITON_GSAN_NUM_SLOTS, or "
            "TRITON_GSAN_CLOCK_BUFFER_SIZE to override)\n",
            sizing.numParticipants, numCUs, sizing.clockBufferSize,
            config.numGPUs);

  config.numParticipants = sizing.numParticipants;
  config.numThreads = config.numGPUs * config.numParticipants;
  config.clockBufferSize = sizing.clockBufferSize;
  config.clockBufferSizeConfigured = true;
  if (kUsesSlots) {
    config.numSlots = sizing.numParticipants;
    config.numSlotsConfigured = true;
  }

  // GSan on AMD is validated on one GPU only. With several GPUs in the
  // topology (the default when several are visible), the device runtime uses
  // system-scope shadow locks, but cross-GPU use (peer access to GSan memory,
  // peer atomics on the VMM shadow) is untested.
  static bool warnedMultiGpu = false;
  if (kUsesSlots && config.numGPUs > 1 && !warnedMultiGpu) {
    warnedMultiGpu = true;
    fprintf(stderr,
            "gsan: %d GPUs in the GSan topology; multi-GPU use is unverified "
            "on AMD (single-GPU use is unaffected; set HIP_VISIBLE_DEVICES "
            "to one GPU to silence this)\n",
            config.numGPUs);
  }

  // Seed rng for stochastic read clocks.
  if (!config.rngSeedConfigured) {
    auto userSeed = getenv("TRITON_GSAN_SEED");
    if (userSeed) {
      const char *userSeedEnd = userSeed + strlen(userSeed);
      auto res = std::from_chars(userSeed, userSeedEnd, config.rngSeed);
      if (res.ec != std::errc() || res.ptr != userSeedEnd) {
        auto errc = make_error_code(res.ec);
        auto msg = errc.message();
        fprintf(stderr, "Invalid TRITON_GSAN_SEED value: %s", msg.c_str());
        return drv::kErrorInvalidValue;
      }
    } else {
      std::uniform_int_distribution<uint32_t> dist;
      std::random_device rd{};
      config.rngSeed = dist(rd);
    }
    config.rngSeedConfigured = true;
  }

  if (!config.shareableHandleTypeConfigured) {
    config.shareableHandleType = getRequestedShareableHandleType();
    config.shareableHandleTypeConfigured = true;
  }
  return drv::kSuccess;
}

drv::Result initializeRuntimeState(uintptr_t deviceAddr, size_t allocSize) {
  drv::Result err = drv::memsetD8(deviceAddr, allocSize);
  if (err != drv::kSuccess)
    return err;

  gsan::GlobalState globals = {};
  globals.reserveBase = static_cast<uintptr_t>(alloc->reserveBaseAddress);
  globals.globalsBase = static_cast<uintptr_t>(alloc->globalStateAddress);
  globals.rngSeed = config.rngSeed;
  globals.numParticipants =
      static_cast<gsan::thread_id_t>(config.numParticipants);
  globals.numDevices = static_cast<gsan::thread_id_t>(config.numGPUs);
  globals.numThreads = static_cast<gsan::thread_id_t>(config.numThreads);
  globals.clockBufferSize = config.clockBufferSize;
  return drv::memcpyHtoD(deviceAddr, &globals, sizeof(globals));
}

drv::Result ensureRuntimeStateMapped(int device) {
  if (alloc == nullptr)
    return drv::kErrorNotInitialized;
  drv::Result err = refreshConfigForDevice(device);
  if (err != drv::kSuccess)
    return err;
  int deviceRank = getDeviceRankForCudaDevice(device);
  if (alloc->perDeviceHandles[deviceRank] != 0)
    return drv::kSuccess;

  const auto handleType = getRequestedShareableHandleType();
  size_t granularity = 0;
  err = drv::allocationGranularity(device, handleType, &granularity);
  if (err != drv::kSuccess)
    return err;

  // refreshConfigForDevice bounds the clock buffer so this fits.
  size_t allocSize =
      roundUp(getPerDeviceStateSize(config.numParticipants, config.numThreads,
                                    config.clockBufferSize),
              granularity);
  if (allocSize > gsan::kPerDeviceStateStride)
    return drv::kErrorNotSupported;

  drv::Handle allocHandle = 0;
  bool mapped = false;
  uintptr_t deviceAddr =
      alloc->globalStateAddress + deviceRank * gsan::kPerDeviceStateStride;

  err = drv::memCreate(&allocHandle, allocSize, device, handleType);
  if (err != drv::kSuccess)
    goto error;

  err = drv::memMap(deviceAddr, allocSize, allocHandle);
  if (err != drv::kSuccess)
    goto error;
  mapped = true;

  err = drv::memSetAccess(deviceAddr, allocSize, device);
  if (err != drv::kSuccess)
    goto error;

  err = initializeRuntimeState(deviceAddr, allocSize);
  if (err != drv::kSuccess)
    goto error;

  alloc->perDeviceHandles[deviceRank] = allocHandle;
  alloc->perDeviceStateSize = allocSize;
  return drv::kSuccess;

error:
  if (mapped)
    (void)drv::memUnmap(deviceAddr, allocSize);
  if (allocHandle != 0)
    (void)drv::memRelease(allocHandle);
  return err;
}

// Whether user memory on `device` should also be host-accessible; see
// drv::needsHostAccess.
drv::Result deviceNeedsHostAccess(int device, bool *needed) {
  if (device < 0 || device >= static_cast<int>(gsan::kMaxGPUs))
    return drv::kErrorInvalidDevice;
  int8_t &cached = alloc->hostAccessNeeded[device];
  if (cached == 0) {
    bool queried = false;
    drv::Result err = drv::needsHostAccess(device, &queried);
    if (err != drv::kSuccess)
      return err;
    cached = queried ? 1 : 2;
  }
  *needed = cached == 1;
  return drv::kSuccess;
}

} // namespace

// TODO: Handle streams?
void *gsanMallocWithGranularity(ssize_t size, int device, void *stream,
                                int shadowGranularity, bool writeOnce = false) {
  if (size <= 0 || !gsan::isValidShadowGranularity(shadowGranularity))
    return nullptr;

  std::lock_guard lg(mut);
  if (gsanEnsureInit() != 0)
    return nullptr;

  drv::CurrentDeviceScope deviceScope;
  drv::Result err = deviceScope.enter(device);
  if (err != drv::kSuccess) {
    printDriverError(err);
    return nullptr;
  }
  err = ensureRuntimeStateMapped(device);
  if (err != drv::kSuccess) {
    printDriverError(err);
    return nullptr;
  }

  const auto handleType = getRequestedShareableHandleType();
  size_t granularity = 0;
  err = drv::allocationGranularity(device, handleType, &granularity);
  if (err != drv::kSuccess) {
    printDriverError(err);
    return nullptr;
  }
  // Scale real allocation alignment so fractional shadow-to-real ratios
  // still produce page-aligned shadow addresses and sizes.
  size_t alignment =
      granularity * shadowGranularity /
      std::gcd(shadowGranularity, gsan::getShadowCellSize(writeOnce));
  size_t allocSize = roundUp(static_cast<size_t>(size), alignment);
  auto *root = &alloc->treeRoots[gsan::getPoolIndexForGranularity(
      shadowGranularity, writeOnce)];
  AllocNode *node = allocateNode(root, allocSize);
  if (node == nullptr)
    return nullptr;

  bool hostAccess = false;
  err = deviceNeedsHostAccess(device, &hostAccess);
  if (err != drv::kSuccess) {
    printDriverError(err);
    freeNode(node);
    return nullptr;
  }
  err = createAllocation(
      node, allocSize,
      gsan::getShadowAddress(node->virtualAddress, alloc->reserveBaseAddress),
      getShadowSize(allocSize, node->virtualAddress), device, handleType,
      reinterpret_cast<drv::Stream>(stream), hostAccess);
  if (err != drv::kSuccess) {
    printDriverError(err);
    freeNode(node);
    return nullptr;
  }
  LOGF("gsanMalloc: %p, 0x%zxu", reinterpret_cast<void *>(node->virtualAddress),
       size);
  return reinterpret_cast<void *>(node->virtualAddress);
}

extern "C" void *gsanMalloc(ssize_t size, int device, void *stream) {
  return gsanMallocWithGranularity(size, device, stream, 4);
}

extern "C" void *gsanMallocWriteOnce(ssize_t size, int device, void *stream) {
  return gsanMallocWithGranularity(size, device, stream, 1, true);
}

extern "C" void *gsanMallocWriteOnce2(ssize_t size, int device, void *stream) {
  return gsanMallocWithGranularity(size, device, stream, 2, true);
}

extern "C" void *gsanMallocWriteOnce4(ssize_t size, int device, void *stream) {
  return gsanMallocWithGranularity(size, device, stream, 4, true);
}

extern "C" void *gsanMallocWriteOnce8(ssize_t size, int device, void *stream) {
  return gsanMallocWithGranularity(size, device, stream, 8, true);
}

extern "C" void *gsanMallocWriteOnce16(ssize_t size, int device, void *stream) {
  return gsanMallocWithGranularity(size, device, stream, 16, true);
}

extern "C" void *gsanMalloc1(ssize_t size, int device, void *stream) {
  return gsanMallocWithGranularity(size, device, stream, 1);
}

extern "C" void *gsanMalloc2(ssize_t size, int device, void *stream) {
  return gsanMallocWithGranularity(size, device, stream, 2);
}

extern "C" void *gsanMalloc8(ssize_t size, int device, void *stream) {
  return gsanMallocWithGranularity(size, device, stream, 8);
}

extern "C" void *gsanMalloc16(ssize_t size, int device, void *stream) {
  return gsanMallocWithGranularity(size, device, stream, 16);
}

extern "C" void gsanFree(void *void_ptr, [[maybe_unused]] ssize_t size,
                         int device, void *stream) {
  LOGF("gsanFree: %p, 0x%zx", void_ptr, size);
  auto ptr = reinterpret_cast<uintptr_t>(void_ptr);
  if (!ptr)
    return;

  std::lock_guard lg(mut);
  if (alloc == nullptr)
    return;

  AllocNode *node = findAllocation(ptr);
  if (node == nullptr || node->maxFreeBlockSize != 0 ||
      node->virtualAddress != ptr) {
    fprintf(stderr, "gsanFree called with an invalid pointer\n");
    return;
  }

  // Wait for outstanding work on the deallocation stream, including the
  // allocator's own async shadow memset from gsanMalloc, before unmapping. A
  // null stream belongs to the current device, so make `device` current.
  drv::CurrentDeviceScope deviceScope;
  drv::Result err = deviceScope.enter(device);
  if (err != drv::kSuccess)
    printDriverError(err);

  releaseAllocation(
      node,
      gsan::getShadowAddress(node->virtualAddress, alloc->reserveBaseAddress),
      getShadowSize(node->allocSize, node->virtualAddress),
      reinterpret_cast<drv::Stream>(stream));
}

void *gsanGetReservePointer() {
  std::lock_guard lg(mut);
  if (gsanEnsureInit() != 0)
    return nullptr;
  return reinterpret_cast<void *>(alloc->reserveBaseAddress);
}

int gsanExportAllocationHandles(void *void_ptr,
                                ShareableHandle *realShareableHandle,
                                ShareableHandle *shadowShareableHandle,
                                size_t *allocSize, drv::HandleType handleType,
                                bool includeGranularity) {
  if (realShareableHandle == nullptr || shadowShareableHandle == nullptr ||
      allocSize == nullptr || !drv::isSupportedHandleType(handleType)) {
    return -1;
  }
  *realShareableHandle = {};
  *shadowShareableHandle = {};
  *allocSize = 0;

  const auto ptr = reinterpret_cast<uintptr_t>(void_ptr);
  if (ptr == 0)
    return -1;

  std::lock_guard lg(mut);
  if (alloc == nullptr)
    return -1;

  AllocNode *node = findAllocation(ptr);
  if (node == nullptr || node->maxFreeBlockSize != 0 ||
      ptr < node->virtualAddress ||
      ptr >= node->virtualAddress + node->allocSize) {
    fprintf(stderr,
            "gsanExportAllocationHandles called with invalid pointer\n");
    return -1;
  }
  int defaultGranularity =
      gsan::isWriteOnceAddress(ptr, alloc->reserveBaseAddress) ? 1 : 4;
  if (!includeGranularity &&
      gsan::getShadowGranularity(ptr, alloc->reserveBaseAddress) !=
          defaultGranularity)
    return -2;

  drv::Result err = exportAllocation(node, realShareableHandle,
                                     shadowShareableHandle, handleType);
  if (err != drv::kSuccess) {
    printDriverError(err);
    return -1;
  }

  *allocSize = node->allocSize;
  return 0;
}

int gsanExportAllocationMemhandleRegions(void *void_ptr, uintptr_t *realPtr,
                                         size_t *realSize, uintptr_t *shadowPtr,
                                         size_t *shadowSize) {
  if (realPtr == nullptr || realSize == nullptr || shadowPtr == nullptr ||
      shadowSize == nullptr) {
    return -1;
  }
  *realPtr = 0;
  *realSize = 0;
  *shadowPtr = 0;
  *shadowSize = 0;

  const auto ptr = reinterpret_cast<uintptr_t>(void_ptr);
  if (ptr == 0)
    return -1;

  std::lock_guard lg(mut);
  if (alloc == nullptr)
    return -1;

  AllocNode *node = findAllocation(ptr);
  if (node == nullptr || node->maxFreeBlockSize != 0 ||
      ptr < node->virtualAddress ||
      ptr >= node->virtualAddress + node->allocSize) {
    fprintf(
        stderr,
        "gsanExportAllocationMemhandleRegions called with invalid pointer\n");
    return -1;
  }

  *realPtr = static_cast<uintptr_t>(node->virtualAddress);
  *realSize = node->allocSize;
  *shadowPtr = static_cast<uintptr_t>(
      gsan::getShadowAddress(node->virtualAddress, alloc->reserveBaseAddress));
  *shadowSize = getShadowSize(node->allocSize, node->virtualAddress);
  return 0;
}

int gsanExportRuntimeStateHandle(int device, ShareableHandle *shareableHandle,
                                 size_t *allocSize,
                                 drv::HandleType handleType) {
  if (shareableHandle == nullptr || allocSize == nullptr ||
      !drv::isSupportedHandleType(handleType)) {
    return -1;
  }
  *shareableHandle = {};
  *allocSize = 0;

  if (device < 0 || device >= static_cast<int>(gsan::kMaxGPUs))
    return -1;

  std::lock_guard lg(mut);
  if (gsanEnsureInit() != 0)
    return -1;
  drv::CurrentDeviceScope deviceScope;
  drv::Result err = deviceScope.enter(device);
  if (err != drv::kSuccess) {
    printDriverError(err);
    return -1;
  }
  err = ensureRuntimeStateMapped(device);
  if (err != drv::kSuccess) {
    printDriverError(err);
    return -1;
  }

  int deviceRank = getDeviceRankForCudaDevice(device);
  auto handle = alloc->perDeviceHandles[deviceRank];
  auto size = alloc->perDeviceStateSize;
  if (handle == 0 || size == 0)
    return -1;

  err = drv::exportHandle(
      getShareableHandleExportArg(shareableHandle, handleType), handle,
      handleType);
  if (err != drv::kSuccess) {
    printDriverError(err);
    return -1;
  }

  *allocSize = size;
  return 0;
}

void *gsanImportAllocationHandles(const ShareableHandle *realShareableHandle,
                                  const ShareableHandle *shadowShareableHandle,
                                  drv::HandleType handleType, size_t allocSize,
                                  int device, int shadowGranularity,
                                  bool writeOnce = false) {
  if (realShareableHandle == nullptr || shadowShareableHandle == nullptr ||
      !drv::isSupportedHandleType(handleType) || allocSize == 0 ||
      !gsan::isValidShadowGranularity(shadowGranularity))
    return nullptr;
  if (handleType == drv::HandleType::PosixFileDescriptor &&
      (realShareableHandle->fd < 0 || shadowShareableHandle->fd < 0)) {
    return nullptr;
  }

  std::lock_guard lg(mut);
  if (gsanEnsureInit() != 0)
    return nullptr;
  drv::CurrentDeviceScope deviceScope;
  drv::Result err = deviceScope.enter(device);
  if (err != drv::kSuccess) {
    printDriverError(err);
    return nullptr;
  }
  err = ensureRuntimeStateMapped(device);
  if (err != drv::kSuccess) {
    printDriverError(err);
    return nullptr;
  }

  auto *root = &alloc->treeRoots[gsan::getPoolIndexForGranularity(
      shadowGranularity, writeOnce)];
  AllocNode *node = allocateNode(root, allocSize);
  if (node == nullptr)
    return nullptr;

  err = importAllocation(
      node, allocSize,
      gsan::getShadowAddress(node->virtualAddress, alloc->reserveBaseAddress),
      getShadowSize(allocSize, node->virtualAddress), *realShareableHandle,
      *shadowShareableHandle, handleType, device);
  if (err != drv::kSuccess) {
    printDriverError(err);
    freeNode(node);
    return nullptr;
  }
  return reinterpret_cast<void *>(node->virtualAddress);
}

int gsanImportRuntimeStateHandle(const ShareableHandle *shareableHandle,
                                 drv::HandleType handleType, size_t allocSize,
                                 int peerDevice, int device) {
  if (shareableHandle == nullptr || !drv::isSupportedHandleType(handleType) ||
      allocSize == 0)
    return -1;
  if (handleType == drv::HandleType::PosixFileDescriptor &&
      shareableHandle->fd < 0) {
    return -1;
  }
  if (peerDevice < 0 || peerDevice >= static_cast<int>(gsan::kMaxGPUs))
    return -1;

  std::lock_guard lg(mut);
  if (gsanEnsureInit() != 0)
    return -1;
  drv::CurrentDeviceScope deviceScope;
  drv::Result err = deviceScope.enter(device);
  if (err != drv::kSuccess) {
    printDriverError(err);
    return -1;
  }

  if (peerDevice < 0 || peerDevice >= config.numGPUs)
    return -1;
  if (allocSize != alloc->perDeviceStateSize)
    return -1;

  drv::Handle importedHandle = 0;
  bool mapped = false;
  uintptr_t deviceAddr =
      alloc->globalStateAddress + peerDevice * gsan::kPerDeviceStateStride;

  err = drv::importHandle(
      &importedHandle, getShareableHandleImportArg(shareableHandle, handleType),
      handleType);
  if (err != drv::kSuccess)
    goto error;

  err = drv::memMap(deviceAddr, allocSize, importedHandle);
  if (err != drv::kSuccess)
    goto error;
  mapped = true;

  err = drv::memSetAccess(deviceAddr, allocSize, device);
  if (err != drv::kSuccess)
    goto error;

  alloc->perDeviceHandles[peerDevice] = importedHandle;
  return 0;

error:
  printDriverError(err);
  if (mapped)
    (void)drv::memUnmap(deviceAddr, allocSize);
  if (importedHandle != 0)
    (void)drv::memRelease(importedHandle);
  return -1;
}

namespace {

constexpr const char *kModuleName = "gsan_allocator";

bool parseUInt32Arg(PyObject *obj, const char *name, uint32_t *out) {
  unsigned long long value = PyLong_AsUnsignedLongLong(obj);
  if (value == std::numeric_limits<unsigned long long>::max() &&
      PyErr_Occurred())
    return false;
  if (value > std::numeric_limits<uint32_t>::max()) {
    PyErr_Format(PyExc_OverflowError, "%s is out of range for uint32", name);
    return false;
  }
  *out = static_cast<uint32_t>(value);
  return true;
}

bool parseShadowGranularityArg(PyObject *obj, int *out) {
  if (PyBool_Check(obj) || !parseIntArg(obj, "shadow_granularity", out)) {
    if (!PyErr_Occurred())
      PyErr_SetString(PyExc_ValueError,
                      "shadow_granularity must be 1, 2, 4, 8, or 16");
    return false;
  }
  if (!gsan::isValidShadowGranularity(*out)) {
    PyErr_SetString(PyExc_ValueError,
                    "shadow_granularity must be 1, 2, 4, 8, or 16");
    return false;
  }
  return true;
}

PyObject *pyMalloc([[maybe_unused]] PyObject *self, PyObject *const *args,
                   Py_ssize_t nargs) {
  if (nargs < 2 || nargs > 5) {
    PyErr_Format(PyExc_TypeError,
                 "%s.malloc expected 2 to 5 positional arguments, got %zd",
                 kModuleName, nargs);
    return nullptr;
  }

  Py_ssize_t size = PyLong_AsSsize_t(args[0]);
  if (size == -1 && PyErr_Occurred())
    return nullptr;

  int device = 0;
  if (!parseIntArg(args[1], "device", &device))
    return nullptr;

  void *stream = nullptr;
  if (nargs >= 3 && !parseVoidPtrArg(args[2], &stream))
    return nullptr;

  int writeOnce = nargs >= 4 ? PyObject_IsTrue(args[3]) : 0;
  if (writeOnce < 0)
    return nullptr;
  int shadowGranularity = writeOnce ? 1 : gsan::kShadowMemGranularityBytes;
  if (nargs == 5 && !parseShadowGranularityArg(args[4], &shadowGranularity))
    return nullptr;
  return PyLong_FromVoidPtr(gsanMallocWithGranularity(
      size, device, stream, shadowGranularity, writeOnce));
}

PyObject *pyFree([[maybe_unused]] PyObject *self, PyObject *const *args,
                 Py_ssize_t nargs) {
  if (nargs < 2 || nargs > 4) {
    PyErr_Format(
        PyExc_TypeError,
        "%s.free expected between 2 and 4 positional arguments, got %zd",
        kModuleName, nargs);
    return nullptr;
  }

  void *ptr = nullptr;
  if (!parseVoidPtrArg(args[0], &ptr))
    return nullptr;

  int device = 0;
  if (!parseIntArg(args[1], "device", &device))
    return nullptr;

  Py_ssize_t size = 0;
  if (nargs >= 3) {
    size = PyLong_AsSsize_t(args[2]);
    if (size == -1 && PyErr_Occurred())
      return nullptr;
  }

  void *stream = nullptr;
  if (nargs == 4 && !parseVoidPtrArg(args[3], &stream))
    return nullptr;

  gsanFree(ptr, size, device, stream);
  Py_RETURN_NONE;
}

PyObject *pyConfigure([[maybe_unused]] PyObject *self, PyObject *const *args,
                      Py_ssize_t nargs) {
  if (nargs != 6) {
    PyErr_Format(PyExc_TypeError,
                 "%s.configure expected 6 positional arguments, got %zd",
                 kModuleName, nargs);
    return nullptr;
  }

  PyObject *deviceRankMap = args[0];
  PyObject *numDevicesArg = args[1];
  const bool topologyRequested =
      deviceRankMap != Py_None || numDevicesArg != Py_None;
  if ((deviceRankMap == Py_None) != (numDevicesArg == Py_None)) {
    PyErr_SetString(PyExc_ValueError,
                    "device_ranks and num_devices must be configured "
                    "together");
    return nullptr;
  }

  int requestedNumDevices = 0;
  int requestedDeviceRanks[gsan::kMaxGPUs] = {};
  bool requestedConfiguredDeviceRanks[gsan::kMaxGPUs] = {};
  if (topologyRequested) {
    if (!PyDict_Check(deviceRankMap)) {
      PyErr_SetString(PyExc_TypeError, "device_ranks must be a dict[int, int]");
      return nullptr;
    }
    if (!parseIntArg(numDevicesArg, "num_devices", &requestedNumDevices))
      return nullptr;
    if (requestedNumDevices <= 0 ||
        requestedNumDevices > static_cast<int>(gsan::kMaxGPUs)) {
      PyErr_Format(PyExc_ValueError, "num_devices must be in [1, %zu], got %d",
                   static_cast<size_t>(gsan::kMaxGPUs), requestedNumDevices);
      return nullptr;
    }
    if (PyDict_Size(deviceRankMap) <= 0) {
      PyErr_SetString(PyExc_ValueError, "device_ranks must not be empty");
      return nullptr;
    }

    bool requestedGlobalDeviceIds[gsan::kMaxGPUs] = {};
    Py_ssize_t pos = 0;
    PyObject *key = nullptr;
    PyObject *value = nullptr;
    while (PyDict_Next(deviceRankMap, &pos, &key, &value)) {
      int cudaDevice = 0;
      int globalDeviceId = 0;
      if (!parseIntArg(key, "cuda_device", &cudaDevice) ||
          !parseIntArg(value, "global_device_id", &globalDeviceId)) {
        return nullptr;
      }
      if (cudaDevice < 0 || cudaDevice >= static_cast<int>(gsan::kMaxGPUs)) {
        PyErr_Format(PyExc_ValueError,
                     "cuda_device must be in [0, %zu), got %d",
                     static_cast<size_t>(gsan::kMaxGPUs), cudaDevice);
        return nullptr;
      }
      if (globalDeviceId < 0 || globalDeviceId >= requestedNumDevices) {
        PyErr_Format(PyExc_ValueError,
                     "global_device_id must be in [0, %d), got %d",
                     requestedNumDevices, globalDeviceId);
        return nullptr;
      }
      if (requestedGlobalDeviceIds[globalDeviceId]) {
        PyErr_Format(PyExc_ValueError,
                     "global_device_id %d is assigned to more than one CUDA "
                     "device",
                     globalDeviceId);
        return nullptr;
      }
      requestedDeviceRanks[cudaDevice] = globalDeviceId;
      requestedConfiguredDeviceRanks[cudaDevice] = true;
      requestedGlobalDeviceIds[globalDeviceId] = true;
    }
  }

  const bool rngSeedRequested = args[2] != Py_None;
  uint32_t requestedRngSeed = 0;
  if (rngSeedRequested &&
      !parseUInt32Arg(args[2], "rng_seed", &requestedRngSeed))
    return nullptr;

  const bool clockBufferSizeRequested = args[3] != Py_None;
  int requestedClockBufferSize = 0;
  if (clockBufferSizeRequested) {
    if (!parseIntArg(args[3], "clock_buffer_size", &requestedClockBufferSize))
      return nullptr;
    if (requestedClockBufferSize <= 0 ||
        requestedClockBufferSize > kMaxClockBufferSize) {
      PyErr_Format(PyExc_ValueError,
                   "clock_buffer_size must be in [1, %d], got %d",
                   kMaxClockBufferSize, requestedClockBufferSize);
      return nullptr;
    }
  }

  const bool shareableHandleTypeRequested = args[4] != Py_None;
  drv::HandleType requestedShareableHandleType =
      drv::HandleType::PosixFileDescriptor;
  if (shareableHandleTypeRequested &&
      !parseShareableHandleTypeArg(args[4], "handle_type",
                                   &requestedShareableHandleType)) {
    return nullptr;
  }

  const bool numSlotsRequested = args[5] != Py_None;
  int requestedNumSlots = 0;
  if (numSlotsRequested) {
    if (!kUsesSlots) {
      PyErr_SetString(PyExc_ValueError,
                      "num_slots is only supported on the HIP backend");
      return nullptr;
    }
    if (!parseIntArg(args[5], "num_slots", &requestedNumSlots))
      return nullptr;
    if (requestedNumSlots <= 0) {
      PyErr_Format(PyExc_ValueError, "num_slots must be positive, got %d",
                   requestedNumSlots);
      return nullptr;
    }
  }

  std::lock_guard lg(mut);
  if (config.topologyFrozen) {
    PyErr_SetString(PyExc_RuntimeError,
                    "GSan allocator configuration is already frozen and "
                    "cannot be changed");
    return nullptr;
  }

  // Reject slot counts that cannot work with the topology and clock buffer
  // size known so far. Later configure() calls changing those are checked
  // when the runtime state is created.
  if (numSlotsRequested) {
    int numDevices = topologyRequested ? requestedNumDevices : config.numGPUs;
    if (!topologyRequested && !config.topologyConfigured &&
        drv::deviceCount(&numDevices) != drv::kSuccess) {
      PyErr_SetString(PyExc_RuntimeError, "failed to query the device count");
      return nullptr;
    }
    int clockBufferSize = config.clockBufferSize;
    if (clockBufferSizeRequested) {
      clockBufferSize = requestedClockBufferSize;
    } else if (!config.clockBufferSizeConfigured &&
               !getClockBufferSizeFromEnv(&clockBufferSize)) {
      PyErr_SetString(PyExc_ValueError,
                      "invalid TRITON_GSAN_CLOCK_BUFFER_SIZE");
      return nullptr;
    }
    StateSizing sizing;
    char sizingError[256];
    if (!chooseStateSizing(numDevices, requestedNumSlots,
                           /*minAutoParticipants*/ 0, clockBufferSize, &sizing,
                           sizingError, sizeof(sizingError))) {
      PyErr_SetString(PyExc_ValueError, sizingError);
      return nullptr;
    }
  }

  if (topologyRequested) {
    config.numGPUs = requestedNumDevices;
    for (size_t i = 0; i < gsan::kMaxGPUs; ++i) {
      config.deviceRanks[i] = requestedDeviceRanks[i];
      config.configuredDeviceRanks[i] = requestedConfiguredDeviceRanks[i];
    }
    config.topologyConfigured = true;
  }
  if (rngSeedRequested) {
    config.rngSeed = requestedRngSeed;
    config.rngSeedConfigured = true;
  }
  if (clockBufferSizeRequested) {
    config.clockBufferSize = requestedClockBufferSize;
    config.clockBufferSizeConfigured = true;
  }
  if (shareableHandleTypeRequested) {
    config.shareableHandleType = requestedShareableHandleType;
    config.shareableHandleTypeConfigured = true;
  }
  if (numSlotsRequested) {
    config.numSlots = requestedNumSlots;
    config.numSlotsConfigured = true;
  }
  Py_RETURN_NONE;
}

PyObject *pyFreezeConfig([[maybe_unused]] PyObject *self, PyObject *const *args,
                         Py_ssize_t nargs) {
  if (nargs != 0) {
    PyErr_Format(PyExc_TypeError,
                 "%s.freeze_config expected 0 positional arguments, got %zd",
                 kModuleName, nargs);
    return nullptr;
  }

  std::lock_guard lg(mut);
  drv::Result err = ensureTopologyConfigured();
  if (err != drv::kSuccess) {
    printDriverError(err);
    PyErr_SetString(PyExc_RuntimeError,
                    "failed to configure the default GSan topology");
    return nullptr;
  }
  config.topologyFrozen = true;
  Py_RETURN_NONE;
}

PyObject *pyHasLiveAllocations([[maybe_unused]] PyObject *self,
                               [[maybe_unused]] PyObject *args) {
  std::lock_guard lg(mut);
  return PyBool_FromLong(hasLiveAllocations());
}

PyObject *pySupportsFabricHandles([[maybe_unused]] PyObject *self,
                                  PyObject *const *args, Py_ssize_t nargs) {
  if (nargs != 1) {
    PyErr_Format(PyExc_TypeError,
                 "%s.supports_fabric_handles expected 1 positional argument, "
                 "got %zd",
                 kModuleName, nargs);
    return nullptr;
  }

  int device = 0;
  if (!parseIntArg(args[0], "device", &device))
    return nullptr;

  bool supported = false;
  drv::Result err = drv::supportsFabricHandles(device, &supported);
  if (err != drv::kSuccess) {
    printDriverError(err);
    PyErr_SetString(PyExc_RuntimeError,
                    "failed to query fabric handle support.");
    return nullptr;
  }
  return PyBool_FromLong(supported);
}

PyObject *pyReset([[maybe_unused]] PyObject *self, PyObject *const *args,
                  Py_ssize_t nargs) {
  if (nargs != 0) {
    PyErr_Format(PyExc_TypeError,
                 "%s.reset expected 0 positional arguments, got %zd",
                 kModuleName, nargs);
    return nullptr;
  }

  std::lock_guard lg(mut);
  if (alloc == nullptr)
    Py_RETURN_NONE;

  if (hasLiveAllocations()) {
    PyErr_SetString(PyExc_AssertionError,
                    "cannot reset GSan while GSan allocations are still live");
    return nullptr;
  }

  for (int device = 0; device < static_cast<int>(gsan::kMaxGPUs); ++device) {
    if (!config.configuredDeviceRanks[device])
      continue;

    int deviceRank = config.deviceRanks[device];
    if (alloc->perDeviceHandles[deviceRank] == 0)
      continue;

    drv::DeviceGuard guard;
    drv::Result err = guard.enter(device);
    if (err == drv::kSuccess)
      err = guard.synchronize();
    if (err == drv::kSuccess) {
      uintptr_t deviceAddr =
          alloc->globalStateAddress + deviceRank * gsan::kPerDeviceStateStride;
      err = initializeRuntimeState(deviceAddr, alloc->perDeviceStateSize);
    }

    drv::Result exitErr = guard.exit();
    if (err == drv::kSuccess)
      err = exitErr;

    if (err != drv::kSuccess) {
      printDriverError(err);
      PyErr_SetString(PyExc_RuntimeError,
                      "failed to reinitialize GSan runtime state");
      return nullptr;
    }
  }

  Py_RETURN_NONE;
}

PyObject *pyGetReservePointer([[maybe_unused]] PyObject *self,
                              PyObject *const *args, Py_ssize_t nargs) {
  if (nargs != 0) {
    PyErr_Format(
        PyExc_TypeError,
        "%s.get_reserve_pointer expected 0 positional arguments, got %zd",
        kModuleName, nargs);
    return nullptr;
  }
  return PyLong_FromVoidPtr(gsanGetReservePointer());
}

PyObject *pyGetReserveSize(PyObject *self, PyObject *args) {
  return PyLong_FromUnsignedLongLong(gsan::kReserveSize);
}

PyObject *pyGetShadowSizeBytes(PyObject *self, PyObject *args) {
  return PyLong_FromLong(sizeof(gsan::ShadowCell));
}

PyObject *pyGetGlobalStatePointer([[maybe_unused]] PyObject *self,
                                  PyObject *args) {
  std::lock_guard lg(mut);
  if (gsanEnsureInit() != 0) {
    PyErr_SetString(PyExc_RuntimeError, "failed to initialize gsan allocator");
    return nullptr;
  }
  return PyLong_FromUnsignedLongLong(alloc->globalStateAddress);
}

PyObject *pyGetDeviceRank([[maybe_unused]] PyObject *self,
                          PyObject *const *args, Py_ssize_t nargs) {
  if (nargs != 1) {
    PyErr_Format(PyExc_TypeError,
                 "%s.get_device_rank expected 1 positional argument, got %zd",
                 kModuleName, nargs);
    return nullptr;
  }

  int device = 0;
  if (!parseIntArg(args[0], "device", &device))
    return nullptr;

  std::lock_guard lg(mut);
  drv::Result err = ensureTopologyConfigured();
  if (err != drv::kSuccess) {
    printDriverError(err);
    PyErr_SetString(PyExc_RuntimeError,
                    "failed to configure the default GSan topology");
    return nullptr;
  }

  int deviceRank = getDeviceRankForCudaDevice(device);
  if (deviceRank < 0) {
    PyErr_Format(PyExc_ValueError,
                 "no GSan device rank configured for CUDA device %d", device);
    return nullptr;
  }
  return PyLong_FromLong(deviceRank);
}

#if defined(GSAN_BACKEND_HIP)
PyObject *pyIsSupportedHipRuntimeVersion([[maybe_unused]] PyObject *self,
                                         PyObject *const *args,
                                         Py_ssize_t nargs) {
  if (nargs != 1) {
    PyErr_Format(PyExc_TypeError,
                 "%s.is_supported_hip_runtime_version expected 1 positional "
                 "argument, got %zd",
                 kModuleName, nargs);
    return nullptr;
  }
  int version = 0;
  if (!parseIntArg(args[0], "version", &version))
    return nullptr;
  return PyBool_FromLong(drv::isSupportedRuntimeVersion(version));
}
#endif

PyObject *pyGetRuntimeStateLayout([[maybe_unused]] PyObject *self,
                                  PyObject *const *args, Py_ssize_t nargs) {
  if (nargs != 1) {
    PyErr_Format(PyExc_TypeError,
                 "%s.get_runtime_state_layout expected 1 positional argument, "
                 "got %zd",
                 kModuleName, nargs);
    return nullptr;
  }

  int device = 0;
  if (!parseIntArg(args[0], "device", &device))
    return nullptr;

  std::lock_guard lg(mut);
  if (gsanEnsureInit() != 0) {
    PyErr_SetString(PyExc_RuntimeError, "failed to initialize gsan allocator");
    return nullptr;
  }
  if (device < 0 || device >= config.numGPUs) {
    PyErr_Format(PyExc_ValueError, "device must be in [0, %d), got %d",
                 config.numGPUs, device);
    return nullptr;
  }
  if (alloc->perDeviceHandles[device] == 0) {
    PyErr_Format(PyExc_RuntimeError,
                 "GSan runtime state for device %d has not been mapped",
                 device);
    return nullptr;
  }

  uintptr_t globalStateAddress =
      alloc->globalStateAddress + device * gsan::kPerDeviceStateStride;
  uintptr_t threadStateBase =
      gsan::getThreadStateBaseAddress(globalStateAddress);
  size_t threadStateStride = gsan::getThreadStateStrideBytes(
      config.numThreads, config.clockBufferSize);

  PyObject *layout = Py_BuildValue(
      "{s:K,s:K,s:K,s:K,s:i,s:i,s:i}", "global_state_ptr",
      static_cast<unsigned long long>(globalStateAddress),
      "thread_state_base_ptr", static_cast<unsigned long long>(threadStateBase),
      "thread_state_stride_bytes",
      static_cast<unsigned long long>(threadStateStride),
      "thread_state_header_size_bytes",
      static_cast<unsigned long long>(kThreadStateHeaderSize),
      "num_participants", config.numParticipants, "num_threads",
      config.numThreads, "clock_buffer_size", config.clockBufferSize);
  if (kUsesSlots && layout != nullptr) {
    uintptr_t slotTable =
        gsan::getSlotTableAddress(globalStateAddress, config.numParticipants,
                                  config.numThreads, config.clockBufferSize);
    PyObject *slotTablePtr =
        PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(slotTable));
    PyObject *numSlots = PyLong_FromLong(config.numParticipants);
    PyObject *slotEntryBytes = PyLong_FromSize_t(sizeof(gsan::SlotEntry));
    if (slotTablePtr == nullptr || numSlots == nullptr ||
        slotEntryBytes == nullptr ||
        PyDict_SetItemString(layout, "slot_table_ptr", slotTablePtr) != 0 ||
        PyDict_SetItemString(layout, "num_slots", numSlots) != 0 ||
        PyDict_SetItemString(layout, "slot_entry_bytes", slotEntryBytes) != 0)
      Py_CLEAR(layout);
    Py_XDECREF(slotTablePtr);
    Py_XDECREF(numSlots);
    Py_XDECREF(slotEntryBytes);
  }
  return layout;
}

PyObject *pyIsWriteOnceAllocation(PyObject *self, PyObject *arg) {
  void *ptr = nullptr;
  if (!parseVoidPtrArg(arg, &ptr))
    return nullptr;
  uintptr_t realPtr = 0, shadowPtr = 0;
  size_t realSize = 0, shadowSize = 0;
  if (gsanExportAllocationMemhandleRegions(ptr, &realPtr, &realSize, &shadowPtr,
                                           &shadowSize) != 0) {
    PyErr_SetString(PyExc_ValueError,
                    "expected a live GSan allocation pointer");
    return nullptr;
  }
  return PyBool_FromLong(
      gsan::isWriteOnceAddress(realPtr, alloc->reserveBaseAddress));
}

PyObject *pyExportAllocationHandles(PyObject *self, PyObject *const *args,
                                    Py_ssize_t nargs) {
  (void)self;
  if (nargs < 2 || nargs > 4) {
    PyErr_Format(PyExc_TypeError,
                 "%s.export_allocation_handles expected 2 to 4 positional "
                 "arguments, got %zd",
                 kModuleName, nargs);
    return nullptr;
  }

  void *ptr = nullptr;
  drv::HandleType handleType = drv::HandleType::PosixFileDescriptor;
  if (!parseVoidPtrArg(args[0], &ptr) ||
      !parseShareableHandleTypeArg(args[1], "handle_type", &handleType))
    return nullptr;

  int writeOnce = nargs >= 3 ? PyObject_IsTrue(args[2]) : 0;
  if (writeOnce < 0)
    return nullptr;
  if (alloc && gsan::isWriteOnceAddress(reinterpret_cast<uintptr_t>(ptr),
                                        alloc->reserveBaseAddress) !=
                   static_cast<bool>(writeOnce)) {
    PyErr_SetString(PyExc_ValueError,
                    "write_once does not match the allocation mode");
    return nullptr;
  }
  int includeGranularity = nargs == 4 ? PyObject_IsTrue(args[3]) : 0;
  if (includeGranularity < 0)
    return nullptr;

  ShareableHandle realShareableHandle = {};
  ShareableHandle shadowShareableHandle = {};
  size_t allocSize = 0;
  int rc = gsanExportAllocationHandles(ptr, &realShareableHandle,
                                       &shadowShareableHandle, &allocSize,
                                       handleType, includeGranularity != 0);
  if (rc == -2) {
    PyErr_SetString(PyExc_ValueError,
                    "Non-default pools require include_granularity=True");
    return nullptr;
  }
  if (rc != 0) {
    PyErr_SetString(PyExc_RuntimeError, "gsanExportAllocationHandles failed.");
    return nullptr;
  }

  if (!includeGranularity)
    return Py_BuildValue(
        "(NNK)", shareableHandleToPyObject(realShareableHandle, handleType),
        shareableHandleToPyObject(shadowShareableHandle, handleType),
        static_cast<unsigned long long>(allocSize));
  return Py_BuildValue(
      "(NNKi)", shareableHandleToPyObject(realShareableHandle, handleType),
      shareableHandleToPyObject(shadowShareableHandle, handleType),
      static_cast<unsigned long long>(allocSize),
      gsan::getShadowGranularity(reinterpret_cast<uintptr_t>(ptr),
                                 alloc->reserveBaseAddress));
}

PyObject *pyExportAllocationMemhandleRegions(PyObject *self,
                                             PyObject *const *args,
                                             Py_ssize_t nargs) {
  (void)self;
  if (nargs != 1) {
    PyErr_Format(PyExc_TypeError,
                 "%s.export_allocation_memhandle_regions expected 1 positional "
                 "argument, got %zd",
                 kModuleName, nargs);
    return nullptr;
  }

  void *ptr = nullptr;
  if (!parseVoidPtrArg(args[0], &ptr))
    return nullptr;

  uintptr_t realPtr = 0;
  uintptr_t shadowPtr = 0;
  size_t realSize = 0;
  size_t shadowSize = 0;
  int rc = gsanExportAllocationMemhandleRegions(ptr, &realPtr, &realSize,
                                                &shadowPtr, &shadowSize);
  if (rc != 0) {
    PyErr_SetString(PyExc_RuntimeError,
                    "gsanExportAllocationMemhandleRegions failed.");
    return nullptr;
  }

  return Py_BuildValue("(KKKK)", static_cast<unsigned long long>(realPtr),
                       static_cast<unsigned long long>(realSize),
                       static_cast<unsigned long long>(shadowPtr),
                       static_cast<unsigned long long>(shadowSize));
}

PyObject *pyImportAllocationHandles(PyObject *self, PyObject *const *args,
                                    Py_ssize_t nargs) {
  (void)self;
  if (nargs < 5 || nargs > 7) {
    PyErr_Format(PyExc_TypeError,
                 "%s.import_allocation_handles expected 5 to 7 positional "
                 "arguments, got %zd",
                 kModuleName, nargs);
    return nullptr;
  }

  ShareableHandle realShareableHandle = {};
  ShareableHandle shadowShareableHandle = {};
  int device = 0;
  drv::HandleType handleType = drv::HandleType::PosixFileDescriptor;
  if (!parseIntArg(args[3], "device", &device) ||
      !parseShareableHandleTypeArg(args[4], "handle_type", &handleType) ||
      !parseShareableHandleArg(args[0], "real_handle", handleType,
                               &realShareableHandle) ||
      !parseShareableHandleArg(args[1], "shadow_handle", handleType,
                               &shadowShareableHandle)) {
    return nullptr;
  }

  size_t allocSize = PyLong_AsSize_t(args[2]);
  if (allocSize == static_cast<size_t>(-1) && PyErr_Occurred())
    return nullptr;

  int writeOnce = nargs >= 6 ? PyObject_IsTrue(args[5]) : 0;
  if (writeOnce < 0)
    return nullptr;
  int shadowGranularity = writeOnce ? 1 : gsan::kShadowMemGranularityBytes;
  if (nargs == 7 && !parseShadowGranularityArg(args[6], &shadowGranularity))
    return nullptr;

  void *ptr = gsanImportAllocationHandles(
      &realShareableHandle, &shadowShareableHandle, handleType, allocSize,
      device, shadowGranularity, writeOnce);
  if (ptr == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "gsanImportAllocationHandles failed.");
    return nullptr;
  }

  return PyLong_FromVoidPtr(ptr);
}

PyObject *pyExportRuntimeStateHandle(PyObject *self, PyObject *const *args,
                                     Py_ssize_t nargs) {
  (void)self;
  if (nargs != 2) {
    PyErr_Format(PyExc_TypeError,
                 "%s.export_runtime_state_handle expected 2 positional "
                 "arguments, got %zd",
                 kModuleName, nargs);
    return nullptr;
  }

  int device = 0;
  drv::HandleType handleType = drv::HandleType::PosixFileDescriptor;
  if (!parseIntArg(args[0], "device", &device) ||
      !parseShareableHandleTypeArg(args[1], "handle_type", &handleType))
    return nullptr;

  ShareableHandle shareableHandle = {};
  size_t allocSize = 0;
  int rc = gsanExportRuntimeStateHandle(device, &shareableHandle, &allocSize,
                                        handleType);
  if (rc != 0) {
    PyErr_SetString(PyExc_RuntimeError, "gsanExportRuntimeStateHandle failed.");
    return nullptr;
  }

  return Py_BuildValue("(NK)",
                       shareableHandleToPyObject(shareableHandle, handleType),
                       static_cast<unsigned long long>(allocSize));
}

PyObject *pyImportRuntimeStateHandle(PyObject *self, PyObject *const *args,
                                     Py_ssize_t nargs) {
  (void)self;
  if (nargs != 5) {
    PyErr_Format(PyExc_TypeError,
                 "%s.import_runtime_state_handle expected 5 positional "
                 "arguments, got %zd",
                 kModuleName, nargs);
    return nullptr;
  }

  ShareableHandle shareableHandle = {};
  int peerDevice = 0;
  int device = 0;
  drv::HandleType handleType = drv::HandleType::PosixFileDescriptor;
  if (!parseIntArg(args[2], "peer_device", &peerDevice) ||
      !parseIntArg(args[3], "device", &device) ||
      !parseShareableHandleTypeArg(args[4], "handle_type", &handleType) ||
      !parseShareableHandleArg(args[0], "handle", handleType,
                               &shareableHandle)) {
    return nullptr;
  }

  size_t allocSize = PyLong_AsSize_t(args[1]);
  if (allocSize == static_cast<size_t>(-1) && PyErr_Occurred())
    return nullptr;

  int rc = gsanImportRuntimeStateHandle(&shareableHandle, handleType, allocSize,
                                        peerDevice, device);
  if (rc != 0) {
    PyErr_SetString(PyExc_RuntimeError, "gsanImportRuntimeStateHandle failed.");
    return nullptr;
  }

  Py_RETURN_NONE;
}

PyMethodDef kGSanAllocatorMethods[] = {
    {"malloc", reinterpret_cast<PyCFunction>(pyMalloc), METH_FASTCALL,
     "Allocate GSan memory. Returns a CUDA pointer as an integer."},
    {"free", reinterpret_cast<PyCFunction>(pyFree), METH_FASTCALL,
     "Free GSan memory by pointer."},
    {"configure", reinterpret_cast<PyCFunction>(pyConfigure), METH_FASTCALL,
     "Configure GSan topology and runtime tuning fields."},
    {"freeze_config", reinterpret_cast<PyCFunction>(pyFreezeConfig),
     METH_FASTCALL, "Prevent later changes to the GSan allocator config."},
    {"has_live_allocations",
     reinterpret_cast<PyCFunction>(pyHasLiveAllocations), METH_NOARGS,
     "Return whether the GSan allocation reserve has live allocations."},
    {"supports_fabric_handles",
     reinterpret_cast<PyCFunction>(pySupportsFabricHandles), METH_FASTCALL,
     "Return whether a CUDA device supports fabric allocation handles."},
    {"reset", reinterpret_cast<PyCFunction>(pyReset), METH_FASTCALL,
     "Reset GSan runtime state when there are no live allocations."},
    {"get_reserve_pointer", reinterpret_cast<PyCFunction>(pyGetReservePointer),
     METH_FASTCALL, "Return the reserve base pointer as an integer."},
    {"get_reserve_size", reinterpret_cast<PyCFunction>(pyGetReserveSize),
     METH_NOARGS, "Return the reserve size in bytes."},
    {"get_shadow_size_bytes",
     reinterpret_cast<PyCFunction>(pyGetShadowSizeBytes), METH_NOARGS,
     "Return the shadow cell size in bytes."},
    {"get_global_state_pointer",
     reinterpret_cast<PyCFunction>(pyGetGlobalStatePointer), METH_NOARGS,
     "Return the pointer to the GSan global state region."},
    {"get_device_rank", reinterpret_cast<PyCFunction>(pyGetDeviceRank),
     METH_FASTCALL, "Return the configured logical GSan device rank."},
#if defined(GSAN_BACKEND_HIP)
    {"is_supported_hip_runtime_version",
     reinterpret_cast<PyCFunction>(pyIsSupportedHipRuntimeVersion),
     METH_FASTCALL,
     "Return whether GSan accepts the given HIP runtime version (as returned "
     "by hipRuntimeGetVersion)."},
#endif
    {"get_runtime_state_layout",
     reinterpret_cast<PyCFunction>(pyGetRuntimeStateLayout), METH_FASTCALL,
     "Return the per-device GSan runtime state layout."},
    {"is_write_once_allocation",
     reinterpret_cast<PyCFunction>(pyIsWriteOnceAllocation), METH_O,
     "Return the mode of a live allocation, accepting interior pointers."},
    {"export_allocation_handles",
     reinterpret_cast<PyCFunction>(pyExportAllocationHandles), METH_FASTCALL,
     "Export allocation handles for an existing allocation pointer."},
    {"export_allocation_memhandle_regions",
     reinterpret_cast<PyCFunction>(pyExportAllocationMemhandleRegions),
     METH_FASTCALL,
     "Export real and shadow allocation regions for an existing pointer."},
    {"import_allocation_handles",
     reinterpret_cast<PyCFunction>(pyImportAllocationHandles), METH_FASTCALL,
     "Import allocation handles and map into this process's VA space."},
    {"export_runtime_state_handle",
     reinterpret_cast<PyCFunction>(pyExportRuntimeStateHandle), METH_FASTCALL,
     "Export a runtime-state handle for a local device."},
    {"import_runtime_state_handle",
     reinterpret_cast<PyCFunction>(pyImportRuntimeStateHandle), METH_FASTCALL,
     "Import a peer runtime-state handle into this process's global-state VA."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef kGSanAllocatorModuleDef = {
    PyModuleDef_HEAD_INIT, "gsan_allocator", nullptr, -1, kGSanAllocatorMethods,
};

} // namespace

PyMODINIT_FUNC PyInit_gsan_allocator(void) {
  return PyModule_Create(&kGSanAllocatorModuleDef);
}
