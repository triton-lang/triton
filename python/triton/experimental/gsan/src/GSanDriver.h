#pragma once

// Thin driver shim so GSanAllocator.cc can target either the CUDA driver API
// or HIP. Addresses are uintptr_t on both sides; HIP's void* addresses are
// produced only at the call boundary. Allocation properties are always the
// same (pinned, on `device`, exportable as `handleType`), so they are built
// here rather than at every call site.
//
// HIP differences handled here:
// - hipMemAddressReserve ignores its alignment argument, so addressReserve
//   over-reserves and aligns the result manually; Reservation remembers the
//   raw range so addressFree can release all of it.
// - Some device is always current on HIP, so CurrentDeviceScope selects the
//   target device around work on a device's memory (memsets, copies) and
//   restores the previous device afterwards; another device cannot access that
//   memory.
// - A failing HIP call leaves a sticky "last error" that makes PyTorch's next
//   launch check fail. Failures that are expected and handled (out of memory,
//   which callers handle by freeing cached memory and retrying, and the
//   host-access probe) clear it, unless an earlier error was already pending,
//   which must stay visible to the application. Other failures leave it set.
// - ROCm PyTorch may read user memory directly from the host, so memSetAccess
//   can also grant host access where the device needs it (needsHostAccess).
// - Fabric handles are not supported.
// - HIP 7.2.x has VMM bugs (hipMemSetAccess
//   failing on reservations with mixed mapping sizes, and hipMemMap reporting
//   success on failure, which can leave shadow memory silently unmapped).
//   isSupportedRuntimeVersion refuses runtimes older than 7.16, the first
//   version validated with those bugs fixed.

#include <cstddef>
#include <cstdint>

#if defined(GSAN_BACKEND_HIP)
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif
#include <hip/hip_runtime_api.h>
#else
#include <cuda.h>
#endif

namespace gsan::drv {

#if defined(GSAN_BACKEND_HIP)

using Result = hipError_t;
using Handle = hipMemGenericAllocationHandle_t;
using Stream = hipStream_t;

inline constexpr Result kSuccess = hipSuccess;
inline constexpr Result kErrorNotInitialized = hipErrorNotInitialized;
inline constexpr Result kErrorInvalidDevice = hipErrorInvalidDevice;
inline constexpr Result kErrorInvalidValue = hipErrorInvalidValue;
inline constexpr Result kErrorNoDevice = hipErrorNoDevice;
inline constexpr Result kErrorNotSupported = hipErrorNotSupported;

#else

using Result = CUresult;
using Handle = CUmemGenericAllocationHandle;
using Stream = CUstream;

inline constexpr Result kSuccess = CUDA_SUCCESS;
inline constexpr Result kErrorNotInitialized = CUDA_ERROR_NOT_INITIALIZED;
inline constexpr Result kErrorInvalidDevice = CUDA_ERROR_INVALID_DEVICE;
inline constexpr Result kErrorInvalidValue = CUDA_ERROR_INVALID_VALUE;
inline constexpr Result kErrorNoDevice = CUDA_ERROR_NO_DEVICE;
inline constexpr Result kErrorNotSupported = CUDA_ERROR_NOT_SUPPORTED;

#endif

// Values match ShareableHandleType in _allocator.py and the CUDA enum.
enum class HandleType : int {
  PosixFileDescriptor = 0x1,
  Fabric = 0x8,
};

#if defined(GSAN_BACKEND_HIP)
// HIP has no fabric handles. Keep the union in GSanAllocator.cc the same size.
struct FabricHandle {
  unsigned char data[64];
};
inline constexpr bool kHasFabricHandles = false;
#else
using FabricHandle = CUmemFabricHandle;
inline constexpr bool kHasFabricHandles = true;
#endif

inline bool isSupportedHandleType(HandleType type) {
  return type == HandleType::PosixFileDescriptor ||
         (kHasFabricHandles && type == HandleType::Fabric);
}

// A virtual address reservation. `base` is the usable, aligned address; the
// raw range is what the driver actually reserved and what addressFree
// releases. They differ on HIP, which over-reserves to align `base`.
struct Reservation {
  uintptr_t base = 0;
  uintptr_t rawBase = 0;
  size_t rawSize = 0;
};

#if defined(GSAN_BACKEND_HIP)

// Runs `call`, a HIP call whose failures `isExpected` accepts as handled, and
// clears the sticky last error such a failure leaves; see the header comment.
// HIP cannot restore an error that was already pending, so then the new error
// stays in its place.
template <typename Call, typename IsExpected>
inline Result clearingExpectedError(Call call, IsExpected isExpected) {
  const bool errorPending = hipPeekAtLastError() != hipSuccess;
  Result err = call();
  if (err != kSuccess && isExpected(err) && !errorPending)
    (void)hipGetLastError();
  return err;
}

inline void *ptr(uintptr_t addr) { return reinterpret_cast<void *>(addr); }

inline hipMemAllocationProp makeProp(int device, HandleType type) {
  hipMemAllocationProp prop = {};
  prop.type = hipMemAllocationTypePinned;
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = device;
  prop.requestedHandleType = static_cast<hipMemAllocationHandleType>(type);
  return prop;
}

inline const char *errorString(Result err) { return hipGetErrorString(err); }

// HIP encodes runtime versions as major * 10000000 + minor * 100000 + patch.
inline constexpr int kMinRuntimeVersion = 7 * 10000000 + 16 * 100000;

inline Result runtimeVersion(int *version) {
  return hipRuntimeGetVersion(version);
}

// Whether GSan can use HIP runtime `version`; see the header comment.
inline bool isSupportedRuntimeVersion(int version) {
  return version >= kMinRuntimeVersion;
}

// Whether user memory on `device` should also be host-accessible. ROCm PyTorch
// reads small caching-allocator tensors (e.g. Tensor.item()) directly from the
// host only on large-BAR GPUs, assuming device memory is host-mapped as with
// hipMalloc. HIP has no attribute saying whether VMM mappings support host
// access, so on large-BAR GPUs granting it remains a probe (see memSetAccess).
inline Result needsHostAccess(int device, bool *needed) {
  int largeBar = 0;
  Result err =
      hipDeviceGetAttribute(&largeBar, hipDeviceAttributeIsLargeBar, device);
  *needed = largeBar != 0;
  return err;
}

inline Result deviceCount(int *count) { return hipGetDeviceCount(count); }

inline Result multiprocessorCount(int device, int *count) {
  return hipDeviceGetAttribute(count, hipDeviceAttributeMultiprocessorCount,
                               device);
}

inline Result supportsFabricHandles(int /*device*/, bool *supported) {
  *supported = false;
  return kSuccess;
}

inline Result allocationGranularity(int device, HandleType type,
                                    size_t *granularity) {
  auto prop = makeProp(device, type);
  return hipMemGetAllocationGranularity(granularity, &prop,
                                        hipMemAllocationGranularityMinimum);
}

// ROCm accepts but ignores the alignment argument, while GSan's address math
// relies on size-aligned reservations. Over-reserve and use the aligned
// subrange. `alignment` must be zero or a power of two.
inline Result addressReserve(Reservation *out, size_t size, size_t alignment) {
  void *raw = nullptr;
  Result err =
      hipMemAddressReserve(&raw, size + alignment, alignment, nullptr, 0);
  if (err != kSuccess)
    return err;
  auto rawBase = reinterpret_cast<uintptr_t>(raw);
  out->rawBase = rawBase;
  out->rawSize = size + alignment;
  out->base = alignment
                  ? (rawBase + alignment - 1) & ~(uintptr_t(alignment) - 1)
                  : rawBase;
  return kSuccess;
}

inline Result addressFree(const Reservation &reservation) {
  return hipMemAddressFree(ptr(reservation.rawBase), reservation.rawSize);
}

inline Result memCreate(Handle *handle, size_t size, int device,
                        HandleType type) {
  auto prop = makeProp(device, type);
  return clearingExpectedError(
      [&] { return hipMemCreate(handle, size, &prop, 0); },
      [](Result err) { return err == hipErrorOutOfMemory; });
}

inline Result memMap(uintptr_t addr, size_t size, Handle handle) {
  return hipMemMap(ptr(addr), size, /*offset*/ 0, handle, /*flags*/ 0);
}

// Grants `device` read/write access, and also the host if `hostAccess`.
// Granting host access is a probe: callers fall back to device-only access
// when it fails, so any failure then is expected.
inline Result memSetAccess(uintptr_t addr, size_t size, int device,
                           bool hostAccess = false) {
  hipMemAccessDesc descs[2] = {};
  descs[0].location.type = hipMemLocationTypeDevice;
  descs[0].location.id = device;
  descs[0].flags = hipMemAccessFlagsProtReadWrite;
  descs[1] = descs[0];
  descs[1].location.type = hipMemLocationTypeHost;
  descs[1].location.id = 0;
  auto call = [&] {
    return hipMemSetAccess(ptr(addr), size, descs, hostAccess ? 2 : 1);
  };
  if (!hostAccess)
    return call();
  return clearingExpectedError(call, [](Result) { return true; });
}

inline Result memUnmap(uintptr_t addr, size_t size) {
  return hipMemUnmap(ptr(addr), size);
}

inline Result memRelease(Handle handle) { return hipMemRelease(handle); }

inline Result exportHandle(void *out, Handle handle, HandleType type) {
  return hipMemExportToShareableHandle(
      out, handle, static_cast<hipMemAllocationHandleType>(type), 0);
}

inline Result importHandle(Handle *handle, void *osHandle, HandleType type) {
  return hipMemImportFromShareableHandle(
      handle, osHandle, static_cast<hipMemAllocationHandleType>(type));
}

inline Result memsetD8(uintptr_t addr, size_t size) {
  return hipMemsetD8(ptr(addr), 0, size);
}

inline Result memsetD8Async(uintptr_t addr, size_t size, Stream stream) {
  return hipMemsetD8Async(ptr(addr), 0, size, stream);
}

inline Result memcpyHtoD(uintptr_t dst, const void *src, size_t size) {
  return hipMemcpyHtoD(ptr(dst), const_cast<void *>(src), size);
}

inline Result streamSynchronize(Stream stream) {
  return hipStreamSynchronize(stream);
}

// Makes `device` current for the guard's lifetime and restores the previous
// device afterwards. HIP's context API is deprecated, so use the device API.
class DeviceGuard {
public:
  Result enter(int device) {
    Result err = hipGetDevice(&previous);
    if (err != kSuccess)
      return err;
    entered = true;
    return hipSetDevice(device);
  }
  Result synchronize() { return hipDeviceSynchronize(); }
  Result exit() {
    if (!entered)
      return kSuccess;
    entered = false;
    return hipSetDevice(previous);
  }
  ~DeviceGuard() { (void)exit(); }

private:
  int previous = 0;
  bool entered = false;
};

// Makes `device` current for the scope's lifetime. memsetD8, memcpyHtoD, and
// operations on the null stream do not name a device, so HIP runs them on the
// current device, which faults on memory that only `device` may access.
class CurrentDeviceScope {
public:
  Result enter(int device) { return guard.enter(device); }

private:
  DeviceGuard guard;
};

#else // CUDA

inline CUmemAllocationProp makeProp(int device, HandleType type) {
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;
  prop.requestedHandleTypes = static_cast<CUmemAllocationHandleType>(type);
  return prop;
}

inline const char *errorString(Result err) {
  const char *msg = "<unknown error>";
  cuGetErrorString(err, &msg);
  return msg;
}

// CUDA user memory is device-only; ROCm-specific host access is not needed.
inline Result needsHostAccess(int /*device*/, bool *needed) {
  *needed = false;
  return kSuccess;
}

inline Result deviceCount(int *count) { return cuDeviceGetCount(count); }

inline Result multiprocessorCount(int device, int *count) {
  CUdevice cuDevice = 0;
  Result err = cuDeviceGet(&cuDevice, device);
  if (err != kSuccess)
    return err;
  return cuDeviceGetAttribute(count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                              cuDevice);
}

inline Result supportsFabricHandles(int device, bool *supported) {
  CUdevice cuDevice = 0;
  Result err = cuDeviceGet(&cuDevice, device);
  if (err != kSuccess)
    return err;
  int value = 0;
  err = cuDeviceGetAttribute(
      &value, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, cuDevice);
  *supported = value != 0;
  return err;
}

inline Result allocationGranularity(int device, HandleType type,
                                    size_t *granularity) {
  auto prop = makeProp(device, type);
  return cuMemGetAllocationGranularity(granularity, &prop,
                                       CU_MEM_ALLOC_GRANULARITY_MINIMUM);
}

inline Result addressReserve(Reservation *out, size_t size, size_t alignment) {
  CUdeviceptr base = 0;
  Result err = cuMemAddressReserve(&base, size, alignment, /*addr*/ 0, 0);
  if (err != kSuccess)
    return err;
  out->base = out->rawBase = static_cast<uintptr_t>(base);
  out->rawSize = size;
  return kSuccess;
}

inline Result addressFree(const Reservation &reservation) {
  return cuMemAddressFree(reservation.rawBase, reservation.rawSize);
}

inline Result memCreate(Handle *handle, size_t size, int device,
                        HandleType type) {
  auto prop = makeProp(device, type);
  return cuMemCreate(handle, size, &prop, 0);
}

inline Result memMap(uintptr_t addr, size_t size, Handle handle) {
  return cuMemMap(addr, size, /*offset*/ 0, handle, /*flags*/ 0);
}

// Grants `device` read/write access. Host access is not supported here.
inline Result memSetAccess(uintptr_t addr, size_t size, int device,
                           bool hostAccess = false) {
  if (hostAccess)
    return kErrorNotSupported;
  CUmemAccessDesc desc = {};
  desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  desc.location.id = device;
  desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  return cuMemSetAccess(addr, size, &desc, 1);
}

inline Result memUnmap(uintptr_t addr, size_t size) {
  return cuMemUnmap(addr, size);
}

inline Result memRelease(Handle handle) { return cuMemRelease(handle); }

inline Result exportHandle(void *out, Handle handle, HandleType type) {
  return cuMemExportToShareableHandle(
      out, handle, static_cast<CUmemAllocationHandleType>(type), 0);
}

inline Result importHandle(Handle *handle, void *osHandle, HandleType type) {
  return cuMemImportFromShareableHandle(
      handle, osHandle, static_cast<CUmemAllocationHandleType>(type));
}

inline Result memsetD8(uintptr_t addr, size_t size) {
  return cuMemsetD8(addr, 0, size);
}

inline Result memsetD8Async(uintptr_t addr, size_t size, Stream stream) {
  return cuMemsetD8Async(addr, 0, size, stream);
}

inline Result memcpyHtoD(uintptr_t dst, const void *src, size_t size) {
  return cuMemcpyHtoD(dst, src, size);
}

inline Result streamSynchronize(Stream stream) {
  return cuStreamSynchronize(stream);
}

// Retains `device`'s primary context and makes it current for the guard's
// lifetime, then restores the previous context and releases the retain.
class DeviceGuard {
public:
  Result enter(int device) {
    Result err = cuCtxGetCurrent(&previous);
    if (err != kSuccess)
      return err;
    err = cuDevicePrimaryCtxRetain(&context, device);
    if (err != kSuccess)
      return err;
    retainedDevice = device;
    return cuCtxSetCurrent(context);
  }
  Result synchronize() { return cuCtxSynchronize(); }
  Result exit() {
    if (retainedDevice < 0)
      return kSuccess;
    Result err = cuCtxSetCurrent(previous);
    Result releaseErr = cuDevicePrimaryCtxRelease(retainedDevice);
    retainedDevice = -1;
    return err != kSuccess ? err : releaseErr;
  }
  ~DeviceGuard() { (void)exit(); }

private:
  CUcontext previous = nullptr;
  CUcontext context = nullptr;
  int retainedDevice = -1;
};

// Makes a context of `device` current for the scope's lifetime. memsetD8,
// memcpyHtoD, and null-stream operations run in the current context, which
// fails on memory that only `device` may access. Malloc may be called before
// anything has made a context current; adopt the primary context in that case
// and leave it current. A context of another device is restored on exit.
// Primary contexts are retained once and never released, so a context outlives
// the asynchronous shadow memset queued on it.
class CurrentDeviceScope {
public:
  Result enter(int device) {
    CUcontext current = nullptr;
    Result err = cuCtxGetCurrent(&current);
    if (err != kSuccess)
      return err;
    if (current) {
      CUdevice currentDevice = 0;
      err = cuCtxGetDevice(&currentDevice);
      if (err != kSuccess || currentDevice == device)
        return err;
    }
    CUcontext primary = nullptr;
    err = getPrimaryContext(device, &primary);
    if (err != kSuccess)
      return err;
    err = cuCtxSetCurrent(primary);
    if (err == kSuccess)
      previous = current;
    return err;
  }
  ~CurrentDeviceScope() {
    if (previous)
      (void)cuCtxSetCurrent(previous);
  }

private:
  static constexpr int kMaxDevices = 64;

  static Result getPrimaryContext(int device, CUcontext *ctx) {
    // Callers hold the allocator mutex, so the cache needs no lock.
    static CUcontext retained[kMaxDevices] = {};
    if (device < 0 || device >= kMaxDevices)
      return kErrorInvalidDevice;
    if (retained[device] == nullptr) {
      Result err = cuDevicePrimaryCtxRetain(&retained[device], device);
      if (err != kSuccess)
        return err;
    }
    *ctx = retained[device];
    return kSuccess;
  }

  CUcontext previous = nullptr;
};

#endif

} // namespace gsan::drv
