import functools
import os
import platform
import subprocess
import triton
from pathlib import Path
from triton import knobs
from triton._C.libtriton import amd
from triton._instrumentation import is_enabled
from triton.backends.compiler import GPUTarget
from triton.backends.driver import (
    GPUDriver,
    TensorDescABI,
    decompose_descriptor,
    expand_signature,
    get_kernel_argument_layout,
    wrap_handle_tensordesc_impl,
)
from triton.runtime import _allocation
from triton.runtime.build import compile_module_from_src
from triton._C.libtriton.gsan_testing import PER_DEVICE_STATE_STRIDE_BYTES as GSAN_PER_DEVICE_STATE_STRIDE

dirname = os.path.dirname(os.path.realpath(__file__))
include_dirs = [os.path.join(dirname, "include")]
PyTDMDescriptor = None
PyKernelArg = None
ARG_CONSTEXPR = None
ARG_KERNEL = None
ARG_TUPLE = None


def _find_already_mmapped_dylib_on_linux(lib_name):
    if platform.system() != "Linux":
        return None
    return amd.find_loaded_library(lib_name)


@functools.lru_cache()
def _get_path_to_hip_runtime_dylib():
    lib_name = "libamdhip64.so"

    # If we are told explicitly what HIP runtime dynamic library to use, obey that.
    if env_libhip_path := knobs.amd.libhip_path:
        if Path(env_libhip_path).name.startswith(lib_name) and os.path.isfile(env_libhip_path):
            return env_libhip_path
        raise RuntimeError(f"TRITON_LIBHIP_PATH '{env_libhip_path}' does not point to a valid {lib_name}")

    # A TheRock installation is a coherent SDK and must take precedence over
    # system ROCm. Do not silently mix it with a different HIP runtime that was
    # loaded earlier in the process.
    try:
        import rocm_sdk

        therock_libhip_path = str(rocm_sdk.find_libraries("amdhip64")[0])
    except (ImportError, ModuleNotFoundError, FileNotFoundError):
        therock_libhip_path = None
    if therock_libhip_path is not None:
        mmapped_path = _find_already_mmapped_dylib_on_linux(lib_name)
        if mmapped_path and not os.path.samefile(mmapped_path, therock_libhip_path):
            raise RuntimeError(f"TheRock provides '{therock_libhip_path}', but a different HIP runtime "
                               f"'{mmapped_path}' is already loaded; refusing to mix ROCm installations")
        return therock_libhip_path

    # If the shared object is already mmapped to address space, use it. This
    # also matches explicitly versioned names.
    mmapped_path = _find_already_mmapped_dylib_on_linux(lib_name)
    if mmapped_path:
        if os.path.exists(mmapped_path):
            return mmapped_path
        raise RuntimeError(f"memory mapped '{mmapped_path}' in process does not point to a valid {lib_name}")

    # In each location, prefer explicitly versioned names to pin the major
    # version.
    lib_names = [f"{lib_name}.7", f"{lib_name}.6", lib_name]

    paths = []

    def find_in_dir(d):
        for name in lib_names:
            f = os.path.join(d, name)
            if os.path.exists(f):
                return f
            paths.append(f)
        return None

    # Check backend
    if f := find_in_dir(os.path.join(os.path.dirname(__file__), "lib")):
        return f

    import site
    # First search the HIP runtime dynamic library packaged with PyTorch. It's very likely
    # that we run Triton together with PyTorch. This makes sure we use the same dynamic
    # library to avoid version mismatch.
    site_packages = site.getsitepackages()
    user_site = site.getusersitepackages()
    if site.ENABLE_USER_SITE:  # ENABLE_USER_SITE is initialized in getusersitepackages()
        site_packages = [user_site] + site_packages
    for path in site_packages:
        if f := find_in_dir(os.path.join(path, "torch", "lib")):
            return f

    # Then try to see if developer provides a HIP runtime dynamic library using LD_LIBARAY_PATH.
    env_ld_library_path = os.getenv("LD_LIBRARY_PATH")
    if env_ld_library_path:
        for d in env_ld_library_path.split(":"):
            if f := find_in_dir(d):
                return f

    # HIP_PATH should point to HIP SDK root if set
    env_hip_path = os.getenv("HIP_PATH")
    if env_hip_path:
        if f := find_in_dir(os.path.join(env_hip_path, "lib")):
            return f

    # if available, `hipconfig --path` prints the HIP SDK root
    try:
        hip_root = subprocess.check_output(["hipconfig", "--path"]).decode().strip()
        if hip_root:
            if f := find_in_dir(os.path.join(hip_root, "lib")):
                return f
    except (subprocess.CalledProcessError, FileNotFoundError):
        # hipconfig may not be available
        pass

    # ROCm lib dir based on env var
    env_rocm_path = os.getenv("ROCM_PATH")
    if env_rocm_path:
        if f := find_in_dir(os.path.join(env_rocm_path, "lib")):
            return f

    # Afterwards try to search the loader dynamic library resolution paths.
    libs = subprocess.check_output(["/sbin/ldconfig", "-p"]).decode(errors="ignore")
    # each line looks like the following:
    # libamdhip64.so.6 (libc6,x86-64) => /opt/rocm-6.0.2/lib/libamdhip64.so.6
    # libamdhip64.so (libc6,x86-64) => /opt/rocm-6.0.2/lib/libamdhip64.so
    for name in lib_names:
        locs = [line.split()[-1] for line in libs.splitlines() if line.strip().endswith("/" + name)]
        for loc in locs:
            if os.path.exists(loc):
                return loc
            paths.append(loc)

    # As a last resort, guess if we have it in some common installation path.
    if f := find_in_dir("/opt/rocm/lib/"):
        return f

    raise RuntimeError(f"cannot locate {lib_name} after attempted paths {paths}")


class HIPUtils(object):

    def __new__(cls):
        if not hasattr(cls, "instance"):
            cls.instance = super(HIPUtils, cls).__new__(cls)
        return cls.instance

    def __init__(self):
        libhip_path = _get_path_to_hip_runtime_dylib()
        src = Path(os.path.join(dirname, "driver.c")).read_text()
        # Just do a simple search and replace here instead of templates or format strings.
        # This way we don't need to escape-quote C code curly brackets and we can replace
        # exactly once.
        src = src.replace('/*py_libhip_search_path*/', libhip_path, 1)
        mod = compile_module_from_src(src=src, name="hip_utils", include_dirs=include_dirs)
        self.load_binary = mod.load_binary
        self.unload_module = mod.unload_module
        self.get_device_properties = mod.get_device_properties
        self.create_tdm_descriptor = mod.create_tdm_descriptor
        self.launch = mod.launch
        self.build_signature_metadata = mod.build_signature_metadata
        self.is_stream_capturing = mod.is_stream_capturing
        global PyTDMDescriptor
        global PyKernelArg
        global ARG_CONSTEXPR
        global ARG_KERNEL
        global ARG_TUPLE
        PyTDMDescriptor = mod.PyTDMDescriptor
        PyKernelArg = mod.PyKernelArg
        ARG_CONSTEXPR = mod.ARG_CONSTEXPR
        ARG_KERNEL = mod.ARG_KERNEL
        ARG_TUPLE = mod.ARG_TUPLE


# -------------------- Launcher ----------------------------
def ty_to_cpp(ty):
    if ty.startswith('*'):
        return "hipDeviceptr_t"
    if ty == "tensordesc":
        return "TDMDescriptor"
    return {
        "i1": "int8_t",
        "i8": "int8_t",
        "i16": "int16_t",
        "i32": "int32_t",
        "i64": "int64_t",
        "u1": "uint8_t",
        "u8": "uint8_t",
        "u16": "uint16_t",
        "u32": "uint32_t",
        "u64": "uint64_t",
        # Pass 16-bit floating-point scalars as raw bit patterns.
        "fp16": "uint16_t",
        "bf16": "uint16_t",
        "fp32": "float",
        "f32": "float",
        "fp64": "double",
    }[ty]


def annotate_arguments(signature):
    """
    This recreates the signature with annotations as C objects which can then
    be used to efficiently flatten tuples, and remove constexpr in the launcher.
    """
    annotated_arguments = []
    for sig in signature:
        if isinstance(sig, tuple):
            annotated_arguments.append((PyKernelArg(nested_tuple=annotate_arguments(sig), type=ARG_TUPLE)))
        elif sig != "constexpr":
            annotated_arguments.append(PyKernelArg(nested_tuple=None, type=ARG_KERNEL))
        else:
            annotated_arguments.append(PyKernelArg(nested_tuple=None, type=ARG_CONSTEXPR))
    return annotated_arguments


def make_tensordesc_arg(arg, tensordesc_metadata, base_args):
    """
    Translate a tensor descriptor argument into the appropriate list of kernel
    arguments. If `tensordesc_metadata` is provided, we will create a
    TDMDescriptor object. Otherwise, we decompose the tensor descriptor into
    base pointer, shape, strides, and padding flag. In both cases, we append the
    shape and strides at the end to match the expected kernel signature.
    """

    if tensordesc_metadata is None:
        return decompose_descriptor(arg)

    kernel_metadata = base_args[8]
    shape = arg.shape
    strides = arg.strides
    base = arg.base.data_ptr()

    elem_bits = tensordesc_metadata["elem_bits"]
    block_size = tensordesc_metadata["block_size"]
    pad_interval, pad_amount = 0, 0
    interval_padding_pairs = tensordesc_metadata.get("interval_padding_pairs", [])
    if interval_padding_pairs:
        assert len(interval_padding_pairs) == 1 and len(interval_padding_pairs[0]) == 2
        pad_interval, pad_amount = interval_padding_pairs[0]
    num_warps = kernel_metadata[0]

    driver = triton.runtime.driver.active
    assert isinstance(driver, HIPDriver)

    desc = driver.utils.create_tdm_descriptor(elem_bits, block_size, num_warps, pad_interval, pad_amount, shape,
                                              strides, base)

    return [desc, *shape, *strides]


def wrap_handle_tensordesc(launcher, signature, tensordesc_meta):
    """
    Wrap a kernel launcher function to handle tensor descriptor arguments.
    Use the provided `tensordesc_metadata` to determine whether to create
    TDMDescriptor objects or decompose the tensor descriptors.

    Args:
        launcher (callable): The original kernel launcher function.
        signature (Dict[int, str]): The kernel signature mapping argument indices to types.
        tensordesc_metadata (List[Dict] or None): The list of tensor descriptor metadata, following the order
                                                  of tensor descriptor arguments. If None, decompose tensor descriptors.
    Returns:
        launcher (callable): The wrapped kernel launcher function.
    """

    return wrap_handle_tensordesc_impl(launcher, signature, tensordesc_meta, make_tensordesc_arg)


class HIPLauncher(object):

    def __init__(self, src, metadata):
        signature = dict(src.signature)
        tensordesc_meta = getattr(metadata, "tensordesc_meta", None)

        # GSan-instrumented kernels take three extra arguments after the user
        # arguments (and before the scratch pointers), as on NVIDIA.
        self.num_ctas = metadata.num_ctas
        # Dynamic LDS bytes requested per launch, also used by GSan graph
        # nodes. All AMD LDS is static, so this is always 0.
        self.shared = 0
        self.gsan_reserved_lds = getattr(metadata, "gsan_reserved_lds", 0)
        self.gsan_enabled = is_enabled(metadata, "gsan")
        if self.gsan_enabled:
            signature["_gsan_globals_ptr"] = "*i8"
            signature["_gsan_launch_table_ptr"] = "*i8"
            signature["_gsan_launch_index"] = "i64"

        tensordesc_abi = TensorDescABI.HIP_TDM if tensordesc_meta else TensorDescABI.DECOMPOSED
        utils = triton.runtime.driver.active.utils
        expanded_signature = expand_signature(signature.values(), tensordesc_abi)
        self.arg_annotations = annotate_arguments(expanded_signature)
        self.kernel_signature = utils.build_signature_metadata(
            [ty for _, ty in get_kernel_argument_layout(signature.values(), tensordesc_abi)])
        self.launch = wrap_handle_tensordesc(utils.launch, signature, tensordesc_meta)
        self.launch_cooperative_grid = metadata.launch_cooperative_grid
        self.warp_size = metadata.warp_size
        # Check if cooperative groups are supported on the device.
        if self.launch_cooperative_grid:
            driver = triton.runtime.driver.active
            assert isinstance(driver, HIPDriver)
            device = driver.get_current_device()
            device_properties = driver.utils.get_device_properties(device)
            assert device_properties['cooperativeLaunch'], \
                "Cooperative launch requested but not supported by device"
        self.global_scratch_size = metadata.global_scratch_size
        self.global_scratch_align = metadata.global_scratch_align
        self.profile_scratch_size = metadata.profile_scratch_size
        self.profile_scratch_align = metadata.profile_scratch_align

    def __call__(self, gridX, gridY, gridZ, stream, function, kernel_metadata, launch_metadata, launch_enter_hook,
                 launch_exit_hook, *args):
        active_driver = triton.runtime.driver.active

        def allocate_scratch(size, align, allocator):
            if size > 0:
                grid_size = gridX * gridY * gridZ
                alloc_size = grid_size * size
                alloc_fn = allocator.get()
                return alloc_fn(alloc_size, align, stream)
            return None

        def allocate_default_profile_scratch(size, align):
            if size > 0:
                grid_size = gridX * gridY * gridZ
                alloc_size = grid_size * size
                return active_driver.allocate_default_profile_scratch(alloc_size, align, stream)
            return None

        global_scratch = allocate_scratch(self.global_scratch_size, self.global_scratch_align, _allocation._allocator)
        if _allocation.has_profile_allocator():
            profile_scratch = allocate_scratch(self.profile_scratch_size, self.profile_scratch_align,
                                               _allocation._profile_allocator)
        else:
            profile_scratch = allocate_default_profile_scratch(self.profile_scratch_size, self.profile_scratch_align)

        kernel_args = args
        if self.gsan_enabled:
            if active_driver.utils.is_stream_capturing(stream):
                raise RuntimeError("GSan does not support HIP graph capture")

            import triton.experimental.gsan._allocator as gsan_allocator
            import triton.experimental.gsan._stream_sync as gsan_stream_sync
            device = active_driver.get_current_device()
            if self.num_ctas > 1:
                layout = gsan_allocator.get_runtime_state_layout(device)
                # Every physically resident CTA needs an independent slot.
                # The per-CTA LDS reservation bounds all concurrent launches
                # by CU count times cluster size, regardless of grid size.
                props = active_driver.utils.get_device_properties(device)
                cu_count = props["multiprocessor_count"]
                lds_per_cu = props["shared_mem_per_multiprocessor"]
                if not props["clusterLaunch"] or not lds_per_cu or not self.gsan_reserved_lds:
                    raise RuntimeError("GSan cluster launch requires known HIP cluster/LDS capabilities")
                required_slots = cu_count * (lds_per_cu // self.gsan_reserved_lds)
                if layout["num_slots"] < required_slots:
                    raise RuntimeError(f"GSan cluster launch needs at least {required_slots} runtime slots; "
                                       f"configured {layout['num_slots']}. Configure num_slots before allocating "
                                       "GSan memory (and reduce clock_buffer_size if necessary).")
            device_rank = gsan_allocator.get_device_rank(device)
            gsan_state_ptr = gsan_allocator.get_global_state_pointer() + device_rank * GSAN_PER_DEVICE_STATE_STRIDE
            # AMD kernels never use PDL; the compiler sets tti.gsan_launch_pdl = 0.
            launch_table, launch_index = gsan_stream_sync.get_launch_state(device, stream)
            kernel_args = (*args, gsan_state_ptr, launch_table, launch_index)

        self.launch(self.launch_cooperative_grid, gridX, gridY, gridZ, stream, function, global_scratch,
                    profile_scratch, kernel_metadata, launch_metadata, launch_enter_hook, launch_exit_hook,
                    self.warp_size, self.arg_annotations, self.kernel_signature, kernel_args)


class HIPDriver(GPUDriver):

    def __init__(self):
        super().__init__()
        self.utils = HIPUtils()
        self.launcher_cls = HIPLauncher

    def get_device_interface(self):
        import torch
        return torch.cuda

    @staticmethod
    def is_active():
        import ctypes

        try:
            libhip = ctypes.CDLL(_get_path_to_hip_runtime_dylib())
            # AMD's reference for querying compute-capable devices:
            # https://rocm.docs.amd.com/projects/HIP/en/latest/doxygen/html/group___device.html
            get_device_count = libhip.hipGetDeviceCount
            get_device_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
            get_device_count.restype = ctypes.c_int
            count = ctypes.c_int()
            status = get_device_count(ctypes.byref(count))
            return status == 0 and count.value > 0
        except (RuntimeError, OSError, AttributeError, subprocess.CalledProcessError):
            return False

    def map_python_to_cpp_type(self, ty: str) -> str:
        return ty_to_cpp(ty)

    def get_current_target(self):
        device = self.get_current_device()
        device_properties = self.utils.get_device_properties(device)
        arch = knobs.runtime.override_arch or device_properties['arch']
        warp_size = device_properties['warpSize']
        return GPUTarget("hip", arch.split(':')[0], warp_size)

    def get_active_torch_device(self):
        import torch
        # when using hip devices, the device string in pytorch is "cuda"
        return torch.device("cuda", self.get_current_device())

    def get_benchmarker(self):
        from triton.testing import do_bench
        return do_bench

    def get_empty_cache_for_benchmark(self):
        import torch

        # It's the same as the Nvidia backend.
        cache_size = 256 * 1024 * 1024
        return torch.empty(int(cache_size // 4), dtype=torch.int, device='cuda')

    def clear_cache(self, cache):
        cache.zero_()
