from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language import target_info

from ._allocator import get_global_state_pointer
from triton._C.libtriton.gsan_testing import thread_state_address, PER_DEVICE_STATE_STRIDE_BYTES, GLOBAL_STATE_SIZE_BYTES, thread_state_stride_bytes
from ._testing import (decode_global_state_tensor, decode_shadow_cell_tensor, decode_thread_state_tensor,
                       is_write_once_address, shadow_cell_address, shadow_cell_size, shadow_granularity)
from ._utils import uint8_cuda_tensor_from_ptr


@triton.jit
def nanosleep(duration):
    duration = tl.to_tensor(duration)
    if target_info.is_hip():
        # s_sleep takes an immediate (units of 64 clocks), so the duration is
        # only a hint here.
        tl.inline_asm_elementwise("s_sleep 2\nv_mov_b32 $0, 0", "=v, v", [duration], tl.int32, is_pure=False, pack=1)
    else:
        tl.inline_asm_elementwise("nanosleep.u32 $1; mov.b32 $0, 0;", "=r, r", [duration], tl.int32, is_pure=False,
                                  pack=1)


@triton.jit
def atomic_poll(ptr, expect, sem: tl.constexpr = "relaxed", scope: tl.constexpr = "gpu"):
    while tl.atomic_add(ptr, 0, sem=sem, scope=scope) != expect:
        nanosleep(100)


def shadow_cell_tensor_from_address(real_address: int, *, device_index: int | None = None) -> torch.Tensor:
    if device_index is None:
        device_index = torch.cuda.current_device()
    shadow_ptr = shadow_cell_address(real_address)
    return uint8_cuda_tensor_from_ptr(shadow_ptr, shadow_cell_size(real_address), device_index)


def shadow_cell_from_address(real_address: int, *, device_index: int | None = None):
    return decode_shadow_cell_tensor(shadow_cell_tensor_from_address(real_address, device_index=device_index),
                                     write_once=is_write_once_address(real_address))


def global_state_tensor(*, device_index: int | None = None) -> torch.Tensor:
    if device_index is None:
        device_index = torch.cuda.current_device()
    ptr = get_global_state_pointer() + device_index * PER_DEVICE_STATE_STRIDE_BYTES
    return uint8_cuda_tensor_from_ptr(ptr, GLOBAL_STATE_SIZE_BYTES, device_index)


def global_state(*, device_index: int | None = None):
    return decode_global_state_tensor(global_state_tensor(device_index=device_index))


def thread_state_tensor(participant: int, *, device_index: int | None = None) -> torch.Tensor:
    if device_index is None:
        device_index = torch.cuda.current_device()
    gs = global_state(device_index=device_index)
    ptr = thread_state_address(
        get_global_state_pointer() + device_index * PER_DEVICE_STATE_STRIDE_BYTES,
        gs.num_threads,
        gs.clock_buffer_size,
        participant,
    )
    size = thread_state_stride_bytes(gs.num_threads, gs.clock_buffer_size)
    return uint8_cuda_tensor_from_ptr(ptr, size, device_index)


def thread_state_from_participant(participant: int, *, device_index: int | None = None):
    if device_index is None:
        device_index = torch.cuda.current_device()
    gs = global_state(device_index=device_index)
    return decode_thread_state_tensor(
        thread_state_tensor(participant, device_index=device_index),
        gs.num_threads,
        gs.clock_buffer_size,
    )


def shadow_tensor_for(real: torch.Tensor) -> torch.Tensor:
    real_ptr = real.data_ptr()
    shadow_ptr = shadow_cell_address(real_ptr)
    nbytes = real.untyped_storage().nbytes()
    num_cells = triton.cdiv(nbytes, shadow_granularity(real_ptr))
    shadow_size = num_cells * shadow_cell_size(real_ptr)
    return uint8_cuda_tensor_from_ptr(shadow_ptr, shadow_size, real.device.index)


@triton.jit
def store_one_i32(ptr):
    tl.store(ptr, 1)


@triton.jit
def load_one_i32(ptr, out_ptr):
    value = tl.load(ptr)
    tl.store(out_ptr, value)


class ExplicitGraph:
    """Small CUDA/HIP graph launcher for GSan regression tests (no stream capture)."""

    def __init__(self, plan):
        import ctypes as C

        self.C = C
        self.hip = torch.version.hip is not None
        if self.hip:
            from triton.backends.amd.driver import _get_path_to_hip_runtime_dylib
            self.cuda = C.CDLL(_get_path_to_hip_runtime_dylib())
        else:
            self.cuda = C.CDLL("libcuda.so.1")
        self.plan = plan
        self.graph = C.c_void_p()
        self.executable = C.c_void_p()
        self.nodes = []
        self.compiled = []
        self.parameters = []

        class Params(C.Structure):
            _fields_ = [("func", C.c_void_p), ("grid_x", C.c_uint), ("grid_y", C.c_uint), ("grid_z", C.c_uint),
                        ("block_x", C.c_uint), ("block_y", C.c_uint), ("block_z", C.c_uint), ("shared", C.c_uint),
                        ("args", C.POINTER(C.c_void_p)), ("extra", C.c_void_p), ("kernel", C.c_void_p),
                        ("context", C.c_void_p)]

        if self.hip:

            class Dim3(C.Structure):
                _fields_ = [("x", C.c_uint), ("y", C.c_uint), ("z", C.c_uint)]

            class HIPParams(C.Structure):
                _fields_ = [("blockDim", Dim3), ("extra", C.c_void_p), ("func", C.c_void_p), ("gridDim", Dim3),
                            ("kernelParams", C.POINTER(C.c_void_p)), ("shared", C.c_uint)]

            self.Dim3 = Dim3
            Params = HIPParams
        self.Params = Params
        self._call("cuGraphCreate", C.byref(self.graph), C.c_uint(0))
        begin, self.end_spec = plan.boundary_kernels
        self.begin_node = self._add(begin, ())

    def _call(self, name, *args):
        if self.hip:
            name = {
                "cuGraphAddKernelNode_v2": "hipGraphAddKernelNode", "cuGraphExecKernelNodeSetParams_v2":
                "hipGraphExecKernelNodeSetParams", "cuGraphInstantiateWithFlags": "hipGraphInstantiateWithFlags"
            }.get(name, "hip" + name[2:])
        status = getattr(self.cuda, name)(*args)
        if status:
            detail = ""
            if self.hip:
                self.cuda.hipGetErrorString.restype = self.C.c_char_p
                detail = ": " + self.cuda.hipGetErrorString(status).decode()
            raise RuntimeError(f"{name} failed with GPU driver error {status}{detail}")

    def _params(self, spec):
        C = self.C
        values = (C.c_uint64 * len(spec.arguments))(*spec.arguments)
        pointers = (C.c_void_p * len(values))(*(C.addressof(values) + i * 8 for i in range(len(values))))
        if self.hip:
            params = self.Params(self.Dim3(spec.block, 1, 1), None, spec.function, self.Dim3(spec.grid, 1, 1), pointers,
                                 spec.shared)
        else:
            params = self.Params(spec.function, spec.grid, 1, 1, spec.block, 1, 1, spec.shared, pointers, None, None,
                                 None)
        return params, values, pointers

    def _add(self, spec, dependencies):
        C = self.C
        node = C.c_void_p()
        deps = (C.c_void_p * len(dependencies))(*(dep.value for dep in dependencies))
        params, values, pointers = self._params(spec)
        self._call("cuGraphAddKernelNode_v2", C.byref(node), self.graph, deps, C.c_size_t(len(dependencies)),
                   C.byref(params))
        self.parameters.append((params, values, pointers))
        return node

    def add_kernel(self, compiled, arguments, grid):
        from .graph import KernelLaunch

        C = self.C
        index = len(self.nodes)
        node = self.plan.nodes[index]
        if self.hip and node.programmatic_dependencies:
            raise ValueError("HIP does not support NVIDIA programmatic graph dependencies")
        assert compiled.metadata.num_ctas == 1
        assert not compiled.metadata.global_scratch_size and not compiled.metadata.profile_scratch_size
        compiled._init_handles()
        self.compiled.append(compiled)
        values = tuple(arg.data_ptr() if hasattr(arg, "data_ptr") else arg for arg in arguments)
        spec = KernelLaunch(compiled.function, grid,
                            compiled.metadata.num_warps * getattr(compiled.metadata, "warp_size", 32),
                            getattr(compiled.run, "shared", compiled.metadata.shared),
                            (*values, *self.plan.node_launch_args(index), 0, 0))
        deps = tuple(self.nodes[j] for j in node.dependencies)
        if not node.dependencies and not node.programmatic_dependencies:
            deps = (self.begin_node, )
        result = self._add(spec, deps)
        for predecessor in node.programmatic_dependencies:
            # from_port=programmatic, to_port=default, type=programmatic.
            edge = (C.c_ubyte * 8)(1, 0, 1, 0, 0, 0, 0, 0)
            self._call("cuGraphAddDependencies_v2", self.graph, C.byref(self.nodes[predecessor]), C.byref(result),
                       C.byref(edge), C.c_size_t(1))
        self.nodes.append(result)

    def instantiate(self):
        C = self.C
        assert len(self.nodes) == len(self.plan.nodes)
        self.end_node = self._add(self.end_spec, self.nodes or (self.begin_node, ))
        self._call("cuGraphInstantiateWithFlags", C.byref(self.executable), self.graph, C.c_uint64(0))

    def launch(self, stream=None, dependencies=()):
        C = self.C
        if stream is None:
            stream = torch.cuda.current_stream()
        prepared = self.plan.prepare_launch(stream.cuda_stream, dependencies)
        attempted_submission = False
        try:
            for node, spec in ((self.begin_node, prepared.begin), (self.end_node, prepared.end)):
                params, _values, _pointers = self._params(spec)
                self._call("cuGraphExecKernelNodeSetParams_v2", self.executable, node, C.byref(params))
            attempted_submission = True
            self._call("cuGraphLaunch", self.executable, C.c_void_p(stream.cuda_stream))
        except BaseException:
            # A launch error may follow partial submission; retain live storage.
            prepared.finish(submitted=attempted_submission)
            raise
        prepared.finish()
        return prepared.completion

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.executable.value:
            self._call("cuGraphExecDestroy", self.executable)
        self._call("cuGraphDestroy", self.graph)
        self.plan.close()
