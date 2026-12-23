import expecttest
import math
import pytest
import re
import triton
from dataclasses import replace

from triton.backends.compiler import GPUTarget
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.language._core import _unwrap_if_constexpr, builtin
from triton.experimental.gluon.language.nvidia import blackwell
from triton.experimental.gluon.language.nvidia import hopper
from triton.experimental.gluon.language.nvidia import rubin
from triton.experimental.gluon.language.nvidia.ampere import mbarrier as ampere_mbarrier
from triton.experimental.gluon.language.nvidia.hopper import cluster
from triton.experimental.gluon.language.nvidia.blackwell import mbarrier, tma, TensorMemoryLayout, TensorMemoryScalesLayout, async_copy
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from triton.experimental.gluon.language.amd import _layouts as amd_layouts
from triton.experimental.gluon.language.amd.cdna4 import async_copy as cdna4_async_copy
from triton.experimental.gluon.language.amd.cdna5 import buffer as cdna5_buffer
from triton.experimental.gluon.language.amd.cdna5 import async_copy as cdna5_async_copy
from triton.experimental.gluon.language.amd.cdna5 import mbarrier as cdna5_mbarrier
from triton.experimental.gluon.language.amd.cdna5 import cluster as cdna5_cluster
from triton.experimental.gluon.language.amd.cdna5 import (
    PartitionedSharedLayout,
    make_partitioned_dot_layouts,
)
from triton.experimental.gluon.language.extra import libdevice

from triton._filecheck import filecheck_test, run_filecheck_test, run_parser
from triton.runtime.jit import MockTensor
import triton.language as tl
from triton.compiler.errors import CompilationError, CompileTimeAssertionFailure


@filecheck_test
@gluon.jit
def test_chained_comparison_range():
    layout: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [4], [0])
    x = ttgl.arange(0, 128, layout=layout)
    # CHECK: [[LOW:%.*]] = arith.cmpi
    # CHECK: [[HIGH:%.*]] = arith.cmpi
    # CHECK: arith.andi [[LOW]], [[HIGH]] : tensor<128xi1, #blocked>
    result = 0 <= x <= 8
    ttgl.static_assert(result.type == ttgl.distributed_type(ttgl.int1, [128], layout))


@filecheck_test
@gluon.jit
def test_gdc_arch_exports():
    # CHECK-LABEL: test_gdc_arch_exports
    # CHECK: tt.grid_dependency_wait
    # CHECK-NEXT: tt.grid_dependency_launch_dependents
    hopper.gdc.wait()
    hopper.gdc.launch_dependents()
    # CHECK-NEXT: tt.grid_dependency_wait
    # CHECK-NEXT: tt.grid_dependency_launch_dependents
    blackwell.gdc.wait()
    blackwell.gdc.launch_dependents()
    # CHECK-NEXT: tt.grid_dependency_wait
    # CHECK-NEXT: tt.grid_dependency_launch_dependents
    rubin.gdc.wait()
    rubin.gdc.launch_dependents()


@filecheck_test
@gluon.jit
def test_atomic_poll_tensor():
    # CHECK-LABEL: test_atomic_poll_tensor
    layout: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [4], [0])
    offsets = ttgl.arange(0, 128, layout=layout)
    ptrs = offsets.to(ttgl.int64).to(ttgl.pointer_type(ttgl.int32), bitcast=True)
    # CHECK: tt.atomic_poll acquire, gpu, {{.*}} : tensor<128x!tt.ptr<i32>, #blocked>, tensor<128xi32, #blocked> -> tensor<128xi1, #blocked>
    result = ttgl.atomic_poll(ptrs, 1)
    ttgl.static_assert(result.type.layout == layout)
    # CHECK: tt.atomic_poll acquire, gpu, {{.*}} timeout {{.*}} : tensor<128x!tt.ptr<i32>, #blocked>, tensor<128xi32, #blocked> -> tensor<128xi1, #blocked>
    ttgl.atomic_poll(ptrs, offsets, timeout_ns=0)


TARGET_PAT = re.compile('ttg.target = "[^"]*"')
# HIP backend can add this attribute to function parameters
PTRRANGE_PAT = re.compile('(, )?tt.pointer_range = 32 : i32')
LIBDEVICE_PAT = re.compile('{libname = "", libpath = "", pure = true, symbol = "__.*"}')

BLACKWELL_TARGET = GPUTarget("cuda", 100, 32)
RUBIN_TARGET = GPUTarget("cuda", 107, 32)
HOPPER_TARGET = GPUTarget("cuda", 90, 32)
AMPERE_TARGET = GPUTarget("cuda", 80, 32)
HIP_TARGET_RDNA3 = GPUTarget("hip", "gfx1100", 32)
HIP_TARGET_RDNA4 = GPUTarget("hip", "gfx1200", 32)
HIP_TARGET_CDNA3 = GPUTarget("hip", "gfx942", 64)
HIP_TARGET_CDNA4 = GPUTarget("hip", "gfx950", 64)
HIP_TARGET_CDNA5 = GPUTarget("hip", "gfx1250", 32)

ALL_TARGETS = [AMPERE_TARGET, HOPPER_TARGET, BLACKWELL_TARGET, HIP_TARGET_RDNA4]
ALL_MULTICTA_TARGETS = [HOPPER_TARGET, BLACKWELL_TARGET, HIP_TARGET_CDNA5]


def anonymize_ir(ir):
    ir = TARGET_PAT.sub('ttg.target = "..."', ir)
    ir = PTRRANGE_PAT.sub('', ir)
    ir = LIBDEVICE_PAT.sub('{libname = "", libpath = "", pure = true, symbol = "..."}', ir)
    return ir


def make_args(*args, **kwargs):
    return args, kwargs


@gluon.constexpr_function
def _inline_asm_frontend_generator(outputs, inputs):
    values, scalar = outputs
    x, bias = inputs
    return ("\n".join(f"add.u32 {dst}, {src}, {bias[0]};" for dst, src in zip(values, x)) +
            f"\nmov.u32 {scalar[0]}, {bias[0]};")


@gluon.jit
def _inline_asm_frontend_kernel(ASM: ttgl.constexpr, CONSTRAINTS: ttgl.constexpr):
    x = ttgl.arange(0, 512, layout=ttgl.BlockedLayout([4], [32], [4], [0]))
    y, scalar = ttgl.inline_asm(ASM, CONSTRAINTS, [x, 17], (x.type, ttgl.uint32), is_pure=True)
    return y, scalar


@pytest.mark.parametrize("generated", [False, True])
def test_inline_asm_frontend_operands(generated):
    expected = "\n".join(f"add.u32 ${i}, ${5 + i}, $9;" for i in range(4)) + "\nmov.u32 $4, $9;"
    asm = _inline_asm_frontend_generator if generated else expected
    constraints = ("=&r", "=r", "r", "r") if generated else ",".join(["=&r"] * 4 + ["=r"] + ["r"] * 5)
    mod = run_parser(_inline_asm_frontend_kernel, *make_args(asm, constraints), target=BLACKWELL_TARGET)
    text = mod.str_nodebug()
    assert 'ttg.inline_asm "add.u32 $0, $5, $9;' in text
    assert "mov.u32 $4, $9;" in text
    assert 'constraints = "=&r,=&r,=&r,=&r,=r,r,r,r,r,r"' in text
    assert 'pure = true' in text
    assert '-> (tensor<512xi32, #blocked>, i32)' in text


@gluon.constexpr_function
def _inline_asm_bad_generator(outputs, inputs):
    return 17


def test_inline_asm_frontend_invalid_generator():
    with pytest.raises(CompilationError, match="returning a string"):
        run_parser(_inline_asm_frontend_kernel, *make_args(_inline_asm_bad_generator, ("=&r", "=r", "r", "r")),
                   target=BLACKWELL_TARGET)


def test_inline_asm_frontend_invalid_constraints():
    with pytest.raises(CompilationError, match="one constraint per output and input group"):
        run_parser(_inline_asm_frontend_kernel, *make_args(_inline_asm_frontend_generator, ("=r", )),
                   target=BLACKWELL_TARGET)


@pytest.mark.parametrize("layout", [ttgl.AutoLayout(), ttgl.CoalescedLayout()])
def test_inline_asm_frontend_unresolved_layout(layout):

    @gluon.jit
    def kernel(LAYOUT: ttgl.constexpr):
        x = ttgl.full([128], 0, ttgl.int32, LAYOUT)
        return ttgl.inline_asm("mov.u32 $0, $1;", "=r,r", [x], x.type, is_pure=True)

    with pytest.raises(CompilationError, match="explicit distributed tensor layouts"):
        run_parser(kernel, *make_args(layout), target=BLACKWELL_TARGET)


@gluon.jit
def convert_layout_kernel(XBLOCK: ttgl.constexpr, layout_a: ttgl.constexpr, layout_b: ttgl.constexpr):
    x = ttgl.arange(0, XBLOCK, layout=layout_a)
    res = ttgl.convert_layout(x, layout_b)  # noqa: F841


@pytest.mark.parametrize("target", ALL_TARGETS)
def test_convert_layout(target):
    layout_a = ttgl.BlockedLayout(size_per_thread=[1], threads_per_warp=[32], warps_per_cta=[4], order=[0])
    layout_b = ttgl.SliceLayout(
        1, ttgl.BlockedLayout(size_per_thread=[1, 1], threads_per_warp=[1, 32], warps_per_cta=[1, 4], order=[1, 0]))
    mod = run_parser(
        convert_layout_kernel,
        *make_args(128, layout_a, layout_b, num_warps=layout_a.warps_per_cta[0]),
        target=target,
    )
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @convert_layout_kernel() attributes {noinline = false} {
    %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked>
    %1 = ttg.convert_layout %0 : tensor<128xi32, #blocked> -> tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    tt.return
  }
}
""")


@pytest.mark.parametrize("num_ctas", [1, 2, 4])
@pytest.mark.parametrize("container", [list, tuple])
def test_layout_nested_constexpr_containers(num_ctas, container):

    @gluon.jit
    def add(a, b):
        return a + b

    @gluon.jit
    def kernel(Out, NUM_CTAS: ttgl.constexpr, EXPECTED: ttgl.constexpr):
        layout: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [16], [0],
                                                    cga_layout=[[0]] * (NUM_CTAS.bit_length() - 1))
        ttgl.static_assert(layout == EXPECTED)
        ttgl.static_assert(EXPECTED == layout)
        x = ttgl.arange(0, 16, layout=layout)
        prefix = ttgl.associative_scan(x, 0, add)
        # The scan's inferred layout contains Python lists instead of JIT tuples.
        ttgl.static_assert(prefix.type.layout == layout)
        ttgl.store(Out + x, prefix - x)

    cga_layout = container(container([0]) for _ in range(num_ctas.bit_length() - 1))
    expected = ttgl.BlockedLayout([1], [32], [16], [0], cga_layout=cga_layout)
    run_parser(kernel, *make_args(MockTensor(ttgl.int32), num_ctas, expected, num_warps=16, num_ctas=num_ctas),
               target=BLACKWELL_TARGET)


@gluon.jit
def simple_ops_kernel(arg: tl.int32):
    ttgl.assume(arg > 1)
    ttgl.device_print("arg: ", arg)


@pytest.mark.parametrize("target", ALL_TARGETS)
def test_simple_ops(target):
    arg = 100
    mod = run_parser(
        simple_ops_kernel,
        *make_args(arg),
        target=target,
    )
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @simple_ops_kernel(%arg0: i32) attributes {noinline = false} {
    %c1_i32 = arith.constant 1 : i32
    %0 = arith.cmpi sgt, %arg0, %c1_i32 : i32
    llvm.intr.assume %0 : i1
    tt.print " arg: " {hex = false, isSigned = array<i32: 1>} : %arg0 : i32
    tt.return
  }
}
""")


@filecheck_test
@gluon.jit
def test_histogram_frontend():
    # CHECK: #blocked = #ttg.blocked
    # CHECK-LABEL: test_histogram_frontend
    layout: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [4], [0])
    x = ttgl.arange(0, 256, layout=layout)
    m = x < 128
    # CHECK: tt.histogram %{{.*}}, %{{.*}} : tensor<256xi32, #blocked> -> tensor<512xi32, #blocked>
    _ = ttgl.histogram(x, 512, mask=m, layout=layout)


@filecheck_test
@gluon.jit
def test_convert_layout_assert_trivial():
    # CHECK: test_convert_layout_assert_trivial
    parent_layout: ttgl.constexpr = ttgl.BlockedLayout([1, 128], [32, 1], [4, 1], [0, 1])
    slice_layout: ttgl.constexpr = ttgl.SliceLayout(1, parent_layout)
    equiv_layout: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [4], [0])

    value = ttgl.arange(0, 128, layout=slice_layout)
    # CHECK: ttg.convert_layout
    ttgl.convert_layout(value, equiv_layout, assert_trivial=True)


@pytest.mark.parametrize("target", ALL_TARGETS)
def test_convert_layout_not_trivial(target):

    @gluon.jit
    def kernel(src_layout: ttgl.constexpr, dst_layout: ttgl.constexpr):
        value = ttgl.arange(0, 128, layout=src_layout)
        ttgl.convert_layout(value, dst_layout, assert_trivial=True)

    with pytest.raises(CompilationError) as e:
        src_layout = ttgl.BlockedLayout([2], [32], [4], [0])
        dst_layout = ttgl.BlockedLayout([1], [32], [4], [0])
        run_parser(kernel, *make_args(src_layout, dst_layout), target=target)

    assert "layout conversion from BlockedLayout(size_per_thread=[2]" in str(e.value.__cause__)
    assert "to BlockedLayout(size_per_thread=[1]" in str(e.value.__cause__)
    assert "is not trivial" in str(e.value.__cause__)

    with pytest.raises(CompilationError) as e:
        src_layout = ttgl.BlockedLayout([2], [32], [4], [0])
        dst_layout = ttgl.AutoLayout()
        run_parser(kernel, *make_args(src_layout, dst_layout), target=target)

    assert "layout conversion from BlockedLayout(size_per_thread=[2]" in str(e.value.__cause__)
    assert "to AutoLayout() is not trivial" in str(e.value.__cause__)

    with pytest.raises(CompilationError) as e:
        src_layout: ttgl.constexpr = ttgl.AutoLayout()
        dst_layout: ttgl.constexpr = ttgl.BlockedLayout([2], [32], [4], [0])
        run_parser(kernel, *make_args(src_layout, dst_layout), target=target)

    assert "layout conversion from AutoLayout()" in str(e.value.__cause__)
    assert "to BlockedLayout(size_per_thread=[2]" in str(e.value.__cause__)
    assert "is not trivial" in str(e.value.__cause__)


@gluon.jit
def shared_memory_kernel(XBLOCK: ttgl.constexpr, YBLOCK: ttgl.constexpr, layout_a: ttgl.constexpr,
                         layout_b: ttgl.constexpr, smem_layout: ttgl.constexpr):
    unused = ttgl.allocate_shared_memory(ttgl.int32, [XBLOCK, YBLOCK], smem_layout)
    a = ttgl.full([XBLOCK, YBLOCK], 0, ttgl.int32, layout_a)
    ttgl.static_assert(a.numel == unused.numel)
    ttgl.static_assert(unused.numel == XBLOCK * YBLOCK)
    mem = ttgl.allocate_shared_memory(ttgl.int32, a.shape, smem_layout, a)
    b = mem.load(layout_b)  # noqa: F841
    mem.store(a)
    unused._keep_alive()


@pytest.mark.parametrize("target", ALL_TARGETS)
def test_shared_memory(target):
    layout_a = ttgl.BlockedLayout(size_per_thread=[1, 1], threads_per_warp=[1, 32], warps_per_cta=[4, 1], order=[1, 0])
    layout_b = ttgl.BlockedLayout(size_per_thread=[1, 4], threads_per_warp=[1, 32], warps_per_cta=[4, 1], order=[1, 0])
    smem_layout = ttgl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=32, rank=2)
    mod = run_parser(
        shared_memory_kernel,
        *make_args(8, 32, layout_a, layout_b, smem_layout, num_warps=layout_a.warps_per_cta[0]),
        target=target,
    )
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @shared_memory_kernel() attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<8x32xi32, #shared, #smem, mutable>
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<0> : tensor<8x32xi32, #blocked>
    %1 = ttg.local_alloc %cst : (tensor<8x32xi32, #blocked>) -> !ttg.memdesc<8x32xi32, #shared, #smem, mutable>
    %2 = ttg.local_load %1 : !ttg.memdesc<8x32xi32, #shared, #smem, mutable> -> tensor<8x32xi32, #blocked1>
    ttg.local_store %cst, %1 : tensor<8x32xi32, #blocked> -> !ttg.memdesc<8x32xi32, #shared, #smem, mutable>
    ttg.local_dealloc %0 : !ttg.memdesc<8x32xi32, #shared, #smem, mutable>
    tt.return
  }
}
""")


@gluon.jit
def allocate_with_nvmma_layout(layout: ttgl.constexpr):
    if layout.rank == 2:
        shape: ttgl.constexpr = [16, 16]
    else:
        shape: ttgl.constexpr = [2, 16, 16]
    smem = ttgl.allocate_shared_memory(ttgl.float16, shape, layout)
    smem._keep_alive()


@gluon.jit
def nvmma_layout_rank_kernel():
    rank2: ttgl.constexpr = ttgl.NVMMASharedLayout(swizzle_byte_width=32, element_bitwidth=16, rank=2)
    rank3: ttgl.constexpr = ttgl.NVMMASharedLayout(swizzle_byte_width=32, element_bitwidth=16, rank=3)
    allocate_with_nvmma_layout(rank2)
    allocate_with_nvmma_layout(rank3)


def test_nvmma_layout_rank_mangling():
    module = run_parser(nvmma_layout_rank_kernel, target=HOPPER_TARGET)
    module_text = module.str_nodebug()

    assert module_text.count("tt.func private @test_frontend.allocate_with_nvmma_layout") == 2
    assert "!ttg.memdesc<16x16xf16" in module_text
    assert "!ttg.memdesc<2x16x16xf16" in module_text


@gluon.jit
def anchor_tmem_linear_layout(ll: ttgl.constexpr):
    pass


@gluon.jit
def tmem_linear_layout_kernel():
    layout_a: ttgl.constexpr = ttgl.to_linear_layout(TensorMemoryLayout(block=(128, 128), col_stride=1), (128, 128))
    layout_b: ttgl.constexpr = ttgl.to_linear_layout(TensorMemoryLayout(block=(64, 64), col_stride=1), (128, 128))
    anchor_tmem_linear_layout(layout_a)
    anchor_tmem_linear_layout(layout_b)


def test_tmem_linear_layout_mangling():
    # Layouts with the same shape but different bases must get distinct
    # specializations of the nested function. The mangled names contain
    # non-identifier characters, so the symbols are printed quoted.
    module = run_parser(tmem_linear_layout_kernel, target=BLACKWELL_TARGET)
    module_text = module.str_nodebug()

    specializations = re.findall(r'tt\.func private @"?test_frontend\.anchor_tmem_linear_layout', module_text)
    assert len(specializations) == 2


@filecheck_test
@gluon.jit
def test_shared_atomic_scatter_rmw():
    # CHECK: [[SMEM:%.*]] = ttg.local_alloc : () -> !ttg.memdesc<8x32xi32
    # CHECK: [[INDICES:%.*]] = arith.addi
    # CHECK: [[VALUES:%.*]] = arith.constant dense<1> : tensor<8x32xi32, #blocked>
    # CHECK: [[MASK:%.*]] = arith.constant dense<true> : tensor<8x32xi1, #blocked>
    # CHECK: ttg.local_atomic_scatter_rmw add, [[SMEM]][[[INDICES]]], [[VALUES]], [[MASK]]
    # CHECK: ttg.local_atomic_scatter_rmw max, [[SMEM]][[[INDICES]]], [[VALUES]], [[MASK]]
    # CHECK: ttg.local_atomic_scatter_rmw min, [[SMEM]][[[INDICES]]], [[VALUES]], [[MASK]]
    # CHECK: ttg.local_atomic_scatter_rmw and, [[SMEM]][[[INDICES]]], [[VALUES]], [[MASK]]
    # CHECK: ttg.local_atomic_scatter_rmw or, [[SMEM]][[[INDICES]]], [[VALUES]], [[MASK]]
    # CHECK: ttg.local_atomic_scatter_rmw xor, [[SMEM]][[[INDICES]]], [[VALUES]], [[MASK]]
    # CHECK: ttg.local_atomic_scatter_rmw exch, [[SMEM]][[[INDICES]]], [[VALUES]], [[MASK]]
    # CHECK: ttg.local_atomic_scatter_rmw umax
    # CHECK: ttg.local_atomic_scatter_rmw umin
    # CHECK: ttg.local_atomic_scatter_rmw fadd
    shape: ttgl.constexpr = [8, 32]
    layout: ttgl.constexpr = ttgl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    smem_layout: ttgl.constexpr = ttgl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=32, rank=2)

    smem = ttgl.allocate_shared_memory(ttgl.int32, shape, smem_layout)
    smem.store(ttgl.zeros(shape, ttgl.int32, layout))

    cols = ttgl.arange(0, shape[1], layout=ttgl.SliceLayout(0, layout))[None, :]
    indices = cols + ttgl.zeros(shape, ttgl.int32, layout)
    values = ttgl.full(shape, 1, ttgl.int32, layout)
    mask = ttgl.full(shape, True, ttgl.int1, layout)
    old = smem.atomic_scatter_add(values, indices, axis=1, mask=mask)  # noqa: F841
    old = smem.atomic_scatter_max(values, indices, axis=1, mask=mask)  # noqa: F841
    old = smem.atomic_scatter_min(values, indices, axis=1, mask=mask)  # noqa: F841
    old = smem.atomic_scatter_and(values, indices, axis=1, mask=mask)  # noqa: F841
    old = smem.atomic_scatter_or(values, indices, axis=1, mask=mask)  # noqa: F841
    old = smem.atomic_scatter_xor(values, indices, axis=1, mask=mask)  # noqa: F841
    old = smem.atomic_scatter_xchg(values, indices, axis=1, mask=mask)  # noqa: F841

    smem_u = ttgl.allocate_shared_memory(ttgl.uint32, shape, smem_layout)
    smem_u.store(ttgl.zeros(shape, ttgl.uint32, layout))
    values_u = ttgl.full(shape, 1, ttgl.uint32, layout)
    old = smem_u.atomic_scatter_max(values_u, indices, axis=1, mask=mask)  # noqa: F841
    old = smem_u.atomic_scatter_min(values_u, indices, axis=1, mask=mask)  # noqa: F841

    smem_f = ttgl.allocate_shared_memory(ttgl.float32, shape, smem_layout)
    smem_f.store(ttgl.zeros(shape, ttgl.float32, layout))
    values_f = ttgl.full(shape, 1.0, ttgl.float32, layout)
    old = smem_f.atomic_scatter_add(values_f, indices, axis=1, mask=mask)  # noqa: F841


@gluon.jit
def tensor_memory_kernel(layout: ttgl.constexpr, tmem_layout: ttgl.constexpr):
    XBLOCK: ttgl.constexpr = tmem_layout.block[0]
    YBLOCK: ttgl.constexpr = tmem_layout.block[1]
    a = ttgl.full([XBLOCK, YBLOCK], 0, ttgl.int32, layout)
    _ = ttgl.nvidia.blackwell.allocate_tensor_memory(ttgl.int32, a.shape, tmem_layout)
    mem = ttgl.nvidia.blackwell.allocate_tensor_memory(ttgl.int32, a.shape, tmem_layout, a)
    b = mem.load(layout)  # noqa: F841
    mem.store(a)
    slice1 = mem.slice(0, YBLOCK // 2)  # noqa: F841
    slice2 = mem.slice(YBLOCK // 2, YBLOCK // 2)  # noqa: F841

    buffers = ttgl.nvidia.blackwell.allocate_tensor_memory(ttgl.float32, [2, XBLOCK, YBLOCK], tmem_layout)
    for ivar in range(2):
        buffers.index(ivar).load(layout)


def test_tensor_memory():
    layout = ttgl.BlockedLayout(size_per_thread=[1, 64], threads_per_warp=[32, 1], warps_per_cta=[4, 1], order=[0, 1])
    tmem_layout = TensorMemoryLayout(block=[128, 128], col_stride=1)
    mod = run_parser(
        tensor_memory_kernel,
        *make_args(layout, tmem_layout, num_warps=4),
        target=BLACKWELL_TARGET,
    )
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tensor_memory_kernel() attributes {noinline = false} {
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<0> : tensor<128x128xi32, #blocked>
    %result = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xi32, #tmem, #ttng.tensor_memory, mutable>
    %result_0 = ttng.tmem_alloc %cst : (tensor<128x128xi32, #blocked>) -> !ttg.memdesc<128x128xi32, #tmem, #ttng.tensor_memory, mutable>
    %result_1 = ttng.tmem_load %result_0 : !ttg.memdesc<128x128xi32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xi32, #blocked>
    %true = arith.constant true
    ttng.tmem_store %cst, %result_0, %true : tensor<128x128xi32, #blocked> -> !ttg.memdesc<128x128xi32, #tmem, #ttng.tensor_memory, mutable>
    %0 = ttng.tmem_subslice %result_0 {offset = 0 : i32} : !ttg.memdesc<128x128xi32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xi32, #tmem, #ttng.tensor_memory, mutable, 128x128>
    %1 = ttng.tmem_subslice %result_0 {offset = 64 : i32} : !ttg.memdesc<128x128xi32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xi32, #tmem, #ttng.tensor_memory, mutable, 128x128>
    %result_2 = ttng.tmem_alloc : () -> !ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %c0_i32_3 = arith.constant 0 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %2 = arith.bitcast %c0_i32_3 : i32 to i32
    %3 = arith.bitcast %c2_i32 : i32 to i32
    %4 = arith.bitcast %c1_i32 : i32 to i32
    %5 = ub.poison : i32
    scf.for %arg0 = %2 to %3 step %4  : i32 {
      %6 = ttg.memdesc_index %result_2[%arg0] : !ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      %result_4 = ttng.tmem_load %6 : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked>
    }
    tt.return
  }
}
""")


@gluon.jit
def shared_memory_subview_kernel(XBLOCK: ttgl.constexpr, layout: ttgl.constexpr, smem_layout: ttgl.constexpr):
    XHALF: ttgl.constexpr = XBLOCK // 2
    smem = ttgl.allocate_shared_memory(ttgl.int32, [XBLOCK, XBLOCK], smem_layout)
    view = smem.slice(XHALF, XHALF, dim=1)
    value = view.load(layout)
    view = smem.slice(XHALF, XHALF, dim=0)
    view.store(value.trans())


@pytest.mark.parametrize("target", ALL_TARGETS)
def test_shared_memory_subview(target):
    layout = ttgl.BlockedLayout(size_per_thread=[1, 1], threads_per_warp=[1, 32], warps_per_cta=[4, 1], order=[1, 0])
    smem_layout = ttgl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    mod = run_parser(
        shared_memory_subview_kernel,
        *make_args(256, layout, smem_layout, num_warps=4),
        target=target,
    )
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @shared_memory_subview_kernel() attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<256x256xi32, #shared, #smem, mutable>
    %1 = ttg.memdesc_subslice %0[0, 128] : !ttg.memdesc<256x256xi32, #shared, #smem, mutable> -> !ttg.memdesc<256x128xi32, #shared, #smem, mutable, 256x256>
    %2 = ttg.local_load %1 : !ttg.memdesc<256x128xi32, #shared, #smem, mutable, 256x256> -> tensor<256x128xi32, #blocked>
    %3 = ttg.memdesc_subslice %0[128, 0] : !ttg.memdesc<256x256xi32, #shared, #smem, mutable> -> !ttg.memdesc<128x256xi32, #shared, #smem, mutable, 256x256>
    %4 = tt.trans %2 {order = array<i32: 1, 0>} : tensor<256x128xi32, #blocked> -> tensor<128x256xi32, #blocked1>
    ttg.local_store %4, %3 : tensor<128x256xi32, #blocked1> -> !ttg.memdesc<128x256xi32, #shared, #smem, mutable, 256x256>
    tt.return
  }
}
""")


@gluon.jit
def shared_memory_index_kernel(XBLOCK: ttgl.constexpr, layout: ttgl.constexpr, smem_layout: ttgl.constexpr):
    smem = ttgl.allocate_shared_memory(ttgl.int32, [4, XBLOCK], smem_layout)
    for ivar in range(4):
        smem.index(ivar).load(layout)


@pytest.mark.parametrize("target", ALL_TARGETS)
def test_shared_memory_index(target):
    layout = ttgl.BlockedLayout(size_per_thread=[1], threads_per_warp=[32], warps_per_cta=[4], order=[0])
    smem_layout = ttgl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0])
    mod = run_parser(
        shared_memory_index_kernel,
        *make_args(256, layout, smem_layout, num_warps=4),
        target=target,
    )
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @shared_memory_index_kernel() attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<4x256xi32, #shared, #smem, mutable>
    %c0_i32 = arith.constant 0 : i32
    %c4_i32 = arith.constant 4 : i32
    %c1_i32 = arith.constant 1 : i32
    %1 = arith.bitcast %c0_i32 : i32 to i32
    %2 = arith.bitcast %c4_i32 : i32 to i32
    %3 = arith.bitcast %c1_i32 : i32 to i32
    %4 = ub.poison : i32
    scf.for %arg0 = %1 to %2 step %3  : i32 {
      %5 = ttg.memdesc_index %0[%arg0] : !ttg.memdesc<4x256xi32, #shared, #smem, mutable> -> !ttg.memdesc<256xi32, #shared, #smem, mutable>
      %6 = ttg.local_load %5 : !ttg.memdesc<256xi32, #shared, #smem, mutable> -> tensor<256xi32, #blocked>
    }
    tt.return
  }
}
""")


@gluon.jit
def shared_memory_permute_kernel():
    layout: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    smem = ttgl.allocate_shared_memory(ttgl.float16, [4, 128], layout)
    perm = smem.permute((1, 0))
    ttgl.static_assert(perm.layout == ttgl.SwizzledSharedLayout(1, 1, 1, [0, 1]))


@pytest.mark.parametrize("target", ALL_TARGETS)
def test_shared_memory_permute(target):
    mod = run_parser(shared_memory_permute_kernel, target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @shared_memory_permute_kernel() attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<4x128xf16, #shared, #smem, mutable>
    %1 = ttg.memdesc_trans %0 {order = array<i32: 1, 0>} : !ttg.memdesc<4x128xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x4xf16, #shared1, #smem, mutable>
    tt.return
  }
}
""")


@gluon.jit
def shared_memory_cast_kernel():
    layout_a: ttgl.constexpr = ttgl.NVMMASharedLayout(swizzle_byte_width=64, transposed=False, element_bitwidth=8,
                                                      rank=2)
    layout_T: ttgl.constexpr = ttgl.NVMMASharedLayout(swizzle_byte_width=64, transposed=True, element_bitwidth=8,
                                                      rank=2)
    smem = ttgl.allocate_shared_memory(ttgl.int8, [2, 256, 128], layout_a)
    perm = smem.index(0).permute((1, 0))
    ttgl.static_assert(perm.type.layout == layout_T)
    # Check that the MLIR type and Gluon types match by emitting a call.
    anchor_noinline(perm)

    layout_b: ttgl.constexpr = ttgl.NVMMASharedLayout(swizzle_byte_width=64, transposed=False, element_bitwidth=16,
                                                      rank=4)
    smem = ttgl.allocate_shared_memory(ttgl.float16, [32, 1, 4, 64], layout_b)
    smem.reshape((128, 64))

    smem.reinterpret(ttgl.int8, [16384], ttgl.SwizzledSharedLayout(1, 1, 1, [0]))


@pytest.mark.parametrize("target", ALL_TARGETS)
def test_shared_memory_cast(target):
    mod = run_parser(shared_memory_cast_kernel, target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 8}>
#shared2 = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16, rank = 4}>
#shared3 = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared4 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @shared_memory_cast_kernel() attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<2x256x128xi8, #shared, #smem, mutable>
    %c0_i32 = arith.constant 0 : i32
    %1 = ttg.memdesc_index %0[%c0_i32] : !ttg.memdesc<2x256x128xi8, #shared, #smem, mutable> -> !ttg.memdesc<256x128xi8, #shared, #smem, mutable>
    %2 = ttg.memdesc_trans %1 {order = array<i32: 1, 0>} : !ttg.memdesc<256x128xi8, #shared, #smem, mutable> -> !ttg.memdesc<128x256xi8, #shared1, #smem, mutable>
    tt.call @test_frontend.anchor_noinline__MDi8S128_256SLNVMMA_64_8_2_True_False__NVMMALAS128_256ASMD(%2) : (!ttg.memdesc<128x256xi8, #shared1, #smem, mutable>) -> ()
    %3 = ttg.local_alloc : () -> !ttg.memdesc<32x1x4x64xf16, #shared2, #smem, mutable>
    %4 = ttg.memdesc_reshape %3 : !ttg.memdesc<32x1x4x64xf16, #shared2, #smem, mutable> -> !ttg.memdesc<128x64xf16, #shared3, #smem, mutable>
    %5 = ttg.memdesc_reinterpret %3 : !ttg.memdesc<32x1x4x64xf16, #shared2, #smem, mutable> -> !ttg.memdesc<16384xi8, #shared4, #smem, mutable>
    tt.return
  }
  tt.func private @test_frontend.anchor_noinline__MDi8S128_256SLNVMMA_64_8_2_True_False__NVMMALAS128_256ASMD(%arg0: !ttg.memdesc<128x256xi8, #shared1, #smem, mutable>) attributes {noinline = true} {
    tt.return
  }
}
""")


@gluon.jit
def warp_specialize_default(a, b, e: ttgl.constexpr):
    return b, a


@gluon.jit
def warp_specialize_worker0(a, b, e: ttgl.constexpr):
    pass


@gluon.jit
def warp_specialize_worker1(a, b, e: ttgl.constexpr):
    pass


@gluon.aggregate
class Pair:
    first: tl.tensor
    second: tl.tensor


@gluon.aggregate
class ForwardOnlyAggregate:
    value: tl.tensor

    @gluon.jit
    def __add__(self, rhs):
        return ForwardOnlyAggregate(self.value + rhs)

    @gluon.jit
    def logical_and(self, rhs):
        return ForwardOnlyAggregate(self.value & rhs.value)


@gluon.aggregate
class NotImplementedAggregate:
    value: tl.tensor

    @gluon.constexpr_function
    def __add__(self, rhs):
        return NotImplemented


@gluon.aggregate
class ReflectedOnlyAggregate:
    value: tl.tensor

    @gluon.jit
    def __radd__(self, lhs):
        return ReflectedOnlyAggregate(lhs.value + self.value)


@gluon.jit
def operator_dispatch_optional_annotation(value: ttgl.tensor, other: ttgl.tensor | None = None):
    return value


def TensorTuple(shape, layout, minimum_padding_size=1):
    """Prototype an aggregate for one irregular tensor dimension.

    The irregular dimension is padded to a multiple of ``minimum_padding_size``
    and binary-decomposed into power-of-two chunks. ``layout`` describes the
    largest chunk. Smaller chunks retain its thread/warp/CTA topology and scale
    ``size_per_thread`` along the irregular dimension when possible.
    """

    def is_power_of_two(value):
        return value > 0 and value & (value - 1) == 0

    shape = tuple(shape)
    assert isinstance(layout, ttgl.BlockedLayout), "TensorTuple requires a BlockedLayout template"
    assert len(shape) == layout.rank, "shape and layout ranks must match"
    assert all(isinstance(dim, int) and dim > 0 for dim in shape), "shape dimensions must be positive integers"
    assert isinstance(minimum_padding_size, int) and is_power_of_two(minimum_padding_size), \
        "minimum_padding_size must be a positive power of two"

    irregular_dims = [i for i, dim in enumerate(shape) if not is_power_of_two(dim)]
    assert len(irregular_dims) == 1, "shape must have exactly one non-power-of-two dimension"
    split_dim = irregular_dims[0]

    def with_split_extent(extent):
        return shape[:split_dim] + (extent, ) + shape[split_dim + 1:]

    extent = shape[split_dim]
    padded_extent = ((extent + minimum_padding_size - 1) // minimum_padding_size) * minimum_padding_size
    chunks = tuple(1 << bit for bit in range(padded_extent.bit_length() - 1, -1, -1) if padded_extent & (1 << bit))
    padding = padded_extent - extent
    offsets = tuple(sum(chunks[:i]) for i in range(len(chunks)))
    physical_shapes = tuple(with_split_extent(chunk) for chunk in chunks)
    logical_shapes = tuple(with_split_extent(chunk) for chunk in chunks[:-1])
    logical_shapes += (with_split_extent(chunks[-1] - padding), )

    def derive_layout(chunk):
        size_per_thread = list(layout.size_per_thread)
        size_per_thread[split_dim] = max(1, size_per_thread[split_dim] * chunk // chunks[0])
        return replace(layout, size_per_thread=size_per_thread)

    layouts = tuple(derive_layout(chunk) for chunk in chunks)

    jit_shape = ttgl.constexpr(shape)
    jit_split_dim = ttgl.constexpr(split_dim)
    jit_chunks = ttgl.constexpr(chunks)
    jit_offsets = ttgl.constexpr(offsets)
    jit_physical_shapes = ttgl.constexpr(physical_shapes)
    jit_logical_shapes = ttgl.constexpr(logical_shapes)
    jit_layouts = ttgl.constexpr(layouts)

    @gluon.aggregate
    class TensorTupleType:
        values: ttgl.tuple

        @gluon.jit
        def arange(start: ttgl.constexpr = 0):
            ttgl.static_assert(len(jit_shape) == 1, "arange requires a rank-1 TensorTuple")
            values = ()
            for i in ttgl.static_range(len(jit_chunks)):
                value = ttgl.arange(
                    start + jit_offsets[i],
                    start + jit_offsets[i] + jit_chunks[i],
                    layout=jit_layouts[i],
                )
                values += (value, )
            return TensorTupleType(values)

        @gluon.jit
        def full(value, dtype: ttgl.constexpr):
            values = ()
            for i in ttgl.static_range(len(jit_chunks)):
                values += (ttgl.full(jit_physical_shapes[i], value, dtype, jit_layouts[i]), )
            return TensorTupleType(values)

        @gluon.jit
        def valid_mask():
            ttgl.static_assert(len(jit_shape) == 1, "valid_mask requires a rank-1 TensorTuple")
            values = ()
            for i in ttgl.static_range(len(jit_chunks)):
                offsets = ttgl.arange(
                    jit_offsets[i],
                    jit_offsets[i] + jit_chunks[i],
                    layout=jit_layouts[i],
                )
                logical_end = jit_offsets[i] + jit_logical_shapes[i][jit_split_dim]
                values += (offsets < logical_end, )
            return TensorTupleType(values)

        @gluon.jit
        def _binary(self, rhs, method_name: ttgl.constexpr):
            if isinstance(rhs, TensorTupleType):
                rhs = rhs.values
            else:
                rhs = (rhs, ) * len(jit_chunks)
            values = ()
            for i in ttgl.static_range(len(jit_chunks)):
                values += (getattr(self.values[i], method_name)(rhs[i]), )
            return TensorTupleType(values)

        @gluon.jit
        def __add__(self, rhs):
            return self._binary(rhs, "__add__")

        @gluon.jit
        def __radd__(self, lhs):
            return self._binary(lhs, "__radd__")

        @gluon.jit
        def __sub__(self, rhs):
            return self._binary(rhs, "__sub__")

        @gluon.jit
        def __rsub__(self, lhs):
            return self._binary(lhs, "__rsub__")

        @gluon.jit
        def __mul__(self, rhs):
            return self._binary(rhs, "__mul__")

        @gluon.jit
        def __rmul__(self, lhs):
            return self._binary(lhs, "__rmul__")

        @gluon.jit
        def __truediv__(self, rhs):
            return self._binary(rhs, "__truediv__")

        @gluon.jit
        def __rtruediv__(self, lhs):
            return self._binary(lhs, "__rtruediv__")

        @gluon.jit
        def __lt__(self, rhs):
            return self._binary(rhs, "__lt__")

        @gluon.jit
        def __le__(self, rhs):
            return self._binary(rhs, "__le__")

        @gluon.jit
        def __gt__(self, rhs):
            return self._binary(rhs, "__gt__")

        @gluon.jit
        def __ge__(self, rhs):
            return self._binary(rhs, "__ge__")

        @gluon.jit
        def __and__(self, rhs):
            return self._binary(rhs, "__and__")

        @gluon.jit
        def __or__(self, rhs):
            return self._binary(rhs, "__or__")

        @gluon.jit
        def __neg__(self):
            values = ()
            for i in ttgl.static_range(len(jit_chunks)):
                values += (-self.values[i], )
            return TensorTupleType(values)

    TensorTupleType.shape = shape
    TensorTupleType.split_dim = split_dim
    TensorTupleType.offsets = offsets
    TensorTupleType.physical_shapes = physical_shapes
    TensorTupleType.logical_shapes = logical_shapes
    TensorTupleType.layouts = layouts
    TensorTupleType.padding = padding
    TensorTupleType.num_chunks = len(chunks)
    return TensorTupleType


_TENSOR_TUPLE_LAYOUT = ttgl.BlockedLayout([2], [32], [4], [0])
_TENSOR_TUPLE_288 = TensorTuple((288, ), _TENSOR_TUPLE_LAYOUT, minimum_padding_size=64)


@filecheck_test
@gluon.jit
def test_tensor_tuple_frontend_ir():
    # CHECK-DAG: [[HEAD_LAYOUT:#.*]] = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
    # CHECK-DAG: [[TAIL_LAYOUT:#.*]] = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
    # CHECK-LABEL: tt.func public @test_tensor_tuple_frontend_ir()
    # CHECK: [[OFFSETS:%.*]]:2 = tt.call {{.*}}TensorTupleType.arange
    # CHECK: [[SCALAR:%.*]] = arith.constant 4 : i32
    # CHECK: {{%.*}}:2 = tt.call {{.*}}TensorTupleType.__add__{{.*}}([[OFFSETS]]#0, [[OFFSETS]]#1, [[SCALAR]])
    # CHECK: {{%.*}}:2 = tt.call {{.*}}TensorTupleType.__radd__{{.*}}([[OFFSETS]]#0, [[OFFSETS]]#1, [[SCALAR]])
    # CHECK: {{%.*}}:2 = tt.call {{.*}}TensorTupleType.__rsub__{{.*}}([[OFFSETS]]#0, [[OFFSETS]]#1, [[SCALAR]])
    # CHECK: {{%.*}}:2 = tt.call {{.*}}TensorTupleType.__gt__{{.*}}([[OFFSETS]]#0, [[OFFSETS]]#1, [[SCALAR]])

    # CHECK-LABEL: tt.func private {{.*}}TensorTupleType.arange
    # CHECK: [[HEAD_RANGE:%.*]] = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, [[HEAD_LAYOUT]]>
    # CHECK-NEXT: [[TAIL_RANGE:%.*]] = tt.make_range {end = 320 : i32, start = 256 : i32} : tensor<64xi32, [[TAIL_LAYOUT]]>
    # CHECK-NEXT: tt.return [[HEAD_RANGE]], [[TAIL_RANGE]]

    # CHECK-LABEL: tt.func private {{.*}}TensorTupleType.valid_mask
    # CHECK: [[VALID_HEAD_RANGE:%.*]] = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, [[HEAD_LAYOUT]]>
    # CHECK: [[HEAD_END:%.*]] = arith.constant dense<256> : tensor<256xi32, [[HEAD_LAYOUT]]>
    # CHECK: [[HEAD_MASK:%.*]] = arith.cmpi slt, [[VALID_HEAD_RANGE]], [[HEAD_END]]
    # CHECK: [[VALID_TAIL_RANGE:%.*]] = tt.make_range {end = 320 : i32, start = 256 : i32} : tensor<64xi32, [[TAIL_LAYOUT]]>
    # CHECK: [[TAIL_END:%.*]] = arith.constant dense<288> : tensor<64xi32, [[TAIL_LAYOUT]]>
    # CHECK: [[TAIL_MASK:%.*]] = arith.cmpi slt, [[VALID_TAIL_RANGE]], [[TAIL_END]]
    # CHECK: tt.return [[HEAD_MASK]], [[TAIL_MASK]]

    # CHECK-LABEL: tt.func private {{.*}}TensorTupleType._binary{{.*}}__rsub__
    # CHECK: [[SPLAT_LHS:%.*]] = tt.splat %arg2 : i32 -> tensor<256xi32, [[HEAD_LAYOUT]]>
    # CHECK-NEXT: {{%.*}} = arith.subi [[SPLAT_LHS]], %arg0

    # CHECK-LABEL: tt.func private {{.*}}TensorTupleType._binary{{.*}}__gt__
    # CHECK: [[SPLAT_RHS:%.*]] = tt.splat %arg2 : i32 -> tensor<256xi32, [[HEAD_LAYOUT]]>
    # CHECK-NEXT: {{%.*}} = arith.cmpi sgt, %arg0, [[SPLAT_RHS]]
    offsets = _TENSOR_TUPLE_288.arange()
    filled = _TENSOR_TUPLE_288.full(3, ttgl.int32)
    values = -(2 * offsets + filled - offsets) / 2
    masks = _TENSOR_TUPLE_288.valid_mask() & (offsets < 280)
    scalar_tensor = ttgl.to_tensor(4)
    tensor_rhs = offsets + scalar_tensor
    tensor_lhs = scalar_tensor + offsets
    reverse_sub = scalar_tensor - offsets
    reflected_cmp = scalar_tensor < offsets
    for i in ttgl.static_range(2):
        anchor(values.values[i])
        anchor(masks.values[i])
        anchor(tensor_rhs.values[i])
        anchor(tensor_lhs.values[i])
        anchor(reverse_sub.values[i])
        anchor(reflected_cmp.values[i])


@filecheck_test
@gluon.jit
def test_operator_dispatch_ir():
    # CHECK: [[LAYOUT:#.*]] = #ttg.blocked
    # CHECK-LABEL: tt.func public @test_operator_dispatch_ir()
    # CHECK: [[VALUE:%.*]] = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, [[LAYOUT]]>
    # CHECK: {{%.*}} = arith.addi [[VALUE]], [[VALUE]]
    # CHECK: [[ADD_RHS:%.*]] = arith.constant dense<4> : tensor<128xi32, [[LAYOUT]]>
    # CHECK-NEXT: {{%.*}} = arith.addi [[VALUE]], [[ADD_RHS]]
    # CHECK: [[ADD_LHS:%.*]] = arith.constant dense<4> : tensor<128xi32, [[LAYOUT]]>
    # CHECK-NEXT: {{%.*}} = arith.addi [[ADD_LHS]], [[VALUE]]
    # CHECK: [[SUB_RHS:%.*]] = arith.constant dense<4> : tensor<128xi32, [[LAYOUT]]>
    # CHECK-NEXT: {{%.*}} = arith.subi [[VALUE]], [[SUB_RHS]]
    # CHECK: [[SUB_LHS:%.*]] = arith.constant dense<4> : tensor<128xi32, [[LAYOUT]]>
    # CHECK-NEXT: {{%.*}} = arith.subi [[SUB_LHS]], [[VALUE]]
    # CHECK: [[CMP_RHS:%.*]] = arith.constant dense<4> : tensor<128xi32, [[LAYOUT]]>
    # CHECK-NEXT: {{%.*}} = arith.cmpi slt, [[VALUE]], [[CMP_RHS]]
    # CHECK: [[CMP_LHS:%.*]] = arith.constant dense<4> : tensor<128xi32, [[LAYOUT]]>
    # CHECK-NEXT: {{%.*}} = arith.cmpi slt, [[CMP_LHS]], [[VALUE]]
    # CHECK: [[ZERO:%.*]] = arith.constant dense<0> : tensor<128xi32, [[LAYOUT]]>
    # CHECK-NEXT: {{%.*}} = arith.subi [[ZERO]], [[VALUE]]
    # CHECK: [[ANNOTATED:%.*]] = tt.call @{{.*}}operator_dispatch_optional_annotation{{.*}}([[VALUE]])
    layout: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [4], [0])
    value = ttgl.arange(0, 128, layout=layout)
    scalar_tensor = ttgl.to_tensor(4)
    pair = (value, ) + (value, )
    ttgl.static_assert(3 + 4 == 7)
    ttgl.static_assert(((3, 4) or (5, 6)) == (3, 4))
    ttgl.static_assert(((3, 4) and (5, 6)) == (5, 6))
    ttgl.static_assert(((3, 4) and ()) == ())
    ttgl.static_assert((() or (5, 6)) == (5, 6))
    anchor(value + value)
    anchor(value + 4)
    anchor(4 + value)
    anchor(value - scalar_tensor)
    anchor(scalar_tensor - value)
    anchor(value < scalar_tensor)
    anchor(scalar_tensor < value)
    anchor(-value)
    anchor(operator_dispatch_optional_annotation(value))
    anchor(pair[1])


@filecheck_test
@gluon.jit
def test_operator_dispatch_boolean_ir():
    # CHECK: [[LAYOUT:#.*]] = #ttg.blocked
    # CHECK-LABEL: tt.func public @test_operator_dispatch_boolean_ir()
    # CHECK: [[VALUE:%.*]] = tt.make_range {{.*}} : tensor<128xi32, [[LAYOUT]]>
    # CHECK: [[RESULT:%.*]] = tt.call {{.*}}ForwardOnlyAggregate.logical_and{{.*}}([[VALUE]], [[VALUE]])
    # CHECK-LABEL: tt.func private {{.*}}ForwardOnlyAggregate.logical_and
    # CHECK: [[AND:%.*]] = arith.andi %arg0, %arg1 : tensor<128xi32, [[LAYOUT]]>
    # CHECK-NEXT: tt.return [[AND]]
    layout: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [4], [0])
    value = ttgl.arange(0, 128, layout=layout)
    result = ForwardOnlyAggregate(value) and ForwardOnlyAggregate(value)
    anchor(result.value)


@filecheck_test
@gluon.jit
def test_operator_dispatch_not_implemented_fallback_ir():
    # CHECK-LABEL: tt.func public @test_operator_dispatch_not_implemented_fallback_ir()
    # CHECK: [[VALUE:%.*]] = tt.make_range
    # CHECK: {{%.*}} = tt.call {{.*}}ReflectedOnlyAggregate.__radd__{{.*}}([[VALUE]], [[VALUE]])
    # CHECK-LABEL: tt.func private {{.*}}ReflectedOnlyAggregate.__radd__
    # CHECK: [[RESULT:%.*]] = arith.addi %arg1, %arg0
    # CHECK-NEXT: tt.return [[RESULT]]
    layout: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [4], [0])
    value = ttgl.arange(0, 128, layout=layout)
    result = NotImplementedAggregate(value) + ReflectedOnlyAggregate(value)
    anchor(result.value)


@gluon.jit
def operator_dispatch_missing_reflected_kernel():
    layout: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [4], [0])
    value = ttgl.arange(0, 128, layout=layout)
    value + ForwardOnlyAggregate(value)


@gluon.jit
def operator_dispatch_not_implemented_kernel():
    layout: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [4], [0])
    value = ttgl.arange(0, 128, layout=layout)
    NotImplementedAggregate(value) + 1


def test_tensor_tuple_metadata():
    assert _TENSOR_TUPLE_288.physical_shapes == ((256, ), (64, ))
    assert _TENSOR_TUPLE_288.logical_shapes == ((256, ), (32, ))
    assert _TENSOR_TUPLE_288.offsets == (0, 256)
    assert _TENSOR_TUPLE_288.padding == 32
    assert _TENSOR_TUPLE_288.layouts[0].size_per_thread == [2]
    assert _TENSOR_TUPLE_288.layouts[1].size_per_thread == [1]

    layout_2d = ttgl.BlockedLayout([1, 4], [1, 32], [1, 4], [1, 0])
    tensor_tuple_2d = TensorTuple((8, 317), layout_2d, minimum_padding_size=64)
    assert tensor_tuple_2d.split_dim == 1
    assert tensor_tuple_2d.physical_shapes == ((8, 256), (8, 64))
    assert tensor_tuple_2d.logical_shapes == ((8, 256), (8, 61))
    assert [layout.size_per_thread for layout in tensor_tuple_2d.layouts] == [[1, 4], [1, 1]]


def test_operator_dispatch_errors():
    with pytest.raises(CompilationError, match=r"unsupported operand type\(s\) for \+"):
        run_parser(operator_dispatch_missing_reflected_kernel)
    with pytest.raises(CompilationError, match=r"unsupported operand type\(s\) for \+"):
        run_parser(operator_dispatch_not_implemented_kernel)


@gluon.jit
def anchor(x):
    pass


@gluon.jit(noinline=True)
def anchor_noinline(x):
    pass


@filecheck_test
@gluon.jit
def test_reinterpret_parent_then_multibuffer_subslice():
    # CHECK-LABEL: test_reinterpret_parent_then_multibuffer_subslice
    a_layout: ttgl.constexpr = ttgl.NVMMASharedLayout(64, 16, rank=2)
    b_layout: ttgl.constexpr = ttgl.NVMMASharedLayout(32, 16, rank=2)
    arena = ttgl.allocate_shared_memory(ttgl.float16, [7, 8, 32], a_layout)
    # CHECK: [[B_PARENT:%.*]] = ttg.memdesc_reinterpret {{.*}} -> !ttg.memdesc<14x8x16xf16
    b_parent = arena.reinterpret(ttgl.float16, [14, 8, 16], b_layout)
    # CHECK: [[A_SUB:%.*]] = ttg.memdesc_subslice {{.*}}[0, 0, 0]
    a_stages = arena.slice(0, 3, dim=0)
    # CHECK: [[B_SUB:%.*]] = ttg.memdesc_subslice [[B_PARENT]][6, 0, 0] {{.*}} -> !ttg.memdesc<4x8x16xf16
    b_stages = b_parent.slice(6, 4, dim=0)
    # CHECK: ttg.memdesc_index [[A_SUB]]
    anchor_noinline(a_stages.index(0))
    # CHECK: ttg.memdesc_index [[B_SUB]]
    anchor_noinline(b_stages.index(0))


@filecheck_test
@gluon.jit
def test_warp_specialize():
    # CHECK:       [[BLOCKED:#.*]] = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
    # CHECK-LABEL: test_warp_specialize
    # CHECK-NEXT:    [[A:%.*]] = tt.make_range {end = 1 : i32, start = 0 : i32}
    # CHECK-NEXT:    [[B:%.*]] = tt.make_range {end = 2 : i32, start = 0 : i32}
    # CHECK-NEXT:    [[C:%.*]] = tt.make_range {end = 4 : i32, start = 0 : i32}
    # CHECK-NEXT:    [[OUTS:%.*]]:3 = ttg.warp_specialize([[A]], [[B]], [[C]], [[A]], [[B]], [[C]]) {{.*}}requestedRegisters = array<i32: 24, 48>
    # CHECK-NEXT:    default {
    # CHECK-NEXT:      [[RESULTS:%.*]]:3 = tt.call @{{.*}}warp_specialize_default{{.*}}c42{{.*}}([[A]], [[B]], [[C]])
    # CHECK-NEXT:      warp_yield [[RESULTS]]#0, [[RESULTS]]#1, [[RESULTS]]#2
    # CHECK-NEXT:    }
    # CHECK-NEXT:    partition0(%arg0: tensor<1xi32, [[BLOCKED]]>, %arg1: tensor<2xi32, [[BLOCKED]]>, %arg2: tensor<4xi32, [[BLOCKED]]>, %arg3: tensor<1xi32, [[BLOCKED]]>, %arg4: tensor<2xi32, [[BLOCKED]]>, %arg5: tensor<4xi32, [[BLOCKED]]>) num_warps(4) {
    # CHECK-NEXT:      call @{{.*}}warp_specialize_worker0{{.*}}c42{{.*}}(%arg0, %arg1, %arg2)
    # CHECK-NEXT:      warp_return
    # CHECK-NEXT:    }
    # CHECK-NEXT:    partition1(%arg0: tensor<1xi32, [[BLOCKED]]>, %arg1: tensor<2xi32, [[BLOCKED]]>, %arg2: tensor<4xi32, [[BLOCKED]]>, %arg3: tensor<1xi32, [[BLOCKED]]>, %arg4: tensor<2xi32, [[BLOCKED]]>, %arg5: tensor<4xi32, [[BLOCKED]]>) num_warps(4) {
    # CHECK-NEXT:      call @{{.*}}warp_specialize_worker1{{.*}}c42{{.*}}(%arg3, %arg4, %arg5)
    # CHECK-NEXT:      warp_return
    # CHECK-NEXT:    }
    # CHECK-NEXT:    call @{{.*}}anchor{{.*}}([[OUTS]]#0)
    # CHECK-NEXT:    call @{{.*}}anchor{{.*}}([[OUTS]]#1, [[OUTS]]#2)
    layout: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [4], [0])
    a = ttgl.arange(0, 1, layout=layout)
    b = ttgl.arange(0, 2, layout=layout)
    c = ttgl.arange(0, 4, layout=layout)
    pair = Pair(a, b)
    e: ttgl.constexpr = 42
    a, b = ttgl.warp_specialize([
        (warp_specialize_default, (pair, c, e)),
        (warp_specialize_worker0, (pair, c, e)),
        (warp_specialize_worker1, (pair, c, e)),
    ], [4, 4], [24, 48])
    anchor(a)
    anchor(b)

    # CHECK: ttg.warp_specialize([[A]], [[B]], [[C]])
    # CHECK: (tensor<1xi32, [[BLOCKED]]>, tensor<2xi32, [[BLOCKED]]>, tensor<4xi32, [[BLOCKED]]>) -> ()
    ttgl.warp_specialize([
        (warp_specialize_worker0, (pair, c, e)),
        (warp_specialize_worker1, (pair, c, e)),
    ], [4], [48])


@gluon.jit
def ws_body(num_warps: ttgl.constexpr):
    anchor(ttgl.arange(0, 128, layout=ttgl.BlockedLayout([1], [32], [num_warps], [0])))


@gluon.jit
def ws_test_default():
    ws_body(4)


@gluon.jit
def ws_test_worker0():
    ws_body(2)


@gluon.jit
def ws_test_worker1():
    ws_body(1)


@filecheck_test
@gluon.jit
def test_num_warps_caller_context():
    # CHECK-DAG: [[BLOCKED_NW4:#.*]] = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
    # CHECK-DAG: [[BLOCKED_NW2:#.*]] = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
    # CHECK-DAG: [[BLOCKED_NW1:#.*]] = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>

    # CHECK: func private @{{.*}}ws_test_default{{.*}}() attributes {noinline = false}
    # CHECK: func private @{{.*}}ws_body{{.*}}() attributes {noinline = false}
    # CHECK: func private @{{.*}}anchor{{.*}}(%arg0: tensor<128xi32, [[BLOCKED_NW4]]>) attributes {noinline = false}

    # CHECK: func private @{{.*}}ws_test_worker0{{.*}}_NW2() attributes {noinline = false, "ttg.num-warps" = 2 : i32}
    # CHECK: func private @{{.*}}ws_body{{.*}}_NW2() attributes {noinline = false, "ttg.num-warps" = 2 : i32}
    # CHECK: func private @{{.*}}anchor{{.*}}_NW2(%arg0: tensor<128xi32, [[BLOCKED_NW2]]>) attributes {noinline = false, "ttg.num-warps" = 2 : i32}

    # CHECK: func private @{{.*}}ws_test_worker1{{.*}}_NW1() attributes {noinline = false, "ttg.num-warps" = 1 : i32}
    # CHECK: func private @{{.*}}ws_body{{.*}}_NW1() attributes {noinline = false, "ttg.num-warps" = 1 : i32}
    # CHECK: func private @{{.*}}anchor{{.*}}_NW1(%arg0: tensor<128xi32, [[BLOCKED_NW1]]>) attributes {noinline = false, "ttg.num-warps" = 1 : i32}
    ttgl.warp_specialize([
        (ws_test_default, ()),
        (ws_test_worker0, ()),
        (ws_test_worker1, ()),
    ], [2, 1], [80, 80])


@gluon.jit
def mbarrier_kernel():
    bar = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)
    mbarrier.expect(bar, 4)
    mbarrier.arrive(bar, count=1)
    phase = 0
    mbarrier.wait(bar, phase, deps=[bar])
    mbarrier.invalidate(bar)


@pytest.mark.parametrize("target", [HOPPER_TARGET, BLACKWELL_TARGET])
def test_mbarrier(target):
    mod = run_parser(mbarrier_kernel, target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @mbarrier_kernel() attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %0, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %true = arith.constant true
    ttng.barrier_expect %0, 4, %true : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %true_0 = arith.constant true
    ttng.arrive_barrier %0, 1, %true_0 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %c0_i32 = arith.constant 0 : i32
    %true_1 = arith.constant true
    ttng.wait_barrier %0, %c0_i32, %true_1 deps %0 : !ttg.memdesc<1xi64, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %0 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }
}
""")


@filecheck_test
@gluon.jit
def test_mbarrier_ordering_defaults():
    bar = mbarrier.allocate_mbarrier()
    # CHECK: ttng.arrive_barrier {{.*}} sem release scope cluster :
    mbarrier.arrive(bar, scope="cluster")
    # CHECK: ttng.wait_barrier {{.*}} sem acquire scope cluster :
    mbarrier.wait(bar, 0, scope="cluster")
    # CHECK: ttng.arrive_barrier {{.*}} sem relaxed scope cta :
    mbarrier.arrive(bar, sem="relaxed")
    # CHECK: ttng.wait_barrier {{.*}} sem acquire scope cta :
    mbarrier.wait(bar, 1, scope="cta")


@pytest.mark.parametrize("op, sem, scope", [
    ("arrive", "acquire", "cta"),
    ("wait", "release", "cta"),
    ("arrive", "release", "gpu"),
    ("wait", "acquire", "sys"),
])
def test_mbarrier_invalid_sem_scope(op, sem, scope):

    @gluon.jit
    def kernel(op: ttgl.constexpr, sem: ttgl.constexpr, scope: ttgl.constexpr):
        bar = mbarrier.allocate_mbarrier()
        if op == "arrive":
            mbarrier.arrive(bar, sem=sem, scope=scope)
        else:
            mbarrier.wait(bar, 0, sem=sem, scope=scope)

    with pytest.raises(CompilationError, match="mbarrier (sem|scope) must be"):
        run_parser(kernel, *make_args(op, sem, scope), target=BLACKWELL_TARGET)


@gluon.jit
def mbarrier_from_cta_kernel():
    bar = mbarrier.allocate_mbarrier()
    mbarrier.expect(bar, 4, from_cta=5)
    mbarrier.arrive(bar, count=1, from_cta=5)


def test_mbarrier_from_cta():
    mod = run_parser(mbarrier_from_cta_kernel, *make_args(num_ctas=8), target=HOPPER_TARGET)
    ir = anonymize_ir(mod.str_nodebug())
    assert re.search(r"ttng\.barrier_expect %\d+, 4 \{fromCTA = 5 : i32\}, %true", ir)
    assert re.search(r"ttng\.arrive_barrier %\d+, 1, %true_\d+ \{fromCTA = 5 : i32\}", ir)


def test_rubin_mbarrier_arrive_from_cta():

    @gluon.jit
    def kernel():
        bar = rubin.mbarrier.allocate_mbarrier()
        rubin.mbarrier.arrive(bar, from_cta=0)

    mod = run_parser(kernel, *make_args(num_ctas=2), target=RUBIN_TARGET)
    assert "fromCTA = 0 : i32" in anonymize_ir(mod.str_nodebug())


@gluon.jit
def async_shared_store_kernel():
    layout: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [4], [0], cga_layout=[[0]])
    shared_layout: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, order=[0], cga_layout=[[0]])
    values = ttgl.arange(0, 128, layout=layout).to(ttgl.int32)
    dst = ttgl.allocate_shared_memory(ttgl.int32, [128], shared_layout)
    bar = mbarrier.allocate_mbarrier()
    hopper.async_store(dst, values, bar)


@pytest.mark.parametrize("target", [HOPPER_TARGET, BLACKWELL_TARGET])
def test_async_shared_store(target):
    mod = run_parser(async_shared_store_kernel, *make_args(num_ctas=2), target=target)
    assert "ttng.async_shared_store" in anonymize_ir(mod.str_nodebug())


def test_rubin_namespace_extends_blackwell():
    assert ttgl.nvidia.rubin is rubin
    assert rubin.TensorMemoryLayout is blackwell.TensorMemoryLayout
    assert rubin.allocate_tensor_memory is blackwell.allocate_tensor_memory
    assert rubin.tcgen05_fence is blackwell.tcgen05_fence
    assert rubin.tcgen05_mma_scaled is blackwell.tcgen05_mma_scaled
    assert rubin.tma is not blackwell.tma
    assert rubin.cluster is blackwell.cluster
    assert rubin.mbarrier is not blackwell.mbarrier
    assert rubin.mbarrier.allocate_mbarrier is blackwell.mbarrier.allocate_mbarrier

    with pytest.raises(TypeError, match="block_rep_order"):
        blackwell.TensorMemoryScalesLayout(block_rep_order="kThenMn")


@gluon.jit
def _combine_add2(a, b, c, d):
    parent: ttgl.constexpr = ttgl.BlockedLayout([1, 2], [1, 32], [1, ttgl.num_warps()], [1, 0],
                                                cga_layout=[[0, 0]] * (ttgl.num_ctas().bit_length() - 1))
    layout: ttgl.constexpr = ttgl.SliceLayout(0, parent)
    lanes = ttgl.arange(0, 2, layout=layout)
    lhs = ttgl.where(lanes == 0, a, b)
    rhs = ttgl.where(lanes == 0, c, d)
    return ttgl.split(blackwell.add2(lhs, rhs))


@gluon.jit
def _packed_arith_reduce_frontend_kernel(out, dtype: ttgl.constexpr, layout: ttgl.constexpr):
    a = ttgl.full([16, 16], 1, dtype, layout)
    b = ttgl.full([16, 16], 2, dtype, layout)
    a, b = ttgl.reduce((a, b), axis=1, combine_fn=_combine_add2)
    ttgl.static_assert(a.dtype == dtype)
    ttgl.static_assert(b.dtype == dtype)
    offsets = ttgl.arange(0, 16, ttgl.SliceLayout(1, layout))
    ttgl.store(out + offsets, a + b)


@pytest.mark.parametrize("num_ctas", [1, 2, 4], ids=["1cta", "2ctas", "4ctas"])
def test_packed_arith_reduce_frontend(num_ctas):
    cga_layout = [[0, 0] for _ in range(num_ctas.bit_length() - 1)]
    layout = ttgl.BlockedLayout([1, 2], [4, 8], [4, 1], [1, 0], cga_layout=cga_layout)
    module = run_parser(_packed_arith_reduce_frontend_kernel,
                        *make_args(MockTensor(ttgl.float32), ttgl.float32, layout, num_ctas=num_ctas),
                        target=BLACKWELL_TARGET)
    text = module.str_nodebug()
    assert '"tt.reduce"' in text
    assert "ttng.packed_arith add" in text
    assert "elementwise_inline_asm" not in text


@gluon.jit
def _packed_arith_reduce_default(out):
    return


@gluon.jit
def _packed_arith_reduce_worker(out):
    layout: ttgl.constexpr = ttgl.BlockedLayout([1, 2], [4, 8], [4, 1], [1, 0])
    _packed_arith_reduce_frontend_kernel(out, ttgl.float32, layout)


@gluon.jit
def _packed_arith_reduce_warp_specialized(out):
    ttgl.warp_specialize(
        [(_packed_arith_reduce_default, (out, )), (_packed_arith_reduce_worker, (out, ))],
        [4],
    )


def test_packed_arith_reduce_warp_specialized_frontend():
    module = run_parser(_packed_arith_reduce_warp_specialized, *make_args(MockTensor(ttgl.float32), num_warps=8),
                        target=BLACKWELL_TARGET)
    text = module.str_nodebug()
    assert "num_warps(4)" in text
    assert "ttng.packed_arith add" in text


@gluon.jit
def _packed_arith_frontend_kernel(operation: ttgl.constexpr, lhs_dtype: ttgl.constexpr, rhs_dtype: ttgl.constexpr,
                                  result_dtype: ttgl.constexpr, use_x4: ttgl.constexpr):
    layout: ttgl.constexpr = ttgl.BlockedLayout([4], [32], [4], [0])
    lhs = ttgl.full([256], 1.0, lhs_dtype, layout)
    rhs = ttgl.full([256], 2.0, rhs_dtype, layout)
    acc = ttgl.full([256], 3.0, rhs_dtype if result_dtype is None else result_dtype, layout)

    if use_x4:
        if operation == "add":
            result = rubin.add4(lhs, rhs, dtype=result_dtype)
        elif operation == "sub":
            result = rubin.sub4(lhs, rhs, dtype=result_dtype)
        elif operation == "mul":
            result = rubin.mul4(lhs, rhs, dtype=result_dtype)
        else:
            result = rubin.fma4(lhs, rhs, acc, dtype=result_dtype)
    else:
        if operation == "add":
            result = blackwell.add2(lhs, rhs, dtype=result_dtype)
        elif operation == "sub":
            result = blackwell.sub2(lhs, rhs, dtype=result_dtype)
        elif operation == "mul":
            result = blackwell.mul2(lhs, rhs, dtype=result_dtype)
        elif operation == "fma":
            result = blackwell.fma2(lhs, rhs, acc, dtype=result_dtype)
        elif operation == "min":
            result = blackwell.min2(lhs, rhs, dtype=result_dtype)
        else:
            result = blackwell.max2(lhs, rhs, dtype=result_dtype)

    if result_dtype is not None:
        ttgl.static_assert(result.dtype == result_dtype)
    elif lhs_dtype == rhs_dtype:
        ttgl.static_assert(result.dtype == lhs_dtype)


@pytest.mark.parametrize(
    "operation, lhs_dtype, rhs_dtype, result_dtype, expected_dtype",
    [
        pytest.param("add", ttgl.float16, ttgl.float32, None, "f32", id="upcast-f16"),
        pytest.param("add", ttgl.bfloat16, ttgl.float32, None, "f32", id="upcast-bf16"),
        pytest.param("sub", ttgl.float32, ttgl.float32, ttgl.float16, "f16", id="downcast-f16"),
        pytest.param("mul", ttgl.float32, ttgl.float32, ttgl.bfloat16, "bf16", id="downcast-bf16"),
        pytest.param("mul", ttgl.float16, ttgl.bfloat16, None, "f16", id="cross-half"),
        pytest.param("fma", ttgl.float16, ttgl.float32, None, "f32", id="mixed-fma"),
    ],
)
def test_rubin_packed_arith_mixed_frontend(operation, lhs_dtype, rhs_dtype, result_dtype, expected_dtype):
    module = run_parser(_packed_arith_frontend_kernel, *make_args(operation, lhs_dtype, rhs_dtype, result_dtype, False),
                        target=RUBIN_TARGET)
    text = module.str_nodebug()
    assert f"ttng.packed_arith {operation}" in text
    assert re.search(rf"ttng\.packed_arith {operation} .* -> tensor<256x{expected_dtype},", text)


@pytest.mark.parametrize("operation", ["add", "sub", "mul", "fma"])
@pytest.mark.parametrize(
    "lhs_dtype, rhs_dtype, expected_dtype",
    [
        pytest.param(ttgl.float8e4nv, ttgl.float8e4nv, "f8E4M3FN", id="e4m3"),
        pytest.param(ttgl.float8e5, ttgl.float8e5, "f8E5M2", id="e5m2"),
        pytest.param(ttgl.float8e5, ttgl.float8e4nv, "f8E4M3FN", id="mixed-fp8"),
    ],
)
def test_rubin_packed_arith_x4_frontend(operation, lhs_dtype, rhs_dtype, expected_dtype):
    result_dtype = ttgl.float8e4nv if operation == "mul" and lhs_dtype != rhs_dtype else None
    module = run_parser(_packed_arith_frontend_kernel, *make_args(operation, lhs_dtype, rhs_dtype, result_dtype, True),
                        target=RUBIN_TARGET)
    assert re.search(rf"ttng\.packed_arith {operation} .* -> tensor<256x{expected_dtype},", module.str_nodebug())


@gluon.jit
def _rubin_packed_fp4_frontend_kernel(only_fp4: ttgl.constexpr):
    fp4_layout: ttgl.constexpr = ttgl.BlockedLayout([2], [32], [4], [0])
    packed_layout: ttgl.constexpr = ttgl.BlockedLayout([4], [32], [4], [0])
    lhs = ttgl.full([128], 1, ttgl.int8, fp4_layout)
    if only_fp4:
        rhs = ttgl.full([128], 2, ttgl.int8, fp4_layout)
        result = rubin.mul4(lhs, rhs, dtype=ttgl.float8e4nv)
    else:
        rhs = ttgl.full([256], 2.0, ttgl.float8e4nv, packed_layout)
        result = rubin.add4(lhs, rhs)
    ttgl.static_assert(result.dtype == ttgl.float8e4nv)


@pytest.mark.parametrize("only_fp4", [False, True], ids=["mixed-fp4", "two-fp4-operands"])
def test_rubin_packed_arith_fp4_frontend(only_fp4):
    module = run_parser(_rubin_packed_fp4_frontend_kernel, *make_args(only_fp4), target=RUBIN_TARGET)
    operation = "mul" if only_fp4 else "add"
    text = module.str_nodebug()
    assert f"ttng.packed_arith {operation}" in text
    assert "ttg.fp4_to_fp" not in text


@gluon.jit
def _packed_arith_scalar_frontend_kernel(typed_scalar: ttgl.constexpr):
    layout: ttgl.constexpr = ttgl.BlockedLayout([4], [32], [4], [0])
    value = ttgl.full([256], 1.0, ttgl.float16, layout)
    if typed_scalar:
        scalar = ttgl.full((), 2.0, ttgl.float32)
        result = blackwell.fma2(value, scalar, 3.0)
        ttgl.static_assert(result.dtype == ttgl.float32)
    else:
        result = blackwell.fma2(value, 2.0, 3.0)
        ttgl.static_assert(result.dtype == ttgl.float16)


@pytest.mark.parametrize("typed_scalar", [False, True])
def test_packed_arith_scalar_broadcast_frontend(typed_scalar):
    module = run_parser(_packed_arith_scalar_frontend_kernel, *make_args(typed_scalar), target=BLACKWELL_TARGET)
    assert "ttng.packed_arith fma" in module.str_nodebug()


@pytest.mark.parametrize("dtype, ir_dtype", [(ttgl.float16, "f16"), (ttgl.bfloat16, "bf16"), (ttgl.float32, "f32"),
                                             (ttgl.float64, "f64")])
@pytest.mark.parametrize("scalar", [False, True])
def test_exp2_preserves_input_type(dtype, ir_dtype, scalar):

    @gluon.jit
    def kernel(dtype: ttgl.constexpr, scalar: ttgl.constexpr):
        if scalar:
            value = ttgl.full((), 1.0, dtype)
        else:
            layout: ttgl.constexpr = ttgl.BlockedLayout([2], [32], [4], [0])
            value = ttgl.full([128], 1.0, dtype, layout)
        result = ttgl.exp2(value)
        ttgl.static_assert(result.type == value.type)

    module = run_parser(kernel, args=(dtype, scalar), target=BLACKWELL_TARGET)
    exp = [line for line in module.str_nodebug().splitlines() if "math.exp2" in line]
    assert len(exp) == 1
    assert f": {ir_dtype}" in exp[0] if scalar else f"tensor<128x{ir_dtype}," in exp[0]


@pytest.mark.parametrize("dtype", [ttgl.int32, ttgl.float8e5])
def test_exp2_rejects_unsupported_input_type(dtype):

    @gluon.jit
    def kernel(dtype: ttgl.constexpr):
        layout: ttgl.constexpr = ttgl.BlockedLayout([2], [32], [4], [0])
        value = ttgl.full([128], 1, dtype, layout)
        ttgl.exp2(value)

    with pytest.raises(CompilationError, match="Expected dtype"):
        run_parser(kernel, args=(dtype, ), target=BLACKWELL_TARGET)


@pytest.mark.parametrize("dtype, value, ir_dtype", [(ttgl.float16, 1.0, "f16"), (ttgl.bfloat16, 1.0, "bf16"),
                                                    (ttgl.float32, 2.0**-127, "f32")])
def test_math_scalar_promotion(dtype, value, ir_dtype):

    @gluon.jit
    def kernel(dtype: ttgl.constexpr, value: ttgl.constexpr):
        layout: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [4], [0])
        x = ttgl.full([128], 1.0, dtype, layout)
        mask = x < value
        ttgl.static_assert(mask.dtype == ttgl.int1)
        result = ttgl.fma(value, x, value)
        ttgl.static_assert(result.dtype == dtype)
        result = ttgl.clamp(x, value, value)
        ttgl.static_assert(result.dtype == dtype)
        result = ttgl.fdiv(x, value)
        ttgl.static_assert(result.dtype == ttgl.float32)

    module = run_parser(kernel, args=(dtype, value), target=BLACKWELL_TARGET)
    comparisons = [line for line in module.str_nodebug().splitlines() if "arith.cmpf" in line]
    assert len(comparisons) == 1
    assert f"tensor<128x{ir_dtype}," in comparisons[0]


@pytest.mark.parametrize("dtype, bound_dtype, result_dtype", [
    (ttgl.int8, ttgl.int8, ttgl.int8),
    (ttgl.uint64, ttgl.uint64, ttgl.uint64),
    (ttgl.int1, ttgl.int1, ttgl.int1),
    (ttgl.int8, ttgl.int16, ttgl.int16),
    (ttgl.int32, ttgl.uint32, ttgl.uint32),
    (ttgl.uint32, ttgl.int64, ttgl.int64),
    (ttgl.int32, ttgl.float32, ttgl.float32),
])
def test_clamp_integer_broadcast_promotion(dtype, bound_dtype, result_dtype):

    @gluon.jit
    def kernel(dtype: ttgl.constexpr, bound_dtype: ttgl.constexpr, result_dtype: ttgl.constexpr):
        layout: ttgl.constexpr = ttgl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
        x = ttgl.full([4, 1], 1, dtype, layout)
        upper = ttgl.full([1, 8], 1, bound_dtype, layout)
        lower: ttgl.constexpr = False if dtype == ttgl.int1 else 0
        result = ttgl.clamp(x, lower, upper)
        ttgl.static_assert(result.dtype == result_dtype)
        ttgl.static_assert(result.shape == [4, 8])

    run_parser(kernel, args=(dtype, bound_dtype, result_dtype), target=BLACKWELL_TARGET)


@gluon.jit
def _packed_arith_invalid_frontend_kernel(case: ttgl.constexpr):
    layout: ttgl.constexpr = ttgl.BlockedLayout([4], [32], [4], [0])
    value = ttgl.full([256], 1.0, ttgl.float32, layout)
    if case == "dtype":
        blackwell.add2(value, value, dtype="float32")
    else:
        blackwell.add2(1.0, 2.0)


@pytest.mark.parametrize(
    "case, message",
    [
        ("dtype", "expected 'dtype' to be a dtype"),
        ("scalars", "packed arithmetic requires at least one distributed tensor operand"),
    ],
)
def test_packed_arith_frontend_errors(case, message):
    with pytest.raises(CompilationError) as exc:
        run_parser(_packed_arith_invalid_frontend_kernel, *make_args(case), target=BLACKWELL_TARGET)
    assert message in str(exc.value.__cause__)


@gluon.jit
def ampere_mbarrier_arrive_kernel():
    bar = ttgl.allocate_shared_memory(ttgl.int64, [1], ampere_mbarrier.MBarrierLayout())
    ampere_mbarrier.init(bar, count=1)
    ampere_mbarrier.arrive(bar)
    phase = 0
    ampere_mbarrier.wait(bar, phase)
    ampere_mbarrier.invalidate(bar)


@pytest.mark.parametrize("target", [AMPERE_TARGET, HOPPER_TARGET, BLACKWELL_TARGET])
def test_ampere_mbarrier_arrive(target):
    # Smoke test that the Ampere mbarrier.arrive wrapper still wires through
    # to the create_mbarrier_arrive binding after the multicast signature change.
    run_parser(ampere_mbarrier_arrive_kernel, target=target)


@pytest.mark.parametrize("op", [ampere_mbarrier.arrive, ampere_mbarrier.wait])
def test_ampere_mbarrier_signature(op):
    assert {"sem", "scope"}.isdisjoint(op.signature.parameters)


def test_mbarrier_arrive_multicast_not_exposed_on_blackwell():

    @gluon.jit
    def kernel():
        bar = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.arrive(bar, count=1, multicast_cta=0x1)

    with pytest.raises(CompilationError, match="multicast_cta"):
        run_parser(kernel, *make_args(num_ctas=2), target=BLACKWELL_TARGET)


def test_mbarrier_arrive_multicast_negative_mask():

    @gluon.jit
    def kernel():
        bar = ttgl.allocate_shared_memory(ttgl.int64, [1], rubin.mbarrier.MBarrierLayout())
        rubin.mbarrier.arrive(bar, count=1, multicast_cta=-1)

    with pytest.raises(CompilationError) as e:
        run_parser(kernel, *make_args(num_ctas=2), target=RUBIN_TARGET)

    assert "multicast_cta must be positive" in str(e.value)


def test_mbarrier_arrive_multicast_mask_too_large():

    @gluon.jit
    def kernel():
        bar = ttgl.allocate_shared_memory(ttgl.int64, [1], rubin.mbarrier.MBarrierLayout())
        rubin.mbarrier.arrive(bar, count=1, multicast_cta=2)

    with pytest.raises(CompilationError) as e:
        run_parser(kernel, *make_args(num_ctas=2), target=RUBIN_TARGET)

    assert "multicast_cta must be <= num_ctas - 1" in str(e.value)


def test_mbarrier_arrive_multicast_non_int_mask():

    @gluon.jit
    def kernel():
        bar = ttgl.allocate_shared_memory(ttgl.int64, [1], rubin.mbarrier.MBarrierLayout())
        rubin.mbarrier.arrive(bar, count=1, multicast_cta=1.5)

    with pytest.raises(CompilationError) as e:
        run_parser(kernel, *make_args(num_ctas=2), target=RUBIN_TARGET)

    assert "multicast_cta must be an int" in str(e.value)


@gluon.jit
def tcgen05_mma_kernel(nvmma_layout: ttgl.constexpr, acc_layout: ttgl.constexpr):
    a = ttgl.allocate_shared_memory(ttgl.float16, [128, 128], nvmma_layout)
    b = ttgl.allocate_shared_memory(ttgl.float16, [128, 128], nvmma_layout)
    acc = blackwell.allocate_tensor_memory(ttgl.float16, [128, 128], acc_layout)
    blackwell.tcgen05_mma(a, b, acc)


def test_tcgen05_mma():
    nvmma_layout = ttgl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
    acc_layout = TensorMemoryLayout([128, 128], col_stride=2)

    mod = run_parser(tcgen05_mma_kernel, *make_args(nvmma_layout, acc_layout), target=BLACKWELL_TARGET)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 2>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tcgen05_mma_kernel() attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    %result = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf16, #tmem, #ttng.tensor_memory, mutable>
    %true = arith.constant true
    %true_0 = arith.constant true
    %2 = ttng.tc_gen5_mma %0, %1, %result[], %true, %true_0 {is_async} : !ttg.memdesc<128x128xf16, #shared, #smem, mutable>, !ttg.memdesc<128x128xf16, #shared, #smem, mutable>, !ttg.memdesc<128x128xf16, #tmem, #ttng.tensor_memory, mutable>
    tt.return
  }
}
""")


@gluon.jit
def tcgen05_mma_scaled_kernel(nvmma_layout: ttgl.constexpr, acc_layout: ttgl.constexpr, scale_layout: ttgl.constexpr,
                              shared_scale: ttgl.constexpr):
    a = ttgl.allocate_shared_memory(ttgl.float8e5, [128, 128], nvmma_layout)
    b = ttgl.allocate_shared_memory(ttgl.float8e5, [128, 128], nvmma_layout)
    scale_a = blackwell.allocate_tensor_memory(ttgl.int8, [128, 32], scale_layout)
    scale_b = blackwell.allocate_tensor_memory(ttgl.int8, [128, 32], scale_layout)
    if shared_scale is not None:
        scale = ttgl.allocate_shared_memory(ttgl.int8, [128, 32], ttgl.SwizzledSharedLayout(1, 1, 1, [1, 0]))
        if shared_scale == "a":
            scale_a = scale
        else:
            scale_b = scale
    acc = blackwell.allocate_tensor_memory(ttgl.float16, [128, 128], acc_layout)
    blackwell.tcgen05_mma_scaled(a, b, acc, scale_a, scale_b, "e5m2", "e5m2")


@builtin
def assert_tmem_scales_layout_roundtrip(memdesc, expected_layout, _semantic=None):
    expected_layout = _unwrap_if_constexpr(expected_layout)
    actual_layout = _semantic.builder.get_gluon_layout_from_memdesc(memdesc.handle)
    assert actual_layout == expected_layout, f"expected {expected_layout}, got {actual_layout}"


@gluon.jit
def tmem_scales_layout_roundtrip_kernel(scale_layout: ttgl.constexpr):
    scale = blackwell.allocate_tensor_memory(ttgl.int8, [128, 8], scale_layout)
    assert_tmem_scales_layout_roundtrip(scale, scale_layout)


@pytest.mark.parametrize(
    "target,scale_layout",
    [
        pytest.param(BLACKWELL_TARGET, blackwell.TensorMemoryScalesLayout(), id="blackwell-mn-then-k"),
        pytest.param(RUBIN_TARGET, rubin.TensorMemoryScalesLayout(), id="rubin-mn-then-k"),
        pytest.param(
            RUBIN_TARGET,
            rubin.TensorMemoryScalesLayout(block_rep_order="kThenMn"),
            id="rubin-k-then-mn",
        ),
    ],
)
def test_tmem_scales_layout_roundtrip(target, scale_layout):
    run_parser(tmem_scales_layout_roundtrip_kernel, *make_args(scale_layout), target=target)


@pytest.mark.parametrize("shared_scale", [None, "a", "b"])
def test_tcgen05_mma_scaled(shared_scale):
    nvmma_layout = ttgl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
    scale_layout = TensorMemoryScalesLayout()
    acc_layout = TensorMemoryLayout([128, 128], col_stride=2)

    args = make_args(nvmma_layout, acc_layout, scale_layout, shared_scale)
    if shared_scale is not None:
        with pytest.raises(CompilationError, match=f"{shared_scale}_scale must be a tensor memory descriptor"):
            run_parser(tcgen05_mma_scaled_kernel, *args, target=BLACKWELL_TARGET)
        return

    mod = run_parser(tcgen05_mma_scaled_kernel, *args, target=BLACKWELL_TARGET)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 2>
#tmem_scales = #ttng.tensor_memory_scales_encoding<>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tcgen05_mma_scaled_kernel() attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<128x128xf8E5M2, #shared, #smem, mutable>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<128x128xf8E5M2, #shared, #smem, mutable>
    %result = ttng.tmem_alloc : () -> !ttg.memdesc<128x32xi8, #tmem_scales, #ttng.tensor_memory, mutable>
    %result_0 = ttng.tmem_alloc : () -> !ttg.memdesc<128x32xi8, #tmem_scales, #ttng.tensor_memory, mutable>
    %result_1 = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf16, #tmem, #ttng.tensor_memory, mutable>
    %true = arith.constant true
    %true_2 = arith.constant true
    %2 = ttng.tc_gen5_mma_scaled %0, %1, %result_1[], %result, %result_0, %true, %true_2 lhs = e5m2 rhs = e5m2 {is_async} : !ttg.memdesc<128x128xf8E5M2, #shared, #smem, mutable>, !ttg.memdesc<128x128xf8E5M2, #shared, #smem, mutable>, !ttg.memdesc<128x128xf16, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<128x32xi8, #tmem_scales, #ttng.tensor_memory, mutable>, !ttg.memdesc<128x32xi8, #tmem_scales, #ttng.tensor_memory, mutable>
    tt.return
  }
}
""")


@gluon.jit
def tcgen05_mma_mbar_kernel(nvmma_layout: ttgl.constexpr, acc_layout: ttgl.constexpr):
    a = ttgl.allocate_shared_memory(ttgl.float16, [128, 128], nvmma_layout)
    b = ttgl.allocate_shared_memory(ttgl.float16, [128, 128], nvmma_layout)
    bar = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
    acc = blackwell.allocate_tensor_memory(ttgl.float16, [128, 128], acc_layout)
    blackwell.tcgen05_mma(a, b, acc, mbarriers=[bar])


def test_tcgen05_mma_mbar():
    nvmma_layout = ttgl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
    acc_layout = TensorMemoryLayout([128, 128], col_stride=2)

    mod = run_parser(tcgen05_mma_mbar_kernel, *make_args(nvmma_layout, acc_layout), target=BLACKWELL_TARGET)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 2>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tcgen05_mma_mbar_kernel() attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    %2 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %result = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf16, #tmem, #ttng.tensor_memory, mutable>
    %true = arith.constant true
    %true_0 = arith.constant true
    %true_1 = arith.constant true
    %3 = ttng.tc_gen5_mma %0, %1, %result[], %true, %true_0, %2[%true_1] {is_async} : !ttg.memdesc<128x128xf16, #shared, #smem, mutable>, !ttg.memdesc<128x128xf16, #shared, #smem, mutable>, !ttg.memdesc<128x128xf16, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }
}
""")


@gluon.jit
def _rubin_tcgen05_fence_kernel():
    # CHECK: ttng.tc_gen5_fence {before = true}
    rubin.tcgen05_fence(sem="release")
    # CHECK-NEXT: ttg.barrier
    ttgl.barrier()
    # CHECK-NEXT: ttng.tc_gen5_fence {before = false}
    rubin.tcgen05_fence(sem="acquire")


def test_tcgen05_fence_rubin():
    run_filecheck_test(_rubin_tcgen05_fence_kernel, target=RUBIN_TARGET)


@pytest.mark.parametrize("sem", ["relaxed", True])
def test_tcgen05_fence_invalid_sem(sem):

    @gluon.jit
    def kernel(sem: ttgl.constexpr):
        blackwell.tcgen05_fence(sem=sem)

    with pytest.raises(CompilationError, match="sem must be 'release' or 'acquire'"):
        run_parser(kernel, *make_args(sem), target=BLACKWELL_TARGET)


@filecheck_test
@gluon.jit
def test_tcgen05_commit():
    # CHECK-LABEL: test_tcgen05_commit
    barrier = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
    # CHECK: [[BARRIER:%.*]] = ttg.local_alloc
    # CHECK: ttng.tc_gen5_commit [[BARRIER]]
    blackwell.tcgen05_commit(barrier)


@gluon.jit
def tcgen05_commit_multicast_two_ctas_kernel():
    barrier = mbarrier.allocate_mbarrier(two_ctas=True)
    mbarrier.expect(barrier, 4)


def test_tcgen05_commit_multicast_two_ctas():
    mod = run_parser(tcgen05_commit_multicast_two_ctas_kernel, *make_args(num_ctas=2), target=BLACKWELL_TARGET)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tcgen05_commit_multicast_two_ctas_kernel() attributes {noinline = false} {
    %0 = tt.call @triton.experimental.gluon.language.nvidia.ampere.mbarrier.allocate_mbarrier__cNone_cTrue() : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %true = arith.constant true
    ttng.barrier_expect %0, 4, %true : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }
  tt.func private @triton.experimental.gluon.language.nvidia.ampere.mbarrier.allocate_mbarrier__cNone_cTrue() -> !ttg.memdesc<1xi64, #shared, #smem, mutable> attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return %0 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
  ^bb1:  // no predecessors
    %1 = ub.poison : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return %1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
  }
}
""")


@gluon.jit
def warpgroup_mma_kernel(nvmma_layout: ttgl.constexpr, acc_layout: ttgl.constexpr):
    a = ttgl.allocate_shared_memory(ttgl.float16, [128, 128], nvmma_layout)
    b = ttgl.allocate_shared_memory(ttgl.float16, [128, 128], nvmma_layout)
    acc = ttgl.full([128, 128], 0, dtype=ttgl.float16, layout=acc_layout)
    acc = hopper.warpgroup_mma(a, b, acc)
    ttgl.static_assert(isinstance(acc, ttgl.tensor))

    acc = hopper.warpgroup_mma(a, b, acc, is_async=True)
    ttgl.static_assert(isinstance(acc, hopper.warpgroup_mma_accumulator))


def test_warpgroup_mma():
    nvmma_layout = ttgl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
    mma_layout = ttgl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 32, 16])
    mod = run_parser(
        warpgroup_mma_kernel,
        *make_args(nvmma_layout, mma_layout),
        target=HOPPER_TARGET,
    )
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 32, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @warpgroup_mma_kernel() attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    %cst = arith.constant 0.000000e+00 : f16
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<128x128xf16, #mma>
    %true = arith.constant true
    %2 = ttng.warp_group_dot %0, %1, %cst_0, %true {inputPrecision = 0 : i32} : !ttg.memdesc<128x128xf16, #shared, #smem, mutable> * !ttg.memdesc<128x128xf16, #shared, #smem, mutable> -> tensor<128x128xf16, #mma>
    %true_1 = arith.constant true
    %3 = ttng.warp_group_dot %0, %1, %2, %true_1 {inputPrecision = 0 : i32, isAsync = true} : !ttg.memdesc<128x128xf16, #shared, #smem, mutable> * !ttg.memdesc<128x128xf16, #shared, #smem, mutable> -> tensor<128x128xf16, #mma>
    tt.return
  }
}
""")


@gluon.jit
def warpgroup_mma_explicit_none_kernel(nvmma_layout: ttgl.constexpr, acc_layout: ttgl.constexpr):
    a = ttgl.allocate_shared_memory(ttgl.float8e4nv, [128, 128], nvmma_layout)
    b = ttgl.allocate_shared_memory(ttgl.float8e4nv, [128, 128], nvmma_layout)
    acc = ttgl.full([128, 128], 0, dtype=ttgl.float32, layout=acc_layout)
    # CHECK: ttng.warp_group_dot {{.*}} {[[ATTRS:.*]]} :
    hopper.warpgroup_mma(a, b, acc)
    # CHECK: ttng.warp_group_dot {{.*}} {[[ATTRS]]} :
    hopper.warpgroup_mma(a, b, acc, precision=None, max_num_imprecise_acc=None)


def test_warpgroup_mma_explicit_none():
    nvmma_layout = ttgl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=8, rank=2)
    mma_layout = ttgl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 32, 32])
    run_filecheck_test(warpgroup_mma_explicit_none_kernel, *make_args(nvmma_layout, mma_layout), target=HOPPER_TARGET)


@gluon.jit
def warpgroup_mma_wait_kernel():
    layout: ttgl.constexpr = ttgl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 32, 16])
    acc = hopper.warpgroup_mma_init(ttgl.full([128, 128], 0, dtype=ttgl.float16, layout=layout))
    acc = hopper.warpgroup_mma_wait(num_outstanding=1, deps=[acc])
    _ = acc + acc


def test_warpgroup_mma_wait():
    mod = run_parser(warpgroup_mma_wait_kernel, target=HOPPER_TARGET)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 32, 16]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @warpgroup_mma_wait_kernel() attributes {noinline = false} {
    %cst = arith.constant 0.000000e+00 : f16
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<128x128xf16, #mma>
    %0 = ttng.warp_group_dot_wait %cst_0 {pendings = 1 : i32} : tensor<128x128xf16, #mma>
    %1 = arith.addf %0, %0 : tensor<128x128xf16, #mma>
    tt.return
  }
}
""")


@gluon.jit
def async_tma_kernel(input_desc, XBLOCK: ttgl.constexpr):
    smem = ttgl.allocate_shared_memory(ttgl.float16, [XBLOCK, XBLOCK], input_desc.layout)
    bar = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)

    tma.async_load(input_desc, [0, 0], bar, smem)
    ttgl.static_assert(input_desc.block_type.nbytes == XBLOCK * XBLOCK * 2)
    mbarrier.expect(bar, input_desc.block_type.nbytes)
    mbarrier.wait(bar, 0)

    mbarrier.invalidate(bar)

    tma.async_store(input_desc, [0, 0], smem)
    tma.store_wait(0, deps=[smem])


@gluon.jit
def rubin_tma_validity_kernel(input_desc, XBLOCK: ttgl.constexpr, cache_policy: ttgl.constexpr,
                              report_validity: ttgl.constexpr):
    smem = ttgl.allocate_shared_memory(input_desc.dtype, [XBLOCK, XBLOCK], input_desc.layout)
    bar = ttgl.allocate_shared_memory(ttgl.int64, [1], rubin.mbarrier.MBarrierLayout())
    rubin.mbarrier.init(bar, count=1)

    rubin.mbarrier.expect(bar, input_desc.block_type.nbytes)
    rubin.tma.async_load(input_desc, [0, 0], bar, smem, report_validity=report_validity, cache_policy=cache_policy)
    if report_validity == "none":
        rubin.mbarrier.wait(bar, 0)
    else:
        done, valid = rubin.mbarrier.test_wait_validity(bar, 0)
        _ = done & valid
        rubin.mbarrier.wait(bar, 0, phase_type="conditional")

    rubin.mbarrier.invalidate(bar)


@pytest.mark.parametrize("cache_policy",
                         [None, rubin.CachePolicy(l2=rubin.FractionalEvictionPolicy("evict_first", 1.0))])
@pytest.mark.parametrize("dtype, report_validity, expected", [
    (ttgl.float4e2m1x2, "auto", "per_16B_fp4"),
    (ttgl.float8e4nv, "auto", "per_16B_fp8"),
    (ttgl.float8e5, "auto", "per_16B_fp8"),
    (ttgl.float8e4b15, "auto", "per_16B_fp8"),
    (ttgl.float16, "auto", "per_16B_fp16"),
    (ttgl.bfloat16, "auto", "per_16B_fp16"),
    (ttgl.float32, "auto", "per_16B_fp32"),
    (ttgl.uint8, "full", "per_elem_1B"),
    (ttgl.float4e2m1x2, "full", "per_elem_1B"),
    (ttgl.float32, "full", "per_elem_1B"),
    (ttgl.uint8, "none", None),
])
def test_rubin_tma_validity_ir(cache_policy, dtype, report_validity, expected):
    input = MockTensor(dtype, (1024, 1024))
    xblock = 128
    shared_layout = ttgl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=dtype.primitive_bitwidth, rank=2)
    input_desc = TensorDescriptor.from_tensor(input, [xblock, xblock], shared_layout)

    mod = run_parser(
        rubin_tma_validity_kernel,
        *make_args(input_desc, xblock, cache_policy, report_validity, num_warps=4),
        target=RUBIN_TARGET,
    )
    ir = anonymize_ir(mod.str_nodebug())
    if expected is None:
        assert "reportValidity" not in ir
    else:
        assert f"reportValidity = {expected}" in ir
    if cache_policy is not None:
        assert "cachePolicy = #ttng.cache_policy<l2_primary = evict_first" in ir
    if expected is not None:
        assert ir.count("ttng.barrier_test_wait_report") == 1
        assert "arith.xori" in ir and "arith.andi" in ir
        assert "ttng.wait_barrier" in ir and ", conditional :" in ir


@pytest.mark.parametrize(
    "dtype, report_validity, error",
    [(dtype, "auto", 'report_validity="auto" does not support descriptor dtype')
     for dtype in (ttgl.int8, ttgl.uint8, ttgl.int16, ttgl.int32, ttgl.float8e8m0fnu)] +
    [(ttgl.float16, mode, "Unsupported report_validity")
     for mode in ("per_16B_fp4", "per_16B_fp8", "per_16B_fp16", "per_16B_fp32", "per_elem_1B", "invalid")])
def test_rubin_tma_validity_rejects_unsupported(dtype, report_validity, error):
    input = MockTensor(dtype, (1024, 1024))
    shared_layout = ttgl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=dtype.primitive_bitwidth, rank=2)
    input_desc = TensorDescriptor.from_tensor(input, [128, 128], shared_layout)
    with pytest.raises(CompilationError) as exc:
        run_parser(
            rubin_tma_validity_kernel,
            *make_args(input_desc, 128, None, report_validity, num_warps=4),
            target=RUBIN_TARGET,
        )
    assert error in str(exc.value.__cause__)


@gluon.jit
def rubin_mbarrier_test_wait_validity_multicta_kernel():
    bar = ttgl.allocate_shared_memory(
        ttgl.int64,
        [1],
        rubin.mbarrier.MBarrierLayout(),
    )
    _ = rubin.mbarrier.test_wait_validity(bar, 0)


def test_rubin_mbarrier_test_wait_validity_rejects_multicta():
    with pytest.raises(CompilationError) as exc:
        run_parser(
            rubin_mbarrier_test_wait_validity_multicta_kernel,
            *make_args(num_ctas=2),
            target=RUBIN_TARGET,
        )
    assert "mbarrier.test_wait_validity is only supported when num_ctas == 1" in str(exc.value.__cause__)


@pytest.mark.parametrize("target", [HOPPER_TARGET, BLACKWELL_TARGET])
def test_async_tma(target):
    input = MockTensor(ttgl.float16, (1024, 1024))
    XBLOCK = 128
    shared_layout = ttgl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
    input_desc = TensorDescriptor.from_tensor(input, [XBLOCK, XBLOCK], shared_layout)

    mod = run_parser(
        async_tma_kernel,
        *make_args(input_desc, XBLOCK, num_warps=4),
        target=target,
    )
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @async_tma_kernel(%arg0: !tt.tensordesc<128x128xf16, #shared>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i64) attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %1, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %c0_i32 = arith.constant 0 : i32
    %c0_i32_0 = arith.constant 0 : i32
    %true = arith.constant true
    ttng.async_tma_copy_global_to_local %arg0[%c0_i32, %c0_i32_0] %0, %1, %true : !tt.tensordesc<128x128xf16, #shared>, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    %true_1 = arith.constant true
    ttng.barrier_expect %1, 32768, %true_1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %c0_i32_2 = arith.constant 0 : i32
    %true_3 = arith.constant true
    ttng.wait_barrier %1, %c0_i32_2, %true_3 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.inval_barrier %1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %c0_i32_4 = arith.constant 0 : i32
    %c0_i32_5 = arith.constant 0 : i32
    ttng.async_tma_copy_local_to_global %arg0[%c0_i32_4, %c0_i32_5] %0 : !tt.tensordesc<128x128xf16, #shared>, !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    ttng.async_tma_store_wait {pendings = 0 : i32, read_only} deps %0 : !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    tt.return
  }
}
""")


@gluon.jit
def async_tma_blackwell_kernel(input_desc, XBLOCK: ttgl.constexpr):
    smem = ttgl.allocate_shared_memory(ttgl.float16, [XBLOCK, XBLOCK], input_desc.layout)
    bar = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)

    offset_layout: ttgl.constexpr = ttgl.BlockedLayout([1, 4], [32, 1], [1, 4], [1, 0])
    x_offsets = ttgl.arange(0, XBLOCK, layout=ttgl.SliceLayout(0, offset_layout))
    tma.async_gather(input_desc, x_offsets, 0, bar, smem)
    mbarrier.expect(bar, XBLOCK * XBLOCK * ttgl.float16.primitive_bitwidth // 8)
    mbarrier.wait(bar, 0)

    mbarrier.invalidate(bar)

    tma.async_scatter(input_desc, x_offsets, 0, smem)
    tma.store_wait(0, deps=[smem])


def test_async_tma_blackwell():
    input = MockTensor(ttgl.float16, (1024, 1024))
    XBLOCK = 128
    shared_layout = ttgl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
    input_desc = TensorDescriptor.from_tensor(input, [1, XBLOCK], shared_layout)

    mod = run_parser(
        async_tma_blackwell_kernel,
        *make_args(input_desc, XBLOCK, num_warps=4),
        target=BLACKWELL_TARGET,
    )
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @async_tma_blackwell_kernel(%arg0: !tt.tensordesc<1x128xf16, #shared>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i64) attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %1, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    ttng.async_tma_gather %arg0[%2, %c0_i32] %0, %1, %true : !tt.tensordesc<1x128xf16, #shared>, tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>, i32, !ttg.memdesc<1xi64, #shared1, #smem, mutable>, !ttg.memdesc<128x128xf16, #shared, #smem, mutable>, i1
    %true_0 = arith.constant true
    ttng.barrier_expect %1, 32768, %true_0 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %c0_i32_1 = arith.constant 0 : i32
    %true_2 = arith.constant true
    ttng.wait_barrier %1, %c0_i32_1, %true_2 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.inval_barrier %1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %c0_i32_3 = arith.constant 0 : i32
    ttng.async_tma_scatter %arg0[%2, %c0_i32_3] %0 : !tt.tensordesc<1x128xf16, #shared>, tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>, i32, !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    ttng.async_tma_store_wait {pendings = 0 : i32, read_only} deps %0 : !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    tt.return
  }
}
""")


def test_mlir_attr_error():

    @gluon.jit
    def kernel():
        ttgl.arange(0, 1, layout=ttgl.BlockedLayout([1], [32], [4], [1]))

    with pytest.raises(CompilationError) as e:
        run_parser(kernel)

    assert "order must be a permutation of 0..(rank-1), but was [1]" in str(e.value.__cause__)


def test_tensor_layout_type_changed():

    @gluon.jit
    def kernel():
        layout: ttgl.constexpr = ttgl.BlockedLayout(size_per_thread=[1, 1], threads_per_warp=[1, 32],
                                                    warps_per_cta=[1, 4], order=[1, 0])
        x = ttgl.zeros([128], ttgl.float32)
        y = ttgl.zeros([128, 128], ttgl.float32, layout=layout)
        c = ttgl.to_tensor(True)
        while c:
            x = x + y.sum(axis=0)

    with pytest.raises(CompilationError) as e:
        run_parser(kernel)

    assert "Loop-carried variable x has initial type" in str(e.value)


@gluon.jit
def tmem_index_kernel():
    layout: ttgl.constexpr = TensorMemoryLayout(block=[128, 128], col_stride=1)
    tmem = ttgl.nvidia.blackwell.allocate_tensor_memory(ttgl.int32, [2, 256, 256], layout)
    tmem.index(0)


def test_tmem_index_constexpr():
    expecttest.assert_expected_inline(
        anonymize_ir(run_parser(tmem_index_kernel).str_nodebug()), """\
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tmem_index_kernel() attributes {noinline = false} {
    %result = ttng.tmem_alloc : () -> !ttg.memdesc<2x256x256xi32, #tmem, #ttng.tensor_memory, mutable>
    %c0_i32 = arith.constant 0 : i32
    %0 = ttg.memdesc_index %result[%c0_i32] : !ttg.memdesc<2x256x256xi32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<256x256xi32, #tmem, #ttng.tensor_memory, mutable>
    tt.return
  }
}
""")


@gluon.jit
def tmem_fp4_padded_layout_kernel():
    layout: ttgl.constexpr = TensorMemoryLayout(block=[128, 64], col_stride=1, fp4_padded=True)
    ttgl.nvidia.blackwell.allocate_tensor_memory(ttgl.int8, [128, 64], layout)


def test_tmem_fp4_padded_layout_constexpr():
    expecttest.assert_expected_inline(
        anonymize_ir(run_parser(tmem_fp4_padded_layout_kernel, target=BLACKWELL_TARGET).str_nodebug()), """\
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1, fp4Padded = true>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tmem_fp4_padded_layout_kernel() attributes {noinline = false} {
    %result = ttng.tmem_alloc : () -> !ttg.memdesc<128x64xi8, #tmem, #ttng.tensor_memory, mutable>
    tt.return
  }
}
""")


@gluon.jit
def tmem_subslice_reg_layout_kernel():
    layout: ttgl.constexpr = TensorMemoryLayout(block=[128, 256], col_stride=1, cga_layout=((1, 0), (2, 0)))
    tmem = ttgl.nvidia.blackwell.allocate_tensor_memory(ttgl.float32, [2, 512, 256], layout)
    sub = tmem.index(0).slice(0, 32)
    _ = sub.load()


def test_tmem_subslice_reg_layout_constexpr():
    expecttest.assert_expected_inline(
        anonymize_ir(
            run_parser(
                tmem_subslice_reg_layout_kernel,
                *make_args(num_warps=4, num_ctas=4),
                target=BLACKWELL_TARGET,
            ).str_nodebug()), """\
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = [[128, 0], [256, 0]]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 256, colStride = 1, CGALayout = [[1, 0], [2, 0]]>
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tmem_subslice_reg_layout_kernel() attributes {noinline = false} {
    %result = ttng.tmem_alloc : () -> !ttg.memdesc<2x512x256xf32, #tmem, #ttng.tensor_memory, mutable>
    %c0_i32 = arith.constant 0 : i32
    %0 = ttg.memdesc_index %result[%c0_i32] : !ttg.memdesc<2x512x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<512x256xf32, #tmem, #ttng.tensor_memory, mutable>
    %1 = ttng.tmem_subslice %0 {offset = 0 : i32} : !ttg.memdesc<512x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<512x32xf32, #tmem, #ttng.tensor_memory, mutable, 512x256>
    %result_0 = ttng.tmem_load %1 : !ttg.memdesc<512x32xf32, #tmem, #ttng.tensor_memory, mutable, 512x256> -> tensor<512x32xf32, #linear>
    tt.return
  }
}
""")


@gluon.jit
def tmem_subslice_noncontiguous_kernel():
    layout: ttgl.constexpr = TensorMemoryLayout(block=[128, 128], col_stride=1)
    tmem = ttgl.nvidia.blackwell.allocate_tensor_memory(ttgl.float32, [256, 256], layout)
    tmem.slice(0, 128, dim=0)


def test_tmem_subslice_noncontiguous():
    ir = run_parser(tmem_subslice_noncontiguous_kernel, target=BLACKWELL_TARGET).str_nodebug()
    assert "ttng.tmem_subslice" in ir
    assert "!ttg.memdesc<128x256xf32" in ir


@gluon.jit
def tmem_pipeline_stage_subslice_kernel():
    layout: ttgl.constexpr = TensorMemoryLayout(block=[128, 64], col_stride=1)
    parent = blackwell.allocate_tensor_memory(ttgl.float32, [5, 128, 64], layout)
    stages = parent.slice(2, 2, dim=0)
    stages.slice(0, 32, dim=2)


def test_tmem_pipeline_stage_subslice_constexpr():
    ir = run_parser(tmem_pipeline_stage_subslice_kernel, target=BLACKWELL_TARGET).str_nodebug()
    assert "dim = 0 : i32" in ir
    assert "dim = 2 : i32" in ir
    assert "mutable, 5x128x64>" in ir


@filecheck_test
@gluon.jit
def test_tmem_reduction_default_layout_constexpr():
    # CHECK-LABEL: @test_tmem_reduction_default_layout_constexpr
    layout: ttgl.constexpr = TensorMemoryLayout(block=[128, 128], col_stride=1)
    tmem = ttgl.nvidia.blackwell.allocate_tensor_memory(ttgl.float32, [128, 128], layout)
    # CHECK: ttng.tmem_load {{.*}} {abs = true, redOp = #ttng.redOp<min>}
    _ = tmem.load_min(abs=True)
    # CHECK: ttng.tmem_load {{.*}} {NaN = true, redOp = #ttng.redOp<max>}
    # CHECK-NOT: ttng.tmem_load
    # CHECK: tt.return
    _ = tmem.load_max(propagate_nan=tl.PropagateNan.ALL)


@gluon.jit
def smem_and_layout_user(smem, a: ttgl.constexpr):
    pass


def test_layout_mangling():

    @gluon.jit
    def kernel():
        a: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        smem = ttgl.allocate_shared_memory(ttgl.int32, [32, 32], a)
        smem_and_layout_user(smem, a)

    expecttest.assert_expected_inline(
        anonymize_ir(run_parser(kernel).str_nodebug()), """\
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @kernel() attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<32x32xi32, #shared, #smem, mutable>
    tt.call @test_frontend.smem_and_layout_user__MDi32S32_32SLSSS_1_1_1_1_0__SSSLAS32_32ASMD_cSSS_1_1_1_1_0__SSS(%0) : (!ttg.memdesc<32x32xi32, #shared, #smem, mutable>) -> ()
    tt.return
  }
  tt.func private @test_frontend.smem_and_layout_user__MDi32S32_32SLSSS_1_1_1_1_0__SSSLAS32_32ASMD_cSSS_1_1_1_1_0__SSS(%arg0: !ttg.memdesc<32x32xi32, #shared, #smem, mutable>) attributes {noinline = false} {
    tt.return
  }
}
""")


@gluon.jit
def broadcast_kernel():
    layout: ttgl.constexpr = ttgl.BlockedLayout([1, 1], [2, 16], [4, 1], [1, 0])
    a = ttgl.arange(0, 16, layout=ttgl.SliceLayout(0, layout))[None, :]
    b = ttgl.arange(0, 16, layout=ttgl.SliceLayout(1, layout))[:, None]
    0 + a + b


@pytest.mark.parametrize("target", ALL_TARGETS)
def test_broadcast(target):
    mod = run_parser(broadcast_kernel, target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @broadcast_kernel() attributes {noinline = false} {
    %0 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %3 = tt.expand_dims %2 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<16x1xi32, #blocked>
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<0> : tensor<1x16xi32, #blocked>
    %4 = arith.addi %cst, %1 : tensor<1x16xi32, #blocked>
    %5 = tt.broadcast %4 : tensor<1x16xi32, #blocked> -> tensor<16x16xi32, #blocked>
    %6 = tt.broadcast %3 : tensor<16x1xi32, #blocked> -> tensor<16x16xi32, #blocked>
    %7 = arith.addi %5, %6 : tensor<16x16xi32, #blocked>
    tt.return
  }
}
""")


@gluon.jit
def math_kernel():
    layout: ttgl.constexpr = ttgl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    a = ttgl.full([16, 16], 1, ttgl.float32, layout)
    b = ttgl.full([16, 16], 2, ttgl.float32, layout)
    c = ttgl.full([16, 16], 4, ttgl.float32, layout)
    d = ttgl.full([16, 16], 1, ttgl.int32, layout)
    e = ttgl.full([16, 16], 1, ttgl.int32, layout)
    ttgl.umulhi(d, e)
    ttgl.exp(a)
    ttgl.exp2(a)
    ttgl.log(a)
    ttgl.log2(a)
    ttgl.cos(a)
    ttgl.sin(a)
    ttgl.sqrt(a)
    ttgl.sqrt_rn(a)
    ttgl.rsqrt(a)
    ttgl.abs(a)
    ttgl.fdiv(a, b)
    ttgl.div_rn(a, b)
    ttgl.erf(a)
    ttgl.floor(a)
    ttgl.ceil(a)
    ttgl.fma(a, b, c)
    ttgl.fdiv(a, b, approx=True)


@pytest.mark.parametrize("target", ALL_TARGETS)
def test_math(target):
    mod = run_parser(math_kernel, target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @math_kernel() attributes {noinline = false} {
    %cst = arith.constant 1.000000e+00 : f32
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<16x16xf32, #blocked>
    %cst_1 = arith.constant 2.000000e+00 : f32
    %cst_2 = arith.constant dense<2.000000e+00> : tensor<16x16xf32, #blocked>
    %cst_3 = arith.constant 4.000000e+00 : f32
    %cst_4 = arith.constant dense<4.000000e+00> : tensor<16x16xf32, #blocked>
    %c1_i32 = arith.constant 1 : i32
    %cst_5 = arith.constant dense<1> : tensor<16x16xi32, #blocked>
    %c1_i32_6 = arith.constant 1 : i32
    %cst_7 = arith.constant dense<1> : tensor<16x16xi32, #blocked>
    %0 = tt.mulhiui %cst_5, %cst_7 : tensor<16x16xi32, #blocked>
    %1 = math.exp %cst_0 : tensor<16x16xf32, #blocked>
    %2 = math.exp2 %cst_0 : tensor<16x16xf32, #blocked>
    %3 = math.log %cst_0 : tensor<16x16xf32, #blocked>
    %4 = math.log2 %cst_0 : tensor<16x16xf32, #blocked>
    %5 = math.cos %cst_0 : tensor<16x16xf32, #blocked>
    %6 = math.sin %cst_0 : tensor<16x16xf32, #blocked>
    %7 = math.sqrt %cst_0 : tensor<16x16xf32, #blocked>
    %8 = tt.precise_sqrt %cst_0 : tensor<16x16xf32, #blocked>
    %9 = math.rsqrt %cst_0 : tensor<16x16xf32, #blocked>
    %10 = math.absf %cst_0 : tensor<16x16xf32, #blocked>
    %11 = arith.divf %cst_0, %cst_2 : tensor<16x16xf32, #blocked>
    %12 = tt.precise_divf %cst_0, %cst_2 : tensor<16x16xf32, #blocked>
    %13 = math.erf %cst_0 : tensor<16x16xf32, #blocked>
    %14 = math.floor %cst_0 : tensor<16x16xf32, #blocked>
    %15 = math.ceil %cst_0 : tensor<16x16xf32, #blocked>
    %16 = math.fma %cst_0, %cst_2, %cst_4 : tensor<16x16xf32, #blocked>
    %17 = tt.approx_divf %cst_0, %cst_2 : tensor<16x16xf32, #blocked>
    tt.return
  }
}
""")


@gluon.jit
def libdevice_kernel():
    layout: ttgl.constexpr = ttgl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    a = ttgl.full([4, 32], 1, ttgl.float32, layout)
    b = ttgl.full([4, 32], 2, ttgl.float32, layout)
    c = ttgl.full([4, 32], 4, ttgl.float32, layout)

    libdevice.abs(a)
    libdevice.fast_dividef(a, b)
    ttgl.fma(a, b, c)

    libdevice.isnan(a)
    libdevice.isinf(a)


@pytest.mark.parametrize("target", ALL_TARGETS)
def test_libdevice(target):
    mod = run_parser(libdevice_kernel, target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @libdevice_kernel() attributes {noinline = false} {
    %cst = arith.constant 1.000000e+00 : f32
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<4x32xf32, #blocked>
    %cst_1 = arith.constant 2.000000e+00 : f32
    %cst_2 = arith.constant dense<2.000000e+00> : tensor<4x32xf32, #blocked>
    %cst_3 = arith.constant 4.000000e+00 : f32
    %cst_4 = arith.constant dense<4.000000e+00> : tensor<4x32xf32, #blocked>
    %0 = tt.extern_elementwise %cst_0 {libname = "", libpath = "", pure = true, symbol = "..."} : (tensor<4x32xf32, #blocked>) -> tensor<4x32xf32, #blocked>
    %1 = tt.extern_elementwise %cst_0, %cst_2 {libname = "", libpath = "", pure = true, symbol = "..."} : (tensor<4x32xf32, #blocked>, tensor<4x32xf32, #blocked>) -> tensor<4x32xf32, #blocked>
    %2 = math.fma %cst_0, %cst_2, %cst_4 : tensor<4x32xf32, #blocked>
    %3 = tt.extern_elementwise %cst_0 {libname = "", libpath = "", pure = true, symbol = "..."} : (tensor<4x32xf32, #blocked>) -> tensor<4x32xi32, #blocked>
    %c0_i32 = arith.constant 0 : i32
    %cst_5 = arith.constant dense<0> : tensor<4x32xi32, #blocked>
    %4 = arith.cmpi ne, %3, %cst_5 : tensor<4x32xi32, #blocked>
    %5 = tt.extern_elementwise %cst_0 {libname = "", libpath = "", pure = true, symbol = "..."} : (tensor<4x32xf32, #blocked>) -> tensor<4x32xi32, #blocked>
    %c0_i32_6 = arith.constant 0 : i32
    %cst_7 = arith.constant dense<0> : tensor<4x32xi32, #blocked>
    %6 = arith.cmpi ne, %5, %cst_7 : tensor<4x32xi32, #blocked>
    tt.return
  }
}
""")


@gluon.jit
def libdevice_implicit_broadcast_kernel():
    layout: ttgl.constexpr = ttgl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    a = ttgl.full([4, 32], 1, ttgl.float32, layout)
    b = ttgl.full([32], 2, ttgl.float32, ttgl.SliceLayout(0, layout))[None, :]
    c = ttgl.full([4], 4, ttgl.float32, ttgl.SliceLayout(1, layout))[:, None]
    libdevice.abs(a)
    libdevice.fast_dividef(a, b)
    ttgl.fma(a, b, c)


@pytest.mark.parametrize("target", ALL_TARGETS)
def test_libdevice_implicit_broadcast(target):
    mod = run_parser(libdevice_implicit_broadcast_kernel, target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @libdevice_implicit_broadcast_kernel() attributes {noinline = false} {
    %cst = arith.constant 1.000000e+00 : f32
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<4x32xf32, #blocked>
    %cst_1 = arith.constant 2.000000e+00 : f32
    %cst_2 = arith.constant dense<2.000000e+00> : tensor<32xf32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %0 = tt.expand_dims %cst_2 {axis = 0 : i32} : tensor<32xf32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xf32, #blocked>
    %cst_3 = arith.constant 4.000000e+00 : f32
    %cst_4 = arith.constant dense<4.000000e+00> : tensor<4xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %1 = tt.expand_dims %cst_4 {axis = 1 : i32} : tensor<4xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<4x1xf32, #blocked>
    %2 = tt.extern_elementwise %cst_0 {libname = "", libpath = "", pure = true, symbol = "..."} : (tensor<4x32xf32, #blocked>) -> tensor<4x32xf32, #blocked>
    %3 = tt.broadcast %0 : tensor<1x32xf32, #blocked> -> tensor<4x32xf32, #blocked>
    %4 = tt.broadcast %0 : tensor<1x32xf32, #blocked> -> tensor<4x32xf32, #blocked>
    %5 = tt.extern_elementwise %cst_0, %4 {libname = "", libpath = "", pure = true, symbol = "..."} : (tensor<4x32xf32, #blocked>, tensor<4x32xf32, #blocked>) -> tensor<4x32xf32, #blocked>
    %6 = tt.broadcast %0 : tensor<1x32xf32, #blocked> -> tensor<4x32xf32, #blocked>
    %7 = tt.broadcast %1 : tensor<4x1xf32, #blocked> -> tensor<4x32xf32, #blocked>
    %8 = math.fma %cst_0, %6, %7 : tensor<4x32xf32, #blocked>
    tt.return
  }
}
""")


@pytest.mark.parametrize("kind", ["reduce", "scan", "map_elementwise"])
def test_callback_rejects_indirect_load(kind, capfd):

    @gluon.jit(noinline=True)
    def enabled(ptr):
        return ttgl.load(ptr) != 0

    @gluon.jit
    def choose(lhs, rhs):
        return ttgl.where(enabled(lhs), lhs, rhs)

    @gluon.jit
    def kernel(ptr, KIND: ttgl.constexpr):
        offsets = ttgl.arange(0, 32, layout=ttgl.BlockedLayout([1], [32], [4], [0]))
        if KIND == "reduce":
            ttgl.reduce(ptr + offsets, 0, choose)
        elif KIND == "scan":
            ttgl.associative_scan(ptr + offsets, 0, choose)
        else:
            ttgl.map_elementwise(choose, ptr + offsets, ptr + offsets + 1)

    with pytest.raises(CompilationError):
        run_parser(kernel, *make_args(MockTensor(ttgl.int32), kind))
    assert f"'tt.load' op is not allowed in a tt.{kind} callback" in capfd.readouterr().err


@gluon.jit
def pair_add(a0, a1, b0, b1):
    return a0 + b0, a1 + b1


@gluon.jit
def reduce_kernel(out):
    layout: ttgl.constexpr = ttgl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    a = ttgl.full([16, 16], 1, ttgl.float32, layout)
    b = ttgl.full([16, 16], 2, ttgl.float32, layout)
    s0 = a.sum(0)
    ttgl.static_assert(s0.type.layout == ttgl.SliceLayout(0, layout))
    s1 = ttgl.sum(a, 1)
    ttgl.static_assert(s1.type.layout == ttgl.SliceLayout(1, layout))
    s2 = ttgl.sum(a)
    ttgl.static_assert(s2.shape == [])

    scalar = ttgl.max(s0, 0)
    ttgl.static_assert(scalar.type == ttgl.float32)

    s1 = ttgl.convert_layout(s1, s0.type.layout)

    pairs = ttgl.reduce((a, b), 0, pair_add)
    ttgl.static_assert(pairs[0].type.layout == ttgl.SliceLayout(0, layout))
    ttgl.static_assert(pairs[1].type.layout == ttgl.SliceLayout(0, layout))
    result = scalar + s1 + pairs[0] + pairs[1]
    ttgl.store(out + ttgl.arange(0, 16, s0.type.layout), result)


@pytest.mark.parametrize("policy", ["tree", "sequential", "invalid"])
@pytest.mark.parametrize("op", ["reduce", "tuple_reduce"])
@pytest.mark.parametrize("axis,keep_dims", [(1, True), (None, False)])
def test_reduction_in_thread_policy(policy, op, axis, keep_dims):

    @gluon.jit
    def combine(a, b):
        return a + b

    @gluon.jit
    def tuple_combine(a, b, c, d):
        return a + c, b + d

    @gluon.jit
    def kernel(X, POLICY: ttgl.constexpr, AXIS: ttgl.constexpr, KEEP: ttgl.constexpr, OP: ttgl.constexpr):
        x = ttgl.load(X + ttgl.arange(0, 128)).reshape((4, 32))
        if OP == "reduce":
            ttgl.reduce(x, AXIS, combine, keep_dims=KEEP, in_thread_reduction=POLICY)
        else:
            ttgl.reduce((x, x), AXIS, tuple_combine, keep_dims=KEEP, in_thread_reduction=POLICY)

    args = (MockTensor(ttgl.int32), policy, axis, keep_dims, op)
    if policy == "invalid":
        with pytest.raises(CompilationError) as exc:
            run_parser(kernel, args=args)
        cause = exc.value
        while cause.__cause__ is not None:
            cause = cause.__cause__
        assert "in_thread_reduction must be 'tree' or 'sequential'" in str(cause)
    else:
        module = run_parser(kernel, args=args)
        assert module.verify()
        ir = module.str_nodebug()
        if policy == "tree":
            assert "in_thread_reduction" not in ir
        else:
            assert "in_thread_reduction = 1 : i32" in ir


@pytest.mark.parametrize("policy", ["tree", "sequential"])
@pytest.mark.parametrize("target", [HOPPER_TARGET, RUBIN_TARGET, HIP_TARGET_CDNA3, HIP_TARGET_CDNA4, HIP_TARGET_RDNA4])
def test_reduction_in_thread_policy_compile_only(policy, target):

    @gluon.jit
    def combine(a, b):
        return a + b

    @gluon.jit
    def kernel(X, Y, POLICY: ttgl.constexpr, WARP_SIZE: ttgl.constexpr):
        layout: ttgl.constexpr = ttgl.BlockedLayout([1], [WARP_SIZE], [4], [0])
        x = ttgl.load(X + ttgl.arange(0, 2048, layout))
        result = ttgl.reduce(x.to(ttgl.float32), 0, combine, in_thread_reduction=POLICY)
        ttgl.store(Y, result)

    source = gluon.GluonASTSource(kernel, {"X": "*fp16", "Y": "*fp32", "POLICY": "constexpr", "WARP_SIZE": "constexpr"},
                                  {"POLICY": policy, "WARP_SIZE": target.warp_size})
    compiled = triton.compile(source, target=target)
    if policy == "tree":
        assert "in_thread_reduction" not in compiled.asm["ttgir"]
    else:
        assert "in_thread_reduction = 1 : i32" in compiled.asm["ttgir"]


@pytest.mark.parametrize("target", ALL_TARGETS)
def test_reduce(target):
    mod = run_parser(reduce_kernel, *make_args(MockTensor(ttgl.float32)), target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[64], [128]], lane = [[1], [2], [4], [8], [0]], warp = [[16], [32]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @reduce_kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant 1.000000e+00 : f32
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<16x16xf32, #blocked>
    %cst_1 = arith.constant 2.000000e+00 : f32
    %cst_2 = arith.constant dense<2.000000e+00> : tensor<16x16xf32, #blocked>
    %0 = tt.call @triton.language.standard.sum__fp32S16_16SLB1_1_1_32_4_1_1_0_BL_c0_cFalse_cNone(%cst_0) : (tensor<16x16xf32, #blocked>) -> tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %1 = tt.call @triton.language.standard.sum__fp32S16_16SLB1_1_1_32_4_1_1_0_BL_c1_cFalse_cNone(%cst_0) : (tensor<16x16xf32, #blocked>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %2 = tt.call @triton.language.standard.sum__fp32S16_16SLB1_1_1_32_4_1_1_0_BL_cNone_cFalse_cNone(%cst_0) : (tensor<16x16xf32, #blocked>) -> f32
    %3 = tt.call @triton.language.standard.max__fp32S16SLSL0_B1_1_1_32_4_1_1_0_BSLL_c0_cFalse_cTrue_cFalse_cPROPAGATE_NAN.NONE(%0) : (tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked}>>) -> f32
    %4 = ttg.convert_layout %1 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %5:2 = "tt.reduce"(%cst_0, %cst_2) <{axis = 0 : i32}> ({
    ^bb0(%arg1: f32, %arg2: f32, %arg3: f32, %arg4: f32):
      %13:2 = tt.call @test_frontend.pair_add__fp32_fp32_fp32_fp32(%arg1, %arg2, %arg3, %arg4) : (f32, f32, f32, f32) -> (f32, f32)
      tt.reduce.return %13#0, %13#1 : f32, f32
    }) : (tensor<16x16xf32, #blocked>, tensor<16x16xf32, #blocked>) -> (tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked}>>, tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked}>>)
    %6 = tt.splat %3 : f32 -> tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %7 = arith.addf %6, %4 : tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %8 = arith.addf %7, %5#0 : tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %9 = arith.addf %8, %5#1 : tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %10 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %11 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #blocked}>>
    %12 = tt.addptr %11, %10 : tensor<16x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #blocked}>>, tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    tt.store %12, %9 : tensor<16x!tt.ptr<f32>, #ttg.slice<{dim = 0, parent = #blocked}>>
    tt.return
  }
  tt.func private @triton.language.standard.sum__fp32S16_16SLB1_1_1_32_4_1_1_0_BL_c0_cFalse_cNone(%arg0: tensor<16x16xf32, #blocked>) -> tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked}>> attributes {noinline = false} {
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%arg1: f32, %arg2: f32):
      %2 = tt.call @triton.language.standard._sum_combine__fp32_fp32(%arg1, %arg2) : (f32, f32) -> f32
      tt.reduce.return %2 : f32
    }) : (tensor<16x16xf32, #blocked>) -> tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked}>>
    tt.return %0 : tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked}>>
  ^bb1:  // no predecessors
    %1 = ub.poison : tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked}>>
    tt.return %1 : tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked}>>
  }
  tt.func private @triton.language.standard._sum_combine__fp32_fp32(%arg0: f32, %arg1: f32) -> f32 attributes {noinline = false} {
    %0 = arith.addf %arg0, %arg1 : f32
    tt.return %0 : f32
  ^bb1:  // no predecessors
    %1 = ub.poison : f32
    tt.return %1 : f32
  }
  tt.func private @triton.language.standard.sum__fp32S16_16SLB1_1_1_32_4_1_1_0_BL_c1_cFalse_cNone(%arg0: tensor<16x16xf32, #blocked>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>> attributes {noinline = false} {
    %0 = "tt.reduce"(%arg0) <{axis = 1 : i32}> ({
    ^bb0(%arg1: f32, %arg2: f32):
      %2 = tt.call @triton.language.standard._sum_combine__fp32_fp32(%arg1, %arg2) : (f32, f32) -> f32
      tt.reduce.return %2 : f32
    }) : (tensor<16x16xf32, #blocked>) -> tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.return %0 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
  ^bb1:  // no predecessors
    %1 = ub.poison : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.return %1 : tensor<16xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
  }
  tt.func private @triton.language.standard.sum__fp32S16_16SLB1_1_1_32_4_1_1_0_BL_cNone_cFalse_cNone(%arg0: tensor<16x16xf32, #blocked>) -> f32 attributes {noinline = false} {
    %0 = tt.reshape %arg0 : tensor<16x16xf32, #blocked> -> tensor<256xf32, #linear>
    %1 = "tt.reduce"(%0) <{axis = 0 : i32}> ({
    ^bb0(%arg1: f32, %arg2: f32):
      %3 = tt.call @triton.language.standard._sum_combine__fp32_fp32(%arg1, %arg2) : (f32, f32) -> f32
      tt.reduce.return %3 : f32
    }) : (tensor<256xf32, #linear>) -> f32
    tt.return %1 : f32
  ^bb1:  // no predecessors
    %2 = ub.poison : f32
    tt.return %2 : f32
  }
  tt.func private @triton.language.standard.max__fp32S16SLSL0_B1_1_1_32_4_1_1_0_BSLL_c0_cFalse_cTrue_cFalse_cPROPAGATE_NAN.NONE(%arg0: tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked}>>) -> f32 attributes {noinline = false} {
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%arg1: f32, %arg2: f32):
      %2 = tt.call @triton.language.standard._elementwise_max_ignore_nan__fp32_fp32(%arg1, %arg2) : (f32, f32) -> f32
      tt.reduce.return %2 : f32
    }) : (tensor<16xf32, #ttg.slice<{dim = 0, parent = #blocked}>>) -> f32
    tt.return %0 : f32
  ^bb1:  // no predecessors
    %1 = ub.poison : f32
    tt.return %1 : f32
  }
  tt.func private @triton.language.standard._elementwise_max_ignore_nan__fp32_fp32(%arg0: f32, %arg1: f32) -> f32 attributes {noinline = false} {
    %0 = arith.maxnumf %arg0, %arg1 : f32
    tt.return %0 : f32
  ^bb1:  // no predecessors
    %1 = ub.poison : f32
    tt.return %1 : f32
  }
  tt.func private @test_frontend.pair_add__fp32_fp32_fp32_fp32(%arg0: f32, %arg1: f32, %arg2: f32, %arg3: f32) -> (f32, f32) attributes {noinline = false} {
    %0 = arith.addf %arg0, %arg2 : f32
    %1 = arith.addf %arg1, %arg3 : f32
    tt.return %0, %1 : f32, f32
  ^bb1:  // no predecessors
    %2 = ub.poison : f32
    %3 = ub.poison : f32
    tt.return %2, %3 : f32, f32
  }
}
""")


@filecheck_test
@gluon.jit
def test_elementwise_core():
    # CHECK: [[BLOCKED:#.*]] = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
    # CHECK: @test_elementwise_core
    layout: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [4], [0])
    x = ttgl.arange(0, 16, layout)
    y = ttgl.arange(16, 32, layout)

    # CHECK: arith.select {{.*}} : tensor<16xi1, [[BLOCKED]]>, tensor<16xi32, [[BLOCKED]]>
    a = ttgl.where(x > 8, x, y)
    # CHECK: arith.maxsi {{.*}} : tensor<16xi32, [[BLOCKED]]>
    b = ttgl.maximum(x, y)
    # CHECK: arith.minsi {{.*}} : tensor<16xi32, [[BLOCKED]]>
    c = ttgl.minimum(x, y)
    ttgl.static_assert(a.type == x.type)
    ttgl.static_assert(b.type == x.type)
    ttgl.static_assert(c.type == x.type)


@gluon.jit
def linear_layout_kernel():
    ll: ttgl.constexpr = ttgl.DistributedLinearLayout(reg_bases=[[1]], lane_bases=[[2], [4], [8], [16], [32]],
                                                      warp_bases=[[64], [128]], block_bases=[], shape=[256])
    ttgl.arange(0, 256, layout=ll)


@pytest.mark.parametrize("target", ALL_TARGETS)
def test_linear_layout(target):
    mod = run_parser(linear_layout_kernel, target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#linear = #ttg.linear<{register = [[1]], lane = [[2], [4], [8], [16], [32]], warp = [[64], [128]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @linear_layout_kernel() attributes {noinline = false} {
    %0 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #linear>
    tt.return
  }
}
""")


@gluon.jit
def generic_linear_layout_kernel():
    # Warp basis 17 = 16 ^ 1 requires a generic linear layout.
    ll: ttgl.constexpr = ttgl.DistributedLinearLayout(reg_bases=[], lane_bases=[[2], [1], [8], [32], [64]],
                                                      warp_bases=[[17], [4]], block_bases=[], shape=[128])
    ttgl.arange(0, 128, layout=ll)


@pytest.mark.parametrize("target", ALL_TARGETS)
def test_generic_linear_layout(target, capfd):
    if target.backend != "hip":
        with pytest.raises(RuntimeError, match="error encountered during parsing"):
            run_parser(generic_linear_layout_kernel, target=target)
        assert "should be permutation matrices with zero columns" in "".join(capfd.readouterr())
    else:
        mod = run_parser(generic_linear_layout_kernel, target=target)
        assert "#ttg.generic_linear" in mod.str_nodebug()


@filecheck_test
@gluon.jit
def test_dot_operand_layout():
    # CHECK: [[NVMMA:#.*]] = #ttg.nvidia_mma
    # CHECK: test_dot_operand_layout
    mma_layout: ttgl.constexpr = ttgl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1],
                                                             instr_shape=[16, 32, 16])
    layout: ttgl.constexpr = ttgl.DotOperandLayout(operand_index=0, parent=mma_layout, k_width=2)
    # CHECK: arith.constant {{.*}} tensor<256x128xf16, #ttg.dot_op<{opIdx = 0, parent = [[NVMMA]], kWidth = 2}>>
    x = ttgl.full([256, 128], 0.0, ttgl.float16, layout)
    y = x.sum(axis=1)
    ttgl.static_assert(y.type.layout.parent == layout)


@filecheck_test
@gluon.jit
def test_tensor_permute():
    # CHECK-DAG: [[BLOCKED:#.*]] = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
    # CHECK-DAG: [[BLOCKED1:#.*]] = #ttg.blocked<{sizePerThread = [2, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
    layout: ttgl.constexpr = ttgl.BlockedLayout([1, 2], [4, 8], [4, 1], [1, 0])
    a = ttgl.full([32, 16], 0, ttgl.int32, layout=layout)
    # CHECK: tt.trans{{.*}} : tensor<32x16xi32, [[BLOCKED]]> -> tensor<16x32xi32, [[BLOCKED1]]>
    res = ttgl.permute(a, [1, 0])
    permuted_layout: ttgl.constexpr = ttgl.BlockedLayout([2, 1], [8, 4], [1, 4], [0, 1])
    ttgl.static_assert(permuted_layout == res.type.layout)


@filecheck_test
@gluon.jit
def test_split_join():
    # CHECK: [[BLOCKED:#.*]] = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
    # CHECK: [[BLOCKED1:#.*]] = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
    layout: ttgl.constexpr = ttgl.BlockedLayout([2], [32], [4], [0])
    a = ttgl.full([128], 1, ttgl.int32, layout)
    b = ttgl.full([128], 2, ttgl.int32, layout)
    # CHECK: tt.join {{.*}} : tensor<128xi32, [[BLOCKED]]> -> tensor<128x2xi32, [[BLOCKED1]]>
    res = ttgl.join(a, b)
    expect_layout: ttgl.constexpr = ttgl.BlockedLayout([2, 2], [32, 1], [4, 1], [1, 0])
    ttgl.static_assert(res.type.layout == expect_layout)

    # CHECK: tt.split {{.*}} : tensor<128x2xi32, [[BLOCKED1]]> -> tensor<128xi32, #ttg.slice<{dim = 1, parent = [[BLOCKED1]]}>>
    c, d = ttgl.split(res)
    ttgl.static_assert(c.type.layout == ttgl.SliceLayout(1, expect_layout))
    ttgl.static_assert(d.type.layout == ttgl.SliceLayout(1, expect_layout))


@filecheck_test
@gluon.jit
def test_split_auto_layout():
    # CHECK-LABEL: test_split_auto_layout
    # CHECK: %[[X:.+]] = arith.constant dense<1> : tensor<128x2xi32, #gluon.auto_encoding>
    # CHECK: %[[LHS:.+]], %[[RHS:.+]] = tt.split %[[X]] : tensor<128x2xi32, #gluon.auto_encoding> -> tensor<128xi32, #gluon.auto_encoding>
    x = ttgl.full([128, 2], 1, ttgl.int32, layout=ttgl.AutoLayout())
    lhs, rhs = ttgl.split(x)
    ttgl.static_assert(lhs.type.layout == ttgl.AutoLayout())
    ttgl.static_assert(rhs.type.layout == ttgl.AutoLayout())


@filecheck_test
@gluon.jit
def test_reshape_linear_layout():
    # CHECK: [[BLOCKED:#.*]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
    # CHECK: [[LINEAR:#.*]] = #ttg.linear
    layout: ttgl.constexpr = ttgl.BlockedLayout([1, 1], [32, 1], [4, 1], [0, 1])
    x = ttgl.full([128, 1], 1, ttgl.int32, layout=layout)
    # CHECK: tt.reshape %{{.*}} : tensor<128x1xi32, [[BLOCKED]]> -> tensor<64x2xi32, [[LINEAR]]>
    x.reshape([64, 2])


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_reshape_linear_layout_round_trip(axis):

    @gluon.jit
    def kernel(axis: ttgl.constexpr):
        layout: ttgl.constexpr = ttgl.DistributedLinearLayout(
            reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]],
            lane_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]],
            warp_bases=[[32, 0], [64, 0]],
            block_bases=[],
            shape=[128, 64],
        )
        x = ttgl.full([128, 64], 1, ttgl.float32, layout)
        shape: ttgl.constexpr = x.shape[:axis] + [1] + x.shape[axis:]
        round_trip = x.reshape(shape).reshape(x.shape)
        ttgl.static_assert(round_trip.type.layout == layout)
        ttgl.maximum(ttgl.max(x, 1), ttgl.max(round_trip, 1))

    run_parser(kernel, args=(axis, ), target=AMPERE_TARGET)


@filecheck_test
@gluon.jit
def test_tensor_reshape():
    # CHECK: [[BLOCKED:#.*]] = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
    # CHECK: [[BLOCKED1:#.*]] = #ttg.blocked<{sizePerThread = [1, 1, 2], threadsPerWarp = [2, 4, 4], warpsPerCTA = [4, 1, 1], order = [2, 1, 0]}>
    layout: ttgl.constexpr = ttgl.BlockedLayout([2], [32], [4], [0])
    a = ttgl.full([256], 1, ttgl.int32, layout)
    # CHECK: tt.reshape {{.*}} : tensor<256xi32, [[BLOCKED]]> -> tensor<8x4x8xi32, [[BLOCKED1]]>
    v = a.reshape([8, 4, 8])
    expect_layout: ttgl.constexpr = ttgl.BlockedLayout([1, 1, 2], [2, 4, 4], [4, 1, 1], [2, 1, 0])
    ttgl.static_assert(v.type.layout == expect_layout)


@gluon.jit
def static_assert_kernel():
    ttgl.static_assert(False)


def test_static_assert():
    with pytest.raises(CompileTimeAssertionFailure):
        run_parser(static_assert_kernel)


@pytest.mark.parametrize("reg_layout, shared_layout, shape, bitwidth, ref_conflicts", [
    (ttgl.BlockedLayout([1], [32], [4], [0]), ttgl.SwizzledSharedLayout(1, 1, 1, order=[0]), [32], 32, 0),
    (ttgl.BlockedLayout([1], [32], [4], [0]), ttgl.SwizzledSharedLayout(1, 1, 1, order=[0]), [32], 16, 0),
    # MMAv3 accumulator tile lowered with the 128B swizzle (WGMMA default path).
    (ttgl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 32, 16]),
     ttgl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2), [128, 128], 16, 0),
    # Small-M tiles disable swizzling entirely.
    # MMAv2 rhs operand emitted with the 64B swizzle.
    (ttgl.DotOperandLayout(
        operand_index=1, parent=ttgl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[1, 4], instr_shape=[16, 8]),
        k_width=2), ttgl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=16, rank=2), [64, 32], 16, 0),
    # MMAv2 lhs operand uses the transposed 64B swizzle flavour.
    (ttgl.DotOperandLayout(
        operand_index=0, parent=ttgl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[1, 4], instr_shape=[16, 8]),
        k_width=2), ttgl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=16, rank=2,
                                           transposed=True), [32, 64], 16, 0),
    # int8 tensor-core tiles follow the 32B swizzle path.
    (ttgl.DotOperandLayout(
        operand_index=1, parent=ttgl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[1, 4], instr_shape=[16, 8]),
        k_width=1), ttgl.NVMMASharedLayout(swizzle_byte_width=32, element_bitwidth=8, rank=2), [8, 32], 8, 0),
    # Small-M tiles disable swizzling entirely.
    (ttgl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8]),
     ttgl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=16, rank=2, transposed=True), [64, 64], 16, 0),
    (ttgl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[2, 2], instr_shape=[16, 32, 16]),
     ttgl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=16, rank=2), [64, 32], 16, 0),
    (ttgl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8]),
     ttgl.NVMMASharedLayout(swizzle_byte_width=32, element_bitwidth=8, rank=2), [32, 32], 8, 0),
    (ttgl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[2, 4], instr_shape=[16, 8]),
     ttgl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=16, rank=2), [4, 64], 16, 3),
    (ttgl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 32, 16]),
     ttgl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=32, rank=2), [128, 64], 32, 1),
])
def test_bank_conflicts(reg_layout, shared_layout, shape, bitwidth, ref_conflicts):
    dtype = {8: ttgl.int8, 16: ttgl.float16, 32: ttgl.float32}[bitwidth]
    args = (ttgl.distributed_type(dtype, shape,
                                  reg_layout), ttgl.shared_memory_descriptor_type(dtype, shape, shared_layout,
                                                                                  shape), ref_conflicts)

    @gluon.jit
    def kernel(reg_type: ttgl.constexpr, shared_type: ttgl.constexpr, ref_conflicts: ttgl.constexpr):
        conflicts: ttgl.constexpr = ttgl.bank_conflicts(reg_type, shared_type)
        ttgl.static_assert(conflicts == ref_conflicts)

    run_parser(kernel, args=args, target=AMPERE_TARGET)


@pytest.mark.parametrize("reg_layout, shared_layout, shape, bitwidth, ref_conflicts", [
    # swizzled layouts:
    (ttgl.DotOperandLayout(0, ttgl.amd.AMDMFMALayout(4, [16, 16, 32], True, [2, 2]),
                           k_width=8), ttgl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]), [256, 64], 16, 3),
    (ttgl.DotOperandLayout(0, ttgl.amd.AMDMFMALayout(4, [16, 16, 32], True, [2, 2]),
                           k_width=8), ttgl.SwizzledSharedLayout(8, 1, 4, order=[1, 0]), [256, 64], 16, 1),
    (ttgl.DotOperandLayout(0, ttgl.amd.AMDMFMALayout(4, [16, 16, 32], True, [2, 2]),
                           k_width=8), ttgl.SwizzledSharedLayout(8, 1, 8, order=[1, 0]), [256, 64], 16, 0),
    (ttgl.DotOperandLayout(0, ttgl.amd.AMDMFMALayout(4, [16, 16, 32], True, [2, 2]),
                           k_width=4), ttgl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]), [256, 64], 16, 7),
    (ttgl.DotOperandLayout(0, ttgl.amd.AMDMFMALayout(4, [16, 16, 32], True, [2, 2]),
                           k_width=4), ttgl.SwizzledSharedLayout(4, 1, 8, order=[1, 0]), [256, 64], 16, 1),
    (ttgl.DotOperandLayout(0, ttgl.amd.AMDMFMALayout(4, [16, 16, 32], True, [2, 2]),
                           k_width=4), ttgl.SwizzledSharedLayout(4, 1, 16, order=[1, 0]), [256, 64], 16, 0),
    # padded layouts:
    (ttgl.DotOperandLayout(0, ttgl.amd.AMDMFMALayout(4, [16, 16, 32], True, [2, 2]), k_width=8),
     ttgl.PaddedSharedLayout.with_identity_for([[64, 8]], [256, 64], [1, 0]), [256, 64], 16, 1),
    (ttgl.DotOperandLayout(0, ttgl.amd.AMDMFMALayout(4, [16, 16, 32], True, [2, 2]), k_width=8),
     ttgl.PaddedSharedLayout.with_identity_for([[64, 16]], [256, 64], [1, 0]), [256, 64], 16, 0),
    (ttgl.DotOperandLayout(0, ttgl.amd.AMDMFMALayout(4, [16, 16, 32], True, [2, 2]), k_width=8),
     ttgl.PaddedSharedLayout.with_identity_for([[512, 16]], [256, 64], [1, 0]), [256, 64], 16, 1),
    (ttgl.DotOperandLayout(0, ttgl.amd.AMDMFMALayout(4, [16, 16, 32], True, [2, 2]), k_width=8),
     ttgl.PaddedSharedLayout.with_identity_for([[64, 8], [512, 16]], [256, 64], [1, 0]), [256, 64], 16, 2),
    (ttgl.DotOperandLayout(0, ttgl.amd.AMDMFMALayout(4, [16, 16, 32], True, [2, 2]), k_width=8),
     ttgl.PaddedSharedLayout([[512, 16]], [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [16, 0], [32, 0], [64, 0],
                                           [1, 0], [2, 0], [4, 0], [8, 0], [128, 0]], [], [256, 64]), [256, 64], 16, 0),
    (ttgl.DotOperandLayout(0, ttgl.amd.AMDMFMALayout(4, [16, 16, 32], True, [2, 2]), k_width=8),
     ttgl.PaddedSharedLayout(
         [[64, 8]], [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [2, 0], [1, 0], [8, 0], [4, 0], [16, 0], [32, 0],
                     [64, 0], [128, 0]], [], [256, 64]), [256, 64], 16, 1),
    (ttgl.DotOperandLayout(1, ttgl.amd.AMDMFMALayout(4, [16, 16, 32], True, [2, 2]), k_width=8),
     ttgl.PaddedSharedLayout.with_identity_for([[64, 16]], [64, 256], [0, 1]), [64, 256], 16, 0),
    (ttgl.DotOperandLayout(0, ttgl.amd.AMDMFMALayout(4, [32, 32, 16], True, [2, 2]), k_width=8),
     ttgl.PaddedSharedLayout.with_identity_for([[64, 16]], [256, 64], [1, 0]), [256, 64], 16, 1),
    (ttgl.DotOperandLayout(0, ttgl.amd.AMDMFMALayout(4, [16, 16, 32], True, [2, 2]), k_width=4),
     ttgl.PaddedSharedLayout.with_identity_for([[64, 4]], [256, 64], [1, 0]), [256, 64], 16, 1),
    (ttgl.DotOperandLayout(0, ttgl.amd.AMDMFMALayout(4, [16, 16, 32], True, [2, 2]), k_width=4),
     ttgl.PaddedSharedLayout.with_identity_for([[64, 8]], [256, 64], [1, 0]), [256, 64], 16, 0),
    # ds_read_b32 (32 effective banks on CDNA4)
    (ttgl.BlockedLayout([1, 1], [64, 1], [2, 2], [1, 0]), ttgl.SwizzledSharedLayout(1, 1, 1, [1, 0]), [128, 2], 32, 1),
    (ttgl.BlockedLayout([1, 1], [16, 4], [2, 2], [1, 0]), ttgl.SwizzledSharedLayout(1, 1, 8, [1, 0]), [128, 8], 32, 0),
    (ttgl.DistributedLinearLayout([[4, 0]], [[0, 1], [0, 2], [0, 4], [0, 8], [2, 0], [1, 0]], [[0, 0], [0, 0]], [],
                                  [8, 16]), ttgl.SwizzledSharedLayout(1, 1, 1, [1, 0]), [8, 16], 32, 1),
])
def test_bank_conflicts_amd(reg_layout, shared_layout, shape, bitwidth, ref_conflicts):
    dtype = {8: ttgl.int8, 16: ttgl.float16, 32: ttgl.float32}[bitwidth]
    args = (ttgl.distributed_type(dtype, shape,
                                  reg_layout), ttgl.shared_memory_descriptor_type(dtype, shape, shared_layout,
                                                                                  shape), ref_conflicts)

    @gluon.jit
    def kernel(reg_type: ttgl.constexpr, shared_type: ttgl.constexpr, ref_conflicts: ttgl.constexpr):
        conflicts: ttgl.constexpr = ttgl.bank_conflicts(reg_type, shared_type)
        ttgl.static_assert(conflicts == ref_conflicts)

    run_parser(kernel, args=args, target=HIP_TARGET_CDNA4)


@pytest.mark.parametrize(
    "layout, shape",
    [
        (ttgl.BlockedLayout([1], [4], [4], [0]), [16]),
        (ttgl.BlockedLayout([1], [4], [4], [0], [[1], [0]]), [32]),
        (ttgl.BlockedLayout([8, 1], [8, 4], [1, 4], [0, 1], [[0, 1]]), [64, 128]),
        (ttgl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2), [64, 64]),
        (TensorMemoryLayout((64, 64), col_stride=2), [64, 64]),
    ],
)
def test_to_linear_layout(layout, shape, capsys):

    @gluon.jit
    def kernel(layout: ttgl.constexpr, shape: ttgl.constexpr):
        computed: ttgl.constexpr = ttgl.to_linear_layout(layout, shape)
        ttgl.static_print(computed)

    run_parser(kernel, args=(layout, tuple(shape)), target=AMPERE_TARGET)
    out = capsys.readouterr().out
    if isinstance(layout, TensorMemoryLayout):
        assert "rows=" in out
        assert "cols=" in out
    else:
        assert "DistributedLinearLayout" in out or "SharedLinearLayout" in out


@pytest.mark.parametrize("size,message", [(3, "Shape element 0 must be a power of 2"),
                                          (2**21, "exceeds triton maximum tensor numel")])
def test_to_linear_layout_invalid_shape(size, message):

    @gluon.jit
    def kernel(SIZE: ttgl.constexpr):
        layout: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [4], [0])
        ttgl.to_linear_layout(layout, [SIZE])

    with pytest.raises(CompilationError, match=message):
        run_parser(kernel, args=(size, ), target=AMPERE_TARGET)


@pytest.mark.parametrize("partitioned", [False, True])
def test_to_linear_layout_padded(partitioned):
    layout = ttgl.PaddedSharedLayout.with_identity_for([[64, 16]], [256, 64], [1, 0])
    if partitioned:
        layout = PartitionedSharedLayout(2, 2, 0, layout)

    @gluon.jit
    def kernel(LAYOUT: ttgl.constexpr):
        ttgl.to_linear_layout(LAYOUT, [256, 64])

    with pytest.raises(CompilationError, match="padded shared layouts have no linear layout representation"):
        run_parser(kernel, args=(layout, ), target=HIP_TARGET_CDNA5)


def test_distributed_linear_layout_invalid_shape():
    with pytest.raises(ValueError, match="Shape element 0 must be a power of 2"):
        ttgl.DistributedLinearLayout([[1], [2]], [], [], [], [3])


@filecheck_test
@gluon.jit
def test_zeros():
    # CHECK: [[BLOCKED:#.*]] = #ttg.blocked<{sizePerThread = [2]
    # CHECK: [[BLOCKED2D:#.*]] = #ttg.blocked<{sizePerThread = [1, 2]
    layout: ttgl.constexpr = ttgl.BlockedLayout([2], [32], [4], [0])
    layout_2d: ttgl.constexpr = ttgl.BlockedLayout([1, 2], [4, 8], [4, 1], [1, 0])

    # CHECK: arith.constant dense<0.000000e+00> : tensor<32xf32, [[BLOCKED]]>
    a = ttgl.zeros([32], ttgl.float32, layout)

    # CHECK: arith.constant dense<7.000000e+00> : tensor<32xf32, [[BLOCKED]]>
    ttgl.full_like(a, 7)

    # CHECK: arith.constant dense<0.000000e+00> : tensor<32xf32, [[BLOCKED]]>
    ttgl.zeros_like(a)

    # CHECK: arith.constant dense<0.000000e+00> : tensor<64xf32, [[BLOCKED]]>
    ttgl.zeros_like(a, shape=[64])

    # CHECK: arith.constant dense<0> : tensor<16x16xi8, [[BLOCKED2D]]>
    ttgl.zeros_like(a, shape=[16, 16], dtype=ttgl.int8, layout=layout_2d)

    # CHECK: arith.constant dense<7> : tensor<8x8xi16, [[BLOCKED2D]]>
    ttgl.full_like(a, 7, shape=[8, 8], dtype=ttgl.int16, layout=layout_2d)

    # CHECK: arith.constant 0.000000e+00 : f32
    ttgl.zeros((), ttgl.float32, layout)


@filecheck_test
@gluon.jit
def test_barrier():
    # CHECK: ttg.barrier
    ttgl.barrier()


@filecheck_test
@gluon.jit
def test_fence_async_shared():
    # CHECK: ttng.fence_async_shared {bCluster = false}
    blackwell.fence_async_shared()

    # CHECK-NEXT: ttng.fence_async_shared {bCluster = true}
    blackwell.fence_async_shared(cluster=True)


@filecheck_test
@gluon.jit
def test_fence_sync_restrict_kinds():
    # CHECK: ttng.fence_sync_restrict release
    hopper.fence_sync_restrict("release")
    # CHECK-NEXT: ttng.fence_sync_restrict acquire
    hopper.fence_sync_restrict("acquire")
    # CHECK-NEXT: ttng.fence_sync_restrict async_release
    blackwell.fence_sync_restrict("async_release")
    # CHECK-NEXT: ttng.fence_sync_restrict async_acquire
    blackwell.fence_sync_restrict("async_acquire")
    # CHECK-NEXT: ttng.fence_sync_restrict async_release_read
    rubin.fence_sync_restrict("async_release_read")


def test_fence_sync_restrict_invalid_kind():

    @gluon.jit
    def kernel():
        hopper.fence_sync_restrict("async_acquire_read")

    with pytest.raises(CompilationError, match="invalid sync_restrict fence kind"):
        run_parser(kernel)


@filecheck_test
@gluon.jit
def test_barrier_cluster_single_cta():
    # CHECK: ttg.barrier
    ttgl.barrier(cluster=True)


@gluon.jit
def cluster_barrier_multi_cta_kernel():
    ttgl.barrier(cluster=True)


def test_cluster_barrier_multi_cta():
    mod = run_parser(cluster_barrier_multi_cta_kernel, *make_args(num_ctas=2), target=BLACKWELL_TARGET)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @cluster_barrier_multi_cta_kernel() attributes {noinline = false} {
    ttng.cluster_barrier
    tt.return
  }
}
""")


@gluon.jit
def cluster_barrier_relaxed_kernel():
    cluster.barrier(relaxed=True)


def test_cluster_barrier_relaxed():
    mod = run_parser(cluster_barrier_relaxed_kernel, *make_args(num_ctas=2), target=HOPPER_TARGET)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @cluster_barrier_relaxed_kernel() attributes {noinline = false} {
    ttng.cluster_barrier {relaxed = true}
    tt.return
  }
}
""")


@filecheck_test
@gluon.jit
def test_inline_asm_elementwise():
    layout: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [4], [0])
    x = ttgl.arange(0, 16, layout)
    # CHECK: elementwise_inline_asm {{.*}} : tensor<16xi32, [[BLOCKED:#.*]]> -> tensor<16xi32, [[BLOCKED]]>
    ttgl.inline_asm_elementwise("mov $0, $0;", "=r,r", [x], dtype=x.dtype, is_pure=True, pack=1)


@gluon.jit
def load_kernel(inp, xnumel):
    block_layout: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [4], [0])
    xindex = ttgl.arange(0, 128, block_layout)
    mask = xindex < xnumel
    ttgl.load(inp + xindex, mask=mask, other=0.0)


@pytest.mark.parametrize("target", ALL_TARGETS)
def test_load(target):
    mod = run_parser(load_kernel, *make_args(MockTensor(ttgl.float32), xnumel=100), target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @load_kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: i32) attributes {noinline = false} {
    %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked>
    %1 = tt.splat %arg1 : i32 -> tensor<128xi32, #blocked>
    %2 = arith.cmpi slt, %0, %1 : tensor<128xi32, #blocked>
    %3 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #blocked>
    %4 = tt.addptr %3, %0 : tensor<128x!tt.ptr<f32>, #blocked>, tensor<128xi32, #blocked>
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<128xf32, #blocked>
    %5 = tt.load %4, %2, %cst_0 : tensor<128x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
""")


@gluon.jit
def detailed_cache_policy_kernel(inp, out, l1_load_policy: ttgl.constexpr, modifier_load_policy: ttgl.constexpr,
                                 store_policy: ttgl.constexpr):
    layout: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [4], [0])
    offsets = ttgl.arange(0, 128, layout)
    # CHECK: %[[L1_VALUE:.*]] = tt.load {{.*}} {cachePolicy = #ttng.cache_policy<l1 = no_allocate, l2_primary = evict_last, l2_secondary = evict_first, l2_fraction = {{.*}} : f32, l2_prefetch_size = 128 : i32>}
    l1_value = ttgl.load(inp + offsets, cache_policy=l1_load_policy)
    # CHECK: %[[MODIFIER_VALUE:.*]] = tt.load {{.*}} {cachePolicy = #ttng.cache_policy<cache_modifier = cg, l2_primary = evict_last, l2_secondary = evict_first, l2_fraction = {{.*}} : f32, l2_prefetch_size = 128 : i32>}
    modifier_value = ttgl.load(inp + offsets, cache_policy=modifier_load_policy)
    # CHECK: tt.store {{.*}} {cachePolicy = #ttng.cache_policy<l1 = no_allocate, l2_primary = evict_last, l2_secondary = evict_first, l2_fraction = {{.*}} : f32>}
    ttgl.store(out + offsets, l1_value + modifier_value, cache_policy=store_policy)


@gluon.jit
def generic_cache_policy_kernel(inp, out, layout: ttgl.constexpr, load_policy: ttgl.constexpr,
                                store_policy: ttgl.constexpr):
    offsets = ttgl.arange(0, 256, layout)
    # CHECK: %[[VALUE:.*]] = tt.load {{.*}} {cachePolicy = #tt.cache_policy<cache_modifier = cg, eviction_policy = evict_last>}
    value = ttgl.load(inp + offsets, cache_policy=load_policy)
    # CHECK: tt.store {{.*}} {cachePolicy = #tt.cache_policy<cache_modifier = cs, eviction_policy = evict_first>}
    ttgl.store(out + offsets, value, cache_policy=store_policy)


@gluon.jit
def legacy_cache_policy_kernel(inp, out, layout: ttgl.constexpr):
    offsets = ttgl.arange(0, 256, layout)
    # CHECK: %[[VALUE:.*]] = tt.load {{.*}} {cachePolicy = #tt.cache_policy<cache_modifier = cg, eviction_policy = evict_last>}
    value = ttgl.load(inp + offsets, cache_modifier=".cg", eviction_policy="evict_last")
    # CHECK: tt.store {{.*}} {cachePolicy = #tt.cache_policy<cache_modifier = cs, eviction_policy = evict_first>}
    ttgl.store(out + offsets, value, cache_modifier=".cs", eviction_policy="evict_first")


@pytest.mark.parametrize("target", [HOPPER_TARGET, HIP_TARGET_CDNA4])
def test_generic_cache_policy_frontend(target):
    layout = ttgl.BlockedLayout([1], [target.warp_size], [4], [0])
    load_policy = ttgl.CachePolicy(".cg", "evict_last")
    store_policy = ttgl.CachePolicy(".cs", "evict_first")
    run_filecheck_test(
        generic_cache_policy_kernel,
        *make_args(MockTensor(ttgl.float32), MockTensor(ttgl.float32), layout, load_policy, store_policy),
        target=target,
    )


@pytest.mark.parametrize("target", [HOPPER_TARGET, HIP_TARGET_CDNA4])
def test_legacy_cache_policy_normalization(target):
    layout = ttgl.BlockedLayout([1], [target.warp_size], [4], [0])
    run_filecheck_test(
        legacy_cache_policy_kernel,
        *make_args(MockTensor(ttgl.float32), MockTensor(ttgl.float32), layout),
        target=target,
    )


def test_generic_cache_policy_validation():
    assert ttgl.CachePolicy().cache_modifier == "none"
    assert ttgl.CachePolicy(".cg").cache_modifier == "cg"
    with pytest.raises(ValueError, match="Unsupported cache modifier"):
        ttgl.CachePolicy(".invalid")
    with pytest.raises(ValueError, match="Unsupported eviction policy"):
        ttgl.CachePolicy(eviction_policy="evict_unchanged")


def test_detailed_cache_policy_frontend():
    l2_policy = ttgl.nvidia.ampere.FractionalEvictionPolicy("evict_last", 0.33, "evict_first")
    l1_load_policy = ttgl.nvidia.ampere.CachePolicy(
        l1="no_allocate",
        l2=l2_policy,
        l2_prefetch_size=128,
    )
    modifier_load_policy = ttgl.nvidia.ampere.CachePolicy(
        cache_modifier=".cg",
        l2=l2_policy,
        l2_prefetch_size=128,
    )
    store_policy = ttgl.nvidia.ampere.CachePolicy(l1="no_allocate", l2=l2_policy)
    run_filecheck_test(
        detailed_cache_policy_kernel,
        *make_args(
            MockTensor(ttgl.float32),
            MockTensor(ttgl.float32),
            l1_load_policy,
            modifier_load_policy,
            store_policy,
        ),
    )


def test_detailed_cache_policy_rejects_cache_modifier_with_l1():
    invalid_policy = ttgl.nvidia.ampere.CachePolicy(cache_modifier=".cg", l1="no_allocate")
    valid_policy = ttgl.nvidia.ampere.CachePolicy(l1="no_allocate")
    with pytest.raises(
            CompilationError,
            match="cache modifier cannot be combined with an L1 eviction priority",
    ):
        run_parser(
            detailed_cache_policy_kernel,
            *make_args(
                MockTensor(ttgl.float32),
                MockTensor(ttgl.float32),
                invalid_policy,
                valid_policy,
                valid_policy,
            ),
        )


def test_detailed_cache_policy_validation():
    assert not hasattr(ttgl.nvidia, "CachePolicy")
    assert not hasattr(ttgl.nvidia, "FractionalEvictionPolicy")
    assert ttgl.nvidia.hopper.CachePolicy is ttgl.nvidia.ampere.CachePolicy
    assert ttgl.nvidia.blackwell.CachePolicy is ttgl.nvidia.ampere.CachePolicy
    assert ttgl.nvidia.rubin.CachePolicy is ttgl.nvidia.ampere.CachePolicy
    assert ttgl.nvidia.hopper.FractionalEvictionPolicy is ttgl.nvidia.ampere.FractionalEvictionPolicy
    assert ttgl.nvidia.blackwell.FractionalEvictionPolicy is ttgl.nvidia.ampere.FractionalEvictionPolicy
    assert ttgl.nvidia.rubin.FractionalEvictionPolicy is ttgl.nvidia.ampere.FractionalEvictionPolicy
    assert ttgl.nvidia.ampere.CachePolicy(cache_modifier=".cg").cache_modifier == "cg"
    assert ttgl.nvidia.ampere.CachePolicy(l2_prefetch_size=64).l2_prefetch_size == 64
    with pytest.raises(ValueError, match="Unsupported cache modifier"):
        ttgl.nvidia.ampere.CachePolicy(cache_modifier=".invalid")
    with pytest.raises(ValueError, match="Unsupported L1"):
        ttgl.nvidia.ampere.CachePolicy(l1="evict_immediately")
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        ttgl.nvidia.ampere.FractionalEvictionPolicy("evict_first", 0.0)
    with pytest.raises(ValueError, match="Unsupported L2 secondary"):
        ttgl.nvidia.ampere.FractionalEvictionPolicy("evict_first", 0.5, "evict_last")
    with pytest.raises(ValueError, match="L2 prefetch size"):
        ttgl.nvidia.ampere.CachePolicy(l2_prefetch_size=32)
    with pytest.raises(ValueError, match="L2 prefetch size"):
        ttgl.nvidia.ampere.CachePolicy(l2_prefetch_size=64.0)


@gluon.jit
def cache_policy_with_cache_modifier_kernel(inp, policy: ttgl.constexpr):
    layout: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [4], [0])
    offsets = ttgl.arange(0, 128, layout)
    ttgl.load(inp + offsets, cache_modifier=".cg", cache_policy=policy)


@gluon.jit
def cache_policy_with_eviction_policy_kernel(inp, policy: ttgl.constexpr):
    layout: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [4], [0])
    offsets = ttgl.arange(0, 128, layout)
    ttgl.load(inp + offsets, eviction_policy="evict_first", cache_policy=policy)


@gluon.jit
def store_cache_policy_with_cache_modifier_kernel(out, policy: ttgl.constexpr):
    layout: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [4], [0])
    offsets = ttgl.arange(0, 128, layout)
    ttgl.store(out + offsets, 0.0, cache_modifier=".cs", cache_policy=policy)


@gluon.jit
def async_cache_policy_with_eviction_policy_kernel(inp, policy: ttgl.constexpr):
    smem = ttgl.allocate_shared_memory(inp.dtype.element_ty, [128], ttgl.SwizzledSharedLayout(1, 1, 1, order=[0]))
    layout: ttgl.constexpr = ttgl.BlockedLayout([2], [32], [4], [0])
    offsets = ttgl.arange(0, 128, layout)
    async_copy.async_load(smem, inp + offsets, eviction_policy="evict_first", cache_policy=policy)


@pytest.mark.parametrize(
    "kernel, message",
    [
        (cache_policy_with_cache_modifier_kernel, "cache_policy and cache_modifier are mutually exclusive"),
        (cache_policy_with_eviction_policy_kernel, "cache_policy and eviction_policy are mutually exclusive"),
        (store_cache_policy_with_cache_modifier_kernel, "cache_policy and cache_modifier are mutually exclusive"),
        (async_cache_policy_with_eviction_policy_kernel, "cache_policy and eviction_policy are mutually exclusive"),
    ],
)
def test_detailed_cache_policy_rejects_legacy_policy_arguments(kernel, message):
    policy = ttgl.nvidia.ampere.CachePolicy(l1="evict_first")
    with pytest.raises(CompilationError, match=message):
        run_parser(kernel, *make_args(MockTensor(ttgl.float32), policy))


@gluon.jit
def async_copy_kernel(inp, xnumel, XBLOCK: ttgl.constexpr):
    smem = ttgl.allocate_shared_memory(inp.dtype.element_ty, [XBLOCK], ttgl.SwizzledSharedLayout(1, 1, 1, order=[0]))
    block_layout: ttgl.constexpr = ttgl.BlockedLayout([2], [32], [4], [0])
    xindex = ttgl.arange(0, XBLOCK, block_layout)
    mask = ttgl.max_constancy(xindex < xnumel, 2)

    async_copy.async_load(smem, inp + xindex)
    async_copy.async_load(smem, inp + xindex, mask, cache_modifier=".ca", eviction_policy="evict_last", volatile=True)

    mbar = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
    async_copy.mbarrier_arrive(mbar)
    async_copy.mbarrier_arrive(mbar, increment_count=False)
    async_copy.commit_group()
    async_copy.wait_group(0)


@gluon.jit
def detailed_cache_policy_async_copy_kernel(inp, policy: ttgl.constexpr):
    smem = ttgl.allocate_shared_memory(inp.dtype.element_ty, [128], ttgl.SwizzledSharedLayout(1, 1, 1, order=[0]))
    layout: ttgl.constexpr = ttgl.BlockedLayout([2], [32], [4], [0])
    offsets = ttgl.arange(0, 128, layout)
    # CHECK: ttg.async_copy_global_to_local {{.*}} {cachePolicy = #ttng.cache_policy<l2_primary = evict_last, {{.*}}l2_prefetch_size = 256 : i32>}
    async_copy.async_load(smem, inp + offsets, cache_policy=policy)


def test_detailed_cache_policy_async_copy_frontend():
    policy = ttgl.nvidia.ampere.CachePolicy(
        l2=ttgl.nvidia.ampere.FractionalEvictionPolicy("evict_last", 0.82),
        l2_prefetch_size=256,
    )
    run_filecheck_test(
        detailed_cache_policy_async_copy_kernel,
        *make_args(MockTensor(ttgl.float16), policy),
    )


@pytest.mark.parametrize("target", [AMPERE_TARGET, HOPPER_TARGET, BLACKWELL_TARGET])
def test_async_copy(target):
    mod = run_parser(
        async_copy_kernel,
        *make_args(MockTensor(ttgl.float16), xnumel=100, XBLOCK=128),
        target=target,
    )
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @async_copy_kernel(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: i32) attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<128xf16, #shared, #smem, mutable>
    %1 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked>
    %2 = tt.splat %arg1 : i32 -> tensor<128xi32, #blocked>
    %3 = arith.cmpi slt, %1, %2 {tt.constancy = dense<2> : tensor<1xi32>} : tensor<128xi32, #blocked>
    %4 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<128x!tt.ptr<f16>, #blocked>
    %5 = tt.addptr %4, %1 : tensor<128x!tt.ptr<f16>, #blocked>, tensor<128xi32, #blocked>
    %6 = ttg.async_copy_global_to_local %5, %0 : tensor<128x!tt.ptr<f16>, #blocked> -> <128xf16, #shared, #smem, mutable>
    %7 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<128x!tt.ptr<f16>, #blocked>
    %8 = tt.addptr %7, %1 : tensor<128x!tt.ptr<f16>, #blocked>, tensor<128xi32, #blocked>
    %9 = ttg.async_copy_global_to_local %8, %0 mask %3 {cachePolicy = #tt.cache_policy<cache_modifier = ca, eviction_policy = evict_last>, isVolatile = true} : tensor<128x!tt.ptr<f16>, #blocked> -> <128xf16, #shared, #smem, mutable>
    %10 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.async_copy_mbarrier_arrive %10 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.async_copy_mbarrier_arrive %10 {noIncrement} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %11 = ttg.async_commit_group
    %12 = ttg.async_wait {num = 0 : i32}
    tt.return
  }
}
""")


@pytest.mark.parametrize("target", ALL_TARGETS)
def test_split_join_subtile(target):

    @gluon.jit
    def kernel():
        layout: ttgl.constexpr = ttgl.BlockedLayout([1, 128], [32, 1], [4, 1], [0, 1])
        x = ttgl.full([128, 128], 1, ttgl.int32, layout=layout)

        a, b = x.reshape([128, 2, 64]).permute([0, 2, 1]).split()
        y = ttgl.join(a, b).permute([0, 2, 1]).reshape([128, 128])
        _ = x + y

    mod = run_parser(kernel, target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 2, 64], threadsPerWarp = [32, 1, 1], warpsPerCTA = [4, 1, 1], order = [0, 2, 1]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 64, 2], threadsPerWarp = [32, 1, 1], warpsPerCTA = [4, 1, 1], order = [0, 1, 2]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @kernel() attributes {noinline = false} {
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant dense<1> : tensor<128x128xi32, #blocked>
    %0 = tt.reshape %cst : tensor<128x128xi32, #blocked> -> tensor<128x2x64xi32, #blocked1>
    %1 = tt.trans %0 {order = array<i32: 0, 2, 1>} : tensor<128x2x64xi32, #blocked1> -> tensor<128x64x2xi32, #blocked2>
    %outLHS, %outRHS = tt.split %1 : tensor<128x64x2xi32, #blocked2> -> tensor<128x64xi32, #ttg.slice<{dim = 2, parent = #blocked2}>>
    %2 = tt.join %outLHS, %outRHS : tensor<128x64xi32, #ttg.slice<{dim = 2, parent = #blocked2}>> -> tensor<128x64x2xi32, #blocked2>
    %3 = tt.trans %2 {order = array<i32: 0, 2, 1>} : tensor<128x64x2xi32, #blocked2> -> tensor<128x2x64xi32, #blocked1>
    %4 = tt.reshape %3 : tensor<128x2x64xi32, #blocked1> -> tensor<128x128xi32, #blocked>
    %5 = arith.addi %cst, %4 : tensor<128x128xi32, #blocked>
    tt.return
  }
}
""")


@filecheck_test
@gluon.jit
def test_auto_layout():
    # CHECK-DAG: [[BLOCKED:#.*]] = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
    # CHECK: [[X_1D:%.*]] = arith.constant dense<7> : tensor<16xi32, #gluon.auto_encoding>
    # CHECK: [[Y_1D:%.*]] = arith.constant dense<2> : tensor<8xi32, #gluon.auto_encoding>
    x = ttgl.full([16], 7, ttgl.int32, layout=ttgl.AutoLayout())[:, None]
    y = ttgl.full([8], 2, ttgl.int32, layout=ttgl.AutoLayout())[None, :]
    # CHECK: arith.addi {{.*}} : tensor<16x8xi32, #gluon.auto_encoding>
    z = x + y
    # CHECK: (tensor<16x8xi32, #gluon.auto_encoding>) -> tensor<16xi32, #gluon.auto_encoding
    ttgl.sum(z, axis=1)

    # CHECK: [[I:%.*]] = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #gluon.auto_encoding>
    i = ttgl.arange(0, 32)

    # CHECK: gluon.set_auto_layout [[I]] : tensor<32xi32, #gluon.auto_encoding> -> tensor<32xi32, [[BLOCKED]]
    ttgl.set_auto_layout(i, ttgl.BlockedLayout([1], [32], [4], [0]))


@filecheck_test
@gluon.jit
def test_auto_layout_broadcast():
    # CHECK: [[BLOCKED:#.*]] = #ttg.blocked
    # CHECK: [[X:%.*]] = arith.constant dense<1> : tensor<16x1xi32, #gluon.auto_encoding>
    # CHECK: [[Y:%.*]] = arith.constant dense<2> : tensor<1x16xi32, [[BLOCKED]]>
    x = ttgl.full([16, 1], 1, ttgl.int32, layout=ttgl.AutoLayout())
    y = ttgl.full([1, 16], 2, ttgl.int32, layout=ttgl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0]))

    # CHECK: [[XCVT:%.*]] = gluon.set_auto_layout [[X]] : tensor<16x1xi32, #gluon.auto_encoding> -> tensor<16x1xi32, [[BLOCKED]]>
    # CHECK: [[XBCAST:%.*]] = tt.broadcast [[XCVT]]
    # CHECK: [[YBCAST:%.*]] = tt.broadcast [[Y]]
    # CHECK: arith.addi [[XBCAST]], [[YBCAST]] : tensor<16x16xi32, [[BLOCKED]]>
    _ = x + y

    # CHECK: [[XCVT2:%.*]] = gluon.set_auto_layout [[X]] : tensor<16x1xi32, #gluon.auto_encoding> -> tensor<16x1xi32, [[BLOCKED]]>
    # CHECK: [[YBCAST2:%.*]] = tt.broadcast [[Y]]
    # CHECK: [[XBCAST2:%.*]] = tt.broadcast [[XCVT2]]
    # CHECK: arith.muli [[YBCAST2]], [[XBCAST2]] : tensor<16x16xi32, [[BLOCKED]]>
    _ = y * x


@filecheck_test
@gluon.jit
def test_atomic_rmw():
    x0 = ttgl.full([1], 1, ttgl.int64, layout=ttgl.AutoLayout())
    ptr0 = x0.cast(ttgl.pointer_type(ttgl.int32), bitcast=True).item()
    # CHECK: [[c1:%.*]] = arith.constant 1 : i32
    # CHECK: {{.*}} = tt.atomic_rmw exch, acq_rel, gpu, %{{.*}}, [[c1]], %true : (!tt.ptr<i32>, i32, i1) -> i32
    ttgl.atomic_xchg(ptr0, 1)

    BLOCK: ttgl.constexpr = 128
    x = ttgl.full([BLOCK], 0, ttgl.int64, layout=ttgl.AutoLayout())
    ptr = x.cast(ttgl.pointer_type(ttgl.int32), bitcast=True)
    val = ttgl.full([BLOCK], 1, ttgl.int32, layout=ttgl.AutoLayout())
    mask = ttgl.full([BLOCK], True, ttgl.int1, layout=ttgl.AutoLayout())
    scalar_mask = True
    offset = ttgl.arange(0, BLOCK, layout=ttgl.AutoLayout())
    # CHECK: [[val:%.*]] = arith.constant dense<1> : tensor<128xi32, #gluon.auto_encoding>
    # CHECK: {{.*}} = tt.atomic_rmw min, acq_rel, gpu, %{{.*}}, [[val]], %{{.*}} : (tensor<128x!tt.ptr<i32>, #gluon.auto_encoding>, tensor<128xi32, #gluon.auto_encoding>, tensor<128xi1, #gluon.auto_encoding>) -> tensor<128xi32, #gluon.auto_encoding>
    # CHECK: {{.*}} = tt.atomic_rmw max, acq_rel, gpu, %{{.*}}, [[val]], %{{.*}} : (tensor<128x!tt.ptr<i32>, #gluon.auto_encoding>, tensor<128xi32, #gluon.auto_encoding>, tensor<128xi1, #gluon.auto_encoding>) -> tensor<128xi32, #gluon.auto_encoding>
    # CHECK: {{.*}} = tt.atomic_rmw add, acq_rel, gpu, %{{.*}}, [[val]], %{{.*}} : (tensor<128x!tt.ptr<i32>, #gluon.auto_encoding>, tensor<128xi32, #gluon.auto_encoding>, tensor<128xi1, #gluon.auto_encoding>) -> tensor<128xi32, #gluon.auto_encoding>
    # CHECK: {{.*}} = tt.atomic_rmw and, acq_rel, gpu, %{{.*}}, [[val]], %{{.*}} : (tensor<128x!tt.ptr<i32>, #gluon.auto_encoding>, tensor<128xi32, #gluon.auto_encoding>, tensor<128xi1, #gluon.auto_encoding>) -> tensor<128xi32, #gluon.auto_encoding>
    # CHECK: {{.*}} = tt.atomic_rmw or, acq_rel, gpu, %{{.*}}, [[val]], %{{.*}} : (tensor<128x!tt.ptr<i32>, #gluon.auto_encoding>, tensor<128xi32, #gluon.auto_encoding>, tensor<128xi1, #gluon.auto_encoding>) -> tensor<128xi32, #gluon.auto_encoding>
    # CHECK: {{.*}} = tt.atomic_rmw xor, acq_rel, gpu, %{{.*}}, [[val]], %{{.*}} : (tensor<128x!tt.ptr<i32>, #gluon.auto_encoding>, tensor<128xi32, #gluon.auto_encoding>, tensor<128xi1, #gluon.auto_encoding>) -> tensor<128xi32, #gluon.auto_encoding>
    # CHECK: {{.*}} = tt.atomic_rmw max, acq_rel, gpu, %{{.*}}, [[val]], %{{.*}} : (tensor<128x!tt.ptr<i32>, #gluon.auto_encoding>, tensor<128xi32, #gluon.auto_encoding>, tensor<128xi1, #gluon.auto_encoding>) -> tensor<128xi32, #gluon.auto_encoding>
    # CHECK: {{.*}} = tt.atomic_rmw add, relaxed, gpu, %{{.*}}, [[val]], %{{.*}} : (tensor<128x!tt.ptr<i32>, #gluon.auto_encoding>, tensor<128xi32, #gluon.auto_encoding>, tensor<128xi1, #gluon.auto_encoding>) -> tensor<128xi32, #gluon.auto_encoding>
    # CHECK: {{.*}} = tt.atomic_rmw add, acquire, cta, %{{.*}}, [[val]], %{{.*}} : (tensor<128x!tt.ptr<i32>, #gluon.auto_encoding>, tensor<128xi32, #gluon.auto_encoding>, tensor<128xi1, #gluon.auto_encoding>) -> tensor<128xi32, #gluon.auto_encoding>
    ttgl.atomic_min(offset + ptr, val)
    ttgl.atomic_max(offset + ptr, val)
    ttgl.atomic_add(offset + ptr, val)
    ttgl.atomic_and(offset + ptr, val)
    ttgl.atomic_or(offset + ptr, val)
    ttgl.atomic_xor(offset + ptr, val)
    ttgl.atomic_max(offset + ptr, val, mask=mask)
    ttgl.atomic_add(offset + ptr, val, mask=mask, sem="relaxed")
    ttgl.atomic_add(offset + ptr, val, mask=scalar_mask, sem="acquire", scope="cta")


@filecheck_test
@gluon.jit
def test_atomic_rmw_scalar_masks():
    # CHECK-LABEL: test_atomic_rmw_scalar_masks
    BLOCK: ttgl.constexpr = 128
    x = ttgl.full([BLOCK], 0, ttgl.int64)
    ptr = x.cast(ttgl.pointer_type(ttgl.int32), bitcast=True)
    offs = ttgl.arange(0, BLOCK)
    ptrs = ptr + offs
    val = ttgl.full([BLOCK], 1, ttgl.int32)
    mask = offs >= 0
    scalar_mask = True
    constexpr_value: ttgl.constexpr = 1
    constexpr_mask: ttgl.constexpr = True

    # CHECK: {{.*}} = tt.atomic_rmw add, acq_rel, gpu
    ttgl.atomic_add(ptrs, val, mask=mask)
    # CHECK: {{.*}} = tt.atomic_rmw add, acq_rel, gpu
    ttgl.atomic_add(ptrs, 1, mask=True)
    # CHECK: {{.*}} = tt.atomic_rmw add, acq_rel, gpu
    ttgl.atomic_add(ptrs, constexpr_value, mask=constexpr_mask)
    # CHECK: {{.*}} = tt.atomic_rmw add, acq_rel, gpu
    ttgl.atomic_add(ptrs, val, mask=scalar_mask)

    # CHECK: {{.*}} = tt.atomic_rmw exch, acq_rel, gpu
    ttgl.atomic_xchg(ptrs, 1, mask=True)
    # CHECK: {{.*}} = tt.atomic_rmw max, acq_rel, gpu
    ttgl.atomic_max(ptrs, 1, mask=True)
    # CHECK: {{.*}} = tt.atomic_rmw min, acq_rel, gpu
    ttgl.atomic_min(ptrs, 1, mask=True)
    # CHECK: {{.*}} = tt.atomic_rmw and, acq_rel, gpu
    ttgl.atomic_and(ptrs, 1, mask=True)
    # CHECK: {{.*}} = tt.atomic_rmw or, acq_rel, gpu
    ttgl.atomic_or(ptrs, 1, mask=True)
    # CHECK: {{.*}} = tt.atomic_rmw xor, acq_rel, gpu
    ttgl.atomic_xor(ptrs, 1, mask=True)


@filecheck_test
@gluon.jit
def test_atomic_cas():
    # CHECK: {{.*}} = arith.constant dense<1> : tensor<1xi64, #gluon.auto_encoding>
    x0 = ttgl.full([1], 1, ttgl.int64, layout=ttgl.AutoLayout())
    ptr0 = x0.cast(ttgl.pointer_type(ttgl.int32), bitcast=True).item()
    # CHECK: [[c0:%.*]] = arith.constant 0 : i32
    # CHECK: [[c1:%.*]] = arith.constant 1 : i32
    # CHECK: {{.*}} = tt.atomic_cas acq_rel, gpu, %{{.*}}, [[c0]], [[c1]] : (!tt.ptr<i32>, i32, i32) -> i32
    ttgl.atomic_cas(ptr0, 0, 1)

    BLOCK: ttgl.constexpr = 128
    x = ttgl.full([BLOCK], 0, ttgl.int64, layout=ttgl.AutoLayout())
    ptr = x.cast(ttgl.pointer_type(ttgl.int32), bitcast=True)
    # CHECK: {{.*}} = arith.constant dense<0> : tensor<128xi64, #gluon.auto_encoding>
    offset = ttgl.arange(0, BLOCK, layout=ttgl.AutoLayout())
    old = ttgl.full([BLOCK], 0, ttgl.int32, layout=ttgl.AutoLayout())
    new = ttgl.full([BLOCK], 1, ttgl.int32, layout=ttgl.AutoLayout())
    # CHECK: [[old:%.*]] = arith.constant dense<0> : tensor<128xi32, #gluon.auto_encoding>
    # CHECK: [[new:%.*]] = arith.constant dense<1> : tensor<128xi32, #gluon.auto_encoding>
    # CHECK: {{.*}} = tt.atomic_cas relaxed, gpu, %{{.*}}, [[old]], [[new]] : (tensor<128x!tt.ptr<i32>, #gluon.auto_encoding>, tensor<128xi32, #gluon.auto_encoding>, tensor<128xi32, #gluon.auto_encoding>) -> tensor<128xi32, #gluon.auto_encoding>
    # CHECK: {{.*}} = tt.atomic_cas acq_rel, gpu, %{{.*}}, [[old]], [[new]] : (tensor<128x!tt.ptr<i32>, #gluon.auto_encoding>, tensor<128xi32, #gluon.auto_encoding>, tensor<128xi32, #gluon.auto_encoding>) -> tensor<128xi32, #gluon.auto_encoding>
    ttgl.atomic_cas(offset + ptr, old, new, sem="relaxed")
    ttgl.atomic_cas(offset + ptr, old, new)


@pytest.mark.parametrize("op", ["CAS", "RMW"])
def test_amd_multicta_scalar_atomic_unsupported(op):

    @gluon.jit
    def kernel(ptr, op: ttgl.constexpr):
        if op == "CAS":
            ttgl.atomic_cas(ptr, 0, 1)
        else:
            ttgl.atomic_add(ptr, 1)

    ptr = MockTensor(ttgl.int32)
    args = make_args(ptr, op, num_ctas=2)
    with pytest.raises(CompilationError) as exc:
        run_parser(kernel, *args, target=HIP_TARGET_CDNA5)
    assert f"scalar atomic {op} is not supported in multi-CTA kernels on AMD" in str(exc.value.__cause__)

    run_parser(kernel, *args, target=HOPPER_TARGET)
    run_parser(kernel, *make_args(ptr, op), target=HIP_TARGET_CDNA5)


@gluon.jit
def amd_mfma_layout_kernel():
    ttgl.full([128, 32], 0, ttgl.float32, layout=amd_layouts.AMDMFMALayout(version=3, instr_shape=[32, 32, 8],
                                                                           transposed=True, warps_per_cta=[4, 1]))

    ttgl.full([128, 32], 0, ttgl.float32, layout=amd_layouts.AMDMFMALayout(version=3, instr_shape=[32, 32,
                                                                                                   8], transposed=True,
                                                                           warps_per_cta=[4, 1], tiles_per_warp=[2, 2]))

    ttgl.full([128, 32], 0, ttgl.float32, layout=amd_layouts.AMDMFMALayout(version=3, instr_shape=[32, 32,
                                                                                                   8], transposed=True,
                                                                           warps_per_cta=[4, 1], tiles_per_warp=[1, 1]))

    ttgl.full([128, 32], 0, ttgl.float64,
              layout=amd_layouts.AMDMFMALayout(version=3, instr_shape=[16, 16, 16], transposed=True,  #
                                               warps_per_cta=[4, 1], element_bitwidth=64, tiles_per_warp=[1, 1]))

    ttgl.full([128, 32], 0, ttgl.int32,
              layout=amd_layouts.AMDMFMALayout(version=3, instr_shape=[16, 16, 16], transposed=True,  #
                                               warps_per_cta=[4, 1], element_bitwidth=32, tiles_per_warp=[1, 1]))


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA3, HIP_TARGET_CDNA4])
def test_amd_mfma_layout(target):

    module = run_parser(amd_mfma_layout_kernel, target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [32, 32, 8], isTransposed = true}>
#mma1 = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [32, 32, 8], isTransposed = true, tilesPerWarp = [2, 2]}>
#mma2 = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], isTransposed = true, elementBitWidth = 64}>
#mma3 = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @amd_mfma_layout_kernel() attributes {noinline = false} {
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<128x32xf32, #mma>
    %cst_1 = arith.constant 0.000000e+00 : f32
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<128x32xf32, #mma1>
    %cst_3 = arith.constant 0.000000e+00 : f32
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<128x32xf32, #mma>
    %cst_5 = arith.constant 0.000000e+00 : f64
    %cst_6 = arith.constant dense<0.000000e+00> : tensor<128x32xf64, #mma2>
    %c0_i32 = arith.constant 0 : i32
    %cst_7 = arith.constant dense<0> : tensor<128x32xi32, #mma3>
    tt.return
  }
}
""")


@gluon.jit
def add_int(a, b):
    return a + b


@gluon.jit
def infer_layout_for_amd_mfma_kernel():
    layout: ttgl.constexpr = amd_layouts.AMDMFMALayout(version=3, instr_shape=[32, 32, 8], transposed=True,
                                                       warps_per_cta=[4, 1])
    a = ttgl.full([128, 32], 1, ttgl.int32, layout)
    b = ttgl.reduce(a, 1, add_int)
    ttgl.static_assert(b.type.layout == ttgl.SliceLayout(1, layout))


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA3, HIP_TARGET_CDNA4])
def test_infer_layout_for_amd_mfma(target):
    module = run_parser(infer_layout_for_amd_mfma_kernel, target=target)

    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [32, 32, 8], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @infer_layout_for_amd_mfma_kernel() attributes {noinline = false} {
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant dense<1> : tensor<128x32xi32, #mma>
    %0 = "tt.reduce"(%cst) <{axis = 1 : i32}> ({
    ^bb0(%arg0: i32, %arg1: i32):
      %1 = tt.call @test_frontend.add_int__i32_i32(%arg0, %arg1) : (i32, i32) -> i32
      tt.reduce.return %1 : i32
    }) : (tensor<128x32xi32, #mma>) -> tensor<128xi32, #ttg.slice<{dim = 1, parent = #mma}>>
    tt.return
  }
  tt.func private @test_frontend.add_int__i32_i32(%arg0: i32, %arg1: i32) -> i32 attributes {noinline = false} {
    %0 = arith.addi %arg0, %arg1 : i32
    tt.return %0 : i32
  ^bb1:  // no predecessors
    %1 = ub.poison : i32
    tt.return %1 : i32
  }
}
""")


@gluon.jit
def amd_wmma_layout_kernel():
    ttgl.full([64, 64], 0, ttgl.float16, layout=amd_layouts.AMDWMMALayout(version=2, warp_bases=[[0, 1], [0, 2]],
                                                                          transposed=True))
    ttgl.full([64, 64], 0, ttgl.float16, layout=amd_layouts.AMDWMMALayout(version=2, transposed=True,
                                                                          warp_bases=[[0, 1], [1, 0]]))
    ttgl.full([64, 64], 0, ttgl.float16, layout=amd_layouts.AMDWMMALayout(version=2, transposed=False,
                                                                          warp_bases=[[0, 1], [0, 2]]))
    ttgl.full([64, 64], 0, ttgl.float16, layout=amd_layouts.AMDWMMALayout(version=2, transposed=False,
                                                                          warp_bases=[[0, 1], [1, 0]]))


@pytest.mark.parametrize("target", [HIP_TARGET_RDNA4])
def test_amd_wmma_layout(target):
    module = run_parser(amd_wmma_layout_kernel, target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#mma = #ttg.amd_wmma<{version = 2, isTranspose = true, ctaLayout = {warp = [[0, 1], [0, 2]]}}>
#mma1 = #ttg.amd_wmma<{version = 2, isTranspose = true, ctaLayout = {warp = [[0, 1], [1, 0]]}}>
#mma2 = #ttg.amd_wmma<{version = 2, isTranspose = false, ctaLayout = {warp = [[0, 1], [0, 2]]}}>
#mma3 = #ttg.amd_wmma<{version = 2, isTranspose = false, ctaLayout = {warp = [[0, 1], [1, 0]]}}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @amd_wmma_layout_kernel() attributes {noinline = false} {
    %cst = arith.constant 0.000000e+00 : f16
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #mma>
    %cst_1 = arith.constant 0.000000e+00 : f16
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #mma1>
    %cst_3 = arith.constant 0.000000e+00 : f16
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #mma2>
    %cst_5 = arith.constant 0.000000e+00 : f16
    %cst_6 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #mma3>
    tt.return
  }
}
""")


def test_amd_wmma_k_warp_bases_layout():
    plain = ttgl.amd.AMDWMMALayout(3, True, [[1, 0], [2, 0]], [], [16, 16, 64])
    k_swap = ttgl.amd.AMDWMMALayout(3, True, [[1, 0], [2, 0]], [], [16, 16, 64], k_warp_bases=[4, 0])
    # All-zero k_warp_bases is the plain layout.
    zero = ttgl.amd.AMDWMMALayout(3, True, [[1, 0], [2, 0]], [], [16, 16, 64], k_warp_bases=[0, 0])
    assert zero == plain and hash(zero) == hash(plain) and zero.mangle() == plain.mangle()
    assert k_swap != plain and k_swap.mangle() != plain.mangle()
    with pytest.raises(AssertionError, match="one entry per warp basis"):
        ttgl.amd.AMDWMMALayout(3, True, [[1, 0], [2, 0]], [], [16, 16, 64], k_warp_bases=[4])
    for ver in (1, 2):
        with pytest.raises(AssertionError, match="only supported for WMMA v3"):
            ttgl.amd.AMDWMMALayout(ver, True, [[1, 0], [2, 0]], [], [16, 16, 16], k_warp_bases=[1, 0])


def test_amd_wmma_k_warp_bases_exceeds_k():

    @gluon.jit
    def kernel():
        k_swap: ttgl.constexpr = ttgl.amd.AMDWMMALayout(3, True, [[1, 0], [2, 0]], [], [16, 16, 32],
                                                        k_warp_bases=[4, 0])
        _ = ttgl.to_linear_layout(ttgl.DotOperandLayout(0, k_swap, 8), [64, 64])

    with pytest.raises(CompilationError) as e:
        run_parser(kernel, *make_args(num_warps=4), target=HIP_TARGET_CDNA5)
    err = str(e.value.__cause__ or e.value)
    assert "kWarp entry 4 with instrShape K = 32 produces XOR delta 128 which must be less than tensor K = 64" in err


@pytest.mark.parametrize("kw_on_operands,kw_on_acc", [(True, False), (False, True)])
def test_amd_wmma_scaled_rejects_k_warp_bases(kw_on_operands, kw_on_acc):

    @gluon.jit
    def kernel(KW_ON_OPERANDS: ttgl.constexpr, KW_ON_ACC: ttgl.constexpr):
        acc_layout: ttgl.constexpr = ttgl.amd.AMDWMMALayout(3, True, [[1, 0], [2, 0]], [], [16, 16, 128],
                                                            k_warp_bases=[1, 0] if KW_ON_ACC else None)
        op_parent: ttgl.constexpr = ttgl.amd.AMDWMMALayout(3, True, [[1, 0], [2, 0]], [], [16, 16, 64],
                                                           k_warp_bases=[1, 0] if KW_ON_OPERANDS else None)
        a_layout: ttgl.constexpr = ttgl.DotOperandLayout(0, op_parent, 16)
        b_layout: ttgl.constexpr = ttgl.DotOperandLayout(1, op_parent, 16)
        a = ttgl.full([64, 128], 0x11, ttgl.uint8, a_layout)
        b = ttgl.full([128, 32], 0x22, ttgl.uint8, b_layout)
        acc = ttgl.full([64, 32], 0, ttgl.float32, acc_layout)
        ttgl.amd.cdna5.wmma_scaled(a, 0x02, 'e2m1', b, 0x01, 'e2m1', acc)

    with pytest.raises(CompilationError) as e:
        run_parser(kernel, *make_args(kw_on_operands, kw_on_acc, num_warps=4), target=HIP_TARGET_CDNA5)
    err = str(e.value.__cause__ or e.value)
    assert "wmma_scaled does not support k_warp_bases" in err


@gluon.jit
def amd_wmma_k_warp_bases_kernel(PLAIN: ttgl.constexpr, K_SWAP: ttgl.constexpr):
    # k_warp_bases only reorders K across warps in the operands; the result layout is unchanged.
    ttgl.static_assert(ttgl.to_linear_layout(K_SWAP, [128, 64]) == ttgl.to_linear_layout(PLAIN, [128, 64]))
    # Operands: warp bit 0 also XORs K by 4 instruction K steps (4 * 32 = 128).
    a_plain: ttgl.constexpr = ttgl.to_linear_layout(ttgl.DotOperandLayout(0, PLAIN, 8), [128, 512])
    a_swap: ttgl.constexpr = ttgl.to_linear_layout(ttgl.DotOperandLayout(0, K_SWAP, 8), [128, 512])
    ttgl.static_assert(a_plain.warp_bases == [[16, 0], [32, 0]])
    ttgl.static_assert(a_swap.warp_bases == [[16, 128], [32, 0]])
    ttgl.static_assert(a_swap.reg_bases == a_plain.reg_bases and a_swap.lane_bases == a_plain.lane_bases)
    b_plain: ttgl.constexpr = ttgl.to_linear_layout(ttgl.DotOperandLayout(1, PLAIN, 8), [512, 64])
    b_swap: ttgl.constexpr = ttgl.to_linear_layout(ttgl.DotOperandLayout(1, K_SWAP, 8), [512, 64])
    ttgl.static_assert(b_plain.warp_bases == [[0, 0], [0, 0]])
    ttgl.static_assert(b_swap.warp_bases == [[128, 0], [0, 0]])
    ttgl.static_assert(b_swap.reg_bases == b_plain.reg_bases and b_swap.lane_bases == b_plain.lane_bases)
    a = ttgl.full([128, 512], 1.0, ttgl.float16, ttgl.DotOperandLayout(0, K_SWAP, 8))
    b = ttgl.full([512, 64], 1.0, ttgl.float16, ttgl.DotOperandLayout(1, K_SWAP, 8))
    acc = ttgl.zeros([128, 64], ttgl.float32, K_SWAP)
    ttgl.amd.cdna5.wmma(a, b, acc)


def test_amd_wmma_k_warp_bases_ir():
    plain = ttgl.amd.AMDWMMALayout(3, True, [[1, 0], [2, 0]], [], [16, 16, 32])
    k_swap = ttgl.amd.AMDWMMALayout(3, True, [[1, 0], [2, 0]], [], [16, 16, 32], k_warp_bases=[4, 0])
    module = run_parser(amd_wmma_k_warp_bases_kernel, *make_args(plain, k_swap, num_warps=4), target=HIP_TARGET_CDNA5)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[1, 0], [2, 0]]}, instrShape = [16, 16, 32], kWarp = [4, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @amd_wmma_k_warp_bases_kernel() attributes {noinline = false} {
    %cst = arith.constant 1.000000e+00 : f16
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<128x512xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>>
    %cst_1 = arith.constant 1.000000e+00 : f16
    %cst_2 = arith.constant dense<1.000000e+00> : tensor<512x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>>
    %0 = tt.call @"triton.experimental.gluon.language._standard.zeros__Tc128_c64T_cfp32_cWMMA_3_True_1~0_2~0__16_16_32__2_KW4_0_WMMA"() : () -> tensor<128x64xf32, #mma>
    %cst_3 = arith.constant 0.000000e+00 : f32
    %1 = tt.dot %cst_0, %cst_2, %0 : tensor<128x512xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>> * tensor<512x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>> -> tensor<128x64xf32, #mma>
    tt.return
  }
  tt.func private @"triton.experimental.gluon.language._standard.zeros__Tc128_c64T_cfp32_cWMMA_3_True_1~0_2~0__16_16_32__2_KW4_0_WMMA"() -> tensor<128x64xf32, #mma> attributes {noinline = false} {
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<128x64xf32, #mma>
    tt.return %cst_0 : tensor<128x64xf32, #mma>
  ^bb1:  // no predecessors
    %0 = ub.poison : tensor<128x64xf32, #mma>
    tt.return %0 : tensor<128x64xf32, #mma>
  }
}
""")


@gluon.jit
def infer_layout_for_amd_wmma_kernel():
    layout: ttgl.constexpr = amd_layouts.AMDWMMALayout(version=2, transposed=True, warp_bases=[[1, 0], [2, 0]])
    a = ttgl.full([128, 32], 1, ttgl.float16, layout)
    b = ttgl.reduce(a, 1, add_int)
    ttgl.static_assert(b.type.layout == ttgl.SliceLayout(1, layout))


@pytest.mark.parametrize("target", [HIP_TARGET_RDNA4])
def test_infer_layout_for_amd_wmma(target):
    module = run_parser(infer_layout_for_amd_wmma_kernel, target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#mma = #ttg.amd_wmma<{version = 2, isTranspose = true, ctaLayout = {warp = [[1, 0], [2, 0]]}}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @infer_layout_for_amd_wmma_kernel() attributes {noinline = false} {
    %cst = arith.constant 1.000000e+00 : f16
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<128x32xf16, #mma>
    %0 = "tt.reduce"(%cst_0) <{axis = 1 : i32}> ({
    ^bb0(%arg0: f16, %arg1: f16):
      %1 = tt.call @test_frontend.add_int__fp16_fp16(%arg0, %arg1) : (f16, f16) -> f16
      tt.reduce.return %1 : f16
    }) : (tensor<128x32xf16, #mma>) -> tensor<128xf16, #ttg.slice<{dim = 1, parent = #mma}>>
    tt.return
  }
  tt.func private @test_frontend.add_int__fp16_fp16(%arg0: f16, %arg1: f16) -> f16 attributes {noinline = false} {
    %0 = arith.addf %arg0, %arg1 : f16
    tt.return %0 : f16
  ^bb1:  // no predecessors
    %1 = ub.poison : f16
    tt.return %1 : f16
  }
}
""")


@pytest.mark.parametrize("num_warps", [4, 8])
@pytest.mark.parametrize("block_m,block_n", [(64, 64), (64, 128), (128, 128)])
@pytest.mark.parametrize("subtiles_m,subtiles_n", [(1, 1), (1, 2), (2, 1), (2, 2)])
@pytest.mark.parametrize("a_transposed", [False, True])
@pytest.mark.parametrize("b_transposed", [False, True])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("instr_shape", [(16, 16, 32), (32, 16, 128)])
def test_make_partitioned_dot_layouts(num_warps, block_m, block_n, subtiles_m, subtiles_n, a_transposed, b_transposed,
                                      transposed, instr_shape):
    INSTR_M, INSTR_N, INSTR_K = instr_shape
    block_k = INSTR_K // 2 if INSTR_M == 32 else INSTR_K
    if transposed:
        LOGICAL_INSTR_M, LOGICAL_INSTR_N = INSTR_N, INSTR_M
    else:
        LOGICAL_INSTR_M, LOGICAL_INSTR_N = INSTR_M, INSTR_N

    # The WMMA layout is sized for the sliced compute extent (block / subtiles),
    # while the shared layouts still partition the full block.
    slice_m = block_m // subtiles_m
    slice_n = block_n // subtiles_n
    # A slice must cover at least NUM_PARTITIONS (=2) * tiles_per_partition
    # instruction tiles (2 in M, 1 in N); skip configs that violate this.
    if slice_m < 4 * LOGICAL_INSTR_M or slice_n < 2 * LOGICAL_INSTR_N:
        pytest.skip(f"slice ({slice_m}, {slice_n}) below the minimum partition extent")

    a_shape = [block_k, block_m] if a_transposed else [block_m, block_k]
    b_shape = [block_n, block_k] if b_transposed else [block_k, block_n]
    pa = ttgl.PaddedSharedLayout.with_identity_for([[a_shape[1], 8]], a_shape, [1, 0])
    pb = ttgl.PaddedSharedLayout.with_identity_for([[b_shape[1], 8]], b_shape, [1, 0])
    sla, slb, wmma = make_partitioned_dot_layouts(block_m, block_n, pa, pb, num_warps=num_warps,
                                                  instr_shape=[INSTR_M, INSTR_N, INSTR_K], a_transposed=a_transposed,
                                                  b_transposed=b_transposed, slice_m=slice_m, slice_n=slice_n,
                                                  transposed=transposed)

    a_partition_dim = 1 if a_transposed else 0
    b_partition_dim = 0 if b_transposed else 1
    a_pieces = 2 * subtiles_m
    b_pieces = 2 * subtiles_n
    a_inner = [block_k, block_m // a_pieces] if a_transposed else [block_m // a_pieces, block_k]
    b_inner = [block_n // b_pieces, block_k] if b_transposed else [block_k, block_n // b_pieces]
    for layout, partition_dim, num_groups, inner_shape in [(sla, a_partition_dim, subtiles_m, a_inner),
                                                           (slb, b_partition_dim, subtiles_n, b_inner)]:
        assert isinstance(layout, PartitionedSharedLayout)
        assert layout.num_partitions == 2
        assert layout.num_groups == num_groups
        assert layout.partition_dim == partition_dim
        assert layout.partition_layout.shape == inner_shape

    STM, STN = slice_m // LOGICAL_INSTR_M, slice_n // LOGICAL_INSTR_N
    piece_m, piece_n = STM // 4, STN // 2
    expected_warp_bases = [[STM // 2, piece_n], [piece_m, 0]]
    m_group = [piece_m * 2]
    if num_warps == 8:
        expected_warp_bases.append([m_group.pop(), 0])
    expected_reg_bases = [[0, 1 << i] for i in range(piece_n.bit_length() - 1)]
    expected_reg_bases += [[1 << i, 0] for i in range(piece_m.bit_length() - 1)]
    expected_reg_bases += [[w, 0] for w in m_group]
    assert isinstance(wmma, amd_layouts.AMDWMMALayout)
    assert wmma.transposed == transposed
    assert wmma.warp_bases == expected_warp_bases
    assert wmma.reg_bases == expected_reg_bases
    assert wmma.instr_shape == [INSTR_M, INSTR_N, INSTR_K]

    # Linear-layout bases combine with xor. Verify that every logical
    # instruction tile is covered exactly once. In particular, transposed
    # asymmetric WMMA must use the logical N x M rather than physical M x N
    # instruction extent.
    cta_bases = wmma.reg_bases + wmma.warp_bases
    covered_tiles = set()
    for mask in range(1 << len(cta_bases)):
        coord = [0, 0]
        for i, basis in enumerate(cta_bases):
            if mask & (1 << i):
                coord[0] ^= basis[0]
                coord[1] ^= basis[1]
        covered_tiles.add(tuple(coord))
    assert covered_tiles == {(m, n) for m in range(STM) for n in range(STN)}


@gluon.jit
def amd_async_copy_global_to_shared(ptr):
    blocked: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [32, 1], [4, 1], [1, 0])
    shared: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])

    smem = ttgl.allocate_shared_memory(ptr.dtype.element_ty, [128, 16], shared)
    y_offset = ttgl.arange(0, 128, layout=ttgl.SliceLayout(1, blocked))
    x_offset = ttgl.arange(0, 16, layout=ttgl.SliceLayout(0, blocked))
    offsets = y_offset[:, None] * 16 + x_offset[None, :]

    # test default parameters
    cdna5_async_copy.global_to_shared(smem, ptr + offsets)

    # test mask
    mask = (y_offset < 64)[:, None]
    cdna5_async_copy.global_to_shared(smem, ptr + offsets, mask)

    # Test other with scalar
    cdna5_async_copy.global_to_shared(smem, ptr + offsets, mask, other=0.0)

    # Test other with tensor
    other = ttgl.full([128, 16], 0.0, ptr.dtype.element_ty, layout=blocked)
    cdna5_async_copy.global_to_shared(smem, ptr + offsets, mask, other)

    cdna5_async_copy.commit_group()


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA5])
def test_amd_async_copy_global_to_shared(target):
    ptr = MockTensor(ttgl.float16)
    mod = run_parser(amd_async_copy_global_to_shared, *make_args(ptr), target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @amd_async_copy_global_to_shared(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<128x16xf16, #shared, #smem, mutable>
    %1 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %3 = tt.expand_dims %1 {axis = 1 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<128x1xi32, #blocked>
    %c16_i32 = arith.constant 16 : i32
    %cst = arith.constant dense<16> : tensor<128x1xi32, #blocked>
    %4 = arith.muli %3, %cst : tensor<128x1xi32, #blocked>
    %5 = tt.expand_dims %2 {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %6 = tt.broadcast %4 : tensor<128x1xi32, #blocked> -> tensor<128x16xi32, #blocked>
    %7 = tt.broadcast %5 : tensor<1x16xi32, #blocked> -> tensor<128x16xi32, #blocked>
    %8 = arith.addi %6, %7 : tensor<128x16xi32, #blocked>
    %9 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<128x16x!tt.ptr<f16>, #blocked>
    %10 = tt.addptr %9, %8 : tensor<128x16x!tt.ptr<f16>, #blocked>, tensor<128x16xi32, #blocked>
    %11 = ttg.async_copy_global_to_local %10, %0 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %c64_i32 = arith.constant 64 : i32
    %cst_0 = arith.constant dense<64> : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %12 = arith.cmpi slt, %1, %cst_0 : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %13 = tt.expand_dims %12 {axis = 1 : i32} : tensor<128xi1, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<128x1xi1, #blocked>
    %14 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<128x16x!tt.ptr<f16>, #blocked>
    %15 = tt.addptr %14, %8 : tensor<128x16x!tt.ptr<f16>, #blocked>, tensor<128x16xi32, #blocked>
    %16 = tt.broadcast %13 : tensor<128x1xi1, #blocked> -> tensor<128x16xi1, #blocked>
    %17 = ttg.async_copy_global_to_local %15, %0 mask %16 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %18 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<128x16x!tt.ptr<f16>, #blocked>
    %19 = tt.addptr %18, %8 : tensor<128x16x!tt.ptr<f16>, #blocked>, tensor<128x16xi32, #blocked>
    %20 = tt.broadcast %13 : tensor<128x1xi1, #blocked> -> tensor<128x16xi1, #blocked>
    %cst_1 = arith.constant 0.000000e+00 : f32
    %21 = arith.truncf %cst_1 : f32 to f16
    %22 = tt.splat %21 : f16 -> tensor<128x16xf16, #blocked>
    %23 = ttg.async_copy_global_to_local %19, %0 mask %20 other %22 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %cst_2 = arith.constant 0.000000e+00 : f16
    %cst_3 = arith.constant dense<0.000000e+00> : tensor<128x16xf16, #blocked>
    %24 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<128x16x!tt.ptr<f16>, #blocked>
    %25 = tt.addptr %24, %8 : tensor<128x16x!tt.ptr<f16>, #blocked>, tensor<128x16xi32, #blocked>
    %26 = tt.broadcast %13 : tensor<128x1xi1, #blocked> -> tensor<128x16xi1, #blocked>
    %27 = ttg.async_copy_global_to_local %25, %0 mask %26 other %cst_3 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %28 = ttg.async_commit_group
    tt.return
  }
}
""")


@gluon.jit
def amd_async_copy_shared_to_global(ptr):
    blocked: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [32, 1], [4, 1], [1, 0])
    shared: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])

    smem = ttgl.allocate_shared_memory(ptr.dtype.element_ty, [128, 16], shared)
    y_offset = ttgl.arange(0, 128, layout=ttgl.SliceLayout(1, blocked))
    x_offset = ttgl.arange(0, 16, layout=ttgl.SliceLayout(0, blocked))
    offsets = y_offset[:, None] * 16 + x_offset[None, :]

    # test default parameters
    cdna5_async_copy.shared_to_global(ptr + offsets, smem)

    # test mask
    mask = (y_offset < 64)[:, None]
    # CHECK: amdg.async_copy_local_to_global {{.*}} mask {{.*}} cachePolicy = #tt.cache_policy<cache_modifier = cg, eviction_policy = evict_normal>
    cdna5_async_copy.shared_to_global(ptr + offsets, smem, mask, cache_modifier=".cg")

    cdna5_async_copy.commit_group()


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA5])
def test_amd_async_copy_shared_to_global(target):
    ptr = MockTensor(ttgl.float16)
    run_filecheck_test(amd_async_copy_shared_to_global, *make_args(ptr), target=target)
    mod = run_parser(amd_async_copy_shared_to_global, *make_args(ptr), target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @amd_async_copy_shared_to_global(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<128x16xf16, #shared, #smem, mutable>
    %1 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %3 = tt.expand_dims %1 {axis = 1 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<128x1xi32, #blocked>
    %c16_i32 = arith.constant 16 : i32
    %cst = arith.constant dense<16> : tensor<128x1xi32, #blocked>
    %4 = arith.muli %3, %cst : tensor<128x1xi32, #blocked>
    %5 = tt.expand_dims %2 {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %6 = tt.broadcast %4 : tensor<128x1xi32, #blocked> -> tensor<128x16xi32, #blocked>
    %7 = tt.broadcast %5 : tensor<1x16xi32, #blocked> -> tensor<128x16xi32, #blocked>
    %8 = arith.addi %6, %7 : tensor<128x16xi32, #blocked>
    %9 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<128x16x!tt.ptr<f16>, #blocked>
    %10 = tt.addptr %9, %8 : tensor<128x16x!tt.ptr<f16>, #blocked>, tensor<128x16xi32, #blocked>
    %11 = amdg.async_copy_local_to_global %0, %10 : !ttg.memdesc<128x16xf16, #shared, #smem, mutable> -> tensor<128x16x!tt.ptr<f16>, #blocked>
    %c64_i32 = arith.constant 64 : i32
    %cst_0 = arith.constant dense<64> : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %12 = arith.cmpi slt, %1, %cst_0 : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %13 = tt.expand_dims %12 {axis = 1 : i32} : tensor<128xi1, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<128x1xi1, #blocked>
    %14 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<128x16x!tt.ptr<f16>, #blocked>
    %15 = tt.addptr %14, %8 : tensor<128x16x!tt.ptr<f16>, #blocked>, tensor<128x16xi32, #blocked>
    %16 = tt.broadcast %13 : tensor<128x1xi1, #blocked> -> tensor<128x16xi1, #blocked>
    %17 = amdg.async_copy_local_to_global %0, %15 mask %16 cachePolicy = #tt.cache_policy<cache_modifier = cg, eviction_policy = evict_normal> : !ttg.memdesc<128x16xf16, #shared, #smem, mutable> -> tensor<128x16x!tt.ptr<f16>, #blocked>
    %18 = ttg.async_commit_group
    tt.return
  }
}
""")


@gluon.jit
def amd_commit_group():
    cdna4_async_copy.commit_group()


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA4])
def test_amd_commit_group(target):
    mod = run_parser(amd_wait_group, target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @amd_wait_group() attributes {noinline = false} {
    %0 = ttg.async_wait {num = 0 : i32}
    tt.return
  }
}
""")


@gluon.jit
def amd_wait_group():
    cdna4_async_copy.wait_group(0)


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA4])
def test_amd_async_wait(target):
    mod = run_parser(amd_wait_group, target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @amd_wait_group() attributes {noinline = false} {
    %0 = ttg.async_wait {num = 0 : i32}
    tt.return
  }
}
""")


@gluon.jit
def amd_global_load_to_shared(ptr):
    blocked: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [32, 2], [4, 1], [1, 0])
    shared: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])

    smem = ttgl.allocate_shared_memory(ptr.dtype.element_ty, [128, 16], shared)
    y_offset = ttgl.arange(0, 128, layout=ttgl.SliceLayout(1, blocked))
    x_offset = ttgl.arange(0, 16, layout=ttgl.SliceLayout(0, blocked))
    offsets = y_offset[:, None] * 16 + x_offset[None, :]

    cdna4_async_copy.global_load_to_shared(smem, ptr + offsets)

    # test mask and other
    mask = (y_offset < 64)[:, None]

    other = ttgl.full([128, 16], 0.0, ptr.dtype.element_ty, layout=blocked)
    cdna4_async_copy.global_load_to_shared(smem, ptr + offsets, mask, other=other)

    other = ttgl.full([128, 1], 0.0, ptr.dtype.element_ty, layout=blocked)
    cdna4_async_copy.global_load_to_shared(smem, ptr + offsets, mask, other=other)

    cdna4_async_copy.global_load_to_shared(smem, ptr + offsets, mask, other=0.0)


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA4])
def test_amd_global_load_to_shared(target):
    ptr = MockTensor(ttgl.float16)
    mod = run_parser(amd_global_load_to_shared, *make_args(ptr), target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @amd_global_load_to_shared(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<128x16xf16, #shared, #smem, mutable>
    %1 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %3 = tt.expand_dims %1 {axis = 1 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<128x1xi32, #blocked>
    %c16_i32 = arith.constant 16 : i32
    %cst = arith.constant dense<16> : tensor<128x1xi32, #blocked>
    %4 = arith.muli %3, %cst : tensor<128x1xi32, #blocked>
    %5 = tt.expand_dims %2 {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %6 = tt.broadcast %4 : tensor<128x1xi32, #blocked> -> tensor<128x16xi32, #blocked>
    %7 = tt.broadcast %5 : tensor<1x16xi32, #blocked> -> tensor<128x16xi32, #blocked>
    %8 = arith.addi %6, %7 : tensor<128x16xi32, #blocked>
    %9 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<128x16x!tt.ptr<f16>, #blocked>
    %10 = tt.addptr %9, %8 : tensor<128x16x!tt.ptr<f16>, #blocked>, tensor<128x16xi32, #blocked>
    %11 = ttg.async_copy_global_to_local %10, %0 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %c64_i32 = arith.constant 64 : i32
    %cst_0 = arith.constant dense<64> : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %12 = arith.cmpi slt, %1, %cst_0 : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %13 = tt.expand_dims %12 {axis = 1 : i32} : tensor<128xi1, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<128x1xi1, #blocked>
    %cst_1 = arith.constant 0.000000e+00 : f16
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<128x16xf16, #blocked>
    %14 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<128x16x!tt.ptr<f16>, #blocked>
    %15 = tt.addptr %14, %8 : tensor<128x16x!tt.ptr<f16>, #blocked>, tensor<128x16xi32, #blocked>
    %16 = tt.broadcast %13 : tensor<128x1xi1, #blocked> -> tensor<128x16xi1, #blocked>
    %17 = ttg.async_copy_global_to_local %15, %0 mask %16 other %cst_2 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %cst_3 = arith.constant 0.000000e+00 : f16
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<128x1xf16, #blocked>
    %18 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<128x16x!tt.ptr<f16>, #blocked>
    %19 = tt.addptr %18, %8 : tensor<128x16x!tt.ptr<f16>, #blocked>, tensor<128x16xi32, #blocked>
    %20 = tt.broadcast %13 : tensor<128x1xi1, #blocked> -> tensor<128x16xi1, #blocked>
    %21 = tt.broadcast %cst_4 : tensor<128x1xf16, #blocked> -> tensor<128x16xf16, #blocked>
    %22 = ttg.async_copy_global_to_local %19, %0 mask %20 other %21 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %23 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<128x16x!tt.ptr<f16>, #blocked>
    %24 = tt.addptr %23, %8 : tensor<128x16x!tt.ptr<f16>, #blocked>, tensor<128x16xi32, #blocked>
    %25 = tt.broadcast %13 : tensor<128x1xi1, #blocked> -> tensor<128x16xi1, #blocked>
    %cst_5 = arith.constant 0.000000e+00 : f32
    %26 = arith.truncf %cst_5 : f32 to f16
    %27 = tt.splat %26 : f16 -> tensor<128x16xf16, #blocked>
    %28 = ttg.async_copy_global_to_local %24, %0 mask %25 other %27 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    tt.return
  }
}
""")


@gluon.jit
def buffer_load_to_shared_kernel(ptr):
    blocked: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [32, 2], [4, 1], [1, 0])
    shared: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])

    smem = ttgl.allocate_shared_memory(ptr.dtype.element_ty, [128, 16], shared)
    y_offset = ttgl.arange(0, 128, layout=ttgl.SliceLayout(1, blocked))
    x_offset = ttgl.arange(0, 16, layout=ttgl.SliceLayout(0, blocked))
    offsets = y_offset[:, None] * 16 + x_offset[None, :]

    cdna4_async_copy.buffer_load_to_shared(smem, ptr, offsets)

    # test cache modifiers
    cdna4_async_copy.buffer_load_to_shared(smem, ptr, offsets, cache_modifier=".ca")
    cdna4_async_copy.buffer_load_to_shared(smem, ptr, offsets, cache_modifier=".cg")
    cdna4_async_copy.buffer_load_to_shared(smem, ptr, offsets, cache_modifier=".cv")

    # test mask and other
    mask = (y_offset < 64)[:, None]

    other = ttgl.full([128, 16], 0.0, ptr.dtype.element_ty, layout=blocked)
    cdna4_async_copy.buffer_load_to_shared(smem, ptr, offsets, mask, other=other)

    other = ttgl.full([128, 1], 0.0, ptr.dtype.element_ty, layout=blocked)
    cdna4_async_copy.buffer_load_to_shared(smem, ptr, offsets, mask, other=other)

    cdna4_async_copy.buffer_load_to_shared(smem, ptr, offsets, mask, other=0.0)


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA4])
def test_buffer_load_to_shared(target):
    ptr = MockTensor(ttgl.float16)
    mod = run_parser(buffer_load_to_shared_kernel, *make_args(ptr), target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @buffer_load_to_shared_kernel(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<128x16xf16, #shared, #smem, mutable>
    %1 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %3 = tt.expand_dims %1 {axis = 1 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<128x1xi32, #blocked>
    %c16_i32 = arith.constant 16 : i32
    %cst = arith.constant dense<16> : tensor<128x1xi32, #blocked>
    %4 = arith.muli %3, %cst : tensor<128x1xi32, #blocked>
    %5 = tt.expand_dims %2 {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
    %6 = tt.broadcast %4 : tensor<128x1xi32, #blocked> -> tensor<128x16xi32, #blocked>
    %7 = tt.broadcast %5 : tensor<1x16xi32, #blocked> -> tensor<128x16xi32, #blocked>
    %8 = arith.addi %6, %7 : tensor<128x16xi32, #blocked>
    %9 = amdg.buffer_load_to_local %arg0[%8] into %0 : !tt.ptr<f16>[tensor<128x16xi32, #blocked>]  -> <128x16xf16, #shared, #smem, mutable>
    %10 = amdg.buffer_load_to_local %arg0[%8] cachePolicy = #tt.cache_policy<cache_modifier = ca, eviction_policy = evict_normal> into %0 : !tt.ptr<f16>[tensor<128x16xi32, #blocked>]  -> <128x16xf16, #shared, #smem, mutable>
    %11 = amdg.buffer_load_to_local %arg0[%8] cachePolicy = #tt.cache_policy<cache_modifier = cg, eviction_policy = evict_normal> into %0 : !tt.ptr<f16>[tensor<128x16xi32, #blocked>]  -> <128x16xf16, #shared, #smem, mutable>
    %12 = amdg.buffer_load_to_local %arg0[%8] cachePolicy = #tt.cache_policy<cache_modifier = cv, eviction_policy = evict_normal> into %0 : !tt.ptr<f16>[tensor<128x16xi32, #blocked>]  -> <128x16xf16, #shared, #smem, mutable>
    %c64_i32 = arith.constant 64 : i32
    %cst_0 = arith.constant dense<64> : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %13 = arith.cmpi slt, %1, %cst_0 : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %14 = tt.expand_dims %13 {axis = 1 : i32} : tensor<128xi1, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<128x1xi1, #blocked>
    %cst_1 = arith.constant 0.000000e+00 : f16
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<128x16xf16, #blocked>
    %15 = tt.broadcast %14 : tensor<128x1xi1, #blocked> -> tensor<128x16xi1, #blocked>
    %16 = amdg.buffer_load_to_local %arg0[%8] mask = %15 other = %cst_2 into %0 : !tt.ptr<f16>[tensor<128x16xi32, #blocked>] tensor<128x16xf16, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %cst_3 = arith.constant 0.000000e+00 : f16
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<128x1xf16, #blocked>
    %17 = tt.broadcast %14 : tensor<128x1xi1, #blocked> -> tensor<128x16xi1, #blocked>
    %18 = tt.broadcast %cst_4 : tensor<128x1xf16, #blocked> -> tensor<128x16xf16, #blocked>
    %19 = amdg.buffer_load_to_local %arg0[%8] mask = %17 other = %18 into %0 : !tt.ptr<f16>[tensor<128x16xi32, #blocked>] tensor<128x16xf16, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %20 = tt.broadcast %14 : tensor<128x1xi1, #blocked> -> tensor<128x16xi1, #blocked>
    %cst_5 = arith.constant 0.000000e+00 : f32
    %21 = arith.truncf %cst_5 : f32 to f16
    %22 = tt.splat %21 : f16 -> tensor<128x16xf16, #blocked>
    %23 = amdg.buffer_load_to_local %arg0[%8] mask = %20 other = %22 into %0 : !tt.ptr<f16>[tensor<128x16xi32, #blocked>] tensor<128x16xf16, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    tt.return
  }
}
""")


@gluon.jit
def buffer_load_store_kernel(x, y):
    layout: ttgl.constexpr = ttgl.BlockedLayout(size_per_thread=[1, 1], threads_per_warp=[1, 64], warps_per_cta=[4, 1],
                                                order=[1, 0])

    auto_layout_offsets = ttgl.arange(0, 64 * 64).reshape(64, 64)
    offsets = ttgl.convert_layout(auto_layout_offsets, layout=layout)
    mask = ttgl.full((64, 64), 1, tl.int1, layout=layout)
    other = ttgl.full((64, 64), 1.0, tl.float32, layout=layout)
    a = ttgl.amd.cdna3.buffer_load(ptr=x, offsets=offsets, mask=mask, other=other, cache='.ca')
    ttgl.amd.cdna3.buffer_store(stored_value=a, ptr=y, offsets=offsets, mask=mask, cache='.cs')

    a = ttgl.amd.cdna4.buffer_load(ptr=x, offsets=offsets, mask=mask, other=other, cache='.ca')
    ttgl.amd.cdna4.buffer_store(stored_value=a, ptr=y, offsets=offsets, mask=mask, cache='.cs')

    # Test auto layout support
    auto_layout_mask = ttgl.full((64, 64), 1, tl.int1)
    auto_layout_other = ttgl.full((64, 64), 1.0, tl.float32)
    a = ttgl.amd.cdna4.buffer_load(ptr=x, offsets=offsets, mask=auto_layout_mask, other=auto_layout_other)
    ttgl.amd.cdna4.buffer_store(stored_value=a, ptr=y, offsets=auto_layout_offsets, mask=auto_layout_mask)


def test_buffer_load_store():
    x = MockTensor(ttgl.float32)
    y = MockTensor(ttgl.float32)
    module = run_parser(buffer_load_store_kernel, *make_args(x, y), target=HIP_TARGET_CDNA3)

    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 64], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @buffer_load_store_kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %0 = tt.make_range {end = 4096 : i32, start = 0 : i32} : tensor<4096xi32, #gluon.auto_encoding>
    %1 = tt.reshape %0 : tensor<4096xi32, #gluon.auto_encoding> -> tensor<64x64xi32, #gluon.auto_encoding>
    %2 = ttg.convert_layout %1 : tensor<64x64xi32, #gluon.auto_encoding> -> tensor<64x64xi32, #blocked>
    %true = arith.constant true
    %cst = arith.constant dense<true> : tensor<64x64xi1, #blocked>
    %cst_0 = arith.constant 1.000000e+00 : f32
    %cst_1 = arith.constant dense<1.000000e+00> : tensor<64x64xf32, #blocked>
    %3 = amdg.buffer_load %arg0[%2], %cst, %cst_1 {cachePolicy = #tt.cache_policy<cache_modifier = ca, eviction_policy = evict_normal>} : !tt.ptr<f32> -> tensor<64x64xf32, #blocked>
    amdg.buffer_store %3, %arg1[%2], %cst {cachePolicy = #tt.cache_policy<cache_modifier = cs, eviction_policy = evict_normal>} : !tt.ptr<f32> -> tensor<64x64xf32, #blocked>
    %4 = amdg.buffer_load %arg0[%2], %cst, %cst_1 {cachePolicy = #tt.cache_policy<cache_modifier = ca, eviction_policy = evict_normal>} : !tt.ptr<f32> -> tensor<64x64xf32, #blocked>
    amdg.buffer_store %4, %arg1[%2], %cst {cachePolicy = #tt.cache_policy<cache_modifier = cs, eviction_policy = evict_normal>} : !tt.ptr<f32> -> tensor<64x64xf32, #blocked>
    %true_2 = arith.constant true
    %cst_3 = arith.constant dense<true> : tensor<64x64xi1, #gluon.auto_encoding>
    %cst_4 = arith.constant 1.000000e+00 : f32
    %cst_5 = arith.constant dense<1.000000e+00> : tensor<64x64xf32, #gluon.auto_encoding>
    %5 = gluon.set_auto_layout %cst_3 : tensor<64x64xi1, #gluon.auto_encoding> -> tensor<64x64xi1, #blocked>
    %6 = gluon.set_auto_layout %cst_5 : tensor<64x64xf32, #gluon.auto_encoding> -> tensor<64x64xf32, #blocked>
    %7 = amdg.buffer_load %arg0[%2], %5, %6 : !tt.ptr<f32> -> tensor<64x64xf32, #blocked>
    %8 = gluon.set_auto_layout %1 : tensor<64x64xi32, #gluon.auto_encoding> -> tensor<64x64xi32, #blocked>
    %9 = gluon.set_auto_layout %cst_3 : tensor<64x64xi1, #gluon.auto_encoding> -> tensor<64x64xi1, #blocked>
    amdg.buffer_store %7, %arg1[%8], %9 : !tt.ptr<f32> -> tensor<64x64xf32, #blocked>
    tt.return
  }
}
""")


@gluon.jit
def buffer_load_store_with_broadcast_kernel(x, y):
    layout: ttgl.constexpr = ttgl.BlockedLayout(size_per_thread=[1, 1], threads_per_warp=[1, 64], warps_per_cta=[4, 1],
                                                order=[1, 0])

    offsets = ttgl.arange(0, 64 * 64).reshape(64, 64)
    offsets = ttgl.convert_layout(offsets, layout=layout)
    other = ttgl.full((64, 64), 1.0, tl.float32, layout=layout)

    mask = ttgl.full((64, 1), 1, tl.int1, layout=layout)
    a = ttgl.amd.cdna3.buffer_load(ptr=x, offsets=offsets, mask=mask, other=other, cache='.ca')
    ttgl.amd.cdna3.buffer_store(stored_value=a, ptr=y, offsets=offsets, mask=mask, cache='.cs')

    mask = ttgl.full((1, 64), 1, tl.int1, layout=layout)
    a = ttgl.amd.cdna3.buffer_load(ptr=x, offsets=offsets, mask=mask, other=other, cache='.ca')
    ttgl.amd.cdna3.buffer_store(stored_value=a, ptr=y, offsets=offsets, mask=mask, cache='.cs')

    a = ttgl.amd.cdna3.buffer_load(ptr=x, offsets=offsets, mask=mask, other=1.0, cache='.ca')
    ttgl.amd.cdna3.buffer_store(stored_value=a, ptr=y, offsets=offsets, mask=mask, cache='.cs')


def test_buffer_load_store_with_broadcast():
    x = MockTensor(ttgl.float16)
    y = MockTensor(ttgl.float16)
    module = run_parser(buffer_load_store_with_broadcast_kernel, *make_args(x, y), target=HIP_TARGET_CDNA3)

    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 64], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @buffer_load_store_with_broadcast_kernel(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %0 = tt.make_range {end = 4096 : i32, start = 0 : i32} : tensor<4096xi32, #gluon.auto_encoding>
    %1 = tt.reshape %0 : tensor<4096xi32, #gluon.auto_encoding> -> tensor<64x64xi32, #gluon.auto_encoding>
    %2 = ttg.convert_layout %1 : tensor<64x64xi32, #gluon.auto_encoding> -> tensor<64x64xi32, #blocked>
    %cst = arith.constant 1.000000e+00 : f32
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<64x64xf32, #blocked>
    %true = arith.constant true
    %cst_1 = arith.constant dense<true> : tensor<64x1xi1, #blocked>
    %3 = tt.broadcast %cst_1 : tensor<64x1xi1, #blocked> -> tensor<64x64xi1, #blocked>
    %4 = arith.truncf %cst_0 : tensor<64x64xf32, #blocked> to tensor<64x64xf16, #blocked>
    %5 = amdg.buffer_load %arg0[%2], %3, %4 {cachePolicy = #tt.cache_policy<cache_modifier = ca, eviction_policy = evict_normal>} : !tt.ptr<f16> -> tensor<64x64xf16, #blocked>
    %6 = tt.broadcast %cst_1 : tensor<64x1xi1, #blocked> -> tensor<64x64xi1, #blocked>
    amdg.buffer_store %5, %arg1[%2], %6 {cachePolicy = #tt.cache_policy<cache_modifier = cs, eviction_policy = evict_normal>} : !tt.ptr<f16> -> tensor<64x64xf16, #blocked>
    %true_2 = arith.constant true
    %cst_3 = arith.constant dense<true> : tensor<1x64xi1, #blocked>
    %7 = tt.broadcast %cst_3 : tensor<1x64xi1, #blocked> -> tensor<64x64xi1, #blocked>
    %8 = arith.truncf %cst_0 : tensor<64x64xf32, #blocked> to tensor<64x64xf16, #blocked>
    %9 = amdg.buffer_load %arg0[%2], %7, %8 {cachePolicy = #tt.cache_policy<cache_modifier = ca, eviction_policy = evict_normal>} : !tt.ptr<f16> -> tensor<64x64xf16, #blocked>
    %10 = tt.broadcast %cst_3 : tensor<1x64xi1, #blocked> -> tensor<64x64xi1, #blocked>
    amdg.buffer_store %9, %arg1[%2], %10 {cachePolicy = #tt.cache_policy<cache_modifier = cs, eviction_policy = evict_normal>} : !tt.ptr<f16> -> tensor<64x64xf16, #blocked>
    %11 = tt.broadcast %cst_3 : tensor<1x64xi1, #blocked> -> tensor<64x64xi1, #blocked>
    %cst_4 = arith.constant 1.000000e+00 : f32
    %12 = arith.truncf %cst_4 : f32 to f16
    %13 = tt.splat %12 : f16 -> tensor<64x64xf16, #blocked>
    %14 = amdg.buffer_load %arg0[%2], %11, %13 {cachePolicy = #tt.cache_policy<cache_modifier = ca, eviction_policy = evict_normal>} : !tt.ptr<f16> -> tensor<64x64xf16, #blocked>
    %15 = tt.broadcast %cst_3 : tensor<1x64xi1, #blocked> -> tensor<64x64xi1, #blocked>
    amdg.buffer_store %14, %arg1[%2], %15 {cachePolicy = #tt.cache_policy<cache_modifier = cs, eviction_policy = evict_normal>} : !tt.ptr<f16> -> tensor<64x64xf16, #blocked>
    tt.return
  }
}
""")


@pytest.mark.parametrize("target", [HIP_TARGET_RDNA3])
def test_amd_rdna3_wmma(target):

    @gluon.jit
    def kernel():
        wmma_layout: ttgl.constexpr = ttgl.amd.AMDWMMALayout(version=1, transposed=True, warp_bases=[[1, 0], [2, 0]])

        a = ttgl.full([64, 64], 1.0, ttgl.float16, layout=ttgl.DotOperandLayout(0, wmma_layout, 16))
        b = ttgl.full([64, 64], 2.0, ttgl.float16, layout=ttgl.DotOperandLayout(1, wmma_layout, 16))

        acc = ttgl.full([64, 64], 0.0, ttgl.float32, layout=wmma_layout)
        acc = ttgl.amd.rdna3.wmma(a, b, acc)

        ttgl.static_assert(isinstance(acc, ttgl.tensor))
        ttgl.static_assert(acc.type.layout == wmma_layout)

    module = run_parser(kernel, target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#mma = #ttg.amd_wmma<{version = 1, isTranspose = true, ctaLayout = {warp = [[1, 0], [2, 0]]}}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @kernel() attributes {noinline = false} {
    %cst = arith.constant 1.000000e+00 : f16
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>
    %cst_1 = arith.constant 2.000000e+00 : f16
    %cst_2 = arith.constant dense<2.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 16}>>
    %cst_3 = arith.constant 0.000000e+00 : f32
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma>
    %cst_5 = arith.constant 0.000000e+00 : f32
    %0 = tt.dot %cst_0, %cst_2, %cst_4 : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 16}>> -> tensor<64x64xf32, #mma>
    tt.return
  }
}
""")


@pytest.mark.parametrize("target", [HIP_TARGET_RDNA4])
def test_amd_rdna4_wmma(target):

    @gluon.jit
    def kernel():
        wmma_layout: ttgl.constexpr = ttgl.amd.AMDWMMALayout(version=2, transposed=True, warp_bases=[[1, 0], [2, 0]])

        a = ttgl.full([64, 64], 1.0, ttgl.float16, layout=ttgl.DotOperandLayout(0, wmma_layout, 8))
        b = ttgl.full([64, 64], 2.0, ttgl.float16, layout=ttgl.DotOperandLayout(1, wmma_layout, 8))

        acc = ttgl.full([64, 64], 0.0, ttgl.float32, layout=wmma_layout)
        acc = ttgl.amd.rdna4.wmma(a, b, acc)

        ttgl.static_assert(isinstance(acc, ttgl.tensor))
        ttgl.static_assert(acc.type.layout == wmma_layout)

    module = run_parser(kernel, target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#mma = #ttg.amd_wmma<{version = 2, isTranspose = true, ctaLayout = {warp = [[1, 0], [2, 0]]}}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @kernel() attributes {noinline = false} {
    %cst = arith.constant 1.000000e+00 : f16
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>>
    %cst_1 = arith.constant 2.000000e+00 : f16
    %cst_2 = arith.constant dense<2.000000e+00> : tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>>
    %cst_3 = arith.constant 0.000000e+00 : f32
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma>
    %cst_5 = arith.constant 0.000000e+00 : f32
    %0 = tt.dot %cst_0, %cst_2, %cst_4 : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>> * tensor<64x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>> -> tensor<64x64xf32, #mma>
    tt.return
  }
}
""")


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA3, HIP_TARGET_CDNA4])
def test_amd_mfma(target):

    @gluon.jit
    def kernel():
        mfma_layout: ttgl.constexpr = ttgl.amd.AMDMFMALayout(version=3, warps_per_cta=[4, 1], instr_shape=[32, 32, 8],
                                                             transposed=True)

        a = ttgl.full([64, 32], 1.0, ttgl.float32, layout=ttgl.DotOperandLayout(operand_index=0, parent=mfma_layout,
                                                                                k_width=8))
        b = ttgl.full([32, 64], 2.0, ttgl.float32, layout=ttgl.DotOperandLayout(operand_index=1, parent=mfma_layout,
                                                                                k_width=8))

        acc = ttgl.full([64, 64], 0.0, ttgl.float32, layout=mfma_layout)
        acc = ttgl.amd.cdna3.mfma(a, b, acc)
        ttgl.static_assert(isinstance(acc, ttgl.tensor))
        ttgl.static_assert(acc.type.layout == mfma_layout)

    module = run_parser(kernel, target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [32, 32, 8], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @kernel() attributes {noinline = false} {
    %cst = arith.constant 1.000000e+00 : f32
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<64x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>>
    %cst_1 = arith.constant 2.000000e+00 : f32
    %cst_2 = arith.constant dense<2.000000e+00> : tensor<32x64xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>>
    %cst_3 = arith.constant 0.000000e+00 : f32
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma>
    %cst_5 = arith.constant 0.000000e+00 : f32
    %0 = tt.dot %cst_0, %cst_2, %cst_4 : tensor<64x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>> * tensor<32x64xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>> -> tensor<64x64xf32, #mma>
    tt.return
  }
}
""")


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA3, HIP_TARGET_CDNA4])
def test_amd_mfma_cd_regclass(target):

    @gluon.jit
    def kernel():
        mfma_layout: ttgl.constexpr = ttgl.amd.AMDMFMALayout(version=3, warps_per_cta=[4, 1], instr_shape=[32, 32, 8],
                                                             transposed=True)

        a = ttgl.full([64, 32], 1.0, ttgl.float32, layout=ttgl.DotOperandLayout(operand_index=0, parent=mfma_layout,
                                                                                k_width=8))
        b = ttgl.full([32, 64], 2.0, ttgl.float32, layout=ttgl.DotOperandLayout(operand_index=1, parent=mfma_layout,
                                                                                k_width=8))

        acc = ttgl.full([64, 64], 0.0, ttgl.float32, layout=mfma_layout)
        ttgl.amd.cdna3.mfma(a, b, acc, cd_regclass="a")

    module_text = run_parser(kernel, target=target).str_nodebug()
    assert re.search(r'tt\.dot .*\{amdg\.cd_regclass = "a"\}', module_text)


@gluon.jit
def slice_kernel():
    layout: ttgl.constexpr = ttgl.BlockedLayout([1, 1], [1, 64], [4, 1], [1, 0])
    x = ttgl.full([128, 128], 1.0, ttgl.float32, layout=layout)
    s = ttgl.amd.slice(x, [64, 128], [64, 0])
    ttgl.static_assert(s.type.shape == [64, 128])
    ttgl.static_assert(s.type.layout == layout)


def test_amd_slice():
    module = run_parser(slice_kernel, target=HIP_TARGET_CDNA3)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 64], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @slice_kernel() attributes {noinline = false} {
    %cst = arith.constant 1.000000e+00 : f32
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<128x128xf32, #blocked>
    %0 = amdg.extract_slice %cst_0 [64, 0] : tensor<128x128xf32, #blocked> to tensor<64x128xf32, #blocked>
    tt.return
  }
}
""")


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA4])
def test_amd_mfma_scaled(target):

    @gluon.jit
    def kernel():
        mfma_layout: ttgl.constexpr = ttgl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, 128], transposed=True,
                                                             warps_per_cta=[1, 1])
        a_layout: ttgl.constexpr = ttgl.DotOperandLayout(operand_index=0, parent=mfma_layout, k_width=16)
        b_layout: ttgl.constexpr = ttgl.DotOperandLayout(operand_index=1, parent=mfma_layout, k_width=16)
        a_scale_layout: ttgl.constexpr = ttgl.amd.cdna4.get_mfma_scale_layout(a_layout, [16, 4])
        b_scale_layout: ttgl.constexpr = ttgl.amd.cdna4.get_mfma_scale_layout(b_layout, [16, 4])

        a = ttgl.full([16, 64], 0x11, ttgl.uint8, a_layout)
        b = ttgl.full([64, 16], 0x22, ttgl.uint8, b_layout)
        a_scale = ttgl.full([16, 4], 0x02, ttgl.uint8, a_scale_layout)
        b_scale = ttgl.full([16, 4], 0x01, ttgl.uint8, b_scale_layout)
        acc = ttgl.full([16, 16], 0, ttgl.float32, mfma_layout)
        ttgl.amd.cdna4.mfma_scaled(a, a_scale, 'e2m1', b, b_scale, 'e2m1', acc)

    module = run_parser(kernel, *make_args(num_warps=1), target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#linear = #ttg.linear<{register = [], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 1], [0, 2]], warp = [], block = []}>
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 128], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "...", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @kernel() attributes {noinline = false} {
    %c17_i8 = arith.constant 17 : i8
    %cst = arith.constant dense<17> : tensor<16x64xi8, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>
    %c34_i8 = arith.constant 34 : i8
    %cst_0 = arith.constant dense<34> : tensor<64x16xi8, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 16}>>
    %c2_i8 = arith.constant 2 : i8
    %cst_1 = arith.constant dense<2> : tensor<16x4xi8, #linear>
    %c1_i8 = arith.constant 1 : i8
    %cst_2 = arith.constant dense<1> : tensor<16x4xi8, #linear>
    %cst_3 = arith.constant 0.000000e+00 : f32
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<16x16xf32, #mma>
    %cst_5 = arith.constant 0.000000e+00 : f32
    %0 = tt.dot_scaled %cst scale %cst_1, %cst_0 scale %cst_2, %cst_4 lhs = e2m1 rhs = e2m1 {fastMath = false} : tensor<16x64xi8, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>, tensor<16x4xi8, #linear> * tensor<64x16xi8, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 16}>>, tensor<16x4xi8, #linear> -> tensor<16x16xf32, #mma>
    tt.return
  }
}
""")


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA4])
def test_amd_mfma_scaled_cd_regclass(target):

    @gluon.jit
    def kernel():
        mfma_layout: ttgl.constexpr = ttgl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, 128], transposed=True,
                                                             warps_per_cta=[1, 1])
        a_layout: ttgl.constexpr = ttgl.DotOperandLayout(operand_index=0, parent=mfma_layout, k_width=16)
        b_layout: ttgl.constexpr = ttgl.DotOperandLayout(operand_index=1, parent=mfma_layout, k_width=16)

        a = ttgl.full([16, 64], 0x11, ttgl.uint8, a_layout)
        b = ttgl.full([64, 16], 0x22, ttgl.uint8, b_layout)
        acc = ttgl.full([16, 16], 0, ttgl.float32, mfma_layout)
        ttgl.amd.cdna4.mfma_scaled(a, None, 'e2m1', b, None, 'e2m1', acc, cd_regclass="v")

    module_text = run_parser(kernel, *make_args(num_warps=1), target=target).str_nodebug()
    assert re.search(r'tt\.dot_scaled .*amdg\.cd_regclass = "v"', module_text)


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA4])
def test_amd_mfma_scaled_none(target):

    @gluon.jit
    def kernel():
        mfma_layout: ttgl.constexpr = ttgl.amd.AMDMFMALayout(4, [16, 16, 128], True, [1, 1])
        a = ttgl.full([16, 64], 0x11, ttgl.uint8, ttgl.DotOperandLayout(0, mfma_layout, 16))
        b = ttgl.full([64, 16], 0x22, ttgl.uint8, ttgl.DotOperandLayout(1, mfma_layout, 16))
        acc = ttgl.full([16, 16], 0, ttgl.float32, mfma_layout)
        ttgl.amd.cdna4.mfma_scaled(a, None, 'e2m1', b, None, 'e2m1', acc)

    module = run_parser(kernel, *make_args(num_warps=1), target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#linear = #ttg.linear<{register = [], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 1], [0, 2]], warp = [], block = []}>
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 128], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "...", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @kernel() attributes {noinline = false} {
    %c17_i8 = arith.constant 17 : i8
    %cst = arith.constant dense<17> : tensor<16x64xi8, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>
    %c34_i8 = arith.constant 34 : i8
    %cst_0 = arith.constant dense<34> : tensor<64x16xi8, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 16}>>
    %cst_1 = arith.constant 0.000000e+00 : f32
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<16x16xf32, #mma>
    %c127_i8 = arith.constant 127 : i8
    %cst_3 = arith.constant dense<127> : tensor<16x4xi8, #linear>
    %c127_i8_4 = arith.constant 127 : i8
    %cst_5 = arith.constant dense<127> : tensor<16x4xi8, #linear>
    %cst_6 = arith.constant 0.000000e+00 : f32
    %0 = tt.dot_scaled %cst scale %cst_3, %cst_0 scale %cst_5, %cst_2 lhs = e2m1 rhs = e2m1 {fastMath = false} : tensor<16x64xi8, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>, tensor<16x4xi8, #linear> * tensor<64x16xi8, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 16}>>, tensor<16x4xi8, #linear> -> tensor<16x16xf32, #mma>
    tt.return
  }
}
""")


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA4])
def test_amd_mfma_scaled_scalar(target):

    @gluon.jit
    def kernel():
        mfma_layout: ttgl.constexpr = ttgl.amd.AMDMFMALayout(4, [16, 16, 128], True, [1, 1])
        a = ttgl.full([16, 64], 0x11, ttgl.uint8, ttgl.DotOperandLayout(0, mfma_layout, 16))
        b = ttgl.full([64, 16], 0x22, ttgl.uint8, ttgl.DotOperandLayout(1, mfma_layout, 16))
        acc = ttgl.full([16, 16], 0, ttgl.float32, mfma_layout)
        ttgl.amd.cdna4.mfma_scaled(a, 0x02, 'e2m1', b, 0x01, 'e2m1', acc)

    module = run_parser(kernel, *make_args(num_warps=1), target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#linear = #ttg.linear<{register = [], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 1], [0, 2]], warp = [], block = []}>
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 128], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "...", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @kernel() attributes {noinline = false} {
    %c17_i8 = arith.constant 17 : i8
    %cst = arith.constant dense<17> : tensor<16x64xi8, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>
    %c34_i8 = arith.constant 34 : i8
    %cst_0 = arith.constant dense<34> : tensor<64x16xi8, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 16}>>
    %cst_1 = arith.constant 0.000000e+00 : f32
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<16x16xf32, #mma>
    %c2_i8 = arith.constant 2 : i8
    %cst_3 = arith.constant dense<2> : tensor<16x4xi8, #linear>
    %c1_i8 = arith.constant 1 : i8
    %cst_4 = arith.constant dense<1> : tensor<16x4xi8, #linear>
    %cst_5 = arith.constant 0.000000e+00 : f32
    %0 = tt.dot_scaled %cst scale %cst_3, %cst_0 scale %cst_4, %cst_2 lhs = e2m1 rhs = e2m1 {fastMath = false} : tensor<16x64xi8, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>, tensor<16x4xi8, #linear> * tensor<64x16xi8, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 16}>>, tensor<16x4xi8, #linear> -> tensor<16x16xf32, #mma>
    tt.return
  }
}
""")


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA3, HIP_TARGET_CDNA4], ids=["cdna3", "cdna4"])
def test_amd_scaled_upcast_fp4_cdna(target):
    scaled_upcast = _get_amd_scaled_upcast(target)

    @gluon.jit
    def kernel():
        packed_layout: ttgl.constexpr = ttgl.BlockedLayout([1, 4], [8, 8], [1, 1], [1, 0])
        unpacked_layout: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [8, 8], [1, 1], [1, 0])
        src = ttgl.full([16, 32], 0x11, ttgl.uint8, packed_layout)
        scale = ttgl.full([16, 64], 0x02, ttgl.uint8, unpacked_layout)
        scaled_upcast(src, scale, ttgl.bfloat16, axis=1)

    module = run_parser(kernel, *make_args(num_warps=1), target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "...", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @kernel() attributes {noinline = false} {
    %c17_i8 = arith.constant 17 : i8
    %cst = arith.constant dense<17> : tensor<16x32xi8, #blocked>
    %c2_i8 = arith.constant 2 : i8
    %cst_0 = arith.constant dense<2> : tensor<16x64xi8, #blocked1>
    %0 = amdg.scaled_upcast_fp4 %cst scale %cst_0 {axis = 1 : i32} : tensor<16x32xi8, #blocked>, tensor<16x64xi8, #blocked1> -> tensor<16x64xbf16, #blocked1>
    tt.return
  }
}
""")


def _get_amd_scaled_downcast(target):
    return ttgl.amd.cdna4.scaled_downcast if target.arch == "gfx950" else ttgl.amd.cdna5.scaled_downcast


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA4, HIP_TARGET_CDNA5], ids=["cdna4", "cdna5"])
@pytest.mark.parametrize("dtype,ir_dtype", [(ttgl.float16, "f16"), (ttgl.bfloat16, "bf16"), (ttgl.float32, "f32")])
@pytest.mark.parametrize("scale_factor", [2, 8])
def test_amd_scaled_downcast_fp4_float_dtypes(target, dtype, ir_dtype, scale_factor, capfd):
    scaled_downcast = _get_amd_scaled_downcast(target)
    threads_per_warp = [8, target.warp_size // 8]

    @gluon.jit
    def kernel(SCALE_FACTOR: ttgl.constexpr, THREADS_PER_WARP: ttgl.constexpr):
        unpacked_layout: ttgl.constexpr = ttgl.BlockedLayout([1, 8], THREADS_PER_WARP, [1, 1], [1, 0])
        scale_layout: ttgl.constexpr = ttgl.BlockedLayout([1, 8 // SCALE_FACTOR], THREADS_PER_WARP, [1, 1], [1, 0])
        input = ttgl.full([16, 64], 1.0, dtype, unpacked_layout)
        scale = ttgl.full([16, 64 // SCALE_FACTOR], 0x7F, ttgl.uint8, scale_layout)
        scaled_downcast(input, scale, "e2m1", axis=1)

    if target == HIP_TARGET_CDNA5 and scale_factor == 2:
        with pytest.raises(RuntimeError, match="error encountered during parsing"):
            run_parser(kernel, *make_args(scale_factor, threads_per_warp, num_warps=1), target=target)
        assert ("each scale block along the scaled axis must cover a multiple of 8 fp4 values (4 packed bytes), "
                "but got 2 fp4 values (1 packed byte) per scale") in capfd.readouterr().err
        return

    module = run_parser(kernel, *make_args(scale_factor, threads_per_warp, num_warps=1), target=target)
    op_line = next(line for line in module.str_nodebug().splitlines() if "amdg.scaled_downcast_fp4" in line)
    assert re.search(
        rf": tensor<16x64x{ir_dtype}, #\w+>, tensor<16x{64 // scale_factor}xi8, #\w+> -> tensor<16x32xi8, #\w+>",
        op_line), op_line


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA4, HIP_TARGET_CDNA5], ids=["cdna4", "cdna5"])
@pytest.mark.parametrize("fp8_format,ir_dtype", [("e4m3", "f8E4M3FN"), ("e5m2", "f8E5M2")])
def test_amd_scaled_downcast_fp8_cdna(target, fp8_format, ir_dtype):
    scaled_downcast = _get_amd_scaled_downcast(target)
    threads_per_warp = [8, target.warp_size // 8]

    @gluon.jit
    def kernel(FORMAT: ttgl.constexpr, THREADS_PER_WARP: ttgl.constexpr):
        layout: ttgl.constexpr = ttgl.BlockedLayout([1, 8], THREADS_PER_WARP, [1, 1], [1, 0])
        scale_layout: ttgl.constexpr = ttgl.BlockedLayout([1, 1], THREADS_PER_WARP, [1, 1], [1, 0])
        input = ttgl.full([16, 64], 1.0, ttgl.bfloat16, layout)
        scale = ttgl.full([16, 8], 0x7F, ttgl.uint8, scale_layout)
        scaled_downcast(input, scale, FORMAT, axis=1)

    module = run_parser(kernel, *make_args(fp8_format, threads_per_warp, num_warps=1), target=target)
    module_text = module.str_nodebug()
    assert "amdg.scaled_downcast_fp8" in module_text
    assert f"-> tensor<16x64x{ir_dtype}" in module_text


@pytest.mark.parametrize("target, threads_per_warp, expect_layout", [
    (HIP_TARGET_CDNA3, [8, 8],
     ttgl.DistributedLinearLayout(reg_bases=[[8, 0]], lane_bases=[[0, 0], [0, 0], [0, 1], [1, 0], [2, 0], [4, 0]],
                                  warp_bases=[], block_bases=[], shape=[16, 2])),
    (HIP_TARGET_CDNA4, [8, 8],
     ttgl.DistributedLinearLayout(reg_bases=[[8, 0]], lane_bases=[[0, 0], [0, 0], [0, 1], [1, 0], [2, 0], [4, 0]],
                                  warp_bases=[], block_bases=[], shape=[16, 2])),
    (HIP_TARGET_CDNA5, [8, 4],
     ttgl.DistributedLinearLayout(reg_bases=[[0, 1], [8, 0]], lane_bases=[[0, 0], [0, 0], [1, 0], [2, 0], [4, 0]],
                                  warp_bases=[], block_bases=[], shape=[16, 2])),
], ids=["cdna3", "cdna4", "cdna5"])
def test_amd_scaled_upcast_fp4_compact_scale_cdna(target, threads_per_warp, expect_layout):
    scaled_upcast = _get_amd_scaled_upcast(target)
    get_scaled_upcast_fp4_scale_layout = _get_amd_scaled_upcast_fp4_scale_layout(target)

    @gluon.jit
    def kernel(THREADS_PER_WARP: ttgl.constexpr, EXPECT_LAYOUT: ttgl.constexpr):
        packed_layout: ttgl.constexpr = ttgl.BlockedLayout([1, 4], THREADS_PER_WARP, [1, 1], [1, 0])
        src = ttgl.full([16, 32], 0x11, ttgl.uint8, packed_layout)
        scale_layout: ttgl.constexpr = get_scaled_upcast_fp4_scale_layout(src, 32, ttgl.bfloat16, axis=1)
        ttgl.static_assert(scale_layout == EXPECT_LAYOUT)
        scale = ttgl.full([16, 2], 0x02, ttgl.uint8, scale_layout)
        scaled_upcast(src, scale, ttgl.bfloat16, axis=1)

    module = run_parser(kernel, *make_args(threads_per_warp, expect_layout, num_warps=1), target=target)
    ir = anonymize_ir(module.str_nodebug())
    assert "ttg.convert_layout" not in ir
    assert "tensor<16x2xi8" in ir
    assert "amdg.scaled_upcast_fp4" in ir
    assert "tensor<16x64xbf16" in ir


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA3, HIP_TARGET_CDNA4], ids=["cdna3", "cdna4"])
def test_amd_scaled_upcast_fp8_cdna(target):
    scaled_upcast = _get_amd_scaled_upcast(target)

    @gluon.jit
    def kernel():
        layout: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [8, 8], [1, 1], [1, 0])
        src = ttgl.full([16, 64], 1.0, ttgl.float8e4nv, layout)
        scale = ttgl.full([16, 64], 0x02, ttgl.uint8, layout)
        scaled_upcast(src, scale, ttgl.bfloat16)

    module = run_parser(kernel, *make_args(num_warps=1), target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "...", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @kernel() attributes {noinline = false} {
    %cst = arith.constant 1.000000e+00 : f32
    %0 = arith.truncf %cst : f32 to f8E4M3FN
    %1 = tt.splat %0 : f8E4M3FN -> tensor<16x64xf8E4M3FN, #blocked>
    %c2_i8 = arith.constant 2 : i8
    %cst_0 = arith.constant dense<2> : tensor<16x64xi8, #blocked>
    %2 = amdg.scaled_upcast_fp8 %1 scale %cst_0 : tensor<16x64xf8E4M3FN, #blocked>, tensor<16x64xi8, #blocked> -> tensor<16x64xbf16, #blocked>
    tt.return
  }
}
""")


def _get_amd_arch(target):
    if target == HIP_TARGET_CDNA3:
        return ttgl.amd.cdna3
    if target == HIP_TARGET_CDNA4:
        return ttgl.amd.cdna4
    if target == HIP_TARGET_CDNA5:
        return ttgl.amd.cdna5
    raise ValueError(f"Unsupported AMD target: {target}")


def _get_amd_scaled_upcast(target):
    return _get_amd_arch(target).scaled_upcast


def _get_amd_scaled_upcast_fp4_scale_layout(target):
    return _get_amd_arch(target).get_scaled_upcast_fp4_scale_layout


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA3, HIP_TARGET_CDNA4, HIP_TARGET_CDNA5])
def test_amd_scaled_upcast_requires_e8m0_scale(target):
    scaled_upcast = _get_amd_scaled_upcast(target)

    @gluon.jit
    def kernel():
        layout: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
        src = ttgl.full([16, 64], 1.0, ttgl.float8e4nv, layout)
        scale = ttgl.full([16, 64], 1.0, ttgl.float8e4nv, layout)
        scaled_upcast(src, scale, ttgl.bfloat16)

    with pytest.raises(CompilationError) as e:
        run_parser(kernel, target=target)

    err = str(e.value.__cause__ or e.value)
    assert "Expected scale to use raw E8M0 payload in int8/uint8" in err


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA3, HIP_TARGET_CDNA4, HIP_TARGET_CDNA5])
def test_amd_scaled_upcast_requires_fp16_or_bf16_result_type(target):
    scaled_upcast = _get_amd_scaled_upcast(target)

    @gluon.jit
    def kernel():
        layout: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
        src = ttgl.full([16, 64], 1.0, ttgl.float8e4nv, layout)
        scale = ttgl.full([16, 64], 0x02, ttgl.uint8, layout)
        scaled_upcast(src, scale, ttgl.float32)

    with pytest.raises(CompilationError) as e:
        run_parser(kernel, target=target)

    err = str(e.value.__cause__ or e.value)
    assert "Expected elem_type to be fp16 or bf16" in err


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA3, HIP_TARGET_CDNA4, HIP_TARGET_CDNA5])
def test_amd_scaled_upcast_fp8_requires_matching_layout(target):
    scaled_upcast = _get_amd_scaled_upcast(target)
    if target in (HIP_TARGET_CDNA3, HIP_TARGET_CDNA4):
        src_layout = ttgl.BlockedLayout([1, 8], [8, 8], [1, 1], [1, 0])
        scale_layout = ttgl.BlockedLayout([1, 8], [4, 16], [1, 1], [1, 0])
    else:
        src_layout = ttgl.BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
        scale_layout = ttgl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])

    @gluon.jit
    def kernel():
        src = ttgl.full([16, 64], 1.0, ttgl.float8e4nv, src_layout)
        scale = ttgl.full([16, 64], 0x02, ttgl.uint8, scale_layout)
        scaled_upcast(src, scale, ttgl.bfloat16)

    with pytest.raises(CompilationError) as e:
        run_parser(kernel, target=target)

    err = str(e.value.__cause__ or e.value)
    assert "Expected scale layout for fp8 scaled_upcast" in err


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA5])
def test_amd_wmma_scaled(target):

    @gluon.jit
    def kernel():
        wmma_layout: ttgl.constexpr = ttgl.amd.AMDWMMALayout(version=3, transposed=True, warp_bases=[[0, 1], [1, 0]],
                                                             instr_shape=[16, 16, 128])
        wmma_layout_packed: ttgl.constexpr = ttgl.amd.AMDWMMALayout(version=3, transposed=True, warp_bases=[[0, 1],
                                                                                                            [1, 0]],
                                                                    instr_shape=[16, 16, 64])
        a_layout: ttgl.constexpr = ttgl.DotOperandLayout(operand_index=0, parent=wmma_layout_packed, k_width=16)
        b_layout: ttgl.constexpr = ttgl.DotOperandLayout(operand_index=1, parent=wmma_layout_packed, k_width=16)
        a_scale_layout: ttgl.constexpr = ttgl.amd.cdna5.get_wmma_scale_layout(a_layout, [32, 4])
        b_scale_layout: ttgl.constexpr = ttgl.amd.cdna5.get_wmma_scale_layout(b_layout, [32, 4])

        a = ttgl.full([32, 64], 0x11, ttgl.uint8, a_layout)
        b = ttgl.full([64, 32], 0x22, ttgl.uint8, b_layout)
        a_scale = ttgl.full([32, 4], 0x02, ttgl.uint8, a_scale_layout)
        b_scale = ttgl.full([32, 4], 0x01, ttgl.uint8, b_scale_layout)
        acc = ttgl.full([32, 32], 0, ttgl.float32, wmma_layout)
        ttgl.amd.cdna5.wmma_scaled(a, a_scale, 'e2m1', b, b_scale, 'e2m1', acc)

    module = run_parser(kernel, *make_args(num_warps=4), target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#linear = #ttg.linear<{register = [[0, 1], [0, 2]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 0]], warp = [[0, 0], [16, 0]], block = []}>
#linear1 = #ttg.linear<{register = [[0, 1], [0, 2]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 0]], warp = [[16, 0], [0, 0]], block = []}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 64]}>
#mma1 = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 128]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @kernel() attributes {noinline = false} {
    %c17_i8 = arith.constant 17 : i8
    %cst = arith.constant dense<17> : tensor<32x64xi8, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>
    %c34_i8 = arith.constant 34 : i8
    %cst_0 = arith.constant dense<34> : tensor<64x32xi8, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 16}>>
    %c2_i8 = arith.constant 2 : i8
    %cst_1 = arith.constant dense<2> : tensor<32x4xi8, #linear>
    %c1_i8 = arith.constant 1 : i8
    %cst_2 = arith.constant dense<1> : tensor<32x4xi8, #linear1>
    %cst_3 = arith.constant 0.000000e+00 : f32
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #mma1>
    %cst_5 = arith.constant 0.000000e+00 : f32
    %0 = tt.dot_scaled %cst scale %cst_1, %cst_0 scale %cst_2, %cst_4 lhs = e2m1 rhs = e2m1 {fastMath = false} : tensor<32x64xi8, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>, tensor<32x4xi8, #linear> * tensor<64x32xi8, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 16}>>, tensor<32x4xi8, #linear1> -> tensor<32x32xf32, #mma1>
    tt.return
  }
}
""")


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA5])
def test_amd_wmma_scaled_none(target):

    @gluon.jit
    def kernel():
        wmma_layout: ttgl.constexpr = ttgl.amd.AMDWMMALayout(3, True, [], [], [16, 16, 128])
        wmma_layout_packed: ttgl.constexpr = ttgl.amd.AMDWMMALayout(3, True, [], [], [16, 16, 64])
        a_layout: ttgl.constexpr = ttgl.DotOperandLayout(0, wmma_layout_packed, 16)
        b_layout: ttgl.constexpr = ttgl.DotOperandLayout(1, wmma_layout_packed, 16)

        a = ttgl.full([16, 64], 0x11, ttgl.uint8, a_layout)
        b = ttgl.full([64, 16], 0x22, ttgl.uint8, b_layout)
        acc = ttgl.full([16, 16], 0, ttgl.float32, wmma_layout)

        ttgl.amd.cdna5.wmma_scaled(a, None, 'e2m1', b, None, 'e2m1', acc)

    module = run_parser(kernel, *make_args(num_warps=1), target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#linear = #ttg.linear<{register = [[0, 1], [0, 2]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 0]], warp = [], block = []}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {}, instrShape = [16, 16, 64]}>
#mma1 = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {}, instrShape = [16, 16, 128]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @kernel() attributes {noinline = false} {
    %c17_i8 = arith.constant 17 : i8
    %cst = arith.constant dense<17> : tensor<16x64xi8, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>
    %c34_i8 = arith.constant 34 : i8
    %cst_0 = arith.constant dense<34> : tensor<64x16xi8, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 16}>>
    %cst_1 = arith.constant 0.000000e+00 : f32
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<16x16xf32, #mma1>
    %c127_i8 = arith.constant 127 : i8
    %cst_3 = arith.constant dense<127> : tensor<16x4xi8, #linear>
    %c127_i8_4 = arith.constant 127 : i8
    %cst_5 = arith.constant dense<127> : tensor<16x4xi8, #linear>
    %cst_6 = arith.constant 0.000000e+00 : f32
    %0 = tt.dot_scaled %cst scale %cst_3, %cst_0 scale %cst_5, %cst_2 lhs = e2m1 rhs = e2m1 {fastMath = false} : tensor<16x64xi8, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>, tensor<16x4xi8, #linear> * tensor<64x16xi8, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 16}>>, tensor<16x4xi8, #linear> -> tensor<16x16xf32, #mma1>
    tt.return
  }
}
""")


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA5])
def test_amd_wmma_scaled_scalar(target):

    @gluon.jit
    def kernel():
        wmma_layout: ttgl.constexpr = ttgl.amd.AMDWMMALayout(3, True, [], [], [16, 16, 128])
        wmma_layout_packed: ttgl.constexpr = ttgl.amd.AMDWMMALayout(3, True, [], [], [16, 16, 64])
        a_layout: ttgl.constexpr = ttgl.DotOperandLayout(0, wmma_layout_packed, 16)
        b_layout: ttgl.constexpr = ttgl.DotOperandLayout(1, wmma_layout_packed, 16)

        a = ttgl.full([16, 64], 0x11, ttgl.uint8, a_layout)
        b = ttgl.full([64, 16], 0x22, ttgl.uint8, b_layout)
        acc = ttgl.full([16, 16], 0, ttgl.float32, wmma_layout)

        # test constexpr
        ttgl.amd.cdna5.wmma_scaled(a, 0x02, 'e2m1', b, 0x01, 'e2m1', acc)

        # test scalar value
        a_scale = 0x03
        a_scale = a_scale.to(ttgl.uint8)
        b_scale = 0x04
        b_scale = b_scale.to(ttgl.uint8)
        ttgl.amd.cdna5.wmma_scaled(a, a_scale, 'e2m1', b, b_scale, 'e2m1', acc)

    module = run_parser(kernel, *make_args(num_warps=1), target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#linear = #ttg.linear<{register = [[0, 1], [0, 2]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 0]], warp = [], block = []}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {}, instrShape = [16, 16, 64]}>
#mma1 = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {}, instrShape = [16, 16, 128]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @kernel() attributes {noinline = false} {
    %c17_i8 = arith.constant 17 : i8
    %cst = arith.constant dense<17> : tensor<16x64xi8, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>
    %c34_i8 = arith.constant 34 : i8
    %cst_0 = arith.constant dense<34> : tensor<64x16xi8, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 16}>>
    %cst_1 = arith.constant 0.000000e+00 : f32
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<16x16xf32, #mma1>
    %c2_i8 = arith.constant 2 : i8
    %cst_3 = arith.constant dense<2> : tensor<16x4xi8, #linear>
    %c1_i8 = arith.constant 1 : i8
    %cst_4 = arith.constant dense<1> : tensor<16x4xi8, #linear>
    %cst_5 = arith.constant 0.000000e+00 : f32
    %0 = tt.dot_scaled %cst scale %cst_3, %cst_0 scale %cst_4, %cst_2 lhs = e2m1 rhs = e2m1 {fastMath = false} : tensor<16x64xi8, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>, tensor<16x4xi8, #linear> * tensor<64x16xi8, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 16}>>, tensor<16x4xi8, #linear> -> tensor<16x16xf32, #mma1>
    %c3_i32 = arith.constant 3 : i32
    %1 = arith.trunci %c3_i32 : i32 to i8
    %c4_i32 = arith.constant 4 : i32
    %2 = arith.trunci %c4_i32 : i32 to i8
    %3 = tt.splat %1 : i8 -> tensor<16x4xi8, #linear>
    %4 = tt.splat %2 : i8 -> tensor<16x4xi8, #linear>
    %cst_6 = arith.constant 0.000000e+00 : f32
    %5 = tt.dot_scaled %cst scale %3, %cst_0 scale %4, %cst_2 lhs = e2m1 rhs = e2m1 {fastMath = false} : tensor<16x64xi8, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>, tensor<16x4xi8, #linear> * tensor<64x16xi8, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 16}>>, tensor<16x4xi8, #linear> -> tensor<16x16xf32, #mma1>
    tt.return
  }
}
""")


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA5])
def test_amd_wmma_scaled_batched(target):

    @gluon.jit
    def kernel():
        wmma_layout: ttgl.constexpr = ttgl.amd.AMDWMMALayout(3, True, [], [], [16, 16, 128], rank=3)
        wmma_layout_packed: ttgl.constexpr = ttgl.amd.AMDWMMALayout(3, True, [], [], [16, 16, 64], rank=3)
        a_layout: ttgl.constexpr = ttgl.DotOperandLayout(0, wmma_layout_packed, 16)
        b_layout: ttgl.constexpr = ttgl.DotOperandLayout(1, wmma_layout_packed, 16)

        a = ttgl.full([4, 16, 64], 0x11, ttgl.uint8, a_layout)
        b = ttgl.full([4, 64, 16], 0x22, ttgl.uint8, b_layout)
        acc = ttgl.full([4, 16, 16], 0, ttgl.float32, wmma_layout)
        ttgl.amd.cdna5.wmma_scaled(a, 0x02, 'e2m1', b, 0x01, 'e2m1', acc)

    module = run_parser(kernel, *make_args(num_warps=1), target=target)
    ir = anonymize_ir(module.str_nodebug())
    # The scale K dim must not be broadcast with zero register bases.
    assert ("#linear = #ttg.linear<{register = [[0, 0, 1], [0, 0, 2], [2, 0, 0]], "
            "lane = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [1, 0, 0]], warp = [], block = []}>") in ir
    assert re.search(r"tt\.dot_scaled .* tensor<4x16x4xi8, #linear> \* .* tensor<4x16x4xi8, #linear> -> ", ir)


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA5])
def test_amd_wmma_scale_layout_for_multicta(target):

    @gluon.jit
    def kernel():
        a_layout: ttgl.constexpr = ttgl.DotOperandLayout(
            operand_index=0,  #
            parent=ttgl.amd.AMDWMMALayout(version=3, transposed=True, warp_bases=[[0, 1], [1, 0]],
                                          instr_shape=[16, 16, 64], cga_layout=[[0, 1], [1, 0]]),  #
            k_width=16)
        a_scale_layout: ttgl.constexpr = ttgl.amd.cdna5.get_wmma_scale_layout(a_layout, [64, 4])
        ttgl.full([64, 4], 0x02, ttgl.uint8, a_scale_layout)

        b_layout: ttgl.constexpr = ttgl.DotOperandLayout(
            operand_index=1,  #
            parent=ttgl.amd.AMDWMMALayout(version=3, transposed=True, warp_bases=[[0, 1], [1, 0]],
                                          instr_shape=[16, 16, 64], cga_layout=[[0, 1], [1, 0]]),  #
            k_width=16,
        )
        b_scale_layout: ttgl.constexpr = ttgl.amd.cdna5.get_wmma_scale_layout(b_layout, [64, 4])
        ttgl.full([64, 4], 0x01, ttgl.uint8, b_scale_layout)

    module = run_parser(kernel, *make_args(num_warps=4, num_ctas=4), target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#linear = #ttg.linear<{register = [[0, 1], [0, 2]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 0]], warp = [[0, 0], [16, 0]], block = [[0, 0], [32, 0]]}>
#linear1 = #ttg.linear<{register = [[0, 1], [0, 2]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 0]], warp = [[16, 0], [0, 0]], block = [[32, 0], [0, 0]]}>
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @kernel() attributes {noinline = false} {
    %c2_i8 = arith.constant 2 : i8
    %cst = arith.constant dense<2> : tensor<64x4xi8, #linear>
    %c1_i8 = arith.constant 1 : i8
    %cst_0 = arith.constant dense<1> : tensor<64x4xi8, #linear1>
    tt.return
  }
}
""")


@gluon.jit
def padded_shared_layout_kernel():
    shape: ttgl.constexpr = [64, 64]
    padded_shared_layout: ttgl.constexpr = ttgl.PaddedSharedLayout.with_identity_for(
        interval_padding_pairs=[[2, 1], [4, 2], [8, 4]], shape=shape, order=[1, 0])
    ttgl.allocate_shared_memory(ttgl.int32, shape, padded_shared_layout)


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA3, HIP_TARGET_CDNA4])
def test_padded_shared_layout(target):
    # This test is used to test the construction of PaddedSharedEncodingAttr in the gluon.
    module = run_parser(padded_shared_layout_kernel, target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#shared = #ttg.padded_shared<[2:+1, 4:+2, 8:+4] {order = [1, 0], shape = [64, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @padded_shared_layout_kernel() attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<64x64xi32, #shared, #smem, mutable>
    tt.return
  }
}
""")


@gluon.jit
def infer_layout_for_padded_shared_kernel():
    shape: ttgl.constexpr = [32, 4, 32]
    initial_order: ttgl.constexpr = [2, 0, 1]
    layout: ttgl.constexpr = ttgl.PaddedSharedLayout.with_identity_for(interval_padding_pairs=[[2, 1], [4, 2], [8, 4]],
                                                                       shape=shape, order=initial_order)
    smem = ttgl.allocate_shared_memory(ttgl.int32, shape, layout)

    reshaped = smem.permute((1, 0, 2))
    """
    permute is [1 0 2], which means
    old 1 to new 0
    old 0 to new 1
    old 2 to new 2
    so inverseMapping[0] = 1, inverseMapping[1] = 0, inverseMapping[2] = 2

    order in srcEnc is [2, 0, 1]
    thus the order in dstEnc are:
    newOrder[0] = inverseMapping[srcEncOrder[0]] = 2
    newOrder[1] = inverseMapping[srcEncOrder[1]] = 1
    newOrder[2] = inverseMapping[srcEncOrder[2]] = 0

    which results in the new shape of [4, 32, 32]
    """
    perm_shape: ttgl.constexpr = [4, 32, 32]
    perm_order: ttgl.constexpr = [2, 1, 0]
    ref_layout: ttgl.constexpr = ttgl.PaddedSharedLayout.with_identity_for(
        interval_padding_pairs=[[2, 1], [4, 2], [8, 4]], shape=perm_shape, order=perm_order)
    ttgl.static_assert(reshaped.type.layout == ref_layout)


@gluon.jit
def convert_padded_shared_with_multicta_kernel():
    shape: ttgl.constexpr = [512, 128]
    initial_order: ttgl.constexpr = [0, 1]
    layout: ttgl.constexpr = ttgl.PaddedSharedLayout.with_identity_for(interval_padding_pairs=[[256, 16]],
                                                                       cga_layout=[[0, 1]], shape=shape,
                                                                       order=initial_order)
    smem = ttgl.allocate_shared_memory(ttgl.int32, shape, layout)
    reshaped = smem.permute((0, 1))
    ttgl.static_assert(reshaped.layout.cga_layout[0] == ttgl.constexpr([0, 1]))


@pytest.mark.parametrize("target", ALL_TARGETS)
def test_infer_layout_for_padded_shared(target):
    # This test is used to test the conversion to gluon object PaddedSharedLayout from PaddedSharedEncodingAttr.
    # This conversion is in layoutToGluon and ttgl.permute will finally use it.
    module = run_parser(infer_layout_for_padded_shared_kernel, target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#shared = #ttg.padded_shared<[2:+1, 4:+2, 8:+4] {order = [2, 0, 1], shape = [32, 4, 32]}>
#shared1 = #ttg.padded_shared<[2:+1, 4:+2, 8:+4] {order = [2, 1, 0], shape = [4, 32, 32]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @infer_layout_for_padded_shared_kernel() attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<32x4x32xi32, #shared, #smem, mutable>
    %1 = ttg.memdesc_trans %0 {order = array<i32: 1, 0, 2>} : !ttg.memdesc<32x4x32xi32, #shared, #smem, mutable> -> !ttg.memdesc<4x32x32xi32, #shared1, #smem, mutable>
    tt.return
  }
}
""")


@pytest.mark.parametrize("target", ALL_MULTICTA_TARGETS)
def test_convert_padded_shared_with_multicta(target):
    # It is to make sure layoutToGluon() handle CGA layout correctly when
    # converting a PaddedSharedEncodingAttr to a PaddedSharedLayout object.
    run_parser(convert_padded_shared_with_multicta_kernel, *make_args(num_ctas=2), target=target)


@filecheck_test
@gluon.jit
def test_layout_zeros():
    # CHECK: #blocked = #ttg.blocked
    # CHECK: arith.constant dense<0.000000e+00> : tensor<128xf32, #blocked>
    ttgl.zeros([128], ttgl.float32, layout=ttgl.BlockedLayout([1], [32], [4], [0]))


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA3, HIP_TARGET_CDNA4])
def test_buffer_atomic_rmw(target):

    @gluon.jit
    def kernel(int32_ptr, uint32_ptr, int64_ptr, fp16_ptr, fp32_ptr):
        BLOCK: ttgl.constexpr = 1
        offsets = ttgl.arange(0, BLOCK, layout=ttgl.AutoLayout())

        val = ttgl.full([BLOCK], 1, ttgl.int32, layout=ttgl.AutoLayout())
        ttgl.amd.cdna3.buffer_atomic_max(int32_ptr, offsets, val)
        ttgl.amd.cdna3.buffer_atomic_min(int32_ptr, offsets, val)
        ttgl.amd.cdna3.buffer_atomic_and(int32_ptr, offsets, val)
        ttgl.amd.cdna3.buffer_atomic_or(int32_ptr, offsets, val)
        #value broadcast
        ttgl.amd.cdna3.buffer_atomic_xor(int32_ptr, offsets, value=1)

        # operands should be unsigned
        val = ttgl.full([BLOCK], 1, ttgl.uint32, layout=ttgl.AutoLayout())
        ttgl.amd.cdna3.buffer_atomic_max(uint32_ptr, offsets, val)
        ttgl.amd.cdna3.buffer_atomic_min(uint32_ptr, offsets, val)
        ttgl.amd.cdna3.buffer_atomic_add(uint32_ptr, offsets, val)

        val = val.cast(ttgl.int64)
        #mask broadcast
        ttgl.amd.cdna3.buffer_atomic_xchg(int64_ptr, offsets, val, mask=0)

        mask = ttgl.full([BLOCK], True, ttgl.int32, layout=ttgl.AutoLayout())
        val = ttgl.zeros([BLOCK], ttgl.float16, layout=ttgl.AutoLayout())
        ttgl.amd.cdna3.buffer_atomic_add(fp16_ptr, offsets, val, mask=mask)
        ttgl.amd.cdna3.buffer_atomic_add(fp16_ptr, offsets, val, mask=mask, scope="sys")
        ttgl.amd.cdna3.buffer_atomic_add(fp16_ptr, offsets, val, mask=mask, scope="cta", sem="relaxed")

        val = val.cast(ttgl.float32)
        ttgl.amd.cdna3.buffer_atomic_add(fp32_ptr, offsets, val, mask=mask)
        ttgl.amd.cdna3.buffer_atomic_add(fp32_ptr, offsets, val, mask=mask, scope="sys")
        ttgl.amd.cdna3.buffer_atomic_add(fp32_ptr, offsets, val, mask=mask, scope="cta", sem="relaxed")

    fp16_ptr = MockTensor(ttgl.float16)
    fp32_ptr = MockTensor(ttgl.float32)
    int_ptr = MockTensor(ttgl.int32)
    uint_ptr = MockTensor(ttgl.uint32)
    int64_ptr = MockTensor(ttgl.int64)
    module = run_parser(kernel, *make_args(int_ptr, uint_ptr, int64_ptr, fp16_ptr, fp32_ptr), target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @kernel(%arg0: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<i64> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg4: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %0 = tt.make_range {end = 1 : i32, start = 0 : i32} : tensor<1xi32, #gluon.auto_encoding>
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant dense<1> : tensor<1xi32, #gluon.auto_encoding>
    %1 = amdg.buffer_atomic_rmw max, acq_rel, gpu, %cst, %arg0[%0] : !tt.ptr<i32> -> tensor<1xi32, #gluon.auto_encoding>
    %2 = amdg.buffer_atomic_rmw min, acq_rel, gpu, %cst, %arg0[%0] : !tt.ptr<i32> -> tensor<1xi32, #gluon.auto_encoding>
    %3 = amdg.buffer_atomic_rmw and, acq_rel, gpu, %cst, %arg0[%0] : !tt.ptr<i32> -> tensor<1xi32, #gluon.auto_encoding>
    %4 = amdg.buffer_atomic_rmw or, acq_rel, gpu, %cst, %arg0[%0] : !tt.ptr<i32> -> tensor<1xi32, #gluon.auto_encoding>
    %c1_i32_0 = arith.constant 1 : i32
    %cst_1 = arith.constant dense<1> : tensor<1xi32, #gluon.auto_encoding>
    %5 = amdg.buffer_atomic_rmw xor, acq_rel, gpu, %cst_1, %arg0[%0] : !tt.ptr<i32> -> tensor<1xi32, #gluon.auto_encoding>
    %c1_i32_2 = arith.constant 1 : i32
    %cst_3 = arith.constant dense<1> : tensor<1xi32, #gluon.auto_encoding>
    %6 = amdg.buffer_atomic_rmw umax, acq_rel, gpu, %cst_3, %arg1[%0] : !tt.ptr<i32> -> tensor<1xi32, #gluon.auto_encoding>
    %7 = amdg.buffer_atomic_rmw umin, acq_rel, gpu, %cst_3, %arg1[%0] : !tt.ptr<i32> -> tensor<1xi32, #gluon.auto_encoding>
    %8 = amdg.buffer_atomic_rmw add, acq_rel, gpu, %cst_3, %arg1[%0] : !tt.ptr<i32> -> tensor<1xi32, #gluon.auto_encoding>
    %9 = arith.extui %cst_3 : tensor<1xi32, #gluon.auto_encoding> to tensor<1xi64, #gluon.auto_encoding>
    %c0_i32 = arith.constant 0 : i32
    %c0_i32_4 = arith.constant 0 : i32
    %10 = arith.cmpi ne, %c0_i32, %c0_i32_4 : i32
    %11 = tt.splat %10 : i1 -> tensor<1xi1, #gluon.auto_encoding>
    %12 = amdg.buffer_atomic_rmw exch, acq_rel, gpu, %9, %arg2[%0], %11 : !tt.ptr<i64> -> tensor<1xi64, #gluon.auto_encoding>
    %c1_i32_5 = arith.constant 1 : i32
    %cst_6 = arith.constant dense<1> : tensor<1xi32, #gluon.auto_encoding>
    %13 = tt.call @triton.experimental.gluon.language._standard.zeros__Tc1T_cfp16_cAL() : () -> tensor<1xf16, #gluon.auto_encoding>
    %c0_i32_7 = arith.constant 0 : i32
    %cst_8 = arith.constant dense<0> : tensor<1xi32, #gluon.auto_encoding>
    %14 = arith.cmpi ne, %cst_6, %cst_8 : tensor<1xi32, #gluon.auto_encoding>
    %15 = amdg.buffer_atomic_rmw fadd, acq_rel, gpu, %13, %arg3[%0], %14 : !tt.ptr<f16> -> tensor<1xf16, #gluon.auto_encoding>
    %c0_i32_9 = arith.constant 0 : i32
    %cst_10 = arith.constant dense<0> : tensor<1xi32, #gluon.auto_encoding>
    %16 = arith.cmpi ne, %cst_6, %cst_10 : tensor<1xi32, #gluon.auto_encoding>
    %17 = amdg.buffer_atomic_rmw fadd, acq_rel, sys, %13, %arg3[%0], %16 : !tt.ptr<f16> -> tensor<1xf16, #gluon.auto_encoding>
    %c0_i32_11 = arith.constant 0 : i32
    %cst_12 = arith.constant dense<0> : tensor<1xi32, #gluon.auto_encoding>
    %18 = arith.cmpi ne, %cst_6, %cst_12 : tensor<1xi32, #gluon.auto_encoding>
    %19 = amdg.buffer_atomic_rmw fadd, relaxed, cta, %13, %arg3[%0], %18 : !tt.ptr<f16> -> tensor<1xf16, #gluon.auto_encoding>
    %20 = arith.extf %13 : tensor<1xf16, #gluon.auto_encoding> to tensor<1xf32, #gluon.auto_encoding>
    %c0_i32_13 = arith.constant 0 : i32
    %cst_14 = arith.constant dense<0> : tensor<1xi32, #gluon.auto_encoding>
    %21 = arith.cmpi ne, %cst_6, %cst_14 : tensor<1xi32, #gluon.auto_encoding>
    %22 = amdg.buffer_atomic_rmw fadd, acq_rel, gpu, %20, %arg4[%0], %21 : !tt.ptr<f32> -> tensor<1xf32, #gluon.auto_encoding>
    %c0_i32_15 = arith.constant 0 : i32
    %cst_16 = arith.constant dense<0> : tensor<1xi32, #gluon.auto_encoding>
    %23 = arith.cmpi ne, %cst_6, %cst_16 : tensor<1xi32, #gluon.auto_encoding>
    %24 = amdg.buffer_atomic_rmw fadd, acq_rel, sys, %20, %arg4[%0], %23 : !tt.ptr<f32> -> tensor<1xf32, #gluon.auto_encoding>
    %c0_i32_17 = arith.constant 0 : i32
    %cst_18 = arith.constant dense<0> : tensor<1xi32, #gluon.auto_encoding>
    %25 = arith.cmpi ne, %cst_6, %cst_18 : tensor<1xi32, #gluon.auto_encoding>
    %26 = amdg.buffer_atomic_rmw fadd, relaxed, cta, %20, %arg4[%0], %25 : !tt.ptr<f32> -> tensor<1xf32, #gluon.auto_encoding>
    tt.return
  }
  tt.func private @triton.experimental.gluon.language._standard.zeros__Tc1T_cfp16_cAL() -> tensor<1xf16, #gluon.auto_encoding> attributes {noinline = false} {
    %cst = arith.constant 0.000000e+00 : f16
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<1xf16, #gluon.auto_encoding>
    tt.return %cst_0 : tensor<1xf16, #gluon.auto_encoding>
  ^bb1:  // no predecessors
    %0 = ub.poison : tensor<1xf16, #gluon.auto_encoding>
    tt.return %0 : tensor<1xf16, #gluon.auto_encoding>
  }
}
""")


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA4])
def test_buffer_atomic_rmw_bf16(target):

    @gluon.jit
    def kernel(bf16_ptr):
        offsets = ttgl.arange(0, 1, layout=ttgl.AutoLayout())
        val = ttgl.zeros([1], ttgl.bfloat16, layout=ttgl.AutoLayout())
        ttgl.amd.cdna4.buffer_atomic_add(bf16_ptr, offsets, val, mask=0)
        mask = ttgl.full([1], True, ttgl.int32, layout=ttgl.AutoLayout())
        ttgl.amd.cdna4.buffer_atomic_add(bf16_ptr, offsets, val, mask=mask, scope="sys")
        ttgl.amd.cdna4.buffer_atomic_add(bf16_ptr, offsets, val, mask=mask, scope="cta", sem="relaxed")

    bf16_ptr = MockTensor(ttgl.bfloat16)
    module = run_parser(kernel, *make_args(bf16_ptr), target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @kernel(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %0 = tt.make_range {end = 1 : i32, start = 0 : i32} : tensor<1xi32, #gluon.auto_encoding>
    %1 = tt.call @triton.experimental.gluon.language._standard.zeros__Tc1T_cbf16_cAL() : () -> tensor<1xbf16, #gluon.auto_encoding>
    %c0_i32 = arith.constant 0 : i32
    %c0_i32_0 = arith.constant 0 : i32
    %2 = arith.cmpi ne, %c0_i32, %c0_i32_0 : i32
    %3 = tt.splat %2 : i1 -> tensor<1xi1, #gluon.auto_encoding>
    %4 = amdg.buffer_atomic_rmw fadd, acq_rel, gpu, %1, %arg0[%0], %3 : !tt.ptr<bf16> -> tensor<1xbf16, #gluon.auto_encoding>
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant dense<1> : tensor<1xi32, #gluon.auto_encoding>
    %c0_i32_1 = arith.constant 0 : i32
    %cst_2 = arith.constant dense<0> : tensor<1xi32, #gluon.auto_encoding>
    %5 = arith.cmpi ne, %cst, %cst_2 : tensor<1xi32, #gluon.auto_encoding>
    %6 = amdg.buffer_atomic_rmw fadd, acq_rel, sys, %1, %arg0[%0], %5 : !tt.ptr<bf16> -> tensor<1xbf16, #gluon.auto_encoding>
    %c0_i32_3 = arith.constant 0 : i32
    %cst_4 = arith.constant dense<0> : tensor<1xi32, #gluon.auto_encoding>
    %7 = arith.cmpi ne, %cst, %cst_4 : tensor<1xi32, #gluon.auto_encoding>
    %8 = amdg.buffer_atomic_rmw fadd, relaxed, cta, %1, %arg0[%0], %7 : !tt.ptr<bf16> -> tensor<1xbf16, #gluon.auto_encoding>
    tt.return
  }
  tt.func private @triton.experimental.gluon.language._standard.zeros__Tc1T_cbf16_cAL() -> tensor<1xbf16, #gluon.auto_encoding> attributes {noinline = false} {
    %cst = arith.constant 0.000000e+00 : bf16
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<1xbf16, #gluon.auto_encoding>
    tt.return %cst_0 : tensor<1xbf16, #gluon.auto_encoding>
  ^bb1:  // no predecessors
    %0 = ub.poison : tensor<1xbf16, #gluon.auto_encoding>
    tt.return %0 : tensor<1xbf16, #gluon.auto_encoding>
  }
}
""")


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA3, HIP_TARGET_CDNA4, HIP_TARGET_CDNA5])
@pytest.mark.parametrize("allow", [None, ("valu", "salu")])
def test_amd_sched_barrier(target, allow):

    @gluon.jit
    def kernel(ALLOW: ttgl.constexpr):
        ttgl.amd.hint.sched_barrier()
        ttgl.amd.hint.sched_barrier(allow=ALLOW)

    if allow is not None:
        with pytest.raises(CompilationError, match="Unsupported instruction class"):
            run_parser(kernel, *make_args(allow), target=target)
        return

    module = run_parser(kernel, *make_args(allow), target=target)
    ir_str = anonymize_ir(module.str_nodebug())
    ir_str = re.sub(r'("ttg\.threads-per-warp"\s*=\s*)\d{2}', r'\1...', ir_str)
    expecttest.assert_expected_inline(
        ir_str, """\
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = ... : i32} {
  tt.func public @kernel() attributes {noinline = false} {
    rocdl.sched.barrier none
    rocdl.sched.barrier none
    tt.return
  }
}
""")


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA3, HIP_TARGET_CDNA4, HIP_TARGET_CDNA5])
def test_amd_sched_barrier_placement(target):

    @gluon.jit
    def kernel(X, Y, Out):
        x = ttgl.load(X)
        ttgl.amd.hint.sched_barrier()
        y = ttgl.load(Y)
        result = x + y
        ttgl.amd.hint.sched_barrier(allow=None)
        ttgl.store(Out, result)

    x = MockTensor(ttgl.float32)
    y = MockTensor(ttgl.float32)
    out = MockTensor(ttgl.float32)
    module = run_parser(kernel, *make_args(x, y, out), target=target)
    ir_str = anonymize_ir(module.str_nodebug())
    ir_str = re.sub(r'("ttg\.threads-per-warp"\s*=\s*)\d{2}', r'\1...', ir_str)
    expecttest.assert_expected_inline(
        ir_str, """\
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = ... : i32} {
  tt.func public @kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %0 = tt.load %arg0 : !tt.ptr<f32>
    rocdl.sched.barrier none
    %1 = tt.load %arg1 : !tt.ptr<f32>
    %2 = arith.addf %0, %1 : f32
    rocdl.sched.barrier none
    tt.store %arg2, %2 : !tt.ptr<f32>
    tt.return
  }
}
""")


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA3, HIP_TARGET_CDNA4, HIP_TARGET_CDNA5])
def test_amd_warp_pipeline(target):

    @gluon.jit
    def kernel():
        c0: ttgl.constexpr = 0
        one: ttgl.constexpr = 1

        # Simple loop with an explicit split point
        for i in range(c0, 10, one):
            with ttgl.amd.warp_pipeline_stage("stage0"):
                x = i + one
            with ttgl.amd.warp_pipeline_stage("stage1"):
                y = x * one
                x = y + one

    module = run_parser(kernel, *make_args(num_warps=8), target=target)
    ir_str = anonymize_ir(module.str_nodebug())
    ir_str = re.sub(r'("ttg\.threads-per-warp"\s*=\s*)\d{2}', r'\1...', ir_str)
    expecttest.assert_expected_inline(
        ir_str, """\
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "...", "ttg.threads-per-warp" = ... : i32} {
  tt.func public @kernel() attributes {noinline = false} {
    %c0_i32 = arith.constant 0 : i32
    %c10_i32 = arith.constant 10 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = arith.bitcast %c0_i32 : i32 to i32
    %1 = arith.bitcast %c10_i32 : i32 to i32
    %2 = arith.bitcast %c1_i32 : i32 to i32
    %3 = ub.poison : i32
    scf.for %arg0 = %0 to %1 step %2  : i32 {
      %c1_i32_0 = arith.constant 1 : i32
      %4 = arith.addi %arg0, %c1_i32_0 : i32
      rocdl.sched.barrier none {triton.warp_pipeline.border = "stage0"}
      %c1_i32_1 = arith.constant 1 : i32
      %5 = arith.muli %4, %c1_i32_1 : i32
      %c1_i32_2 = arith.constant 1 : i32
      %6 = arith.addi %5, %c1_i32_2 : i32
      rocdl.sched.barrier none {triton.warp_pipeline.border = "stage1"}
    }
    tt.return
  }
}
""")


@gluon.jit
def print_num_warps():
    num_warps: ttgl.constexpr = ttgl.num_warps()
    print("num_warps", num_warps)


@gluon.jit
def print_num_ctas():
    num_ctas: ttgl.constexpr = ttgl.num_ctas()
    print("num_ctas", num_ctas)


@filecheck_test
@gluon.jit
def test_get_num_warps():
    # CHECK-LABEL: test_get_num_warps
    # CHECK: tt.func private @{{.*}}print_num_warps
    # CHECK-NEXT arith.constant 4 : i32

    # CHECK: tt.func private @{{.*}}print_num_warps{{.*}}NW1
    # CHECK-NEXT arith.constant 1 : i32

    # CHECK: tt.func private @{{.*}}print_num_warps{{.*}}NW2
    # CHECK-NEXT arith.constant 2 : i32

    # CHECK: tt.func private @{{.*}}print_num_warps{{.*}}NW8
    # CHECK-NEXT arith.constant 8 : i32
    print_num_warps()
    ttgl.warp_specialize([
        (print_num_warps, ()),
        (print_num_warps, ()),
        (print_num_warps, ()),
        (print_num_warps, ()),
    ], [1, 2, 8], [24, 24, 24])


@filecheck_test
@gluon.jit
def test_num_ctas():
    # CHECK-LABEL: test_num_ctas
    # CHECK: tt.func private @{{.*}}print_num_ctas
    # CHECK-NEXT: arith.constant 1 : i32
    print_num_ctas()


def test_mismatch_shape_and_layout_rank():

    @gluon.jit
    def kernel():
        layout: ttgl.constexpr = ttgl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
        _ = ttgl.full([1, 16, 16, 1, 16], 0, ttgl.float16, layout=layout)

    with pytest.raises(CompilationError) as e:
        run_parser(kernel)

    assert "tensor shape and layout rank mismatch" in str(e.value.__cause__)


def test_tma_descriptor_layout_rank():
    tensor = MockTensor(ttgl.int32, (2, 32, 64))
    layout = ttgl.NVMMASharedLayout(128, 32, rank=2)

    with pytest.raises(AssertionError, match="layout rank must match block shape rank"):
        TensorDescriptor.from_tensor(tensor, [2, 32, 64], layout)


def test_non_scalar_loop_bounds():

    @gluon.jit
    def kernel():
        x = ttgl.full([32], 0, ttgl.int32, layout=ttgl.BlockedLayout([1], [32], [1], [0]))
        for _ in range(x, 10, 1):
            pass

    with pytest.raises(CompilationError) as e:
        run_parser(kernel)

    assert "For lower bound must be a scalar, got" in str(e.value)

    @gluon.jit
    def kernel():
        x = ttgl.full([32], 0, ttgl.int32, layout=ttgl.BlockedLayout([1], [32], [1], [0]))
        for _ in range(1, x, 1):
            pass

    with pytest.raises(CompilationError) as e:
        run_parser(kernel)

    assert "For upper bound must be a scalar, got" in str(e.value)

    @gluon.jit
    def kernel():
        x = ttgl.full([32], 0, ttgl.int32, layout=ttgl.BlockedLayout([1], [32], [1], [0]))
        for _ in range(1, 10, x):
            pass

    with pytest.raises(CompilationError) as e:
        run_parser(kernel)

    assert "For step must be a scalar, got" in str(e.value)


@gluon.jit
def amd_tdm_load_kernel(ptr):
    SHARED_LAYOUT: ttgl.constexpr = ttgl.PaddedSharedLayout.with_identity_for([[32, 4]], [16, 64], [1, 0])
    BLOCKED_LAYOUT: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])

    desc = ttgl.amd.cdna5.tdm.make_tensor_descriptor(base=ptr, shape=(32, 128), strides=(128, 1), block_shape=(16, 64),
                                                     layout=SHARED_LAYOUT)

    buffer = ttgl.allocate_shared_memory(desc.dtype, shape=desc.block_shape, layout=desc.layout)
    ttgl.amd.cdna5.tdm.async_load(desc, offsets=[0, 2], dest=buffer)

    ttgl.amd.cdna5.tdm.async_wait(0)
    buffer.load(layout=BLOCKED_LAYOUT)


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA5])
def test_amd_tdm_load(target):

    ptr = MockTensor(ttgl.float16)
    module = run_parser(amd_tdm_load_kernel, *make_args(ptr), target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [16, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @amd_tdm_load_kernel(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c32_i32 = arith.constant 32 : i32
    %c128_i32 = arith.constant 128 : i32
    %c128_i64 = arith.constant 128 : i64
    %c1_i64 = arith.constant 1 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c32_i32, %c128_i32], [%c128_i64, %c1_i64] : <f16>, <16x64xf16, #shared>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    %c0_i32 = arith.constant 0 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %2 = amdg.update_tensor_descriptor %0 add_offsets = [%c0_i32, %c2_i32] pred = %c1_i32 {clamp_bounds} : !tt.tensordesc<16x64xf16, #shared>
    %3 = amdg.async_tdm_copy_global_to_local %2 into %1 : !tt.tensordesc<16x64xf16, #shared> -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    %4 = amdg.async_tdm_wait  {num = 0 : i32}
    %5 = ttg.local_load %1 : !ttg.memdesc<16x64xf16, #shared, #smem, mutable> -> tensor<16x64xf16, #blocked>
    tt.return
  }
}
""")


@gluon.jit
def amd_host_tdm_load_kernel(desc):
    buffer = ttgl.allocate_shared_memory(desc.dtype, shape=desc.block_shape, layout=desc.layout)
    ttgl.amd.cdna5.tdm.async_load(desc, offsets=[0, 2], dest=buffer)

    ttgl.amd.cdna5.tdm.async_wait(0)
    buffer.load(layout=ttgl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0]))


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA5])
def test_amd_host_tdm_load(target):

    ptr = MockTensor(ttgl.float16, shape=(32, 128))
    layout = ttgl.PaddedSharedLayout.with_identity_for([[32, 4]], [16, 64], [1, 0])
    desc = gluon.amd.cdna5.TensorDescriptor.from_tensor(ptr, block_shape=(16, 64), layout=layout)
    module = run_parser(amd_host_tdm_load_kernel, *make_args(desc), target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [16, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @amd_host_tdm_load_kernel(%arg0: !tt.tensordesc<16x64xf16, #shared>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i64) attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    %c0_i32 = arith.constant 0 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %1 = amdg.update_tensor_descriptor %arg0 add_offsets = [%c0_i32, %c2_i32] pred = %c1_i32 {clamp_bounds} : !tt.tensordesc<16x64xf16, #shared>
    %2 = amdg.async_tdm_copy_global_to_local %1 into %0 : !tt.tensordesc<16x64xf16, #shared> -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    %3 = amdg.async_tdm_wait  {num = 0 : i32}
    %4 = ttg.local_load %0 : !ttg.memdesc<16x64xf16, #shared, #smem, mutable> -> tensor<16x64xf16, #blocked>
    tt.return
  }
}
""")


@gluon.jit
def amd_tdm_store_kernel(ptr):
    SHARED_LAYOUT: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    BLOCKED_LAYOUT: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])

    desc = ttgl.amd.cdna5.tdm.make_tensor_descriptor(base=ptr, shape=(32, 128), strides=(128, 1), block_shape=(16, 64),
                                                     layout=SHARED_LAYOUT)

    value = ttgl.full([16, 64], 1.0, ttgl.float16, layout=BLOCKED_LAYOUT)
    buffer = ttgl.allocate_shared_memory(desc.dtype, desc.block_shape, desc.layout, value)

    ttgl.amd.cdna5.tdm.async_store(desc, offsets=[0, 2], src=buffer)
    ttgl.amd.cdna5.tdm.async_wait(0)


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA5])
def test_amd_tdm_store(target):

    ptr = MockTensor(ttgl.float16)
    module = run_parser(amd_tdm_store_kernel, *make_args(ptr), target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @amd_tdm_store_kernel(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c32_i32 = arith.constant 32 : i32
    %c128_i32 = arith.constant 128 : i32
    %c128_i64 = arith.constant 128 : i64
    %c1_i64 = arith.constant 1 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c32_i32, %c128_i32], [%c128_i64, %c1_i64] : <f16>, <16x64xf16, #shared>
    %cst = arith.constant 1.000000e+00 : f16
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<16x64xf16, #blocked>
    %1 = ttg.local_alloc %cst_0 : (tensor<16x64xf16, #blocked>) -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    %c0_i32 = arith.constant 0 : i32
    %c2_i32 = arith.constant 2 : i32
    %2 = amdg.update_tensor_descriptor %0 add_offsets = [%c0_i32, %c2_i32] {clamp_bounds} : !tt.tensordesc<16x64xf16, #shared>
    %3 = amdg.async_tdm_copy_local_to_global %2 from %1 : !ttg.memdesc<16x64xf16, #shared, #smem, mutable> -> !tt.tensordesc<16x64xf16, #shared>
    %4 = amdg.async_tdm_wait  {num = 0 : i32}
    tt.return
  }
}
""")


@gluon.jit
def amd_tdm_gather_kernel(ptr):
    num_warps: ttgl.constexpr = ttgl.num_warps()
    NUM_INDICES: ttgl.constexpr = 16
    SHARED_LAYOUT: ttgl.constexpr = ttgl.PaddedSharedLayout.with_identity_for([[32, 4]], [16, 64], [1, 0])
    BLOCKED_LAYOUT: ttgl.constexpr = ttgl.BlockedLayout([NUM_INDICES, 1], [1, 32], [1, num_warps], [1, 0])
    ROW_IDX_LAYOUT: ttgl.constexpr = ttgl.SliceLayout(1, BLOCKED_LAYOUT)

    desc = ttgl.amd.cdna5.tdm.make_tensor_descriptor(base=ptr, shape=(32, 128), strides=(128, 1), block_shape=(16, 64),
                                                     layout=SHARED_LAYOUT)

    row_indices = ttgl.arange(0, NUM_INDICES, layout=ROW_IDX_LAYOUT)
    buffer = ttgl.allocate_shared_memory(desc.dtype, shape=desc.block_shape, layout=desc.layout)
    ttgl.amd.cdna5.tdm.async_gather(desc, src_row_indices=row_indices, dst=buffer)

    ttgl.amd.cdna5.tdm.async_wait(0)
    buffer.load(layout=BLOCKED_LAYOUT)


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA5])
def test_amd_tdm_gather(target):

    ptr = MockTensor(ttgl.float16)
    module = run_parser(amd_tdm_gather_kernel, *make_args(ptr), target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#shared = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [16, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @amd_tdm_gather_kernel(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c32_i32 = arith.constant 32 : i32
    %c128_i32 = arith.constant 128 : i32
    %c128_i64 = arith.constant 128 : i64
    %c1_i64 = arith.constant 1 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c32_i32, %c128_i32], [%c128_i64, %c1_i64] : <f16>, <16x64xf16, #shared>
    %1 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %2 = ttg.local_alloc : () -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    %3 = amdg.async_tdm_gather %0[%1] to %2 : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked}>>, !ttg.memdesc<16x64xf16, #shared, #smem, mutable> -> !tt.tensordesc<16x64xf16, #shared>
    %4 = amdg.async_tdm_wait  {num = 0 : i32}
    %5 = ttg.local_load %2 : !ttg.memdesc<16x64xf16, #shared, #smem, mutable> -> tensor<16x64xf16, #blocked>
    tt.return
  }
}
""")


@gluon.jit
def amd_tdm_scatter_kernel(ptr):
    num_warps: ttgl.constexpr = ttgl.num_warps()
    NUM_INDICES: ttgl.constexpr = 16
    SHARED_LAYOUT: ttgl.constexpr = ttgl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    BLOCKED_LAYOUT: ttgl.constexpr = ttgl.BlockedLayout([NUM_INDICES, 1], [1, 32], [1, num_warps], [1, 0])
    ROW_IDX_LAYOUT: ttgl.constexpr = ttgl.SliceLayout(1, BLOCKED_LAYOUT)

    desc = ttgl.amd.cdna5.tdm.make_tensor_descriptor(base=ptr, shape=(32, 128), strides=(128, 1), block_shape=(16, 64),
                                                     layout=SHARED_LAYOUT)

    value = ttgl.full([16, 64], 1.0, ttgl.float16, layout=BLOCKED_LAYOUT)
    buffer = ttgl.allocate_shared_memory(desc.dtype, desc.block_shape, desc.layout, value)

    row_indices = ttgl.arange(0, NUM_INDICES, layout=ROW_IDX_LAYOUT)
    ttgl.amd.cdna5.tdm.async_scatter(desc, dst_row_indices=row_indices, src=buffer)
    ttgl.amd.cdna5.tdm.async_wait(0)


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA5])
def test_amd_tdm_scatter(target):

    ptr = MockTensor(ttgl.float16)
    module = run_parser(amd_tdm_scatter_kernel, *make_args(ptr), target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @amd_tdm_scatter_kernel(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c32_i32 = arith.constant 32 : i32
    %c128_i32 = arith.constant 128 : i32
    %c128_i64 = arith.constant 128 : i64
    %c1_i64 = arith.constant 1 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c32_i32, %c128_i32], [%c128_i64, %c1_i64] : <f16>, <16x64xf16, #shared>
    %cst = arith.constant 1.000000e+00 : f16
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<16x64xf16, #blocked>
    %1 = ttg.local_alloc %cst_0 : (tensor<16x64xf16, #blocked>) -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %3 = amdg.async_tdm_scatter %0[%2] from %1 : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked}>>, !ttg.memdesc<16x64xf16, #shared, #smem, mutable> -> !tt.tensordesc<16x64xf16, #shared>
    %4 = amdg.async_tdm_wait  {num = 0 : i32}
    tt.return
  }
}
""")


@gluon.jit
def amd_cdna5_scope_cache_policy_kernel(ptr):
    num_warps: ttgl.constexpr = ttgl.num_warps()
    blocked: ttgl.constexpr = ttgl.BlockedLayout([16, 1], [1, 32], [1, num_warps], [1, 0])
    shared: ttgl.constexpr = ttgl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    policy: ttgl.constexpr = ttgl.amd.cdna5.CachePolicy(temporal="high")
    rows = ttgl.arange(0, 16, layout=ttgl.SliceLayout(1, blocked))
    cols = ttgl.arange(0, 64, layout=ttgl.SliceLayout(0, blocked))
    offsets = rows[:, None] * 64 + cols[None, :]
    smem = ttgl.allocate_shared_memory(ptr.dtype.element_ty, [16, 64], shared)

    # CHECK: ttg.async_copy_global_to_local {{.*}} {cachePolicy = #amdg.cache_policy_gfx12<temporal = high>}
    cdna5_async_copy.global_to_shared(smem, ptr + offsets, cache_policy=policy)
    # CHECK: amdg.async_copy_local_to_global {{.*}} cachePolicy = #amdg.cache_policy_gfx12<temporal = none> {scope = 1 : i32}
    cdna5_async_copy.shared_to_global(ptr + offsets, smem, scope="gpu",
                                      cache_policy=ttgl.amd.cdna5.CachePolicy(temporal="none"))

    desc = ttgl.amd.cdna5.tdm.make_tensor_descriptor(base=ptr, shape=(32, 128), strides=(128, 1), block_shape=(16, 64),
                                                     layout=shared)
    # CHECK: amdg.async_tdm_copy_global_to_local {{.*}} {cachePolicy = #amdg.cache_policy_gfx12<temporal = high>, scope = 3 : i32}
    ttgl.amd.cdna5.tdm.async_load(desc, [0, 0], smem, scope="sys", cache_policy=policy)
    # CHECK: amdg.async_tdm_fused_copy_global_to_local {{.*}} {cachePolicy = #amdg.cache_policy_gfx12<temporal = high>, scope = 1 : i32, warp_used_hints = array<i32: 3, 12>}
    smem2 = ttgl.allocate_shared_memory(ptr.dtype.element_ty, [16, 64], shared)
    ttgl.amd.cdna5.tdm.async_load_fused([(desc, smem, 3), (desc, smem2, 12)], scope="gpu", cache_policy=policy)
    # CHECK: amdg.async_tdm_copy_local_to_global {{.*}} {scope = 1 : i32}
    ttgl.amd.cdna5.tdm.async_store(desc, [0, 0], smem, scope="gpu")
    # CHECK: amdg.async_tdm_gather {{.*}} {cachePolicy = #amdg.cache_policy_gfx12<temporal = last_use>}
    ttgl.amd.cdna5.tdm.async_gather(desc, rows, smem, cache_policy=ttgl.amd.cdna5.CachePolicy(temporal="last_use"))
    # CHECK: amdg.async_tdm_scatter {{.*}} {cachePolicy = #amdg.cache_policy_gfx12<temporal = high>, scope = 3 : i32}
    ttgl.amd.cdna5.tdm.async_scatter(desc, rows, smem, scope="sys", cache_policy=policy)
    ttgl.amd.cdna5.tdm.async_wait(0)


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA5])
def test_amd_cdna5_scope_cache_policy(target):
    ptr = MockTensor(ttgl.float16)
    run_filecheck_test(amd_cdna5_scope_cache_policy_kernel, *make_args(ptr), target=target)


@gluon.jit
def amd_tdm_cache_modifier_and_scope_kernel(ptr):
    shared: ttgl.constexpr = ttgl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    desc = ttgl.amd.cdna5.tdm.make_tensor_descriptor(base=ptr, shape=(32, 128), strides=(128, 1), block_shape=(16, 64),
                                                     layout=shared)
    smem = ttgl.allocate_shared_memory(desc.dtype, desc.block_shape, desc.layout)
    ttgl.amd.cdna5.tdm.async_load(desc, [0, 0], smem, cache_modifier=".cg", scope="gpu")


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA5])
def test_amd_tdm_cache_modifier_and_scope(target):
    ptr = MockTensor(ttgl.float16)
    with pytest.raises(CompilationError) as e:
        run_parser(amd_tdm_cache_modifier_and_scope_kernel, *make_args(ptr), target)
    assert "cache_modifier can't be combined with cache_policy or scope" in str(e.value.__cause__)


@gluon.jit
def amd_tdm_load_pred_kernel(ptr, n):
    layout: ttgl.constexpr = ttgl.PaddedSharedLayout.with_identity_for([[32, 4]], [64, 64], [1, 0])
    desc = ttgl.amd.cdna5.tdm.make_tensor_descriptor(base=ptr, shape=(64, 64), strides=(64, 1), block_shape=(64, 64),
                                                     layout=layout)
    buffer = ttgl.allocate_shared_memory(desc.dtype, shape=desc.block_shape, layout=desc.layout)
    ttgl.amd.cdna5.tdm.async_load(desc, offsets=[0, 2], dest=buffer, pred=False)
    ttgl.amd.cdna5.tdm.async_load(desc, offsets=[0, 2], dest=buffer, pred=True)
    ttgl.amd.cdna5.tdm.async_load(desc, offsets=[0, 2], dest=buffer, pred=n < 64)
    ttgl.amd.cdna5.tdm.async_load(desc, offsets=[0, 2], dest=buffer, pred=n & 1)


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA5])
def test_amd_tdm_load_pred(target):

    ptr = MockTensor(ttgl.float16)
    module = run_parser(amd_tdm_load_pred_kernel, *make_args(ptr, 32), target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#shared = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [64, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @amd_tdm_load_pred_kernel(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c64_i32 = arith.constant 64 : i32
    %c64_i32_0 = arith.constant 64 : i32
    %c64_i64 = arith.constant 64 : i64
    %c1_i64 = arith.constant 1 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c64_i32, %c64_i32_0], [%c64_i64, %c1_i64] : <f16>, <64x64xf16, #shared>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    %c0_i32 = arith.constant 0 : i32
    %c2_i32 = arith.constant 2 : i32
    %c0_i32_1 = arith.constant 0 : i32
    %2 = amdg.update_tensor_descriptor %0 add_offsets = [%c0_i32, %c2_i32] pred = %c0_i32_1 {clamp_bounds} : !tt.tensordesc<64x64xf16, #shared>
    %3 = amdg.async_tdm_copy_global_to_local %2 into %1 : !tt.tensordesc<64x64xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    %c0_i32_2 = arith.constant 0 : i32
    %c2_i32_3 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %4 = amdg.update_tensor_descriptor %0 add_offsets = [%c0_i32_2, %c2_i32_3] pred = %c1_i32 {clamp_bounds} : !tt.tensordesc<64x64xf16, #shared>
    %5 = amdg.async_tdm_copy_global_to_local %4 into %1 : !tt.tensordesc<64x64xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    %c64_i32_4 = arith.constant 64 : i32
    %6 = arith.cmpi slt, %arg1, %c64_i32_4 : i32
    %c0_i32_5 = arith.constant 0 : i32
    %c2_i32_6 = arith.constant 2 : i32
    %7 = arith.extui %6 : i1 to i32
    %8 = amdg.update_tensor_descriptor %0 add_offsets = [%c0_i32_5, %c2_i32_6] pred = %7 {clamp_bounds} : !tt.tensordesc<64x64xf16, #shared>
    %9 = amdg.async_tdm_copy_global_to_local %8 into %1 : !tt.tensordesc<64x64xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    %c1_i32_7 = arith.constant 1 : i32
    %10 = arith.andi %arg1, %c1_i32_7 : i32
    %c0_i32_8 = arith.constant 0 : i32
    %c2_i32_9 = arith.constant 2 : i32
    %11 = amdg.update_tensor_descriptor %0 add_offsets = [%c0_i32_8, %c2_i32_9] pred = %10 {clamp_bounds} : !tt.tensordesc<64x64xf16, #shared>
    %12 = amdg.async_tdm_copy_global_to_local %11 into %1 : !tt.tensordesc<64x64xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    tt.return
  }
}
""")


@gluon.jit
def amd_mbarrier_kernel():
    bar = ttgl.allocate_shared_memory(ttgl.int64, [1], cdna5_mbarrier.MBarrierLayout())
    cdna5_mbarrier.init(bar, count=2)
    prior_phase = cdna5_mbarrier.arrive(bar)
    cdna5_mbarrier.wait(bar, prior_phase)


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA5])
def test_amd_mbarrier(target):
    mod = run_parser(amd_mbarrier_kernel, target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @amd_mbarrier_kernel() attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    amdg.init_barrier %0, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %1 = amdg.arrive_barrier %0, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> i32
    amdg.wait_barrier %0, %1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }
}
""")


@gluon.jit
def amd_async_copy_mbarrier_kernel(ptr):
    bar = ttgl.allocate_shared_memory(ttgl.int64, [1], cdna5_mbarrier.MBarrierLayout())
    cdna5_async_copy.mbarrier_arrive(bar)


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA5])
def test_amd_async_copy_mbarrier(target):
    ptr = MockTensor(ttgl.float16)
    mod = run_parser(amd_async_copy_mbarrier_kernel, *make_args(ptr), target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @amd_async_copy_mbarrier_kernel(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    amdg.async_copy_mbarrier_arrive %0 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }
}
""")


@gluon.jit
def amd_tdm_load_mbarrier_kernel(ptr):
    SHARED_LAYOUT: ttgl.constexpr = ttgl.PaddedSharedLayout.with_identity_for([[32, 4]], [16, 64], [1, 0])
    BLOCKED_LAYOUT: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])

    desc = ttgl.amd.cdna5.tdm.make_tensor_descriptor(base=ptr, shape=(32, 128), strides=(128, 1), block_shape=(16, 64),
                                                     layout=SHARED_LAYOUT)

    bar = ttgl.allocate_shared_memory(ttgl.int64, [1], cdna5_mbarrier.MBarrierLayout())
    buffer = ttgl.allocate_shared_memory(desc.dtype, shape=desc.block_shape, layout=desc.layout)
    cdna5_mbarrier.init(bar, count=1)
    ttgl.amd.cdna5.tdm.async_load(desc, offsets=[0, 2], dest=buffer, mbarrier=bar)
    buffer.load(layout=BLOCKED_LAYOUT)


@gluon.jit
def amd_cluster_barrier_arrive_kernel():
    cdna5_cluster.arrive()


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA5])
def test_amd_cluster_barrier_arrive(target):
    mod = run_parser(amd_cluster_barrier_arrive_kernel, *make_args(num_ctas=2), target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @amd_cluster_barrier_arrive_kernel() attributes {noinline = false} {
    amdg.cluster_barrier_arrive
    tt.return
  }
}
""")


@gluon.jit
def amd_cluster_barrier_wait_kernel():
    cdna5_cluster.wait()


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA5])
def test_amd_cluster_barrier_wait(target):
    mod = run_parser(amd_cluster_barrier_wait_kernel, *make_args(num_ctas=2), target=target)
    expecttest.assert_expected_inline(
        anonymize_ir(mod.str_nodebug()), """\
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @amd_cluster_barrier_wait_kernel() attributes {noinline = false} {
    amdg.cluster_barrier_wait
    tt.return
  }
}
""")


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA5])
def test_amd_tdm_load_mbarrier(target):

    ptr = MockTensor(ttgl.float16)
    module = run_parser(amd_tdm_load_mbarrier_kernel, *make_args(ptr), target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [16, 64]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @amd_tdm_load_mbarrier_kernel(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c32_i32 = arith.constant 32 : i32
    %c128_i32 = arith.constant 128 : i32
    %c128_i64 = arith.constant 128 : i64
    %c1_i64 = arith.constant 1 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c32_i32, %c128_i32], [%c128_i64, %c1_i64] : <f16>, <16x64xf16, #shared>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %2 = ttg.local_alloc : () -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    amdg.init_barrier %1, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %c0_i32 = arith.constant 0 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %3 = amdg.update_tensor_descriptor %0 add_offsets = [%c0_i32, %c2_i32] pred = %c1_i32 {clamp_bounds} : !tt.tensordesc<16x64xf16, #shared>
    %4 = amdg.async_tdm_copy_global_to_local %3 into %2, barrier = %1 : !tt.tensordesc<16x64xf16, #shared>, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    %5 = ttg.local_load %2 : !ttg.memdesc<16x64xf16, #shared, #smem, mutable> -> tensor<16x64xf16, #blocked>
    tt.return
  }
}
""")


@pytest.mark.parametrize("target", [BLACKWELL_TARGET, HOPPER_TARGET])
def test_nv_tma_descriptor_load_kernel(target):

    @gluon.jit
    def nv_tma_descriptor_load_kernel(input_ptr):
        XBLOCK: ttgl.constexpr = 128
        smem_layout: ttgl.constexpr = ttgl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=32, rank=2)
        input_desc = tma.make_tensor_descriptor(
            input_ptr,
            shape=[XBLOCK, XBLOCK],
            strides=[XBLOCK, 1],
            block_shape=[XBLOCK, XBLOCK],
            layout=smem_layout,
        )
        smem = ttgl.allocate_shared_memory(ttgl.float32, [XBLOCK, XBLOCK], smem_layout)
        bar = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar, count=1)
        mbarrier.expect(bar, XBLOCK * XBLOCK * ttgl.float32.primitive_bitwidth // 8)
        tma.async_load(input_desc, [0, 0], bar, smem)

    ptr = MockTensor(ttgl.float32)
    module = run_parser(nv_tma_descriptor_load_kernel, *make_args(ptr), target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @nv_tma_descriptor_load_kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c128_i32 = arith.constant 128 : i32
    %c128_i32_0 = arith.constant 128 : i32
    %c128_i64 = arith.constant 128 : i64
    %c1_i64 = arith.constant 1 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c128_i32, %c128_i32_0], [%c128_i64, %c1_i64] : <f32>, <128x128xf32, #shared>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<128x128xf32, #shared, #smem, mutable>
    %2 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %2, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %true = arith.constant true
    ttng.barrier_expect %2, 65536, %true : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %c0_i32 = arith.constant 0 : i32
    %c0_i32_1 = arith.constant 0 : i32
    %true_2 = arith.constant true
    ttng.async_tma_copy_global_to_local %0[%c0_i32, %c0_i32_1] %1, %2, %true_2 : !tt.tensordesc<128x128xf32, #shared>, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<128x128xf32, #shared, #smem, mutable>
    tt.return
  }
}
""")


@pytest.mark.parametrize("target", [BLACKWELL_TARGET, HOPPER_TARGET])
def test_nv_tma_descriptor_store_kernel(target):

    @gluon.jit
    def nv_tma_descriptor_store_kernel(input_ptr):
        XBLOCK: ttgl.constexpr = 128
        smem_layout: ttgl.constexpr = ttgl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=32, rank=2)
        input_desc = tma.make_tensor_descriptor(
            input_ptr,
            shape=[XBLOCK, XBLOCK],
            strides=[XBLOCK, 1],
            block_shape=[XBLOCK, XBLOCK],
            layout=smem_layout,
        )
        smem = ttgl.allocate_shared_memory(ttgl.float32, [XBLOCK, XBLOCK], smem_layout)
        tma.async_store(input_desc, [0, 0], smem)
        tma.store_wait(0, deps=[smem])
        tma.store_wait(0, read_only=True, deps=[smem])

    ptr = MockTensor(ttgl.float32)
    module = run_parser(nv_tma_descriptor_store_kernel, *make_args(ptr), target)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @nv_tma_descriptor_store_kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c128_i32 = arith.constant 128 : i32
    %c128_i32_0 = arith.constant 128 : i32
    %c128_i64 = arith.constant 128 : i64
    %c1_i64 = arith.constant 1 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c128_i32, %c128_i32_0], [%c128_i64, %c1_i64] : <f32>, <128x128xf32, #shared>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<128x128xf32, #shared, #smem, mutable>
    %c0_i32 = arith.constant 0 : i32
    %c0_i32_1 = arith.constant 0 : i32
    ttng.async_tma_copy_local_to_global %0[%c0_i32, %c0_i32_1] %1 : !tt.tensordesc<128x128xf32, #shared>, !ttg.memdesc<128x128xf32, #shared, #smem, mutable>
    ttng.async_tma_store_wait {pendings = 0 : i32, read_only} deps %1 : !ttg.memdesc<128x128xf32, #shared, #smem, mutable>
    ttng.async_tma_store_wait {pendings = 0 : i32, read_only} deps %1 : !ttg.memdesc<128x128xf32, #shared, #smem, mutable>
    tt.return
  }
}
""")


@pytest.mark.parametrize("target", [BLACKWELL_TARGET, HOPPER_TARGET])
@pytest.mark.parametrize(("op_name", "kind"), [
    ("async_atomic_add", "add"),
    ("async_atomic_min", "min"),
    ("async_atomic_max", "max"),
    ("async_atomic_and", "and"),
    ("async_atomic_or", "or"),
    ("async_atomic_xor", "xor"),
])
def test_nv_tma_descriptor_reduce_kernel(target, op_name, kind):

    @gluon.jit
    def nv_tma_descriptor_reduce_kernel(input_ptr, OP_NAME: ttgl.constexpr):
        XBLOCK: ttgl.constexpr = 128
        smem_layout: ttgl.constexpr = ttgl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=32, rank=2)
        input_desc = tma.make_tensor_descriptor(
            input_ptr,
            shape=[XBLOCK, XBLOCK],
            strides=[XBLOCK, 1],
            block_shape=[XBLOCK, XBLOCK],
            layout=smem_layout,
        )
        smem = ttgl.allocate_shared_memory(ttgl.int32, [XBLOCK, XBLOCK], smem_layout)
        if OP_NAME == "async_atomic_add":
            tma.async_atomic_add(input_desc, [0, 0], smem)
        elif OP_NAME == "async_atomic_min":
            tma.async_atomic_min(input_desc, [0, 0], smem)
        elif OP_NAME == "async_atomic_max":
            tma.async_atomic_max(input_desc, [0, 0], smem)
        elif OP_NAME == "async_atomic_and":
            tma.async_atomic_and(input_desc, [0, 0], smem)
        elif OP_NAME == "async_atomic_or":
            tma.async_atomic_or(input_desc, [0, 0], smem)
        elif OP_NAME == "async_atomic_xor":
            tma.async_atomic_xor(input_desc, [0, 0], smem)
        tma.store_wait(0, deps=[smem])

    ptr = MockTensor(ttgl.int32)
    module = run_parser(nv_tma_descriptor_reduce_kernel, *make_args(ptr, op_name), target)
    ttgir = anonymize_ir(module.str_nodebug())
    assert f"ttng.async_tma_reduce {kind}," in ttgir
    assert "ttng.async_tma_copy_local_to_global" not in ttgir


@filecheck_test
def tmem_constexpr():
    tmem_shape: ttgl.constexpr = (64, 64)
    bitwidth: ttgl.constexpr = 32
    tmem_layout: ttgl.constexpr = TensorMemoryLayout(tmem_shape, col_stride=32 // bitwidth)

    # CHECK-NOT: constexpr
    anchor_noinline(tmem_layout)


def test_auto_layout_convert_store_val():

    @gluon.jit
    def kernel(out_ptr,  #
               XBLOCK: ttgl.constexpr, YBLOCK: ttgl.constexpr):
        blocked: ttgl.constexpr = ttgl.BlockedLayout([1, 4], [32, 1], [2, 2], [1, 0])
        indices_x = ttgl.arange(0, XBLOCK)
        indices_y = ttgl.arange(0, YBLOCK)
        out_offsets = indices_x[:, None] + indices_y[None, :]
        mask = (indices_x[:, None] < 100) & (indices_y[None, :] < 200)
        out_ptrs = ttgl.set_auto_layout(out_ptr + out_offsets, blocked)
        value = ttgl.full([XBLOCK, YBLOCK], 0, dtype=ttgl.float32, layout=ttgl.AutoLayout())
        ttgl.store(out_ptrs, value, mask=mask)

    XBLOCK = 128
    YBLOCK = 256
    output = MockTensor(ttgl.float32)
    module = run_parser(kernel, *make_args(output, XBLOCK, YBLOCK))
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [2, 2], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #gluon.auto_encoding>
    %1 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #gluon.auto_encoding>
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<128xi32, #gluon.auto_encoding> -> tensor<128x1xi32, #gluon.auto_encoding>
    %3 = tt.expand_dims %1 {axis = 0 : i32} : tensor<256xi32, #gluon.auto_encoding> -> tensor<1x256xi32, #gluon.auto_encoding>
    %4 = tt.broadcast %2 : tensor<128x1xi32, #gluon.auto_encoding> -> tensor<128x256xi32, #gluon.auto_encoding>
    %5 = tt.broadcast %3 : tensor<1x256xi32, #gluon.auto_encoding> -> tensor<128x256xi32, #gluon.auto_encoding>
    %6 = arith.addi %4, %5 : tensor<128x256xi32, #gluon.auto_encoding>
    %7 = tt.expand_dims %0 {axis = 1 : i32} : tensor<128xi32, #gluon.auto_encoding> -> tensor<128x1xi32, #gluon.auto_encoding>
    %c100_i32 = arith.constant 100 : i32
    %cst = arith.constant dense<100> : tensor<128x1xi32, #gluon.auto_encoding>
    %8 = arith.cmpi slt, %7, %cst : tensor<128x1xi32, #gluon.auto_encoding>
    %9 = tt.expand_dims %1 {axis = 0 : i32} : tensor<256xi32, #gluon.auto_encoding> -> tensor<1x256xi32, #gluon.auto_encoding>
    %c200_i32 = arith.constant 200 : i32
    %cst_0 = arith.constant dense<200> : tensor<1x256xi32, #gluon.auto_encoding>
    %10 = arith.cmpi slt, %9, %cst_0 : tensor<1x256xi32, #gluon.auto_encoding>
    %11 = tt.broadcast %8 : tensor<128x1xi1, #gluon.auto_encoding> -> tensor<128x256xi1, #gluon.auto_encoding>
    %12 = tt.broadcast %10 : tensor<1x256xi1, #gluon.auto_encoding> -> tensor<128x256xi1, #gluon.auto_encoding>
    %13 = arith.andi %11, %12 : tensor<128x256xi1, #gluon.auto_encoding>
    %14 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x256x!tt.ptr<f32>, #gluon.auto_encoding>
    %15 = tt.addptr %14, %6 : tensor<128x256x!tt.ptr<f32>, #gluon.auto_encoding>, tensor<128x256xi32, #gluon.auto_encoding>
    %16 = gluon.set_auto_layout %15 : tensor<128x256x!tt.ptr<f32>, #gluon.auto_encoding> -> tensor<128x256x!tt.ptr<f32>, #blocked>
    %cst_1 = arith.constant 0.000000e+00 : f32
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<128x256xf32, #gluon.auto_encoding>
    %17 = gluon.set_auto_layout %cst_2 : tensor<128x256xf32, #gluon.auto_encoding> -> tensor<128x256xf32, #blocked>
    %18 = gluon.set_auto_layout %13 : tensor<128x256xi1, #gluon.auto_encoding> -> tensor<128x256xi1, #blocked>
    tt.store %16, %17, %18 : tensor<128x256x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
""")


def test_auto_layout_convert_store_ptr():

    @gluon.jit
    def kernel(out_ptr,  #
               XBLOCK: ttgl.constexpr, YBLOCK: ttgl.constexpr):
        blocked: ttgl.constexpr = ttgl.BlockedLayout([1, 4], [32, 1], [2, 2], [1, 0])
        indices_x = ttgl.arange(0, XBLOCK)
        indices_y = ttgl.arange(0, YBLOCK)
        out_offsets = indices_x[:, None] + indices_y[None, :]
        mask = (indices_x[:, None] < 100) & (indices_y[None, :] < 200)
        value = ttgl.full([XBLOCK, YBLOCK], 0, dtype=ttgl.float32, layout=blocked)
        ttgl.store(out_ptr + out_offsets, value, mask=mask)

    XBLOCK = 128
    YBLOCK = 256
    output = MockTensor(ttgl.float32)
    module = run_parser(kernel, *make_args(output, XBLOCK, YBLOCK))
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [2, 2], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #gluon.auto_encoding>
    %1 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #gluon.auto_encoding>
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<128xi32, #gluon.auto_encoding> -> tensor<128x1xi32, #gluon.auto_encoding>
    %3 = tt.expand_dims %1 {axis = 0 : i32} : tensor<256xi32, #gluon.auto_encoding> -> tensor<1x256xi32, #gluon.auto_encoding>
    %4 = tt.broadcast %2 : tensor<128x1xi32, #gluon.auto_encoding> -> tensor<128x256xi32, #gluon.auto_encoding>
    %5 = tt.broadcast %3 : tensor<1x256xi32, #gluon.auto_encoding> -> tensor<128x256xi32, #gluon.auto_encoding>
    %6 = arith.addi %4, %5 : tensor<128x256xi32, #gluon.auto_encoding>
    %7 = tt.expand_dims %0 {axis = 1 : i32} : tensor<128xi32, #gluon.auto_encoding> -> tensor<128x1xi32, #gluon.auto_encoding>
    %c100_i32 = arith.constant 100 : i32
    %cst = arith.constant dense<100> : tensor<128x1xi32, #gluon.auto_encoding>
    %8 = arith.cmpi slt, %7, %cst : tensor<128x1xi32, #gluon.auto_encoding>
    %9 = tt.expand_dims %1 {axis = 0 : i32} : tensor<256xi32, #gluon.auto_encoding> -> tensor<1x256xi32, #gluon.auto_encoding>
    %c200_i32 = arith.constant 200 : i32
    %cst_0 = arith.constant dense<200> : tensor<1x256xi32, #gluon.auto_encoding>
    %10 = arith.cmpi slt, %9, %cst_0 : tensor<1x256xi32, #gluon.auto_encoding>
    %11 = tt.broadcast %8 : tensor<128x1xi1, #gluon.auto_encoding> -> tensor<128x256xi1, #gluon.auto_encoding>
    %12 = tt.broadcast %10 : tensor<1x256xi1, #gluon.auto_encoding> -> tensor<128x256xi1, #gluon.auto_encoding>
    %13 = arith.andi %11, %12 : tensor<128x256xi1, #gluon.auto_encoding>
    %cst_1 = arith.constant 0.000000e+00 : f32
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<128x256xf32, #blocked>
    %14 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x256x!tt.ptr<f32>, #gluon.auto_encoding>
    %15 = tt.addptr %14, %6 : tensor<128x256x!tt.ptr<f32>, #gluon.auto_encoding>, tensor<128x256xi32, #gluon.auto_encoding>
    %16 = gluon.set_auto_layout %15 : tensor<128x256x!tt.ptr<f32>, #gluon.auto_encoding> -> tensor<128x256x!tt.ptr<f32>, #blocked>
    %17 = gluon.set_auto_layout %13 : tensor<128x256xi1, #gluon.auto_encoding> -> tensor<128x256xi1, #blocked>
    tt.store %16, %cst_2, %17 : tensor<128x256x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
""")


def test_compute_efficient_padded_shared_layout_op_a_fp16():

    @gluon.jit
    def kernel():
        mfma_layout: ttgl.constexpr = ttgl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, 32], transposed=True,
                                                             warps_per_cta=[2, 2])
        dot_op_a: ttgl.constexpr = ttgl.DotOperandLayout(operand_index=0, parent=mfma_layout, k_width=8)
        shared_a: ttgl.constexpr = ttgl.amd.cdna4.compute_efficient_padded_shared_layout(
            dot_op_a, [128, 64], ttgl.float16)
        ttgl.allocate_shared_memory(ttgl.float16, [128, 64], shared_a)

    module = run_parser(kernel, *make_args(num_warps=4), target=HIP_TARGET_CDNA4)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#shared = #ttg.padded_shared<[512:+16] {offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [16, 0], [32, 0], [64, 0], [1, 0], [2, 0], [4, 0], [8, 0]], block = []}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @kernel() attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    tt.return
  }
}
""")


def test_compute_efficient_padded_shared_layout_op_b_fp8():

    @gluon.jit
    def kernel():
        mfma_layout: ttgl.constexpr = ttgl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, 128], transposed=True,
                                                             warps_per_cta=[2, 2])
        dot_op_b: ttgl.constexpr = ttgl.DotOperandLayout(operand_index=1, parent=mfma_layout, k_width=16)
        shared_b: ttgl.constexpr = ttgl.amd.cdna4.compute_efficient_padded_shared_layout(
            dot_op_b, [128, 128], ttgl.float8e4nv)
        ttgl.allocate_shared_memory(ttgl.float8e4nv, [128, 128], shared_b)

    module = run_parser(kernel, *make_args(num_warps=4), target=HIP_TARGET_CDNA4)
    expecttest.assert_expected_inline(
        anonymize_ir(module.str_nodebug()), """\
#shared = #ttg.padded_shared<[1024:+32] {offset = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0], [64, 0], [0, 16], [0, 32], [0, 64], [0, 1], [0, 2], [0, 4], [0, 8]], block = []}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "...", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @kernel() attributes {noinline = false} {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<128x128xf8E4M3FN, #shared, #smem, mutable>
    tt.return
  }
}
""")


def test_compute_efficient_padded_shared_layout_invalid_returns_none():
    mfma_layout = ttgl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[2, 2])
    dot_op = ttgl.DotOperandLayout(operand_index=0, parent=mfma_layout, k_width=8)

    # k_width=2 is outside {4, 8, 16}.
    bad_kwidth_dot_op = ttgl.DotOperandLayout(operand_index=0, parent=mfma_layout, k_width=2)
    assert ttgl.amd.cdna4.compute_efficient_padded_shared_layout(bad_kwidth_dot_op, [128, 64], ttgl.float16) is None

    # fp32 has bitwidth 32, outside the supported {4, 8, 16}.
    assert ttgl.amd.cdna4.compute_efficient_padded_shared_layout(dot_op, [128, 64], ttgl.float32) is None


@gluon.jit
def tma_cache_policy_kernel(desc, pred, POLICY: ttgl.constexpr, KIND: ttgl.constexpr, MULTICAST: ttgl.constexpr):
    if KIND == "gather" or KIND == "scatter":
        shape: ttgl.constexpr = [32, desc.block_shape[1]]
        offsets_layout: ttgl.constexpr = ttgl.SliceLayout(
            1, ttgl.BlockedLayout([4, 1], [1, 32], [4, 1], [0, 1], cga_layout=desc.layout.cga_layout))
        offsets = 31 - ttgl.arange(0, 32, layout=offsets_layout)
    else:
        shape: ttgl.constexpr = desc.block_shape
    smem = ttgl.allocate_shared_memory(desc.dtype, shape, desc.layout)
    bar = hopper.mbarrier.allocate_mbarrier()
    hopper.mbarrier.init(bar, count=1)
    hopper.mbarrier.expect(bar, smem.nbytes_per_cta, pred=pred)
    if KIND == "im2col":
        hopper.tma.async_load_im2col(desc, [0, 0, 0, 0], [0, 0], bar, smem, pred=pred, multicast=MULTICAST,
                                     cache_policy=POLICY)
    elif KIND == "gather":
        tma.async_gather(desc, offsets, 0, bar, smem, pred=pred, multicast=MULTICAST, cache_policy=POLICY)
    elif KIND == "scatter":
        tma.async_gather(desc, offsets, 0, bar, smem, pred=pred)
    elif KIND == "store":
        hopper.tma.async_load(desc, [0] * len(desc.block_shape), bar, smem, pred=pred)
    else:
        hopper.tma.async_load(desc, [0] * len(desc.block_shape), bar, smem, pred=pred, multicast=MULTICAST,
                              cache_policy=POLICY)
    hopper.mbarrier.wait(bar, phase=0, pred=pred, deps=[smem])
    hopper.mbarrier.invalidate(bar)
    if KIND == "store":
        if pred:
            hopper.tma.async_store(desc, [0] * len(shape), smem, cache_policy=POLICY)
            hopper.tma.store_wait(0, deps=[smem])
    elif KIND == "scatter":
        if pred:
            tma.async_scatter(desc, offsets, 0, smem, cache_policy=POLICY)
            hopper.tma.store_wait(0, deps=[smem])


def make_tma_cache_policy_desc(rank=2, kind="load", multicast=False):
    shape = [16, 32] if kind == "im2col" else [32, 256] if kind in ("gather", "scatter") else [2] * (rank - 1) + [256]
    layout = ttgl.NVMMASharedLayout(0, 16, rank=len(shape), cga_layout=(tuple(0 for _ in shape), ) if multicast else ())
    data_shape = [1, 1, 16, 32] if kind == "im2col" else shape
    strides = [math.prod(data_shape[i + 1:]) for i in range(len(data_shape))]
    inp = MockTensor(ttgl.float16, tuple(data_shape))
    if kind == "im2col":
        from triton.experimental.gluon.nvidia.hopper import TensorDescriptorIm2Col
        return TensorDescriptorIm2Col(inp, data_shape, strides, shape, layout, element_strides=[1, 1, 1, 1],
                                      pixel_box_lower_corner=[0, 0], pixel_box_upper_corner=[0, 0])
    block_shape = [1, shape[1]] if kind in ("gather", "scatter") else shape
    return TensorDescriptor(inp, data_shape, strides, block_shape, layout)


@pytest.mark.parametrize("kind", ["load", "im2col", "gather", "store", "scatter"])
@pytest.mark.parametrize("policy", [
    None,
    ttgl.CachePolicy(),
    ttgl.CachePolicy(eviction_policy="evict_first"),
    ttgl.CachePolicy(eviction_policy="evict_last")
])
def test_tma_cache_policy_frontend_generic(kind, policy):
    desc = make_tma_cache_policy_desc(kind=kind)
    mod = run_parser(tma_cache_policy_kernel, *make_args(desc, False, policy, kind, False), target=BLACKWELL_TARGET)
    text = mod.str_nodebug()
    if policy is None or policy.eviction_policy == "evict_normal":
        assert "cachePolicy" not in text
    else:
        assert f"cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = {policy.eviction_policy}>" in text


@pytest.mark.parametrize("kind", ["load", "im2col", "gather", "store", "scatter"])
@pytest.mark.parametrize("primary,fraction,secondary", [
    ("evict_first", 1.0, "evict_unchanged"),
    ("evict_last", 1.0, "evict_unchanged"),
    ("evict_normal", 1.0, "evict_unchanged"),
    ("evict_last", 0.5, "evict_first"),
    ("evict_unchanged", 0.25, "evict_first"),
])
def test_tma_cache_policy_frontend_typed(kind, primary, fraction, secondary):
    policy = hopper.CachePolicy(l2=hopper.FractionalEvictionPolicy(primary, fraction, secondary))
    desc = make_tma_cache_policy_desc(kind=kind)
    mod = run_parser(tma_cache_policy_kernel, *make_args(desc, False, policy, kind, False), target=BLACKWELL_TARGET)
    text = mod.str_nodebug()
    assert f"l2_primary = {primary}" in text
    assert f"l2_secondary = {secondary}" in text
    assert f"l2_fraction = {fraction:.6e} : f32" in text


@pytest.mark.parametrize("kind", ["load", "im2col", "gather", "store", "scatter"])
@pytest.mark.parametrize("policy,message", [
    (hopper.CachePolicy(l1="evict_first"), "TMA operations do not support L1"),
    (hopper.CachePolicy(cache_modifier="cg"), "TMA operations do not support cache modifiers"),
    (hopper.CachePolicy(l2_prefetch_size=128), "TMA operations do not support L2 prefetch size"),
    ("evict_first", "TMA cache_policy must be a CachePolicy"),
])
def test_tma_cache_policy_frontend_invalid(kind, policy, message):
    with pytest.raises(CompilationError, match=message):
        run_parser(tma_cache_policy_kernel, *make_args(make_tma_cache_policy_desc(kind=kind), False, policy, kind,
                                                       False), target=BLACKWELL_TARGET)


@pytest.mark.parametrize("helper", ["mfma_scale", "wmma_scale", "padded"])
def test_amd_layout_helper_shape_validation(helper):
    if helper == "wmma_scale":
        parent = ttgl.amd.AMDWMMALayout(3, True, [[0, 1], [1, 0]], instr_shape=[16, 16, 64])
        layout = ttgl.DotOperandLayout(0, parent, 16)
        fn = ttgl.amd.cdna5.get_wmma_scale_layout
        args = (layout, [48, 4])
    elif helper == "mfma_scale":
        parent = ttgl.amd.AMDMFMALayout(4, [16, 16, 128], True, [1, 1])
        layout = ttgl.DotOperandLayout(0, parent, 16)
        fn = ttgl.amd.cdna4.get_mfma_scale_layout
        args = (layout, [48, 4])
    else:
        parent = ttgl.amd.AMDMFMALayout(4, [16, 16, 32], True, [2, 2])
        layout = ttgl.DotOperandLayout(0, parent, 4)
        fn = ttgl.amd.cdna4.compute_efficient_padded_shared_layout
        args = (layout, [48, 64], ttgl.float16)
    with pytest.raises(ValueError, match="Shape element 0 must be a power of 2"):
        fn(*args)


@gluon.jit
def _buffer_descriptor_atomic_kernel(ptr, out, OP: ttgl.constexpr, CAS: ttgl.constexpr, SEM: ttgl.constexpr = None,
                                     SCOPE: ttgl.constexpr = None, SOFFSET: ttgl.constexpr = None,
                                     MASK: ttgl.constexpr = None):
    layout: ttgl.constexpr = ttgl.BlockedLayout([2], [32], [4], [0])
    offsets = ttgl.arange(0, 256, layout=layout).to(ttgl.uint32)
    desc = cdna5_buffer.make_buffer_descriptor(ptr, 4096)
    if CAS:
        old = OP(desc, offsets, cmp=0.0, val=1.0, sem=SEM, scope=SCOPE, soffset=SOFFSET)
    else:
        old = OP(desc, offsets, value=1.0, mask=MASK, sem=SEM, scope=SCOPE, soffset=SOFFSET)
    ttgl.static_assert(old.type == ttgl.distributed_type(ptr.dtype.element_ty, [256], layout))
    ttgl.store(out + offsets, old)


@pytest.mark.parametrize("op,dtype,scope,mask,diagnostic", [
    ("add", ttgl.int16, None, None, "does not support descriptor dtype"),
    ("min", ttgl.float16, None, None, "does not support descriptor dtype"),
    ("cas", ttgl.float32, None, None, "does not support descriptor dtype"),
    ("add", ttgl.int32, "sys", None, "scope must be 'cta' or 'gpu'"),
    ("cas", ttgl.int32, "sys", None, "scope must be 'cta' or 'gpu'"),
    ("add", ttgl.int32, None, 1, "mask must have boolean dtype"),
])
def test_buffer_descriptor_atomic_invalid(op, dtype, scope, mask, diagnostic):
    ptr = MockTensor(dtype)
    with pytest.raises(CompilationError) as exc:
        run_parser(_buffer_descriptor_atomic_kernel,
                   *make_args(ptr, ptr, getattr(cdna5_buffer, f"atomic_{op}"), op == "cas", None, scope, None, mask),
                   target=HIP_TARGET_CDNA5)
    assert diagnostic in str(exc.value.__cause__)


@pytest.mark.parametrize("cas", [False, True])
def test_buffer_descriptor_atomic_broadcast(cas):

    @gluon.jit
    def kernel(ptr, CAS: ttgl.constexpr):
        layout: ttgl.constexpr = ttgl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
        rows = ttgl.arange(0, 4, layout=ttgl.SliceLayout(1, layout))[:, None]
        cols = ttgl.arange(0, 32, layout=ttgl.SliceLayout(0, layout))[None, :]
        offsets = rows * 32 + cols
        desc = cdna5_buffer.make_buffer_descriptor(ptr, 4096)
        value = rows.to(ttgl.float32)
        if CAS:
            old = cdna5_buffer.atomic_cas(desc, offsets, value, 2.0, soffset=rows)
        else:
            old = cdna5_buffer.atomic_add(desc, offsets, value, mask=cols < 16, soffset=rows)
        ttgl.static_assert(old.type == ttgl.distributed_type(ttgl.int64, [4, 32], layout))

    mod = run_parser(kernel, *make_args(MockTensor(ttgl.int64), cas), target=HIP_TARGET_CDNA5)
    text = mod.str_nodebug()
    assert "arith.fptosi" in text
    assert "soffset" in text
    assert "tensor<4x32xi64, #blocked>" in text


@pytest.mark.parametrize("op,dtype", [
    ("add", "fp16"),
    ("add", "bf16"),
    ("add", "fp64"),
    ("min", "fp32"),
    ("max", "fp64"),
    ("add", "i32"),
    ("min", "i32"),
    ("min", "u32"),
    ("max", "u64"),
    ("and", "i32"),
    ("or", "i64"),
    ("xor", "i32"),
    ("xchg", "i64"),
    ("cas", "i32"),
])
def test_buffer_descriptor_atomic_compilation(op, dtype):
    import triton
    from triton.experimental.gluon.language.amd import gfx1250

    name = f"atomic_{op}"
    assert name in cdna5_buffer.__all__
    assert getattr(gfx1250.buffer, name) is getattr(cdna5_buffer, name)
    source = gluon.GluonASTSource(
        _buffer_descriptor_atomic_kernel,
        signature={"ptr": f"*{dtype}", "out": f"*{dtype}"},
        constexprs={
            "OP": getattr(cdna5_buffer, f"atomic_{op}"), "CAS": op == "cas", "SEM": "relaxed" if op == "cas" else None,
            "SCOPE": "cta" if op == "cas" else None, "SOFFSET": 2, "MASK": True
        },
        attrs={(0, ): [["tt.divisibility", 16]], (1, ): [["tt.divisibility", 16]]},
    )
    compiled = triton.compile(source, target=HIP_TARGET_CDNA5)
    expected = "cmpswap" if op == "cas" else "swap" if op == "xchg" else op
    if op == "add" and dtype in ("fp16", "bf16", "fp64"):
        expected = "fadd"
    if op in ("min", "max"):
        expected = ("u" if dtype.startswith("u") else "f" if dtype.startswith("fp") else "s") + op
    assert f"llvm.amdgcn.raw.ptr.buffer.atomic.{expected}" in compiled.asm["llir"]
    assert ("relaxed, cta" if op == "cas" else "acq_rel, gpu") in compiled.asm["ttgir"]
    assert "global_atomic_" not in compiled.asm["amdgcn"]


@pytest.mark.parametrize("dtype,kind", [
    ("fp16", "singleton"),
    ("bf16", "mask"),
    ("fp16", "odd_soffset"),
    ("bf16", "pair_varying_soffset"),
])
def test_buffer_descriptor_atomic_invalid_half_pairs(dtype, kind, capfd):
    import triton

    @gluon.jit
    def kernel(ptr, KIND: ttgl.constexpr):
        desc = cdna5_buffer.make_buffer_descriptor(ptr, 4096)
        if KIND == "pair_varying_soffset":
            layout: ttgl.constexpr = ttgl.BlockedLayout([2, 1], [1, 32], [1, 4], [0, 1])
            rows = ttgl.arange(0, 2, layout=ttgl.SliceLayout(1, layout))[:, None]
            cols = ttgl.arange(0, 128, layout=ttgl.SliceLayout(0, layout))[None, :]
            offsets = cols * 2 + rows
            # Each scalar offset is wave-uniform and aligned, but the two
            # adjacent register elements cannot share one packed instruction.
            cdna5_buffer.atomic_add(desc, offsets, 1.0, soffset=rows * 2)
        else:
            layout: ttgl.constexpr = ttgl.BlockedLayout([2], [32], [4], [0])
            size: ttgl.constexpr = 1 if KIND == "singleton" else 256
            offsets = ttgl.arange(0, size, layout=layout)
            mask = offsets % 2 == 0 if KIND == "mask" else offsets >= 0
            soffset: ttgl.constexpr = 1 if KIND == "odd_soffset" else 0
            cdna5_buffer.atomic_add(desc, offsets, 1.0, mask=mask, soffset=soffset)

    source = gluon.GluonASTSource(
        kernel,
        signature={"ptr": f"*{dtype}"},
        constexprs={"KIND": kind},
        attrs={(0, ): [["tt.divisibility", 16]]},
    )
    with pytest.raises(RuntimeError):
        triton.compile(source, target=HIP_TARGET_CDNA5)
    diagnostic = "buffer half atomics require aligned contiguous pairs with a common mask and soffset"
    assert diagnostic in capfd.readouterr().err


# The shared atomic builtins are exported for every architecture with a
# descriptor buffer module; hardware support is checked per target in lowering.
@pytest.mark.parametrize("target,buffer,op,dtype,supported",
                         [(HIP_TARGET_CDNA3, "cdna3", "add", "i32", True),
                          (HIP_TARGET_CDNA3, "cdna3", "add", "bf16", False),  # no packed bf16 add
                          (HIP_TARGET_CDNA4, "cdna4", "cas", "i64", True),
                          (HIP_TARGET_CDNA4, "cdna4", "max", "fp32", False),  # no f32 min/max
                          (HIP_TARGET_RDNA4, "rdna4", "min", "fp32", True),
                          (HIP_TARGET_RDNA4, "rdna4", "add", "fp64", False),  # no f64 add
                          ])
def test_buffer_descriptor_atomic_target_support(target, buffer, op, dtype, supported, capfd):
    import triton

    module = getattr(ttgl.amd, buffer).buffer
    assert f"atomic_{op}" in module.__all__

    @gluon.jit
    def kernel(ptr, OP: ttgl.constexpr, MAKE: ttgl.constexpr, CAS: ttgl.constexpr, WARP: ttgl.constexpr):
        layout: ttgl.constexpr = ttgl.BlockedLayout([2], [WARP], [4], [0])
        offsets = ttgl.arange(0, 8 * WARP, layout=layout)
        desc = MAKE(ptr, 4096)
        if CAS:
            OP(desc, offsets, 0, 1)
        else:
            OP(desc, offsets, 1)

    source = gluon.GluonASTSource(
        kernel,
        signature={"ptr": f"*{dtype}"},
        constexprs={
            "OP": getattr(module, f"atomic_{op}"), "MAKE": module.make_buffer_descriptor, "CAS": op == "cas", "WARP":
            target.warp_size
        },
        attrs={(0, ): [["tt.divisibility", 16]]},
    )
    if supported:
        compiled = triton.compile(source, target=target)
        assert "llvm.amdgcn.raw.ptr.buffer.atomic" in compiled.asm["llir"]
    else:
        with pytest.raises(RuntimeError):
            triton.compile(source, target=target)
        assert "buffer atomic operation/type is unsupported on this target" in capfd.readouterr().err


def test_buffer_atomic_scalar_operands():

    @gluon.jit
    def kernel(ptr):
        layout: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [4], [0])
        offsets = ttgl.arange(0, 128, layout=layout)
        desc = cdna5_buffer.make_buffer_descriptor(ptr, 512)
        cdna5_buffer.atomic_store(1, desc, offsets, mask=True)
        value = cdna5_buffer.atomic_load(desc, offsets, mask=True)
        ttgl.static_assert(value.type == ttgl.distributed_type(ttgl.int32, [128], layout))

    mod = run_parser(kernel, *make_args(MockTensor(ttgl.int32)), target=HIP_TARGET_CDNA5)
    assert "amdg.buffer_atomic_store" in mod.str_nodebug()
    assert "amdg.buffer_atomic_load" in mod.str_nodebug()
