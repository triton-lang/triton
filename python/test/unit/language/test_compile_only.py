import pytest
import re

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler.errors import CompileTimeAssertionFailure
from triton.runtime.driver import driver


@triton.jit
def topk_kernel(K: tl.constexpr):
    x = tl.arange(0, 8)
    tl.topk(x, K)


@pytest.mark.parametrize(
    "k, error",
    [
        (0, "topk: k must be greater than 0"),
        (-1, "topk: k must be greater than 0"),
        (3, "topk: k must be a power of two"),
        (16, "topk: k must not exceed the size of the selected dimension"),
    ],
)
def test_topk_invalid_k(k, error):
    src = ASTSource(fn=topk_kernel, signature={"K": "constexpr"}, constexprs={"K": k})
    with pytest.raises(triton.CompilationError) as exc_info:
        triton.compile(src, target=GPUTarget("cuda", 90, 32))
    cause = exc_info.value
    while cause.__cause__ is not None:
        cause = cause.__cause__
    assert isinstance(cause, CompileTimeAssertionFailure)
    assert cause.error_message == error


@pytest.mark.parametrize("k", [1, 8])
def test_topk_valid_k(k):
    src = ASTSource(fn=topk_kernel, signature={"K": "constexpr"}, constexprs={"K": k})
    triton.compile(src, target=GPUTarget("cuda", 90, 32))


@pytest.mark.parametrize("arch", [90, 100, 103])
@pytest.mark.parametrize("rows", [2, 4096])
def test_tensor_descriptor_template_compile_only(arch, rows):

    @triton.jit
    def kernel(src, dst, ROWS: tl.constexpr):
        desc = tl.make_tensor_descriptor(src, [ROWS, 64], [64, 1], [1, 64])
        tile = desc.load([0, 0])
        tl.store(dst + tl.arange(0, 64), tile.reshape((64, )))

    source = ASTSource(kernel, {"src": "*fp16", "dst": "*fp16", "ROWS": "constexpr"}, constexprs={"ROWS": rows})
    compiled = triton.compile(source, target=GPUTarget("cuda", arch, 32))
    ptx = compiled.asm["ptx"]
    assert f".target sm_{arch}a" in ptx
    version = re.search(r"(?m)^\.version (\d+)\.(\d+)$", ptx)
    assert version is not None
    ptx_version = tuple(map(int, version.groups()))
    uses_large_alloc = arch in (100, 103) and ptx_version >= (9, 5) and rows == 4096
    assert ("tensormap.replace.tile.global_address.alloc_same" in ptx) == uses_large_alloc
    replaced = re.findall(r"tensormap\.replace\.tile\.(\w+)", ptx)
    assert replaced == ["global_address"]


def test_compile_only_sort_keeps_comparisons_boolean() -> None:

    @triton.jit
    def sort_kernel(values, result):
        offsets = tl.arange(0, 128)
        loaded = tl.load(values + offsets)
        sorted_values = tl.sort(loaded, descending=False)
        tl.store(result + offsets, sorted_values)

    source = ASTSource(fn=sort_kernel, signature={"values": "*i32", "result": "*i32"})
    compiled = triton.compile(source, target=GPUTarget("cuda", 100, 32))
    assert "arith.extui" not in compiled.asm["ttgir"]


def test_nvptx_codegen_reports_invalid_register_constraint():

    @triton.jit
    def kernel(out, CONSTRAINTS: tl.constexpr):
        for index in tl.static_range(2):
            value = tl.inline_asm_elementwise("mov.u32 $0, 1;", CONSTRAINTS[index], [], dtype=tl.int32, is_pure=True,
                                              pack=1)
            tl.store(out + index, value)

    def compile_ptx(constraints):
        src = ASTSource(kernel, signature={"out": "*i32", "CONSTRAINTS": "constexpr"},
                        constexprs={"CONSTRAINTS": constraints})
        return triton.compile(src, target=GPUTarget("cuda", 80, 32)).asm["ptx"]

    with pytest.raises(RuntimeError, match="(?s)^Error encountered during llvm codegen:\n.*constraint 'Z'"):
        compile_ptx(("=Z", "=r"))
    with pytest.raises(RuntimeError) as exc:
        compile_ptx(("=Z", "=Y"))
    heading, diagnostics = str(exc.value).split("\n", 1)
    assert heading == "Errors encountered during llvm codegen:"
    assert heading not in diagnostics
    for constraint in ("Z", "Y"):
        assert f"could not allocate output register for constraint '{constraint}'" in diagnostics
    assert "mov.u32" in compile_ptx(("=r", "=r"))


def _fence_sync_restrict_source(kind):
    from triton.experimental import gluon
    from triton.experimental.gluon.language.nvidia import hopper

    @gluon.jit
    def kernel(KIND: tl.constexpr):
        hopper.fence_sync_restrict(KIND)

    return gluon.GluonASTSource(kernel, {"KIND": "constexpr"}, {"KIND": kind})


@pytest.mark.parametrize("kind, instruction, ptx_version", [
    ("release", "fence.release.sync_restrict::shared::cta.cluster", 86),
    ("acquire", "fence.acquire.sync_restrict::shared::cluster.cluster", 86),
    ("async_release", "fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster", 86),
    ("async_acquire", "fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster", 86),
    ("async_release_read", "fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster", 94),
])
def test_fence_sync_restrict_ptx(kind, instruction, ptx_version):
    compiled = triton.compile(_fence_sync_restrict_source(kind), target=GPUTarget("cuda", 90, 32),
                              options={"num_ctas": 2, "ptx_version": ptx_version})
    assert re.findall(r"\bfence\.[^;\s]*sync_restrict[^;\s]*", compiled.asm["ptx"]) == [instruction]
    assert compiled.asm["cubin"]


@pytest.mark.parametrize("kind", ["release", "async_release"])
def test_fence_sync_restrict_warp_arrival(kind):
    from triton.experimental import gluon
    from triton.experimental.gluon import language as ttgl
    from triton.experimental.gluon.language.nvidia import hopper

    @gluon.jit
    def kernel(out, KIND: ttgl.constexpr):
        bar = hopper.mbarrier.allocate_mbarrier(two_ctas=True)
        hopper.mbarrier.init(bar, count=1)
        ttgl.barrier(cluster=True)
        layout: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [4], [0], cga_layout=((1, ), ))
        shared: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, [0], cga_layout=((1, ), ))
        tile = ttgl.allocate_shared_memory(ttgl.int32, [256], shared)
        offsets = ttgl.arange(0, 256, layout=layout)
        tile.store(offsets)
        hopper.fence_sync_restrict(KIND)
        hopper.mbarrier.arrive(bar, sem="relaxed", scope="cluster")
        hopper.mbarrier.wait(bar, 0, deps=[tile], sem="relaxed", scope="cluster")
        ttgl.barrier(cluster=True)
        ttgl.store(out + offsets, tile.load(layout))
        hopper.mbarrier.invalidate(bar)

    src = gluon.GluonASTSource(kernel, {"out": "*i32", "KIND": "constexpr"}, {"KIND": kind})
    ptx = triton.compile(src, target=GPUTarget("cuda", 100, 32), options={"num_ctas": 2, "num_warps": 4}).asm["ptx"]
    # Both CTAs contribute four warp leaders to the same physical counter.
    assert re.search(r"@%p\d+\s+mbarrier\.init(?:\.layout::v1)?\.shared(?:::cta)?\.b64\s+\[[^\]]+\],\s*8;", ptx)
    arrive = ptx.index("mbarrier.arrive.relaxed.cluster.shared::cluster")
    publish = ptx[ptx.index("barrier.cluster.wait"):arrive]
    assert "st.shared" in publish or "stmatrix" in publish
    assert not re.search(r"\bbar(?:rier)?\.sync\b", publish), publish
    assert publish.count("bar.warp.sync") == 1
    assert publish.index("bar.warp.sync") < publish.index("release.sync_restrict::shared::cta.cluster")


@pytest.mark.parametrize("kind, arch, ptx_version, diagnostic", [
    ("release", 80, 86, "requires SM90"),
    ("async_acquire", 90, 85, "requires PTX 8.6"),
    ("async_release_read", 90, 93, "requires PTX 9.4"),
])
def test_fence_sync_restrict_unsupported_target(kind, arch, ptx_version, diagnostic, capfd):
    with pytest.raises(RuntimeError, match="PassManager::run failed"):
        triton.compile(_fence_sync_restrict_source(kind), target=GPUTarget("cuda", arch, 32),
                       options={"ptx_version": ptx_version})
    assert diagnostic in capfd.readouterr().err


def test_compile_only_sm100() -> None:

    @triton.jit
    def kernel_add(a, b, c):
        idx = tl.arange(0, 32)
        tl.store(c + idx, tl.load(a + idx) + tl.load(b + idx))

    k = triton.compile(
        triton.compiler.ASTSource(fn=kernel_add, signature={"a": "*fp32", "b": "*fp32", "c": "*fp32"}, constexprs={}),
        target=GPUTarget("cuda", 100, 32))
    ptx = k.asm["ptx"]
    assert ".target sm_100a" in ptx
    assert ".address_size 64" in ptx
    assert k.asm["cubin"] != b""


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize("transpose", [False, True])
def test_compile_only_amd_static_lds_metadata(arch, transpose):

    @triton.jit
    def kernel(src, dst, TRANSPOSE: tl.constexpr):
        if TRANSPOSE:
            rows = tl.arange(0, 128)[:, None]
            cols = tl.arange(0, 128)[None, :]
            values = tl.load(src + rows * 128 + cols)
            tl.store(dst + cols * 128 + rows, values)
        else:
            offsets = tl.arange(0, 128)
            tl.store(dst + offsets, tl.load(src + offsets))

    source = ASTSource(fn=kernel, signature={"src": "*fp32", "dst": "*fp32", "TRANSPOSE": "constexpr"},
                       constexprs={"TRANSPOSE": transpose})
    target = GPUTarget("hip", arch, 64)
    compiled = triton.compile(source, target=target, options={"num_warps": 8})
    shared = compiled.metadata.shared
    assert (shared > 0) == transpose
    assert f".amdhsa_group_segment_fixed_size {shared}" in compiled.asm["amdgcn"]


@pytest.mark.parametrize("seed_type, dtype", [("u32", tl.uint32), ("u64", tl.uint32), ("u64", tl.uint64)])
def test_umulhi_truncated_input(seed_type, dtype):
    from triton._C.libtriton import ir
    from triton.compiler.compiler import make_backend

    @triton.jit
    def kernel(seed, out, DTYPE: tl.constexpr):
        x = seed.to(DTYPE)
        tl.store(out, tl.umulhi(x, x))

    target = GPUTarget("cuda", 100, 32)
    backend = make_backend(target)
    options = backend.parse_options({"num_warps": 1, "ptx_version": 94})
    bits = dtype.primitive_bitwidth
    source = ASTSource(kernel, signature={"seed": seed_type, "out": f"*u{bits}", "DTYPE": "constexpr"},
                       constexprs={"DTYPE": dtype})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    module = source.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(),
                            context)
    metadata = {"target": target, **vars(options)}
    stages = {}
    backend.add_stages(stages, options, source.language)
    # Stop at PTX so this regression test needs neither a GPU nor ptxas.
    for kind, stage in stages.items():
        module = stage(module, metadata)
        if kind == "llir":
            assert f"@llvm.umulh.i{bits}" in str(module)
        if kind == "ptx":
            assert f"mul.hi.u{bits}" in module
            assert "mul.lo." not in module
            break
    else:
        pytest.fail("PTX stage not found")


@pytest.mark.parametrize("instrumentation_mode", ["", "fpsan"])
def test_compile_only_nvptx_fabs_preserves_nan_payload(instrumentation_mode):
    from triton._C.libtriton import llvm
    from triton.backends.nvidia.compiler import CUDABackend

    llvm.init_targets()
    backend = CUDABackend(GPUTarget("cuda", 90, 32))
    options = backend.parse_options({"ptx_version": 93, "instrumentation_mode": instrumentation_mode})
    source = """
target triple = "nvptx64-nvidia-cuda"
declare <4 x float> @llvm.fabs.v4f32(<4 x float>)
define ptx_kernel void @abs_kernel(ptr addrspace(1) %input, ptr addrspace(1) %output) {
  %value = load <4 x float>, ptr addrspace(1) %input, align 16
  %absolute = call <4 x float> @llvm.fabs.v4f32(<4 x float> %value)
  store <4 x float> %absolute, ptr addrspace(1) %output, align 16
  ret void
}
"""
    ptx = backend.make_ptx(source, {}, options, 90)
    if instrumentation_mode == "fpsan":
        assert "abs.f32" not in ptx
        masks = re.findall(r"\band\.b32\s+[^;]+,\s*(0x[0-9a-fA-F]+|\d+)\s*;", ptx)
        assert len(masks) == 4
        assert all(int(mask, 0) == 0x7FFFFFFF for mask in masks)
    else:
        assert len(re.findall(r"\babs\.f32\b", ptx)) == 4
        assert "and.b32" not in ptx


@pytest.mark.parametrize("dtype, suffix", [("half", "f16"), ("bfloat", "bf16")])
@pytest.mark.parametrize("lanes", [1, 4])
@pytest.mark.parametrize("instrumentation_mode", ["", "fpsan"])
def test_compile_only_nvptx_copysign_preserves_nan_payload(dtype, suffix, lanes, instrumentation_mode):
    from triton._C.libtriton import llvm
    from triton.backends.nvidia.compiler import CUDABackend

    llvm.init_targets()
    backend = CUDABackend(GPUTarget("cuda", 100, 32))
    options = backend.parse_options({"ptx_version": 93, "instrumentation_mode": instrumentation_mode})
    ty = dtype if lanes == 1 else f"<{lanes} x {dtype}>"
    intrinsic = suffix if lanes == 1 else f"v{lanes}{suffix}"
    source = f'''
target triple = "nvptx64-nvidia-cuda"
declare {ty} @llvm.copysign.{intrinsic}({ty}, {ty})
define ptx_kernel void @copysign_kernel(ptr addrspace(1) %input,
                                      ptr addrspace(1) %signs,
                                      ptr addrspace(1) %output) {{
  %value = load {ty}, ptr addrspace(1) %input, align 8
  %sign = load {ty}, ptr addrspace(1) %signs, align 8
  %signed = call {ty} @llvm.copysign.{intrinsic}({ty} %value, {ty} %sign)
  store {ty} %signed, ptr addrspace(1) %output, align 8
  ret void
}}
'''
    ptx = backend.make_ptx(source, {}, options, 100)
    if instrumentation_mode == "fpsan":
        assert not re.search(r"\b(?:abs|neg)\.(?:f16|bf16)(?:x2)?\b", ptx)
        assert ptx.count("xor.b16 diff,") == lanes
        assert ptx.count("and.b16 diff, diff, 0x8000;") == lanes
        assert len(re.findall(r"xor\.b16 [^,]+, [^,]+, diff;", ptx)) == lanes
    else:
        assert "xor.b16 diff," not in ptx


@pytest.mark.parametrize("element_type", ["f32", "f16", "bf16"])
def test_compile_only_packed_arith_chains(element_type, tmp_path) -> None:
    packed_type = f"{element_type}x2"
    tensor_type = f"tensor<256x{element_type}, #blocked>"
    pointer_type = f"!tt.ptr<{element_type}>"
    operations = [
        ("add", "%av, %bv", 2),
        ("sub", "%add, %bv", 2),
        ("mul", "%sub, %bv", 2),
        ("fma", "%mul, %bv, %cv", 3),
    ]
    if element_type != "f32":
        operations.extend([("min", "%fma, %bv", 2), ("max", "%min, %cv", 2)])

    instructions = []
    for name, operands, operand_count in operations:
        tensor_types = ", ".join([tensor_type] * operand_count)
        instructions.append(f"    %{name} = ttng.packed_arith {name} "
                            f"{operands} : ({tensor_types}) -> {tensor_type}")
    packed_operations = "\n".join(instructions)
    result = operations[-1][0]
    src = f"""
#blocked = #ttg.blocked<{{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32}} {{
  tt.func public @packed_chain_{element_type}(%a: {pointer_type} {{tt.divisibility = 16 : i32}}, %b: {pointer_type} {{tt.divisibility = 16 : i32}}, %c: {pointer_type} {{tt.divisibility = 16 : i32}}, %out: {pointer_type} {{tt.divisibility = 16 : i32}}) attributes {{noinline = false}} {{
    %offsets = tt.make_range {{start = 0 : i32, end = 256 : i32}} : tensor<256xi32, #blocked>
    %ap = tt.splat %a : {pointer_type} -> tensor<256x{pointer_type}, #blocked>
    %bp = tt.splat %b : {pointer_type} -> tensor<256x{pointer_type}, #blocked>
    %cp = tt.splat %c : {pointer_type} -> tensor<256x{pointer_type}, #blocked>
    %op = tt.splat %out : {pointer_type} -> tensor<256x{pointer_type}, #blocked>
    %aa = tt.addptr %ap, %offsets : tensor<256x{pointer_type}, #blocked>, tensor<256xi32, #blocked>
    %ba = tt.addptr %bp, %offsets : tensor<256x{pointer_type}, #blocked>, tensor<256xi32, #blocked>
    %ca = tt.addptr %cp, %offsets : tensor<256x{pointer_type}, #blocked>, tensor<256xi32, #blocked>
    %oa = tt.addptr %op, %offsets : tensor<256x{pointer_type}, #blocked>, tensor<256xi32, #blocked>
    %av = tt.load %aa : tensor<256x{pointer_type}, #blocked>
    %bv = tt.load %ba : tensor<256x{pointer_type}, #blocked>
    %cv = tt.load %ca : tensor<256x{pointer_type}, #blocked>
{packed_operations}
    tt.store %oa, %{result} : tensor<256x{pointer_type}, #blocked>
    tt.return
  }}
}}
"""
    source_file = tmp_path / f"packed_chain_{element_type}.ttgir"
    source_file.write_text(src)
    ptx = triton.compile(str(source_file), target=GPUTarget("cuda", 100, 32)).asm["ptx"]
    pattern = re.compile(
        rf"^\s*(?P<operation>add|sub|mul|fma|min|max)\.(?:rn\.)?{packed_type}\s+"
        r"(?P<output>%\w+),\s*(?P<inputs>[^;]+);", re.MULTILINE)
    emitted_operations = list(pattern.finditer(ptx))
    assert [match.group("operation") for match in emitted_operations] == [name for name, _, _ in operations]
    for previous, current in zip(emitted_operations, emitted_operations[1:]):
        inputs = re.findall(r"%\w+", current.group("inputs"))
        # Subtraction keeps its operand order; FMA only commutes multiplicands.
        input_count = 1 if current.group("operation") == "sub" else 2
        assert previous.group("output") in inputs[:input_count]
    assert "prmt.b32" not in ptx


def test_compile_only_ws_cluster_barrier_shared_memory(tmp_path) -> None:
    src = """
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @ws_cluster_barrier() {
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<5x1xi8, #shared, #ttg.shared_memory, mutable>
    ttg.warp_specialize()
    default {
      ttng.cluster_barrier
      ttg.warp_yield
    }
    partition0() num_warps(4) {
      ttg.warp_return
    } : () -> ()
    tt.return
  }
}
"""
    temp_file = tmp_path / "ws_cluster_barrier.ttgir"
    temp_file.write_text(src)
    k = triton.compile(str(temp_file), target=GPUTarget("cuda", 90, 32))
    ptx = k.asm["ptx"]
    assert "mbarrier.arrive.release.cluster.shared::cluster.b64" in ptx
    assert "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64" in ptx
    assert "mapa" not in ptx
    assert k.metadata.shared == 40
    assert k.asm["cubin"] != b""


@pytest.mark.parametrize("instrumentation_mode", ["", "consan", "gsan", "iisan", "fpsan", "gsan,consan"])
def test_maxnreg_instrumentation_mode(instrumentation_mode, monkeypatch, fresh_triton_cache):

    class UnavailableDriver:

        def __getattr__(self, name):
            raise AssertionError(f"Compilation accessed the driver: {name}")

    monkeypatch.setattr(driver, "_active", UnavailableDriver())

    @triton.jit
    def kernel(out):
        tl.store(out, 1)

    src = ASTSource(fn=kernel, signature={"out": "*i32"})
    compiled = triton.compile(src, target=GPUTarget("cuda", 90, 32),
                              options={"maxnreg": 42, "max_occupancy": 4, "instrumentation_mode": instrumentation_mode})
    assert compiled.module is None
    assert compiled.metadata.max_occupancy == (1 if "gsan" in instrumentation_mode else 4)
    if instrumentation_mode:
        assert compiled.metadata.maxnreg is None
        assert ".maxnreg" not in compiled.asm["ptx"]
    else:
        assert compiled.metadata.maxnreg == 42
        assert ".maxnreg 42" in compiled.asm["ptx"]


@pytest.mark.parametrize("max_occupancy", [None, 1, 4])
def test_max_occupancy_compile_only(max_occupancy, monkeypatch, fresh_triton_cache):

    class UnavailableDriver:

        def __getattr__(self, name):
            raise AssertionError(f"Compilation accessed the driver: {name}")

    monkeypatch.setattr(driver, "_active", UnavailableDriver())

    @triton.jit
    def kernel(out):
        tl.store(out, 1)

    src = ASTSource(fn=kernel, signature={"out": "*i32"})
    compiled = triton.compile(src, target=GPUTarget("cuda", 90, 32), options={"max_occupancy": max_occupancy})
    assert compiled.module is None
    assert compiled.metadata.max_occupancy == max_occupancy
    assert compiled.metadata.shared == 0


@pytest.mark.parametrize("max_occupancy", [0, -1, 1.5, True, "2"])
def test_max_occupancy_invalid(max_occupancy):
    from triton.backends.nvidia.compiler import CUDABackend

    backend = CUDABackend(GPUTarget("cuda", 90, 32))
    with pytest.raises(ValueError, match="max_occupancy must be a positive integer or None"):
        backend.parse_options({"max_occupancy": max_occupancy})


@pytest.mark.parametrize("num_ctas", [0, -2, 3])
def test_num_ctas_invalid(num_ctas):
    from triton.backends.nvidia.compiler import CUDABackend

    backend = CUDABackend(GPUTarget("cuda", 90, 32))
    with pytest.raises(AssertionError, match="num_ctas must be a power of 2"):
        backend.parse_options({"num_ctas": num_ctas})


def test_compile_only_expect_zero() -> None:

    @triton.jit
    def expect_zero_kernel(x_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
        offsets = tl.arange(0, BLOCK_SIZE)
        x = tl.load(x_ptr + offsets)
        y = tl.expect_zero(x, offsets < 8)
        tl.store(out_ptr + offsets, y)

    src = triton.compiler.ASTSource(
        fn=expect_zero_kernel,
        signature={"x_ptr": "*fp32", "out_ptr": "*fp32", "BLOCK_SIZE": "constexpr"},
        constexprs={"BLOCK_SIZE": 16},
    )
    target = GPUTarget("cuda", 100, 32)

    regular = triton.compile(src, target=target)
    assert "arith.select" not in regular.asm["ttir"]
    assert "tt.assert" not in regular.asm["ttir"]

    debug = triton.compile(src, target=target, options={"debug": True})
    assert "arith.select" not in debug.asm["ttir"]
    assert "tt.assert" in debug.asm["ttir"]

    fpsan = triton.compile(src, target=target, options={"instrumentation_mode": "fpsan"})
    assert "arith.select" in fpsan.asm["ttir"]
    assert "tt.assert" not in fpsan.asm["ttir"]


@triton.jit
def _ws_converted_weights(a, b, c, k, m, n, stride, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                          WS: tl.constexpr, LOOP_STAGES: tl.constexpr, TRANSPOSE_A: tl.constexpr,
                          EXTRA_USE: tl.constexpr, INITIAL: tl.constexpr, PIECES: tl.constexpr = 1):
    row = tl.program_id(0) * BM
    col = tl.program_id(1) * BN
    acc = tl.full((BM, BN), INITIAL, tl.float32)
    for i in tl.range(k // BK, warp_specialize=WS, num_stages=LOOP_STAGES):
        for part in tl.static_range(PIECES):
            off = i * BK + part * (BK // PIECES)
            if TRANSPOSE_A:
                x = a.load([off, row]).T
            else:
                x = a.load([row, off])
            y = b.load([off, col]).to(tl.bfloat16)
            if EXTRA_USE:
                acc += y.to(tl.float32)
            acc = tl.dot(x, y, acc)
    rows = row + tl.arange(0, BM)
    cols = col + tl.arange(0, BN)
    tl.store(c + rows[:, None] * stride + cols[None, :], acc, (rows[:, None] < m) & (cols[None, :] < n))


@pytest.mark.parametrize("changes,expect_split", [
    ({}, True),
    ({"INITIAL": 7}, True),
    ({"BM": 64}, False),
    ({"BN": 128}, False),
    ({"BK": 64}, False),
    ({"PIECES": 2}, False),
    ({"WS": False}, False),
    ({"LOOP_STAGES": 1}, False),
    ({"num_stages": 1, "LOOP_STAGES": 2}, False),
    ({"num_warps": 8}, False),
    ({"maxnreg": 128}, False),
    ({"max_occupancy": 1}, False),
    ({"arch": 103}, False),
    ({"num_ctas": 2}, False),
    ({"clc": True}, False),
    ({"TRANSPOSE_A": True}, False),
    ({"EXTRA_USE": True}, False),
    ({"weight_dtype": "bf16"}, False),
])
def test_compile_only_warp_specialized_weight_split(changes, expect_split):
    constants = dict(BM=128, BN=256, BK=128, WS=True, LOOP_STAGES=None, TRANSPOSE_A=False, EXTRA_USE=False, INITIAL=0,
                     PIECES=1)
    constants.update((key, value) for key, value in changes.items() if key in constants)
    options = dict(num_warps=4, num_stages=2)
    options.update((key, value)
                   for key, value in changes.items()
                   if key in {"num_warps", "num_stages", "num_ctas", "clc", "maxnreg", "max_occupancy"})
    bm, bn, bk = constants["BM"], constants["BN"], constants["BK"] // constants["PIECES"]
    signature = {
        "a": f"tensordesc<bf16[{bm},{bk}]>",
        "b": f"tensordesc<{changes.get('weight_dtype', 'fp8e4nv')}[{bk},{bn}]>",
        "c": "*fp32",
        **dict.fromkeys(("k", "m", "n", "stride"), "i32"),
        **dict.fromkeys(constants, "constexpr"),
    }
    src = ASTSource(_ws_converted_weights, signature, constants)
    kernel = triton.compile(src, target=GPUTarget("cuda", changes.get("arch", 100), 32), options=options)
    ir = kernel.asm["ttgir"]
    mmas = [line for line in ir.splitlines() if "ttng.tc_gen5_mma " in line]
    if not expect_split:
        # Software pipelining may peel an MMA into the prologue. Each copy
        # must still consume a weight tile of the original reduction width.
        assert mmas and all(f"!ttg.memdesc<{bk}x{bn}xbf16," in line for line in mmas)
        if constants["PIECES"] == 2:
            assert len(mmas) == 2 and ir.count("ttng.async_tma_copy_global_to_local ") == 4
        return
    assert len(mmas) == 2
    copies = [line for line in ir.splitlines() if "ttng.async_tma_copy_global_to_local " in line]
    assert len(copies) == 2
    assert any("128x128xbf16" in line for line in copies)
    assert any("128x256xf8E4M3FN" in line for line in copies)
    assert all(re.search(r": !ttg.memdesc<128x64xbf16, [^,]+, #smem,", line) for line in mmas)
    assert len(re.findall(r"ttg.local_alloc : \(\) -> !ttg.memdesc<1x64x256xbf16,", ir)) == 2
    assert not re.search(r"ttng\.tmem_store [^\n]*xbf16", ir)
    views = re.findall(r"ttg\.memdesc_subslice (%[\w.]+)\[0, (0|64)\]", ir)
    assert len(views) == 2 and views[0][0] == views[1][0]
    assert {offset for _, offset in views} == {"0", "64"}
    assert kernel.metadata.tmem_size == 256


def test_compile_only_dot() -> None:

    @triton.jit
    def simple_dot(a_base, b_base, out):
        SIZE: tl.constexpr = 64
        a_ptr = a_base + tl.arange(0, SIZE)[:, None] * SIZE + tl.arange(0, SIZE)[None, :]
        b_ptr = b_base + tl.arange(0, SIZE)[:, None] * SIZE + tl.arange(0, SIZE)[None, :]
        a = tl.load(a_ptr)
        b = tl.load(b_ptr)
        c = tl.dot(a, b)
        out_ptr = out + tl.arange(0, SIZE)[:, None] * SIZE + tl.arange(0, SIZE)[None, :]
        tl.store(out_ptr, c)

    k = triton.compile(
        triton.compiler.ASTSource(fn=simple_dot, signature={"a_base": "*fp16", "b_base": "*fp16", "out": "*fp16"},
                                  constexprs={}), target=GPUTarget("cuda", 100, 32))
    ttgir = k.asm["ttgir"]
    pattern = (r"%(?P<A>\w+) = tt\.load"
               r"(.|\n)*?"
               r"%(?P<A_SHMEM>\w+) = ttg\.local_alloc %(?P=A)"
               r"(.|\n)*?"
               r"%(?P<B>\w+) = tt\.load"
               r"(.|\n)*?"
               r"%(?P<B_SHMEM>\w+) = ttg\.local_alloc %(?P=B)"
               r"(.|\n)*?"
               r"%(?P<TMEM_BASE>\w+) = ttng\.tmem_alloc"
               r"(.|\n)*?"
               r"ttng\.tc_gen5_mma %(?P=A_SHMEM), %(?P=B_SHMEM), %(?P=TMEM_BASE)"
               r"(.|\n)*?"
               r"ttng\.tmem_load %(?P=TMEM_BASE)")

    assert re.search(pattern, str(ttgir)), "The TTGIR does not match the expected pattern."

    ptx = k.asm["ptx"]
    pattern = (r"tcgen05\.alloc\.cta_group::1\.sync\.aligned\.shared::cta\.b32 \[%r\d+], 64"
               r"(.|\n)*"
               r"tcgen05\.relinquish_alloc_permit\.cta_group::1\.sync\.aligned"
               r"(.|\n)*"
               r"tcgen05\.st\.sync\.aligned\.16x32bx2.x32.b32"
               r"(.|\n)*"
               r"tcgen05\.mma\.cta_group::1.kind::f16"
               r"(.|\n)*"
               r"tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
               r"(.|\n)*"
               r"mbarrier.try_wait.parity.shared::cta.b64"
               r"(.|\n)*"
               r"tcgen05.ld.sync.aligned.16x32bx2.x32.b32"
               r"(.|\n)*"
               r"tcgen05.wait::ld.sync.aligned")
    assert re.search(pattern, str(ptx)), "The PTX does not match the expected pattern."
    # The tensor memory base address is read back from the last 4 bytes of shared memory.
    assert f"[global_smem+{k.metadata.shared - 4}]" in ptx
    assert k.asm["cubin"] != b""


def test_compile_only_k_loop() -> None:

    @triton.jit
    def k_loop(a_base, b_base, out, k_tiles):
        SIZE: tl.constexpr = 128
        offs_k = tl.arange(0, SIZE)
        c = tl.zeros((SIZE, SIZE), dtype=tl.float32)
        for k in range(k_tiles):
            a_ptr = a_base + tl.arange(0, SIZE)[:, None] * SIZE + offs_k[None, :]
            b_ptr = b_base + offs_k[:, None] * SIZE + tl.arange(0, SIZE)[None, :]
            offs_k = offs_k + SIZE
            a = tl.load(a_ptr)
            b = tl.load(b_ptr)
            c += tl.dot(a, b)
        out_ptr = out + tl.arange(0, SIZE)[:, None] * SIZE + tl.arange(0, SIZE)[None, :]
        tl.store(out_ptr, c)

    k = triton.compile(
        triton.compiler.ASTSource(fn=k_loop,
                                  signature={"a_base": "*fp16", "b_base": "*fp16", "out": "*fp16", "k_tiles":
                                             "i32"}, constexprs={}), target=GPUTarget("cuda", 100, 32))
    ttgir = k.asm["ttgir"]

    pattern = (r"%(?P<TMEM_BASE>\w+) = arith.constant dense<0.000000e\+00>"
               r"(.|\n)*?"
               r"%(?P<TMEM>\w+) = ttng\.tmem_alloc (%(?P=TMEM_BASE))?"
               r"(.|\n)*?"
               r"scf\.for"
               r"(.|\n)*?"
               r"%(?P<A>\w+) = tt\.load"
               r"(.|\n)*?"
               r"%(?P<A_SHMEM>\w+) = ttg\.local_alloc %(?P=A)"
               r"(.|\n)*?"
               r"%(?P<B>\w+) = tt\.load"
               r"(.|\n)*?"
               r"%(?P<B_SHMEM>\w+) = ttg\.local_alloc %(?P=B)"
               r"(.|\n)*?"
               r"ttng\.tc_gen5_mma %(?P=A_SHMEM), %(?P=B_SHMEM), %(?P=TMEM)"
               r"(.|\n)*?"
               r"scf\.yield")

    assert re.search(pattern, str(ttgir)), "The TTGIR does not match the expected pattern."
    assert k.asm["cubin"] != b""


def test_compile_only_dot_mxfp() -> None:

    @triton.jit
    def simple_dot_mxfp(a_base, b_base, a_scale, b_scale, out, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                        BLOCK_K: tl.constexpr):
        PACKED_BLOCK_K_A: tl.constexpr = BLOCK_K
        PACKED_BLOCK_K_B: tl.constexpr = BLOCK_K
        a_ptr = a_base + tl.arange(0, BLOCK_M)[:, None] * PACKED_BLOCK_K_A + tl.arange(0, PACKED_BLOCK_K_A)[None, :]
        b_ptr = b_base + tl.arange(0, PACKED_BLOCK_K_B)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]

        SCALE_BLOCK_K: tl.constexpr = BLOCK_K // 32
        scale_a_ptr = a_scale + tl.arange(0, BLOCK_M)[:, None] * SCALE_BLOCK_K + tl.arange(0, SCALE_BLOCK_K)[None, :]
        scale_b_ptr = b_scale + tl.arange(0, BLOCK_N)[:, None] * SCALE_BLOCK_K + tl.arange(0, SCALE_BLOCK_K)[None, :]

        a = tl.load(a_ptr)
        b = tl.load(b_ptr)
        a_scale = tl.load(scale_a_ptr)
        b_scale = tl.load(scale_b_ptr)
        c = tl.dot_scaled(a, a_scale, "e4m3", b, b_scale, "e4m3")
        out_ptr = out + tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
        tl.store(out_ptr, c)

    k = triton.compile(
        triton.compiler.ASTSource(
            fn=simple_dot_mxfp, signature={
                "a_base": "*u8", "b_base": "*u8", "a_scale": "*u8", "b_scale": "*u8", "out": "*fp32", "BLOCK_M":
                "constexpr", "BLOCK_N": "constexpr", "BLOCK_K": "constexpr"
            }, constexprs={"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}), target=GPUTarget("cuda", 100, 32))
    ttgir = k.asm["ttgir"]
    pattern = (r"ttng.tc_gen5_mma_scaled (.*) lhs = e4m3 rhs = e4m3")
    assert re.search(pattern, str(ttgir)), "The TTGIR does not match the expected pattern."

    ptx = k.asm["ptx"]
    pattern = (r"tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.block32")
    assert re.search(pattern, str(ptx)), "The PTX does not match the expected pattern."
    assert k.asm["cubin"] != b""


def test_signature_ordering():
    """
    Checks that ASTSource always uses the argument order from
    fn.arg_names and not the signature.
    """

    @triton.jit
    def kernel(a, o, N: tl.constexpr):
        tl.store(o + N, tl.load(a + N))

    # Add the arguments so the order always differs
    # from the order in fn.arg_names.
    signature = {}
    signature["N"] = "constexpr"
    signature["a"] = "*fp32"
    signature["o"] = "*fp32"
    src = ASTSource(
        fn=kernel,
        constexprs={"N": 32},
        signature=signature,
    )
    target = triton.runtime.driver.active.get_current_target()
    triton.compile(src=src, target=target)


def test_fp8_compiles_for_multiple_architectures_hip():
    """
    Validate FP8 compilation succeeds for architectures with different
    hardware support.

    gfx950 has native FP8 instructions; gfx942 does not and requires software
    conversion. Compiling for both in sequence must succeed for each target.
    """

    @triton.jit
    def fp8_convert(src, dst):
        idx = tl.arange(0, 64)
        tl.store(dst + idx, tl.load(src + idx).to(tl.float8e5))

    src = ASTSource(fn=fp8_convert, signature={"src": "*fp32", "dst": "*fp8e5"}, constexprs={})
    triton.compile(src, target=GPUTarget("hip", "gfx950", 64))
    triton.compile(src, target=GPUTarget("hip", "gfx942", 64))


def test_fp8_compiles_for_multiple_architectures_cuda():
    """
    Validate FP8 compilation succeeds for architectures with different
    hardware support.

    SM90 has native FP8 instructions; SM80 does not and requires software
    conversion. Compiling for both in sequence must succeed for each target.
    """

    @triton.jit
    def fp8_convert(src, dst):
        idx = tl.arange(0, 64)
        tl.store(dst + idx, tl.load(src + idx).to(tl.float8e5))

    src = ASTSource(fn=fp8_convert, signature={"src": "*fp32", "dst": "*fp8e5"}, constexprs={})
    triton.compile(src, target=GPUTarget("cuda", 90, 32))
    triton.compile(src, target=GPUTarget("cuda", 80, 32))


def test_ir_module_lifetime(tmp_path):
    import gc
    from triton._C.libtriton import ir
    from triton.compiler import make_backend

    @triton.jit
    def reduce_kernel(x_ptr, out_ptr, scale=1, BLOCK: tl.constexpr = 128):
        offs = tl.arange(0, BLOCK)
        x = tl.load(x_ptr + offs)
        acc = tl.sum(x, axis=0) * scale
        tl.store(out_ptr, acc)

    @triton.jit
    def invalid_kernel():
        return unknown_symbol  # noqa: F821

    target = GPUTarget("cuda", 90, 32)
    backend = make_backend(target)
    options = backend.parse_options({})
    codegen_fns = backend.get_codegen_implementation(options)
    module_map = backend.get_module_map()
    src = ASTSource(
        fn=reduce_kernel,
        signature={"x_ptr": "*fp32", "out_ptr": "*fp32", "scale": "i32", "BLOCK": "constexpr"},
        constexprs={"BLOCK": 128},
    )
    bad_src = ASTSource(fn=invalid_kernel, signature={}, constexprs={})

    ttir_file = tmp_path / "reduce.ttir"

    # 1. Verify created and parsed modules keep MLIRContext alive on their own
    #    (even without `mod.context`) and are cleanly reclaimed across GC cycles.
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    mod = src.make_ir(target, options, codegen_fns, module_map, ctx)
    ttir_file.write_text(str(mod))
    del mod.context, ctx
    gc.collect()
    assert "reduce_kernel" in str(mod)
    mod._self_cycle = mod
    del mod

    ctx2 = ir.context()
    ir.load_dialects(ctx2)
    backend.load_dialects(ctx2)
    parsed = ir.parse_mlir_module(str(ttir_file), ctx2)
    del ctx2
    gc.collect()
    assert "reduce_kernel" in str(parsed)
    parsed._self_cycle = parsed
    del parsed

    # 2. Verify exception path in AST codegen (raises before `module.context = context`).
    ctx3 = ir.context()
    ir.load_dialects(ctx3)
    backend.load_dialects(ctx3)
    with pytest.raises(triton.CompilationError):
        bad_src.make_ir(target, options, codegen_fns, module_map, ctx3)
    del ctx3

    gc.collect()


def test_ir_module_released_at_shutdown(tmp_path):
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent("""
        import triton
        import triton.language as tl
        from triton._C.libtriton import ir
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource, make_backend


        @triton.jit
        def kernel(x_ptr, out_ptr, BLOCK: tl.constexpr):
            tl.store(out_ptr, tl.sum(tl.load(x_ptr + tl.arange(0, BLOCK)), axis=0))


        target = GPUTarget("cuda", 90, 32)
        backend = make_backend(target)
        options = backend.parse_options({})
        context = ir.context()
        ir.load_dialects(context)
        backend.load_dialects(context)
        src = ASTSource(
            fn=kernel,
            signature={"x_ptr": "*fp32", "out_ptr": "*fp32", "BLOCK": "constexpr"},
            constexprs={"BLOCK": 128},
        )
        module = src.make_ir(
            target,
            options,
            backend.get_codegen_implementation(options),
            backend.get_module_map(),
            context,
        )  # alive until shutdown
    """)
    script = tmp_path / "keep_module.py"
    script.write_text(code)
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=True)
    assert "nanobind: leaked" not in result.stderr, result.stderr
