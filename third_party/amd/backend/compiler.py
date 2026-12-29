from triton.backends.compiler import BaseBackend, GPUTarget, Language
from triton._C.libtriton import ir, passes, llvm, amd
from triton import knobs
from triton._instrumentation import instrument as _instrument, is_enabled
from abc import ABC, abstractmethod
from dataclasses import dataclass
import ctypes
from typing import Any, Dict, Optional, Tuple
from types import ModuleType
import os
import sys
import hashlib
import tempfile
import re
import functools
import warnings
from pathlib import Path

instrument = functools.partial(_instrument, backend="amd")


def get_amd_codegen_path() -> str:
    if knobs.amd.codegen_path is not None:
        return knobs.amd.codegen_path
    if os.name == "nt":
        library = "triton_amd_codegen.dll"
    elif sys.platform == "darwin":
        library = "libtriton_amd_codegen.dylib"
    else:
        library = "libtriton_amd_codegen.so"
    return str(Path(__file__).parent / "lib" / library)


def get_amd_bitcode_path(name: str) -> str:
    libdir = Path(knobs.amd.bitcode_path) if knobs.amd.bitcode_path else Path(__file__).parent / "lib"
    return str(libdir / f"{name}.bc")


class _AMDGPUCodegenOptions(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("triple", ctypes.c_char_p),
        ("processor", ctypes.c_char_p),
        ("features", ctypes.c_char_p),
        ("abi", ctypes.c_char_p),
        ("flags", ctypes.c_char_p),
        ("disabled_passes", ctypes.c_char_p),
        ("enable_fp_fusion", ctypes.c_uint8),
        ("disable_optimization", ctypes.c_uint8),
        ("canonicalize_gep", ctypes.c_uint8),
        ("dump_ir", ctypes.c_uint8),
        ("enable_timing", ctypes.c_uint8),
        # Read only by triton_amdgpu_translate_mir_to_asm.
        ("enable_misched", ctypes.c_uint8),
        ("emit_object", ctypes.c_uint8),
    ]


@functools.lru_cache()
def _load_amd_codegen(path: str):
    mode = getattr(os, "RTLD_LOCAL", 0) | getattr(os, "RTLD_NOW", 0)
    library = ctypes.CDLL(path, mode=mode)
    library.triton_amdgpu_compile.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_AMDGPUCodegenOptions),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.triton_amdgpu_compile.restype = ctypes.c_int
    library.triton_amdgpu_assemble.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.triton_amdgpu_assemble.restype = ctypes.c_int
    library.triton_amdgpu_translate_to_mir.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_AMDGPUCodegenOptions),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.triton_amdgpu_translate_to_mir.restype = ctypes.c_int
    library.triton_amdgpu_translate_mir_to_asm.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_AMDGPUCodegenOptions),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.triton_amdgpu_translate_mir_to_asm.restype = ctypes.c_int
    library.triton_amdgpu_free.argtypes = [ctypes.c_void_p]
    library.triton_amdgpu_free.restype = None
    library.triton_amdgpu_revision.argtypes = []
    library.triton_amdgpu_revision.restype = ctypes.c_char_p
    return library


def get_amd_codegen_revision() -> str:
    return _load_amd_codegen(get_amd_codegen_path()).triton_amdgpu_revision().decode("utf-8")


def _serialize_for_amd_codegen(src: str, enable_fp_fusion: bool) -> bytes:
    # Express fusion permission in the IR because newer LLVM versions no
    # longer honor TargetOptions::AllowFPOpFusion during code generation.
    return llvm.to_bitcode(src, enable_fp_fusion)


def _codegen_options(triple: str, processor: str, features: str, *, flags: list[str], enable_fp_fusion: bool,
                     disable_optimization: bool = False, canonicalize_gep: bool = False, disabled_passes: str = "",
                     dump_ir: bool = False, enable_timing: bool = False, enable_misched: bool = False,
                     emit_object: bool = False) -> _AMDGPUCodegenOptions:
    return _AMDGPUCodegenOptions(
        # Must match codegenABIVersion in
        # third_party/amd/backend/codegen/amdgpu_codegen.cc.
        2,
        triple.encode("utf-8"),
        processor.encode("utf-8"),
        features.encode("utf-8"),
        b"",
        ",".join(flags).encode("utf-8"),
        disabled_passes.encode("utf-8"),
        enable_fp_fusion,
        disable_optimization,
        canonicalize_gep,
        dump_ir,
        enable_timing,
        enable_misched,
        emit_object,
    )


def _raise_codegen_error(library, error: ctypes.c_void_p, fallback: str):
    message = ctypes.string_at(error).decode("utf-8") if error.value else fallback
    if error.value:
        library.triton_amdgpu_free(error)
    revision = library.triton_amdgpu_revision().decode("utf-8")
    raise RuntimeError(f"AMD LLVM {revision}: {message}")


def compile_amdgpu(src: str, triple: str, processor: str, features: str, *, flags: list[str], enable_fp_fusion: bool,
                   disable_optimization: bool, canonicalize_gep: bool, disabled_passes: str, dump_ir: bool,
                   enable_timing: bool) -> str:
    library = _load_amd_codegen(get_amd_codegen_path())
    llvm_ir = _serialize_for_amd_codegen(src, enable_fp_fusion)
    options = _codegen_options(
        triple,
        processor,
        features,
        flags=flags,
        enable_fp_fusion=enable_fp_fusion,
        disable_optimization=disable_optimization,
        canonicalize_gep=canonicalize_gep,
        disabled_passes=disabled_passes,
        dump_ir=dump_ir,
        enable_timing=enable_timing,
    )
    assembly = ctypes.c_void_p()
    assembly_size = ctypes.c_size_t()
    error = ctypes.c_void_p()
    status = library.triton_amdgpu_compile(llvm_ir, len(llvm_ir), ctypes.byref(options), ctypes.byref(assembly),
                                           ctypes.byref(assembly_size), ctypes.byref(error))
    if status:
        _raise_codegen_error(library, error, "unknown AMD code-generation failure")
    try:
        return ctypes.string_at(assembly, assembly_size.value).decode("utf-8")
    finally:
        library.triton_amdgpu_free(assembly)


# Separates the MIR body from the scheduling DAG in a dumped MIR file. The
# marker is preceded by a bare `---`, which opens the YAML document the DAG text
# occupies; neither belongs to the MIR.
MIR_DAG_MARKER = "\n========== SCHEDULING DAG ==========\n"


def _strip_dag_section(text: str) -> str:
    """Return just the MIR body of a dumped MIR file."""
    body = text.split(MIR_DAG_MARKER, 1)[0]
    return body[:-len("---")] if body.endswith("---") else body


class MIRScheduler(ABC):
    """Reorders MIR in place of LLVM's machine scheduler.

    Name a subclass in TRITON_MIR_SCHEDULER as MODULE:CLASS to have it called
    once per kernel, between MIR generation and code generation. LLVM's machine
    scheduler is disabled when one is installed, so the returned order is final.
    """

    @abstractmethod
    def schedule(self, mir: str, dag: str, dump_file_id: str) -> str:
        """Return rescheduled MIR.

        `mir` and `dag` are the two halves of what TRITON_DUMP_MIR writes, and
        `dump_file_id` is the name it files them under, so a schedule database
        can be keyed the same way.

        Legality is the scheduler's responsibility: the result goes straight to
        the code generator, unchecked, exactly as TRITON_SWAP_MIR's does.
        """

    def cache_key(self) -> str:
        """Return a key covering whatever determines this scheduler's output.

        Scheduling runs inside a pipeline stage, and stages are skipped on a
        cache hit, so a schedule that changes without moving this key yields a
        stale binary. The default covers the class's identity only; override it
        to hash what the schedule is derived from, such as a schedule database.
        """
        return f"{type(self).__module__}:{type(self).__qualname__}"


@functools.lru_cache
def _mir_scheduler(scheduler_cls):
    """One instance per class, so cache_key() and schedule() see the same state."""
    return scheduler_cls()


def translate_to_mir(src: str, triple: str, processor: str, features: str, flags: list[str], enable_fp_fusion: bool,
                     dump_file_id: str, dump_dir: Optional[str], disabled_passes: str,
                     dump_ir: bool) -> tuple[str, str]:
    """Produce the pre-machine-scheduler MIR and its scheduling DAG.

    Runs on the AMD code generator's LLVM, the same one that produces the
    shipped AMDGCN, so the MIR describes what actually gets compiled.

    Writes the dump file only when dump_dir is set; TRITON_MIR_SCHEDULER needs
    the same two buffers without touching the filesystem.
    """
    library = _load_amd_codegen(get_amd_codegen_path())
    llvm_ir = _serialize_for_amd_codegen(src, enable_fp_fusion)
    options = _codegen_options(triple, processor, features, flags=flags, enable_fp_fusion=enable_fp_fusion,
                               disabled_passes=disabled_passes, dump_ir=dump_ir)
    mir = ctypes.c_void_p()
    mir_size = ctypes.c_size_t()
    dag = ctypes.c_void_p()
    dag_size = ctypes.c_size_t()
    error = ctypes.c_void_p()
    status = library.triton_amdgpu_translate_to_mir(llvm_ir, len(llvm_ir), ctypes.byref(options), ctypes.byref(mir),
                                                    ctypes.byref(mir_size), ctypes.byref(dag), ctypes.byref(dag_size),
                                                    ctypes.byref(error))
    if status:
        _raise_codegen_error(library, error, "unknown AMD MIR translation failure")
    try:
        mir_text = ctypes.string_at(mir, mir_size.value).decode("utf-8")
        dag_text = ctypes.string_at(dag, dag_size.value).decode("utf-8")
    finally:
        library.triton_amdgpu_free(mir)
        library.triton_amdgpu_free(dag)

    if dump_dir is not None:
        dump_filename = os.path.join(dump_dir, dump_file_id + ".txt")
        with open(dump_filename, "w") as dump_file:
            dump_file.write(mir_text)
            dump_file.write("---")
            dump_file.write(MIR_DAG_MARKER)
            dump_file.write(dag_text)
        print(f"MIR dumped to: {dump_filename}", file=sys.stderr)
    return mir_text, dag_text


def translate_mir_to_asm(mir_path: str, triple: str, processor: str, features: str, flags: list[str],
                         enable_fp_fusion: bool, is_object: bool, enable_misched: bool, dump_ir: bool) -> str:
    """Resume code generation from a dumped (and possibly rescheduled) MIR file."""
    with open(mir_path, "r") as mir_file:
        mir_text = mir_file.read()
    return translate_mir_text_to_asm(mir_text, triple, processor, features, flags, enable_fp_fusion, is_object,
                                     enable_misched, dump_ir)


def translate_mir_text_to_asm(mir_text: str, triple: str, processor: str, features: str, flags: list[str],
                              enable_fp_fusion: bool, is_object: bool, enable_misched: bool, dump_ir: bool) -> str:
    """Resume code generation from in-memory MIR."""
    library = _load_amd_codegen(get_amd_codegen_path())
    # Drop the scheduling DAG section translate_to_mir appended; it is our own
    # annotation, not MIR.
    source = _strip_dag_section(mir_text).encode("utf-8")
    options = _codegen_options(
        triple,
        processor,
        features,
        flags=flags,
        enable_fp_fusion=enable_fp_fusion,
        enable_misched=enable_misched,
        emit_object=is_object,
        dump_ir=dump_ir,
    )
    output = ctypes.c_void_p()
    output_size = ctypes.c_size_t()
    error = ctypes.c_void_p()
    status = library.triton_amdgpu_translate_mir_to_asm(source, len(source), ctypes.byref(options),
                                                        ctypes.byref(output), ctypes.byref(output_size),
                                                        ctypes.byref(error))
    if status:
        _raise_codegen_error(library, error, "unknown AMD MIR code-generation failure")
    try:
        return ctypes.string_at(output, output_size.value).decode("utf-8")
    finally:
        library.triton_amdgpu_free(output)


def assemble_amdgcn(assembly: str, processor: str, features: str) -> bytes:
    library = _load_amd_codegen(get_amd_codegen_path())
    source = assembly.encode("utf-8")
    object_file = ctypes.c_void_p()
    object_size = ctypes.c_size_t()
    error = ctypes.c_void_p()
    status = library.triton_amdgpu_assemble(
        source,
        len(source),
        amd.get_target_triple(processor).encode("utf-8"),
        processor.encode("utf-8"),
        features.encode("utf-8"),
        ctypes.byref(object_file),
        ctypes.byref(object_size),
        ctypes.byref(error),
    )
    if status:
        message = ctypes.string_at(error).decode("utf-8") if error.value else "unknown AMD assembly failure"
        if error.value:
            library.triton_amdgpu_free(error)
        revision = library.triton_amdgpu_revision().decode("utf-8")
        raise RuntimeError(f"AMD LLVM {revision}: {message}")
    try:
        return ctypes.string_at(object_file, object_size.value)
    finally:
        library.triton_amdgpu_free(object_file)


def get_min_dot_size(target: GPUTarget):
    # We fallback to use FMA and cast arguments if certain configurations is
    # not supported natively by matrix core units.
    return lambda lhs_type, rhs_type: (1, 1, 1)


def is_pingpong_schedule_enabled(arch, use_async_copy):
    return (arch == "gfx942" or (arch == "gfx950" and use_async_copy is True)) \
        if knobs.amd.use_block_pingpong is None else knobs.amd.use_block_pingpong


def is_in_thread_transpose_enabled(arch):
    return (arch == "gfx942" or "gfx110" in arch or "gfx115" in arch or "gfx117" in arch or "gfx120" in arch) \
        if knobs.amd.use_in_thread_transpose is None else knobs.amd.use_in_thread_transpose


def is_async_copy_enabled(base_arch):
    return (base_arch in ["gfx950", "gfx1250"]) if knobs.amd.use_async_copy is None else knobs.amd.use_async_copy


def is_coexec_scheduler_enabled(base_arch):
    if knobs.amd.use_coexec_scheduler is not None:
        return knobs.amd.use_coexec_scheduler
    return base_arch == "gfx1250"


def is_expert_scheduling_enabled(base_arch):
    if knobs.amd.use_expert_scheduling is not None:
        return knobs.amd.use_expert_scheduling
    return base_arch == "gfx1250"


def get_llvm_flags(options):
    """LLVM command line flags for every LLVM pipeline run of a compilation.

    Each flag is either a bare option name, which is set to true, or
    "name=value". These are process-wide LLVM options: compilations sharing a
    process can only run in parallel while they use identical flags. Prefer
    per-function LLVM attributes (see make_llir) whenever LLVM offers one.
    """
    flags = []
    # InstCombine folds an extractelement/insertelement chain into a single
    # shufflevector only if SimplifyDemandedVectorElts can walk the whole
    # chain, and its depth limit defaults to 10. 32 covers the chain without
    # deepening the recursion further than needed.
    flags.append("instcombine-simplify-vector-elts-depth=32")
    # Discourage VGPR reuse that creates VALU-to-DS WAR hazards and requires
    # s_wait_alu va_vdst waits in expert scheduling mode.
    if options.arch == "gfx1250" and is_expert_scheduling_enabled(options.arch):
        flags.append("amdgpu-anti-hints-for-va-vdst")
    # User-requested options come last so they override the defaults above.
    flags.extend(f"{name}={value}" for name, value in options.llvm_cl_opts)
    return flags


def is_fpsan_supported(base_arch):
    return base_arch in ["gfx942", "gfx950", "gfx1250"]


def is_consan_supported(base_arch):
    return base_arch == "gfx1250"


def is_gsan_supported(base_arch):
    return base_arch == "gfx1250"


def _reserve_gsan_lds(mod, options):
    """Grow the kernel's LDS to the GSan per-CTA reservation.

    AMD LDS is static, so the reservation must be part of the kernel's own LDS
    to limit residency; the launcher does not request dynamic LDS.
    """
    # Upper bound on the static LDS of the GSan device library (its block slot
    # index) plus LLVM's alignment padding next to Triton's 16-byte aligned LDS.
    runtime_lds_bytes = 16
    kernel_lds = mod.get_int_attr("ttg.shared") or 0
    available = options.min_shared_mem - runtime_lds_bytes
    if kernel_lds > available:
        raise RuntimeError(f"GSan: kernel needs {kernel_lds} B LDS plus {runtime_lds_bytes} B for the GSan "
                           f"runtime, exceeding the {options.min_shared_mem} B limit")
    mod.set_attr("ttg.shared", ir.builder(mod.context).get_int32_attr(available))


def _parse_llvm_key_values(attrs, bare_value=""):
    if not isinstance(attrs, str):
        return tuple(attrs)
    parsed = []
    for attr in attrs.split(","):
        name, sep, value = attr.partition("=")
        name = name.strip()
        if name:
            parsed.append((name, value.strip() if sep else bare_value))
    return tuple(parsed)


@functools.lru_cache(None)
def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@dataclass(frozen=True)
class HIPOptions:
    num_warps: int = 4
    waves_per_eu: int = 0
    num_stages: int = 2
    num_ctas: int = 1
    extern_libs: dict = None
    debug: bool = False
    sanitize_overflow: bool = True
    arch: str = None
    # We have native support for OCP fp8 variants since CDNA4/RDNA4. For earlier generations,
    # we software emulate the support for them.
    # UZ fp8 variants (fp8e4b8 and fp8e5b16) are natively supported for CDNA3. For other
    # architectures they are software emulated.
    supported_fp8_dtypes: Tuple[str] = ("fp8e4nv", "fp8e5", "fp8e5b16", "fp8e4b8")
    deprecated_fp8_dot_operand_dtypes: Tuple[str] = ()
    default_dot_input_precision: str = "ieee"
    allowed_dot_input_precisions: Tuple[str] = ("ieee", 'bf16x3', 'bf16x6')
    enable_fp_fusion: bool = False
    launch_cooperative_grid: bool = False
    matrix_instr_nonkdim: int = 0
    kpack: int = 1
    allow_flush_denorm: bool = False
    max_num_imprecise_acc_default: int = 0
    backend_name: str = 'hip'
    instrumentation_mode: str = ""
    fpsan_homomorphic_casts: bool = False
    # WGP/CU execution mode for gfx11 and gfx120x; ignored on other targets.
    wgp_cu_mode: str = "wgp"
    # GSan's per-block LDS reservation; 0 without GSan.
    min_shared_mem: int = 0

    # Experimental hint for how the AMD backend schedules a kernel's instructions. The only
    # recognized value is "mfma-schedule" (gfx942 and gfx950): run the MFMA scheduler on the optimized
    # LLVM IR. It interleaves the MFMAs of each hot loop with the memory operations that are
    # independent of them, keeping the matrix unit busy, and pins that order with
    # llvm.amdgcn.sched.barrier so LLVM's machine schedulers preserve it. Kernels without an
    # eligible loop are left untouched. MFMA accumulators pinned with `cd_regclass` keep their
    # pins next to the moved MFMAs.
    schedule_hint: str = ''

    # Experimental: intended for development and debugging; may change or be removed without notice.
    # Comma-separated LLVM function attributes; bare names are emitted as valueless attributes.
    # Example: llvm_fn_attrs="amdgpu-sched-strategy=iterative-ilp,noinline"
    llvm_fn_attrs: str | Tuple[Tuple[str, str], ...] = ""

    # Experimental: intended for development and debugging; may change or be removed without notice.
    # Comma-separated LLVM command line options applied to every LLVM pipeline run of this kernel;
    # bare names are set to true. Option names omit the leading dash.
    # Example: llvm_cl_opts="amdgpu-use-amdgpu-trackers,unroll-threshold=150"
    llvm_cl_opts: str | Tuple[Tuple[str, str], ...] = ""

    def __post_init__(self):
        if self.wgp_cu_mode not in ("wgp", "cu"):
            raise ValueError("wgp_cu_mode must be 'wgp' or 'cu'")
        # The arch without the "-strict" suffix.
        base_arch = self.arch.removesuffix("-strict")
        object.__setattr__(self, 'base_arch', base_arch)
        gfx_major = int(base_arch[3:-2])  # Drop "gfx" prefix and minor/patch number
        warp_size = 32 if gfx_major >= 10 else 64
        object.__setattr__(self, 'warp_size', warp_size)
        assert self.num_warps > 0 and (self.num_warps & (self.num_warps - 1)) == 0, \
            "num_warps must be a power of 2"

        if (self.arch == 'gfx950') and (self.kpack != 1):
            warnings.warn(
                f"kpack is deprecated starting from gfx950 and will be removed in later releases. So for now kpack = {self.kpack} will be overwritten to 1 to make transitioning easier."
            )
            object.__setattr__(self, 'kpack', 1)

        object.__setattr__(self, 'llvm_fn_attrs', _parse_llvm_key_values(self.llvm_fn_attrs))
        object.__setattr__(self, 'llvm_cl_opts', _parse_llvm_key_values(self.llvm_cl_opts, bare_value="true"))

        extern_libs = {} if self.extern_libs is None else dict(self.extern_libs)
        if is_enabled(self, "gsan"):
            if not is_gsan_supported(self.base_arch):
                raise ValueError(f"GSan is not supported on {self.arch}; only gfx1250 is supported")
            if knobs.compilation.enable_asan:
                raise ValueError("GSan cannot be combined with AddressSanitizer (TRITON_ENABLE_ASAN)")
            if self.num_ctas != 1:
                raise ValueError("GSan on AMD does not support multi-CTA launches yet")
            # Reserve all gfx1250 LDS to limit how many blocks are resident at once.
            object.__setattr__(self, 'min_shared_mem', 320 * 1024)
            # Built by Triton itself, so it is not affected by the bitcode path knob.
            gsan_lib = Path(__file__).parent / "lib" / "gsan-gfx1250.bc"
            if not gsan_lib.exists():
                raise FileNotFoundError(f"GSan device library is missing at {gsan_lib}. "
                                        "Rebuild Triton with TRITON_BUILD_AMD_GSAN_RUNTIME=ON to generate it.")
            extern_libs['gsan'] = str(gsan_lib)
        for lib in ["ocml", "ockl"]:
            extern_libs[lib] = get_amd_bitcode_path(lib)
        object.__setattr__(self, 'extern_libs', tuple(extern_libs.items()))

    def hash(self):
        hash_dict = dict(self.__dict__)
        # Linking is order-sensitive when libraries provide overlapping symbols.
        hash_dict["extern_libs"] = tuple((k, file_hash(v)) for k, v in hash_dict["extern_libs"])
        key = "_".join([f"{name}-{val}" for name, val in sorted(hash_dict.items())])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


class HIPBackend(BaseBackend):
    supports_native_tensor_specialization = False

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == 'hip'

    def __init__(self, target: GPUTarget) -> None:
        if not isinstance(target.warp_size, int):
            try:
                warp_size = int(target.warp_size)
            except ValueError:
                raise ValueError(f"HIP backend expects a numeric warp_size, got '{target.warp_size}'")
            target = GPUTarget(target.backend, target.arch, warp_size)

        super().__init__(target)
        assert isinstance(target.arch, str)
        self.binary_ext = "hsaco"

    def get_target_name(self, options) -> str:
        return f"hip:{options.arch}"

    def parse_options(self, opts) -> Any:
        # Enable debug mode for ConSan, so device-side assertions are not optimized out
        if is_enabled(opts, "consan"):
            opts["debug"] = True
            opts["sanitize_overflow"] = False

        args = {'arch': knobs.runtime.override_arch or self.target.arch}
        if opts.get("schedule_hint", "") not in ("", "mfma-schedule"):
            raise ValueError(f"schedule_hint: unknown value {opts['schedule_hint']!r}; supported: 'mfma-schedule'")

        if opts.get("num_ctas", 1) > 1 and not amd.supports_multi_cta_launch(self.target.arch):
            raise ValueError(f"num_ctas > 1 not supported on {self.target.arch}")

        # Enable XF32 (TF32) for CDNA3 GPUs
        if self.target.arch == 'gfx942':
            allowed_dot_input_precisions = set(HIPOptions.allowed_dot_input_precisions)
            allowed_dot_input_precisions.update({'tf32'})
            args["allowed_dot_input_precisions"] = tuple(sorted(allowed_dot_input_precisions))

        if "supported_fp8_dtypes" not in opts:
            args["supported_fp8_dtypes"] = tuple(sorted(HIPOptions.supported_fp8_dtypes))

        if self.target.arch == 'gfx950':
            deprecated_fp8_dot_operand_dtypes = set(HIPOptions.deprecated_fp8_dot_operand_dtypes)
            deprecated_fp8_dot_operand_dtypes.update({"fp8e5b16", "fp8e4b8"})
            args["deprecated_fp8_dot_operand_dtypes"] = tuple(sorted(deprecated_fp8_dot_operand_dtypes))

        args.update({k: opts[k] for k in HIPOptions.__dataclass_fields__.keys() if k in opts and opts[k] is not None})
        args["enable_fp_fusion"] = knobs.language.fp_fusion_enabled(args.get("enable_fp_fusion"))
        return HIPOptions(**args)

    def pack_metadata(self, metadata):
        return (
            metadata.num_warps,
            metadata.num_ctas,
            metadata.shared,
        )

    def get_codegen_implementation(self, options):
        return {"min_dot_size": get_min_dot_size(self.target)}

    def get_module_map(self) -> Dict[str, ModuleType]:
        from triton.language.extra.hip import libdevice

        return {"triton.language.extra.libdevice": libdevice}

    def load_dialects(self, ctx):
        amd.load_dialects(ctx)
        instrument(ctx, point="load-dialects")

    @staticmethod
    def is_within_2gb(arg):
        if hasattr(arg, "ptr_range"):
            return arg.ptr_range() <= amd.DEFAULT_BUFFER_SIZE_BYTES
        # Recognize torch.Tensor subclasses without importing torch during compilation.
        is_torch_tensor = any(cls.__module__ == "torch" and cls.__qualname__ == "Tensor" for cls in type(arg).__mro__)
        if is_torch_tensor and hasattr(arg, "untyped_storage"):
            return arg.untyped_storage().size() <= amd.DEFAULT_BUFFER_SIZE_BYTES
        return False

    @staticmethod
    def parse_attr(desc):
        ret = BaseBackend.parse_attr(desc)
        if "S" in desc:
            ret += [["tt.pointer_range", 32]]
        return ret

    @staticmethod
    def get_tensor_specialization(arg, **kwargs):
        ret = BaseBackend.get_tensor_specialization(arg, **kwargs)
        if knobs.amd.use_buffer_ops and HIPBackend.is_within_2gb(arg):
            ret += "S"
        return ret

    @staticmethod
    def make_ttir(mod, metadata, options):
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        passes.common.add_inliner(pm)
        if not amd.supports_tdm(options.arch):
            passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_combine(pm)
        passes.ttir.add_reorder_broadcast(pm)
        passes.common.add_cse(pm)
        passes.ttir.add_triton_licm(pm)
        passes.common.add_symbol_dce(pm)
        passes.ttir.add_loop_unroll(pm)
        pm.run(mod, 'make_ttir')
        return mod

    @staticmethod
    def make_ttgir(mod, metadata, options):
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        passes.ttir.add_convert_to_ttgpuir(pm, f"hip:{options.arch}", options.num_warps, options.warp_size,
                                           options.num_ctas)
        pm.run(mod, 'make_ttgir_early')
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        emuTF32 = False
        passes.ttgpuir.add_coalesce(pm)
        passes.ttgpuir.add_f32_dot_tc(pm, emuTF32)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        passes.ttgpuir.add_optimize_thread_locality(pm)
        amd.passes.ttgpuir.add_accelerate_matmul(pm, options.arch, options.matrix_instr_nonkdim, options.kpack)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        amd.passes.ttgpuir.add_optimize_epilogue(pm)
        amd.passes.ttgpuir.add_optimize_dot_operands(pm, options.arch)
        amd.passes.ttgpuir.add_hoist_layout_conversions(pm)
        amd.passes.ttgpuir.add_sink_layout_conversions(pm)

        passes.ttgpuir.add_fuse_nested_loops(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_triton_licm(pm)
        passes.common.add_canonicalizer(pm)

        # Block pingpong's conditional barriers are not validated with GSan.
        gsan = is_enabled(options, "gsan")
        use_async_copy = is_async_copy_enabled(options.base_arch)
        use_block_pingpong = is_pingpong_schedule_enabled(options.arch, use_async_copy) and not gsan
        amd.passes.ttgpuir.add_optimize_descriptor_encoding(pm)
        if amd.supports_tdm(options.arch):
            amd.passes.ttgpuir.add_expand_tdm_reduce(pm)
        amd.passes.ttgpuir.add_schedule_loops(pm, options.num_stages)
        amd.passes.ttgpuir.add_pipeline(pm, use_async_copy, use_block_pingpong)
        if use_async_copy:
            amd.passes.ttgpuir.add_coalesce_async_copy(pm, options.arch)
        amd.passes.ttgpuir.add_convert_to_tensor_ops(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        passes.ttgpuir.add_reduce_data_duplication(pm)
        if is_in_thread_transpose_enabled(options.arch):
            amd.passes.ttgpuir.add_in_thread_transpose(pm)
            passes.ttgpuir.add_remove_layout_conversions(pm)
        if use_block_pingpong and options.num_stages > 1:
            amd.passes.ttgpuir.add_block_pingpong(pm, options.num_stages)

        if knobs.amd.use_buffer_ops:
            amd.passes.ttgpuir.add_canonicalize_pointers(pm)
            passes.common.add_canonicalizer(pm)
            amd.passes.ttgpuir.add_convert_to_buffer_ops(
                pm,
                options.arch,
                knobs.amd.use_buffer_atomics,
                knobs.amd.buffer_ops_analyze_small_tensor_range,
            )
            amd.passes.ttgpuir.add_optimize_buffer_op_ptr(pm)

        amd.passes.ttgpuir.add_fold_true_cmpi(pm)
        amd.passes.ttgpuir.add_prepare_if_combining(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)
        if is_enabled(options, "fpsan") and is_fpsan_supported(options.base_arch):
            amd.passes.ttgpuir.add_fp_sanitizer(pm)
            passes.ttgpuir.add_fp_sanitizer(pm, options.fpsan_homomorphic_casts)
        pm.run(mod, 'make_ttgir')
        metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
        return mod

    @staticmethod
    def gluon_to_ttgir(src, metadata, options):
        mod = src
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()

        passes.gluon.add_inliner(pm)
        passes.gluon.add_infer_coalesced_encodings(pm)
        passes.gluon.add_resolve_auto_encodings(pm)
        passes.common.add_sccp(pm)
        passes.ttir.add_loop_aware_cse(pm)
        passes.gluon.add_canonicalizer(pm)
        passes.ttir.add_loop_unroll(pm)
        passes.ttgpuir.add_combine_tensor_select_and_if(pm)
        if is_enabled(options, "fpsan") and is_fpsan_supported(options.base_arch):
            passes.common.add_symbol_dce(pm)
        amd.passes.ttgpuir.add_warp_pipeline(pm)
        passes.ttgpuir.add_allocate_warp_groups(pm)

        if is_enabled(options, "fpsan") and is_fpsan_supported(options.base_arch):
            amd.passes.ttgpuir.add_fp_sanitizer(pm)
            passes.ttgpuir.add_fp_sanitizer(pm, options.fpsan_homomorphic_casts)

        pm.run(mod, 'gluon_to_ttgir')
        metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
        return mod

    @staticmethod
    def make_llir(src, metadata, options):
        mod = src
        # TritonGPU -> LLVM-IR (MLIR)
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()

        if is_enabled(options, "gsan"):
            # Reject global-memory ops GSan cannot check, then rewrite buffer
            # ops and direct async copies into GSan ops. Runs before
            # shared-memory allocation, since GSan adds layout conversions and
            # LDS-scratch atomics. Kernels supplied as LLIR/AMDGCN, and
            # accesses added by later hooks, are unchecked.
            amd.passes.ttgpuir.add_gsan_instrument(pm)
            passes.ttgpuir.add_global_sanitizer(pm)

        amd.passes.ttgpuir.add_update_async_wait_count(pm, options.arch)
        amd.passes.ttgpuir.add_warp_pipeline_conversion(pm, options.arch)
        passes.convert.add_scf_to_cf(pm)
        passes.gluon.add_inliner(pm)
        passes.convert.add_index_to_llvmir(pm)

        # Reserve LDS space for ConSan captures before allocation computes offsets.
        if is_enabled(options, "consan") and is_consan_supported(options.base_arch):
            passes.ttgpuir.add_prepare_consan_captures(pm, "amd")
        amd.passes.ttgpuir.add_allocate_shared_memory(pm, options.arch)
        # Instrumentation point here so an extension can override IRs above (e.g., ttir and ttgir).
        instrument(pm, point="ttgpuir-to-llvmir", context=mod.context)
        amd.passes.ttgpuir.add_membar(pm, options.arch)
        if is_enabled(options, "consan") and is_consan_supported(options.base_arch):
            passes.ttgpuir.add_concurrency_sanitizer(pm)
            passes.gluon.add_canonicalizer(pm)
            passes.common.add_cse(pm)
        passes.ttgpuir.add_allocate_global_scratch_memory(pm)
        amd.passes.ttgpuir.add_lower_global_reduce(pm)
        if is_enabled(options, "gsan"):
            pm.run(mod, 'make_llir.gsan_reserve_lds')
            _reserve_gsan_lds(mod, options)
            pm = ir.pass_manager(mod.context)
            pm.enable_debug()
        ## __HIP_FTZ is used to control the denorm flushing behavior of exp2 op as follows:
        ## 1. If __HIP_FTZ = 1, exp2 flushes denorms in input and output regardless
        ##    of the value of kernel arg `allow_flush_denorm`.
        ## 2. If __HIP_FTZ = 0, whether exp2 flushes denorms in input and output
        ##    depends on the value of kernel arg `allow_flush_denorm`.
        ## 3. __HIP_FTZ is default to 1 and not exposed as a kernel argument.
        ##    For now it is used as a controller for developers only.
        __HIP_FTZ = True
        amd.passes.ttgpuir.add_to_llvmir(pm, options.arch, __HIP_FTZ, options.wgp_cu_mode == "cu")
        # Lower Proton segment values before warp specialization captures partition operands.
        instrument(pm, point="llvmir-to-llvm", context=mod.context)
        amd.passes.ttgpuir.add_warp_specialize_to_llvm(pm, options.arch)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)

        passes.convert.add_cf_to_llvmir(pm)
        passes.convert.add_arith_to_llvmir(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)

        if not knobs.compilation.disable_line_info and not knobs.compilation.dump_ir_extract_di_local_variables:
            passes.llvmir.add_di_scope(pm)

        amd.passes.ttgpuir.add_builtin_func_to_llvmir(pm, options.arch, __HIP_FTZ)
        # Cleanup leftover unrealized_conversion_casts before converted to LLVM.
        passes.convert.add_reconcile_unrealized_casts(pm)
        pm.run(mod, 'make_llir')

        if knobs.compilation.dump_ir_extract_di_local_variables:
            # comments below on why separate it
            if not knobs.compilation.disable_line_info:
                pm = ir.pass_manager(mod.context)
                pm.enable_debug()
                passes.llvmir.add_di_scope(pm)
                pm.run(mod, 'make_llir.disable_line_info')

            # insert dbg intrinsic with several DI Attribute including source
            # var name and type info note: unknown reason for now, but this
            # pass and add_di_scope has to be run separately, otherwise if we
            # put them into previous pipeline, it trigger a segmentfault without
            # any error message; could be due to a bug in mlir or pybind11
            pm = ir.pass_manager(mod.context)
            pm.enable_debug()
            passes.llvmir.add_di_local_variable(pm)
            pm.run(mod, 'make_llir.dump_ir_extract_di_local_variables')

        # LLVM-IR (MLIR) -> LLVM-IR (LLVM)
        llvm.init_targets()
        context = llvm.context()
        llvm_mod = llvm.to_module(mod, context)
        target_triple = amd.get_target_triple(options.arch)
        amd.attach_target_triple(llvm_mod, options.arch)
        target_features = ''
        if knobs.compilation.enable_asan:
            target_features = '+xnack'
        llvm.attach_datalayout(llvm_mod, target_triple, options.arch, target_features, get_llvm_flags(options))

        # Set various control constants on the LLVM module so that device
        # libraries can resolve references to them.
        amd.set_isa_version(llvm_mod, options.arch)
        amd.set_abi_version(llvm_mod, 500)
        amd.set_bool_control_constant(llvm_mod, "__oclc_finite_only_opt", False)
        amd.set_bool_control_constant(llvm_mod, "__oclc_correctly_rounded_sqrt32", True)
        amd.set_bool_control_constant(llvm_mod, "__oclc_unsafe_math_opt", False)
        amd.set_bool_control_constant(llvm_mod, "__oclc_wavefrontsize64", options.warp_size == 64)

        # Set kernel attributes first given this may affect later optimizations.
        # The kernel is the only non-declaration function with external linkage;
        # instrumentation helpers (e.g. ConSan) use internal linkage.
        kernel_fn = next(
            (fn for fn in llvm_mod.get_functions() if not fn.is_declaration() and fn.is_external_linkage()), None)
        if not kernel_fn:
            raise RuntimeError("Could not find kernel function")
        kernel_fn.set_calling_conv(amd.CALLING_CONV_AMDGPU_KERNEL)

        cluster_dim = metadata["num_ctas"]
        kernel_fn.add_fn_attr("amdgpu-cluster-dims", f"{cluster_dim},1,1")
        # warp-specialization mutates num_warps
        total_warps_num = options.num_warps
        total_num_warps = src.get_int_attr("ttg.total-num-warps")
        if total_num_warps is not None:
            total_warps_num = total_num_warps
        kernel_fn.add_fn_attr("amdgpu-flat-work-group-size", f"1,{total_warps_num*options.warp_size}")
        kernel_fn.add_fn_attr("uniform-work-group-size", "true")
        # "amdgpu-waves-per-eu"="<min>[,<max>]" allows controlling the minimal and (optional)
        # maximal number of waves per SIMD. If <max> is omitted, then no restriction other than
        # whatever allowed by the hardware for occupancy.
        # Specifying "N,N" forces LLVM to focus on a single register budget, simplifies some
        # heuristics and may improve scheduling.
        if options.waves_per_eu != 0:
            kernel_fn.add_fn_attr("amdgpu-waves-per-eu", f"{options.waves_per_eu},{options.waves_per_eu}")

        if is_coexec_scheduler_enabled(options.base_arch) and options.num_warps <= 4:
            kernel_fn.add_fn_attr("amdgpu-sched-strategy", "coexec")

        denormal_mode = "preserve-sign" if options.allow_flush_denorm else "ieee"
        kernel_fn.add_fn_attr("denormal-fp-math-f32", denormal_mode)

        if knobs.compilation.enable_asan:
            kernel_fn.add_fn_target_feature("+xnack")
            kernel_fn.add_fn_asan_attr()
        if options.wgp_cu_mode == "cu":
            if knobs.compilation.enable_asan:
                raise ValueError("wgp_cu_mode='cu' is not supported together with TRITON_ENABLE_ASAN")
            if any(name == "target-features" for name, _ in options.llvm_fn_attrs):
                raise ValueError("llvm_fn_attrs cannot override 'target-features' when wgp_cu_mode='cu'")
            kernel_fn.add_fn_target_feature("+cumode")

        # Hint the compiler that we'd like the firmware to set the kernel arguments
        # to user SGPRs so that the kernel does not need to s_load its arguments
        # from memory.
        amd.set_all_fn_arg_inreg(kernel_fn)

        # Builtin device libraries are compiled for a generic target, so give
        # them the kernel's final target settings. User-provided attributes are
        # applied to the kernel after linking, so honor their override here.
        target_cpu = kernel_fn.get_fn_attr('target-cpu') or ''
        target_features = kernel_fn.get_fn_attr('target-features') or ''
        for name, value in options.llvm_fn_attrs:
            if name == 'target-cpu':
                target_cpu = value
            elif name == 'target-features':
                target_features = value
        # An absent or empty per-function CPU uses the target-machine default.
        target_cpu = target_cpu or options.arch

        if knobs.compilation.enable_asan:
            llvm.link_extern_libs(llvm_mod, [get_amd_bitcode_path("asanrtl")])
            libraries = [(name, get_amd_bitcode_path(name)) for name in ("ocml", "ockl")]
        else:
            # LinkOnlyNeeded imports only referenced symbols, so link ocml and
            # ockl after the libraries that call them (e.g. the GSan runtime).
            link_order = {"ocml": 1, "ockl": 2}
            libraries = sorted(options.extern_libs, key=lambda lib: link_order.get(lib[0], 0))
        bundled_libdir = Path(__file__).parent / 'lib'
        for name, path in libraries:
            if not knobs.compilation.enable_asan and not amd.need_extern_lib(llvm_mod, name):
                continue
            # Only retarget the ocml/ockl bitcode that ships with Triton as it
            # is built for a generic target, so it is safe to stamp the kernel's
            # target-cpu/target-features onto it. Libraries from anywhere else
            # are linked as-is, keeping their own target attributes.
            if name in ('ocml', 'ockl') and Path(path).resolve() == (bundled_libdir / f'{name}.bc').resolve():
                llvm.link_extern_libs(llvm_mod, [path], target_cpu=target_cpu, target_features=target_features)
            else:
                llvm.link_extern_libs(llvm_mod, [path])

        if is_expert_scheduling_enabled(options.base_arch):
            # LLVM reads this attribute per function. Apply it after linking so
            # external device-library definitions are covered as well.
            for fn in llvm_mod.get_functions():
                if not fn.is_declaration():
                    fn.add_fn_attr("amdgpu-expert-scheduling-mode", "true")

        # Apply user-provided attributes after every attribute managed above so
        # that they take precedence.
        for name, value in options.llvm_fn_attrs:
            kernel_fn.remove_fn_attr(name)
            kernel_fn.add_fn_attr(name, value)

        llvm.optimize_module(llvm_mod, llvm.OPTIMIZE_O3, options.arch, '', get_llvm_flags(options),
                             options.enable_fp_fusion, disable_vector_combine=True)

        # Architectures with architected SGPRs store the workgroup id in ttmp9 (X) and ttmp7 (Y[15:0], Z[31:16]).
        # These attributes are used to determine if Z should be masked out when loading Y. They are inferred during
        # optimize_module from calls to @llvm.amdgcn.workgroup.id.x/y/z(). We cannot rely on this because a
        # dispatch dimensions might be used even if there is no program_id() call for it.
        # Attributes provided through llvm_fn_attrs are kept.
        if amd.has_architected_sgprs(options.arch):
            user_attrs = {name for name, _ in options.llvm_fn_attrs}
            for dim in "xyz":
                attr = f"amdgpu-no-workgroup-id-{dim}"
                if attr not in user_attrs:
                    kernel_fn.remove_fn_attr(attr)

        # Opt-in MFMA scheduler, see the schedule_hint option (validated in parse_options).
        if options.schedule_hint == "mfma-schedule" and options.arch in ("gfx942", "gfx950"):
            amd.add_mfma_mem_schedule_pass(kernel_fn, options.arch)
        if options.arch == "gfx950":
            amd.add_mfma_valu_schedule_pass(kernel_fn)

        # Get some metadata
        metadata["num_warps"] = total_warps_num
        metadata["shared"] = src.get_int_attr("ttg.shared")
        metadata["global_scratch_size"] = src.get_int_attr("ttg.global_scratch_memory_size")
        metadata["global_scratch_align"] = src.get_int_attr("ttg.global_scratch_memory_alignment")
        metadata["profile_scratch_size"] = src.get_int_attr("ttg.profile_scratch_memory_size") or 0
        metadata["profile_scratch_align"] = src.get_int_attr("ttg.profile_scratch_memory_alignment") or 1

        amd.cleanup_bitcode_metadata(llvm_mod)
        # Add Triton and LLVM versions to the dumped IR.
        if knobs.compilation.dump_ir:
            llvm.add_version_info(llvm_mod)
        # Disable inlining of print related functions,
        # because inlining of these function could slow down compilation significantly
        amd.disable_print_inline(llvm_mod)
        return str(llvm_mod)

    @staticmethod
    def make_amdgcn(src, metadata, options):
        # Find kernel names (there should only be one)
        # We get the name at the last possible step to accommodate `triton.compile`
        # on user-provided LLVM
        names = re.findall(r"define amdgpu_kernel void @([a-zA-Z_][a-zA-Z0-9_]*)", src)
        assert len(names) == 1
        metadata["name"] = names[0]
        # llvm -> hsaco
        flags = get_llvm_flags(options)
        features = ''
        target_triple = amd.get_target_triple(options.arch)
        ir_hash = hashlib.sha256(src.encode("utf-8")).hexdigest()
        dump_file_id = names[0] + '_' + ir_hash

        disable_llvm_opt = knobs.getenv_bool("DISABLE_LLVM_OPT", False)
        disabled_passes = ""
        if not disable_llvm_opt:
            requested_passes = os.environ.get("DISABLE_LLVM_OPT", "")
            if requested_passes.lower() not in {"0", "false", "off"}:
                disabled_passes = requested_passes
        dump_llvm_ir = knobs.getenv_bool("LLVM_IR_ENABLE_DUMP", False)

        scheduler_cls = knobs.amd.mir_scheduler
        if scheduler_cls is not None and knobs.amd.swap_mir:
            raise ValueError("TRITON_MIR_SCHEDULER and TRITON_SWAP_MIR are two sources for the same MIR; "
                             "set only one")
        if knobs.amd.dump_mir or scheduler_cls is not None:
            # translate_to_mir produces both the pre-machine-scheduler MIR and, built
            # from that same MachineFunction, the scheduling DAG (a (bb, position)
            # edge list appended after the SCHEDULING DAG marker).
            mir_text, dag_text = translate_to_mir(src, target_triple, options.arch, features, flags,
                                                  options.enable_fp_fusion, dump_file_id, knobs.amd.dump_mir,
                                                  disabled_passes, dump_llvm_ir)
        if knobs.amd.swap_mir_enable_misched and not knobs.amd.swap_mir:
            raise ValueError("TRITON_SWAP_MIR_ENABLE_MISCHED requires TRITON_SWAP_MIR to be set")
        if scheduler_cls is not None:
            scheduled = _mir_scheduler(scheduler_cls).schedule(mir_text, dag_text, dump_file_id)
            amdgcn = translate_mir_text_to_asm(scheduled, target_triple, options.arch, features, flags,
                                               options.enable_fp_fusion, False, False, dump_llvm_ir)
        elif knobs.amd.swap_mir:
            amdgcn = translate_mir_to_asm(os.path.join(knobs.amd.swap_mir, dump_file_id + '.txt'), target_triple,
                                          options.arch, features, flags, options.enable_fp_fusion, False,
                                          knobs.amd.swap_mir_enable_misched, dump_llvm_ir)
        else:
            amdgcn = compile_amdgpu(
                src,
                target_triple,
                options.arch,
                features,
                flags=flags,
                enable_fp_fusion=options.enable_fp_fusion,
                disable_optimization=disable_llvm_opt,
                canonicalize_gep=False,
                disabled_passes=disabled_passes,
                dump_ir=dump_llvm_ir,
                enable_timing=knobs.getenv_bool("LLVM_ENABLE_TIMING", False),
            )
        if knobs.amd.dump_amdgcn:
            print("// -----// AMDGCN Dump //----- //")
            print(amdgcn)
        return amdgcn

    @staticmethod
    def make_hsaco(src, metadata, options):
        target_features = []
        if knobs.compilation.enable_asan:
            target_features.append('+xnack')
        hsaco = assemble_amdgcn(src, options.arch, ','.join(target_features))
        with tempfile.NamedTemporaryFile() as tmp_out:
            with tempfile.NamedTemporaryFile() as tmp_in:
                with open(tmp_in.name, "wb") as fd_in:
                    fd_in.write(hsaco)
                amd.link_hsaco(tmp_in.name, tmp_out.name)
            with open(tmp_out.name, "rb") as fd_out:
                ret = fd_out.read()
        return ret

    def add_stages(self, stages, options, language):
        if language == Language.TRITON:
            stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options)
            stages["ttgir"] = lambda src, metadata: self.make_ttgir(src, metadata, options)
        elif language == Language.GLUON:
            stages["glir"] = lambda src, metadata: src
            stages["ttgir"] = lambda src, metadata: self.gluon_to_ttgir(src, metadata, options)
        stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options)
        stages["amdgcn"] = lambda src, metadata: self.make_amdgcn(src, metadata, options)
        stages["hsaco"] = lambda src, metadata: self.make_hsaco(src, metadata, options)
        if knobs.runtime.add_stages_inspection_hook is not None:
            knobs.runtime.add_stages_inspection_hook(self, stages, options, language, None)

    @functools.lru_cache()
    def hash(self):
        key = f'{self.target}-{get_amd_codegen_revision()}'
        # make_amdgcn reschedules inside a pipeline stage, which a cache hit skips.
        scheduler_cls = knobs.amd.mir_scheduler
        if scheduler_cls is not None:
            key += f'-{_mir_scheduler(scheduler_cls).cache_key()}'
        return key
