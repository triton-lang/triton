# fmt: off
from dataclasses import dataclass
from contextlib import contextmanager
from contextvars import ContextVar
import torch
import triton
import triton.language as tl
from triton_kernels.numerics_details.mxfp import MXFP_BLOCK_SIZE, quantize_mxfp4_fn, quantize_mxfp8_fn, quantize_nvfp4_fn
from triton_kernels.numerics_details.mxfp_details._upcast_from_mxfp import upcast_ue8m0_scale
from triton_kernels.numerics_details.flexpoint import float_to_flex, load_scale
from triton_kernels.numerics import InFlexData, OutFlexData, MAX_FINITE_FLOAT8E4B8, MAX_FINITE_FLOAT8E4NV, MAX_FINITE_FLOAT8E5
from triton_kernels import target_info
from typing import Optional
from .specialize import SpecializationModule, ClosureArg, FnSpecs

try:
    _triton_aggregate = triton.aggregate
except (AttributeError, NotImplementedError):
    _triton_aggregate = dataclass(frozen=True)

try:
    from triton.language.extra import libdevice
except ImportError:
    libdevice = None


@dataclass(frozen=True)
class PostprocessFn:
    specs: FnSpecs = FnSpecs.default()
    fn_args: tuple[object] = tuple()


@dataclass(frozen=True)
class OptFlags:
    block_s0: int
    block_x_s1: int
    block_y_s1: int
    num_warps: int
    use_static_loop: bool
    chain_factor: int = 1
    use_rowidxs: bool = False
    subtile_heavy_blocks: bool = False
    maxnreg: Optional[int] = None
    sched4reg: Optional[bool] = None


_opt_flags_constraints: ContextVar[dict | None] = ContextVar("reduce_opt_flags_constraints", default=None)
_opt_flags: ContextVar[OptFlags | None] = ContextVar("reduce_opt_flags", default=None)


def _get_opt_flags_constraints() -> dict:
    constraints = _opt_flags_constraints.get()
    return {} if constraints is None else constraints


def update_opt_flags_constraints(constraints: dict[str, int | bool | None]):
    updated = _get_opt_flags_constraints().copy()
    updated.update(constraints)
    _opt_flags_constraints.set(updated)


def reset_opt_flags_constraints():
    _opt_flags_constraints.set(None)


@contextmanager
def scoped_opt_flags_constraints(constraints):
    updated = _get_opt_flags_constraints().copy()
    updated.update(constraints)
    token = _opt_flags_constraints.set(updated)
    try:
        yield
    finally:
        _opt_flags_constraints.reset(token)


@contextmanager
def scoped_opt_flags(opt_flags: OptFlags):
    token = _opt_flags.set(opt_flags)
    try:
        yield
    finally:
        _opt_flags.reset(token)


# Return strides in this order: (reduction dim, non-reduction dim #0, non-reduction dim #1).
def _get_strides(t, dim, strides=None):
    if t is None:
        return 0, 0, 0

    assert t.ndim == 3
    assert dim in (0, 1, 2)
    nonred = tuple(d for d in (0, 1, 2) if d != dim)
    if strides is None:
        strides = t.stride()
    return strides[dim], strides[nonred[0]], strides[nonred[1]]


def reduce_launch_metadata(grid, kernel, args):
    from .proton_opts import launch_metadata_allow_sync
    ret = dict()
    X, Y, Mask, dim = args["X"], args["Y"], args["Mask"], args["DIM"]
    unpadded_batch_size = args["UnpaddedBatchSize"]
    nbits = X.dtype.itemsize * 8
    ret["name"] = f"{kernel.name} {tuple(X.shape)}->{tuple(Y.shape)}"

    # TODO: Currently not counting scale or mx.
    if Mask is None:
        ret[f"flops{nbits}"] = X.numel() - Y.numel()
        ret["bytes"] = X.numel() * X.element_size() + Y.numel() * Y.element_size()
    else:
        dim0, dim1 = tuple(d for d in (0, 1, 2) if d != dim)
        m = Mask
        if unpadded_batch_size is not None:
            m = m.narrow(dim0, 0, unpadded_batch_size.item())
        total_stores = m.shape[dim0] * Y.shape[1]

        # Avoid materializing broadcasted mask elements, then account for their repetitions below.
        broadcast_repeats = tuple(size if stride == 0 else 1 for size, stride in zip(m.shape, m.stride()))
        for d, size in enumerate(broadcast_repeats):
            if size > 1:
                m = m.narrow(d, 0, 1)
        m = (m != 0)
        total_loads = m.sum() * broadcast_repeats[0] * broadcast_repeats[1] * broadcast_repeats[2]
        total_adds = ((m.sum(dim=dim) * broadcast_repeats[dim] - 1).clamp(min=0).sum()
                      * broadcast_repeats[dim0] * broadcast_repeats[dim1])
        if launch_metadata_allow_sync():
            total_loads = total_loads.item()
            total_adds = total_adds.item()
        ret[f"flops{nbits}"] = total_adds
        ret["bytes"] = total_loads * X.element_size() + total_stores * Y.element_size()
    return ret


def _select_reduce_forward_config(
    x_dtype: torch.dtype,
    S0: int,
    Y_S1: int,
    reduction_n: int,
    K: int,
    has_mx: bool,
    mask_chainable: bool,  # Can we reuse mask along the S1 dim?
) -> OptFlags:
    opt_flags_constraints = _get_opt_flags_constraints()
    chain_factor = opt_flags_constraints.get("chain_factor")
    num_warps = opt_flags_constraints.get("num_warps")
    launch_options = {name: opt_flags_constraints.get(name) for name in ("maxnreg", "sched4reg")}

    use_static_loop = K <= 8
    if K in (2, 3, 4) and S0 <= 256 and Y_S1 >= 4096 and reduction_n == 1 and not has_mx:
        if K >= 3:
            # K>=3 does more loads than K=2, so keep its tile area
            # somewhat smaller.
            target_elems = 512
        else:
            if S0 <= 8:
                target_elems = 512
            elif S0 <= 64:
                target_elems = 1024
            elif S0 <= 128:
                target_elems = 512
            else:
                target_elems = 2048

        # A full-wave floor can force very narrow S1 tiles for tiny S0.
        # Keep this slightly below num_sms so we prefer contiguous S1 work
        # when a tile is already close to filling the device.
        min_programs = max(1, (3 * target_info.num_sms()) // 4)
        block_s1 = min(512, target_elems)
        while block_s1 >= 16:
            max_block_s0 = min(S0, max(1, target_elems // block_s1))
            min_s0_programs = triton.cdiv(min_programs, triton.cdiv(Y_S1, block_s1))
            if min_s0_programs <= S0:
                max_occupancy_block_s0 = max(1, S0 // min_s0_programs)
                block_s0 = min(max_block_s0, max_occupancy_block_s0)
                return OptFlags(block_s0, block_s1, block_s1, 4, use_static_loop, 1, **launch_options)
            block_s1 //= 2

    # When `row_idxs` is used, we use 32-bit bitmap and libdevice.ffs() to
    # handle masking, so let's require K <= 32 and is_cuda().
    use_rowidxs = (
        mask_chainable
        and K <= 32
        and target_info.is_cuda()
        and torch.cuda.get_device_capability()[0] >= 9
    )

    block_s0 = 32
    block_x_s1 = 128
    block_y_s1 = block_x_s1 // reduction_n
    grid_m = triton.cdiv(S0, block_s0)
    grid_n = triton.cdiv(Y_S1, block_y_s1)
    # Enable chaining for large tensors (seems like it's neutral/negative for
    # fp8 and/or small tensors).
    if chain_factor is not None:
        pass  # Use the one from opt_flags_constraints.
    elif mask_chainable and S0 >= 16384 and x_dtype.itemsize >= 2:
        chain_factor = (grid_m * grid_n) // (target_info.num_sms() * 4)
        chain_factor = min(max(1, chain_factor), grid_n)
        if "max_chain_factor" in opt_flags_constraints:
            chain_factor = min(chain_factor, opt_flags_constraints.get("max_chain_factor"))
        # Adjust chain_factor to divide along S1 axis as even as possible.
        n_divisor = triton.cdiv(grid_n, chain_factor)
        chain_factor = triton.cdiv(grid_n, n_divisor)
    else:
        chain_factor = 1

    if num_warps is None:
        num_warps = 8 if (x_dtype.itemsize >= 2 and (use_rowidxs or chain_factor > 1)) else 4

    return OptFlags(
        block_s0, block_x_s1, block_y_s1, num_warps, use_static_loop,
        chain_factor=chain_factor,
        use_rowidxs=use_rowidxs,
        subtile_heavy_blocks=use_rowidxs and use_static_loop and K >= 5,
        **launch_options,
    )


def _check_all_constraints_satisfied(opt_flags):
    opt_flags_constraints = _get_opt_flags_constraints()
    for k, v in opt_flags_constraints.items():
        if k != "max_chain_factor":
            assert getattr(opt_flags, k) == v


# Divide Mask into blocks of size (BLOCK_M, K).  In each block, compute
# ActiveInputCounts = Mask.sum(dim=1), and group rows based on ActiveInputCounts
# so that similar values are grouped together.
#
# The main kernel (_reduce_forward) has different code paths for (0 or 1 active
# inputs), (2 active inputs), (3 active inputs), and (more than 3 active
# inputs), so that's what we do here: we don't need a full argsort.  We "sort"
# rows in descending order so that the main kernel processes heavier rows (more
# active inputs) first.
@triton.jit
def _create_row_idxs(Mask, stride_mr, stride_m0,  #
                     ActiveInputCounts, RowIdxs,  #
                     S0,
                     UnpaddedBatchSize,
                     K: tl.constexpr,
                     BLOCK_M: tl.constexpr,
                     BLOCK_K: tl.constexpr,
                     BLOCK_S0: tl.constexpr,
                     ):
    tl.static_assert(BLOCK_M % BLOCK_S0 == 0)
    S0_BLK_CNT: tl.constexpr = BLOCK_M // BLOCK_S0

    if UnpaddedBatchSize is not None:
        unpadded = tl.load(UnpaddedBatchSize).to(tl.int32)
        S0 = unpadded

    # E.g., if we have 5 CTA's, then CTA #0 reads S0 blocks (0, 5, 10, ...),
    # #1 reads S0 blocks (1, 6, 11, ...), and so on, so that heaviest rows from
    # each CTA ends up at the top of RowIdxs.
    S0_blk_idxs = tl.arange(0, S0_BLK_CNT) * tl.num_programs(0) + tl.program_id(0)
    idxs = S0_blk_idxs[:, None] * BLOCK_S0 + tl.arange(0, BLOCK_S0)[None, :]
    idxs = idxs.ravel()
    valid = idxs < S0

    k_idxs = tl.arange(0, BLOCK_K)
    mask = tl.load(
        Mask + idxs[:, None] * stride_m0 + k_idxs[None, :] * stride_mr,
        mask=valid[:, None] & (k_idxs < K)[None, :],
        other=0,
    )
    n_actives = tl.sum((mask != 0).to(tl.int32), axis=1)
    tl.store(ActiveInputCounts + idxs, n_actives, mask=valid)

    # We're using to(tl.int32) because otherwise TRITON_DEBUG=1 complains about
    # unsigned underflow.
    has_4_or_more = valid & (n_actives >= 4)
    idxs4 = tl.maximum(has_4_or_more.to(tl.int32).cumsum(axis=0) - 1, 0)
    tl.store(RowIdxs + tl.gather(idxs, idxs4, axis=0), idxs, mask=has_4_or_more)
    offset = tl.sum(has_4_or_more)

    has_3 = valid & (n_actives == 3)
    idxs3 = tl.minimum(offset + tl.maximum(has_3.to(tl.int32).cumsum(axis=0) - 1, 0), BLOCK_M - 1)
    tl.store(RowIdxs + tl.gather(idxs, idxs3, axis=0), idxs, mask=has_3)
    offset += tl.sum(has_3)

    has_2 = valid & (n_actives == 2)
    idxs2 = tl.minimum(offset + tl.maximum(has_2.to(tl.int32).cumsum(axis=0) - 1, 0), BLOCK_M - 1)
    tl.store(RowIdxs + tl.gather(idxs, idxs2, axis=0), idxs, mask=has_2)
    offset += tl.sum(has_2)

    has_0_or_1 = valid & (n_actives <= 1)
    idxs1 = tl.minimum(offset + tl.maximum(has_0_or_1.to(tl.int32).cumsum(axis=0) - 1, 0), BLOCK_M - 1)
    tl.store(RowIdxs + tl.gather(idxs, idxs1, axis=0), idxs, mask=has_0_or_1)


@_triton_aggregate
class ReduceForwardCommonArgs:
    X: object
    stride_xr: object
    stride_x0: object
    stride_x1: object
    XMx: object
    stride_xmxr: object
    stride_xmx0: object
    stride_xmx1: object
    Y: object
    stride_y0: object
    stride_y1: object
    YMx: object
    stride_ymx0: object
    stride_ymx1: object
    Mask: object
    stride_mr: object
    stride_m0: object
    stride_m1: object
    Scale: object
    stride_sr: object
    stride_s0: object
    stride_s1: object
    K: tl.constexpr
    S0: object
    X_S1: object
    Y_S1: object
    BLOCK_K: tl.constexpr
    POSTPROCESS_FN1: tl.constexpr
    postprocess_fn1_args: object
    POSTPROCESS_FN2: tl.constexpr
    postprocess_fn2_args: object
    POSTPROCESS_MX_FN: tl.constexpr
    postprocess_mx_fn_args: object
    XFlex: object
    XGlobalScale: object
    YFlexExpected: object
    YFlexActual: object
    YFlexChecksum: object
    Y_FLEX_SATURATE_INF: tl.constexpr
    ActiveInputCounts: object
    RowIdxs: object
    BROADCAST_R: tl.constexpr
    BROADCAST_S0: tl.constexpr
    BROADCAST_S1: tl.constexpr
    IS_SCALE_NONE: tl.constexpr
    SCALE_BROADCAST_R: tl.constexpr
    SCALE_BROADCAST_S0: tl.constexpr
    SCALE_BROADCAST_S1: tl.constexpr
    BLOCK_X_S1: tl.constexpr
    BLOCK_Y_S1: tl.constexpr
    CHAIN_FACTOR: tl.constexpr
    Y_MX_BLOCK_SIZE: tl.constexpr
    Y_VALUE_PACK_FACTOR: tl.constexpr


@triton.jit(noinline=True)
def _reduce_forward_inner(pid_s0, pid_s1,
                          args,
                          BLOCK_S0: tl.constexpr,
                          USE_STATIC_LOOP: tl.constexpr,
                          LIMIT: tl.constexpr):
    X = args.X
    stride_xr = args.stride_xr
    stride_x0 = args.stride_x0
    stride_x1 = args.stride_x1
    XMx = args.XMx
    stride_xmxr = args.stride_xmxr
    stride_xmx0 = args.stride_xmx0
    stride_xmx1 = args.stride_xmx1
    Y = args.Y
    stride_y0 = args.stride_y0
    stride_y1 = args.stride_y1
    YMx = args.YMx
    stride_ymx0 = args.stride_ymx0
    stride_ymx1 = args.stride_ymx1
    Mask = args.Mask
    stride_mr = args.stride_mr
    stride_m0 = args.stride_m0
    stride_m1 = args.stride_m1
    Scale = args.Scale
    stride_sr = args.stride_sr
    stride_s0 = args.stride_s0
    stride_s1 = args.stride_s1
    K: tl.constexpr = args.K
    S0 = args.S0
    X_S1 = args.X_S1
    Y_S1 = args.Y_S1
    BLOCK_K: tl.constexpr = args.BLOCK_K
    POSTPROCESS_FN1: tl.constexpr = args.POSTPROCESS_FN1
    postprocess_fn1_args = args.postprocess_fn1_args
    POSTPROCESS_FN2: tl.constexpr = args.POSTPROCESS_FN2
    postprocess_fn2_args = args.postprocess_fn2_args
    POSTPROCESS_MX_FN: tl.constexpr = args.POSTPROCESS_MX_FN
    postprocess_mx_fn_args = args.postprocess_mx_fn_args
    XFlex = args.XFlex
    XGlobalScale = args.XGlobalScale
    YFlexExpected = args.YFlexExpected
    YFlexActual = args.YFlexActual
    YFlexChecksum = args.YFlexChecksum
    Y_FLEX_SATURATE_INF: tl.constexpr = args.Y_FLEX_SATURATE_INF
    ActiveInputCounts = args.ActiveInputCounts
    RowIdxs = args.RowIdxs
    BROADCAST_R: tl.constexpr = args.BROADCAST_R
    BROADCAST_S0: tl.constexpr = args.BROADCAST_S0
    BROADCAST_S1: tl.constexpr = args.BROADCAST_S1
    IS_SCALE_NONE: tl.constexpr = args.IS_SCALE_NONE
    SCALE_BROADCAST_R: tl.constexpr = args.SCALE_BROADCAST_R
    SCALE_BROADCAST_S0: tl.constexpr = args.SCALE_BROADCAST_S0
    SCALE_BROADCAST_S1: tl.constexpr = args.SCALE_BROADCAST_S1
    BLOCK_X_S1: tl.constexpr = args.BLOCK_X_S1
    BLOCK_Y_S1: tl.constexpr = args.BLOCK_Y_S1
    CHAIN_FACTOR: tl.constexpr = args.CHAIN_FACTOR
    Y_MX_BLOCK_SIZE: tl.constexpr = args.Y_MX_BLOCK_SIZE
    Y_VALUE_PACK_FACTOR: tl.constexpr = args.Y_VALUE_PACK_FACTOR

    tl.static_assert(XMx is None or BLOCK_X_S1 % 32 == 0)
    BLOCK_X_SMX1: tl.constexpr = tl.cdiv(BLOCK_X_S1, 32)
    BLOCK_Y_SMX1: tl.constexpr = tl.cdiv(BLOCK_Y_S1, 1 if Y_MX_BLOCK_SIZE is None else Y_MX_BLOCK_SIZE)
    offs_s0 = pid_s0 * BLOCK_S0 + tl.arange(0, BLOCK_S0)
    valid_s0 = offs_s0 < S0
    x_flex_scale = load_scale(XFlex)

    USE_BITMAP: tl.constexpr = ActiveInputCounts is not None
    if USE_BITMAP:
        offs_s0 = tl.load(RowIdxs + offs_s0, mask=valid_s0, other=0)

        # Construct mask bitmap: we know each output row has at most LIMIT
        # active input rows, but they may be distributed over K (> LIMIT) rows.
        tl.static_assert(BROADCAST_S1)
        k_term = 0 if BROADCAST_R else (tl.arange(0, BLOCK_K)[None, :] * stride_mr)
        s0_term = 0 if BROADCAST_S0 else (offs_s0[:, None] * stride_m0)
        m_ptrs = Mask + k_term + s0_term
        valid_k = tl.arange(0, BLOCK_K) < K
        m = tl.load(m_ptrs, mask=valid_s0[:, None] & valid_k[None, :], other=0)

        # Compact each row into a bitmap.
        tl.static_assert(K <= 32)
        m = (m != 0).to(tl.uint32) << tl.arange(0, BLOCK_K)[None, :]
        bitmap = tl.sum(m, axis=1)

    compute_dtype: tl.constexpr = tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    for blk_s1_idx in tl.range(0, CHAIN_FACTOR):
        if not USE_STATIC_LOOP:
            y = tl.zeros((BLOCK_S0, BLOCK_X_S1), dtype=compute_dtype)

        blk_s1 = pid_s1 * CHAIN_FACTOR + blk_s1_idx
        offs_x_s1 = blk_s1 * BLOCK_X_S1 + tl.arange(0, BLOCK_X_S1)
        offs_x_smx1 = blk_s1 * BLOCK_X_SMX1 + tl.arange(0, BLOCK_X_SMX1)
        valid_x_s1 = offs_x_s1 < X_S1
        valid_in_smx1 = offs_x_smx1 < tl.cdiv(X_S1, 32)
        if USE_BITMAP:
            bitmap1 = bitmap

        for k in (tl.static_range if USE_STATIC_LOOP else tl.range)(0, LIMIT):
            mask = valid_s0[:, None] & valid_x_s1[None, :]
            offs_r = k
            if USE_BITMAP:
                ffs = libdevice.ffs(bitmap1.to(tl.int32))
                # clear the lowest bit.
                # (Equivalent to (bitmap1 & (bitmap1 - 1)), but the simpler
                # expression triggers underflow check with TRITON_DEBUG=1.)
                bitmap1 = bitmap1 & (bitmap1 - (bitmap1 != 0).to(tl.uint32))
                mask &= (ffs != 0)[:, None]
                offs_r = tl.maximum(ffs - 1, 0)[:, None]
            elif Mask is not None:
                k_term = 0 if BROADCAST_R else (offs_r * stride_mr)
                s0_term = 0 if BROADCAST_S0 else (offs_s0[:, None] * stride_m0)
                s1_term = 0 if BROADCAST_S1 else (offs_x_s1[None, :] * stride_m1)
                m_ptrs = Mask + k_term + s0_term + s1_term
                m = tl.load(m_ptrs, mask=mask, other=1).to(tl.int1)
                mask &= m
            x_ptrs = X + offs_r * stride_xr + offs_s0[:, None] * stride_x0 + offs_x_s1[None, :] * stride_x1
            x = tl.load(x_ptrs, mask=mask, other=0.0).to(compute_dtype)
            if XMx is not None:
                xmx_ptrs = XMx + offs_r * stride_xmxr + offs_s0[:, None] * stride_xmx0 + offs_x_smx1[None, :] * stride_xmx1
                xmx = tl.load(xmx_ptrs, mask=valid_s0[:, None] & valid_in_smx1[None, :], other=0.0)
                xmx = upcast_ue8m0_scale(xmx, tl.float32)
                x = (xmx[:, :, None] * x.reshape([BLOCK_S0, BLOCK_X_S1 // 32, 32])).reshape([BLOCK_S0, BLOCK_X_S1])
            x = x * x_flex_scale
            if not IS_SCALE_NONE:
                k_term_s = 0 if SCALE_BROADCAST_R else (offs_r * stride_sr)
                s0_term_s = 0 if SCALE_BROADCAST_S0 else (offs_s0[:, None] * stride_s0)
                s1_term_s = 0 if SCALE_BROADCAST_S1 else (offs_x_s1[None, :] * stride_s1)
                s_ptrs = Scale + k_term_s + s0_term_s + s1_term_s
                s = tl.load(s_ptrs, mask=mask, other=1)
                x = tl.fma(x, s, 0.0)
            if USE_STATIC_LOOP and k == 0:
                y = x
            else:
                y += x
        if POSTPROCESS_FN1 is not None:
            y = POSTPROCESS_FN1(y, *postprocess_fn1_args)
        if XGlobalScale is not None:
            y *= tl.load(XGlobalScale)
        offs_y_s1 = blk_s1 * BLOCK_Y_S1 + tl.arange(0, BLOCK_Y_S1)
        offs_y_smx1 = blk_s1 * BLOCK_Y_SMX1 + tl.arange(0, BLOCK_Y_SMX1)
        valid_y_s1 = offs_y_s1 < Y_S1
        valid_y_smx1 = offs_y_smx1 < tl.cdiv(Y_S1, 1 if Y_MX_BLOCK_SIZE is None else Y_MX_BLOCK_SIZE)
        is_out_fp4: tl.constexpr = YMx is not None and Y_VALUE_PACK_FACTOR == 2
        if YMx is not None:
            y = float_to_flex(y, YFlexExpected, None, None, None, Y, False)
            y, y_scale = POSTPROCESS_MX_FN(y, valid_y_s1[None, :], *postprocess_mx_fn_args)
            y_mx_ptrs = YMx + offs_s0[:, None] * stride_ymx0 + offs_y_smx1[None, :] * stride_ymx1
            tl.store(y_mx_ptrs, y_scale, mask=valid_s0[:, None] & valid_y_smx1[None, :])
        else:
            y = float_to_flex(y, YFlexExpected, YFlexActual, YFlexChecksum, None, Y, Y_FLEX_SATURATE_INF)
            # TODO (phil): keeping for backward compatibility, but will remove !
            if POSTPROCESS_FN2 is not None:
                y = POSTPROCESS_FN2(y, *postprocess_fn2_args, target_dtype=Y.dtype.element_ty)
        if is_out_fp4:
            offs_y_s1 = blk_s1 * (BLOCK_Y_S1 // 2) + tl.arange(0, BLOCK_Y_S1 // 2)
            valid_y_s1 = offs_y_s1 < tl.cdiv(Y_S1, 2)
        y_ptrs = Y + offs_s0[:, None] * stride_y0 + offs_y_s1[None, :] * stride_y1
        tl.store(y_ptrs, y, mask=valid_s0[:, None] & valid_y_s1[None, :])


@triton.jit(launch_metadata=reduce_launch_metadata)
def _reduce_forward(X, stride_xr: tl.int64, stride_x0: tl.int64, stride_x1,  # x tensor (input)
                    XMx, stride_xmxr, stride_xmx0, stride_xmx1,  # x mx scale
                    Y, stride_y0: tl.int64, stride_y1,  # y tensor (output)
                    YMx, stride_ymx0, stride_ymx1,  # y mx scale
                    Mask, stride_mr, stride_m0, stride_m1,  # mask tensor
                    Scale, stride_sr, stride_s0, stride_s1,  # scale tensor
                    UnpaddedBatchSize,  # optional scalar tensor
                    # shape (K = reduction dim; S0, IN_S1 = input dims, OUT_S1 = output dims)
                    K: tl.constexpr, S0, X_S1, Y_S1,  #
                    BLOCK_K: tl.constexpr,
                    POSTPROCESS_FN1: tl.constexpr, postprocess_fn1_args,  #
                    POSTPROCESS_FN2: tl.constexpr, postprocess_fn2_args,  #
                    POSTPROCESS_MX_FN: tl.constexpr, postprocess_mx_fn_args,  #
                    XFlex,  # TODO: remove this
                    XGlobalScale,  # x global scale
                    YFlexExpected, YFlexActual, YFlexChecksum,
                    Y_FLEX_SATURATE_INF: tl.constexpr,  # y flex (global) scale
                    ActiveInputCounts, RowIdxs,  #
                    BROADCAST_R: tl.constexpr,  #
                    BROADCAST_S0: tl.constexpr,  #
                    BROADCAST_S1: tl.constexpr,  #
                    IS_SCALE_NONE: tl.constexpr,  #
                    SCALE_BROADCAST_R: tl.constexpr,  #
                    SCALE_BROADCAST_S0: tl.constexpr,  #
                    SCALE_BROADCAST_S1: tl.constexpr,  #
                    USE_STATIC_LOOP: tl.constexpr,  #
                    BLOCK_S0: tl.constexpr,  #
                    BLOCK_X_S1: tl.constexpr,  #
                    BLOCK_Y_S1: tl.constexpr,  #
                    CHAIN_FACTOR: tl.constexpr,  #
                    Y_MX_BLOCK_SIZE: tl.constexpr,  #
                    Y_VALUE_PACK_FACTOR: tl.constexpr,  #
                    SUBTILE_HEAVY_BLOCKS: tl.constexpr,  #
                    HAS_BATCH: tl.constexpr,  #
                    stride_xb, stride_yb,  #
                    Y_FLEX_IS_PER_BATCH: tl.constexpr,  #
                    DIM,  # only used for launch_metadata
                    ):
    grid_m = tl.cdiv(S0, BLOCK_S0)
    grid_n = tl.cdiv(Y_S1, BLOCK_Y_S1 * CHAIN_FACTOR)
    grid_subtile: tl.constexpr = 2 if SUBTILE_HEAVY_BLOCKS else 1

    pid = tl.program_id(0)
    if (RowIdxs is not None) and (CHAIN_FACTOR > 1):
        # Run heavy blocks first: seems like it's better only with chaining.
        pid_s0 = pid // (grid_n * grid_subtile)
        pid %= (grid_n * grid_subtile)
        pid_s1 = pid // grid_subtile
    else:
        pid_s1 = pid // (grid_m * grid_subtile)
        pid %= (grid_m * grid_subtile)
        pid_s0 = pid // grid_subtile
    subtile_id = pid % grid_subtile

    if HAS_BATCH:
        # Batched reduction: `tl.program_id(1)` selects the slice of the batch
        # dimension, so a program tile never straddles two batches (which would
        # make the per-batch output scales ambiguous), even when S0 % BLOCK_S0
        # is non-zero.  The batch index is uniform across the program.
        pid_b = tl.program_id(1).to(tl.int64)
        X = X + pid_b * stride_xb
        Y = Y + pid_b * stride_yb
        if Y_FLEX_IS_PER_BATCH:
            if YFlexExpected is not None:
                YFlexExpected = YFlexExpected + pid_b
            if YFlexActual is not None:
                YFlexActual = YFlexActual + pid_b
            if YFlexChecksum is not None:
                YFlexChecksum = YFlexChecksum + pid_b

    offs_s0 = pid_s0 * BLOCK_S0 + tl.arange(0, BLOCK_S0)
    if UnpaddedBatchSize is not None:
        unpadded = tl.load(UnpaddedBatchSize).to(tl.int32)
        if pid_s0 * BLOCK_S0 >= unpadded:
            return
        S0 = unpadded
    valid_s0 = offs_s0 < S0

    common_args = ReduceForwardCommonArgs(
        X, stride_xr, stride_x0, stride_x1,  #
        XMx, stride_xmxr, stride_xmx0, stride_xmx1,  #
        Y, stride_y0, stride_y1,  #
        YMx, stride_ymx0, stride_ymx1,  #
        Mask, stride_mr, stride_m0, stride_m1,  #
        Scale, stride_sr, stride_s0, stride_s1,  #
        K, S0, X_S1, Y_S1, BLOCK_K,  #
        POSTPROCESS_FN1, postprocess_fn1_args,  #
        POSTPROCESS_FN2, postprocess_fn2_args,  #
        POSTPROCESS_MX_FN, postprocess_mx_fn_args,  #
        XFlex, XGlobalScale,  #
        YFlexExpected, YFlexActual, YFlexChecksum,  #
        Y_FLEX_SATURATE_INF,  #
        ActiveInputCounts, RowIdxs,  #
        BROADCAST_R,  #
        BROADCAST_S0,  #
        BROADCAST_S1,  #
        IS_SCALE_NONE,  #
        SCALE_BROADCAST_R,  #
        SCALE_BROADCAST_S0,  #
        SCALE_BROADCAST_S1,  #
        BLOCK_X_S1,  #
        BLOCK_Y_S1,  #
        CHAIN_FACTOR,  #
        Y_MX_BLOCK_SIZE,  #
        Y_VALUE_PACK_FACTOR,  #
    )

    if ActiveInputCounts is not None:
        tl.static_assert(RowIdxs is not None)
        offs_s0 = tl.load(RowIdxs + offs_s0, mask=valid_s0, other=0)
        n_actives = tl.load(ActiveInputCounts + offs_s0, mask=valid_s0, other=0)
        max_actives = tl.max(n_actives)

        if max_actives <= 1:
            if subtile_id == 0:
                _reduce_forward_inner(
                    pid_s0, pid_s1,
                    common_args,  #
                    BLOCK_S0,
                    USE_STATIC_LOOP=True,
                    LIMIT=1,
                )
            return
        elif max_actives == 2:
            if subtile_id == 0:
                _reduce_forward_inner(
                    pid_s0, pid_s1,
                    common_args,  #
                    BLOCK_S0,
                    USE_STATIC_LOOP=True,
                    LIMIT=2,
                )
            return
        elif max_actives == 3:
            if subtile_id == 0:
                _reduce_forward_inner(
                    pid_s0, pid_s1,
                    common_args,  #
                    BLOCK_S0,
                    USE_STATIC_LOOP=True,
                    LIMIT=3,
                )
            return

    if SUBTILE_HEAVY_BLOCKS:
        # Split the heaviest blocks that falls here along the S0 axis.  We have
        # this because otherwise the last _reduce_forward_inner may require a
        # lot more registers than others, reducing occupancy for everyone.
        _reduce_forward_inner(
            pid_s0 * 2 + subtile_id, pid_s1,
            common_args,  #
            BLOCK_S0 // 2,
            USE_STATIC_LOOP=USE_STATIC_LOOP,
            LIMIT=K,
        )
    else:
        if subtile_id == 0:
            _reduce_forward_inner(
                pid_s0, pid_s1,
                common_args,  #
                BLOCK_S0,
                USE_STATIC_LOOP=USE_STATIC_LOOP,
                LIMIT=K,
            )


forward_specializations = SpecializationModule(
    "reduce_forward",
    kernels=[("_reduce_forward", _reduce_forward)],
    closure_args={
        "postprocess_fn1": ClosureArg("POSTPROCESS_FN1", "postprocess_fn1_args"),
        "postprocess_fn2": ClosureArg("POSTPROCESS_FN2", "postprocess_fn2_args"),
        "postprocess_mx_fn": ClosureArg("POSTPROCESS_MX_FN", "postprocess_mx_fn_args"),
    },
)


def _check_out_flex_scales(y_flex: Optional[OutFlexData], batch: Optional[int]) -> None:
    """Validate the output flexpoint scale tensors against the batch layout.

    `OutFlexData.is_per_batch` is decided by `expected_scale`, and the kernel
    decides once, for all three tensors, whether to walk them by batch index
    (`+ pid_b`).  So the other two tensors have to agree with `expected_scale`:
    one entry per batch and contiguous 1D when the scales are per batch, and
    exactly one entry when they are shared (the kernel does not offset in that
    case, so any extra entries would be left stale at whatever value the caller
    passed in).  `batch is None` means the input has no batch dimension, which
    only the single-entry form can express.
    """
    if y_flex is None:
        return
    if batch == 0:
        # No programs are launched, so no scale entry is read or written.
        return
    n_entries = 1
    if y_flex.is_per_batch:
        if batch is None:
            raise ValueError("per-batch output flexpoint scales require a 4D (K, B, S0, S1) input with dim=0; "
                             "a 3D input only supports a single `expected_scale` entry")
        n_entries = batch
    for name, value in (("expected_scale", y_flex.expected_scale), ("actual_scale", y_flex.actual_scale),
                        ("checksum_scale", y_flex.checksum_scale)):
        if value is None:
            continue
        if value.numel() != n_entries:
            expected = "1 entry" if n_entries == 1 else f"1 entry per batch ({n_entries})"
            got = f"{value.numel()} {'entry' if value.numel() == 1 else 'entries'}"
            raise ValueError(f"y_flex.{name} has {got} but `expected_scale` implies {expected}; "
                             "`OutFlexData.is_per_batch` is defined by `expected_scale`, so every scale tensor "
                             "must agree with it")
        if n_entries > 1 and (value.ndim != 1 or not value.is_contiguous()):
            raise ValueError(f"y_flex.{name} must be a contiguous 1D tensor when it holds one entry per batch, "
                             f"got shape {tuple(value.shape)} and strides {tuple(value.stride())}")


def reduce_forward(
    x: torch.Tensor,
    dim: int,
    mask: Optional[torch.Tensor] = None,
    scale: Optional[torch.Tensor] = None,
    x_mxscale: Optional[torch.Tensor] = None,
    x_flex: Optional[InFlexData] = InFlexData(),
    x_global_scale: Optional[torch.Tensor] = None,
    y_dtype: Optional[torch.dtype] = None,
    y_flex: Optional[OutFlexData] = OutFlexData(),
    y_flex_saturate_inf: bool = False,
    y_has_mx: Optional[bool] = None,
    y_mx_scale_dtype: Optional[torch.dtype] = None,
    y_microblock_size: int = MXFP_BLOCK_SIZE.value,
    y_value_pack_factor: int = 1,
    y: Optional[torch.Tensor] = None,
    postprocess_fn1: Optional[PostprocessFn] = None,
    # TODO: keeping for backward compatibility, but will remove !
    postprocess_fn2: Optional[PostprocessFn] = None,
    unpadded_batch_size: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Performs a reduction over the specified dimension of the input tensor,
    optionally multiplied by `scale` and ignoring masked elements.

    Arguments:
        - x: Tensor
          input tensor to reduce. Either 3D `(S0, K, S1)`-style, or 4D
          `(K, B, S0, S1)` with `dim=0`, in which case each batch is reduced
          independently (this is what per-batch output scales require).
        - dim: int
          dimension along which `x` should be reduce.
        - mask: Optional[torch.Tensor]
          integer mask of the same shape as `x` (or broadcastable to it).
          entries that are `0` are ignored in the reduction.
          if `mask is None`, all elements are included.
        - scale: Optional[torch.Tensor]
          scale factors of the same shape as `x` (or broadcastable to it).
          the reduction is performed over `x * scale`. If `scale is None`,
          a value of 1 is used everywhere.
        - unpadded_batch_size: Optional[torch.Tensor]
          Optional single-element tensor specifying the number of entries to reduce along the first dimension.

    `y_flex` scales are either shared by every batch (a single entry) or given
    one entry per batch as contiguous 1D tensors; which of the two applies is
    decided by `y_flex.expected_scale` (see `OutFlexData.is_per_batch`), and the
    other two tensors must agree with it.  Only the 4D layout can index batches.

    Returns:
        - output: torch.Tensor
          The reduced tensor with `dim` removed.
        - output_mxscale: Optional[torch.Tensor]
          The output mx scale if input is micro-scaled, else None.
    """
    if x.ndim not in (3, 4):
        raise NotImplementedError("reduce only supports 3D and 4D inputs in this implementation")
    if dim < 0:
        dim += x.ndim
    if dim not in (0, 1, 2):
        raise ValueError("dim must be in {0,1,2}")
    batch = None
    if x.ndim == 4:
        # 4D inputs are (K, B, S0, S1) with the reduction over the leading dim:
        # the batch dim becomes `tl.program_id(1)`, so each program works on a
        # single batch slice and the per-batch output scales are unambiguous.
        if dim != 0:
            raise ValueError("4D inputs are only supported with dim=0, i.e. x of shape (K, B, S0, S1)")
        batch = x.shape[1]
        if x_mxscale is not None:
            raise NotImplementedError("micro-scaled inputs are not supported with 4D (batched) inputs")
        if y_has_mx:
            raise NotImplementedError("micro-scaled outputs are not supported with 4D (batched) inputs")
        if mask is not None:
            raise NotImplementedError("`mask` is not supported with 4D (batched) inputs")
        if scale is not None:
            raise NotImplementedError("`scale` is not supported with 4D (batched) inputs")
        if unpadded_batch_size is not None:
            raise NotImplementedError("`unpadded_batch_size` is not supported with 4D (batched) inputs")
    if x_mxscale is not None:
        if dim == 2:
            raise ValueError("reduction over the micro-scaled dimension not supported")
        assert x.shape[:-1] == x_mxscale.shape[:-1]
        assert triton.cdiv(x.shape[-1], 32) * 32 == x_mxscale.shape[-1] * 32
    # A scale tensor holds either one entry shared by every batch, or one entry
    # per batch; only the 4D layout can index batches, and the kernel walks all
    # three tensors by batch index as soon as `expected_scale` says so.
    _check_out_flex_scales(y_flex, batch)
    if postprocess_fn1 is None:
        postprocess_fn1 = PostprocessFn()
    if postprocess_fn2 is None:
        postprocess_fn2 = PostprocessFn()
    if y_dtype is None:
        y_dtype = x.dtype
    if y_flex is None:
        y_flex = OutFlexData()
    if x_flex is None:
        x_flex = InFlexData()
    if y_has_mx is None:
        y_has_mx = x_mxscale is not None
    if y_mx_scale_dtype is None:
        y_mx_scale_dtype = torch.uint8
    # input shapes
    dims = tuple(range(x.ndim))
    nonred = tuple(d for d in dims if d != dim)
    batch_shape = (batch, ) if batch is not None else ()
    S0, X_S1 = x.shape[nonred[-2]], x.shape[nonred[-1]]
    Y_S1 = X_S1 // postprocess_fn1.specs.reduction_n
    y_shape = (*batch_shape, S0, Y_S1 // y_value_pack_factor)
    if y is None:
        y = torch.empty(y_shape, device=x.device, dtype=y_dtype)
    assert y.shape == y_shape, f"y.shape: {y.shape} != {y_shape}"
    y_mxscale = None
    if y_has_mx:
        y_mxscale = torch.empty((*batch_shape, S0, triton.cdiv(Y_S1, y_microblock_size)), device=x.device,
                                dtype=y_mx_scale_dtype)
    if S0 == 0 or Y_S1 == 0 or (batch is not None and batch == 0):
        return y, y_mxscale
    # Strides for X along reduced and non-reduced dims
    stride_xr = x.stride(dim)
    stride_xb = None if batch is None else x.stride(nonred[0])
    stride_x0 = x.stride(nonred[-2])
    stride_x1 = x.stride(nonred[-1])
    # Strides for X mx scales
    stride_xmxr = None if x_mxscale is None else x_mxscale.stride(dim)
    stride_xmx0 = None if x_mxscale is None else x_mxscale.stride(nonred[-2])
    stride_xmx1 = None if x_mxscale is None else x_mxscale.stride(nonred[-1])
    # Strides for Y mx scales
    stride_ymx0 = None if y_mxscale is None else y_mxscale.stride(-2)
    stride_ymx1 = None if y_mxscale is None else y_mxscale.stride(-1)
    # Strides for Y (batched outputs have a leading batch dim)
    stride_yb = None if batch is None else y.stride(0)
    stride_y0 = y.stride(-2)
    stride_y1 = y.stride(-1)
    # Mask strides (broadcast allowed via stride 0)
    stride_mr, stride_m0, stride_m1 = _get_strides(mask, dim)
    # Scale strides (broadcast allowed via stride 0)
    stride_sr, stride_s0, stride_s1 = _get_strides(scale, dim)
    K = x.shape[dim]
    mask_chainable = (mask is not None) and (stride_m1 == 0) and (scale is None)
    # Always use the 2D tiled kernel with constexpr metaprogramming for mask broadcasting
    opt_flags = _opt_flags.get()
    if opt_flags is None:
        opt_flags = _select_reduce_forward_config(
            x.dtype,
            S0, Y_S1, postprocess_fn1.specs.reduction_n, K,  #
            x_mxscale is not None or y_has_mx,
            mask_chainable,
        )
        _check_all_constraints_satisfied(opt_flags)
    block_y_s1_chain = opt_flags.block_y_s1 * opt_flags.chain_factor
    grid = triton.cdiv(S0, opt_flags.block_s0) * triton.cdiv(Y_S1, block_y_s1_chain)
    if opt_flags.subtile_heavy_blocks:
        grid *= 2
    # One program_id(1) slice per batch keeps every tile inside a single batch.
    launch_grid = (grid, ) if batch is None else (grid, batch)
    if y_has_mx:
        if y_dtype == torch.float8_e4m3fn:
            postprocess_mx_fn = FnSpecs("quantize_mxfp8", quantize_mxfp8_fn, tuple(), tuple())
        elif y_mx_scale_dtype == torch.float8_e4m3fn:
            postprocess_mx_fn = FnSpecs("quantize_nvfp4", quantize_nvfp4_fn, tuple(), tuple())
        else:
            postprocess_mx_fn = FnSpecs("quantize_mxfp4", quantize_mxfp4_fn, tuple(), tuple())
    else:
        postprocess_mx_fn = FnSpecs.default()
    reduce_kernel = forward_specializations.get(postprocess_fn1=postprocess_fn1.specs,
                                                postprocess_fn2=postprocess_fn2.specs,
                                                postprocess_mx_fn=postprocess_mx_fn)._reduce_forward

    if opt_flags.use_rowidxs:
        # Optimize for the common case with per-row mask and most output rows
        # are expected to have one corresponding input row.
        assert batch is None, "the row-index bitmap path does not support 4D (batched) inputs"
        assert S0 < 2**32  # Just in case.
        assert stride_m1 == 0
        active_input_counts = torch.empty((S0,), dtype=torch.int16, device=x.device)
        row_idxs = torch.empty((S0,), dtype=torch.int32, device=x.device)
        block_m = opt_flags.block_s0
        num_warps = 8

        # Choose block_m as large as possible, while being able to load the mask.
        block_k = triton.next_power_of_2(K)
        while (block_m * 2) * block_k <= 128 * (32 * num_warps) and S0 > block_m * 20:
            block_m *= 2
        _create_row_idxs[(triton.cdiv(S0, block_m),)](
            mask, stride_mr, stride_m0,  #
            active_input_counts, row_idxs,  #
            S0, unpadded_batch_size,  #
            K,
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            BLOCK_S0=opt_flags.block_s0,
            num_warps=num_warps,
        )
    else:
        active_input_counts = row_idxs = None

    reduce_kernel[launch_grid](
        x_flex.reinterpret(x), stride_xr, stride_x0, stride_x1,  #
        x_mxscale, stride_xmxr, stride_xmx0, stride_xmx1,  #
        y_flex.reinterpret(y), stride_y0, stride_y1,  #
        y_mxscale, stride_ymx0, stride_ymx1,  #
        mask, stride_mr, stride_m0, stride_m1,  #
        scale, stride_sr, stride_s0, stride_s1,  #
        unpadded_batch_size,  #
        K, S0, X_S1, Y_S1,  #
        triton.next_power_of_2(K),  #
        *postprocess_fn1.fn_args, *postprocess_fn2.fn_args,  #
        x_flex.scale, x_global_scale, y_flex.expected_scale, y_flex.actual_scale, y_flex.checksum_scale,  #
        y_flex_saturate_inf,  #
        active_input_counts, row_idxs,  #
        BROADCAST_R=(stride_mr == 0),  #
        BROADCAST_S0=(stride_m0 == 0),  #
        BROADCAST_S1=(stride_m1 == 0),  #
        IS_SCALE_NONE=(scale is None),  #
        SCALE_BROADCAST_R=(stride_sr == 0),  #
        SCALE_BROADCAST_S0=(stride_s0 == 0),  #
        SCALE_BROADCAST_S1=(stride_s1 == 0),  #
        USE_STATIC_LOOP=opt_flags.use_static_loop,  #
        BLOCK_S0=opt_flags.block_s0,  #
        BLOCK_X_S1=opt_flags.block_x_s1,  #
        BLOCK_Y_S1=opt_flags.block_y_s1,  #
        CHAIN_FACTOR=opt_flags.chain_factor,
        Y_MX_BLOCK_SIZE=y_microblock_size,  #
        Y_VALUE_PACK_FACTOR=y_value_pack_factor,  #
        SUBTILE_HEAVY_BLOCKS=opt_flags.subtile_heavy_blocks,
        HAS_BATCH=(batch is not None),  #
        stride_xb=stride_xb, stride_yb=stride_yb,  #
        Y_FLEX_IS_PER_BATCH=y_flex.is_per_batch,  #
        DIM=dim,  #
        num_warps=opt_flags.num_warps,  #
        **{name: value for name in ("maxnreg", "sched4reg")
           if (value := getattr(opt_flags, name)) is not None},
    )
    return y, y_mxscale


# ------------------------------------------------------------


@triton.jit
def _reduce_backward(
    dY,
    stride_y0: tl.int64,
    stride_y1,  # upstream grad (S0, Y_S1)
    dX,
    stride_xr: tl.int64,
    stride_x0: tl.int64,
    stride_x1,  # grad wrt X (K, S0, X_S1) in the chosen layout
    XMx,
    stride_xmxr,
    stride_xmx0,
    stride_xmx1,  # input micro-scales (optional)
    Mask,
    stride_mr,
    stride_m0,
    stride_m1,  # mask (optional)
    Scale,
    stride_sr,
    stride_s0,
    stride_s1,  # scale (optional)
    UnpaddedBatchSize,  # optional scalar tensor
    K,
    S0,
    X_S1,
    Y_S1,  # shapes
    XFlex,  # global input flex scale (scalar device buffer)
    IS_MASK_NONE: tl.constexpr,
    BROADCAST_R: tl.constexpr,
    BROADCAST_S0: tl.constexpr,
    BROADCAST_S1: tl.constexpr,
    IS_SCALE_NONE: tl.constexpr,
    SCALE_BROADCAST_R: tl.constexpr,
    SCALE_BROADCAST_S0: tl.constexpr,
    SCALE_BROADCAST_S1: tl.constexpr,
    REDUCTION_N: tl.constexpr,  # maps X_S1 -> Y_S1 (grouped sum in fwd)
    BLOCK_S0: tl.constexpr,
    BLOCK_X_S1: tl.constexpr,
):
    # Tile over (S0, X_S1). We loop over the reduction K dimension.
    pid_s0 = tl.program_id(0)
    pid_s1 = tl.program_id(1)

    tl.static_assert(BLOCK_X_S1 % 32 == 0)
    BLOCK_X_SMX1: tl.constexpr = BLOCK_X_S1 // 32

    offs_s0 = pid_s0 * BLOCK_S0 + tl.arange(0, BLOCK_S0)
    offs_x_s1 = pid_s1 * BLOCK_X_S1 + tl.arange(0, BLOCK_X_S1)
    offs_x_smx1 = pid_s1 * BLOCK_X_SMX1 + tl.arange(0, BLOCK_X_SMX1)

    if UnpaddedBatchSize is not None:
        unpadded = tl.load(UnpaddedBatchSize).to(tl.int32)
        if pid_s0 * BLOCK_S0 >= unpadded:
            return
        valid_s0 = offs_s0 < unpadded
    else:
        valid_s0 = offs_s0 < S0
    valid_x_s1 = offs_x_s1 < X_S1
    valid_in_smx1 = offs_x_smx1 < tl.cdiv(X_S1, 32)

    # Map X_S1 positions to their Y_S1 group index (grouped-sum fwd)
    offs_y_from_x = offs_x_s1 // REDUCTION_N
    valid_y_from_x = offs_y_from_x < Y_S1

    # Load upstream grad; broadcasting over the REDUCTION_N group happens via indexing.
    dy_ptrs = dY + offs_s0[:, None] * stride_y0 + offs_y_from_x[None, :] * stride_y1
    dy = tl.load(dy_ptrs, mask=valid_s0[:, None] & valid_y_from_x[None, :], other=0.0).to(tl.float32)

    # Global flex scale (scalar)
    x_flex_scale = load_scale(XFlex)

    # Loop over the reduced dimension
    for k in tl.range(0, K, num_stages=2):
        g = dy
        # Multiply by input micro-scale per group of 32 lanes if present
        if XMx is not None:
            xmx_ptrs = XMx + k * stride_xmxr + offs_s0[:, None] * stride_xmx0 + offs_x_smx1[None, :] * stride_xmx1
            xmx = tl.load(xmx_ptrs, mask=valid_s0[:, None] & valid_in_smx1[None, :], other=0)
            xmx = upcast_ue8m0_scale(xmx, tl.float32)
            g = (g.reshape([BLOCK_S0, BLOCK_X_S1 // 32, 32]) * xmx[:, :, None]).reshape([BLOCK_S0, BLOCK_X_S1])
        # Multiply by global input flex scale
        g = g * x_flex_scale
        # Multiply by per-element Scale if provided
        if not IS_SCALE_NONE:
            k_term_s = 0 if SCALE_BROADCAST_R else (k * stride_sr)
            s0_term_s = 0 if SCALE_BROADCAST_S0 else (offs_s0[:, None] * stride_s0)
            s1_term_s = 0 if SCALE_BROADCAST_S1 else (offs_x_s1[None, :] * stride_s1)
            s_ptrs = Scale + k_term_s + s0_term_s + s1_term_s
            s = tl.load(s_ptrs, mask=valid_s0[:, None] & valid_x_s1[None, :], other=1)
            g = g * s
        # Apply mask if provided
        if not IS_MASK_NONE:
            k_term = 0 if BROADCAST_R else (k * stride_mr)
            s0_term = 0 if BROADCAST_S0 else (offs_s0[:, None] * stride_m0)
            s1_term = 0 if BROADCAST_S1 else (offs_x_s1[None, :] * stride_m1)
            m_ptrs = Mask + k_term + s0_term + s1_term
            m = tl.load(m_ptrs, mask=valid_s0[:, None] & valid_x_s1[None, :], other=1)
            g = tl.where(m != 0, g, 0.0)
        #
        dx_ptrs = dX + k * stride_xr + offs_s0[:, None] * stride_x0 + offs_x_s1[None, :] * stride_x1
        tl.store(dx_ptrs, g, mask=valid_s0[:, None] & valid_x_s1[None, :])


def reduce_backward(
    dy: torch.Tensor,
    x_shape: tuple[int, int, int],
    dim: int,
    *,
    mask: Optional[torch.Tensor],
    scale: Optional[torch.Tensor],
    x_mxscale: Optional[torch.Tensor],
    x_flex: Optional[InFlexData],
    postprocess_fn1: Optional[PostprocessFn],
    x_strides: tuple[int, int, int],
    x_mx_strides: Optional[tuple[int, int, int]],
    mask_strides: Optional[tuple[int, int, int]],
    scale_strides: Optional[tuple[int, int, int]],
    dx: torch.Tensor,
    unpadded_batch_size: Optional[torch.Tensor] = None,
):
    # Shapes/axes handling mirrors `reduce(...)`
    if len(x_shape) != 3:
        raise NotImplementedError("reduce_backward only supports 3D inputs, matching `reduce`'s forward")
    if dim < 0:
        dim += 3
    dims = (0, 1, 2)
    nonred = tuple(d for d in dims if d != dim)

    S0, X_S1 = x_shape[nonred[0]], x_shape[nonred[1]]
    K = x_shape[dim]

    # Postprocess grouping (grouped sum). Default is identity (1).
    reduction_n = (postprocess_fn1.specs.reduction_n if postprocess_fn1 is not None else FnSpecs.default().reduction_n)
    Y_S1 = X_S1 // reduction_n
    assert dy.shape == (S0, Y_S1), f"dY shape {dy.shape} mismatch with (S0={S0}, Y_S1={Y_S1})"
    if S0 == 0 or X_S1 == 0:
        return

    # Strides for dX must match the element size of the tensor passed to the kernel.
    # If we reinterpret the dtype (e.g., flex/float8), use the reinterpreted view's strides.
    dx_view = x_flex.reinterpret(dx)
    stride_xr, stride_x0, stride_x1 = _get_strides(dx_view, dim)
    stride_xmxr = stride_xmx0 = stride_xmx1 = 0
    if x_mxscale is not None:
        stride_xmxr, stride_xmx0, stride_xmx1 = x_mx_strides

    stride_mr, stride_m0, stride_m1 = _get_strides(mask, dim, mask_strides)
    stride_sr, stride_s0, stride_s1 = _get_strides(scale, dim, scale_strides)

    # Launch configuration mirrors forward (but we tile over X_S1, not Y_S1)
    BLOCK_S0 = 64
    BLOCK_X_S1 = 128
    grid = (triton.cdiv(S0, BLOCK_S0), triton.cdiv(X_S1, BLOCK_X_S1))

    _reduce_backward[grid](
        dy,
        dy.stride(0),
        dy.stride(1),
        dx_view,
        stride_xr,
        stride_x0,
        stride_x1,
        x_mxscale,
        stride_xmxr,
        stride_xmx0,
        stride_xmx1,
        mask,
        stride_mr,
        stride_m0,
        stride_m1,
        scale,
        stride_sr,
        stride_s0,
        stride_s1,
        unpadded_batch_size,
        K,
        S0,
        X_S1,
        Y_S1,
        x_flex.scale,
        IS_MASK_NONE=(mask is None),
        BROADCAST_R=(stride_mr == 0),
        BROADCAST_S0=(stride_m0 == 0),
        BROADCAST_S1=(stride_m1 == 0),
        IS_SCALE_NONE=(scale is None),
        SCALE_BROADCAST_R=(stride_sr == 0),
        SCALE_BROADCAST_S0=(stride_s0 == 0),
        SCALE_BROADCAST_S1=(stride_s1 == 0),
        REDUCTION_N=reduction_n,
        BLOCK_S0=BLOCK_S0,
        BLOCK_X_S1=BLOCK_X_S1,
        num_warps=4,
    )


# ------------------------------------------------------------

backward_specializations = SpecializationModule(
    "reduce_backward",
    kernels=[("_reduce_backward", _reduce_backward)],
    closure_args={
        "postprocess_fn1": ClosureArg("POSTPROCESS_FN1", "postprocess_fn1_args"),
        "postprocess_fn2": ClosureArg("POSTPROCESS_FN2", "postprocess_fn2_args"),
        "postprocess_mx_fn": ClosureArg("POSTPROCESS_MX_FN", "postprocess_mx_fn_args"),
    },
)


class _ReduceAutograd(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x: torch.Tensor, dim: int, mask: Optional[torch.Tensor], scale: Optional[torch.Tensor],
                x_mxscale: Optional[torch.Tensor], x_flex: Optional[InFlexData], x_global_scale: Optional[torch.Tensor],
                y_dtype: Optional[torch.dtype], y_flex: Optional[OutFlexData], y_flex_saturate_inf: bool,
                y_has_mx: Optional[bool], y_mx_scale_dtype: Optional[torch.dtype], y_microblock_size: int,
                y_value_pack_factor: int, y: Optional[torch.Tensor], postprocess_fn1: Optional[PostprocessFn],
                postprocess_fn2: Optional[PostprocessFn], unpadded_batch_size: Optional[torch.Tensor]):
        # Run your existing Triton forward
        y, y_mx = reduce_forward(
            x=x,
            dim=dim,
            mask=mask,
            scale=scale,
            x_mxscale=x_mxscale,
            x_flex=x_flex,
            x_global_scale=x_global_scale,
            y_dtype=y_dtype,
            y_flex=y_flex,
            y_flex_saturate_inf=y_flex_saturate_inf,
            y_has_mx=y_has_mx,
            y_mx_scale_dtype=y_mx_scale_dtype,
            y_microblock_size=y_microblock_size,
            y_value_pack_factor=y_value_pack_factor,
            y=y,
            postprocess_fn1=postprocess_fn1,
            postprocess_fn2=postprocess_fn2,
            unpadded_batch_size=unpadded_batch_size,
        )

        # Save everything needed for backward (no tensors are modified)
        ctx.dim = dim
        ctx.x_shape = tuple(x.shape)
        ctx.x_dtype = x.dtype
        ctx.device = x.device
        ctx.mask = mask
        ctx.scale = scale
        ctx.x_mxscale = x_mxscale
        ctx.x_flex = x_flex if x_flex is not None else InFlexData()
        ctx.postprocess_fn1 = postprocess_fn1 if postprocess_fn1 is not None else PostprocessFn()
        ctx.x_strides = tuple(x.stride())
        ctx.x_mx_strides = tuple(x_mxscale.stride()) if x_mxscale is not None else None
        ctx.mask_strides = tuple(mask.stride()) if mask is not None else None
        ctx.scale_strides = tuple(scale.stride()) if scale is not None else None
        ctx.y_has_mx = bool(y_mx is not None)
        ctx.unpadded_batch_size = unpadded_batch_size

        return y, y_mx

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor, grad_y_mxscale: Optional[torch.Tensor] = None):
        # We do not support grads through MX-quantized outputs (no torch compute in bwd)
        if ctx.y_has_mx:
            raise NotImplementedError("Backward with y_mxscale (MX-quantized outputs) is not supported.")

        # Allocate grad for x; (no torch compute)
        dx = torch.empty(ctx.x_shape, dtype=ctx.x_dtype, device=grad_y.device)

        reduce_backward(
            dy=grad_y,
            x_shape=ctx.x_shape,
            dim=ctx.dim,
            mask=ctx.mask,
            scale=ctx.scale,
            x_mxscale=ctx.x_mxscale,
            x_flex=ctx.x_flex,
            postprocess_fn1=ctx.postprocess_fn1,
            x_strides=ctx.x_strides,
            x_mx_strides=ctx.x_mx_strides,
            mask_strides=ctx.mask_strides,
            scale_strides=ctx.scale_strides,
            dx=dx,
            unpadded_batch_size=ctx.unpadded_batch_size,
        )
        return dx, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None


def reduce(
    x: torch.Tensor,
    dim: int,
    mask: Optional[torch.Tensor] = None,
    scale: Optional[torch.Tensor] = None,
    x_mxscale: Optional[torch.Tensor] = None,
    x_flex: Optional[InFlexData] = InFlexData(),
    x_global_scale: Optional[torch.Tensor] = None,
    y: Optional[torch.Tensor] = None,
    y_dtype: Optional[torch.dtype] = None,
    y_flex: Optional[OutFlexData] = OutFlexData(),
    y_flex_saturate_inf: bool = False,
    y_has_mx: Optional[bool] = None,
    y_mx_scale_dtype: Optional[torch.dtype] = None,
    y_microblock_size: int = MXFP_BLOCK_SIZE.value,
    y_value_pack_factor: int = 1,
    postprocess_fn1: Optional[PostprocessFn] = None,
    postprocess_fn2: Optional[PostprocessFn] = None,
    unpadded_batch_size: Optional[torch.Tensor] = None,
):
    return _ReduceAutograd.apply(x, dim, mask, scale, x_mxscale, x_flex, x_global_scale, y_dtype, y_flex,  #
                                 y_flex_saturate_inf, y_has_mx, y_mx_scale_dtype, y_microblock_size,
                                 y_value_pack_factor, y, postprocess_fn1, postprocess_fn2, unpadded_batch_size)


# ------------------------------------------------------------


def compute_actual_scale(x, dtype, per_batch_scale=False):
    max_finite = {
        torch.float8_e5m2: MAX_FINITE_FLOAT8E5,
        torch.float8_e4m3fn: MAX_FINITE_FLOAT8E4NV,
        torch.float8_e4m3fnuz: MAX_FINITE_FLOAT8E4B8,
    }[dtype]
    maxvals = x.abs().amax(dim=tuple(range(1, x.ndim))) if per_batch_scale else x.abs().max()
    return maxvals / max_finite


def reduce_torch(x: torch.Tensor, dim: int, mask: Optional[torch.Tensor] = None,  #
                 scale: Optional[torch.Tensor] = None,  #
                 x_mxscale: Optional[torch.Tensor] = None,  #
                 x_flex: Optional[InFlexData] = InFlexData(), y_flex: Optional[OutFlexData] = OutFlexData(),
                 y_flex_saturate_inf: bool = False, postprocess_fn1: Optional[callable] = None,
                 unpadded_batch_size: Optional[torch.Tensor] = None):
    from triton_kernels.numerics_details.mxfp import downcast_to_mxfp_torch, upcast_from_mxfp_torch
    x_dtype = x.dtype
    dim_normalized = dim if dim >= 0 else dim + x.ndim
    _check_out_flex_scales(y_flex, x.shape[1] if x.ndim == 4 and dim_normalized == 0 else None)
    # upcast input
    if x_mxscale is not None:
        x = upcast_from_mxfp_torch(x, x_mxscale, torch.float32, axis=-1)
    x = x.to(torch.float32)
    if x_flex is not None:
        x *= x_flex.scale
    # upcast scale
    if scale is None:
        scale = torch.ones(1, dtype=torch.float32, device=x.device)
    scale = scale.to(torch.float32)
    # initialize mask
    if mask is None:
        mask = torch.ones(1, dtype=torch.bool, device=x.device)
    mask = mask.to(torch.bool)
    ret = torch.where(mask, x * scale, 0).sum(dim=dim)
    if postprocess_fn1 is not None:
        ret = postprocess_fn1(ret)
    if y_flex is not None:
        # Mirror the kernel: `is_per_batch` (from `expected_scale`) decides
        # whether the statistics are per batch, and `_check_out_flex_scales`
        # guarantees every scale tensor agrees with it.
        actual_scale = y_flex.actual_scale
        if actual_scale is not None:
            actual_scale.copy_(compute_actual_scale(ret, x_dtype, y_flex.is_per_batch))
        expected_scale = y_flex.expected_scale
        if expected_scale is not None:
            if y_flex.is_per_batch and ret.ndim > 1:
                # one expected scale per batch: (B,) -> (B, 1, ..., 1)
                expected_scale = expected_scale.view(-1, *([1] * (ret.ndim - 1)))
            ret = ret / expected_scale
        ret = ret.to(x_dtype)
    # downcast output
    ret_mxscale = None
    if x_mxscale is not None:
        assert y_flex is None
        ret, ret_mxscale = downcast_to_mxfp_torch(ret, torch.float8_e4m3fn, axis=-1)
    return ret.to(x_dtype), ret_mxscale
