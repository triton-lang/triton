from triton.language import core


def _hwreg(reg_id, offset, size):
    # llvm.amdgcn.s.getreg takes the s_getreg_b32 simm16 operand:
    # id[5:0] | offset[10:6] | (size - 1)[15:11].
    return reg_id | (offset << 6) | ((size - 1) << 11)


@core.extern
def memrealtime(_semantic=None):
    """
    Returns a 64-bit real time-counter value
    """
    target_arch = _semantic.builder.options.arch
    # LLVM tracks s_memrealtime as an SMEM access and s_sendmsg_rtn as a
    # SQ message, so SIInsertWaitcnts emits the lgkmcnt/kmcnt wait the
    # inline asm here used to spell out, placed at the first use.
    if 'gfx11' in target_arch or 'gfx12' in target_arch:
        return core.extern_elementwise("", "", [131],  # MSG_RTN_GET_REALTIME
                                       {(core.int32, ): ("llvm.amdgcn.s.sendmsg.rtn.i64", core.int64)}, is_pure=False,
                                       _semantic=_semantic)
    return core.extern_elementwise("", "", [], {(): ("llvm.amdgcn.s.memrealtime", core.int64)}, is_pure=False,
                                   _semantic=_semantic)


@core.extern
def smid(_semantic=None):
    """
    Returns the compute unit / workgroup processor ID for the current wave.

    GCN/CDNA (gfx9xx): reads CU_ID, SH_ID, and SE_ID fields from HW_REG_HW_ID
    (register 4) as a packed value.  On multi-XCC parts (gfx942/gfx950) the
    XCC_ID is NOT included; values are unique only within a single XCC.

    RDNA (gfx11xx/gfx12xx): reads WGP_ID from HW_REG_HW_ID1
    (register 23).  Values are unique only within a shader array.
    """
    target_arch = _semantic.builder.options.arch
    if 'gfx9' in target_arch:
        # HW_REG_HW_ID (reg 4), bits [15:8]:
        #   [11:8]  CU_ID  (4 bits)
        #   [12]    SH_ID  (1 bit)
        #   [15:13] SE_ID  (2-3 bits depending on chip)
        hwreg = _hwreg(4, 8, 8)
    elif 'gfx11' in target_arch or 'gfx12' in target_arch:
        # HW_REG_HW_ID1 (reg 23), bits [13:10]: WGP_ID (4 bits)
        hwreg = _hwreg(23, 10, 4)
    else:
        raise ValueError(f"smid is not supported on {target_arch}")
    return core.extern_elementwise("", "", [hwreg], {(core.int32, ): ("llvm.amdgcn.s.getreg", core.int32)},
                                   is_pure=True, _semantic=_semantic)


@core.builtin
def num_threads(_semantic=None):
    opts = _semantic.builder.options
    return core.constexpr(opts.num_warps * opts.warp_size)


@core.builtin
def num_warps(_semantic=None):
    return core.constexpr(_semantic.builder.options.num_warps)
