"""Fixed-row BF16 WeLM K-norm/RoPE/paged store for static Decode."""

from math import isfinite

import torch
import triton
import triton.language as tl

from sglang.srt.layers.welmv4_npu_op import _rope_npu

Q_HEADS, KV_HEADS, HEAD_DIM, ROPE_DIM, PAGE = 24, 2, 256, 64, 128


@triton.jit
def _welmv4_fixed_decode_kv_prologue_kernel(
    Q, K, V, Gamma, Positions, CosSin, Slot, KCache, VCache, NormDebug,
    eps,
    Q_HEADS: tl.constexpr, Q_BLOCK: tl.constexpr, KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr, ROPE_DIM: tl.constexpr, CACHE_ROWS: tl.constexpr,
    DEBUG_NORM: tl.constexpr,
):
    # Keep the same two independent [head, dimension] reductions as
    # mmq_style_k_rms_norm. A store/reload would convert to BF16 here.
    heads = tl.arange(0, KV_HEADS)
    dims = tl.arange(0, HEAD_DIM)
    k_off = heads[:, None] * HEAD_DIM + dims[None, :]
    raw_k = tl.load(K + k_off).to(tl.float32)
    gamma = tl.load(Gamma + dims)
    inv_rms = tl.math.rsqrt(tl.sum(raw_k * raw_k, axis=-1) / HEAD_DIM + eps)
    k_norm = raw_k * inv_rms[:, None]
    k_norm *= gamma[None, :]
    k_norm_bf16 = k_norm.to(tl.bfloat16)
    if DEBUG_NORM:
        tl.store(NormDebug + k_off, k_norm_bf16)

    slot = tl.load(Slot).to(tl.int64)
    position = tl.load(Positions).to(tl.int32)
    half: tl.constexpr = ROPE_DIM // 2
    tail: tl.constexpr = HEAD_DIM - ROPE_DIM
    lane = tl.arange(0, half)
    cos = tl.load(CosSin + position * ROPE_DIM + lane)
    sin = tl.load(CosSin + position * ROPE_DIM + half + lane)
    # Same kernel helper and same in-place packed Q storage. Even for negative
    # slot sentinels the baseline still rotates Q.
    _rope_npu(Q + tail, cos, sin, Q_HEADS, Q_BLOCK, HEAD_DIM, ROPE_DIM)
    # Every legal slot is written, including slot 0 on padded graph rows.
    # Quarantined negative slots (and out-of-range slots) are never addressed.
    if slot >= 0 and slot < CACHE_ROWS:
        start = slot * (KV_HEADS * HEAD_DIM)
        tl.store(KCache + start + k_off, k_norm_bf16, mask=dims[None, :] < tail)
        raw_v = tl.load(V + k_off)
        tl.store(VCache + start + k_off, raw_v)

        # Reload only the rotary half lanes of the raw K so that each write is
        # contiguous. The reduction and operation order stay unchanged,
        # including the BF16 rounding BEFORE using the FP32 cos/sin table.
        t1 = tail + lane
        t2 = tail + half + lane
        head_base = heads[:, None] * HEAD_DIM
        k1 = tl.load(K + head_base + t1[None, :]).to(tl.float32)
        k2 = tl.load(K + head_base + t2[None, :]).to(tl.float32)
        k1 *= inv_rms[:, None]
        k2 *= inv_rms[:, None]
        k1 *= tl.load(Gamma + t1)[None, :]
        k2 *= tl.load(Gamma + t2)[None, :]
        x1, x2 = k1.to(tl.bfloat16), k2.to(tl.bfloat16)
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        tl.store(KCache + start + head_base + t1[None, :], out1)
        tl.store(KCache + start + head_base + t2[None, :], out2)


def _overlap(lhs, rhs):
    def interval(t):
        start = t.data_ptr()
        span = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
        return start, start + span * t.element_size()

    l0, l1 = interval(lhs)
    r0, r1 = interval(rhs)
    return l0 < r1 and r0 < l1


def fused_fixed_decode_kv_prologue(
    q, k, v, gamma, positions, cos_sin, slot, key_cache, value_cache, eps,
    *, norm_debug=None,
):
    """Use the real cache slots without mutating potentially mirrored raw K/V."""
    tensors = (q, k, v, gamma, positions, cos_sin, slot, key_cache, value_cache)
    if norm_debug is not None:
        tensors = (*tensors, norm_debug)
    if (
        q.device.type != "npu"
        or any(t.device != q.device or not t.is_contiguous() for t in tensors)
        or q.shape != (1, Q_HEADS, HEAD_DIM)
        or k.shape != (1, KV_HEADS, HEAD_DIM)
        or v.shape != k.shape
        or any(t.dtype != torch.bfloat16 for t in (q, k, v, key_cache, value_cache))
        or gamma.shape != (HEAD_DIM,)
        or gamma.dtype not in (torch.bfloat16, torch.float32)
        or positions.shape != (1,)
        or positions.dtype not in (torch.int32, torch.int64)
        or cos_sin.ndim != 2
        or cos_sin.shape[1] != ROPE_DIM
        or cos_sin.dtype != torch.float32
        or slot.shape != (1,)
        or slot.dtype not in (torch.int32, torch.int64)
        or key_cache.ndim != 4
        or key_cache.shape[1:] != (PAGE, KV_HEADS, HEAD_DIM)
        or key_cache.shape != value_cache.shape
        or (norm_debug is not None and (norm_debug.shape != k.shape or norm_debug.dtype != k.dtype))
    ):
        raise ValueError("Prototype requires contiguous fixed-row BF16 WeLM attention on a single NPU")
    destinations = (q, key_cache, value_cache)
    if norm_debug is not None:
        destinations = (*destinations, norm_debug)
    readonly = (k, v, gamma, positions, cos_sin, slot)
    for index, dest in enumerate(destinations):
        if any(_overlap(dest, peer) for peer in (*readonly, *destinations[:index])):
            raise ValueError("Prototype does not support overlapping read/write intervals")

    _welmv4_fixed_decode_kv_prologue_kernel[(1,)](
        q, k, v, gamma, positions, cos_sin, slot, key_cache, value_cache,
        norm_debug if norm_debug is not None else k,
        eps, Q_HEADS, triton.next_power_of_2(Q_HEADS), KV_HEADS, HEAD_DIM,
        ROPE_DIM, key_cache.shape[0] * PAGE, norm_debug is not None,
    )
    return q


@triton.jit
def _write_decode_kv_row(
    Q, K, V, Gamma, Positions, CosSin, Slot, KCache, VCache, OutQ, eps,
    row,
    Q_STRIDE: tl.constexpr, K_STRIDE: tl.constexpr, V_STRIDE: tl.constexpr,
    Q_HEADS: tl.constexpr, Q_BLOCK: tl.constexpr, KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr, ROPE_DIM: tl.constexpr,
    POSITION_ROWS: tl.constexpr, CACHE_ROWS: tl.constexpr,
):
    # The split views and KV mirror may share a fused projection storage.
    # Never modify Q, raw K or raw V. Pack Q and store the target slot directly.
    row = row.to(tl.int64)
    head = tl.arange(0, Q_BLOCK)
    kv_head = tl.arange(0, KV_HEADS)
    dim = tl.arange(0, HEAD_DIM)
    half: tl.constexpr = ROPE_DIM // 2
    prefix: tl.constexpr = HEAD_DIM - ROPE_DIM
    lane = tl.arange(0, half)

    position = tl.load(Positions + row).to(tl.int64)
    valid_position = (position >= 0) & (position < POSITION_ROWS)
    position = tl.where(valid_position, position, 0)
    cos = tl.load(CosSin + position * ROPE_DIM + lane, mask=valid_position, other=1.0)
    sin = tl.load(CosSin + position * ROPE_DIM + half + lane, mask=valid_position, other=0.0)

    q_src = Q + row * Q_STRIDE + head[:, None] * HEAD_DIM
    q_dst = OutQ + (row * Q_HEADS + head[:, None]) * HEAD_DIM
    q_mask = head[:, None] < Q_HEADS
    q_prefix_mask = q_mask & (dim[None, :] < prefix)
    q_prefix = tl.load(q_src + dim[None, :], mask=q_prefix_mask, other=0)
    tl.store(q_dst + dim[None, :], q_prefix, mask=q_prefix_mask)
    q1 = tl.load(q_src + prefix + lane[None, :], mask=q_mask, other=0)
    q2 = tl.load(q_src + prefix + half + lane[None, :], mask=q_mask, other=0)
    tl.store(q_dst + prefix + lane[None, :], q1 * cos - q2 * sin, mask=q_mask)
    tl.store(q_dst + prefix + half + lane[None, :], q1 * sin + q2 * cos, mask=q_mask)

    slot = tl.load(Slot + row).to(tl.int64)
    if slot >= 0 and slot < CACHE_ROWS:
        k_src = K + row * K_STRIDE + kv_head[:, None] * HEAD_DIM
        v_src = V + row * V_STRIDE + kv_head[:, None] * HEAD_DIM
        cache_offset = (slot * KV_HEADS + kv_head[:, None]) * HEAD_DIM
        raw_k = tl.load(k_src + dim[None, :]).to(tl.float32)
        gamma = tl.load(Gamma + dim)
        inv_rms = tl.math.rsqrt(tl.sum(raw_k * raw_k, axis=-1) / HEAD_DIM + eps)
        norm = (raw_k * inv_rms[:, None]) * gamma[None, :]
        # Match stock mmq RMSNorm's BF16 store BEFORE the FP32 RoPE.
        tl.store(
            KCache + cache_offset + dim[None, :],
            norm.to(tl.bfloat16),
            mask=dim[None, :] < prefix,
        )
        tl.store(VCache + cache_offset + dim[None, :], tl.load(v_src + dim[None, :]))

        # Use two contiguous half-rows like the fixed single-row implementation.
        # Raw K comes from the projection; no normalized intermediate goes to GM.
        k1 = tl.load(k_src + prefix + lane[None, :]).to(tl.float32)
        k2 = tl.load(k_src + prefix + half + lane[None, :]).to(tl.float32)
        g1 = tl.load(Gamma + prefix + lane)
        g2 = tl.load(Gamma + prefix + half + lane)
        x1 = ((k1 * inv_rms[:, None]) * g1[None, :]).to(tl.bfloat16)
        x2 = ((k2 * inv_rms[:, None]) * g2[None, :]).to(tl.bfloat16)
        tl.store(KCache + cache_offset + prefix + lane[None, :], x1 * cos - x2 * sin)
        tl.store(KCache + cache_offset + prefix + half + lane[None, :], x1 * sin + x2 * cos)


@triton.jit
def _welmv4_batched_decode_kv_prologue_kernel(
    Q, K, V, Gamma, Positions, CosSin, Slot, KCache, VCache, OutQ, eps,
    Q_STRIDE: tl.constexpr, K_STRIDE: tl.constexpr, V_STRIDE: tl.constexpr,
    Q_HEADS: tl.constexpr, Q_BLOCK: tl.constexpr, KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr, ROPE_DIM: tl.constexpr,
    POSITION_ROWS: tl.constexpr, CACHE_ROWS: tl.constexpr,
    BATCH: tl.constexpr, PROGRAMS: tl.constexpr,
):
    program = tl.program_id(0)
    if BATCH == PROGRAMS:
        # Preserve the straight-line kernel when every row has its own core.
        _write_decode_kv_row(
            Q, K, V, Gamma, Positions, CosSin, Slot, KCache, VCache, OutQ,
            eps, program, Q_STRIDE, K_STRIDE, V_STRIDE, Q_HEADS, Q_BLOCK,
            KV_HEADS, HEAD_DIM, ROPE_DIM, POSITION_ROWS, CACHE_ROWS,
        )
    else:
        for row in tl.range(program, BATCH, PROGRAMS):
            _write_decode_kv_row(
                Q, K, V, Gamma, Positions, CosSin, Slot, KCache, VCache, OutQ,
                eps, row, Q_STRIDE, K_STRIDE, V_STRIDE, Q_HEADS, Q_BLOCK,
                KV_HEADS, HEAD_DIM, ROPE_DIM, POSITION_ROWS, CACHE_ROWS,
            )


def _decode_kv_programs(batch: int, vectors: int) -> int:
    if batch <= 0 or vectors <= 0:
        raise ValueError("DP8 Decode KV write requires positive row and Vector counts")
    return min(batch, vectors)


def fused_batched_decode_kv_prologue(
    q, k, v, gamma, positions, cos_sin, slot, key_cache, value_cache, eps,
):
    """Pack/rotate Q and write one fixed DP8 Decode slot per row.

    Slot uniqueness, the validity of active positions and the layer's physical
    cache format are prerequisites enforced by the fixed Decode caller.
    """
    batch = q.shape[0] if q.ndim == 3 else 0
    readonly = (q, k, v, gamma, positions, cos_sin, slot)
    caches = (key_cache, value_cache)

    def row_packed(t, heads):
        return (
            t.shape == (batch, heads, HEAD_DIM)
            and t.stride()[1:] == (HEAD_DIM, 1)
            and t.stride(0) >= heads * HEAD_DIM
        )

    if (
        batch < 1
        or q.device.type != "npu"
        or any(t.device != q.device for t in (*readonly, *caches))
        or not row_packed(q, Q_HEADS)
        or not row_packed(k, KV_HEADS)
        or not row_packed(v, KV_HEADS)
        or any(t.dtype != torch.bfloat16 for t in (q, k, v, *caches))
        or any(not t.is_contiguous() for t in (gamma, positions, cos_sin, slot, *caches))
        or gamma.shape != (HEAD_DIM,)
        or gamma.dtype not in (torch.bfloat16, torch.float32)
        or positions.shape != (batch,)
        or positions.dtype not in (torch.int32, torch.int64)
        or cos_sin.ndim != 2
        or cos_sin.shape[0] == 0
        or cos_sin.shape[1] != ROPE_DIM
        or cos_sin.dtype != torch.float32
        or slot.shape != (batch,)
        or slot.dtype != torch.int32
        or key_cache.ndim != 4
        or key_cache.shape[0] == 0
        or key_cache.shape[1] < 1
        or (batch > 1 and key_cache.shape[1] <= batch)  # distinct padding slots
        or key_cache.shape[2:] != (KV_HEADS, HEAD_DIM)
        or key_cache.shape != value_cache.shape
        or not isfinite(eps)
        or eps <= 0
    ):
        raise ValueError("Invalid DP8 BF16 Decode KV prologue geometry")

    if _overlap(key_cache, value_cache) or any(
        _overlap(cache, source) for cache in caches for source in readonly
    ):
        raise ValueError("DP8 decode KV cache aliases an input or the other cache")

    from megakernel.ops._device import get_device_properties

    _, vectors = get_device_properties()
    programs = _decode_kv_programs(batch, vectors)
    out_q = q.new_empty((batch, Q_HEADS, HEAD_DIM))
    _welmv4_batched_decode_kv_prologue_kernel[(programs,)](
        q, k, v, gamma, positions, cos_sin, slot, key_cache, value_cache, out_q, eps,
        q.stride(0), k.stride(0), v.stride(0), Q_HEADS, triton.next_power_of_2(Q_HEADS),
        KV_HEADS, HEAD_DIM, ROPE_DIM, cos_sin.shape[0], key_cache.shape[0] * key_cache.shape[1],
        batch, programs,
    )
    return out_q
