"""MK binding for WeLM's decode K normalization, Q/K RoPE and KV cache store."""

import torch
import torch_npu
import triton
import triton.language as tl
from megakernel._capture_access import record_launch
from megakernel.native.welm.attention_kv_child import attention_kv_child
from megakernel.triton import native
from torch.utils._python_dispatch import _disable_current_modes

from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMHATokenToKVPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool


@native(child=attention_kv_child)
@triton.jit
def _attention_kv(
    Q, K, V, Gamma, Positions, CosSin, Slots, Lengths, QOut, KCache, VCache,
    Q_STRIDE: tl.constexpr, K_STRIDE: tl.constexpr, V_STRIDE: tl.constexpr,
    Q_HEADS: tl.constexpr, KV_HEADS: tl.constexpr, Q_BLOCK: tl.constexpr,
    KV_BLOCK: tl.constexpr, DIM: tl.constexpr, ROTARY: tl.constexpr,
    CACHE_ROWS: tl.constexpr, EPS: tl.constexpr,
):
    attention_kv_child(
        Q, K, V, Gamma, Positions, CosSin, Slots, Lengths, QOut, KCache, VCache,
        Q_STRIDE, K_STRIDE, V_STRIDE, Q_HEADS, KV_HEADS, Q_BLOCK, KV_BLOCK,
        DIM, ROTARY, CACHE_ROWS, EPS, tl.program_id(0), tl.num_programs(0),
    )


def try_attention_kv(backend, batch, layer, q, k, v, gamma, eps, positions, rotary):
    if not getattr(backend, "use_welm_flash_attn", False) or layer.is_cross_attention:
        return None
    pool = backend.token_to_kv_pool
    slots = batch.out_cache_loc
    if isinstance(pool, SWAKVPool):
        if pool.layer_transfer_counter is not None:
            return None
        _, swa = pool.layers_mapping[layer.layer_id]
        if swa:
            slots = backend.forward_metadata.swa_out_cache_loc
        inner = pool.swa_kv_pool if swa else pool.full_kv_pool
    else:
        inner = pool
    if (type(inner) is not NPUMHATokenToKVPool or not inner.use_fia
            or not inner.use_scatter_pa_kv_cache or inner.post_capture_active
            or inner.layer_transfer_counter is not None or inner.is_quantized_kv_cache
            or inner.store_dtype != torch.bfloat16 or inner.dtype != torch.bfloat16):
        return None

    kc, vc = pool.get_kv_buffer(layer.layer_id)
    lengths, cache = batch.seq_lens, rotary.cos_sin_cache
    dim, rd = rotary.head_size, rotary.rotary_dim
    hq, hk = layer.tp_q_head_num, layer.tp_k_head_num
    if (q.ndim != 2 or not q.size(0) or min(hq, hk, dim, rd) <= 0 or rd > dim
            or rd % 32 or triton.next_power_of_2(rd) != rd or triton.next_power_of_2(dim) != dim
            or not rotary.is_neox_style or layer.qk_head_dim != dim or layer.v_head_dim != dim
            or layer.tp_v_head_num != hk or slots is None):
        return None
    rows = q.size(0)
    inputs = (q, k, v, gamma, positions, cache, slots, lengths)
    if (any(t.device != q.device for t in (*inputs, kc, vc)) or q.device.type != "npu"
            or any(t.dtype != torch.bfloat16 for t in (q, k, v, kc, vc))
            or any(t.shape != (rows, width) or t.stride(1) != 1 or t.stride(0) < width
                   for t, width in ((q, hq * dim), (k, hk * dim), (v, hk * dim)))
            or gamma.shape != (dim,) or gamma.dtype not in (torch.bfloat16, torch.float32)
            or cache.ndim != 2 or cache.size(1) != rd or cache.dtype != torch.float32
            or any(t.shape != (rows,) or t.dtype not in (torch.int32, torch.int64)
                   for t in (positions, slots, lengths))
            or kc.ndim != 4 or kc.shape[1:] != (1, hk, dim) or vc.shape != kc.shape
            or any(not t.is_contiguous() for t in (gamma, positions, cache, slots, lengths, kc, vc))):
        return None
    # Query physical layout on the actual layer view, including its offset in the pool.
    with _disable_current_modes():
        if any(torch_npu.get_npu_format(t) not in (0, 2, 30) for t in (*inputs, kc, vc)):
            return None
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    with record_launch(inputs, (out, kc, vc)):
        _attention_kv[(rows,)](
            *inputs, out, kc, vc, q.stride(0), k.stride(0), v.stride(0),
            hq, hk, triton.next_power_of_2(hq), triton.next_power_of_2(hk), dim, rd,
            kc.size(0), eps, compile_mode="simd",
        )
    return out
