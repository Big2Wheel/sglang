"""MK bindings for ordinary WeLM decode page tables and local OE embeddings."""

import torch
import torch_npu
import triton
import triton.language as tl
from megakernel._capture_access import record_launch
from megakernel.native.welm.decode_pages_child import decode_pages_child
from megakernel.native.welm.oe_lookup_child import oe_lookup_child
from megakernel.triton import native

from sglang.srt.distributed import get_tp_group
from sglang.srt.distributed.device_communicators.pynccl_allocator import use_symmetric_memory
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import is_allocation_symmetric
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod


@native(child=decode_pages_child)
@triton.jit
def _decode_pages(
    request_map, requests, lengths, write_slots, mapping, full_pages, swa_pages, swa_slots,
    STRIDE: tl.constexpr, CONTEXT: tl.constexpr, MAP_SIZE: tl.constexpr,
    ROWS: tl.constexpr, COLUMNS: tl.constexpr, PAGE_SIZE: tl.constexpr,
    LANES: tl.constexpr, SLOT_LANES: tl.constexpr,
):
    decode_pages_child(
        request_map, requests, lengths, write_slots, mapping, full_pages, swa_pages, swa_slots,
        STRIDE, CONTEXT, MAP_SIZE, ROWS, COLUMNS, PAGE_SIZE, LANES, SLOT_LANES,
        tl.program_id(0), tl.num_programs(0),
    )


def try_decode_pages(backend, batch, metadata):
    request_map = backend.req_to_token
    requests, lengths, slots = batch.req_pool_indices, batch.seq_lens, batch.out_cache_loc
    mapping = backend.full_to_swa_index_mapping
    full, swa, swa_slots = metadata.block_tables, metadata.block_tables_swa, metadata.swa_out_cache_loc
    tensors = (request_map, requests, lengths, slots, mapping, full, swa, swa_slots)
    if (
        backend.page_size <= 0
        or request_map.device.type != "npu"
        or any(t is None or t.device != request_map.device or t.dtype not in (torch.int32, torch.int64)
               or not t.is_contiguous() or torch_npu.get_npu_format(t) not in (0, 2) for t in tensors)
        or request_map.ndim != 2 or not request_map.numel()
        or mapping.ndim != 1 or not mapping.numel()
        or full.ndim != 2 or swa.shape != full.shape
        or any(t.shape != (full.size(0),) for t in (requests, lengths, slots, swa_slots))
        or full.dtype != torch.int32 or swa.dtype != torch.int32
        or any(t.data_ptr() % 32 for t in (full, swa, swa_slots))
    ):
        return False
    rows, columns = full.shape
    if rows == 0:
        return True
    if columns == 0:
        return False
    # Each tile owns complete 32-byte int32 store granules, except the final tail.
    lanes = max(8, min(512, triton.next_power_of_2(columns)))
    slot_lanes = min(lanes, triton.next_power_of_2(rows))
    with record_launch(tensors[:5], tensors[5:]):
        _decode_pages[(triton.cdiv(rows * columns, lanes),)](
            *tensors, request_map.stride(0), request_map.size(1), mapping.numel(),
            rows, columns, backend.page_size, lanes, slot_lanes,
            compile_mode="simd",
        )
    return True


@native(child=oe_lookup_child)
@triton.jit
def _oe_lookup(
    ids, table0, table1, table2, table3, output,
    PITCH: tl.constexpr, WIDTH: tl.constexpr,
    START0: tl.constexpr, END0: tl.constexpr, START1: tl.constexpr, END1: tl.constexpr,
    START2: tl.constexpr, END2: tl.constexpr, START3: tl.constexpr, END3: tl.constexpr,
):
    oe_lookup_child(
        ids, table0, table1, table2, table3, output, PITCH, WIDTH,
        START0, END0, START1, END1, START2, END2, START3, END3,
        tl.program_id(0), tl.num_programs(0),
    )


def _plain_weight(embedding, weight):
    # ACL-mapped host tables have no torch_npu format descriptor.
    owner = getattr(embedding, "_host_mapped_npu_allocations", {}).get("weight")
    if owner is None:
        owner = getattr(weight, "_host_mapped_npu_allocation", None)
    if owner is None:
        return torch_npu.get_npu_format(weight) in (0, 2)
    return (owner.registered and not owner.closed and owner.dev_ptr == weight.data_ptr()
            and weight.numel() * weight.element_size() <= owner.tensor_bytes)


def try_local_oe_lookup(ids, embeddings, vocab_sizes):
    if (
        ids.ndim != 2 or ids.size(0) != 4 or ids.device.type != "npu"
        or ids.dtype not in (torch.int32, torch.int64) or torch_npu.get_npu_format(ids) not in (0, 2)
        or ids.stride(1) != 1 or ids.stride(0) < ids.shape[1]
        or len(embeddings) != 4 or len(vocab_sizes) != 4
        or envs.SGLANG_ENABLE_ASYNC_ASSERT.get()
    ):
        return None
    weights = []
    bounds = []
    for embedding, size in zip(embeddings, vocab_sizes):
        if type(embedding.quant_method) is not UnquantizedEmbeddingMethod or size > embedding.org_vocab_size:
            return None
        start, end = 0, -1
        required_rows = size
        if embedding.tp_size > 1:
            shard = embedding.shard_indices
            start, end = shard.org_vocab_start_index, shard.org_vocab_end_index
            required_rows = end - start
        weight = embedding.weight
        if (weight.device != ids.device or weight.dtype != torch.bfloat16 or weight.ndim != 2
                or weight.shape[1] != 512 or weight.shape[0] < required_rows
                or not weight.is_contiguous() or weight.data_ptr() % 32 or not _plain_weight(embedding, weight)):
            return None
        weights.append(weight)
        bounds.extend((start, end))

    rows = ids.size(1)
    width = weights[0].size(1)
    with use_symmetric_memory(get_tp_group(), disabled=not is_allocation_symmetric()):
        output = torch.empty((rows, 4 * width), dtype=torch.bfloat16, device=ids.device)
    if rows == 0:
        return output
    with record_launch((ids, *weights), (output,)):
        _oe_lookup[(rows,)](ids, *weights, output, ids.stride(0), width, *bounds, compile_mode="simd")
    return output
