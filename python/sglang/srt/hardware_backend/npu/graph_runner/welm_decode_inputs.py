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
    COLUMNS: tl.constexpr, LANES: tl.constexpr,
):
    decode_pages_child(
        request_map, requests, lengths, write_slots, mapping, full_pages, swa_pages, swa_slots,
        STRIDE, CONTEXT, MAP_SIZE, COLUMNS, LANES, tl.program_id(0), tl.num_programs(0),
    )


def try_decode_pages(backend, batch, metadata):
    request_map = backend.req_to_token
    requests, lengths, slots = batch.req_pool_indices, batch.seq_lens, batch.out_cache_loc
    mapping = backend.full_to_swa_index_mapping
    full, swa, swa_slots = metadata.block_tables, metadata.block_tables_swa, metadata.swa_out_cache_loc
    tensors = (request_map, requests, lengths, slots, mapping, full, swa, swa_slots)
    if (
        backend.page_size != 128
        or envs.SGLANG_NPU_USE_MULTI_STREAM.get()
        or request_map.device.type != "npu"
        or not torch.npu.get_device_name(request_map.device).startswith("Ascend950")
        or any(t is None or t.device != request_map.device or t.dtype not in (torch.int32, torch.int64)
               or not t.is_contiguous() or torch_npu.get_npu_format(t) not in (0, 2) for t in tensors)
        or request_map.ndim != 2 or not request_map.numel()
        or mapping.ndim != 1 or not mapping.numel()
        or any(t.shape != (8,) for t in (requests, lengths, slots, swa_slots))
        or full.shape != (8, 2048) or swa.shape != full.shape
        or full.dtype != torch.int32 or swa.dtype != torch.int32
        or any(t.data_ptr() % 32 for t in (full, swa, swa_slots))
    ):
        return False
    with record_launch(tensors[:5], tensors[5:]):
        _decode_pages[(32,)](
            *tensors, request_map.stride(0), request_map.shape[1], mapping.numel(), 2048, 512,
            compile_mode="simd",
        )
    return True


@native(child=oe_lookup_child)
@triton.jit
def _oe_lookup(ids, table0, table1, table2, table3, output, PITCH: tl.constexpr, WIDTH: tl.constexpr):
    oe_lookup_child(ids, table0, table1, table2, table3, output, PITCH, WIDTH, tl.program_id(0), tl.num_programs(0))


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
        ids.shape != (4, 8) or ids.device.type != "npu"
        or not torch.npu.get_device_name(ids.device).startswith("Ascend950")
        or ids.dtype not in (torch.int32, torch.int64) or torch_npu.get_npu_format(ids) not in (0, 2)
        or ids.stride(1) != 1 or ids.stride(0) < ids.shape[1]
        or len(embeddings) != 4 or len(vocab_sizes) != 4
        or envs.SGLANG_ENABLE_ASYNC_ASSERT.get() or envs.SGLANG_NPU_USE_MULTI_STREAM.get()
    ):
        return None
    weights = []
    for embedding, size in zip(embeddings, vocab_sizes):
        if embedding.tp_size != 1 or type(embedding.quant_method) is not UnquantizedEmbeddingMethod:
            return None
        weight = embedding.weight
        if (weight.device != ids.device or weight.dtype != torch.bfloat16 or weight.ndim != 2
                or weight.shape[1] != 512 or weight.shape[0] < size
                or not weight.is_contiguous() or weight.data_ptr() % 32 or not _plain_weight(embedding, weight)):
            return None
        weights.append(weight)

    with use_symmetric_memory(get_tp_group(), disabled=not is_allocation_symmetric()):
        output = torch.empty((8, 2048), dtype=torch.bfloat16, device=ids.device)
    with record_launch((ids, *weights), (output,)):
        _oe_lookup[(8,)](ids, *weights, output, ids.stride(0), 512)
    return output
