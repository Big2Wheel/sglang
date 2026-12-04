"""Bounded BF16 NORMAL AllGather combine, never LOW_LATENCY.

ReduceScatter input is rank-major, not a globally contiguous token chunk.
Every slice must pack the same local token interval from ALL destination ranks.
"""
import math

import torch
import torch.distributed as dist
import torch_npu
from deep_ep.strategies.normal_strategy import AllGatherNormalCommStrategy
from deep_ep.utils import EventOverlap

MAX_RS_BYTES = 8 * 1024 * 1024


def chunk_rows(shape, element_size, world_size, max_bytes=MAX_RS_BYTES):
    if len(shape) < 2 or any(n <= 0 for n in shape):
        raise ValueError("NORMAL ReduceScatter requires a nonempty row layout")
    if world_size != 8 or shape[0] % world_size or element_size <= 0:
        raise ValueError("NORMAL ReduceScatter rank-major layout mismatch")
    rows = max_bytes // (world_size * math.prod(shape[1:]) * element_size)
    if rows < 1:
        raise ValueError("One NORMAL ReduceScatter row exceeds the verified bound")
    return min(shape[0] // world_size, rows)


def bounded_reduce_scatter(output, input_, group):
    """Blocking host API ordering; all operations use the current device stream."""
    world = dist.get_world_size(group)
    if input_.dtype != torch.bfloat16 or not input_.is_contiguous():
        raise ValueError("Bounded NORMAL combine requires contiguous BF16 input")
    rows = chunk_rows(tuple(input_.shape), input_.element_size(), world)
    local = input_.shape[0] // world
    if (tuple(output.shape) != (local, *input_.shape[1:])
            or output.dtype != input_.dtype or output.device != input_.device
            or not output.is_contiguous()):
        raise ValueError("NORMAL ReduceScatter output shape mismatch")
    if local <= rows:
        dist.reduce_scatter_tensor(output, input_, group=group)
        return
    rank_major = input_.view(world, local, *input_.shape[1:])
    for begin in range(0, local, rows):
        count = min(rows, local - begin)
        packed = rank_major[:, begin:begin + count].contiguous()
        packed = packed.view(world * count, *input_.shape[1:])
        piece = torch.empty_like(output[:count])
        dist.reduce_scatter_tensor(piece, packed, group=group)
        output[begin:begin + count].copy_(piece)


class BoundedNormalAllGather(AllGatherNormalCommStrategy):
    """Only this dedicated NORMAL strategy instance changes; dispatch is inherited."""

    def combine(self, x, handle, topk_weights=None, bias=None, config=None,
                previous_event=None, async_finish=False,
                allocate_on_comm_stream=False, combine_send_cost_stats=None):
        if self.group_size != 8 or x.dtype != torch.bfloat16:
            return super().combine(
                x, handle, topk_weights, bias, config, previous_event,
                async_finish, allocate_on_comm_stream, combine_send_cost_stats)
        if handle['group_size'] != self.group_size or handle['ep_rank'] != self.rank:
            raise ValueError("NORMAL combine handle/group mismatch")
        output = torch_npu.npu_moe_token_unpermute(
            permuted_tokens=x, sorted_indices=handle['expanded_row_idx'],
            probs=handle['topk_weights'])
        scattered = torch.empty(
            (handle['local_num_tokens'], *output.shape[1:]),
            dtype=output.dtype, device=output.device)
        bounded_reduce_scatter(scattered, output, self.group)
        return scattered.view(handle['hidden_shape']), None, EventOverlap()
