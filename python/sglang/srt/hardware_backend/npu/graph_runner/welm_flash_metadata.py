"""SGLang-owned FlashAttention scheduling graph for one ordinary decode bucket."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch_npu

if TYPE_CHECKING:
    from sglang.srt.hardware_backend.npu.attention.ascend_backend import ForwardMetadata

logger = logging.getLogger(__name__)


def _supported_lengths(seq_lens, cu_q, used_q, used_kv):
    tensors = (seq_lens, cu_q, used_q, used_kv)
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        return False
    batch = seq_lens.numel()
    if (
        batch not in (1, 2, 4, 8, 12, 16)
        or seq_lens.device.type != "npu"
        or seq_lens.dtype not in (torch.int32, torch.int64)
        or any(t.dtype != torch.int32 for t in tensors[1:])
    ):
        return False
    spans = []
    for tensor, size in zip(tensors, (batch, batch + 1, batch, batch)):
        if (
            tensor.layout != torch.strided
            or tensor.shape != (size,)
            or tensor.stride() != (1,)
            or tensor.device != seq_lens.device
            or tensor.is_conj()
            or tensor.is_neg()
            or torch_npu.get_npu_format(tensor) not in (0, 2)
        ):
            return False
        storage = tensor.untyped_storage()
        begin = tensor.data_ptr()
        end = begin + size * tensor.element_size()
        if not storage.data_ptr() <= begin < end <= storage.data_ptr() + storage.nbytes():
            return False
        spans.append((begin, end))
    spans.sort()
    return all(left[1] <= right[0] for left, right in zip(spans, spans[1:]))


def _supported_geometry(key):
    if not isinstance(key, tuple) or len(key) != 12:
        return False
    mirror, q_heads, kv_heads, dim, mask, left, right, q, kv, out, max_q, max_kv = key
    return (
        not mirror
        and min(q_heads, kv_heads, dim) > 0
        and q_heads % kv_heads == 0
        and (max_q, max_kv) == (1, -1)
        and (q, kv, out) == ("TND", "PA_BBND", "TND")
        and (
            (mask, left, right) == (3, -1, -1)
            or (mask == 4 and left >= 0 and right == 0)
        )
    )


@dataclass(eq=False)
class DecodeFlashSchedules:
    """Keep graph, capture stream, and captured I/O alive through the last reader."""

    metadata: ForwardMetadata
    graph: torch.npu.NPUGraph
    capture_stream: torch.npu.Stream
    lengths: tuple[torch.Tensor, ...]
    schedules: dict[tuple, torch.Tensor]

    @classmethod
    def capture(cls, metadata, seq_lens):
        keys = tuple(metadata.welm_flash_schedules)
        lengths = (
            seq_lens,
            metadata.welm_flash_cu_seqlens_q,
            metadata.welm_flash_seqused_q,
            metadata.welm_flash_seqused_kv,
        )
        if not keys or not all(map(_supported_geometry, keys)):
            return None
        if not _supported_lengths(*lengths):
            return None

        try:
            from cann_ops_transformer import flash_attn_metadata
        except ImportError:
            return None

        graph_type = getattr(torch.npu, "NPUGraph", None)
        if not all(
            callable(getattr(graph_type, method, None))
            for method in ("capture_begin", "capture_end", "replay")
        ):
            return None
        _, cu_q, used_q, used_kv = lengths
        schedules = {}
        with torch.npu.device(seq_lens.device):
            graph = graph_type()
            stream = torch.npu.Stream()
            caller = torch.npu.current_stream()
            stream.wait_stream(caller)
            with torch.npu.stream(stream):
                try:
                    graph.capture_begin()
                except RuntimeError as exc:
                    # torch_npu rejects these options before beginning ACL capture.
                    if (
                        "Do not support TASK_QUEUE_ENABLE = 2" in str(exc)
                        or "capture is not supported when pin_memory_expandable_segments=True" in str(exc)
                    ):
                        logger.warning("Flash schedule graph unavailable: %s", exc)
                        return None
                    raise
                try:
                    valid = seq_lens > 0
                    used_q.copy_(valid)
                    used_kv.copy_(torch.where(valid, seq_lens, 0))
                    for key in keys:
                        (
                            _, q_heads, kv_heads, dim, mask, left, right,
                            layout_q, layout_kv, layout_out, max_q, max_kv,
                        ) = key
                        schedules[key] = flash_attn_metadata(
                            q_heads,
                            kv_heads,
                            dim,
                            cu_seqlens_q=cu_q,
                            cu_seqlens_kv=None,
                            seqused_q=used_q,
                            seqused_kv=used_kv,
                            max_seqlen_q=max_q,
                            max_seqlen_kv=max_kv,
                            mask_mode=mask,
                            win_left=left,
                            win_right=right,
                            layout_q=layout_q,
                            layout_kv=layout_kv,
                            layout_out=layout_out,
                        )
                finally:
                    graph.capture_end()
            caller.wait_stream(stream)

        owner = cls(metadata, graph, stream, lengths, schedules)
        metadata.welm_flash_schedules = schedules
        metadata.welm_flash_schedules_bound = True
        return owner

    def replay(self):
        """Submit on the current decode stream, before its model graph."""
        self.graph.replay()

    def unbind(self):
        """Release this bucket's metadata binding after its readers have finished."""
        if self.metadata.welm_flash_schedules is self.schedules:
            self.metadata.welm_flash_schedules = {}
            self.metadata.welm_flash_schedules_bound = False
