"""One-device WeLM routing probe. Replace only the EP transport with local tensor math."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch


class LocalTransport:
    def low_latency_dispatch(self, hidden, ids, *args):
        self.dispatch_ids = ids
        # A deterministic per-expert contribution for each token and TopK slot.
        routed = hidden[:, :1].float() + ids.float()
        return routed, None, None, None, None, None, None

    def low_latency_combine(self, routed, ids, weights, *args):
        self.combine_ids = ids
        return (routed * weights).sum(dim=1, keepdim=True), None, None


@torch.inference_mode()
def test_welm_deepep_route_ids():
    from deep_ep.strategies.low_latency_strategy import DefaultLowLatencyCommStrategy
    from sglang.srt.hardware_backend.npu.graph_runner.welm_native_backend import (
        _bind_branch_activations, welm_native_capture_scope,
    )
    from sglang.srt.hardware_backend.npu.moe.topk import fused_expert_bias_topk_npu
    from sglang.srt.layers.moe.token_dispatcher.deepep import _DeepEPDispatcherImplLowLatency
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.moe.utils import DeepEPMode
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.models import welmv4

    torch.npu.set_device(0)
    rng = torch.Generator().manual_seed(1703)
    weight = torch.randn(2048, 512, generator=rng, dtype=torch.bfloat16).npu()
    bias = torch.zeros(512, device="npu")
    runtime = LocalTransport()
    strategy = DefaultLowLatencyCommStrategy.__new__(DefaultLowLatencyCommStrategy)
    strategy.runtime = runtime
    buffer = SimpleNamespace(group_size=8, low_latency_strategy=strategy,
                             low_latency_dispatch=strategy.low_latency_dispatch,
                             low_latency_combine=strategy.low_latency_combine)
    dispatch = _DeepEPDispatcherImplLowLatency.__new__(_DeepEPDispatcherImplLowLatency)
    dispatch._get_buffer = lambda: buffer
    dispatch.num_experts = 512
    dispatch.num_max_dispatch_tokens_per_rank = dispatch.num_max_dispatch_tokens_per_rank_capacity = 8
    dispatch.return_recv_hook = True
    dispatch.quant_config = {}
    dispatch.use_fp8 = dispatch.use_nvfp4 = False
    dispatch.overlap_args = dispatch.meta_overlap_args = None
    block = welmv4.Qwen2MoeSparseMoeBlock
    model = SimpleNamespace(shared_expert=None, custom_routing_function=None, tp_size=1,
                            get_npu_router_compute_weight_t=lambda: weight,
                            _resolve_deepep_mode_for_topk=lambda _: DeepEPMode.LOW_LATENCY,
                            _mask_npu_padded_topk=block._mask_npu_padded_topk)

    def topk(hidden, logits, **kwargs):
        weights, ids = fused_expert_bias_topk_npu(
            logits, bias, top_k=10, scoring_func="sigmoid", renormalize=False,
            native_router_sigmoid=True,
        )
        model.route_ids = ids
        return StandardTopKOutput(weights, ids, logits)

    def experts(hidden, routes):
        routed, ids, weights, *_ = dispatch.dispatch_a(hidden, routes)
        model.forwarded_ids = ids
        output, _, _ = dispatch.combine_a(routed, ids, weights)
        return output.expand_as(hidden)

    model.topk, model.experts = topk, experts
    batch = SimpleNamespace(forward_mode=ForwardMode.DECODE, spec_info=None,
                            enable_kv_mirror=False, welmv4_npu_deepep_scattered=True,
                            welm_prefill_graph=None)
    backend = SimpleNamespace(is_deepep=lambda: True, is_none=lambda: False)
    for rows in (8, 4, 1):
        hidden = torch.randn(rows, 2048, generator=rng, dtype=torch.bfloat16).npu()
        valid = (torch.arange(rows, device="npu") % 3) != 1
        for mk in (False, True):
            with patch.object(welmv4, "get_moe_a2a_backend", return_value=backend), (
                welm_native_capture_scope() if mk else nullcontext()
            ), _bind_branch_activations():
                output = block.forward(model, hidden, None, batch, valid_row_mask=valid,
                                       invalid_row_mask=~valid)
            torch.npu.synchronize()
            assert runtime.dispatch_ids.dtype == runtime.combine_ids.dtype == torch.int32
            # Measure the three dtype transitions at the actual Python/SDK boundaries.
            ids = model.forwarded_ids
            transitions = sum(a.dtype != b.dtype for a, b in (
                (model.route_ids, ids), (ids, runtime.dispatch_ids), (ids, runtime.combine_ids),
            ))
            for actual in (runtime.dispatch_ids, runtime.combine_ids):
                torch.testing.assert_close(actual.cpu(), model.route_ids.cpu(), rtol=0, atol=0)
            if not mk:
                reference = output.clone()
                assert model.forwarded_ids.dtype == torch.int64
                assert transitions == 3, transitions
            else:
                torch.testing.assert_close(output, reference, atol=0, rtol=0)
                assert torch.count_nonzero(output[~valid]).item() == 0
                assert model.route_ids is model.forwarded_ids is runtime.dispatch_ids is runtime.combine_ids, (
                    "MK decode must pass the original INT32 IDs through both SDK boundaries", transitions
                )
                assert transitions == 0, transitions
            print(f"rows={rows} mk={mk} id_dtype_transitions={transitions}", flush=True)


if __name__ == "__main__":
    test_welm_deepep_route_ids()
