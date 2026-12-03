"""Partial-row routing parity through the installed default Ascend LL strategy."""
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch


class ExpertTransport:
    def low_latency_dispatch(self, x, ids, stats, capacity, num_experts, *options):
        # Dispatch does not receive weights. Multiple tokens may hit the same expert.
        self.ids = ids.clone()
        routed = x[:, None, :] + ids[:, :, None]
        return routed, None, None, None, None, None, None

    def low_latency_combine(self, routed, ids, weights, *args):
        return (routed * weights[:, :, None]).sum(dim=1), None, None


def test_default_ll_padding_weights():
    from deep_ep.strategies.low_latency_strategy import DefaultLowLatencyCommStrategy
    from sglang.srt.hardware_backend.npu.graph_runner.welm_native_backend import (
        welm_ll_weights_only_used_by_combine,
    )
    from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPBuffer, DeepEPDispatcher
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.models.welmv4 import Qwen2MoeSparseMoeBlock

    runtime = ExpertTransport()
    strategy = DefaultLowLatencyCommStrategy.__new__(DefaultLowLatencyCommStrategy)
    strategy.runtime = runtime
    buffer = NS(low_latency_strategy=strategy)
    inner = DeepEPDispatcher.__new__(DeepEPDispatcher)
    inner._original_dispatch_func = inner._original_combine_func = None
    inner._deepep_dispatch_hooks = None
    dispatcher = NS(_inners=[inner], _original_dispatch_func=None, _original_combine_func=None)
    experts = torch.nn.Module()
    experts.quant_method = NS(runner=NS(
        runner_backend=NS(is_ascend=lambda: True), lora_enabled=False, fused_func=None,
    ))
    experts.dispatcher = dispatcher
    with patch.object(DeepEPBuffer, "_state", return_value=NS(buffer=buffer)):
        assert welm_ll_weights_only_used_by_combine(experts)
        with patch.object(strategy, "get_name", return_value="ops"):
            assert not welm_ll_weights_only_used_by_combine(experts)
        with patch.object(inner, "_original_dispatch_func", object()):
            assert not welm_ll_weights_only_used_by_combine(experts)

    for validity in ([True], [False], [False, False], [True, False, True, False, True]):
        valid = torch.tensor(validity, device="npu")
        rows = len(validity)
        x = torch.arange(rows * 4, device="npu", dtype=torch.float32).reshape(rows, 4)
        x[~valid] = float("nan")
        x.masked_fill_(~valid[:, None], 0)
        ids = torch.tensor([3, 1], device="npu", dtype=torch.int32).repeat(rows, 1)
        weights = torch.sigmoid(x[:, :2])
        weights[~valid, 1] = float("nan")
        assert torch.all(weights[~valid, 0] == 0.5)
        results = []
        for discard in (False, True):
            routes = StandardTopKOutput(weights.clone(), ids.clone(), x)
            Qwen2MoeSparseMoeBlock._mask_npu_padded_topk(
                routes, preserve_padded_ids=True, valid_row_mask=valid,
                invalid_row_mask=~valid, discard_padded_weights=discard,
            )
            assert torch.equal(routes.topk_ids, ids)
            routed, _, handle, _, _ = strategy.low_latency_dispatch(
                x, routes.topk_ids, rows, 4, topk_weights=routes.topk_weights,
            )
            assert torch.equal(runtime.ids, ids)
            combined, _, _ = strategy.low_latency_combine(
                routed, routes.topk_ids, routes.topk_weights, handle,
            )
            if discard:
                assert torch.isnan(combined[~valid]).all()
            else:
                assert (combined[~valid] == 0).all()
            combined.add_(x).masked_fill_(~valid[:, None], 0)
            results.append(combined)
        assert torch.equal(*results)
        assert torch.equal(results[1][~valid], torch.zeros_like(results[1][~valid]))


if __name__ == "__main__":
    test_default_ll_padding_weights()
