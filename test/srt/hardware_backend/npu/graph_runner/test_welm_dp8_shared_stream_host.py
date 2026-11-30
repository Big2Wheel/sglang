"""Exercise the real MoE model forward and DP admission without an NPU."""

import sys
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock, patch

from test_welm_dp8_topk_capacity_host import load
from test_welm_postmoe_handoff_host import handoff_class


class Tensor:
    def __init__(self, name, log, *, dtype="bf16"):
        self.name, self.log, self.dtype = name, log, dtype
        self.shape = (4, 2048)
        self.device = SimpleNamespace(type="npu")

    def view(self, *_):
        return self

    def masked_fill_(self, *_):
        self.log.append(("main", f"mask_{self.name}"))

    def __getitem__(self, _):
        return self


class SharedExpertStreamTests(unittest.TestCase):
    def setUp(self):
        self.log = []
        self.current = "main"
        self.aux = object()
        self.hidden = Tensor("hidden", self.log)
        self.residual = Tensor("residual", self.log, dtype="fp32")
        self.mask = Tensor("padding", self.log)
        self.expert = Tensor("experts", self.log)
        self.shared = Tensor("shared", self.log)
        self.mode = SimpleNamespace(
            is_decode=lambda: True,
            is_decode_or_idle=lambda: True,
            is_extend_or_draft_extend_or_mixed=lambda **_: False,
        )
        self.batch = SimpleNamespace(
            forward_mode=self.mode, enable_kv_mirror=False, is_extend_in_batch=False,
            spec_info=None, welmv4_npu_deepep_scattered=True, welm_prefill_graph=None,
        )
        self.flags = SimpleNamespace(
            welm_mk_dp8_aux_stream=self.aux, welm_mk_dp8_decode_bucket=4,
        )
        self.plan = SimpleNamespace(
            role="target", has_moe_ep=True, decode_rs_ag_enabled=True,
            attn_tp_size=1, attn_tp_rank=0, moe_tp_size=1, moe_ep_size=8,
            outer_target_dp_size=8, outer_target_dp_rank=0,
        )
        self.multi_stream = False
        envs = SimpleNamespace(
            SGLANG_NPU_USE_MULTI_STREAM=SimpleNamespace(get=lambda: self.multi_stream),
            SGLANG_WELMV4_MK_DECODE_FAST_PATH=SimpleNamespace(get=lambda: True),
        )

        def record(op, result=None):
            self.log.append((self.current, op))
            return result

        @contextmanager
        def stream(value):
            self.assertIs(value, self.aux)
            self.assertEqual(self.current, "main")
            self.current = "aux"
            try:
                yield
            finally:
                self.current = "main"

        class Route:
            pass

        route = Route()

        def shared(hidden):
            self.assertIs(hidden, self.hidden)
            return record("shared_matmul_swiglu_matmul", self.shared)

        def experts(hidden, actual_route):
            self.assertIs(hidden, self.hidden)
            self.assertIs(actual_route, route)
            return record("dispatch_experts_combine", self.expert)

        def merge(expert_result, shared_result, mask, *, batched):
            self.assertIs(expert_result, self.expert)
            self.assertIs(shared_result, self.shared)
            self.assertIs(mask, self.mask)
            self.assertTrue(batched)
            record("postmoe")

        self.modules = {
            "megakernel": SimpleNamespace(
                fork_aux_stream=lambda: record("fork"),
                join_aux_stream=lambda: record("join"),
            ),
            "sglang.srt.models.welmv4_post_moe": SimpleNamespace(merge_and_mask=merge),
        }
        moe_forward = load(
            "models/welmv4.py", set(), owner=("Qwen2MoeSparseMoeBlock", {"forward"}),
            Optional=Optional, ForwardBatch=object, StandardTopKOutput=Route,
            torch=SimpleNamespace(
                Tensor=Tensor, float32="fp32", mm=lambda *a, **k: record("router_mm"),
                get_device_module=lambda: SimpleNamespace(stream=stream),
            ),
            _is_npu=True, envs=envs, DeepEPMode=SimpleNamespace(LOW_LATENCY="ll"),
            get_moe_a2a_backend=lambda: SimpleNamespace(
                is_none=lambda: False, is_deepep=lambda: True,
            ),
        )["forward"]
        self.moe = SimpleNamespace(
            shared_expert=object(), shared_expert_gate=None, custom_routing_function=None,
            get_npu_router_compute_weight_t=lambda: object(),
            topk=lambda *a, **k: record("topk", route),
            _resolve_deepep_mode_for_topk=lambda _: "ll",
            _mask_npu_padded_topk=lambda *a, **k: record("topk_mask", route),
            _forward_shared_expert=shared, experts=experts, layer_id=0,
            num_hidden_layers=48, tp_size=1, welm_runner_plan=self.plan,
        )
        self.layer = SimpleNamespace(
            mlp=Mock(
                side_effect=lambda *a, **k: moe_forward(self.moe, *a, **k),
                shared_expert=self.moe.shared_expert,
            ),
            is_final_layer=False,
            physical_layer_id=0,
        )
        self.capture = True
        self.bucket = 4
        self.run_dp = load(
            "models/welmv4_dp_attention.py", set(),
            owner=("WelmDpAttentionExecutor", {"_run_decode_low_latency_moe"}),
            WelmDpLayerState=object, Any=object, WelmDpLayout=SimpleNamespace(
                EP_SCATTERED="scattered",
            ),
            WelmPostMoEHandoff=handoff_class(),
            Optional=Optional,
            WelmRunnerRole=SimpleNamespace(TARGET_DP="target"),
            get_forward=lambda: self.flags,
            welm_dp_attn_scattered_valid_mask=lambda *a, **k: object(),
            welm_dp_attn_scattered_invalid_mask=lambda *_: self.mask,
            in_target_native_capture=lambda: self.capture,
            router_capture_bucket=lambda: self.bucket,
            postmoe_capture_bucket=lambda: self.bucket,
            torch=SimpleNamespace(bfloat16="bf16"),
            get_bool_env_var=lambda _: True, envs=envs,
        )["_run_decode_low_latency_moe"]

    def run_layer(self, already_masked=False, *, handoff=None, new_forward=True):
        if new_forward:
            self.log.clear()
        with patch.dict(sys.modules, self.modules):
            return self.run_dp(
                SimpleNamespace(runner_plan=self.plan, _store_final_components=lambda _, t: t),
                layer=self.layer, forward_batch=self.batch, active_view=object(),
                state=SimpleNamespace(
                    hidden_layout="scattered", hidden_states=self.hidden,
                    residual=self.residual, ll_moe_input_masked=already_masked,
                ),
                postmoe_handoff=handoff,
            )

    def test_order_and_zero_copy_with_both_mask_variants(self):
        for already_masked in (False, True):
            with self.subTest(already_masked=already_masked):
                result = self.run_layer(already_masked)
                self.assertIs(result.hidden_states, self.expert)
                prefix = [] if already_masked else [
                    ("main", "mask_hidden"), ("main", "mask_residual"),
                ]
                self.assertEqual(self.log, prefix + [
                    ("main", "router_mm"), ("main", "topk"), ("main", "topk_mask"),
                    ("main", "fork"), ("aux", "shared_matmul_swiglu_matmul"),
                    ("main", "dispatch_experts_combine"), ("main", "join"),
                    ("main", "postmoe"),
                ])

    def test_handoff_is_published_after_join_and_normalized_before_next_fork(self):
        handoff = handoff_class()(4)
        publish = handoff.publish

        def publish_after_join(*args):
            self.assertEqual(self.log[-1], ("main", "join"))
            self.log.append((self.current, "publish"))
            publish(*args)

        handoff.publish = publish_after_join
        result = self.run_layer(already_masked=True, handoff=handoff)
        self.assertIs(result.hidden_states, self.expert)
        self.assertNotIn(("main", "postmoe"), self.log)
        pending = handoff.consume(1, result.hidden_states)
        self.assertEqual(pending, (self.shared, self.mask))
        self.layer.layer_id = self.layer.physical_layer_id = 1
        self.layer.ppln = False
        self.layer.input_layernorm = SimpleNamespace(weight=object(), eps=1e-6)

        def fused(expert, shared, mask, residual, *_args, **_kwargs):
            self.assertIs(expert, self.expert)
            self.assertIs(shared, self.shared)
            self.assertIs(mask, self.mask)
            self.assertIs(residual, self.residual)
            self.log.append((self.current, "next_norm"))
            return self.hidden, self.residual

        normalize = load(
            "models/welmv4_dp_attention.py",
            set(),
            owner=("WelmDpAttentionExecutor", {"_normalize_input"}),
            Any=object, Optional=Optional, torch=SimpleNamespace(Tensor=Tensor, float32="fp32"),
        )["_normalize_input"]
        with patch.dict(sys.modules, {
            "sglang.srt.layers.welmv4_npu_op": SimpleNamespace(fused_postmoe_input_rms_norm_npu=fused)
        }):
            hidden, residual = normalize(
                None, layer=self.layer, hidden_states=result.hidden_states,
                residual=result.residual, postmoe_inputs=pending,
            )
        self.assertEqual((hidden, residual), (self.hidden, self.residual))
        self.run_layer(already_masked=True, handoff=handoff, new_forward=False)
        self.assertLess(self.log.index(("main", "join")), self.log.index(("main", "next_norm")))
        self.assertLess(
            self.log.index(("main", "next_norm")),
            len(self.log) - 1 - self.log[::-1].index(("main", "fork")),
        )
        self.assertEqual(handoff.consume(2, self.expert), (self.shared, self.mask))
        handoff.assert_clear()

    def test_absent_stream_keeps_serial_shared_path(self):
        self.flags.welm_mk_dp8_aux_stream = None
        self.run_layer(already_masked=True)
        self.assertEqual(self.log, [
            ("main", "shared_matmul_swiglu_matmul"), ("main", "router_mm"),
            ("main", "topk"), ("main", "topk_mask"),
            ("main", "dispatch_experts_combine"), ("main", "postmoe"),
        ])

    def test_wrong_capture_topology_or_batch_rejected(self):
        for obj, name, value in (
            (self, "capture", False),
            (self.flags, "welm_mk_dp8_decode_bucket", 8),
            (self.plan, "outer_target_dp_size", 4),
            (self.plan, "moe_tp_size", 2),
            (self.batch, "spec_info", object()),
            (self.batch, "is_extend_in_batch", True),
        ):
            with self.subTest(name=name), patch.object(obj, name, value):
                with self.assertRaisesRegex(ValueError, "WeLM DP8|fixed DP8"):
                    self.run_layer(already_masked=True)
                self.assertEqual(self.log, [])

    def test_shared_gate_and_legacy_global_multistream_rejected(self):
        for obj, name, value in (
            (self.moe, "shared_expert_gate", object()),
            (self, "multi_stream", True),
        ):
            with self.subTest(name=name), patch.object(obj, name, value):
                with self.assertRaisesRegex(RuntimeError, "fixed DeepEP Decode"):
                    self.run_layer(already_masked=True)
                self.assertEqual(self.log, [])


if __name__ == "__main__":
    unittest.main()
