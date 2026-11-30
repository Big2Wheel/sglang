"""CPU tests for the WeLMv4 adjacent-layer PostMoE handoff."""

import sys
import unittest
from types import SimpleNamespace as NS
from typing import Any, Optional
from unittest.mock import Mock, patch

from test_welm_dp8_topk_capacity_host import load


DP = "models/welmv4_dp_attention.py"
MODEL = "models/welmv4.py"
NPU_OP = "sglang.srt.layers.welmv4_npu_op"
FP32 = "fp32"
BF16 = "bf16"


def handoff_class():
    return load(DP, {"WelmPostMoEHandoff"}, torch=NS(Tensor=object), Optional=Optional)[
        "WelmPostMoEHandoff"
    ]


class TestPostMoEHandoff(unittest.TestCase):
    def test_adjacent_explicit_consumer_and_fail_fast(self):
        handoff = handoff_class()(4)
        expert, shared, invalid = object(), object(), object()
        self.assertIsNone(handoff.consume(0, expert))
        with self.assertRaisesRegex(RuntimeError, "Missing deferred"):
            handoff.consume(1, expert)
        with self.assertRaisesRegex(RuntimeError, "shared expert"):
            handoff.publish(0, expert, None, invalid)
        handoff.publish(0, expert, shared, invalid)
        with self.assertRaisesRegex(RuntimeError, "Unconsumed deferred"):
            handoff.assert_clear()
        with self.assertRaisesRegex(RuntimeError, "Unconsumed deferred"):
            handoff.publish(1, expert, shared, invalid)
        for wrong_layer, wrong_input in ((2, expert), (1, object())):
            with self.assertRaisesRegex(RuntimeError, "wrong layer input"):
                handoff.consume(wrong_layer, wrong_input)
        self.assertEqual(handoff.consume(1, expert), (shared, invalid))
        with self.assertRaisesRegex(RuntimeError, "Missing deferred"):
            handoff.consume(1, expert)
        handoff.assert_clear()

    def test_scope_preserves_native_and_opt_out_and_guards_observers(self):
        condition = NS(capture=True, bucket=3, decode=True)
        flags = NS(welm_mk_dp8_decode_bucket=3)
        global_hooks = NS(_global_forward_pre_hooks={}, _global_forward_hooks={})
        start = load(
            MODEL,
            set(),
            owner=("Qwen2MoeModel", {"_new_postmoe_handoff"}),
            ForwardBatch=object,
            WelmPostMoEHandoff=handoff_class(),
            in_target_native_capture=lambda: condition.capture,
            postmoe_capture_bucket=lambda: condition.bucket,
            get_forward=lambda: flags,
            torch=NS(nn=NS(modules=NS(module=global_hooks))),
        )["_new_postmoe_handoff"]

        def module(**attrs):
            return NS(_forward_pre_hooks={}, _forward_hooks={}, **attrs)

        layer = module(mlp=module(), input_layernorm=module(norm=module()))
        pp = NS(is_first_rank=True, is_last_rank=True)
        model = NS(
            start_layer=0,
            end_layer=1,
            layers=[layer],
            layers_to_capture=[],
            pp_group=pp,
        )
        batch = NS(
            forward_mode=NS(is_decode_or_idle=lambda: condition.decode),
            spec_info=None,
            is_extend_in_batch=False,
            can_run_tbo=False,
            welm_prefill_graph=None,
        )
        self.assertEqual(start(model, batch).bucket, 3)
        layer._forward_hooks[0] = NS(_welm_mk_launch_count_only=True)
        self.assertEqual(start(model, batch).bucket, 3)
        for obj, attr, bad in (
            (condition, "bucket", -1),
            (flags, "welm_mk_dp8_decode_bucket", 4),
            (condition, "decode", False),
            (batch, "spec_info", object()),
            (batch, "is_extend_in_batch", True),
            (batch, "can_run_tbo", True),
            (batch, "welm_prefill_graph", object()),
            (model, "layers_to_capture", [1]),
            (pp, "is_last_rank", False),
        ):
            with self.subTest(attr=attr), patch.object(obj, attr, bad):
                with self.assertRaisesRegex(RuntimeError, "plain Decode layer loop"):
                    start(model, batch)
        for hooks in (layer._forward_pre_hooks, layer.mlp._forward_hooks):
            hooks[1] = lambda *_: None
            with self.assertRaisesRegex(RuntimeError, "activation hooks"):
                start(model, batch)
            del hooks[1]
        global_hooks._global_forward_hooks[1] = lambda *_: None
        with self.assertRaisesRegex(RuntimeError, "global forward hooks"):
            start(model, batch)
        # All of these preserve the original behavior, including observers.
        with patch.object(condition, "capture", False):
            self.assertIsNone(start(model, batch))
        for disabled in (None, 0):
            with patch.object(condition, "bucket", disabled):
                self.assertIsNone(start(model, batch))

    def test_transport_scope_and_row_geometry(self):
        target, ll = object(), object()
        condition = NS(capture=True, bucket=None, decode=True)
        enabled = load(
            DP,
            set(),
            owner=("WelmDpAttentionExecutor", {"_postmoe_input_matches"}),
            in_target_native_capture=lambda: condition.capture,
            postmoe_capture_bucket=lambda: condition.bucket,
            WelmRunnerRole=NS(TARGET_DP=target),
            WelmMoeTransport=NS(DEEPEP_LOW_LATENCY_SCATTERED=ll),
            torch=NS(bfloat16=BF16),
        )["_postmoe_input_matches"]
        plan = NS(
            role=target,
            decode_rs_ag_enabled=True,
            attn_tp_size=1,
            moe_tp_size=1,
            outer_target_dp_size=8,
            moe_ep_size=8,
        )
        batch_plan = NS(moe_transport=ll)
        batch = NS(
            forward_mode=NS(is_decode_or_idle=lambda: condition.decode),
            spec_info=None,
            is_extend_in_batch=False,
        )
        for rows in (1, 2, 3, 4, 7, 8, 16, 32, 64, 129):
            condition.bucket = rows
            pending = NS(bucket=rows)
            hidden = NS(
                shape=(rows, 2048), dtype=BF16, device=NS(type="npu"), dim=lambda: 2
            )
            self.assertTrue(enabled(pending, plan, batch_plan, batch, hidden))
        for obj, attr, bad in (
            (condition, "capture", False),
            (condition, "bucket", 4),
            (plan, "decode_rs_ag_enabled", False),
            (plan, "attn_tp_size", 2),
            (plan, "moe_tp_size", 2),
            (plan, "outer_target_dp_size", 4),
            (plan, "moe_ep_size", 4),
            (plan, "role", object()),
            (batch_plan, "moe_transport", object()),
            (condition, "decode", False),
            (batch, "is_extend_in_batch", True),
            (batch, "spec_info", object()),
            (hidden, "dtype", FP32),
            (hidden, "device", NS(type="cpu")),
            (hidden, "shape", (1, 2048)),
        ):
            with self.subTest(attr=attr), patch.object(obj, attr, bad):
                self.assertFalse(enabled(pending, plan, batch_plan, batch, hidden))

    def test_fused_norm_uses_next_layers_residual_mode(self):
        norm = load(
            DP,
            set(),
            owner=("WelmDpAttentionExecutor", {"_normalize_input"}),
            Any=Any,
            Optional=Optional,
            torch=NS(Tensor=object, float32=FP32),
        )["_normalize_input"]
        expected_outputs = object(), object()
        launcher = Mock(return_value=expected_outputs)
        input_layernorm = Mock()
        expert = NS(shape=(4, 2048), dtype=BF16)
        shared, invalid, residual = object(), object(), object()
        layer = NS(
            layer_id=1, ppln=True, prenorm_layer_idx=[1], input_layernorm=input_layernorm
        )
        op = NS(fused_postmoe_input_rms_norm_npu=launcher)
        with patch.dict(sys.modules, {NPU_OP: op}):
            for layer_id, expected_flag in ((1, False), (2, True)):
                layer.layer_id = layer_id
                self.assertIs(
                    norm(
                        None,
                        layer=layer,
                        hidden_states=expert,
                        residual=residual,
                        postmoe_inputs=(shared, invalid),
                    ),
                    expected_outputs,
                )
                launcher.assert_called_with(
                    expert,
                    shared,
                    invalid,
                    residual,
                    input_layernorm.weight,
                    input_layernorm.eps,
                    residual_after_layernorm=expected_flag,
                )
        input_layernorm.assert_not_called()

    def test_nonfinal_defers_and_final_keeps_original_merged_output(self):
        scattered, target = object(), object()
        expert, shared, invalid, merged = object(), object(), object(), object()
        gather = Mock(side_effect=lambda x, **_: x)
        run_moe = load(
            DP,
            set(),
            owner=("WelmDpAttentionExecutor", {"_run_decode_low_latency_moe"}),
            WelmDpLayerState=object,
            WelmPostMoEHandoff=handoff_class(),
            WelmDpLayout=NS(EP_SCATTERED=scattered, DP_LOCAL_TP_ATTN_FULL=object()),
            WelmRunnerRole=NS(TARGET_DP=target),
            Optional=Optional,
            Any=Any,
            envs=NS(SGLANG_WELMV4_MK_DECODE_FAST_PATH=NS(get=lambda: True)),
            get_bool_env_var=lambda _: True,
            torch=NS(bfloat16=BF16),
            postmoe_capture_bucket=lambda: 4,
            router_capture_bucket=lambda: 4,
            get_forward=lambda: NS(welm_mk_dp8_aux_stream=None),
            welm_dp_attn_scattered_valid_mask=lambda *_a, **_kw: object(),
            welm_dp_attn_scattered_invalid_mask=lambda _: invalid,
            welm_attn_all_gather_rows=gather,
        )["_run_decode_low_latency_moe"]
        plan = NS(
            role=target,
            outer_target_dp_rank=0,
            outer_target_dp_size=8,
            moe_ep_size=8,
            attn_tp_rank=0,
            attn_tp_size=1,
            attn_tp_group=object(),
        )
        executor = NS(runner_plan=plan, _store_final_components=lambda _, value: value)
        layer = NS(
            physical_layer_id=0,
            is_final_layer=False,
            mlp=Mock(side_effect=[(expert, expert, shared), merged]),
        )
        layer.mlp.shared_expert = object()
        batch = NS(
            forward_mode=NS(is_decode_or_idle=lambda: True),
            spec_info=None,
            is_extend_in_batch=False,
        )
        handoff = handoff_class()(4)
        for final in (False, True):
            layer.is_final_layer = final
            state = NS(
                ll_moe_input_masked=True,
                hidden_layout=scattered,
                residual=object(),
                hidden_states=NS(shape=(4, 2048), dtype=BF16, device=NS(type="npu")),
            )
            result = run_moe(
                executor,
                layer=layer,
                state=state,
                forward_batch=batch,
                active_view=object(),
                postmoe_handoff=handoff,
            )
            self.assertIs(result.hidden_states, merged if final else expert)
            flags = layer.mlp.call_args.kwargs
            self.assertEqual(flags["return_components"], not final)
            self.assertEqual(flags["skip_component_output"], not final)
            self.assertEqual(flags["allow_inplace_expert_shared_merge"], final)
            self.assertEqual(flags["fuse_postmerge_mask"], final)
            if not final:
                self.assertEqual(handoff.consume(1, expert), (shared, invalid))
            handoff.assert_clear()
        self.assertEqual(gather.call_count, 2)


if __name__ == "__main__":
    unittest.main()
