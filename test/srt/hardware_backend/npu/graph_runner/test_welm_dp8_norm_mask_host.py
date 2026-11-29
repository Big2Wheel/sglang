"""CPU coverage of WeLM DP8 O-Norm routing and the masked Triton wrapper."""

import unittest
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock

from test_welm_dp8_topk_capacity_host import load


class Tensor:
    def __init__(self, shape, dtype, *, device="npu", contiguous=True):
        self.shape = shape
        self.dtype = dtype
        self.device = SimpleNamespace(type=device)
        self._contiguous = contiguous

    def dim(self):
        return len(self.shape)

    def contiguous(self):
        return self

    def is_contiguous(self):
        return self._contiguous


class TestWelmDP8MaskedNorm(unittest.TestCase):
    def test_only_matching_stock_dp8_decode_capture_can_fuse(self):
        target_dp, deepep_ll = object(), object()
        capture = Mock(return_value=True)
        flags = SimpleNamespace(welm_mk_dp8_decode_bucket=4)
        enabled = load(
            "models/welmv4_dp_attention.py",
            set(),
            owner=("WelmDpAttentionExecutor", {"_use_dp8_masked_o_norm"}),
            in_target_native_capture=capture,
            get_forward=lambda: flags,
            WelmMoeTransport=SimpleNamespace(DEEPEP_LOW_LATENCY_SCATTERED=deepep_ll),
            WelmRunnerRole=SimpleNamespace(TARGET_DP=target_dp),
            torch=SimpleNamespace(bfloat16="bf16", float32="fp32"),
        )["_use_dp8_masked_o_norm"]
        plan = SimpleNamespace(
            role=target_dp,
            decode_rs_ag_enabled=True,
            attn_tp_size=1,
            moe_tp_size=1,
            outer_target_dp_size=8,
            moe_ep_size=8,
        )
        batch_plan = SimpleNamespace(moe_transport=deepep_ll)
        decode_mode = Mock(return_value=True)
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_decode_or_idle=decode_mode),
            spec_info=None,
            is_extend_in_batch=False,
        )
        activation, residual = Tensor((4, 2048), "bf16"), Tensor((4, 2048), "fp32")

        def can_fuse():
            return enabled(plan, batch_plan, batch, activation, residual)

        self.assertTrue(can_fuse())
        for obj, attr, bad in (
            (flags, "welm_mk_dp8_decode_bucket", None),
            (flags, "welm_mk_dp8_decode_bucket", True),
            (flags, "welm_mk_dp8_decode_bucket", 8),
            (plan, "outer_target_dp_size", 4),
            (plan, "attn_tp_size", 2),
            (plan, "decode_rs_ag_enabled", False),
            (batch_plan, "moe_transport", object()),
            (batch, "spec_info", object()),
            (batch, "is_extend_in_batch", True),
            (decode_mode, "return_value", False),
            (capture, "return_value", False),
            (activation, "dtype", "fp16"),
            (residual, "dtype", "bf16"),
            (residual, "device", SimpleNamespace(type="cpu")),
            (residual, "shape", (4, 1024)),
        ):
            old = getattr(obj, attr)
            with self.subTest(attr=attr, bad=bad):
                try:
                    setattr(obj, attr, bad)
                    self.assertFalse(can_fuse())
                finally:
                    setattr(obj, attr, old)

    def test_masked_kernel_uses_the_same_grid_and_live_mask_at_any_valid_width(self):
        plain, masked = {}, {}

        class Launcher:
            def __init__(self, calls):
                self.calls = calls

            def __getitem__(self, grid):
                return lambda *args: self.calls.update(grid=grid, args=args)

        norm = load(
            "layers/welmv4_op.py",
            {"mmq_style_norm_after_attn"},
            Optional=Optional,
            torch=SimpleNamespace(
                Tensor=Tensor,
                bfloat16="bf16",
                float32="fp32",
                bool="bool",
                empty_like=lambda x, dtype=None: Tensor(x.shape, dtype or x.dtype),
            ),
            triton=SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
            _get_num_sms=lambda multiplier: 56,
            mmq_style_norm_after_attn_kernel=Launcher(plain),
            mmq_style_norm_after_attn_masked_kernel=Launcher(masked),
        )["mmq_style_norm_after_attn"]
        weight = Tensor((2048,), "bf16")
        for rows in (1, 4, 56, 64):
            hidden, residual = (
                Tensor((rows, 2048), "bf16"),
                Tensor((rows, 2048), "fp32"),
            )
            invalid = Tensor((rows,), "bool")
            norm(hidden, residual, weight, weight, 1e-6, return_fp32_out=False)
            out, residual_out, fp32_out = norm(
                hidden,
                residual,
                weight,
                weight,
                1e-6,
                return_fp32_out=False,
                invalid_rows=invalid,
            )
            self.assertEqual(masked["grid"], plain["grid"])
            self.assertEqual(masked["grid"], (min(rows, 56),))
            self.assertIs(masked["args"][6], invalid)
            self.assertEqual(
                (out.dtype, residual_out.dtype, fp32_out), ("bf16", "fp32", None)
            )
        for invalid in (
            Tensor((rows - 1,), "bool"),
            Tensor((rows,), "i32"),
            Tensor((rows,), "bool", contiguous=False),
        ):
            with self.assertRaisesRegex(ValueError, "requires fixed NPU BF16/FP32"):
                norm(
                    hidden,
                    residual,
                    weight,
                    weight,
                    1e-6,
                    invalid_rows=invalid,
                    return_fp32_out=False,
                )
