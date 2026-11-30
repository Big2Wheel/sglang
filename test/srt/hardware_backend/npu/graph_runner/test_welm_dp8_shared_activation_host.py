"""Validate the stock BF16 SwiGLU launcher annotation without NPU imports."""

import ast
from contextlib import contextmanager, nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


class SharedActivationTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[5]
        source = root / "python/sglang/srt/hardware_backend/npu/moe/activation.py"
        cls = next(
            node
            for node in ast.parse(source.read_text()).body
            if getattr(node, "name", None) == "NPUSwigluDeepEPKernel"
        )
        method = next(node for node in cls.body if node.name == "_apply_activation")
        self.scope = SimpleNamespace(welm_mk_dp8_aux_stream=None)
        namespace = dict(torch=SimpleNamespace(Tensor=object), get_forward=lambda: self.scope)
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
        self.apply = namespace["_apply_activation"]
        self.activation = SimpleNamespace(need_quant=False, _kernel=Mock(return_value=("out", "scale")))
        self.reads = []
        self.writes = []

    @contextmanager
    def annotate(self, reads):
        self.reads.append(reads)
        yield self.writes.append

    def test_capture_declares_only_written_output(self):
        self.scope.welm_mk_dp8_aux_stream = object()
        with patch.dict(sys.modules, {"megakernel._capture_access": SimpleNamespace(
            record_launch_outputs=self.annotate,
        )}):
            self.assertEqual(self.apply(self.activation, "x", "group", 1), ("out", None))
            self.activation._kernel.assert_called_once_with("x", "group", 1, need_quant=False)
            self.assertEqual(self.reads, [("x", "group")])
            self.assertEqual(self.writes, [("out",)])

    def test_non_capture_preserves_quant_path_and_capture_rejects_it(self):
        self.activation.need_quant = True
        with patch.dict(sys.modules, {"megakernel._capture_access": SimpleNamespace(
            record_launch_outputs=self.annotate,
        )}):
            self.assertEqual(self.apply(self.activation, "x", "group", 0), ("out", "scale"))
            self.activation._kernel.assert_called_once_with("x", "group", 0, need_quant=True)
            self.activation._kernel.reset_mock()
            self.scope.welm_mk_dp8_aux_stream = object()
            with self.assertRaisesRegex(RuntimeError, "requires BF16"):
                self.apply(self.activation, "x", "group", 0)
            self.activation._kernel.assert_not_called()
            self.assertEqual(self.reads, [])


class SharedCombineTests(unittest.TestCase):
    def test_declares_exact_compiled_runtime_arguments_and_rejects_another_abi(self):
        root = Path(__file__).resolve().parents[5]
        source = root / "python/sglang/srt/layers/moe/token_dispatcher/deepep.py"
        target = next(
            node for node in ast.parse(source.read_text()).body
            if getattr(node, "name", None) == "_record_welm_ll_combine"
        )
        dtype = SimpleNamespace(bfloat16=object(), int32=object(), float32=object())
        scope = dict(
            nullcontext=nullcontext, torch=dtype,
            get_forward=lambda: SimpleNamespace(welm_mk_dp8_decode_bucket=4),
        )
        exec(compile(ast.Module(body=[target], type_ignores=[]), str(source), "exec"), scope)
        recorded = []

        @contextmanager
        def annotate(reads):
            recorded.append(reads)
            yield recorded.append

        class DefaultLowLatencyCommStrategy:
            __module__ = "deep_ep.strategies.low_latency_strategy"
            runtime = SimpleNamespace(low_latency_combine=Mock())

        strategy = DefaultLowLatencyCommStrategy()
        buffer = SimpleNamespace(low_latency_strategy=strategy)
        x = SimpleNamespace(dtype=dtype.bfloat16, shape=(2560, 2048))
        ids = SimpleNamespace(dtype=dtype.int32, shape=(4, 10))
        weights = SimpleNamespace(dtype=dtype.float32, shape=(4, 10))
        handle = ("src", "layout", 8, 2048, 512, "counts", "scales-not-read")
        recorder = scope["_record_welm_ll_combine"]
        with patch.dict(sys.modules, {"megakernel._capture_access": SimpleNamespace(
            _ACTIVE=Mock(get=Mock(return_value=True)), record_launch_outputs=annotate,
        )}):
            with recorder(buffer, x, ids, weights, handle) as set_outputs:
                set_outputs(("result",))
            with self.assertRaisesRegex(RuntimeError, "stock DeepEP LL Combine ABI"):
                recorder(buffer, x, ids, weights, handle + ("unexpected",))
            ids.dtype = object()
            with self.assertRaisesRegex(RuntimeError, "stock DeepEP LL Combine ABI"):
                recorder(buffer, x, ids, weights, handle)
        self.assertEqual(recorded, [(x, ids, weights, "src", "layout", "counts"), ("result",)])

    def test_dispatch_declares_runtime_inputs_and_rejects_quantization(self):
        root = Path(__file__).resolve().parents[5]
        source = root / "python/sglang/srt/layers/moe/token_dispatcher/deepep.py"
        target = next(
            node for node in ast.parse(source.read_text()).body
            if getattr(node, "name", None) == "_record_welm_ll_dispatch"
        )
        admit = Mock(return_value=True)
        scope = dict(
            nullcontext=nullcontext, _can_retain_welm_ll_topk_int32=admit,
            get_forward=lambda: SimpleNamespace(welm_mk_dp8_decode_bucket=2),
        )
        exec(compile(ast.Module(body=[target], type_ignores=[]), str(source), "exec"), scope)
        strategy = SimpleNamespace(runtime=SimpleNamespace(low_latency_dispatch=Mock()))
        buffer = SimpleNamespace(low_latency_strategy=strategy)
        record = Mock(return_value=nullcontext())
        with patch.dict(sys.modules, {"megakernel._capture_access": SimpleNamespace(
            _ACTIVE=Mock(get=Mock(return_value=True)), record_launch_outputs=record,
        )}):
            scope["_record_welm_ll_dispatch"](buffer, "x", "ids", "weights", quantized=False)
            with self.assertRaisesRegex(RuntimeError, "stock DeepEP LL Dispatch ABI"):
                scope["_record_welm_ll_dispatch"](buffer, "x", "ids", "weights", quantized=True)
        record.assert_called_once_with(("x", "ids"))
        admit.assert_called_once_with("x", "ids", "weights", strategy, capture_bucket=2)


if __name__ == "__main__":
    unittest.main()
