"""CPU tests using the real dispatch and capture-scope code with small doubles."""

import ast
import os
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

ROOT = Path(
    os.environ.get("SGLANG_TEST_SOURCE_ROOT", Path(__file__).resolve().parents[5])
)
SRT = ROOT / "python/sglang/srt"
BACKEND = "hardware_backend/npu/graph_runner/welm_mk_decode_backend.py"
DISPATCHER = "layers/moe/token_dispatcher/deepep.py"


def load(relative, names, *, owner=None, **env):
    path = SRT / relative
    nodes = ast.parse(path.read_bytes()).body
    selected = [node for node in nodes if getattr(node, "name", None) in names]
    selected += [
        node
        for node in nodes
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id in names
            for target in node.targets
        )
    ]
    if owner:
        container, methods = owner
        cls = next(
            node
            for node in nodes
            if isinstance(node, ast.ClassDef) and node.name == container
        )
        selected.extend(
            node for node in cls.body if getattr(node, "name", None) in methods
        )
    tree = ast.Module(
        body=sorted(selected, key=lambda node: node.lineno), type_ignores=[]
    )
    exec(compile(tree, str(path), "exec"), env)  # noqa: S102 — local production definitions.
    return env


def forward_flags():
    ns = load(
        "runtime_context.py",
        {"ForwardFlags", "get_forward"},
        Any=Any,
        contextmanager=contextmanager,
    )
    flags = ns["ForwardFlags"]()
    ns["_CONTEXT"] = SimpleNamespace(forward=flags)
    return flags, ns["get_forward"]


class Tensor:
    def __init__(self, shape, dtype, device="npu"):
        self.shape = shape
        self.dtype = dtype
        self.device = SimpleNamespace(type=device)
        self.to_calls = []

    def to(self, dtype):
        self.to_calls.append(dtype)
        return Tensor(self.shape, dtype, self.device.type)


DefaultStrategy = type(
    "DefaultLowLatencyCommStrategy",
    (),
    {
        "__module__": "deep_ep.strategies.low_latency_strategy",
    },
)


class TopKHostTests(unittest.TestCase):
    def setUp(self):
        self.flags, get_forward = forward_flags()
        self.fast = Mock(return_value=True)
        self.target = Mock(return_value=True)
        self.buffer = SimpleNamespace(
            group_size=8, low_latency_strategy=DefaultStrategy()
        )
        self.run_dispatch = Mock(return_value=("packed", "recv_count", "event", "hook"))
        self.dispatcher = SimpleNamespace(
            _get_buffer=lambda: self.buffer,
            _dispatch_core=self.run_dispatch,
            num_experts=256,
            use_fp8=False,
            use_nvfp4=False,
            handle=None,
        )
        self.impl = load(
            DISPATCHER,
            {"_can_retain_welm_ll_topk_int32"},
            owner=(
                "_DeepEPDispatcherImplLowLatency",
                {"dispatch_a", "_resolve_num_max_dispatch_tokens_per_rank"},
            ),
            torch=SimpleNamespace(
                Tensor=Tensor, bfloat16="bf16", int32="i32", int64="i64", float32="f32"
            ),
            TopKOutput=object,
            envs=SimpleNamespace(
                SGLANG_WELMV4_MK_DECODE_FAST_PATH=SimpleNamespace(get=self.fast)
            ),
            _is_npu=True,
            _use_zbal=False,
            get_forward=get_forward,
            get_bool_env_var=self.target,
            active_welm_ep_allgather=lambda: None,
        )

    def dispatch(
        self,
        rows,
        *,
        bucket=None,
        hidden="bf16",
        ids="i32",
        weights="f32",
        device="npu",
    ):
        source = Tensor((rows, 8), ids, device)
        weight = Tensor((rows, 8), weights, device)
        with self.flags.scoped(welm_mk_dp8_decode_bucket=bucket):
            result = self.impl["dispatch_a"](
                self.dispatcher,
                Tensor((rows, 2048), hidden, device),
                SimpleNamespace(topk_weights=weight, topk_ids=source),
            )
        self.assertIs(result[1], self.run_dispatch.call_args.args[1])
        self.assertIs(result[2], weight)
        return source, result[1]

    def assert_retained(self, rows, **kwargs):
        source, forwarded = self.dispatch(rows, **kwargs)
        self.assertIs(source, forwarded)
        self.assertEqual(source.to_calls, [])

    def assert_fallback(self, rows, **kwargs):
        source, forwarded = self.dispatch(rows, **kwargs)
        self.assertEqual(source.to_calls, ["i64"])
        self.assertEqual(forwarded.dtype, "i64")

    def test_multiline_scoped_widths_and_legacy_single_row(self):
        self.assert_retained(1)  # Existing single-row DP4 path is independent.
        for rows in (2, 4, 8, 16, 32, 64):
            with self.subTest(rows=rows):
                self.assert_retained(rows, bucket=rows)
                self.assert_fallback(rows)  # No scope: eager/native remains original.
        for bucket in (1, 8, False, 4.0, "4"):
            with self.subTest(bucket=bucket):
                self.assert_fallback(4, bucket=bucket)

    def test_fallback_when_not_same_representation_or_strategy(self):
        for kwargs in (
            {"hidden": "fp16"},
            {"ids": "i64"},
            {"weights": "bf16"},
            {"device": "cuda"},
        ):
            with self.subTest(kwargs=kwargs):
                self.assert_fallback(4, bucket=4, **kwargs)
        for strategy in (
            None,
            type("DefaultLowLatencyCommStrategy", (), {})(),
            type("OtherStrategy", (), {"__module__": DefaultStrategy.__module__})(),
        ):
            with self.subTest(strategy=strategy):
                self.buffer.low_latency_strategy = strategy
                self.assert_fallback(4, bucket=4)

    def test_fallback_when_not_mk_target_and_scope_only_covers_width(self):
        self.target.return_value = False
        self.assert_fallback(4, bucket=4)
        self.target.return_value = True
        self.fast.return_value = False
        self.assert_fallback(4, bucket=4)
        self.fast.return_value = True
        self.assert_fallback(0, bucket=0)

    def test_existing_dispatch_capacity_guard_uses_only_active_override(self):
        resolve = self.impl["_resolve_num_max_dispatch_tokens_per_rank"]
        dispatcher = SimpleNamespace(
            num_max_dispatch_tokens_per_rank=64,
            num_max_dispatch_tokens_per_rank_capacity=64,
        )
        self.assertEqual(resolve(dispatcher, 4), 64)
        with self.flags.scoped(deepep_num_max_dispatch_tokens_override=8):
            self.assertEqual(resolve(dispatcher, 4), 8)
            with self.assertRaisesRegex(RuntimeError, "selected call capacity"):
                resolve(dispatcher, 9)
        self.assertEqual(resolve(dispatcher, 4), 64)
        for value, exception in (
            (True, TypeError),
            (0, ValueError),
            (65, RuntimeError),
        ):
            with (
                self.subTest(value=value),
                self.flags.scoped(deepep_num_max_dispatch_tokens_override=value),
                self.assertRaises(exception),
            ):
                resolve(dispatcher, 4)


class CaptureScopeHostTests(unittest.TestCase):
    def setUp(self):
        self.flags, get_forward = forward_flags()
        self.backend = load(
            BACKEND,
            {
                "_BLOCK1_OPERATORS",
                "_BLOCK1_VARIANTS",
                "_BLOCK1_MASKED_NORM",
                "_DISPATCH",
                "_sdk_operator",
                "_select_block1_groups",
                "_stock_sdk_step",
                "_audit_block1_groups",
            },
            owner=("WelmMKDecodeBackend", {"_decode_capture_scope"}),
            contextmanager=contextmanager,
            nullcontext=nullcontext,
            get_forward=get_forward,
            router_capture_scope=lambda *a, **kw: nullcontext(),
            postmoe_capture_scope=lambda *a, **kw: nullcontext(),
        )
        self.scope = self.backend["_decode_capture_scope"]
        self.resolve = load(
            DISPATCHER,
            set(),
            owner=(
                "_DeepEPDispatcherImplLowLatency",
                {"_resolve_num_max_dispatch_tokens_per_rank"},
            ),
            get_forward=get_forward,
        )["_resolve_num_max_dispatch_tokens_per_rank"]

    def values(self):
        return (
            self.flags.welm_mk_dp8_decode_bucket,
            self.flags.deepep_num_max_dispatch_tokens_override,
        )

    def test_capacity_tracks_bucket_without_exceeding_process_capacity(self):
        cases = (
            (4, 1, 4),
            (4, 4, 4),
            (8, 2, 8),
            (32, 1, 8),
            (64, 4, 8),
            (64, 8, 8),
            (64, 9, 9),
            (64, 16, 16),
            (64, 32, 32),
            (64, 64, 64),
        )
        backend = SimpleNamespace(_stock_dp8_decode=True, _decode_opt=True)
        for capacity, size, expected in cases:
            dispatcher = SimpleNamespace(
                num_max_dispatch_tokens_per_rank=capacity,
                num_max_dispatch_tokens_per_rank_capacity=capacity,
            )
            with self.subTest(capacity=capacity, bucket=size):
                self.assertEqual(self.values(), (None, None))
                with self.scope(backend, size):
                    self.assertEqual(self.values(), (size, None))
                    self.assertEqual(self.resolve(dispatcher, size), expected)
                self.assertEqual(self.values(), (None, None))
                self.assertEqual(self.resolve(dispatcher, size), capacity)

    def test_scopes_restore_previous_values_on_exception_and_non_target_is_noop(self):
        enabled = SimpleNamespace(_stock_dp8_decode=True, _decode_opt=True)
        dispatcher = SimpleNamespace(
            num_max_dispatch_tokens_per_rank=64,
            num_max_dispatch_tokens_per_rank_capacity=64,
        )
        with self.flags.scoped(
            welm_mk_dp8_decode_bucket=1, deepep_num_max_dispatch_tokens_override=16
        ):
            with (
                self.assertRaisesRegex(RuntimeError, "capture error"),
                self.scope(enabled, 4),
            ):
                self.assertEqual(self.values(), (4, 16))
                self.assertEqual(
                    self.resolve(dispatcher, 4), 16
                )  # Explicit mirror override wins.
                raise RuntimeError("capture error")
            self.assertEqual(self.values(), (1, 16))
        for stock, opt in ((True, False), (False, False), (False, True)):
            backend = SimpleNamespace(_stock_dp8_decode=stock, _decode_opt=opt)
            with self.scope(backend, 4):
                self.assertEqual(self.values(), (None, None))
                self.assertEqual(self.resolve(dispatcher, 4), 64)

    def test_capture_capacity_rejects_a_mismatched_row_count(self):
        backend = SimpleNamespace(_stock_dp8_decode=True, _decode_opt=True)
        dispatcher = SimpleNamespace(
            num_max_dispatch_tokens_per_rank=64,
            num_max_dispatch_tokens_per_rank_capacity=64,
        )
        with (
            self.scope(backend, 4),
            self.assertRaisesRegex(ValueError, "does not match"),
        ):
            self.resolve(dispatcher, 3)

    def test_capture_validates_cast_free_scope_and_keeps_stock_dispatch_boundary(self):
        cast_free = self.backend["_BLOCK1_OPERATORS"]

        def name(op):
            return f"static_kernel_{op}_fixture"

        before_dispatch = tuple(map(name, cast_free))
        signatures = tuple(
            {"name": op} for op in (*before_dispatch, name("MoeLowLatencyDispatchV2"))
        )
        groups = self.backend["_select_block1_groups"](signatures, {0: (0, 9)}, 1)
        self.assertEqual(groups, ((0, 8),))
        ordered = SimpleNamespace(
            task_indices=tuple(range(8)), kernel_names=before_dispatch
        )
        dispatch = {
            "name": name("MoeLowLatencyDispatchV2"),
            "index": 8,
            "native": object(),
            "blocks": 28,
        }
        audit = self.backend["_audit_block1_groups"]
        graph = SimpleNamespace(steps=[ordered, dispatch], tasks={8: dispatch})
        audit(graph, groups)
        with self.assertRaisesRegex(RuntimeError, "original Dispatch boundary"):
            graph.steps[1] = dict(dispatch, index=9)
            audit(graph, groups)


if __name__ == "__main__":
    unittest.main()
