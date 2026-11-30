"""Exercise the actual WeLM MK shared-expert capture audit without an NPU."""

from contextlib import contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import test_welm_mk_direct_replay_host as replay_test
from test_welm_dp8_topk_capacity_host import forward_flags
from test_welm_mk_dp8_decode_host import stock_backend


class TestSharedExpertAudit(unittest.TestCase):
    def setUp(self):
        self.ns = stock_backend({}).__init__.__globals__
        self.graph, self.ranges = self._sequence()

    def _sequence(self, count=48, bucket=2):
        steps, tasks, streams = [], [], []
        ranges = {}

        def task(op, *, stream=0, stock=True):
            index = len(tasks)
            name = f"static_kernel_{op}_test" if stock else op
            result = dict(index=index, name=name, blocks=1, native=(None,))
            tasks.append(result)
            streams.append(stream)
            return result

        def sync(*events):
            steps.extend(dict(stream_event=event) for event in events)

        for layer in range(count):
            begin = len(tasks)
            if layer:
                steps.append(task(self.ns["_POSTMOE_INPUT_RMS_NORM"], stock=False))
                steps.append(task(self.ns["_BLOCK1_MASKED_NORM"], stock=False))
            router = [task(op) for op in self.ns["_DUAL_ROUTER_VARIANTS"][bool(layer)]]
            steps.append(
                SimpleNamespace(
                    task_indices=[step["index"] for step in router],
                    kernel_names=[step["name"] for step in router],
                )
            )
            sync((0, "record", layer * 2), (1, "wait", layer * 2))
            steps.extend(task(op, stream=1) for op in self.ns["_SHARED_EXPERT"])
            steps.extend(
                (
                    task("MoeLowLatencyDispatchV2"),
                    task("GroupedMatmul"),
                    task("_swiglu_quant_kernel", stock=False),
                    task("GroupedMatmul"),
                    task("MoeLowLatencyCombineV2"),
                )
            )
            sync((1, "record", layer * 2 + 1), (0, "wait", layer * 2 + 1))
            if layer == count - 1:
                steps.append(
                    task(self.ns["_POSTMOE_FINAL_MERGES"][bucket > 1], stock=False)
                )
            ranges[layer] = (begin, len(tasks))
        # Unrelated replay steps are not part of the expert audit chain.
        steps.extend(task("Unrelated") for _ in range(1025 - len(steps)))
        return (
            SimpleNamespace(
                steps=steps,
                tasks=tasks,
                streams=streams,
                audit_dual_stream=Mock(return_value={"stream_ids": streams}),
                host_boundary_count=0,
                scope_count=57,
                retained_memory={"trace_created_bytes": 2048},
            ),
            ranges,
        )

    def _select(self):
        signatures = tuple(
            {"name": task["name"], "stream_id": stream}
            for task, stream in zip(self.graph.tasks, self.graph.streams, strict=True)
        )
        return self.ns["_select_block1_groups"](
            signatures,
            self.ranges,
            len(self.ranges),
            masked_norm_layers=set(self.ranges) - {0},
            shared_expert_dual=True,
        )

    def _audit(self, groups=None, bucket=2):
        return self.ns["_audit_shared_expert_dual"](
            self.graph, self._select() if groups is None else groups, len(self.ranges), bucket
        )

    def test_full_graph_requires_one_router_pk_and_three_aux_sdk_globals_per_layer(self):
        for bucket in (1, 2, 4, 8, 16, 32):
            self.graph, self.ranges = self._sequence(bucket=bucket)
            with self.subTest(bucket=bucket):
                audit = self._audit(bucket=bucket)
                self.assertEqual(audit["router_widths"], [5, *([3] * 47)])
                self.assertEqual(audit["forks"], 48)
                self.assertEqual(audit["joins"], 48)
                self.assertEqual(audit["aux_sdk_kernels"], 144)
                self.assertEqual(audit["attention_aux_launches"], 0)
                self.assertEqual(audit["overlap_bytes"], 0)
                self.assertEqual((audit["steps"], audit["scopes"]), (1025, 57))
                self.assertEqual(audit["postmoe_norm_fused_kernels"], 47)
                self.assertEqual(audit["postmoe_final_merge_kernels"], 1)

    def test_rejects_aux_fusion_and_third_party_work(self):
        groups = self._select()
        aux = groups[0][1]
        step = self.graph.steps[3]
        self.assertEqual(step["index"], aux)
        self.graph.steps[3] = SimpleNamespace(task_indices=(aux,), kernel_names=(step["name"],))
        with self.assertRaisesRegex(RuntimeError, "three SDK globals"):
            self._audit(groups)
        self.graph.steps[3] = step
        # Attention or post-MoE on aux is never inferred to be shared work.
        self.graph.streams[self.ranges[0][1] + 1] = 1
        with self.assertRaisesRegex(RuntimeError, "auxiliary work outside shared expert"):
            self._audit(groups)

    def test_rejects_wrong_stream_order_or_missing_join_host_work_or_workspace_collision(self):
        first_group = self._select()
        self.graph.streams[0] = 1
        with self.assertRaisesRegex(RuntimeError, "streams changed"):
            self._select()
        self.graph.streams[0] = 0
        self.graph.steps.pop(12)  # layer zero's join wait
        with self.assertRaisesRegex(RuntimeError, "fork/join per layer"):
            self._audit(first_group)
        self.graph, self.ranges = self._sequence()
        self.graph.host_boundary_count = 1
        with self.assertRaisesRegex(RuntimeError, "zero Torch boundaries"):
            self._audit()
        self.graph.host_boundary_count = 0
        self.graph.audit_dual_stream.side_effect = RuntimeError("dual address collision")
        with self.assertRaisesRegex(RuntimeError, "address collision"):
            self._audit()

    def test_rejects_wrong_join_consumer_or_extra_postmoe_launch(self):
        groups = self._select()
        first_norm = self.ranges[1][0]
        self.graph.streams[first_norm] = 1
        with self.assertRaisesRegex(RuntimeError, "join is not immediately before"):
            self._audit(groups)
        self.graph.streams[first_norm] = 0
        self.graph.steps[13], self.graph.steps[14] = (
            self.graph.steps[14], self.graph.steps[13]
        )
        with self.assertRaisesRegex(RuntimeError, "join is not immediately before"):
            self._audit(groups)
        self.graph.steps[13], self.graph.steps[14] = (
            self.graph.steps[14], self.graph.steps[13]
        )
        self.graph.steps[-1]["name"] = self.ns["_POSTMOE_INPUT_RMS_NORM"]
        with self.assertRaisesRegex(RuntimeError, "unexpected PostMoE launch"):
            self._audit(groups)
        self.graph.steps.pop()
        with self.assertRaisesRegex(RuntimeError, "layout changed"):
            self._audit(groups)


class TestSharedExpertReplayStream(unittest.TestCase):
    def test_aux_allocation_and_flags_are_scoped_to_optimized_capture(self):
        backend = replay_test.replay_backend()
        backend._direct_replay = True
        backend._decode_opt = True
        backend._shared_expert_aux_stream = None
        backend._device_id = 0
        backend._device_module = SimpleNamespace(Stream=Mock(return_value=object()))
        main = object()
        for _ in range(2):
            with backend.capture_session(main):
                self.assertIs(backend._capture_stream, main)
            self.assertIsNone(backend._capture_stream)
        backend._device_module.Stream.assert_called_once_with(device=0)

        scope = stock_backend({})._decode_capture_scope
        flags, get_forward = forward_flags()
        scope.__wrapped__.__globals__["get_forward"] = get_forward
        scoped = SimpleNamespace(_stock_dp8_decode=True, _decode_opt=True)
        aux = backend._shared_expert_aux_stream
        with scope(scoped, 2):
            self.assertIsNone(flags.welm_mk_dp8_aux_stream)  # Bootstrap.
        with self.assertRaisesRegex(ValueError, "bad capture"):
            with scope(scoped, 2, aux_stream=aux):
                self.assertIs(flags.welm_mk_dp8_aux_stream, aux)
                raise ValueError("bad capture")
        self.assertIsNone(flags.welm_mk_dp8_aux_stream)
        scoped._decode_opt = False
        with scope(scoped, 2, aux_stream=aux):
            self.assertIsNone(flags.welm_mk_dp8_aux_stream)

    def test_no_bridge_keeps_metadata_on_caller_and_rejects_new_caller(self):
        fixture = replay_test.TestDirectReplay(
            "test_repeated_direct_replay_updates_metadata_then_submits"
        )
        fixture.setUp()
        backend, graph, trace = fixture.backend, fixture.graph, fixture.trace
        caller = SimpleNamespace(wait_stream=Mock(side_effect=AssertionError("bridge")))
        backend._decode_opt = True
        backend._shared_expert_caller_stream = None
        current_stream = Mock(return_value=caller)
        switch = Mock(side_effect=AssertionError("capture stream switch"))
        backend._device_module = SimpleNamespace(current_stream=current_stream, stream=switch)
        self.assertIs(backend.replay(fixture.key, fixture.batch), fixture.output)
        self.assertEqual(trace, ["pages", "schedule-128", "mk-direct"])
        caller.wait_stream.assert_not_called()
        switch.assert_not_called()
        current_stream.return_value = object()
        with self.assertRaisesRegex(RuntimeError, "caller stream changed"):
            backend.replay(fixture.key, fixture.batch)
        graph.replay_direct.assert_called_once()

    def test_failed_first_submission_does_not_log_bridge_free_replay(self):
        fixture = replay_test.TestDirectReplay(
            "test_repeated_direct_replay_updates_metadata_then_submits"
        )
        fixture.setUp()
        backend, graph = fixture.backend, fixture.graph
        backend._decode_opt = True
        backend._shared_expert_caller_stream = None
        backend._device_module = SimpleNamespace(current_stream=Mock(return_value=object()))
        graph.replay_direct.side_effect = RuntimeError("binding failed")
        with self.assertRaisesRegex(RuntimeError, "binding failed"):
            backend.replay(fixture.key, fixture.batch)
        self.assertIsNone(backend._shared_expert_caller_stream)
        self.assertEqual(backend._replays[fixture.key], 0)
