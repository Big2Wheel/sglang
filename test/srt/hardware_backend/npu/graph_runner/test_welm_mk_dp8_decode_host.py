"""Exercise the DP8 stock-capture contract without importing Torch or CANN."""

import ast
import bisect
import json
import logging
import os
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from typing import Optional, Sequence
from unittest.mock import patch

SRT = Path(__file__).resolve().parents[5] / "python/sglang/srt"
BACKEND = SRT / "hardware_backend/npu/graph_runner/welm_mk_decode_backend.py"
ROUTER = run_path(str(SRT / "layers/welm_router_fusion.py"))
POSTMOE = run_path(str(SRT / "layers/welmv4_mk_triton.py"))


class NativeBackendStub:
    def __init__(self, runner):
        self._enable_torch_compile = False
        self._device_module = SimpleNamespace(get_device_name=lambda _: runner.device_name)
        self._device_id = 0


def stock_backend(flags):
    tree = ast.parse(BACKEND.read_bytes())
    tree.body = [
        node
        for node in tree.body
        if not isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    namespace = dict(
        NPUCudaGraphBackend=NativeBackendStub,
        contextmanager=contextmanager,
        get_forward=lambda: SimpleNamespace(scoped=lambda **_opts: nullcontext()),
        nullcontext=nullcontext,
        envs=SimpleNamespace(
            **{
                name: SimpleNamespace(get=lambda v=value: v)
                for name, value in flags.items()
            }
        ),
        json=json,
        logging=logging,
        os=os,
        postmoe_capture_scope=POSTMOE["postmoe_capture_scope"],
        router_capture_scope=ROUTER["router_capture_scope"],
        tempfile=tempfile,
        target_native_capture=lambda: lambda f: f,
        torch=SimpleNamespace(no_grad=lambda: lambda f: f, bfloat16="bfloat16"),
    )
    exec(compile(tree, str(BACKEND), "exec"), namespace)
    return namespace["WelmMKDecodeBackend"]


def load_method(name, cls_name, filename, **namespace):
    path = SRT / "model_executor/runner" / filename
    tree = ast.parse(path.read_bytes())
    cls = next(node for node in tree.body if getattr(node, "name", "") == cls_name)
    method = next(node for node in cls.body if getattr(node, "name", "") == name)
    method.decorator_list = []
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


class TestWelmDP8StockDecode(unittest.TestCase):
    def setUp(self):
        self.flags = dict.fromkeys(
            (
                "SGLANG_WELMV4_MK_EP_ALLGATHER",
                "SGLANG_WELMV4_MK_DECODE_TOPK_MODE3",
                "SGLANG_WELMV4_MK_DECODE_FLASH_KV_BOUND",
                "SGLANG_WELMV4_MK_DECODE_FLASH_FULL_UNMASKED",
                "SGLANG_WELMV4_MK_DECODE_PRE_MOE_MASK_NORM",
                "SGLANG_WELMV4_MK_DECODE_KV_PROLOGUE",
                "SGLANG_DEEPEP_NORMAL_USE_ALLTOALL",
                "SGLANG_SCHEDULER_SKIP_ALL_GATHER",
                "SGLANG_NPU_USE_MULTI_STREAM",
            ),
            False,
        )
        self.flags.update(
            SGLANG_WELMV4_MK_DECODE_FAST_PATH=True,
            SGLANG_WELMV4_DECODE_RS_AG=True,
            SGLANG_DEEPEP_NORMAL_USE_ALLGATHER=True,
            SGLANG_ZBAL_LOCAL_MEM_SIZE=0,
        )
        self.args = SimpleNamespace(
            tp_size=8,
            dp_size=8,
            nnodes=1,
            moe_dense_tp_size=1,
            enable_dp_attention=True,
            enable_dp_lm_head=True,
            moe_a2a_backend="deepep",
            deepep_mode="auto",
            enable_memory_saver=False,
            enable_two_batch_overlap=False,
            enable_single_batch_overlap=False,
            enable_lora=False,
            enable_eplb=False,
            ep_num_redundant_experts=0,
            quantization=None,
        )
        self.ps = SimpleNamespace(
            tp_size=8,
            pp_size=1,
            attn_dp_size=8,
            attn_tp_size=1,
            attn_cp_size=1,
            dcp_size=1,
            moe_ep_size=8,
        )
        self.runner = SimpleNamespace(
            enable_pdmux=False,
            disable_padding=False,
            capture_bs=[1, 2, 4, 8],
            attn_backend=SimpleNamespace(_is_swa_layer=lambda attn: attn.swa),
            device_name="Ascend950DT_9572",
            model_runner=SimpleNamespace(
                server_args=self.args,
                ps=self.ps,
                max_running_requests=8,
                welm_decode_ll_dispatch_capacity=8,
                page_size=128,
                is_draft_worker=False,
                dtype="bfloat16",
                spec_algorithm=SimpleNamespace(is_none=lambda: True),
                model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(
                        architectures=["WeLMV4MoeForCausalLM"], num_hidden_layers=2
                    )
                ),
                model=SimpleNamespace(
                    model=SimpleNamespace(
                        layers=[
                            SimpleNamespace(
                                self_attn=SimpleNamespace(
                                    attn=SimpleNamespace(layer_id=64 + i, swa=bool(i)),
                                    use_o_norm=False,
                                )
                            )
                            for i in range(2)
                        ]
                    )
                ),
            ),
        )

    def create(self, *, direct_replay=True, opt=None):
        env = {"WELM_NPU_USE_FLASH_ATTN": "1"}
        if opt is not None:
            env["WELM_MK_DECODE_OPT"] = opt
        with patch.dict(os.environ, env, clear=True):
            backend = stock_backend(self.flags)(self.runner, direct_replay=direct_replay)
        self.addCleanup(backend._directory.cleanup)
        return backend

    def test_every_dp8_bucket_including_b1_uses_stock(self):
        for mode in ("auto", "low_latency"):
            self.args.deepep_mode = mode
            for opt in (None, "0", "1"):
                backend = self.create(opt=opt)
                self.assertEqual(backend._decode_opt, opt != "0")
                for bucket in self.runner.capture_bs:
                    with self.subTest(mode=mode, bucket=bucket, opt=opt):
                        expected = dict(
                            welm_stock_decode_replay=True, welm_decode_batch_size=bucket
                        )
                        if opt != "0":
                            expected["welm_fuse_router"] = True
                        self.assertEqual(
                            backend._decode_capture_options(bucket), expected
                        )

    def test_opt_switch_rejects_non_binary_value_on_dp8(self):
        with self.assertRaisesRegex(ValueError, "must be 0 or 1"):
            self.create(opt="scope")

    def test_optimized_decode_refuses_other_dtypes_hardware_or_multi_stream(self):
        for obj, key, invalid in (
            (self.flags, "SGLANG_NPU_USE_MULTI_STREAM", True),
            (self.args, "quantization", "fp8"),
            (self.runner, "device_name", "Ascend910B"),
            (self.runner.model_runner, "dtype", "float16"),
        ):
            with self.subTest(key=key):
                if isinstance(obj, dict):
                    ctx = patch.dict(obj, {key: invalid})
                else:
                    ctx = patch.object(obj, key, invalid)
                with ctx, self.assertRaisesRegex(ValueError, "requires Ascend 950"):
                    self.create()

    def test_block1_selects_only_the_exact_pre_dispatch_intervals(self):
        ns = stock_backend(self.flags).__init__.__globals__
        long, short = ns["_BLOCK1_VARIANTS"]

        def op(name):
            return {"name": f"static_kernel_{name}_a__kernel0"}

        dispatch = op("MoeLowLatencyDispatchV2")

        def layer(block, prologue):
            return [prologue, *map(op, block), dispatch, op("GroupedMatmul")]

        masked = {"name": ns["_BLOCK1_MASKED_NORM"]}
        captured = [None, *layer(long, op("MatMulV3")), *layer(short, masked), None]
        ranges = {0: [1, 12], 1: [12, 21]}
        select = ns["_select_block1_groups"]
        self.assertEqual(
            select(captured, ranges, 2, masked_norm_layers={1}), ((2, 10), (13, 19))
        )
        with self.assertRaisesRegex(RuntimeError, "complete decoder capture"):
            select(captured, {0: ranges[0]}, 2)
        with self.assertRaisesRegex(RuntimeError, "one stock Dispatch"):
            select([None, dispatch, *captured[2:]], ranges, 2)
        with self.assertRaisesRegex(RuntimeError, "launch order changed"):
            select(
                [*captured[:9], op("Cast"), *captured[10:]],
                ranges,
                2,
                masked_norm_layers={1},
            )
        with self.assertRaisesRegex(RuntimeError, "masked O-Norm boundary changed"):
            select(
                [*captured[:12], None, *captured[13:]],
                ranges,
                2,
                masked_norm_layers={1},
            )

    def test_block1_requires_one_exact_pk_and_a_standalone_dispatch(self):
        ns = stock_backend(self.flags).__init__.__globals__
        audit = ns["_audit_block1_groups"]
        for operators in ns["_BLOCK1_VARIANTS"]:
            names = tuple(f"static_kernel_{name}_a__kernel0" for name in operators)
            end = len(names) + 2
            join = SimpleNamespace(
                task_indices=tuple(range(2, end)), kernel_names=names
            )
            dispatch = dict(
                index=end,
                name="static_kernel_MoeLowLatencyDispatchV2_a",
                native=object(),
                blocks=28,
            )

            def graph(steps):
                return SimpleNamespace(steps=steps, tasks={end: dispatch})

            audit(graph([join, dispatch]), ((2, end),))
            with self.assertRaisesRegex(RuntimeError, "expected 1 exact PKs, found 0"):
                audit(graph([dispatch]), ((2, end),))
            with self.assertRaisesRegex(RuntimeError, "changed the original Dispatch"):
                audit(
                    graph([join, dict(dispatch, host_call=object())]),
                    ((2, end),),
                )
            with self.assertRaisesRegex(RuntimeError, "changed the original Dispatch"):
                audit(graph([join, dict(dispatch, blocks=32)]), ((2, end),))

    def test_opt_scope_matches_all_buckets_and_explicitly_disables_b1_postmoe(self):
        get_router = ROUTER["router_capture_bucket"]
        get_postmoe = POSTMOE["postmoe_capture_bucket"]
        self.runner.model_runner.welm_decode_ll_dispatch_capacity = 64
        self.runner.capture_bs = [1, 2, 3, 16, 32, 64]
        for opt, direct, expected in (
            (None, True, None),
            ("0", True, (None, 0)),
            ("1", False, (None, None)),
        ):
            backend = self.create(opt=opt, direct_replay=direct)
            for bucket in self.runner.capture_bs:
                with backend._decode_capture_scope(bucket):
                    self.assertEqual(
                        (get_router(), get_postmoe()),
                        (bucket, bucket) if expected is None else expected,
                    )
                self.assertEqual((get_router(), get_postmoe()), (None, None))

    def test_kv_write_audit_requires_unique_bank_slots_and_stock_boundaries(self):
        backend = self.create()
        layers = backend._dp8_kv_write_layers()
        self.assertEqual(layers, {0: (64, "Full"), 1: (65, "SWA")})
        ns = backend.__init__.__globals__
        audit = ns["_audit_dp8_kv_write"]
        ranges, bindings, images, steps = {}, {}, [], []
        for ordinal, (physical, bank) in layers.items():
            index = len(steps)
            slot, key, value, packed_q = (
                0xB00 + ordinal * 0x40 + 8 * i for i in range(4)
            )
            bindings[physical] = dict(
                bank=bank,
                pool_layer=ordinal,
                slot=slot,
                key=key,
                value=value,
                packed_q=packed_q,
                bytes_per_slot=2048,
            )
            payload = b"".join(
                x.to_bytes(8, "little") for x in (slot, key, value, packed_q)
            )
            images.extend([SimpleNamespace(data=payload), None, None, None])
            steps.append(
                dict(
                    index=index,
                    name=ns["_DP8_KV_WRITE_KERNEL"],
                    native=(None,),
                    reason="exact recorded Triton global, workspace-free",
                )
            )
            for n in ("FlashAttn", "MoeLowLatencyDispatchV2", "MoeLowLatencyCombineV2"):
                steps.append(
                    dict(index=len(steps), name=f"static_kernel_{n}_a", native=object())
                )
            ranges[ordinal] = [index, len(steps)]
        graph = SimpleNamespace(steps=steps, images=images)
        self.assertEqual(
            [row["bank"] for row in audit(graph, ranges, layers, bindings)], ["Full", "SWA"]
        )
        with patch.dict(bindings[65], packed_q=0xBFF), self.assertRaisesRegex(
            RuntimeError, "Unexpected .* KV packet bindings"
        ):
            audit(graph, ranges, layers, bindings)
        with patch.dict(steps[1], host_call=object()), self.assertRaisesRegex(
            RuntimeError, "changed FlashAttn"
        ):
            audit(graph, ranges, layers, bindings)
        images[4].data += bindings[64]["slot"].to_bytes(8, "little")
        with patch.dict(bindings[65], slot=bindings[64]["slot"]), self.assertRaisesRegex(
            RuntimeError, "aliases Full/SWA"
        ):
            audit(graph, ranges, layers, bindings)

    def test_postmoe_capture_bucket_does_not_change_router_scope(self):
        get_bucket = POSTMOE["postmoe_capture_bucket"]
        capture_scope = POSTMOE["postmoe_capture_scope"]
        get_router_bucket = ROUTER["router_capture_bucket"]
        self.assertIsNone(get_bucket())
        with ROUTER["router_capture_scope"](2):
            with self.assertRaisesRegex(RuntimeError, "capture failed"):
                with capture_scope(8):
                    self.assertEqual(get_bucket(), 8)
                    self.assertEqual(get_router_bucket(), 2)
                    raise RuntimeError("capture failed")
            self.assertIsNone(get_bucket())
            self.assertEqual(get_router_bucket(), 2)

    def test_router_bucket_is_restored_after_capture_failure(self):
        get_bucket = ROUTER["router_capture_bucket"]
        capture_scope = ROUTER["router_capture_scope"]
        self.assertIsNone(get_bucket())
        with capture_scope(1):
            self.assertEqual(get_bucket(), 1)
        self.assertIsNone(get_bucket())
        with capture_scope(2):
            self.assertEqual(get_bucket(), 2)
            with self.assertRaisesRegex(RuntimeError, "capture failed"):
                with capture_scope(8):
                    self.assertEqual(get_bucket(), 8)
                    raise RuntimeError("capture failed")
            self.assertEqual(get_bucket(), 2)
        self.assertIsNone(get_bucket())

    def test_dp4_and_legacy_acl_capture_do_not_opt_into_stock(self):
        self.args.dp_size = self.args.tp_size = 4
        backend = self.create(opt="1")
        self.assertFalse(backend._decode_opt)
        backend._mask_norm_layers = (1, 2)
        self.assertEqual(
            backend._decode_capture_options(1), {"welm_mask_norm_layers": (1, 2)}
        )
        self.assertEqual(
            backend._decode_capture_options(4), {"welm_decode_batch_size": 4}
        )
        self.args.dp_size = self.args.tp_size = 8
        native = self.create(direct_replay=False, opt="1")
        self.assertFalse(native._decode_opt)
        self.assertEqual(native._decode_capture_options(1), {})

    def test_rejects_mismatched_topology_and_transport(self):
        for owner, field, value, message in (
            (self.args, "enable_dp_attention", False, "TP8/DP8/EP8"),
            (self.args, "enable_dp_lm_head", False, "TP8/DP8/EP8"),
            (self.args, "moe_dense_tp_size", 2, "TP8/DP8/EP8"),
            (self.args, "nnodes", 2, "TP8/DP8/EP8"),
            (self.ps, "attn_cp_size", 2, "TP8/DP8/EP8"),
            (self.ps, "moe_ep_size", 4, "TP8/DP8/EP8"),
            (self.args, "deepep_mode", "normal", "stock DeepEP LL"),
            (self.args, "moe_a2a_backend", "ascend_fuseep", "stock DeepEP LL"),
            (self.args, "enable_eplb", True, "stock DeepEP LL"),
            (self.runner, "disable_padding", True, "common bucket"),
        ):
            with self.subTest(field=field):
                previous = getattr(owner, field)
                try:
                    setattr(owner, field, value)
                    with self.assertRaisesRegex(ValueError, message):
                        self.create()
                finally:
                    setattr(owner, field, previous)

    def test_rejects_experimental_flags_and_missing_scheduler_gather(self):
        for flag in tuple(self.flags):
            if not flag.startswith("SGLANG_WELMV4_MK_") or self.flags[flag]:
                continue
            with self.subTest(flag=flag):
                self.flags[flag] = True
                with self.assertRaisesRegex(ValueError, flag):
                    self.create()
                self.flags[flag] = False
        self.flags["SGLANG_SCHEDULER_SKIP_ALL_GATHER"] = True
        with self.assertRaisesRegex(ValueError, "scheduler DP AllGather"):
            self.create()
        self.flags["SGLANG_SCHEDULER_SKIP_ALL_GATHER"] = False
        self.flags["SGLANG_DEEPEP_NORMAL_USE_ALLGATHER"] = False
        with self.assertRaisesRegex(ValueError, "NORMAL AllGather group"):
            self.create()
        self.flags["SGLANG_DEEPEP_NORMAL_USE_ALLGATHER"] = True
        self.flags["SGLANG_ZBAL_LOCAL_MEM_SIZE"] = 1
        with self.assertRaisesRegex(ValueError, "stock DeepEP LL"):
            self.create()

    def test_bucket_and_deepep_capacity_must_cover_local_requests(self):
        self.runner.capture_bs = [1, 2, 4, 16]
        with self.assertRaisesRegex(ValueError, "got 8, 16, 8"):
            self.create()
        self.runner.capture_bs = [1, 2, 4]
        with self.assertRaisesRegex(ValueError, "got 8, 4, 8"):
            self.create()
        self.runner.model_runner.max_running_requests = 4
        self.runner.model_runner.welm_decode_ll_dispatch_capacity = 2
        with self.assertRaisesRegex(ValueError, "got 4, 4, 2"):
            self.create()
        self.runner.model_runner.welm_decode_ll_dispatch_capacity = None
        with self.assertRaisesRegex(ValueError, "got 4, 4, None"):
            self.create()
        self.runner.model_runner.welm_decode_ll_dispatch_capacity = 4
        self.create()

    def test_capture_buckets_are_limited_by_capacity_and_page_not_a_fixed_list(self):
        self.runner.model_runner.welm_decode_ll_dispatch_capacity = 128
        for buckets in ([], [False, 8], [0, 8], ["8"]):
            with self.subTest(buckets=buckets), self.assertRaisesRegex(
                ValueError, "positive integers"
            ):
                self.runner.capture_bs = buckets
                self.create()
        for page, buckets in ((64, [1, 3, 16, 31, 63]), (128, [1, 5, 127])):
            with self.subTest(page=page):
                self.runner.model_runner.page_size = page
                self.runner.capture_bs = buckets
                self.create()
                self.runner.capture_bs = [1, page]
                with self.assertRaisesRegex(ValueError, r"max\(capture_bs\) < page_size"):
                    self.create(opt="0")
        self.runner.model_runner.max_running_requests = 1
        self.runner.capture_bs = [1]
        self.assertTrue(self.create()._decode_opt)

    def test_global_selection_keeps_idle_peers_on_active_ranks_bucket(self):
        target_request_bs = load_method(
            "_welm_target_request_bs",
            "DecodeCudaGraphRunner",
            "decode_cuda_graph_runner.py",
            ForwardBatch=SimpleNamespace,
            Optional=Optional,
            _welm_target_plan=lambda _: SimpleNamespace(outer_target_dp_size=8),
        )
        pad_to_bucket = load_method(
            "_pad_to_bucket",
            "BaseCudaGraphRunner",
            "base_cuda_graph_runner.py",
            Sequence=Sequence,
            bisect=bisect,
        )
        for counts, expected in (
            ([0, 0, 0, 0, 0, 0, 0, 1], 1),
            ([2, 2, 2, 2, 2, 2, 2, 2], 2),
            ([3, 0, 0, 0, 1, 0, 0, 0], 4),
            ([0, 0, 0, 0, 5, 1, 0, 0], 8),
            ([0, 8, 0, 1, 0, 0, 0, 0], 8),
        ):
            with self.subTest(counts=counts):
                for local_bs in counts:
                    fb = SimpleNamespace(
                        batch_size=local_bs, global_num_requests_cpu=counts
                    )
                    req_bs = target_request_bs(self.runner, fb)
                    self.assertEqual(req_bs, max(counts))
                    self.assertEqual(
                        pad_to_bucket(req_bs, self.runner.capture_bs), expected
                    )
        with self.assertRaisesRegex(
            RuntimeError, "synchronized global_num_requests_cpu"
        ):
            target_request_bs(
                self.runner, SimpleNamespace(global_num_requests_cpu=[1, 0, 0, 0])
            )


if __name__ == "__main__":
    unittest.main()
