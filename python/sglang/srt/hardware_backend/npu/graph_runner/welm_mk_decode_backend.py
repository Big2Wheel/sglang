"""Model-level WeLM Decode graph; reuse SGLang's fixed buffers and DP shape protocol."""

import json
import logging
import os
import shutil
import tempfile
from contextlib import contextmanager, nullcontext
from dataclasses import fields
from pathlib import Path

import torch
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
    NPUCudaGraphBackend,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.welm_router_fusion import router_capture_scope
from sglang.srt.layers.welmv4_mk_triton import (
    postmoe_capture_scope,
    target_native_capture,
)
from sglang.srt.runtime_context import get_forward
from sglang.srt.utils.nvtx_utils import profile_range

logger = logging.getLogger(__name__)

_DECODE_OPT = "WELM_MK_DECODE_OPT"
# Only the legacy non-DP8 policy still uses these fixed capture widths.
_LEGACY_MULTIROW_DECODE_BUCKETS = (2, 4, 8)
_BLOCK1_OPERATORS = (
    "MaskedFill",
    "MaskedFill",
    "MatMulV3",
    "SwiGlu",
    "MatMulV3",
    "MatMulV3",
    "MoeGatingTopK",
    "MaskedFill",
)
_BLOCK1_VARIANTS = (_BLOCK1_OPERATORS, _BLOCK1_OPERATORS[2:])
_SHARED_EXPERT = ("MatMulV3", "SwiGlu", "MatMulV3")
_DUAL_ROUTER_VARIANTS = (
    (*_BLOCK1_OPERATORS[:2], *_BLOCK1_OPERATORS[-3:]),
    _BLOCK1_OPERATORS[-3:],
)
_BLOCK1_MASKED_NORM = "mmq_style_norm_after_attn_masked_kernel"
_DISPATCH = "MoeLowLatencyDispatchV2"
_COMBINE = "MoeLowLatencyCombineV2"
_POSTMOE_INPUT_RMS_NORM = "_welm_postmoe_input_rms_norm_kernel_npu"
_POSTMOE_FINAL_MERGES = ("_welm_postmoe_add_mask", "_welm_postmoe_add_mask_rows")
_DUAL_POSTMOE_LAYOUT = (1025, 57)
_FLASH = "FlashAttn"
_DP8_KV_WRITE_KERNEL = "_welmv4_batched_decode_kv_prologue_kernel"
_DP8_KV_REPLACED_OPERATORS = (
    "mmq_style_k_rms_norm_",
    "_welmv4_inplace_rope_",
    "static_kernel_ScatterPaKvCache_",
)


def _sdk_operator(name):
    prefix = "static_kernel_"
    if not isinstance(name, str) or not name.startswith(prefix):
        return None
    return name[len(prefix) :].split("_", 1)[0]


def _select_block1_groups(
    signatures, layers, layer_count, *, masked_norm_layers=(), shared_expert_dual=False
):
    """Select only the local interval leading into stock DeepEP Dispatch."""
    if not layer_count or set(layers) != set(range(layer_count)):
        raise RuntimeError("WeLM MK block 1 requires a complete decoder capture")
    names = tuple(row.get("name") if row else None for row in signatures)
    families = tuple(map(_sdk_operator, names))
    masked_norm_layers = frozenset(masked_norm_layers)
    if not masked_norm_layers <= layers.keys():
        raise RuntimeError("WeLM MK block 1 has unknown O-Norm layers")
    groups = []
    cursor = 0
    for layer in range(layer_count):
        bounds = layers[layer]
        if len(bounds) != 2 or not cursor <= bounds[0] < bounds[1] <= len(families):
            raise RuntimeError(
                f"WeLM MK block 1 has invalid capture bounds for layer {layer}"
            )
        start, cursor = bounds
        dispatches = [
            index for index in range(start, cursor) if families[index] == _DISPATCH
        ]
        if len(dispatches) != 1:
            raise RuntimeError(
                f"WeLM MK block 1 requires one stock Dispatch in layer {layer}"
            )
        end = dispatches[0]
        masked = layer in masked_norm_layers
        if shared_expert_dual:
            end -= len(_SHARED_EXPERT)
            if end < start or families[end : end + len(_SHARED_EXPERT)] != _SHARED_EXPERT:
                raise RuntimeError(
                    f"WeLM MK shared-expert launch order changed in layer {layer}"
                )
            expected = _DUAL_ROUTER_VARIANTS[masked]
        else:
            expected = _BLOCK1_VARIANTS[masked]
        begin = end - len(expected)
        if begin < start or families[begin:end] != expected:
            raise RuntimeError(
                f"WeLM MK block 1 launch order changed in layer {layer}: "
                f"expected={expected}, actual={families[max(start, begin - 2):end]}"
            )
        if shared_expert_dual:
            actual_streams = tuple(
                row.get("stream_id") for row in signatures[begin : dispatches[0] + 1]
            )
            expected_streams = (0,) * len(expected) + (1,) * len(_SHARED_EXPERT) + (0,)
            if actual_streams != expected_streams:
                raise RuntimeError(
                    f"WeLM MK Router/Shared/Dispatch streams changed in layer {layer}"
                )
        norm_indices = tuple(
            i for i in range(start, cursor) if names[i] == _BLOCK1_MASKED_NORM
        )
        if norm_indices != ((begin - 1,) if masked else ()):
            raise RuntimeError(
                f"WeLM MK block 1 masked O-Norm boundary changed in layer {layer}"
            )
        groups.append((begin, end))
    return tuple(groups)


def _stock_sdk_step(step, index, operator):
    return (
        isinstance(step, dict)
        and step.get("index") == index
        and _sdk_operator(step.get("name")) == operator
        and "native" in step
        and not any(key in step for key in ("host_call", "collective"))
    )


def _audit_block1_groups(graph, groups):
    """Require that each exact group is one PK, still followed by native Dispatch."""
    expected = {
        tuple(range(begin, end)): (layer, end)
        for layer, (begin, end) in enumerate(groups)
    }
    found = set()
    steps = iter(graph.steps)
    for step in steps:
        if isinstance(step, dict):
            continue
        indices = tuple(step.task_indices)
        if indices not in expected:
            continue
        dispatch = next(steps, None)
        layer, end = expected[indices]
        recorded = graph.tasks[end]
        if (
            indices in found
            or len(step.kernel_names) != len(indices)
            or tuple(map(_sdk_operator, step.kernel_names)) not in _BLOCK1_VARIANTS
            or not _stock_sdk_step(dispatch, end, _DISPATCH)
            or dispatch["name"] != recorded["name"]
            or dispatch["blocks"] != recorded["blocks"]
        ):
            raise RuntimeError(
                f"WeLM MK block 1 changed the original Dispatch boundary in layer {layer}"
            )
        found.add(indices)
    if not expected or found != expected.keys():
        raise RuntimeError(
            f"WeLM MK block 1 expected {len(expected)} exact PKs, found {len(found)}"
        )


def _audit_shared_expert_dual(graph, groups, layers, bucket):
    """Verify physical streams, events, and packet kinds in the prepared sequence."""
    stream_audit = graph.audit_dual_stream()  # Fails closed on any byte overlap.
    stream_ids = stream_audit["stream_ids"]
    steps = graph.steps
    events = [
        (i, step["stream_event"])
        for i, step in enumerate(steps)
        if isinstance(step, dict) and "stream_event" in step
    ]
    if (
        layers != 48
        or len(groups) != layers
        or len(events) != 4 * layers
        or graph.host_boundary_count
    ):
        raise RuntimeError(
            "WeLM MK dual requires one fork/join per layer and zero Torch boundaries"
        )

    def sdk(step, index, operator):
        return type(index) is int and _stock_sdk_step(step, index, operator) and all(
            step[key] == graph.tasks[index][key] for key in ("name", "blocks")
        )

    def records(step):
        if isinstance(step, dict):
            if "index" not in step or "name" not in step:
                raise RuntimeError("WeLM MK dual routed chain contains an unbound step")
            return ((step["index"], step["name"]),)
        return tuple(zip(step.task_indices, step.kernel_names, strict=True))

    known_aux = set()
    widths = []
    postmoe_steps = []
    for layer, (begin, end) in enumerate(groups):
        fork, fork_wait, join, join_wait = events[layer * 4 : (layer + 1) * 4]
        start, finish = fork[0], join[0]
        if (
            (fork[1], fork_wait[1], join[1], join_wait[1])
            != (
                (0, "record", 2 * layer),
                (1, "wait", 2 * layer),
                (1, "record", 2 * layer + 1),
                (0, "wait", 2 * layer + 1),
            )
            or fork_wait[0] != start + 1
            or join_wait[0] != finish + 1
            or start < 1
            or finish < start + 6
            or finish + 2 >= len(steps)
        ):
            raise RuntimeError(f"WeLM MK dual fork/join order changed in layer {layer}")
        router = steps[start - 1]
        if (
            isinstance(router, dict)
            or tuple(router.task_indices) != tuple(range(begin, end))
            or tuple(map(_sdk_operator, router.kernel_names)) not in _DUAL_ROUTER_VARIANTS
            or any(stream_ids[i] != 0 for i in router.task_indices)
        ):
            raise RuntimeError(
                f"WeLM MK dual Router PK not immediately before fork in layer {layer}"
            )
        widths.append(end - begin)
        aux_steps = steps[start + 2 : start + 5]
        for index, (step, op) in enumerate(zip(aux_steps, _SHARED_EXPERT, strict=True), end):
            if stream_ids[index] != 1 or not sdk(step, index, op):
                raise RuntimeError(
                    f"WeLM MK dual shared expert is not three SDK globals in layer {layer}"
                )
            known_aux.add(index)

        routed = steps[start + 5 : finish]
        if (
            not routed
            or not sdk(routed[0], end + len(_SHARED_EXPERT), _DISPATCH)
            or not isinstance(routed[-1], dict)
            or not sdk(routed[-1], routed[-1].get("index"), _COMBINE)
        ):
            raise RuntimeError(
                f"WeLM MK dual requires stock Dispatch/Combine around routed MoE in layer {layer}"
            )
        middle = [record for step in routed[1:-1] for record in records(step)]
        middle_ops = tuple(_sdk_operator(name) or name for _, name in middle)
        gmm_swiglu = ("GroupedMatmul", "_swiglu_quant_kernel", "GroupedMatmul")
        if middle_ops not in (gmm_swiglu, (*gmm_swiglu, "Cast")) or any(
            stream_ids[i] != 0 for step in routed for i, _ in records(step)
        ):
            raise RuntimeError(
                f"WeLM MK dual main routed-expert chain changed in layer {layer}: {middle_ops}"
            )
        postmoe = steps[finish + 2]
        expected_postmoe = (
            _POSTMOE_FINAL_MERGES[bucket > 1]
            if layer == layers - 1
            else _POSTMOE_INPUT_RMS_NORM
        )
        task_index = postmoe.get("index") if isinstance(postmoe, dict) else None
        if (
            type(task_index) is not int
            or not 0 <= task_index < len(stream_ids)
            or "native" not in postmoe
            or postmoe.get("name") != expected_postmoe
            or graph.tasks[task_index]["name"] != expected_postmoe
            or stream_ids[task_index] != 0
        ):
            raise RuntimeError(
                f"WeLM MK dual join is not immediately before {expected_postmoe} in layer {layer}"
            )
        postmoe_steps.append(finish + 2)
    if known_aux != {i for i, s in enumerate(stream_ids) if s == 1}:
        raise RuntimeError("WeLM MK dual observed auxiliary work outside shared expert")
    postmoe_names = {_POSTMOE_INPUT_RMS_NORM, *_POSTMOE_FINAL_MERGES}
    if postmoe_steps != [
        index
        for index, step in enumerate(steps)
        if not postmoe_names.isdisjoint(
            (step.get("name"),) if isinstance(step, dict) else step.kernel_names
        )
    ]:
        raise RuntimeError("WeLM MK dual observed an unexpected PostMoE launch")
    if (len(steps), graph.scope_count) != _DUAL_POSTMOE_LAYOUT:
        raise RuntimeError(
            "WeLM MK dual PostMoE layout changed: "
            f"steps={len(steps)}, scopes={graph.scope_count}"
        )
    return {
        "forks": layers,
        "joins": layers,
        "aux_sdk_kernels": len(known_aux),
        "attention_aux_launches": 0,
        "router_widths": widths,
        "postmoe_norm_fused_kernels": len(postmoe_steps) - 1,
        "postmoe_final_merge_kernels": 1,
        "steps": len(steps),
        "scopes": graph.scope_count,
        "overlap_bytes": 0,
        "retained_memory": graph.retained_memory,
    }


def _audit_dp8_kv_write(graph, ranges, layers, bindings):
    """Require one real KV writer per layer and the original Flash/EP boundaries."""
    physical_layers = {physical for physical, _ in layers.values()}
    if set(layers) != set(ranges) or set(bindings) != physical_layers:
        raise RuntimeError("WeLM DP8 KV write requires complete physical layer bindings")
    launches, global_steps = {}, {}
    for position, step in enumerate(graph.steps):
        if isinstance(step, dict):
            records = ((step["index"], step["name"]),) if "native" in step else ()
            if records:
                global_steps[step["index"]] = step
        else:
            records = zip(step.task_indices, step.kernel_names, strict=True)
        for index, name in records:
            if index in launches:
                raise RuntimeError("Duplicate WeLM DP8 KV launch attribution")
            launches[index] = (name, position)

    writers = {
        index for index, (name, _) in launches.items() if name == _DP8_KV_WRITE_KERNEL
    }
    audit, observed, bank_slots, cache_ptrs = [], set(), {}, set()
    for layer, (physical, bank) in sorted(layers.items()):
        begin, end = ranges[layer]
        in_layer = {
            index: launches[index] for index in range(begin, end) if index in launches
        }
        selected = writers.intersection(in_layer)
        if len(selected) != 1 or any(
            name.startswith(_DP8_KV_REPLACED_OPERATORS) for name, _ in in_layer.values()
        ):
            raise RuntimeError(
                f"WeLM DP8 KV write did not replace the original chain at layer {physical}"
            )
        boundaries = []
        for operator in (_FLASH, _DISPATCH, _COMBINE):
            indices = [
                i for i, (name, _) in in_layer.items() if _sdk_operator(name) == operator
            ]
            if len(indices) != 1 or not _stock_sdk_step(
                global_steps.get(indices[0]), indices[0], operator
            ):
                raise RuntimeError(
                    f"WeLM DP8 KV write changed {operator} at layer {physical}"
                )
            boundaries.append(in_layer[indices[0]][1])
        index = selected.pop()
        writer = global_steps.get(index)
        flash, dispatch, combine = boundaries
        if (
            not writer
            or writer["native"][0] is not None
            or writer.get("reason") != "exact recorded Triton global, workspace-free"
            or not in_layer[index][1] < flash < dispatch < combine
            or index in observed
        ):
            raise RuntimeError(
                f"WeLM DP8 KV write is not an independent pre-Flash launch at layer {physical}"
            )
        binding = bindings[physical]
        slot = binding["slot"]
        caches = {binding["key"], binding["value"]}
        pointers = caches | {slot, binding["packed_q"]}
        image = graph.images[index].data
        if (
            binding["bank"] != bank
            or binding["bytes_per_slot"] != 2048
            or len(pointers) != 4
            or 0 in pointers
            or caches & cache_ptrs
            or bank_slots.setdefault(bank, slot) != slot
            or any(pointer.to_bytes(8, "little") not in image for pointer in pointers)
        ):
            raise RuntimeError(f"Unexpected WeLM DP8 KV packet bindings at layer {physical}")
        cache_ptrs.update(caches)
        observed.add(index)
        audit.append(
            {
                "ordinal": layer,
                "physical_layer": physical,
                "bank": bank,
                "pool_layer": binding["pool_layer"],
                "kernel_launch": index,
                "planned_kv_bytes_per_row": binding["bytes_per_slot"],
            }
        )
    if observed != writers or len(set(bank_slots.values())) != len(bank_slots):
        raise RuntimeError("WeLM DP8 KV write has an unowned launch or aliases Full/SWA slot maps")
    return audit


class WelmMKDecodeBackend(NPUCudaGraphBackend):
    """Substitute the executor, not the collective shape selection or KV pool."""

    def __init__(self, runner, *, direct_replay=False):
        super().__init__(runner)
        self._direct_replay = direct_replay
        args = runner.model_runner.server_args
        architectures = runner.model_runner.model_config.hf_config.architectures or []
        if (
            "WeLMV4MoeForCausalLM" not in architectures
            or runner.model_runner.is_draft_worker
        ):
            raise ValueError("Model-level MegaKernel Decode requires the WeLMV4 target")
        if args.enable_memory_saver or self._enable_torch_compile:
            raise ValueError(
                "Model-level MegaKernel does not support memory saver or torch compile"
            )
        if runner.enable_pdmux:
            raise ValueError(
                "Model-level MegaKernel does not support multiple decode streams"
            )
        is_verify = not runner.model_runner.spec_algorithm.is_none()
        if direct_replay and is_verify:
            raise ValueError("Direct WeLM MegaKernel replay requires Decode without MTP")
        if is_verify and not (
            os.environ.get("WELM_NPU_USE_MK_TARGET_VERIFY") == "1"
            and runner.capture_forward_mode.is_target_verify()
            and getattr(
                runner.model_runner.model_config.hf_config,
                "num_nextn_predict_layers",
                0,
            )
            == 1
            and (args.speculative_algorithm or "").upper() in {"EAGLE", "NEXTN"}
            and args.speculative_eagle_topk == 1
            and args.speculative_num_draft_tokens == args.speculative_num_steps + 1
        ):
            raise ValueError("MegaKernel MTP requires opt-in linear WeLM Target Verify")
        self._phase = "TARGET_VERIFY" if is_verify else "DECODE"
        if os.environ.get("WELM_NPU_USE_MK_FLASH_DECODE") == "1":
            raise ValueError(
                "Do not nest per-layer MegaKernel attention in the target graph"
            )
        if os.environ.get("WELM_NPU_USE_FLASH_ATTN") != "1":
            raise ValueError(
                "Model-level MegaKernel requires device-side FlashAttn graph metadata"
            )
        self._layer_count = runner.model_runner.model_config.hf_config.num_hidden_layers
        self._decoder_layers = tuple(runner.model_runner.model.model.layers)
        if len(self._decoder_layers) != self._layer_count:
            raise ValueError(
                "Model-level MegaKernel requires the complete local decoder stack"
            )
        # NpuGraphReadDone's flag handshake belongs to torch.npu.NPUGraph.
        # Keep the scheduler WAR barrier, with its whole-forward wait fallback.
        self.uses_fixed_decode_prologue = envs.SGLANG_WELMV4_MK_DECODE_FAST_PATH.get()
        if direct_replay and not self.uses_fixed_decode_prologue:
            raise ValueError("Direct WeLM MegaKernel replay requires fixed Decode metadata")
        if self.uses_fixed_decode_prologue and (
            is_verify or not envs.SGLANG_WELMV4_DECODE_RS_AG.get()
        ):
            raise ValueError("Fixed WeLM MegaKernel Decode requires Decode RS/AG without MTP")
        self._stock_dp8_decode = direct_replay and args.dp_size == 8
        self._decode_opt = False
        if self._stock_dp8_decode:
            self._validate_stock_dp8_decode(runner)
            value = os.getenv(_DECODE_OPT, "1")
            if value not in ("0", "1"):
                raise ValueError(f"{_DECODE_OPT} must be 0 or 1")
            self._decode_opt = value == "1"
        if self._decode_opt and (
            not self._layer_count
            or envs.SGLANG_NPU_USE_MULTI_STREAM.get()
            or runner.model_runner.dtype != torch.bfloat16
            or args.quantization is not None
            or "950" not in self._device_module.get_device_name(self._device_id)
        ):
            raise ValueError(
                "Optimized WeLM MK Decode requires Ascend 950, unquantized BF16, "
                "DP8EP8 with the legacy multistream switch off and a complete decoder stack"
            )
        self._shared_expert_aux_stream = None
        self._shared_expert_caller_stream = None
        self._native_router_sigmoid = envs.SGLANG_WELMV4_MK_DECODE_TOPK_MODE3.get()
        if self._native_router_sigmoid or envs.SGLANG_WELMV4_MK_DECODE_FLASH_KV_BOUND.get():
            if (
                not self.uses_fixed_decode_prologue
                or not args.enable_dp_attention
                or args.tp_size != 4
                or args.dp_size != 4
                or "950" not in self._device_module.get_device_name(self._device_id)
            ):
                raise ValueError("WeLM Decode operator A/B requires fixed Ascend 950 DP4 Decode")
        self._fuse_pre_moe_mask_norm = (
            envs.SGLANG_WELMV4_MK_DECODE_PRE_MOE_MASK_NORM.get()
        )
        self._mask_norm_layers = (
            tuple(i for i, layer in enumerate(self._decoder_layers) if layer.self_attn.use_o_norm)
            if self._fuse_pre_moe_mask_norm else ()
        )
        if self._fuse_pre_moe_mask_norm and (
            not self.uses_fixed_decode_prologue
            or not args.enable_dp_attention
            or args.tp_size != 4
            or args.dp_size != 4
            or runner.model_runner.ps.moe_ep_size != 4
            or "950" not in self._device_module.get_device_name(self._device_id)
            or not self._mask_norm_layers
        ):
            raise ValueError("Pre-MoE O-Norm mask requires fixed Ascend 950 DP4 Decode")
        self._fuse_decode_kv_prologue = envs.SGLANG_WELMV4_MK_DECODE_KV_PROLOGUE.get()
        if self._fuse_decode_kv_prologue and (
            not self.uses_fixed_decode_prologue
            or not args.enable_dp_attention
            or args.tp_size != 4
            or args.dp_size != 4
            or runner.model_runner.ps.moe_ep_size != 4
            or "950" not in self._device_module.get_device_name(self._device_id)
            or args.disaggregation_mode != "decode"
            or args.disaggregation_transfer_backend != "fake"
        ):
            raise ValueError("WeLM fused KV prologue requires fixed Ascend 950 DP4EP4 fake Decode")
        self._ep_allgather_group = None
        if envs.SGLANG_WELMV4_MK_EP_ALLGATHER.get():
            if direct_replay:
                raise ValueError("WeLM EP AllGather requires the ACL Graph replay backend")
            if (
                not self._fuse_decode_kv_prologue
                or not self._native_router_sigmoid
                or len(self._mask_norm_layers) != 47
                or self._layer_count != 48
                or args.moe_a2a_backend != "deepep"
                or args.enable_eplb
                or args.ep_num_redundant_experts
                or args.enable_two_batch_overlap
                or args.enable_single_batch_overlap
                or args.enable_lora
                or not envs.SGLANG_WELMV4_MK_DECODE_FLASH_KV_BOUND.get()
                or not envs.SGLANG_WELMV4_MK_DECODE_FLASH_FULL_UNMASKED.get()
            ):
                raise ValueError(
                    "WeLM EP AllGather requires the fixed 48-layer DP4EP4 "
                    "MegaKernel BF16 Decode configuration with fused KV prologue"
                )
            from sglang.srt.distributed.parallel_state import get_moe_ep_group

            self._ep_allgather_group = get_moe_ep_group().device_group
        self._directory = tempfile.TemporaryDirectory(prefix="welm-mk-target-")
        runner.model_runner.welm_graph_read_done_enabled = False
        self._attn_backend = runner.attn_backend
        self._metadata = {}
        self._page_prologue_batches = {}
        self._replays = {}
        self._ineligible_shapes = set()

    @staticmethod
    def _validate_stock_dp8_decode(runner):
        model_runner = runner.model_runner
        args = model_runner.server_args
        ps = model_runner.ps
        if (
            not args.enable_dp_attention
            or not args.enable_dp_lm_head
            or args.nnodes != 1
            or (ps.tp_size, ps.attn_dp_size, ps.moe_ep_size) != (8, 8, 8)
            or (ps.pp_size, ps.attn_tp_size, ps.attn_cp_size, ps.dcp_size)
            != (1, 1, 1, 1)
            or args.moe_dense_tp_size != 1
        ):
            raise ValueError(
                "WeLM DP8 MegaKernel Decode requires single-node TP8/DP8/EP8, "
                "DP attention and LM head, and PP/attention-TP/CP/DCP/dense-TP=1"
            )
        if (
            args.moe_a2a_backend != "deepep"
            or args.deepep_mode not in ("auto", "low_latency")
            or args.enable_eplb
            or args.ep_num_redundant_experts
            or envs.SGLANG_ZBAL_LOCAL_MEM_SIZE.get() > 0
            or not envs.SGLANG_DEEPEP_NORMAL_USE_ALLGATHER.get()
            or envs.SGLANG_DEEPEP_NORMAL_USE_ALLTOALL.get()
        ):
            raise ValueError(
                "WeLM DP8 MegaKernel Decode requires stock DeepEP LL Dispatch/Combine "
                "(auto or low_latency) with the NORMAL AllGather group configured, "
                "without expert rebalancing or replicas"
            )
        if envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.get() or runner.disable_padding:
            raise ValueError(
                "WeLM DP8 MegaKernel Decode requires scheduler DP AllGather and "
                "Decode graph padding for a common bucket on all ranks"
            )
        incompatible = (
            "SGLANG_WELMV4_MK_EP_ALLGATHER",
            "SGLANG_WELMV4_MK_DECODE_TOPK_MODE3",
            "SGLANG_WELMV4_MK_DECODE_FLASH_KV_BOUND",
            "SGLANG_WELMV4_MK_DECODE_FLASH_FULL_UNMASKED",
            "SGLANG_WELMV4_MK_DECODE_PRE_MOE_MASK_NORM",
            "SGLANG_WELMV4_MK_DECODE_KV_PROLOGUE",
        )
        enabled = [name for name in incompatible if getattr(envs, name).get()]
        if enabled:
            raise ValueError(
                "WeLM DP8 MegaKernel Decode requires stock capture; disable "
                + ", ".join(enabled)
            )
        if (
            args.enable_two_batch_overlap
            or args.enable_single_batch_overlap
            or args.enable_lora
        ):
            raise ValueError(
                "WeLM DP8 MegaKernel Decode requires ordinary fixed Decode buckets "
                "without TBO/SBO or LoRA"
            )
        buckets = runner.capture_bs
        if not buckets or any(type(bs) is not int or bs < 1 for bs in buckets):
            raise ValueError(
                "WeLM DP8 MegaKernel Decode capture buckets must be positive integers"
            )
        capacity = model_runner.welm_decode_ll_dispatch_capacity
        local_requests = model_runner.max_running_requests
        largest = max(buckets)
        if capacity is None or not 0 < local_requests <= largest <= capacity:
            raise ValueError(
                "WeLM DP8 MegaKernel Decode requires effective per-rank max running "
                "requests <= largest captured bucket <= DeepEP LL per-rank capacity; "
                f"got {local_requests}, {largest}, {capacity}"
            )
        if largest > 1 and largest >= model_runner.page_size:
            raise ValueError(
                "WeLM DP8 MegaKernel Decode requires max(capture_bs) < page_size "
                f"for distinct padding slots; got {largest} and {model_runner.page_size}"
            )

    def _decode_capture_options(self, bucket):
        single_row = bucket == 1
        if self._stock_dp8_decode:
            # Start with the stock SDK policy on every DP8 bucket, without the
            # DP4 single-row capture substitutions.
            options = dict(welm_stock_decode_replay=True, welm_decode_batch_size=bucket)
            if self._decode_opt:
                options["welm_fuse_router"] = True
            return options
        options = {}
        if single_row and self._mask_norm_layers:
            options["welm_mask_norm_layers"] = self._mask_norm_layers
        if self.uses_fixed_decode_prologue and not single_row:
            options["welm_decode_batch_size"] = bucket
        return options

    def _dp8_kv_write_layers(self):
        layers = {}
        for ordinal, layer in enumerate(self._decoder_layers):
            attn = layer.self_attn.attn
            layers[ordinal] = (
                attn.layer_id,
                "SWA" if self._attn_backend._is_swa_layer(attn) else "Full",
            )
        if len({physical for physical, _ in layers.values()}) != len(layers):
            raise RuntimeError("Duplicate physical layer ID in WeLM DP8 KV write")
        return layers

    @contextmanager
    def _decode_capture_scope(self, bucket, *, aux_stream=None):
        if not self._stock_dp8_decode:
            yield
            return
        # The same fixed row count is used across the EP group, including idle ranks.
        with (
            router_capture_scope(bucket if self._decode_opt else None),
            postmoe_capture_scope(bucket if self._decode_opt else 0),
            get_forward().scoped(
                welm_mk_dp8_decode_bucket=bucket, welm_mk_dp8_aux_stream=aux_stream
            )
            if self._decode_opt
            else nullcontext(),
        ):
            yield

    @contextmanager
    def capture_session(self, stream):
        if not self._direct_replay:
            with super().capture_session(stream):
                yield
            return
        # SGLang still owns the capture stream and shape buckets. MK owns
        # its allocations; there is no Torch graph pool in direct mode.
        self._capture_stream = stream
        try:
            if getattr(self, "_decode_opt", False) and self._shared_expert_aux_stream is None:
                self._shared_expert_aux_stream = self._device_module.Stream(device=self._device_id)
            yield
        finally:
            self._capture_stream = None

    # Keep reusable schedule buffers mutable from the scheduler's replay path.
    @torch.no_grad()
    @target_native_capture()
    def capture_one(
        self, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None
    ):
        if self._ep_allgather_group is None:
            return self._capture_one(
                shape_key, forward_fn, capture_inputs, post_warmup_hook, None
            )
        if (
            shape_key.size != 1
            or shape_key.stream_idx is not None
            or shape_key.variant_label is not None
        ):
            raise ValueError("WeLM EP AllGather requires a fixed single-row capture")
        from sglang.srt.layers.moe.token_dispatcher.welm_ep_allgather import (
            welm_ep_allgather_scope,
        )

        with welm_ep_allgather_scope(
            True, group=self._ep_allgather_group, expected_layers=self._layer_count
        ) as ep_scope:
            return self._capture_one(
                shape_key, forward_fn, capture_inputs, post_warmup_hook, ep_scope
            )

    def _capture_one(
        self, shape_key, forward_fn, capture_inputs, post_warmup_hook, ep_scope
    ):
        from megakernel._capture_access import _ACTIVE
        from megakernel._fixed import capture_fixed, prepare_static
        from megakernel.ops.tensor_concat import LowerConcats

        bucket = shape_key.size
        single_row = bucket == 1
        if (
            self.uses_fixed_decode_prologue
            and not single_row
            and not self._stock_dp8_decode
            and (not self._direct_replay or bucket not in _LEGACY_MULTIROW_DECODE_BUCKETS)
        ):
            raise ValueError(
                "Multi-row WeLM MegaKernel Decode requires direct replay "
                "and a capture bucket of 2, 4, or 8 outside DP8"
            )
        aux_stream = main_stream = None
        if self._decode_opt:
            if shape_key.stream_idx is not None or shape_key.variant_label is not None:
                raise ValueError("Optimized WeLM MK Decode requires a fixed bucket shape")
            main_stream, aux_stream = self._capture_stream, self._shared_expert_aux_stream
            if (
                main_stream is None
                or aux_stream is None
                or aux_stream == main_stream
                or self._device_module.current_stream() != main_stream
            ):
                raise RuntimeError("WeLM MK requires the two bound Decode capture streams")
        scope_options = self._decode_capture_options(bucket)
        # The runner owns and initializes the fixed inputs, attention metadata,
        # scratch KV slots, and DeepEP mode. Capture is entered in the same
        # order on all ranks, including those without local decode requests.
        output_fields = tuple(field.name for field in fields(LogitsProcessorOutput))

        def capture_ep_forward():
            with ep_scope.forward_pass():
                return forward_fn()

        capture_forward = forward_fn if ep_scope is None else capture_ep_forward
        if self._stock_dp8_decode:
            unwrapped = capture_forward

            def capture_forward(*, aux=None):
                with self._decode_capture_scope(bucket, aux_stream=aux):
                    return unwrapped()

        # Bootstrap only discovers attention metadata; it has no MK stream
        # recorder. Enable the side stream in static export and fixed capture.
        record_forward = (
            (lambda: capture_forward(aux=aux_stream))
            if aux_stream is not None
            else capture_forward
        )
        aux_option = {"aux_stream": aux_stream} if aux_stream is not None else {}

        def capture_outputs():
            output = record_forward()
            if not isinstance(output, LogitsProcessorOutput):
                raise TypeError(
                    "Expected WeLM Decode logits at the model graph boundary"
                )
            # The MK recorder walks standard pytrees. Hand it a tuple rather
            # than an opaque output dataclass so tensor bindings are retained.
            return tuple(getattr(output, name) for name in output_fields)

        path = Path(self._directory.name) / str(len(self._graphs))
        self._device_module.synchronize()
        self._tp_group.barrier()
        metadata = self._attn_backend.forward_metadata
        page_prologue = self.uses_fixed_decode_prologue
        if page_prologue and (
            not metadata.welm_decode_metadata_in_graph
            or capture_inputs is None
            or not capture_inputs.forward_mode.is_decode_or_idle()
            or capture_inputs.spec_info is not None
            or capture_inputs.seq_lens.shape != (bucket,)
            or capture_inputs.out_cache_loc is None
            or capture_inputs.out_cache_loc.shape != (bucket,)
            or metadata.seq_lens is not capture_inputs.seq_lens
        ):
            raise RuntimeError("Device page prologue requires ordinary, fixed Decode inputs")
        kv_layers = self._dp8_kv_write_layers() if self._decode_opt else {}
        kv_bindings = {}
        if kv_layers:
            metadata.welm_dp8_kv_write_layers = frozenset(
                physical for physical, _ in kv_layers.values()
            )
        metadata.welm_mk_schedule_recipes = {}
        metadata.welm_mk_schedule_bootstrap = True
        try:
            # Discover the full/SWA scheduling geometries with the runner's
            # dummy batch, with no active MK recorder.
            capture_forward()
        finally:
            metadata.welm_mk_schedule_bootstrap = False
        if not metadata.welm_mk_schedule_recipes:
            raise RuntimeError("Did not discover any WeLM Decode FlashAttn schedules")
        if post_warmup_hook is not None:
            post_warmup_hook()
        self._device_module.synchronize()
        self._tp_group.barrier()
        logger.info(
            "welm-mk-target prepare shape=%s layers=%s phase=%s",
            shape_key,
            self._layer_count,
            self._phase,
        )
        with LowerConcats():
            prepare_static(record_forward, path, **aux_option)
        if post_warmup_hook is not None:
            post_warmup_hook()
        self._device_module.synchronize()
        self._tp_group.barrier()
        logger.info(
            "welm-mk-target record shape=%s layers=%s", shape_key, self._layer_count
        )
        ranges = {}
        block1_groups = ()
        if self._decode_opt:
            masked_norm_layers = {
                layer_id
                for layer_id, layer in enumerate(self._decoder_layers)
                if layer.self_attn.use_o_norm
            }

            def select_groups(signatures):
                nonlocal block1_groups
                block1_groups = _select_block1_groups(
                    signatures,
                    ranges,
                    self._layer_count,
                    masked_norm_layers=masked_norm_layers,
                    shared_expert_dual=aux_stream is not None,
                )
                return block1_groups

            scope_options["native_groups"] = select_groups
        hooks = []
        for layer_id, layer in enumerate(self._decoder_layers):

            def enter(_layer, _inputs, *, layer_id=layer_id):
                capture = _ACTIVE.get()
                if capture is not None:
                    ranges[layer_id] = [capture.launches.checkpoint()]

            def leave(_layer, _inputs, _outputs, *, layer_id=layer_id):
                capture = _ACTIVE.get()
                if capture is not None:
                    ranges[layer_id].append(capture.launches.checkpoint())

            # Permit the deferred PostMoE handoff only with hooks that do not
            # read the layer activations passed through this boundary.
            enter._welm_mk_launch_count_only = True
            leave._welm_mk_launch_count_only = True
            hooks.append(layer.register_forward_pre_hook(enter))
            hooks.append(layer.register_forward_hook(leave))
        try:
            try:
                # The native dummy warmup above populated the stable metadata
                # buffers. Exclude only the producers from the MK recorder:
                # replay enqueues them before the model, via ACL or directly.
                metadata.welm_mk_defer_page_prologue = page_prologue
                if kv_layers:
                    metadata.welm_dp8_kv_write_bindings = kv_bindings
                with LowerConcats():
                    graph = capture_fixed(
                        capture_outputs,
                        path,
                        prepared=True,
                        welm_decode_layers=self._layer_count if page_prologue else 0,
                        **(
                            {"welm_native_router_sigmoid": True}
                            if page_prologue and single_row and self._native_router_sigmoid
                            else {}
                        ),
                        **(
                            {"welm_ep_allgather_group": self._ep_allgather_group}
                            if ep_scope is not None
                            else {}
                        ),
                        **scope_options,
                        **aux_option,
                    )
            finally:
                metadata.welm_mk_defer_page_prologue = False
                if kv_layers:
                    metadata.welm_dp8_kv_write_bindings = None
                for hook in hooks:
                    hook.remove()
        except Exception:
            if root := os.environ.get("WELM_MK_CAPTURE_DIAGNOSTICS"):
                dest = Path(root) / f"{len(self._graphs)}-{os.getpid()}"
                dest.mkdir(parents=True, exist_ok=True)
                for artifact in path.glob("capture_failure_*.json"):
                    shutil.copy2(artifact, dest / artifact.name)
            raise
        if self._direct_replay and not callable(getattr(graph, "replay_direct", None)):
            graph.reset()
            raise RuntimeError("Rebuild MegaKernel with WeLM direct replay support")
        summary = graph.execution_summary
        fused_indices = {index for plan in graph.plans for index in plan.task_indices}
        layer_launches = {
            layer: (
                end - start,
                sum(index in fused_indices for index in range(start, end)),
            )
            for layer, (start, end) in sorted(ranges.items())
        }
        logger.info(
            "welm-mk-target recorded shape=%s layer_launches(total,fused)=%s coverage=%s",
            shape_key,
            layer_launches,
            summary,
        )
        if (
            len(layer_launches) != self._layer_count
            or not all(total and fused for total, fused in layer_launches.values())
            or not graph.fused_operator_count
            or graph.updates
        ):
            graph.reset()
            raise RuntimeError(
                f"WeLM target graph is missing native coverage: {summary}"
            )
        if graph.host_boundary_count:
            graph.reset()
            raise RuntimeError(
                f"WeLM target graph contains unsupported host work: {summary}"
            )
        if self._stock_dp8_decode:
            logger.info(
                "WeLM MK Decode layout: shape=%s steps=%d scopes=%d",
                shape_key,
                len(graph.steps),
                graph.scope_count,
            )
        if self._decode_opt:
            try:
                dual_audit = _audit_shared_expert_dual(
                    graph, block1_groups, self._layer_count, bucket
                )
                free_bytes, total_bytes = self._device_module.mem_get_info(self._device_id)
                dual_audit.update(npu_free_bytes=free_bytes, npu_total_bytes=total_bytes)
                kv_audit = _audit_dp8_kv_write(graph, ranges, kv_layers, kv_bindings)
            except Exception:
                graph.reset()
                raise
            logger.info(
                "WeLM MK block 1 audited: shape=%s joined_layers=%d total_steps=%d",
                shape_key,
                len(block1_groups),
                len(graph.steps),
            )
            logger.info(
                "WeLM MK block 1 layer widths: shape=%s widths=%s",
                shape_key,
                [end - begin for begin, end in block1_groups],
            )
            logger.info(
                "WeLM MK shared expert dual audit: shape=%s audit=%s",
                shape_key,
                json.dumps(dual_audit, separators=(",", ":")),
            )
            logger.info(
                "welm-mk DP8 KV write audited: bucket=%d steps=%d scopes=%d layers=%s",
                bucket,
                len(graph.steps),
                graph.scope_count,
                json.dumps(kv_audit, separators=(",", ":")),
            )
        if ep_scope is not None:
            try:
                ep_scope.assert_complete()
                proof = graph.audit_welm_fixed_allgather(ranges)
                # Hold the fixed-address workspaces through every ACL replay.
                graph._welm_ep_allgather_owner = ep_scope
            except Exception:
                graph.reset()
                raise
            logger.info(
                "welm-mk fixed allgather audited: %s",
                json.dumps(proof, separators=(",", ":")),
            )
        elif single_row and self._fuse_decode_kv_prologue:
            try:
                fused, scopes, steps = graph.audit_welm_fixed_kv_prologue(ranges)
            except Exception:
                graph.reset()
                raise
            logger.info(
                "welm-mk fixed KV prologue audited: layers=%d fused=%d scopes=%d steps=%d",
                self._layer_count, fused, scopes, steps,
            )

        self._graphs[shape_key] = graph
        self._outputs[shape_key] = LogitsProcessorOutput(
            **dict(zip(output_fields, graph.outputs, strict=True))
        )
        self._metadata[shape_key] = metadata
        if page_prologue:
            self._page_prologue_batches[shape_key] = capture_inputs
        self._replays[shape_key] = 0

    def replay(self, shape_key, static_forward_batch, **kwargs):
        graph = self._graphs[shape_key]
        metadata = self._metadata[shape_key]
        if self._attn_backend.forward_metadata is not metadata:
            raise RuntimeError("WeLM MK Decode metadata identity changed")
        captured_inputs = self._page_prologue_batches.get(shape_key)

        def update_metadata():
            if captured_inputs is not None:
                # Captured tensors are the buffer registry views used by the
                # model; load_batch writes current values there before replay.
                self._attn_backend._prepare_welm_decode_metadata_device(captured_inputs)
            with profile_range("welm.mk.attn_metadata"):
                for key, (dims, common) in metadata.welm_mk_schedule_recipes.items():
                    updated = self._attn_backend._welm_flash_attn_metadata(*dims, **common)
                    recorded = metadata.welm_flash_schedules[key]
                    if captured_inputs is not None and shape_key.size > 1 and (
                        updated.shape != recorded.shape
                        or updated.dtype != recorded.dtype
                        or updated.device != recorded.device
                    ):
                        # copy_ could otherwise silently broadcast or cast a
                        # CANN schedule with a changed replay layout.
                        raise RuntimeError(
                            f"WeLM FlashAttn schedule layout changed for {shape_key}: "
                            f"recorded={(recorded.shape, recorded.dtype, recorded.device)}, "
                            f"updated={(updated.shape, updated.dtype, updated.device)}"
                        )
                    recorded.copy_(updated, non_blocking=True)

        if captured_inputs is None and not self._direct_replay:
            update_metadata()
        with profile_range("welm.mk.replay"):
            if self._direct_replay:
                # The MK replay lock and stream ordering cover both metadata
                # producers and submission of the prepared device sequence.
                if getattr(self, "_decode_opt", False):
                    # Buckets share scheduler-owned inputs. Keep all of them on
                    # the same caller stream; MK binds it on first submission.
                    caller = self._device_module.current_stream()
                    bound = self._shared_expert_caller_stream
                    if bound is not None and caller != bound:
                        raise RuntimeError("WeLM MK dual Decode replay caller stream changed")
                    graph.replay_direct(before_launch=update_metadata)
                    if bound is None:
                        self._shared_expert_caller_stream = caller
                        logger.info("WeLM MK dual decode replay stream bridge=False")
                else:
                    graph.replay_direct(before_launch=update_metadata)
            elif captured_inputs is None:
                graph.replay()
            else:
                graph.replay(before_acl_capture=update_metadata)
        count = self._replays[shape_key] + 1
        self._replays[shape_key] = count
        if count <= 3 or count % 128 == 0:
            logger.info(
                "welm-mk-target replay shape=%s count=%s backend=%s",
                shape_key,
                count,
                "mk-direct" if self._direct_replay else "acl",
            )
        return self._outputs[shape_key]

    def replay_with_input_update(self, *args, **kwargs):
        raise RuntimeError("WeLM target graph must use device-side attention metadata")

    def report_ineligible(self, forward_batch, shape_key):
        """Make graph misses visible without altering collective admission."""
        disposition = (
            shape_key,
            forward_batch.forward_mode.name,
            bool(forward_batch.can_run_dp_cuda_graph),
        )
        if disposition not in self._ineligible_shapes:
            self._ineligible_shapes.add(disposition)
            logger.warning(
                "welm-mk-target eager fallback shape=%s mode=%s dp_graph_allowed=%s",
                *disposition,
            )

    def cleanup(self):
        for graph in self._graphs.values():
            graph.reset()
        super().cleanup()
        self._replays.clear()
        self._metadata.clear()
        self._ineligible_shapes.clear()
        self._shared_expert_aux_stream = self._shared_expert_caller_stream = None
        self._directory.cleanup()
