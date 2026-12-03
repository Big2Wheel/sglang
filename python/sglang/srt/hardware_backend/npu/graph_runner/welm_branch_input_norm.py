"""MK native handoff from the two MoE branches to the next input norm."""

import torch
import torch_npu
import triton
import triton.language as tl
from megakernel._capture_access import record_launch
from megakernel.native.welm.branch_input_norm_child import branch_input_norm_child
from megakernel.triton import native
from torch.utils._python_dispatch import _disable_current_modes


@native(child=branch_input_norm_child)
@triton.jit
def _branch_input_norm(
    Experts, Shared, InvalidRows, Residual, Gamma, Output, ResidualOut,
    WIDTH: tl.constexpr, EPS: tl.constexpr, AFTER_NORM: tl.constexpr,
):
    branch_input_norm_child(
        Experts, Shared, InvalidRows, Residual, Gamma, Output, ResidualOut,
        WIDTH, EPS, AFTER_NORM, tl.program_id(0), tl.num_programs(0),
    )


def try_branch_input_norm(experts, shared, invalid_rows, residual, weight, eps, after_norm):
    # Match the existing single-row specialized norm's supported layout and
    # reduction order. The multirow norm covers larger batches.
    if experts.ndim != 2 or shared is None or residual is None:
        return None
    rows, width = experts.shape
    if not (0 < rows < 40 and width == 2048):
        return None
    inputs = (experts, shared, invalid_rows, residual, weight)
    if (
        experts.device.type != "npu"
        or any(t.device != experts.device or not t.is_contiguous() for t in inputs)
        or any(t.dtype != torch.bfloat16 for t in (experts, shared, weight))
        or shared.shape != experts.shape or residual.shape != experts.shape
        or residual.dtype != torch.float32 or weight.shape != (width,)
        or invalid_rows.shape != (rows,) or invalid_rows.dtype != torch.bool
    ):
        return None
    with _disable_current_modes():
        if any(torch_npu.get_npu_format(t) not in (0, 2, 30) for t in inputs):
            return None
    output = torch.empty_like(experts)
    residual_out = torch.empty_like(residual)
    with record_launch(inputs, (output, residual_out)):
        _branch_input_norm[(rows,)](
            *inputs, output, residual_out, width, eps, after_norm, compile_mode="simd"
        )
    return output, residual_out
