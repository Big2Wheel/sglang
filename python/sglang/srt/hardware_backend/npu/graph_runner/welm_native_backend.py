"""Fixed-bucket WeLM decode and draft execution on the SGLang MK backend."""

import os
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import cache
from hashlib import sha256
from importlib.util import find_spec

from sglang.srt.model_executor.runner_backend.base_cuda_graph_backend import (
    BaseCudaGraphBackend,
)

_capturing = ContextVar("sglang_welm_native_capture", default=False)


@contextmanager
def welm_native_capture_scope():
    token = _capturing.set(True)
    try:
        yield
    finally:
        _capturing.reset(token)


@cache
def get_welm_triton_native():
    """Return the public MK binder when Triton supports the MK child ABI."""
    from sglang.srt.utils import is_npu

    if not is_npu() or find_spec("megakernel") is None:
        return None
    from triton.backends.ascend.compiler import NPUOptions

    if "mk_kernel" not in NPUOptions.__dataclass_fields__:
        return None
    from megakernel.triton import native

    return native


def use_welm_native_triton() -> bool:
    """Use MK Triton only in this backend's forward and with a compatible compiler."""
    return _capturing.get() and get_welm_triton_native() is not None


class WelmTritonKernel:
    """Select a declared MK binding or the original JIT at kernel[grid]."""

    def __init__(self, jit, binding, *, mk_global=None):
        self.jit = jit
        self.mk = binding(jit if mk_global is None else mk_global)

    def __getitem__(self, grid):
        kernel = self.mk if use_welm_native_triton() else self.jit
        return kernel[grid]

    def __getattr__(self, name):
        return getattr(self.jit, name)


class WelmMegakernelNativeBackend(BaseCudaGraphBackend):
    def __init__(self, runner):
        model_runner = runner.model_runner
        architectures = model_runner.model_config.hf_config.architectures or ()
        if not {"WeLMV4MoeForCausalLM", "WeLMV4MoeForCausalLMNextN"}.intersection(
            architectures
        ):
            raise ValueError("megakernel-native requires a WeLMV4 target or draft")

        from megakernel._failure import retain_if_failed
        from megakernel._launch_capture import _library
        from megakernel._runtime import _HOME

        _library()
        self.device = runner.device_module
        self.tp_group = model_runner.tp_group
        self._retain_if_failed = retain_if_failed
        self.directory = _HOME / "sglang_native_compile" / str(os.getpid()) / type(runner).__name__
        self._plans = {}

    def capture_session(self, stream):
        # The runner establishes its device stream before calling the backend.
        return nullcontext()

    def replay_session(self):
        return nullcontext()

    def _check_worker(self):
        if self._retain_if_failed(self):
            raise RuntimeError(
                "MK quarantined a failed device submission. Please restart the worker."
            )

    def capture_one(
        self, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None
    ):
        from megakernel._fixed import capture_fixed, prepare_static
        from megakernel.triton import prepare_bindings

        self._check_worker()
        key = sha256(repr(shape_key).encode()).hexdigest()[:16]
        directory = self.directory / key
        directory.mkdir(exist_ok=True, parents=True)
        try:
            with welm_native_capture_scope():
                for _ in range(2):
                    self.device.synchronize()
                    self.tp_group.barrier()
                    forward_fn()
                    if post_warmup_hook is not None:
                        post_warmup_hook()

                self.device.synchronize()
                self.tp_group.barrier()
                with prepare_bindings():
                    prepare_static(forward_fn, directory)
                if post_warmup_hook is not None:
                    post_warmup_hook()
                self.device.synchronize()
                self.tp_group.barrier()
                plan = capture_fixed(forward_fn, directory, prepared=True)
        except BaseException:
            self._retain_if_failed(self, forward_fn, capture_inputs)
            raise

        previous = self._plans.get(shape_key)
        self._plans[shape_key] = (plan, capture_inputs)
        if previous is not None:
            previous[0].reset()

    def can_run(self, forward_batch, shape_key):
        self._check_worker()
        return shape_key in self._plans

    def replay(self, shape_key, static_forward_batch, **kwargs):
        self._check_worker()
        return self._plans[shape_key][0].replay()

    def replay_with_input_update(
        self, shape_key, seq_lens, attr_name=None, attr_type=None, cpu_update_input=None
    ):
        import torch

        self._check_worker()
        if cpu_update_input is None:
            if isinstance(attr_type, torch.Tensor):
                seq_lens = torch.as_tensor(seq_lens, dtype=torch.int32, device="cpu")
            cpu_update_input = [{attr_name: seq_lens}]
        plan, _ = self._plans[shape_key]
        plan.update(cpu_update_input=cpu_update_input)
        return plan.replay()

    def cleanup(self):
        if self._retain_if_failed(self):
            return
        for plan, _ in self._plans.values():
            plan.reset()
        self._plans.clear()
