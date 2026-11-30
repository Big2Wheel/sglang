"""CPU-only checks for the production WeLM PostMoE/RMSNorm launch wrapper."""

import ast
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
import unittest


ROOT = next(p for p in Path(__file__).resolve().parents if (p / "python/sglang").is_dir())
SOURCE = ROOT / "python/sglang/srt/layers/welmv4_npu_op.py"


@dataclass(frozen=True)
class FakeTensor:
    shape: tuple[int, ...]
    dtype: str
    device: object
    contiguous: bool = True

    @property
    def ndim(self):
        return len(self.shape)

    def is_contiguous(self):
        return self.contiguous


class KernelRecorder:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def execute(*args):
            self.calls.append((grid, args))

        return execute


class TestPostMoEInputRMSNormHost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.width = 2048
        tree = ast.parse(SOURCE.read_bytes(), filename=str(SOURCE))
        names = {
            "_welmv4_1d_grid",
            "fused_postmoe_input_rms_norm_npu",
            "_WELMV4_RMS_NORM_HIDDEN_SIZE",
            "_WELMV4_RMS_NORM_TWO_ROW_MIN",
            "_WELMV4_RMS_NORM_FOUR_ROW_MIN",
            "_WELMV4_RMS_NORM_TWO_ROWS",
            "_WELMV4_RMS_NORM_FOUR_ROWS",
        }
        nodes = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                nodes.append(node)
            elif isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name) and target.id in names:
                    nodes.append(node)
        if len(nodes) != len(names):
            raise RuntimeError("expected one AST definition for each wrapper dependency")
        cls.module_code = compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec")

    def setUp(self):
        self.device = SimpleNamespace(type="npu", index=0)
        self.recorder = KernelRecorder()
        self.allocations = []
        self.core_queries = []

        def empty_like(tensor):
            self.allocations.append(tensor)
            return replace(tensor)

        def vector_core_count(device):
            self.core_queries.append(device)
            return self.cores

        scope = {
            "torch": SimpleNamespace(
                Tensor=FakeTensor, device=object, empty_like=empty_like,
                bfloat16="bf16", float32="fp32", bool="bool",
            ),
            "triton": SimpleNamespace(cdiv=lambda x, y: (x + y - 1) // y),
            "_welm_postmoe_input_rms_norm_kernel_npu": self.recorder,
            "_welmv4_vector_core_count": vector_core_count,
        }
        self.cores = 56
        exec(self.module_code, scope)
        self.run_fused = scope["fused_postmoe_input_rms_norm_npu"]

    def operands(self, rows=4):
        shape = (rows, self.width)
        expert = FakeTensor(shape, "bf16", self.device)
        return [
            expert,
            replace(expert),
            FakeTensor((rows,), "bool", self.device),
            FakeTensor(shape, "fp32", self.device),
            FakeTensor((self.width,), "bf16", self.device),
        ]

    def test_positive_buckets_use_dynamic_vector_cores(self):
        buckets = [
            (1, 1), (2, 1), (3, 1), (4, 1), (8, 1), (16, 1), (32, 1),
            (39, 1), (40, 2), (63, 2), (64, 2), (65, 2), (127, 2),
            (223, 2), (224, 4), (225, 4), (257, 4), (1025, 4),
        ]
        for cores in (56, 64):
            self.cores = cores
            for rows, block in buckets:
                with self.subTest(cores=cores, rows=rows):
                    args = self.operands(rows)
                    self.run_fused(*args, 1e-5, residual_after_layernorm=False)
                    grid, kernel_args = self.recorder.calls[-1]
                    self.assertEqual(grid, (min(cores, (rows + block - 1) // block),))
                    self.assertEqual(kernel_args[-5:], (rows, self.width, 1e-5, False, block))
                    self.assertIs(self.core_queries[-1], self.device)

    def test_residual_modes_are_one_launch_and_two_distinct_outputs(self):
        for after in (False, True):
            with self.subTest(after=after):
                operands = self.operands()
                self.recorder.calls.clear()
                self.allocations.clear()
                out, res = self.run_fused(*operands, 1e-5, residual_after_layernorm=after)
                self.assertEqual(len(self.recorder.calls), 1)
                _, args = self.recorder.calls[0]
                for given, actual in zip(operands, args[:5], strict=True):
                    self.assertIs(given, actual)
                self.assertIs(args[5], out)
                self.assertIs(args[6], res)
                self.assertEqual((out.dtype, res.dtype), ("bf16", "fp32"))
                self.assertIs(args[-2], after)
                self.assertEqual(len(self.allocations), 2)
                self.assertIs(self.allocations[0], operands[0])
                self.assertIs(self.allocations[1], operands[3])
                self.assertIsNot(out, operands[0])
                self.assertIsNot(res, operands[3])

    def test_rejects_invalid_shape_type_stride_and_device_before_launch(self):
        other = SimpleNamespace(type="npu", index=1)
        cpu = SimpleNamespace(type="cpu", index=0)
        mutations = [
            (0, dict(shape=(4, 1024))),
            (0, dict(shape=(2048,))),
            (0, dict(shape=(0, 2048))),
            (0, dict(dtype="fp32")),
            (0, dict(device=cpu)),
            (0, dict(contiguous=False)),
            (1, dict(shape=(3, 2048))),
            (1, dict(dtype="fp32")),
            (1, dict(device=other)),
            (1, dict(contiguous=False)),
            (2, dict(shape=(4, 1))),
            (2, dict(dtype="int32")),
            (2, dict(device=other)),
            (2, dict(contiguous=False)),
            (3, dict(shape=(4, 1024))),
            (3, dict(dtype="bf16")),
            (3, dict(device=other)),
            (3, dict(contiguous=False)),
            (4, dict(shape=(1, 2048))),
            (4, dict(dtype="fp32")),
            (4, dict(device=other)),
            (4, dict(contiguous=False)),
        ]
        for index, edit in mutations:
            with self.subTest(operand=index, edit=edit):
                args = self.operands()
                args[index] = replace(args[index], **edit)
                with self.assertRaisesRegex(ValueError, "contiguous BF16/FP32 NPU rows"):
                    self.run_fused(*args, 1e-5, residual_after_layernorm=False)
        self.assertEqual(self.recorder.calls, [])
        self.assertEqual(self.allocations, [])
        self.assertEqual(self.core_queries, [])


if __name__ == "__main__":
    unittest.main()
