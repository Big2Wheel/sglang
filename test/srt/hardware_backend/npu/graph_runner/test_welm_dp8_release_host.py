"""CPU checks of the DP8 launch contract and Triton row launch geometry."""

import ast
import os
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[5]
SRT = ROOT / "python/sglang/srt"
LAUNCHER = ROOT / "benchmark/welmv4_decode_only/run_dp8.sh"


def load_function(relative, name, namespace=None):
    path = SRT / relative
    original = ast.parse(path.read_bytes())
    function = next(node for node in original.body if getattr(node, "name", None) == name)
    code = compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec")
    ns = dict(namespace or {})
    exec(code, ns)
    return ns[name]


class TestDP8ReleaseHost(unittest.TestCase):
    def test_kv_vector_grid_partitions_all_rows_on_both_topologies(self):
        program_count = load_function(
            "hardware_backend/npu/attention/welm_decode_kv_prologue.py",
            "_decode_kv_programs",
        )
        for vectors in (56, 64):
            for batch in (1, 2, 3, 4, 8, 16, 32, vectors, vectors + 1, 64, 127):
                with self.subTest(vectors=vectors, batch=batch):
                    programs = program_count(batch, vectors)
                    self.assertEqual(programs, min(batch, vectors))
                    covered = [row for p in range(programs) for row in range(p, batch, programs)]
                    self.assertEqual(sorted(covered), list(range(batch)))
        for bad in ((0, 56), (8, 0), (-1, 64)):
            with self.assertRaises(ValueError):
                program_count(*bad)

    def test_post_moe_uses_single_row_kernel_or_general_row_grid(self):
        class Tensor:
            device = "npu"

            def __init__(self, shape, dtype):
                self.shape, self.dtype = shape, dtype

            def dim(self):
                return len(self.shape)

            def is_contiguous(self):
                return True

        calls = []

        class Launcher:
            def __init__(self, name):
                self.name = name

            def __getitem__(self, grid):
                return lambda *args: calls.append((self.name, grid))

        merge = load_function("models/welmv4_post_moe.py", "merge_and_mask", {
            "torch": SimpleNamespace(bfloat16="bf16", bool="bool"),
            "triton": SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b),
            "_welm_postmoe_add_mask": Launcher("single"),
            "_welm_postmoe_add_mask_rows": Launcher("multi"),
        })
        for rows in (1, 2, 3, 4, 8, 16, 32, 64, 127):
            expert = Tensor((rows, 1025), "bf16")
            merge(expert, expert, Tensor((rows,), "bool"), batched=True)
            self.assertEqual(calls[-1], ("single" if rows == 1 else "multi", (rows * 3,)))
        with self.assertRaises(RuntimeError):
            merge(expert, expert, Tensor((rows,), "bool"))

    @staticmethod
    def launch(backend="megakernel-native", **overrides):
        clean = {k: v for k, v in os.environ.items() if k in ("PATH", "LANG")}
        return subprocess.run(["bash", str(LAUNCHER), backend, "--dry-run"],
                              env=clean | {"WELM_MODEL": "/fake"} | overrides,
                              capture_output=True, text=True, check=False)

    def test_launcher_defaults_and_variable_buckets(self):
        default = self.launch()
        self.assertEqual(default.returncode, 0, default.stderr)
        self.assertIn("WELM_MK_DECODE_OPT=1", default.stdout)
        self.assertIn("--cuda-graph-max-bs-decode 8 --cuda-graph-bs-decode 1 2 4 8 ", default.stdout)
        self.assertIn("--max-running-requests 64 ", default.stdout)
        for largest in (16, 32, 64, 127):
            with self.subTest(largest=largest):
                result = self.launch(WELM_CAPTURE_BS=f"1 3 {largest}", WELM_MK_DECODE_OPT="0")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"--cuda-graph-max-bs-decode {largest} ", result.stdout)
                self.assertIn(f"--max-running-requests {largest * 8} ", result.stdout)
                self.assertIn(f"SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK={largest} ", result.stdout)
                self.assertIn("WELM_MK_DECODE_OPT=0 ", result.stdout)

    def test_launcher_rejects_bad_geometry_but_native_ignores_opt(self):
        for bad in ({"WELM_CAPTURE_BS": value} for value in ("", "0", "1 1", "1 128", "2/-4")):
            self.assertNotEqual(self.launch(**bad).returncode, 0, bad)
        for bad in ({"WELM_MAX_RUNNING_REQUESTS": "7"}, {"WELM_MAX_RUNNING_REQUESTS": "72"},
                    {"SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "4"},
                    {"WELM_MK_DECODE_OPT": "probe"}):
            self.assertNotEqual(self.launch(**bad).returncode, 0, bad)
        native = self.launch("native", WELM_MK_DECODE_OPT="probe")
        self.assertEqual(native.returncode, 0, native.stderr)
        self.assertNotIn("WELM_MK_DECODE_OPT", native.stdout)
        self.assertIn("--model-execution-backend native", native.stdout)


if __name__ == "__main__":
    unittest.main()
