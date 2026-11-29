"""Host checks for WeLM fixed Decode page metadata launch/route geometry."""

import ast
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ATTN = (
    Path(__file__).resolve().parents[5]
    / "python/sglang/srt/hardware_backend/npu/attention"
)


def load_function(filename, name, namespace, *, owner=None):
    path = ATTN / filename
    tree = ast.parse(path.read_bytes())
    body = tree.body
    if owner:
        body = next(node.body for node in body if getattr(node, "name", "") == owner)
    func = next(node for node in body if getattr(node, "name", "") == name)
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


@dataclass(frozen=True)
class Device:
    type: str = "npu"
    index: int = 0


@dataclass
class Tensor:
    shape: tuple
    strides: tuple
    dtype: str = "i32"
    address: int = 0x1000
    device: Device = Device()

    @property
    def ndim(self):
        return len(self.shape)

    def stride(self, dim):
        return self.strides[dim]

    def numel(self):
        return self.shape[0]

    def is_contiguous(self):
        return self.strides == (1,)

    def data_ptr(self):
        return self.address

    def element_size(self):
        return 4 if self.dtype == "i32" else 8

    def __gt__(self, _):
        return "row mask"


class TestWelmBatchedPagePrologue(unittest.TestCase):
    def setUp(self):
        self.calls = []
        case = self

        class Launcher:
            def __getitem__(self, grid):
                return lambda *args: case.calls.append((grid, args))

        namespace = {
            "torch": SimpleNamespace(int32="i32", int64="i64"),
            "triton": SimpleNamespace(
                cdiv=lambda n, d: (n + d - 1) // d,
                next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
            ),
            "_welm_batched_decode_page_prologue": Launcher(),
        }
        name = "welm_decode_page_prologue.py"
        self.workers = load_function(name, "_page_table_workers", namespace)
        self.wrap = load_function(name, "prepare_batched_page_prologue", namespace)
        self.geometry = 56
        bind = patch.dict(
            sys.modules,
            {
                "megakernel.ops._device": SimpleNamespace(
                    get_device_properties=lambda: (self.geometry // 2, self.geometry)
                )
            },
        )
        bind.start()
        self.addCleanup(bind.stop)

    @staticmethod
    def inputs(batch, width, full_stride, swa_stride):
        row = lambda dtype="i32": Tensor((batch,), (1,), dtype)
        read = (
            Tensor((514, 18450), (18560, 1)),
            row("i64"),
            row("i64"),
            row(),
            Tensor((10001,), (1,), "i64"),
        )
        return [
            *read,
            Tensor((batch, width), (full_stride, 1)),
            Tensor((batch, width), (swa_stride, 1), address=0x4000),
            row(),
            row(),
            row(),
            row(),
        ], row()

    def test_bind_fixed_output_addresses_and_independent_strides(self):
        for batch, width, full_stride, swa_stride, workers in (
            (1, 1, 16, 32, 1),
            (3, 129, 144, 160, 6),
            (32, 144, 144, 160, 55),
            (32, 145, 145, 160, 1),  # Split row cache lines require serial writes.
        ):
            with self.subTest(batch=batch, width=width):
                tensors, dummy = self.inputs(batch, width, full_stride, swa_stride)
                self.wrap(*tensors, 128, dummy_slots=dummy)
                grid, args = self.calls[-1]
                self.assertEqual(grid, (workers + 1,))
                self.assertEqual(args[:5], tuple(tensors[:5]))
                self.assertIs(args[5], dummy)
                self.assertEqual(args[6:12], tuple(tensors[5:]))
                self.assertEqual(args[12:21], (
                    batch, width, 18560, 514, 18450, 10001, 128, full_stride, swa_stride
                ))
                self.assertEqual(args[-1], workers)

    def test_capped_workers_cover_each_tile_once(self):
        for vector_count in (56, 64):
            for tiles in (1, 13, 56, 77, 127 * 3):
                worker_count = self.workers(tiles, vector_count, True)
                self.assertEqual(worker_count, min(tiles, vector_count - 1))
                covered = [
                    tile
                    for worker in range(worker_count)
                    for tile in range(worker, tiles, worker_count)
                ]
                self.assertEqual(sorted(covered), list(range(tiles)))
        self.assertEqual(self.workers(100, 56, False), 1)
        for tile_count, vector_count in ((1, 1), (0, 56)):
            with self.assertRaises(ValueError):
                self.workers(tile_count, vector_count, True)

    def test_invalid_inputs_are_rejected_before_launch(self):
        for field, replacement in (
            (0, Tensor((16, 20), (1, 16))),
            (1, Tensor((3,), (2,), "i64")),
            (3, Tensor((3,), (1,), "i64")),
            (4, Tensor((10001,), (1,), "i64", device=Device(index=1))),
            (5, Tensor((3, 129), (128, 1))),
            (6, Tensor((3, 128), (144, 1))),
            (7, None),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(
                ValueError, "Invalid fixed WeLM"
            ):
                tensors, dummy = self.inputs(3, 129, 144, 160)
                tensors[field] = replacement
                self.wrap(*tensors, 128, dummy_slots=dummy)
        for page in (0, 3, 128.0):
            with self.subTest(page=page), self.assertRaises(ValueError):
                tensors, dummy = self.inputs(3, 129, 144, 160)
                self.wrap(*tensors, page, dummy_slots=dummy)
        self.assertEqual(self.calls, [])

    def test_only_captured_dp8_multirow_uses_new_wrapper(self):
        def record(name):
            return lambda *args, **kw: self.calls.append((name, args, kw))

        def legacy(*args):
            self.calls.append(("legacy", args, {}))
            raise StopIteration

        update = load_function(
            "ascend_backend.py",
            "_prepare_welm_decode_metadata_device",
            {"__package__": "fake_attention", "ForwardBatch": object},
            owner="AscendAttnBackend",
        )
        module = SimpleNamespace(
            prepare_page_prologue=record("single"),
            prepare_batched_page_prologue=record("batched"),
        )
        with patch.dict(sys.modules, {"fake_attention.welm_decode_page_prologue": module}):
            for batch, fast_path, optimized, expected in (
                (1, True, False, "single"),
                (1, True, True, "single"),
                (3, True, False, "legacy"),
                (3, False, True, "legacy"),
                (3, True, True, "batched"),
            ):
                tensors, dummy = self.inputs(batch, 129, 144, 160)
                req, ids, seq, slot, mapping, full, swa, out_full, out_swa, q, kv = tensors
                metadata = SimpleNamespace(
                    welm_dp8_kv_write_layers={0, 1} if optimized else (),
                    block_tables=full,
                    block_tables_swa=swa,
                    welm_mk_full_out_cache_loc=out_full,
                    swa_out_cache_loc=out_swa,
                    welm_flash_seqused_q=q,
                    welm_flash_seqused_kv=kv,
                )
                backend = SimpleNamespace(
                    forward_metadata=metadata,
                    _use_welm_mk_decode_fast_path=lambda: fast_path,
                    _prepare_welm_graph_page_tables_device=legacy,
                    req_to_token=req,
                    full_to_swa_index_mapping=mapping,
                    page_size=128,
                    graph_metadata={
                        "welm_mk_decode_dummy_slots": tuple(range(1, 128)),
                        "welm_decode_page_starts": None,
                        "welm_decode_page_in_bounds": None,
                    },
                )
                fb = SimpleNamespace(req_pool_indices=ids, seq_lens=seq, out_cache_loc=slot)
                try:
                    update(backend, fb)
                except StopIteration:
                    self.assertEqual(expected, "legacy")
                self.assertEqual(self.calls[-1][0], expected)
                if expected == "batched":
                    self.assertEqual(self.calls[-1][2], {"dummy_slots": (1, 2, 3)})
