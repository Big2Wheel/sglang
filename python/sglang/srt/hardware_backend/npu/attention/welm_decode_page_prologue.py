"""Fixed-size device metadata prologue for WeLMV4 MegaKernel Decode."""

import torch
import triton
import triton.language as tl

from .welm_verify_metadata import _floor_page


@triton.jit
def _welm_decode_page_prologue(
    Req, ReqID, SeqLen, FullWrite, SWAMap, OutFull, OutSWA, OutWrite, QUsed, KVUsed,
    Width: tl.constexpr, ReqStride: tl.constexpr, Context: tl.constexpr,
    MapSize: tl.constexpr, Page: tl.constexpr, Block: tl.constexpr,
):
    part = tl.program_id(0)
    col = part * Block + tl.arange(0, Block)
    token = col * Page
    length = tl.load(SeqLen)
    active = length > 0
    valid = (col < Width) & (token < Context) & (token < length) & active
    req = tl.load(ReqID).to(tl.int64)
    full = tl.load(Req + req * ReqStride + token, valid, 0)
    swa_loc = tl.load(SWAMap + tl.where(full < 0, full + MapSize, full), valid, 0)
    tl.store(OutFull + col, _floor_page(full, Page), col < Width)
    tl.store(OutSWA + col, _floor_page(swa_loc, Page), col < Width)
    first = part == 0
    full_write_loc = tl.load(FullWrite, mask=first & active, other=0)
    idx = tl.where(full_write_loc < 0, full_write_loc + MapSize, full_write_loc)
    slot = tl.load(SWAMap + idx, mask=first & active, other=0)
    tl.store(OutWrite, slot, mask=first)
    tl.store(QUsed, active.to(tl.int32), mask=first)
    tl.store(KVUsed, tl.where(active, length, 0), mask=first)


def prepare_page_prologue(req, ids, seq, slot, mapping, full, swa, out_slot, q_used, kv_used, page):
    if (
        full.ndim != 2 or full.shape[0] != 1 or full.shape != swa.shape
        or req.ndim != 2 or req.stride(1) != 1
        or any(x.numel() != 1 for x in (ids, seq, slot, out_slot, q_used, kv_used))
        or any(not x.is_contiguous() for x in (mapping, full, swa, out_slot, q_used, kv_used))
    ):
        raise RuntimeError("Fused WeLM Decode page prologue expects the fixed single-row layout")
    width = full.shape[1]
    block = 128
    _welm_decode_page_prologue[(triton.cdiv(width, block),)](
        req, ids, seq, slot, mapping, full, swa, out_slot, q_used, kv_used,
        width, req.stride(0), req.shape[1], mapping.numel(), page, block,
    )


@triton.jit
def _gather_batched_page_tile(
    Req, ReqID, SeqLen, SWAMap, OutFull, OutSWA, tile,
    Width: tl.constexpr, ReqStride: tl.constexpr, ReqRows: tl.constexpr,
    Context: tl.constexpr, MapSize: tl.constexpr, Page: tl.constexpr,
    FullStride: tl.constexpr, SWAStride: tl.constexpr,
    Parts: tl.constexpr, Block: tl.constexpr,
):
    row = tile // Parts
    col = (tile % Parts) * Block + tl.arange(0, Block)
    token = col.to(tl.int64) * Page
    length = tl.load(SeqLen + row)
    valid = (col < Width) & (token < Context) & (token < length)
    req = tl.load(ReqID + row, mask=length > 0, other=0).to(tl.int64)
    req = tl.where(req < 0, req + ReqRows, req)
    req_valid = (req >= 0) & (req < ReqRows)
    offset = tl.where(req_valid, req, 0) * ReqStride + tl.where(valid, token, 0)
    full = tl.load(Req + offset, mask=valid & req_valid, other=0).to(tl.int64)
    idx = tl.where(full < 0, full + MapSize, full)
    mapped = (idx >= 0) & (idx < MapSize)
    swa = tl.load(
        SWAMap + tl.where(mapped, idx, 0), mask=valid & req_valid & mapped, other=0
    ).to(tl.int64)
    tl.store(OutFull + row * FullStride + col, _floor_page(full, Page), col < Width)
    tl.store(OutSWA + row * SWAStride + col, _floor_page(swa, Page), col < Width)


@triton.jit
def _welm_batched_decode_page_prologue(
    Req, ReqID, SeqLen, FullWrite, SWAMap, Dummy,
    OutFull, OutSWA, FullSlot, SWASlot, QUsed, KVUsed,
    Batch: tl.constexpr, Width: tl.constexpr, ReqStride: tl.constexpr,
    ReqRows: tl.constexpr, Context: tl.constexpr, MapSize: tl.constexpr,
    Page: tl.constexpr, FullStride: tl.constexpr, SWAStride: tl.constexpr,
    Parts: tl.constexpr, Block: tl.constexpr, ScalarBlock: tl.constexpr,
    TableWorkers: tl.constexpr,
):
    worker = tl.program_id(0)
    if worker < TableWorkers:
        if TableWorkers == Batch * Parts:
            _gather_batched_page_tile(
                Req, ReqID, SeqLen, SWAMap, OutFull, OutSWA, worker,
                Width, ReqStride, ReqRows, Context, MapSize, Page,
                FullStride, SWAStride, Parts, Block,
            )
        else:
            for tile in tl.range(worker, Batch * Parts, TableWorkers):
                _gather_batched_page_tile(
                    Req, ReqID, SeqLen, SWAMap, OutFull, OutSWA, tile,
                    Width, ReqStride, ReqRows, Context, MapSize, Page,
                    FullStride, SWAStride, Parts, Block,
                )
    else:
        # A single program owns the four short output vectors so independent
        # page tiles never store to different words of the same scalar cache line.
        lanes = tl.arange(0, ScalarBlock)
        in_batch = lanes < Batch
        seq = tl.load(SeqLen + lanes, in_batch, 0)
        active = in_batch & (seq > 0)
        live_slot = tl.load(FullWrite + lanes, active, 0).to(tl.int64)
        dummy_slot = tl.load(Dummy + lanes, in_batch, 0)
        write_idx = tl.where(live_slot < 0, live_slot + MapSize, live_slot)
        safe = (write_idx >= 0) & (write_idx < MapSize)
        swa_live_slot = tl.load(
            SWAMap + tl.where(safe, write_idx, 0), active & safe, 0
        )
        tl.store(FullSlot + lanes, tl.where(active, live_slot, dummy_slot), in_batch)
        tl.store(SWASlot + lanes, tl.where(active, swa_live_slot, dummy_slot), in_batch)
        tl.store(QUsed + lanes, active.to(tl.int32), in_batch)
        tl.store(KVUsed + lanes, tl.where(active, seq, 0), in_batch)


def _page_table_workers(tiles, vectors, aligned):
    if tiles < 1 or vectors < 2:
        raise ValueError("Batched WeLM page prologue requires page tiles and two Vector cores")
    # Without aligned output rows adjacent programs might share a cache line.
    return min(tiles, vectors - 1) if aligned else 1


def prepare_batched_page_prologue(
    req, ids, seq, slot, mapping, full, swa, full_slot, swa_slot, q_used, kv_used,
    page, *, dummy_slots,
):
    """Populate fixed Full/SWA page tables and the four fixed per-row vectors."""
    batch = seq.shape[0] if seq.ndim == 1 else 0
    tables = (full, swa)
    vectors = (ids, seq, slot, dummy_slots, full_slot, swa_slot, q_used, kv_used)
    operands = (mapping, *tables, *vectors)
    integer = (torch.int32, torch.int64)
    if (
        type(page) is not int
        or not 0 < batch < page
        or any(t is None for t in operands)
        or req.device.type != "npu"
        or any(t.device != req.device for t in operands)
        or req.ndim != 2
        or min(req.shape) < 1
        or req.stride(1) != 1
        or req.stride(0) < req.shape[1]
        or req.dtype not in integer
        or mapping.ndim != 1
        or mapping.numel() < 1
        or not mapping.is_contiguous()
        or mapping.dtype not in integer
        or any(
            t.ndim != 2
            or t.shape[0] != batch
            or t.shape[1] < 1
            or t.stride(1) != 1
            or t.stride(0) < t.shape[1]
            or t.dtype != torch.int32
            for t in tables
        )
        or full.shape != swa.shape
        or any(t.shape != (batch,) or not t.is_contiguous() for t in vectors)
        or any(t.dtype not in integer for t in (ids, seq))
        or any(t.dtype != torch.int32 for t in vectors[2:])
    ):
        raise ValueError("Invalid fixed WeLM multi-row page prologue tensor layout")

    from megakernel.ops._device import get_device_properties

    _, vector_cores = get_device_properties()
    width = full.shape[1]
    block = 128
    parts = triton.cdiv(width, block)
    aligned = all(
        t.data_ptr() % 64 == 0 and t.stride(0) * t.element_size() % 64 == 0
        for t in tables
    )
    workers = _page_table_workers(batch * parts, vector_cores, aligned)
    _welm_batched_decode_page_prologue[(workers + 1,)](
        req, ids, seq, slot, mapping, dummy_slots,
        full, swa, full_slot, swa_slot, q_used, kv_used,
        batch, width, req.stride(0), req.shape[0], req.shape[1], mapping.numel(),
        page, full.stride(0), swa.stride(0), parts, block,
        triton.next_power_of_2(batch), workers,
    )
