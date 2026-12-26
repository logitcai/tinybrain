"""Optional CUDA expert kernels. Import lazily; never required on CPU/MPS."""
from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit
def _tiles(X, W, Ends, Y, Pre, rows, cap, D: tl.constexpr, H: tl.constexpr,
           E: tl.constexpr, P: tl.constexpr, S0: tl.constexpr, S1: tl.constexpr,
           S2: tl.constexpr, FUSE: tl.constexpr, LOAD: tl.constexpr,
           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    ids = tl.arange(0, P)
    ends = tl.load(Ends + ids, ids < E, 0)
    cols = tl.cdiv(H, BN)
    # Segment e owns [floor(start/BM)+e, floor(stop/BM)+e+1).
    # Empty/tail tiles never store. A CTA can service multiple experts.
    for job in tl.range(tl.program_id(0), (rows // BM + E) * cols, tl.num_programs(0)):
        tile = job // cols
        e = tl.sum(((ids < E) & (tile >= ends // BM + ids + 1)).to(tl.int32), 0)
        start = tl.load(Ends + e - 1, e > 0, 0)
        stop = tl.load(Ends + e)
        first = start + (tile - start // BM - e) * BM
        if first < stop:
            m = first + tl.arange(0, BM)
            n = job % cols * BN + tl.arange(0, BN)
            i = m.to(tl.int64)[:, None]
            j = n.to(tl.int64)[None, :]
            base = W + e.to(tl.int64) * S0
            acc = tl.full((BM, BN), 0, tl.float32)
            for block in range(tl.cdiv(D, BK)):
                k = block * BK + tl.arange(0, BK)
                a = tl.load(X + i * D + k[None, :],
                            (m[:, None] < stop) & (k[None, :] < D), 0)
                b = tl.load(base + k[:, None] * S2 + j * S1,
                            (k[:, None] < D) & (n[None, :] < H), 0)
                acc = tl.dot(a, b, acc, input_precision="ieee")
            mask = (m[:, None] < stop) & (n[None, :] < H)
            off = i * H + j
            if FUSE:
                # Round before activation, just as the ordinary projection would.
                pre = acc.to(X.dtype.element_ty)
                tl.store(Pre + off, pre, mask)
                val = tl.maximum(pre.to(tl.float32), 0., propagate_nan=tl.PropagateNan.ALL)
                if cap > 0:
                    val = tl.minimum(val, tl.full((), cap, tl.float32).to(X.dtype.element_ty).to(tl.float32), propagate_nan=tl.PropagateNan.ALL)
                tl.store(Y + off, val * val, mask)
            else:
                tl.store(Y + off, acc, mask)


@lru_cache(None)
def _tuner(device):
    configs = [triton.Config(dict(BM=m, BN=n, BK=k), num_warps=w, num_stages=s)
               for m, n, k, w, s in [(16, 64, 32, 2, 2), (32, 64, 32, 4, 2),
                                      (64, 64, 32, 4, 2), (64, 128, 32, 4, 3)]]
    return triton.autotune(configs=configs,
                           key=['D', 'H', 'E', 'S1', 'S2', 'FUSE', 'LOAD'])(_tiles)


def persistent(x, w, ends, cap=None):
    rows, d = x.shape
    e, h, _ = w.shape
    y = x.new_empty((rows, h))
    pre = torch.empty_like(y) if cap is not None else None
    if rows:
        with torch.cuda.device(x.device):
            sms = torch.cuda.get_device_properties(x.device).multi_processor_count
            load = triton.next_power_of_2(triton.cdiv(rows, e))

            def grid(meta):
                jobs = (rows // meta['BM'] + e) * triton.cdiv(h, meta['BN'])
                return (min(sms * 2, jobs),)

            _tuner(x.device)[grid](x.contiguous(), w, ends, y, pre if pre is not None else y, rows,
                                   float(cap or 0), d, h, e, triton.next_power_of_2(e),
                                   *w.stride(), cap is not None, load)
    return (y, pre) if cap is not None else y


@triton.jit
def _rank(Ids, Rank, Hist, L, E: tl.constexpr, B: tl.constexpr):
    block = tl.program_id(0)
    i = block * B + tl.arange(0, B)
    ids = tl.load(Ids + i, i < L, -1)
    cols = tl.arange(0, E)
    hot = (ids[:, None] == cols[None, :]).to(tl.int32)
    prefix = tl.cumsum(hot, 0)
    tl.store(Rank + i, tl.sum(prefix * hot, 1) - 1, i < L)
    tl.store(Hist + cols * tl.num_programs(0) + block, tl.sum(hot, 0))


@triton.jit
def _place(Ids, Rank, Stops, Order, Inverse, L, B: tl.constexpr):
    block = tl.program_id(0)
    i = block * B + tl.arange(0, B)
    ids = tl.load(Ids + i, i < L, 0)
    cell = ids * tl.num_programs(0) + block
    base = tl.load(Stops + cell - 1, cell > 0, 0)
    dest = base + tl.load(Rank + i, i < L, 0)
    tl.store(Order + dest, i, i < L)
    tl.store(Inverse + i, dest, i < L)


def counting(ids, e):
    # Stable counting sort. Prefix sum order is expert first, then block.
    b = 128
    l = ids.numel()
    blocks = triton.cdiv(l, b)
    width = triton.next_power_of_2(e)
    hist = ids.new_empty((width, blocks), dtype=torch.int32)
    rank = ids.new_empty(l, dtype=torch.int32)
    order = torch.empty_like(ids)
    inverse = torch.empty_like(ids)
    with torch.cuda.device(ids.device):
        _rank[(blocks,)](ids, rank, hist, l, width, b)
        stops = hist.flatten().cumsum(0, dtype=torch.int32)
        _place[(blocks,)](ids, rank, stops, order, inverse, l, b)
    return order, inverse, hist[:e].sum(1, dtype=torch.int32)


def aligned_rows(ends, rows, alignment):
    # Pad each segment without copying counts to the host.
    counts = ends.diff(prepend=ends.new_zeros(1))
    padded = ((counts + alignment - 1) // alignment) * alignment
    offsets = (padded - counts).cumsum(0)
    idx = torch.arange(rows, device=ends.device, dtype=torch.int32)
    owner = torch.searchsorted(ends, idx, right=True)
    return idx + offsets[owner] - (padded - counts)[owner], owner


def deep_project(x, w, ends):
    import deep_gemm as dg
    rows, d = x.shape
    e, h, _ = w.shape
    align = dg.get_mk_alignment_for_contiguous_layout()
    total = triton.cdiv(rows + e * (align - 1), align) * align
    pos, owner = aligned_rows(ends, rows, align)
    layout = ends.new_full((total,), -1)
    layout.index_copy_(0, pos, owner.int())
    buf = x.new_zeros((total, d))
    buf.index_copy_(0, pos, x)
    result = x.new_empty((total, h))
    dg.m_grouped_bf16_gemm_nt_contiguous(buf, w.contiguous(), result, layout)
    return result.index_select(0, pos)
