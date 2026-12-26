"""Run with TRITON_INTERPRET=1 python -m benchmarks.check_moe_interpreter."""

import os

if os.environ.get("TRITON_INTERPRET") != "1":
    raise RuntimeError("Set TRITON_INTERPRET=1 before launching Python")
import torch
from training.moe_fast import _tiles, _rank, _place

torch.manual_seed(42)
for n in (1, 128, 395):
    ids = torch.randint(0, 63, (n,))
    hist = torch.empty(64, (n + 127) // 128, dtype=torch.int32)
    rank = torch.empty(n, dtype=torch.int32)
    order = torch.empty_like(ids)
    inv = torch.empty_like(ids)
    _rank[(hist.shape[1],)](ids, rank, hist, n, 64, 128)
    _place[(hist.shape[1],)](ids, rank, hist.flatten().cumsum(0, dtype=torch.int32), order, inv, n, 128)
    assert torch.equal(order, ids.argsort(stable=True)) and torch.equal(inv[order], torch.arange(n))
    print("route", n)
ends = torch.tensor([0, 7, 7, 74, 76], dtype=torch.int32)
for fuse in [False, True]:
    for flip in [False, True]:
        x = torch.randn(76, 39)
        w = torch.randn(5, 39, 65).mT if flip else torch.randn(5, 65, 39)
        y = torch.empty(76, 65)
        pre = torch.empty_like(y)
        _tiles[(3,)](x, w, ends, y, pre, 76, 1.5, 39, 65, 5, 8, *w.stride(), fuse, 16, 32, 64, 32)
        ref = torch.cat([a @ b.T for a, b in zip(x.split([0, 7, 0, 67, 2]), w)])
        if fuse:
            torch.testing.assert_close(pre, ref)
            ref = ref.relu().clamp_max(1.5).square()
        torch.testing.assert_close(y, ref)
        print("mm", fuse, flip)

from training.moe_fast import aligned_rows

for alignment in (8, 64, 128):
    pos, owner = aligned_rows(ends, 76, alignment)
    base = 0
    for expert, size in enumerate([0, 7, 0, 67, 2]):
        assert pos[owner == expert].tolist() == list(range(base, base + size))
        base += (size + alignment - 1) // alignment * alignment
print("aligned rows OK")
