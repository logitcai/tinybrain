"""Run from repository root with python -m benchmarks.moe_dispatch."""

import argparse
import time

import torch

from lm.layers.experts import dispatch
from training.segments import BACKEND, fused_linear, route_slots


def reference(x, ids, gates, wi, wo, cap):
    rows = []
    for slot in range(ids.size(1)):
        out = torch.zeros_like(x)
        for e in range(len(wi)):
            idx = torch.where(ids[:, slot] == e)[0]
            act = (x[idx] @ wi[e].T).relu()
            act = act.clamp_max(cap) if cap else act
            out = out.index_copy(0, idx, act.square() @ wo[e].T)
        rows.append(out)
    return (torch.stack(rows, 1) * gates.to(x.dtype).unsqueeze(-1)).sum(1)


def verify(device, dtype):
    torch.manual_seed(14)
    for n, cap in [(1, 0.0), (139, 1.5), (256, 0.0)]:
        e, d, h = 7, 128, 128
        ids = torch.rand(n, e - 2, device=device).topk(3).indices
        ids[: n // 2, 0] = 0  # concentrated loads and repeated slots
        order, inv, counts = route_slots(ids.flatten(), e)
        assert torch.equal(order, ids.flatten().argsort(stable=True))
        assert torch.equal(inv[order], torch.arange(ids.numel(), device=device))
        assert torch.equal(counts.long(), torch.bincount(ids.flatten(), minlength=e))

        def rand(*shape):
            return (torch.randn(*shape, device=device, dtype=dtype) * 0.12).requires_grad_()

        x, wi, wo = rand(n, d), rand(e, h, d), rand(e, d, h)
        gates = torch.rand(n, 3, device=device, requires_grad=True)
        a = dispatch(x, ids, gates, wi, wo, cap)[0]
        b = reference(x, ids, gates, wi, wo, cap)
        g = torch.randn_like(a)
        params = (x, wi, wo, gates)
        da = torch.autograd.grad(a, params, g)
        db = torch.autograd.grad(b, params, g)
        for actual, expected in zip((a, *da), (b, *db)):
            torch.testing.assert_close(
                actual,
                expected,
                atol=0.025 if dtype == torch.bfloat16 else 1e-5,
                rtol=0.04 if dtype == torch.bfloat16 else 1e-4,
            )
    # Independently exercise fused autograd, including a zero-size expert and cap equality.
    if device == "cpu" or BACKEND == "fast":
        x = torch.tensor([[0.0, 1.0], [-1.0, 2.0]], device=device, requires_grad=True)
        w = torch.eye(2, device=device).repeat(3, 1, 1).requires_grad_()
        ends = torch.tensor([1, 1, 2], device=device, dtype=torch.int32)
        a = fused_linear(x, w, ends, 1.0)
        b = torch.cat((x[:1] @ w[0].T, x[1:] @ w[2].T)).relu().clamp_max(1.0).square()
        torch.testing.assert_close(a, b)
        for ga, gb in zip(torch.autograd.grad(a.sum(), (x, w)), torch.autograd.grad(b.sum(), (x, w))):
            torch.testing.assert_close(ga, gb)
    print("dispatch forward and gradients OK", device, dtype, BACKEND)


def bench(tokens, steps):
    torch.manual_seed(123)

    def param(*shape):
        return (torch.randn(*shape, dtype=torch.bfloat16, device="cuda") * 0.04).requires_grad_()

    x = param(tokens, 512)
    wi, wo = param(64, 576, 512), param(64, 512, 576)
    ids = torch.rand(tokens, 64, device="cuda").topk(3).indices
    gates = torch.rand(tokens, 3, device="cuda").softmax(-1).requires_grad_()
    dy = torch.randn_like(x)

    def step():
        out, _ = dispatch(x, ids, gates, wi, wo, 0.0)
        torch.autograd.grad(out, (x, wi, wo, gates), dy)

    for _ in range(10):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(steps):
        step()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    print(
        torch.cuda.get_device_name(),
        BACKEND,
        tokens,
        "tokens/microbatch",
        round(tokens * steps / seconds),
        "dispatch tokens/s",
        round(torch.cuda.max_memory_allocated() / 2**20),
        "MiB peak allocated",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    verify("cpu", torch.float32)
    if torch.cuda.is_available() and not args.cpu:
        verify("cuda", torch.bfloat16)
        bench(args.tokens, args.steps)
