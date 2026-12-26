"""分段 GEMM 的算子边界。设备实现可以读分段；编译器只需要固定的输出形状。"""
import os

import torch

# Select before import so torch.compile sees a constant dispatch path.
BACKEND = os.environ.get("TINYBRAIN_MOE", "baseline")
if BACKEND not in ("baseline", "persistent", "fast", "deepgemm"):
    raise ValueError("TINYBRAIN_MOE must be baseline, persistent, fast or deepgemm")



def _sizes(ends):
    stops = ends.tolist()
    return [stop - start for start, stop in zip([0, *stops], stops)]


@torch.library.custom_op("tinybrain::expert_linear", mutates_args=())
def _linear(x: torch.Tensor, w: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
    if x.is_cuda:
        if BACKEND != "baseline" and x.dtype in (torch.float32, torch.bfloat16, torch.float16):
            from .moe_fast import persistent, deep_project
            if BACKEND == "deepgemm":
                if torch.cuda.get_device_capability(x.device) not in ((9, 0), (10, 0)) or x.dtype != torch.bfloat16:
                    raise RuntimeError("DeepGEMM needs BF16 SM90/100. Use TINYBRAIN_MOE=fast on RTX.")
                with torch.cuda.device(x.device):
                    return deep_project(x, w, ends)
            return persistent(x, w, ends)
        from .grouped import project
        return project(x, w, ends)
    return torch.cat([part @ weight.T for part, weight in zip(x.split(_sizes(ends)), w.unbind())])


@_linear.register_fake
def _(x, w, ends):
    return x.new_empty((x.size(0), w.size(1)))


@torch.library.custom_op("tinybrain::expert_dw", mutates_args=())
def _dw(g: torch.Tensor, x: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
    if x.is_cuda:
        from .grouped import weight_grad
        return weight_grad(g, x, ends)
    sizes = _sizes(ends)
    return torch.stack([dy.T @ part for dy, part in zip(g.split(sizes), x.split(sizes))])


@_dw.register_fake
def _(g, x, ends):
    return x.new_empty((ends.numel(), g.size(1), x.size(1)))


def _save(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _backward(ctx, grad):
    x, w, ends = ctx.saved_tensors
    grad = grad.to(w.dtype)
    return _linear(grad, w.mT, ends), _dw(grad, x, ends), None


_linear.register_autograd(_backward, setup_context=_save)


def linear(x, w, ends):
    if x.is_cuda and x.dtype == torch.float64:
        # tl.dot 不支持双精度。诊断时用设备上的掩码选行，避免读回边界。
        rows = torch.arange(x.size(0), device=x.device, dtype=ends.dtype)
        owner = torch.searchsorted(ends, rows, right=True)
        y = x.new_zeros((x.size(0), w.size(1)))
        for i, weight in enumerate(w.unbind()):
            y = torch.where((owner == i)[:, None], x @ weight.T, y)
        return y
    # square 在 CUDA 自动混合精度下可返回 FP32，两次投影都在这里恢复 GEMM 精度。
    device = x.device.type
    dtype = x.dtype
    if dtype != torch.float64 and torch.is_autocast_enabled(device):
        dtype = torch.get_autocast_dtype(device)
    return _linear(x.to(dtype), w.to(dtype), ends)


@torch.library.custom_op("tinybrain::route_slots", mutates_args=())
def route_slots(ids: torch.Tensor, e: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if ids.is_cuda and e <= 64 and 0 < ids.numel() < 2**31:
        from .moe_fast import counting
        return counting(ids.contiguous(), e)
    order = ids.argsort(stable=True)
    inverse = torch.empty_like(order).scatter(0, order, torch.arange(ids.numel(), device=ids.device))
    counts = ids.new_zeros(e, dtype=torch.int32)
    counts.scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
    return order, inverse, counts


@route_slots.register_fake
def _(ids, e):
    return torch.empty_like(ids), torch.empty_like(ids), ids.new_empty(e, dtype=torch.int32)


@torch.library.custom_op("tinybrain::expert_relu2", mutates_args=())
def _relu2(x: torch.Tensor, w: torch.Tensor, ends: torch.Tensor, cap: float) -> tuple[torch.Tensor, torch.Tensor]:
    if x.is_cuda:
        from .moe_fast import persistent
        return persistent(x, w, ends, cap)
    pre = _linear(x, w, ends)
    val = pre.relu()
    return (val.clamp_max(cap) if cap else val).square(), pre


@_relu2.register_fake
def _(x, w, ends, cap):
    return x.new_empty((x.size(0), w.size(1))), x.new_empty((x.size(0), w.size(1)))


def _save_relu2(ctx, inputs, output):
    x, w, ends, ctx.cap = inputs
    ctx.mark_non_differentiable(output[1])
    ctx.save_for_backward(x, w, ends, output[1])


def _back_relu2(ctx, grad, ignored):
    x, w, ends, pre = ctx.saved_tensors
    active = pre > 0
    if ctx.cap:
        active = active & (pre <= ctx.cap)
    dy = torch.where(active, grad * (2 * pre), 0).to(w.dtype)
    return _linear(dy, w.mT, ends), _dw(dy, x, ends), None, None


_relu2.register_autograd(_back_relu2, setup_context=_save_relu2)


def fused_linear(x, w, ends, cap):
    if torch.is_autocast_enabled(x.device.type):
        dtype = torch.get_autocast_dtype(x.device.type)
        x, w = x.to(dtype), w.to(dtype)
    return _relu2(x, w, ends, float(cap))[0]
