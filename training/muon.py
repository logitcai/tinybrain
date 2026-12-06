"""Muon：给矩阵参数用的优化器。

每一步先做动量，再把更新量「正交化」——用几次 Newton-Schulz 迭代把它的奇异值都推到 1 附近，
这样每个方向走的步子一样大，不会被少数几个大的方向主导。只适用于二维以上的参数。
形状相同的参数叠在一起一次算完（GPU 上比一个个算快得多）；动量按参数各存一份，
所以一步怎么走和「这一步还有哪些参数一起走」无关——多卡训练时每张卡只更新自己管的那几个矩阵（training/distributed.py）。
"""
import torch

# Polar Express (arXiv:2505.16932 Appendix G) 针对 bfloat16 的安全缩放 minimax 多项式系数
POLAR_EXPRESS_COEFFS = (
    (8.28721201814563 / 1.01, -23.595886519098837 / (1.01 ** 3), 17.300387312530933 / (1.01 ** 5)),
    (4.107059111542203 / 1.01, -2.9478499167379106 / (1.01 ** 3), 0.5448431082926601 / (1.01 ** 5)),
    (3.9486908534822946 / 1.01, -2.908902115962949 / (1.01 ** 3), 0.5518191394370137 / (1.01 ** 5)),
    (3.3184196573706015 / 1.01, -2.488488024314874 / (1.01 ** 3), 0.51004894012372 / (1.01 ** 5)),
    (2.300652019954817 / 1.01, -1.6689039845747493 / (1.01 ** 3), 0.4188073119525673 / (1.01 ** 5)),
    (1.891301407787398 / 1.01, -1.2679958271945868 / (1.01 ** 3), 0.37680408948524835 / (1.01 ** 5)),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
)


def orthogonalize(g: torch.Tensor, steps: int = 5, mode: str = "jordan") -> torch.Tensor:
    """对最后两维做 Newton-Schulz 迭代，前面的维度都当成批。返回和 g 同形状、奇异值大致在 1 附近的矩阵。
    mode='jordan' 用固定系数；mode='polar' 用 Polar Express 逐代最优系数。"""
    if mode not in ("jordan", "polar"):
        raise ValueError(f"未知的正交化模式 {mode!r}，可选：jordan、polar")
    x = g / (g.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    for step in range(steps):
        if mode == "jordan":
            a, b, c = 3.4445, -4.7750, 2.0315
        else:
            a, b, c = POLAR_EXPRESS_COEFFS[min(step, len(POLAR_EXPRESS_COEFFS) - 1)]
        s = x @ x.mT
        x = a * x + (b * s + c * s @ s) @ x
    return x.mT if tall else x


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, nesterov: bool = True, ns_steps: int = 5, weight_decay: float = 0.0,
                 momentum_dtype: torch.dtype | None = None, ns_mode: str = "jordan", normuon: bool = False, normuon_beta2: float = 0.95):
        """momentum_dtype：动量用什么精度存，默认和梯度一样；显存紧时用 torch.bfloat16，省一半。
        ns_mode：'jordan' 或 'polar'（Polar Express）。normuon：正交化后按行二阶矩做方差均衡（保持总 RMS）。"""
        if ns_mode not in ("jordan", "polar"):
            raise ValueError(f"未知的 ns_mode {ns_mode!r}，可选：jordan、polar")
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, weight_decay=weight_decay,
                                      ns_mode=ns_mode, normuon=normuon, normuon_beta2=normuon_beta2))
        self.momentum_dtype = momentum_dtype
        self.expert_counts = {}  # 参数 -> 当前优化器步的全局路由计数，不写入存档
        for group in self.param_groups:
            if any(p.ndim < 2 for p in group["params"]):
                raise ValueError("Muon 只能用于二维以上的参数")

    def _momentum(self, p: torch.Tensor) -> torch.Tensor:
        state = self.state[p]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(p.grad, dtype=self.momentum_dtype or p.grad.dtype)
        return state["momentum_buffer"]

    def _second_moment(self, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        state = self.state[p]
        if "second_moment" not in state:
            state["second_moment"] = torch.zeros((*p.shape[:-1], 1), device=p.device, dtype=torch.float32)
            step_shape = (p.size(0),) if p.ndim == 3 else ()
            state["normuon_step"] = torch.zeros(step_shape, device=p.device, dtype=torch.int64)
        return state["second_moment"], state["normuon_step"]

    @staticmethod
    def _direction(grad, momentum, group):
        update = grad.lerp(momentum, group["momentum"]) if group["nesterov"] else momentum
        work = update.bfloat16() if update.is_cuda else update
        return orthogonalize(work, group["ns_steps"], mode=group["ns_mode"]).to(grad.dtype)

    @staticmethod
    def _apply_normuon(update: torch.Tensor, v: torch.Tensor, step_count: torch.Tensor, beta2: float,
                       active: torch.Tensor | None = None) -> torch.Tensor:
        u_f = update.float()
        row_ms = u_f.square().mean(dim=-1, keepdim=True)
        new_v = v.lerp(row_ms, 1.0 - beta2)
        if active is None:
            v.copy_(new_v)
            step_count.add_(1)
        else:
            v.copy_(torch.where(active, new_v, v))
            step_count.copy_(torch.where(active.squeeze(-1).squeeze(-1), step_count + 1, step_count))
        bias_corr = 1.0 - (beta2 ** step_count.clamp(min=1).float())
        while bias_corr.ndim < v.ndim:
            bias_corr = bias_corr.unsqueeze(-1)
        v_hat = v / bias_corr
        u_norm = u_f * torch.rsqrt(v_hat + 1e-8)
        norm_before = u_f.norm(dim=(-2, -1), keepdim=True)
        norm_after = u_norm.norm(dim=(-2, -1), keepdim=True)
        return (u_norm * (norm_before / (norm_after + 1e-8))).to(update.dtype)

    @staticmethod
    def _apply(p, update, group):
        lr = group["lr"]
        scale = max(1.0, p.size(-2) / p.size(-1)) ** 0.5
        if group["weight_decay"]:
            p.mul_(1 - lr * group["weight_decay"])
        if isinstance(lr, torch.Tensor):
            p.add_(update * (-lr * scale))
        else:
            p.add_(update, alpha=-lr * scale)

    def _step_bank(self, p, group):
        buf = self._momentum(p)
        v_all, steps_all = self._second_moment(p) if group["normuon"] else (None, None)
        counts = self.expert_counts.get(p)
        # 每次处理若干专家；归一化和 NS 始终只看最后两维。
        chunk = max(1, 2**22 // p[0].numel())
        for i in range(0, p.size(0), chunk):
            sl = slice(i, i + chunk)
            w, g, v = p[sl], p.grad[sl], buf[sl]
            new = v.lerp(g.to(v.dtype), 1 - group["momentum"])
            active = None if counts is None else (counts[sl] > 0)[:, None, None]
            v.copy_(new if active is None else torch.where(active, new, v))
            update = self._direction(g, v.to(g.dtype), group)
            if group["normuon"]:
                update = self._apply_normuon(update, v_all[sl], steps_all[sl], group["normuon_beta2"], active=active)
            if active is None:
                self._apply(w, update, group)
            else:
                # 零梯度不等于未命中：空专家的动量、权重衰减都必须跳过。
                candidate = w.clone()
                self._apply(candidate, update, group)
                w.copy_(torch.where(active, candidate, w))

    def _step_list(self, params, group):
        bufs = [self._momentum(p) for p in params]
        torch._foreach_lerp_(bufs, [p.grad.to(bufs[0].dtype) for p in params], 1 - group["momentum"])
        grads = torch.stack([p.grad for p in params])
        update = self._direction(grads, torch.stack(bufs).to(grads.dtype), group)
        for p, u in zip(params, update):
            if group["normuon"]:
                v, step_count = self._second_moment(p)
                u = self._apply_normuon(u, v, step_count, group["normuon_beta2"])
            self._apply(p, u, group)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            buckets = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim == 3:
                    self._step_bank(p, group)
                else:
                    buckets.setdefault(p.shape, []).append(p)
            for params in buckets.values():
                chunk = max(1, 2**22 // params[0].numel())
                for i in range(0, len(params), chunk):
                    self._step_list(params[i:i + chunk], group)
        return loss

    def load_state_dict(self, state_dict: dict) -> None:
        """也读以前的存档：那时同形状的矩阵共用一份叠起来的动量，存在这组第一个矩阵名下，键是（形状，个数），这里拆回每个参数一份。
        PyTorch 加载时会把状态转成参数的精度，动量要是本来存成 bfloat16，再转回去。"""
        super().load_state_dict(state_dict)
        for group in self.param_groups:
            for key, default in self.defaults.items():
                group.setdefault(key, default)
            same_shape = {}
            for p in group["params"]:
                same_shape.setdefault(tuple(p.shape), []).append(p)
            for p in group["params"]:
                state = self.state.get(p, {})
                for key in [k for k in state if isinstance(k, tuple)]:
                    shape, n = key
                    stacked = state.pop(key)
                    peers = same_shape[tuple(shape)]
                    block = peers[peers.index(p):peers.index(p) + n]  # 当时一起走的那几个（都有梯度时就是这组里同形状的全部）
                    if len(block) == n:
                        for q, buf in zip(block, stacked.unbind(0)):
                            self.state[q]["momentum_buffer"] = buf.clone()
            if self.momentum_dtype is not None:
                for p in group["params"]:
                    if "momentum_buffer" in self.state.get(p, {}):
                        self.state[p]["momentum_buffer"] = self.state[p]["momentum_buffer"].to(self.momentum_dtype)
