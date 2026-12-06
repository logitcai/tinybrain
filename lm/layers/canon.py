"""横向邻近词因果深度卷积（Canon-AC & Engram 短卷积）。

用显式 4-tap 移位实现因果深度可分离一维卷积残差，直接尊重文档边界（doc_eos）并在
torch.compile(fullgraph=True) 下与前后归一化、多流读写自然融合。权重零初始化，
第 0 步严格等价恒等映射。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .norm import RMSNorm


class CanonCache:
    """逐词生成时保留最近 kernel_size - 1 步的隐藏状态。"""

    def __init__(self):
        self.buf: torch.Tensor | None = None


class CanonConv(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 4, activation: str | None = None, pre_norm: bool = False):
        super().__init__()
        if kernel_size < 2:
            raise ValueError(f"CanonConv 的 kernel_size 至少为 2，收到 {kernel_size}")
        self.dim = dim
        self.kernel_size = kernel_size
        self.activation = activation
        self.norm = RMSNorm(dim) if pre_norm else None
        self.weight = nn.Parameter(torch.zeros(kernel_size, dim))

    def step(self, x: torch.Tensor, doc_ids: torch.Tensor | None = None,
             cache: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """x: (B, T, dim)。cache 不为 None 时形状为 (B, kernel_size - 1, dim)，返回 (out, new_cache)。"""
        h = self.norm(x) if self.norm is not None else x
        k = self.kernel_size
        m = k - 1
        w = self.weight.to(h.dtype)

        if cache is not None:
            seq = torch.cat([cache.to(h.dtype), h], dim=1)  # (B, m + T, dim)
            delta = seq[:, m : m + x.size(1)] * w[0]
            for d in range(1, k):
                delta = delta + seq[:, m - d : m - d + x.size(1)] * w[d]
            new_cache = seq[:, -m:]
            if self.activation == "silu":
                delta = F.silu(delta)
            return x + delta, new_cache

        T = x.size(1)
        delta = h * w[0]
        for d in range(1, k):
            if T <= d:
                continue
            shifted = F.pad(h[:, :-d], (0, 0, d, 0))
            if doc_ids is not None:
                same = doc_ids[:, d:] == doc_ids[:, :-d]
                same = F.pad(same, (d, 0), value=False)
                shifted = torch.where(same.unsqueeze(-1), shifted, shifted.new_zeros(()))
            delta = delta + shifted * w[d]
        if self.activation == "silu":
            delta = F.silu(delta)
        return x + delta, None

    def forward(self, x: torch.Tensor, doc_ids: torch.Tensor | None = None, cache: CanonCache | None = None) -> torch.Tensor:
        if cache is not None:
            buf = cache.buf
            if buf is None:
                buf = x.new_zeros(x.size(0), self.kernel_size - 1, self.dim)
            out, new_buf = self.step(x, doc_ids=doc_ids, cache=buf)
            cache.buf = new_buf
            return out
        out, _ = self.step(x, doc_ids=doc_ids, cache=None)
        return out
