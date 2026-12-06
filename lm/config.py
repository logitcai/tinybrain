"""模型配置：基础尺寸和按 token 预算选择的 large 预设。"""
import dataclasses
import json
from dataclasses import dataclass


ENGRAM_SPARSE_SHARE = 0.25


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    dim: int = 768
    n_layers: int = 10
    n_heads: int = 12
    n_kv_heads: int = 3            # 分组查询注意力：几个查询头共用一组键值头
    max_seq_len: int = 8192
    ffn_mult: float = 4.0          # 前馈层中间宽度是 dim 的几倍
    rope_base: float = 10000.0

    # 注意力的范围：每 long_every 层里最后一层看全文，其余只看最近 window 个词（含自己）。最后一层总是看全文。
    window: int = 1024
    long_every: int = 4

    # 多流残差（mHC）：残差流的条数，以及把混合矩阵化成双随机矩阵的迭代次数
    n_streams: int = 4
    sinkhorn_iters: int = 20
    stream_key_dim: int = 64       # 流的入口、出口做注意力时键的宽度

    # Engram：按前面 n-1 个词加当前词查表的记忆。engram_orders 为空就整个关掉。
    engram_orders: tuple = (2, 3)
    engram_heads: int = 8          # 每个阶数用几个不同的哈希
    engram_head_dim: int = 32      # 每个哈希取回的向量宽度
    engram_rows: int = 16384       # 每个哈希的表大约多少行（实际取不超过它的质数）
    engram_layers: tuple = (1,)    # 在第几层（从 0 数）前面再做一次带门控的记忆注入

    # 混合专家（MoE）：moe_experts 为 0 表示普通前馈层
    moe_experts: int = 0
    moe_top_k: int = 3
    moe_hidden_mult: float = 1.0   # 每个专家的中间宽度是 dim 的几倍
    moe_shared_mult: float = 1.0   # 共享专家的中间宽度是 dim 的几倍
    moe_latent_dim: int = 0        # 大于 0 时专家在压缩后的空间里工作（LatentMoE）
    moe_dense_layers: int = 0      # 前几层仍用普通前馈层（DeepSeek、Kimi、GLM、Moonlight 都让第 1 层保持普通前馈）
    moe_balance_rate: float = 1e-3  # 负载均衡偏置每步调多少
    moe_balance_loss: float = 1e-4  # 负载均衡损失的权重

    moe_packed: bool = False      # 老存档逐个保存专家；新预设使用 (专家, 输出宽, 输入宽)
    moe_clip: float = 0.0         # MoE 内共享和路由专家的 ReLU 正半轴上限，0 关闭
    engram_sparse_share: float = ENGRAM_SPARSE_SHARE

    # 文档边界：doc_eos ≥ 0 时，这个词（预训练数据里每篇文档后面接的结束符）算作下一篇文档的第一个词。
    # 注意力只看同一篇文档里的词，Engram 的 n-gram 也不跨过它。-1 关闭（老行为：拼在一起的文档互相看得见）。
    doc_eos: int = -1
    # 看全文的那些层（每 long_every 层的最后一层）用什么位置编码：rope 和局部层一样，nope 不加位置编码。
    # global_rope_base 大于 0 时，这些层的旋转位置编码改用这个底数（局部层仍用 rope_base）。
    global_rope: str = "rope"
    global_rope_base: float = 0.0
    # 注意力 sink：每个头一个可学的分数，相当于多了一个值为 0 的虚拟键，这个头可以「哪里都不看」（gpt-oss、DeepSeek-V4 的做法）
    attn_sink: bool = False
    # 架构扩展开关（全部默认关闭以兼容旧 V1 推理存档）
    engram_conv: bool = False      # Engram 查表后接 RMSNorm + 因果短卷积 + SiLU 残差
    engram_canon: bool = False     # Engram 查表前用规范词表 ID 映射（NFKC/小写/空白归一）
    engram_dropout: float = 0.0    # 训练期按样本随机屏蔽 Engram 的概率，迫使主干独立记住事实
    engram_share: float = 0.45     # 普通前馈预设默认的记忆表占「主干 + 记忆表」比例
    chorus_layers: tuple = ()      # 在这些层的注意力 V 流注入 Chorus 层自适应记忆
    chorus_rank: int = 0           # Chorus 重缩放的瓶颈秩（0 表示满秩线性）
    canon: bool = False            # 注意力与前馈层前加横向邻近词因果深度卷积（Canon-AC）
    canon_kernel: int = 4          # Canon 横向卷积与 Engram 短卷积的核宽
    attn_gate: bool = False        # SDPA 输出后接逐头 sigmoid 门控（不依赖 lse，兼容 cuDNN）
    moe_routed_scale: float = 1.0  # 路由专家归一化权重后的放大倍数（修复 top-k 平均方差缩水）

    def __post_init__(self):
        object.__setattr__(self, "engram_orders", tuple(self.engram_orders))
        object.__setattr__(self, "engram_layers", tuple(self.engram_layers) if self.engram_orders else ())
        object.__setattr__(self, "chorus_layers", tuple(self.chorus_layers) if self.engram_orders else ())
        problems = []
        if self.dim % self.n_heads:
            problems.append(f"dim={self.dim} 不能被 n_heads={self.n_heads} 整除")
        elif (self.dim // self.n_heads) % 2:
            problems.append(f"每个头的宽度 {self.dim // self.n_heads} 必须是偶数（旋转位置编码要成对）")
        if self.n_heads % self.n_kv_heads:
            problems.append(f"n_heads={self.n_heads} 不能被 n_kv_heads={self.n_kv_heads} 整除")
        if not 1 <= self.window <= self.max_seq_len:
            problems.append(f"window={self.window} 要在 1 和 max_seq_len={self.max_seq_len} 之间")
        if self.n_streams < 1 or self.long_every < 1 or self.n_layers < 1:
            problems.append("n_streams、long_every、n_layers 都至少是 1")
        if any(n < 2 for n in self.engram_orders):
            problems.append(f"engram_orders={self.engram_orders} 里的阶数至少是 2")
        if any(not 0 <= i < self.n_layers for i in self.engram_layers):
            problems.append(f"engram_layers={self.engram_layers} 超出了层数 {self.n_layers}")
        if any(not 0 <= i < self.n_layers for i in self.chorus_layers):
            problems.append(f"chorus_layers={self.chorus_layers} 超出了层数 {self.n_layers}")
        if self.chorus_rank < 0:
            problems.append(f"chorus_rank={self.chorus_rank} 不能为负数")
        if not 0.0 <= self.engram_dropout < 1.0:
            problems.append(f"engram_dropout={self.engram_dropout} 应在 [0, 1) 内")
        if not 0.0 < self.engram_share < 1.0:
            problems.append(f"engram_share={self.engram_share} 应在 (0, 1) 内")
        if self.canon_kernel < 2:
            problems.append(f"canon_kernel={self.canon_kernel} 至少为 2")
        if not 0.0 < self.moe_routed_scale < float("inf"):
            problems.append(f"moe_routed_scale={self.moe_routed_scale} 应为正有限值")
        if self.moe_experts and not 1 <= self.moe_top_k <= self.moe_experts:
            problems.append(f"moe_top_k={self.moe_top_k} 要在 1 和 moe_experts={self.moe_experts} 之间")
        if self.moe_experts and not 0 <= self.moe_dense_layers < self.n_layers:
            problems.append(f"moe_dense_layers={self.moe_dense_layers} 要在 0 和 n_layers={self.n_layers} 之间（至少留一层 MoE）")
        if not 0 <= self.moe_clip < float("inf") or not 0 < self.engram_sparse_share < 1:
            problems.append("moe_clip 应为非负有限值，engram_sparse_share 应在 (0, 1) 内")
        if not -1 <= self.doc_eos < self.vocab_size:
            problems.append(f"doc_eos={self.doc_eos} 要么是 -1（关闭），要么是词表里的一个词（小于 {self.vocab_size}）")
        if self.global_rope not in ("rope", "nope") or self.global_rope_base < 0:
            problems.append(f"global_rope 只能是 rope 或 nope（收到 {self.global_rope!r}），global_rope_base 不能是负数")
        if problems:
            raise ValueError("模型配置有问题：" + "；".join(problems))

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def engram_dim(self) -> int:
        """一个位置上取回的全部记忆向量拼起来的宽度。"""
        return len(self.engram_orders) * self.engram_heads * self.engram_head_dim

    def is_long(self, layer: int) -> bool:
        """第 layer 层是不是按设计看全文的那种层（每 long_every 层的最后一层，以及最后一层）。"""
        return layer % self.long_every == self.long_every - 1 or layer == self.n_layers - 1

    def window_of(self, layer: int) -> int | None:
        """第 layer 层的注意力范围；None 表示看全文。"""
        return None if self.is_long(layer) or self.window >= self.max_seq_len else self.window

    def uses_rope(self, layer: int) -> bool:
        """第 layer 层加不加旋转位置编码：只有 global_rope=nope 时，看全文的层不加。"""
        return not (self.global_rope == "nope" and self.is_long(layer))

    def is_moe_layer(self, layer: int) -> bool:
        return bool(self.moe_experts) and layer >= self.moe_dense_layers

    def inactive_expert_params(self) -> int:
        """每个词用不到的专家参数：每个 MoE 层里没被选中的那些路由专家。没有 MoE 时是 0。"""
        if not self.moe_experts:
            return 0
        n_moe = self.n_layers - self.moe_dense_layers
        return n_moe * (self.moe_experts - self.moe_top_k) * 2 * int(self.moe_hidden_mult * self.dim) * (self.moe_latent_dim or self.dim)

    def trunk_params(self) -> int:
        """主干的参数量：除了词向量、输出层、记忆表以外的全部。不用真的建模型就能算。"""
        d, n, mem = self.dim, self.n_streams, self.engram_dim
        attn = 2 * d * d + 2 * d * self.n_kv_heads * self.head_dim  # 注意力的 q、输出投影，加上 k、v
        if self.attn_gate:
            attn += d * self.n_heads + self.n_heads                 # 逐头输出门控的权重与偏置
        dense = 2 * d * int(self.ffn_mult * d)
        moe = 0
        if self.moe_experts:
            width = self.moe_latent_dim or d
            moe = 2 * d * int(self.moe_shared_mult * d) + width * self.moe_experts + 2 * self.moe_experts * int(self.moe_hidden_mult * d) * width
            moe += 2 * d * width if self.moe_latent_dim else 0
        n_moe = sum(self.is_moe_layer(i) for i in range(self.n_layers))
        total = self.n_layers * attn + n_moe * moe + (self.n_layers - n_moe) * dense
        total += 2 * self.n_layers * (2 * n + n * n)                              # 多流残差的系数
        total += 2 * d * self.stream_key_dim + (n + 1) * self.stream_key_dim      # 流的入口和出口
        total += len(self.engram_orders) * self.engram_heads * self.engram_head_dim * d  # 每个阶数的记忆投影成一份来源
        total += len(self.engram_layers) * (mem * d + mem * n * d)                # 记忆注入的值投影和各条流的键投影
        if self.engram_orders and self.engram_conv:
            total += self.canon_kernel * mem + mem                                # 记忆短卷积权重与前置归一化
        if self.engram_orders and self.chorus_layers:
            kv_dim = self.n_kv_heads * self.head_dim
            scale_params = (d * self.chorus_rank + self.chorus_rank * mem) if self.chorus_rank else (d * mem)
            total += len(self.chorus_layers) * (scale_params + mem * kv_dim)      # Chorus 重缩放与投影
        if self.canon:
            total += self.n_layers * 2 * self.canon_kernel * d                    # 每层 Canon-A 与 Canon-C 卷积权重
        # 归一化的系数：每层两个子层各一组、查询和键各一组；词向量、每份记忆来源、出口前、输出层前各一组；入口出口的键各一组；
        # 记忆表后一组；每处注入两组
        total += self.n_layers * (2 * d + 2 * self.head_dim) + (3 + len(self.engram_orders)) * d + 2 * self.stream_key_dim
        total += (self.engram_heads * self.engram_head_dim if self.engram_orders else 0) + len(self.engram_layers) * 2 * d
        total += self.n_layers * self.n_heads if self.attn_sink else 0              # 每层每个头一个 sink 分数
        return total

    def with_engram_share(self, share: float) -> "ModelConfig":
        """调整记忆表的行数，让记忆表占「主干 + 记忆表」的比例等于 share（词向量和输出层不算在内）。"""
        if not self.engram_orders:
            return self
        if not 0 < share < 1:
            raise ValueError(f"share 必须在 (0, 1) 内，收到 {share}")
        table = share / (1 - share) * self.trunk_params()
        rows = round(table / (len(self.engram_orders) * self.engram_heads * self.engram_head_dim))
        return dataclasses.replace(self, engram_rows=rows, engram_share=share)

    def with_engram_sparse_share(self, share: float) -> "ModelConfig":
        """MoE 模型：调整记忆表的行数，让记忆表占「每个词用不到的参数」（没选中的专家 + 记忆表）的比例等于 share。"""
        if not self.engram_orders:
            return self
        if not 0 < share < 1:
            raise ValueError(f"share 必须在 (0, 1) 内，收到 {share}")
        table = share / (1 - share) * self.inactive_expert_params()
        rows = round(table / (len(self.engram_orders) * self.engram_heads * self.engram_head_dim))
        return dataclasses.replace(self, engram_rows=rows, engram_sparse_share=share)

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), ensure_ascii=False, indent=1)

    @classmethod
    def from_json(cls, text: str) -> "ModelConfig":
        return cls(**json.loads(text))


ENGRAM_SHARE = 0.25         # 普通前馈的模型：记忆表占「主干 + 记忆表」的比例

# 统一预设：RNoPE-SWA + 文档边界 + Canon-AC + SDPA 逐头门控 + Chorus-V + Engram 防劫持。
# 注意：ModelConfig 数据类保留旧 V1 默认值以维持历史推理存档兼容，预设与新建训练统一使用当前架构。
_PRESET_COMMON = dict(
    engram_layers=(),
    engram_conv=True,
    engram_canon=True,
    engram_dropout=0.3,
    chorus_rank=64,
    canon=True,
    global_rope="nope",
    doc_eos=2,
    attn_gate=True,
)
PRESETS = {
    "small": dict(
        dim=768, n_layers=16, n_heads=12, n_kv_heads=3, engram_head_dim=32, engram_share=0.25,
        chorus_layers=(0, 2, 4, 6, 8, 10, 12, 14), **_PRESET_COMMON,
    ),
    "medium": dict(
        dim=1024, n_layers=24, n_heads=16, n_kv_heads=4, engram_head_dim=48, engram_share=0.25,
        chorus_layers=(0, 4, 8, 12, 16, 20), **_PRESET_COMMON,
    ),
    "large": dict(
        dim=1280, n_layers=24, n_heads=20, n_kv_heads=5, engram_head_dim=64,
        moe_experts=48, moe_top_k=8, moe_hidden_mult=0.25, moe_shared_mult=0.5, moe_dense_layers=1,
        moe_packed=True, moe_clip=10.0, moe_routed_scale=2.0, engram_sparse_share=0.25,
        chorus_layers=(0, 4, 8, 12, 16, 20), **_PRESET_COMMON,
    ),
}
PRESETS["large20b"] = dict(PRESETS["large"])
PRESETS["large60b"] = dict(PRESETS["large"], moe_experts=96, engram_sparse_share=0.20)


def preset(name: str, vocab_size: int, engram_share: float | None = None, **overrides) -> ModelConfig:
    """按预设建模型配置。没有明说 engram_rows 时，记忆表的行数：普通前馈的模型按 engram_share，MoE 模型按 engram_sparse_share。"""
    if name not in PRESETS:
        raise ValueError(f"没有 {name!r} 这个预设，可选：{', '.join(PRESETS)}")
    merged = {**PRESETS[name], **overrides}
    if "n_layers" in overrides:
        if "chorus_layers" not in overrides and merged.get("chorus_layers"):
            merged["chorus_layers"] = tuple(i for i in merged["chorus_layers"] if i < merged["n_layers"])
        if "engram_layers" not in overrides and merged.get("engram_layers"):
            merged["engram_layers"] = tuple(i for i in merged["engram_layers"] if i < merged["n_layers"])
    if merged.get("doc_eos", -1) >= vocab_size and "doc_eos" not in overrides:
        merged["doc_eos"] = -1
    cfg = ModelConfig(vocab_size=vocab_size, **merged)
    if "engram_rows" in overrides:
        return cfg
    if cfg.moe_experts:
        return cfg.with_engram_sparse_share(cfg.engram_sparse_share)
    return cfg.with_engram_share(cfg.engram_share if engram_share is None else engram_share)
