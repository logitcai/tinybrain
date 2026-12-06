"""快速生成：键值缓存预先按最大长度分配好，每一步原地写入，形状完全固定。

CUDA 上逐词那一步用 torch.compile(mode="reduce-overhead") 编译，它会把整步录成 CUDA graph，
省掉 Python 和逐个内核启动的开销（gpt-fast 的做法）。CPU、MPS 上不编译，结果和 CUDA 上一样。

只用模型各层的参数，不改 lm 里的代码；测试保证它和普通前向的输出一致。
滑动窗口的层用遮罩实现：缓存仍按全长分配，只让查询看窗口里的那些位置。
混合专家的模型每步各专家分到的词数不同，没法录成固定的图，所以这里不编译它们（仍然用静态缓存）。
"""
import torch
import torch.nn.functional as F

from lm import LanguageModel
from lm.layers.attention import reference_attention
from lm.layers.hyper import read_streams, write_streams
from lm.layers.rotary import apply_rotary

from .generate import DEFAULT_TEMPERATURE, DEFAULT_TOP_K, sample_next, sampling_logprob


class StaticState:
    """一批序列（每行长度相同）的固定形状缓存。"""

    def __init__(self, model: LanguageModel, batch: int, dtype: torch.dtype, device: torch.device):
        cfg = model.cfg
        shape = (batch, cfg.n_kv_heads, cfg.max_seq_len, cfg.head_dim)
        self.k = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.n_layers)]
        self.v = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.n_layers)]
        m = model.memory.history_len if model.memory is not None else 0
        self.history = torch.full((batch, m), model.memory.pad_id if model.memory is not None else 0, dtype=torch.long, device=device)
        self.positions = torch.arange(cfg.max_seq_len, device=device)
        self.engram_conv = (torch.zeros((batch, cfg.canon_kernel - 1, cfg.engram_dim), dtype=dtype, device=device)
                            if cfg.engram_orders and cfg.engram_conv else None)
        self.canon_a = ([torch.zeros((batch, cfg.canon_kernel - 1, cfg.dim), dtype=dtype, device=device) for _ in range(cfg.n_layers)]
                        if cfg.canon else None)
        self.canon_c = ([torch.zeros((batch, cfg.canon_kernel - 1, cfg.dim), dtype=dtype, device=device) for _ in range(cfg.n_layers)]
                        if cfg.canon else None)


def _attention(attn, h, cos, sin, k_cache, v_cache, pos, positions, memory=None):
    """h: (B, T, d)；pos: 这 T 个词的位置（长度 T 的张量）。把新的 k、v 写进缓存，查询看缓存里能看的位置。"""
    B, T, _ = h.shape
    q = attn.q(h).view(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)
    k = attn.k(h).view(B, T, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    v = attn.v(h).view(B, T, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    if attn.chorus is not None and memory is not None:
        v = v + attn.chorus(h, memory).view(B, T, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    q, k = attn.q_norm(q), attn.k_norm(k)
    if attn.rope:
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
    k_cache.index_copy_(2, pos, k.to(k_cache.dtype))
    v_cache.index_copy_(2, pos, v.to(v_cache.dtype))
    visible = positions[None, :] <= pos[:, None]                      # (T, 最大长度)
    if attn.window is not None:
        visible = visible & (positions[None, :] > pos[:, None] - attn.window)
    if attn.sink is not None:
        out = attn.with_sink(*reference_attention(q, k_cache.to(q.dtype), v_cache.to(q.dtype), attn_mask=visible))
    else:
        out = F.scaled_dot_product_attention(q, k_cache.to(q.dtype), v_cache.to(q.dtype), attn_mask=visible, enable_gqa=True)
    if attn.gate is not None:
        out = out * torch.sigmoid(attn.gate(h).float()).transpose(1, 2).unsqueeze(-1).to(out.dtype)
    return attn.proj(out.transpose(1, 2).reshape(B, T, -1))


def forward_static(model: LanguageModel, idx: torch.Tensor, pos: torch.Tensor, state: StaticState) -> torch.Tensor:
    """idx: (B, T)，pos: (T,) 这几个词的位置。返回最后一个位置的 logits (B, 词表)，并更新 state。"""
    cos, sin = model.rope_cos[pos], model.rope_sin[pos]
    long_cos, long_sin = model.rope_cos_long[pos], model.rope_sin_long[pos]
    sources, memory = [model.embed_norm(model.embed(idx))], None
    if model.memory is not None:
        per_order = model.memory(idx, state.history)
        memory = per_order.flatten(2)
        if model.engram_conv is not None:
            memory, new_buf = model.engram_conv.step(memory, cache=state.engram_conv)
            state.engram_conv.copy_(new_buf.to(state.engram_conv.dtype))
            per_order = memory.view(idx.size(0), idx.size(1), len(model.cfg.engram_orders), -1)
        sources += [norm(proj(per_order[:, :, o])) for o, (proj, norm) in enumerate(zip(model.memory_proj, model.memory_norms))]
        m = state.history.size(1)
        if m:
            state.history.copy_(torch.cat([state.history, idx], dim=1)[:, -m:])
    x = model.entry(torch.stack(sources, dim=2))
    pre, post, res = model.hyper.mappings(x.dtype)
    for i, block in enumerate(model.blocks):
        a, f = 2 * i, 2 * i + 1
        if block.engram is not None:
            x = block.engram(x, memory)
        c, s = (long_cos, long_sin) if block.long else (cos, sin)
        h_in = block.attn_norm(read_streams(x, pre[a]))
        if block.canon_a is not None:
            h_in, new_buf = block.canon_a.step(h_in, cache=state.canon_a[i])
            state.canon_a[i].copy_(new_buf.to(state.canon_a[i].dtype))
        h = _attention(block.attn, h_in, c, s, state.k[i], state.v[i], pos, state.positions, memory=memory)
        x = write_streams(x, h, res[a], post[a])
        v_in = block.ffn_norm(read_streams(x, pre[f]))
        if block.canon_c is not None:
            v_in, new_buf = block.canon_c.step(v_in, cache=state.canon_c[i])
            state.canon_c[i].copy_(new_buf.to(state.canon_c[i].dtype))
        out = block.ffn(v_in)
        out = out[0] if isinstance(out, tuple) else out
        x = write_streams(x, out, res[f], post[f])
    return model.head(model.final_norm(model.exit(x[:, -1:]))).float()[:, -1]


def _attention_ragged(attn, h, cos, sin, k_cache, v_cache, pos, positions, memory=None):
    """不等长提示联合解码的一步：h: (B, 1, d)，pos: (B,) 每行各自的位置索引。"""
    B, T, _ = h.shape
    q = attn.q(h).view(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)
    k = attn.k(h).view(B, T, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    v = attn.v(h).view(B, T, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    if attn.chorus is not None and memory is not None:
        v = v + attn.chorus(h, memory).view(B, T, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    q, k = attn.q_norm(q), attn.k_norm(k)
    if attn.rope:
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
    b_idx = torch.arange(B, device=k.device)
    k_cache[b_idx, :, pos, :] = k.squeeze(2).to(k_cache.dtype)
    v_cache[b_idx, :, pos, :] = v.squeeze(2).to(v_cache.dtype)
    visible = positions[None, :] <= pos[:, None]
    if attn.window is not None:
        visible = visible & (positions[None, :] > pos[:, None] - attn.window)
    visible = visible[:, None, None, :]
    if attn.sink is not None:
        out = attn.with_sink(*reference_attention(q, k_cache.to(q.dtype), v_cache.to(q.dtype), attn_mask=visible))
    else:
        out = F.scaled_dot_product_attention(q, k_cache.to(q.dtype), v_cache.to(q.dtype), attn_mask=visible, enable_gqa=True)
    if attn.gate is not None:
        out = out * torch.sigmoid(attn.gate(h).float()).transpose(1, 2).unsqueeze(-1).to(out.dtype)
    return attn.proj(out.transpose(1, 2).reshape(B, T, -1))


def forward_static_ragged(model: LanguageModel, idx: torch.Tensor, pos: torch.Tensor, state: StaticState) -> torch.Tensor:
    """不等长提示批量的单步解码：idx: (B, 1)，pos: (B,)。返回 (B, 词表) 并更新各自行的 state。"""
    cos = model.rope_cos[pos][:, None, None, :]
    sin = model.rope_sin[pos][:, None, None, :]
    long_cos = model.rope_cos_long[pos][:, None, None, :]
    long_sin = model.rope_sin_long[pos][:, None, None, :]
    sources, memory = [model.embed_norm(model.embed(idx))], None
    if model.memory is not None:
        per_order = model.memory(idx, state.history)
        memory = per_order.flatten(2)
        if model.engram_conv is not None:
            memory, new_buf = model.engram_conv.step(memory, cache=state.engram_conv)
            state.engram_conv.copy_(new_buf.to(state.engram_conv.dtype))
            per_order = memory.view(idx.size(0), idx.size(1), len(model.cfg.engram_orders), -1)
        sources += [norm(proj(per_order[:, :, o])) for o, (proj, norm) in enumerate(zip(model.memory_proj, model.memory_norms))]
        m = state.history.size(1)
        if m:
            state.history.copy_(torch.cat([state.history, idx], dim=1)[:, -m:])
    x = model.entry(torch.stack(sources, dim=2))
    pre, post, res = model.hyper.mappings(x.dtype)
    for i, block in enumerate(model.blocks):
        a, f = 2 * i, 2 * i + 1
        if block.engram is not None:
            x = block.engram(x, memory)
        c, s = (long_cos, long_sin) if block.long else (cos, sin)
        h_in = block.attn_norm(read_streams(x, pre[a]))
        if block.canon_a is not None:
            h_in, new_buf = block.canon_a.step(h_in, cache=state.canon_a[i])
            state.canon_a[i].copy_(new_buf.to(state.canon_a[i].dtype))
        h = _attention_ragged(block.attn, h_in, c, s, state.k[i], state.v[i], pos, state.positions, memory=memory)
        x = write_streams(x, h, res[a], post[a])
        v_in = block.ffn_norm(read_streams(x, pre[f]))
        if block.canon_c is not None:
            v_in, new_buf = block.canon_c.step(v_in, cache=state.canon_c[i])
            state.canon_c[i].copy_(new_buf.to(state.canon_c[i].dtype))
        out = block.ffn(v_in)
        out = out[0] if isinstance(out, tuple) else out
        x = write_streams(x, out, res[f], post[f])
    return model.head(model.final_norm(model.exit(x[:, -1:]))).float()[:, -1]


class FastGenerator:
    """同一个模型反复生成时复用：编译过的那一步只编一次。"""

    def __init__(self, model: LanguageModel, compile: bool | None = None):
        self.model = model
        device = next(model.parameters()).device
        moe = bool(model.cfg.moe_experts)
        self.compiled = (device.type == "cuda" and not moe) if compile is None else compile
        self.step = torch.compile(forward_static, mode="reduce-overhead", fullgraph=False) if self.compiled else forward_static

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = DEFAULT_TEMPERATURE, top_k: int | None = DEFAULT_TOP_K, top_p: float | None = None,
                 eos_id=None, generator: torch.Generator | None = None, return_logprobs: bool = False):
        """和 inference.generate.generate 一样的用法和结果。"""
        model, device = self.model, idx.device
        was_training = model.training
        model.eval()
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        B, T = idx.shape
        if T <= 0:
            raise ValueError("输入序列不能为空")
        if T > model.cfg.max_seq_len:
            raise ValueError(f"输入长度 {T} 超过了模型上限 {model.cfg.max_seq_len}")
        try:
            state = StaticState(model, B, dtype, device)
            stops = None if eos_id is None else torch.tensor([eos_id] if isinstance(eos_id, int) else list(eos_id), device=device)
            done = torch.zeros(B, dtype=torch.bool, device=device)
            lps = [] if return_logprobs else None
            autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
            with autocast:
                logits = forward_static(model, idx, torch.arange(T, device=device), state)  # 提示整段一次算完（不编译）
                limit = min(max_new_tokens, model.cfg.max_seq_len - T)
                for t in range(limit):
                    step = sample_next(logits, temperature, top_k, top_p, generator)
                    if lps is not None:
                        lps.append(sampling_logprob(logits, step, temperature, top_k, top_p))
                    idx = torch.cat([idx, step], dim=1)
                    if stops is not None:
                        done |= torch.isin(step.squeeze(1), stops)
                        if done.all():
                            break
                    if t + 1 >= limit:
                        break
                    logits = self.step(model, step, torch.tensor([T + t], device=device), state).clone()
            if return_logprobs:
                lp = torch.stack(lps, dim=1) if lps else torch.zeros((B, 0), dtype=torch.float32, device=device)
                return idx, lp
            return idx
        finally:
            model.train(was_training)

    @torch.no_grad()
    def generate_batch(self, prompts: list[list[int]], samples_per_prompt: int, max_new_tokens: int,
                       temperature: float = DEFAULT_TEMPERATURE, top_k: int | None = DEFAULT_TOP_K,
                       top_p: float | None = None, eos_id=None, generator: torch.Generator | None = None,
                       return_logprobs: bool = False):
        """跨多条不等长提示联合并发采样，零填充浪费。返回按每条提示分组的生成序列列表；return_logprobs=True 时额外返回对数概率列表。"""
        model = self.model
        device = next(model.parameters()).device
        was_training = model.training
        model.eval()
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        if not prompts or samples_per_prompt < 1:
            return ([], []) if return_logprobs else []
        prompt_lens = [len(p) for p in prompts]
        if min(prompt_lens) <= 0:
            raise ValueError("输入序列不能为空")
        if max(prompt_lens) > model.cfg.max_seq_len:
            raise ValueError(f"输入长度 {max(prompt_lens)} 超过了模型上限 {model.cfg.max_seq_len}")
        n_prompts = len(prompts)
        B_total = n_prompts * samples_per_prompt
        try:
            shared = StaticState(model, B_total, dtype, device)
            init_logits = []
            autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
            with autocast:
                for pi, p in enumerate(prompts):
                    L = len(p)
                    p_state = StaticState(model, 1, dtype, device)
                    logits_i = forward_static(model, torch.tensor([p], dtype=torch.long, device=device), torch.arange(L, device=device), p_state)
                    s, e = pi * samples_per_prompt, (pi + 1) * samples_per_prompt
                    for li in range(len(model.blocks)):
                        shared.k[li][s:e, :, :L, :] = p_state.k[li][:, :, :L, :]
                        shared.v[li][s:e, :, :L, :] = p_state.v[li][:, :, :L, :]
                    if shared.history.size(1) > 0:
                        shared.history[s:e] = p_state.history
                    if shared.engram_conv is not None:
                        shared.engram_conv[s:e] = p_state.engram_conv
                    if shared.canon_a is not None:
                        for li in range(len(model.blocks)):
                            shared.canon_a[li][s:e] = p_state.canon_a[li]
                    if shared.canon_c is not None:
                        for li in range(len(model.blocks)):
                            shared.canon_c[li][s:e] = p_state.canon_c[li]
                    init_logits.append(logits_i.expand(samples_per_prompt, -1))
                logits = torch.cat(init_logits, dim=0)
                pos = torch.tensor([len(p) for p in prompts for _ in range(samples_per_prompt)], dtype=torch.long, device=device)
                row_limit = torch.tensor([min(max_new_tokens, model.cfg.max_seq_len - len(p)) for p in prompts for _ in range(samples_per_prompt)],
                                         dtype=torch.long, device=device)
                limit = int(row_limit.max().item()) if B_total > 0 else 0
                stops = None if eos_id is None else torch.tensor([eos_id] if isinstance(eos_id, int) else list(eos_id), device=device)
                done = row_limit <= 0
                steps, lps = [], ([] if return_logprobs else None)
                for t in range(limit):
                    step = sample_next(logits, temperature, top_k, top_p, generator)
                    if lps is not None:
                        lps.append(sampling_logprob(logits, step, temperature, top_k, top_p))
                    steps.append(step.squeeze(1))
                    if stops is not None:
                        done |= torch.isin(step.squeeze(1), stops)
                    done |= (t + 1 >= row_limit)
                    if done.all() or t + 1 >= limit:
                        break
                    step_pos = pos.clamp_max(model.cfg.max_seq_len - 1)
                    logits = forward_static_ragged(model, step, step_pos, shared)
                    pos = pos + (~done).long()
            seq_mat = torch.stack(steps, dim=1).tolist() if steps else [[] for _ in range(B_total)]
            lp_mat = torch.stack(lps, dim=1).tolist() if (lps is not None and lps) else ([[] for _ in range(B_total)] if return_logprobs else None)
            grouped_seqs = []
            grouped_lps = [] if return_logprobs else None
            limits_list = row_limit.tolist()
            for pi in range(n_prompts):
                s, e = pi * samples_per_prompt, (pi + 1) * samples_per_prompt
                grouped_seqs.append([seq_mat[r][:limits_list[r]] for r in range(s, e)])
                if grouped_lps is not None:
                    grouped_lps.append([lp_mat[r][:limits_list[r]] for r in range(s, e)])
            return (grouped_seqs, grouped_lps) if return_logprobs else grouped_seqs
        finally:
            model.train(was_training)


def fast_generate(model: LanguageModel, idx: torch.Tensor, max_new_tokens: int, **kw):
    return FastGenerator(model).generate(idx, max_new_tokens, **kw)
