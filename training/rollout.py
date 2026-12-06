"""RL 和在线蒸馏用的采样：一条提示采一组回答；带工具的多轮对话；以及把这些拼成训练用的一批。"""
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from inference.generate import generate
from inference.template import ChatFormat
from inference.tokenizer import PAD
from lm import LanguageModel


class PlainFormat:
    """Document-style prompts for RL directly on a pretrained base model."""
    def __init__(self, tok):
        self.tok, self.end = tok, tok.eos_id

    def prompt(self, messages):
        if len(messages) != 1 or messages[0]['role'] != 'user':
            raise ValueError('Plain base-model RL requires exactly one user prompt')
        return [self.end] + self.tok.encode(messages[0]['content'])

    def answer(self, ids):
        return self.tok.decode(cut_at(list(ids), self.end)[0]).strip()


@dataclass
class Episode:
    """一次采样的结果。ids 是提示加上后面的全部内容；learn 标出哪些是模型自己写的（要训练的）。"""
    ids: list[int]
    learn: list[int]
    prompt_len: int
    finished: bool                       # 是否在长度上限之前自己写完了
    turns: list[dict] = field(default_factory=list)   # 多轮时每一轮：正文、工具调用、工具返回
    text: str = ""                       # 最后一轮回答的正文
    old_logprobs: list[float] | None = None  # 与 ids[1:] 对齐的采样时刻对数概率
    is_offpolicy: bool = False               # LUFFY 等外部参考轨迹标记


def fits(model: LanguageModel, fmt: ChatFormat, messages: list[dict], max_new: int) -> bool:
    """提示加上要生成的长度放得进模型的上下文。"""
    return len(fmt.prompt(messages)) + max_new <= model.cfg.max_seq_len


def keep_fitting(model, fmt, rows: list[dict], max_new: int, what: str) -> list[dict]:
    """去掉放不进上下文的题，报一下去掉了多少；一道都不剩就报错。"""
    kept = [r for r in rows if fits(model, fmt, r["messages"], max_new)]
    if len(kept) < len(rows):
        print(f"{what}：{len(rows) - len(kept)} / {len(rows)} 道的提示加上 {max_new} 个生成的词超过了上下文 {model.cfg.max_seq_len}，跳过", flush=True)
    if not kept:
        raise ValueError(f"{what}没有一道放得进上下文 {model.cfg.max_seq_len}")
    return kept


def balanced_tasks(rows,limit):
    """Round-robin categories so a prefix-limited evaluation covers every category."""
    pools={}
    for row in rows:pools.setdefault(row.get('category') or row.get('domain') or row['reward'],[]).append(row)
    selected=[]
    for offset in range(max(map(len,pools.values()),default=0)):
        for pool in pools.values():
            if offset<len(pool):
                selected.append(pool[offset])
                if len(selected)==limit:return selected
    return selected


def cut_at(ids: list[int], stop: int) -> tuple[list[int], bool]:
    """截到第一个停止符（包括它）为止；没有停止符就是没写完。"""
    return (ids[: ids.index(stop) + 1], True) if stop in ids else (ids, False)


def sample_group(model: LanguageModel, fmt: ChatFormat, messages: list[dict], n: int, max_new: int, temperature: float = 1.0,
                 top_k: int | None = None, generator: torch.Generator | None = None, fast: bool | None = None,
                 return_logprobs: bool = False) -> list[Episode]:
    """同一条提示采 n 个回答（同一条提示长度一样，可以整批一起生成）。"""
    device = next(model.parameters()).device
    prompt = fmt.prompt(messages)
    idx = torch.tensor([prompt] * n, device=device)
    lps_rows = None
    if return_logprobs:
        try:
            out, lps = generate(model, idx, max_new, temperature=temperature, top_k=top_k, eos_id=fmt.end,
                                generator=generator, fast=fast, return_logprobs=True)
            lps_rows = lps.tolist()
        except TypeError:
            out = generate(model, idx, max_new, temperature=temperature, top_k=top_k, eos_id=fmt.end, generator=generator, fast=fast)
    else:
        out = generate(model, idx, max_new, temperature=temperature, top_k=top_k, eos_id=fmt.end, generator=generator, fast=fast)
    episodes = []
    prompt_pad = [0.0] * max(0, len(prompt) - 1)
    for row_idx, row in enumerate(out[:, len(prompt):].tolist()):
        resp, finished = cut_at(row, fmt.end)
        old_lp = (prompt_pad + lps_rows[row_idx][:len(resp)]) if lps_rows is not None else None
        episodes.append(Episode(prompt + resp, [0] * len(prompt) + [1] * len(resp), len(prompt), finished,
                                text=fmt.answer(resp), old_logprobs=old_lp))
    return episodes


def sample_batch(model: LanguageModel, fmt: ChatFormat, messages_list: list[list[dict]], n: int, max_new: int,
                 temperature: float = 1.0, top_k: int | None = None, generator: torch.Generator | None = None,
                 fast: bool | None = None, return_logprobs: bool = False) -> list[list[Episode]]:
    """跨多条提示联合批量采样：在启用 fast 路径时零填充合并解码，否则回退为逐题 sample_group。"""
    if not messages_list:
        return []
    device = next(model.parameters()).device
    use_fast = (fast is not False) and (fast or device.type == "cuda")
    if use_fast and len(messages_list) > 1:
        from inference.fast import FastGenerator
        prompts = [fmt.prompt(m) for m in messages_list]
        fg = FastGenerator(model, compile=False)
        res = fg.generate_batch(prompts, n, max_new, temperature=temperature, top_k=top_k,
                                eos_id=fmt.end, generator=generator, return_logprobs=return_logprobs)
        seqs_by_prompt, lps_by_prompt = res if return_logprobs else (res, None)
        groups = []
        for pi, (prompt, raw_rows) in enumerate(zip(prompts, seqs_by_prompt)):
            prompt_pad = [0.0] * max(0, len(prompt) - 1)
            group = []
            for ri, row in enumerate(raw_rows):
                resp, finished = cut_at(row, fmt.end)
                old_lp = (prompt_pad + lps_by_prompt[pi][ri][:len(resp)]) if lps_by_prompt is not None else None
                group.append(Episode(prompt + resp, [0] * len(prompt) + [1] * len(resp), len(prompt), finished,
                                     text=fmt.answer(resp), old_logprobs=old_lp))
            groups.append(group)
        return groups
    return [sample_group(model, fmt, m, n, max_new, temperature, top_k, generator, fast=fast, return_logprobs=return_logprobs)
            for m in messages_list]


def run_code_rlef(model: LanguageModel, fmt: ChatFormat, task: dict, max_new: int, max_turns: int = 2,
                  temperature: float = 1.0, top_k: int | None = None, generator: torch.Generator | None = None,
                  fast: bool | None = None, timeout: float = 5.0, public_cases: int = 2, checker=None) -> Episode:
    """2 轮执行反馈自调试（RLEF）：Turn 1 跑语法和公开样例；失败则回传报错信息（learn=0）并在 Turn 2 修复。"""
    if checker is None:
        from .rewards import code as code_reward
        checker = lambda txt, t: code_reward.check_public_feedback(txt, t, public_cases=public_cases, timeout=timeout)
    device = next(model.parameters()).device
    ids = fmt.prompt(task["messages"])
    learn = [0] * len(ids)
    prompt_len, turns, finished = len(ids), [], False
    for turn_idx in range(max_turns):
        room = min(max_new, model.cfg.max_seq_len - len(ids))
        if room <= 0:
            break
        out = generate(model, torch.tensor([ids], device=device), room, temperature=temperature, top_k=top_k,
                       eos_id=fmt.end, generator=generator, fast=fast)
        resp, done = cut_at(out[0, len(ids):].tolist(), fmt.end)
        ids, learn = ids + resp, learn + [1] * len(resp)
        text = fmt.answer(resp)
        turns.append(dict(text=text, calls=[], broken=[], results=[]))
        if not done or turn_idx + 1 >= max_turns:
            finished = done
            break
        ok, feedback = checker(text, task)
        turns[-1]["results"] = [feedback] if feedback else []
        if ok:
            finished = True
            break
        msg = f"公开样例未通过，请修复代码后重新完整输出：\n{feedback}"
        back = fmt.tool_turn(msg)
        if len(ids) + len(back) >= model.cfg.max_seq_len:
            break
        ids, learn = ids + back, learn + [0] * len(back)
    return Episode(ids, learn, prompt_len, finished, turns, turns[-1]["text"] if turns else "")


def run_agent(model: LanguageModel, fmt: ChatFormat, messages: list[dict], env, max_new: int, max_turns: int = 4,
              temperature: float = 1.0, top_k: int | None = None, generator: torch.Generator | None = None,
              fast: bool | None = None) -> Episode:
    """带工具的多轮：模型写一轮；里面有工具调用就交给 env 执行，把结果作为 tool 一轮接回去，再让模型往下写。
    没有工具调用、写满轮数、或者超出长度时结束。env.call(name, arguments) 返回工具结果的文字。"""
    device = next(model.parameters()).device
    ids = fmt.prompt(messages)
    learn = [0] * len(ids)
    prompt_len, turns, finished = len(ids), [], False
    for _ in range(max_turns):
        room = min(max_new, model.cfg.max_seq_len - len(ids))
        if room <= 0:
            break
        out = generate(model, torch.tensor([ids], device=device), room, temperature=temperature, top_k=top_k, eos_id=fmt.end,
                       generator=generator, fast=fast)
        resp, done = cut_at(out[0, len(ids):].tolist(), fmt.end)
        ids, learn = ids + resp, learn + [1] * len(resp)
        text, calls, broken = fmt.parse_turn(resp,allow_plain_calls=True)
        turn = dict(text=text, calls=calls, broken=broken, results=[])
        turns.append(turn)
        if not done:
            break
        if not calls and not broken:
            finished = True
            break
        results = [env.call(c["name"], c["arguments"]) for c in calls] + [f"工具调用格式错误：{b[:200]}" for b in broken]
        turn["results"] = results
        back = fmt.tool_turn("\n".join(results))
        if len(ids) + len(back) >= model.cfg.max_seq_len:
            break
        ids, learn = ids + back, learn + [0] * len(back)
    return Episode(ids, learn, prompt_len, finished, turns, turns[-1]["text"] if turns else "")


def collate(episodes: list[Episode], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """拼成右边补齐的一批：(输入, 目标, 目标位置是否要训练)，形状都是 (B, 最长 - 1)。"""
    longest = max(len(e.ids) for e in episodes)
    ids = torch.full((len(episodes), longest), PAD, dtype=torch.long)
    learn = torch.zeros((len(episodes), longest), dtype=torch.bool)
    for i, e in enumerate(episodes):
        ids[i, : len(e.ids)] = torch.tensor(e.ids)
        learn[i, : len(e.learn)] = torch.tensor(e.learn, dtype=torch.bool)
    return ids[:, :-1].to(device), ids[:, 1:].to(device), learn[:, 1:].to(device)


def collate_old_logprobs(episodes: list[Episode], max_t: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """把 Episode.old_logprobs 整理成 (B, max_t) 张量和每行是否已有旧对数概率的掩码 (B,)。"""
    out = torch.zeros((len(episodes), max_t), dtype=torch.float32)
    has_old = torch.zeros(len(episodes), dtype=torch.bool)
    for i, ep in enumerate(episodes):
        if ep.old_logprobs is not None:
            length = min(len(ep.old_logprobs), max_t)
            if length > 0:
                out[i, :length] = torch.tensor(ep.old_logprobs[:length], dtype=torch.float32)
            has_old[i] = True
    return out.to(device), has_old.to(device)


@torch.no_grad()
def compute_rollout_logprobs(model: LanguageModel, episodes: list[Episode], micro_batch: int, device: torch.device,
                             temperature: float = 1.0, top_k: int | None = None) -> None:
    """为缺失 old_logprobs 的在线采样轨迹（例如多轮工具或回退解码路径）补全与采样分布一致的对数概率。"""
    missing = [ep for ep in episodes if not ep.is_offpolicy and ep.old_logprobs is None and len(ep.ids) > 1]
    if not missing:
        return
    was_training = model.training
    model.eval()
    try:
        for start in range(0, len(missing), micro_batch):
            chunk = missing[start:start + micro_batch]
            x, y, _ = collate(chunk, device)
            logits = model(x).logits.float() / max(1e-6, temperature)
            if top_k is not None and top_k > 0:
                vals, indices = logits.topk(min(top_k, logits.size(-1)), dim=-1)
                logits = torch.full_like(logits, float("-inf")).scatter(-1, indices, vals)
            all_lp = F.log_softmax(logits, dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1).cpu()
            for row_idx, ep in enumerate(chunk):
                seq_len = len(ep.ids) - 1
                ep.old_logprobs = all_lp[row_idx, :seq_len].tolist()
    finally:
        model.train(was_training)


def token_logprobs(model: LanguageModel, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """每个位置上，模型给目标词的对数概率，(B, T)。"""
    logits = model(x).logits
    from lm.loss import token_log_probs
    return token_log_probs(logits, y)


def token_logprobs_and_entropy(model: LanguageModel, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """返回 (目标词对数概率, 每个位置的策略熵)，形状均为 (B, T)；熵在无梯度下计算。"""
    logits = model(x).logits
    from lm.loss import token_log_probs
    logp = token_log_probs(logits, y)
    with torch.no_grad():
        ls = F.log_softmax(logits.detach().float(), dim=-1)
        entropy = -(ls.exp() * ls).sum(-1)
    return logp, entropy
