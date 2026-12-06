"""RL：GRPO（带 Dr. GRPO 的修正），奖励可插拔——RLVR、agent RL、RLAIF 都用这一个脚本，区别只在题目文件。

    python -m training.train_rl --init out/small/sft/ckpt.pt --tasks data/rl_small.parquet --out out/small/rl --steps 200 \\
        --judge-url http://localhost:8000/v1

每一步：
  1. 抽 prompts_per_step 道题，每道采 group_size 个回答（agent 题按多轮跑工具）；
  2. 按每道题的 reward 字段打分（math / code / poetry / judge / agent，见 training/rewards）；
  3. 组内减去平均奖励得到优势值（Dr. GRPO：不除以标准差）；
  4. 损失 = −Σ 优势 × 模型自己写的词的对数概率 / (回答数 × max_new)，分母是常数（Dr. GRPO：不按回答长度归一化，免得偏爱长回答）。
     完全在线：每批回答只用来更新一次，所以不需要重要性采样比和截断。

题目数据（parquet，一行一道题）：
    messages   提示，[{role, content}]，不含要模型写的回答
    reward     math / code / poetry / judge / agent / choice / reading / cloze / instruct / logic
    answer     math、agent、choice、cloze 用的标准答案；reading 是参考答案的 JSON 列表
    tests      code 用的测试（Python assert）
    form       poetry 的体裁（五绝、七绝、五律、七律）
    domain     judge、poetry 用的评分领域（通用、写作、古文、诗词）
    reference  judge 可选的参考答案（比如鲁迅续写的原文）
    tools、documents   agent 题能用的工具和检索资料
    constraints  instruct 题的约束（JSON 列表，见 training/rewards/instruct.py）
    gym、entry   logic 题的题型名和生成时的那一条（reasoning-gym）
全部参数见文件末尾的 parse_args。
"""
import argparse
from collections import Counter
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from inference.template import ChatFormat
from inference.tokenizer import DEFAULT_MODEL, Tokenizer
from lm.loss import stable_cross_entropy

from .rewards import calibration as calibration_reward
from .rewards import choice as choice_reward
from .rewards import code as code_reward
from .rewards import exact as exact_reward
from .rewards import instruct as instruct_reward
from .rewards import judge as judge_mod
from .rewards import logic as logic_reward
from .rewards import match as match_reward
from .rewards import math as math_reward
from .rewards import poetry as poetry_reward
from .rewards import tools as tool_reward
from .rewards.tools import ToolEnv
from .rollout import (Episode, PlainFormat, balanced_tasks, collate, collate_old_logprobs, compute_rollout_logprobs,
                      keep_fitting, run_agent, run_code_rlef, sample_batch, sample_group, token_logprobs,
                      token_logprobs_and_entropy)
from .trainer_utils import (find_stage, add_optimizer_args, autocast, load_checkpoint, load_model, optimizers_from_args, pick_device, resume,
                            restore_rng, rng_state, save_checkpoint, set_lr_scale, setup_device, step_optimizers)

# 程序判分的题：奖励函数 reward(episode, task) -> [-1, 1] 或 [0, 1]
PROGRAM_REWARDS = {
    "math": math_reward.reward,
    "math_strict": math_reward.strict_reward,
    "math_verified": math_reward.verified_reward,
    "math_steps": math_reward.process_reward,
    "math_tir": math_reward.tir_reward,
    "code": code_reward.reward,
    "code_rlef": code_reward.rlef_reward,
    "agent": tool_reward.reward,
    "choice": choice_reward.reward,
    "reading": match_reward.reading_reward,
    "cloze": match_reward.cloze_reward,
    "instruct": instruct_reward.reward,
    "logic": logic_reward.reward,
    "exact": exact_reward.reward,
    "calibration": calibration_reward.reward,
}
KINDS = tuple(PROGRAM_REWARDS) + ("poetry", "judge")  # 后两种要评审模型


def load_tasks(path: str,allowed=None) -> list[dict]:
    tasks=[row for filename in path.split(',') for row in pq.read_table(filename).to_pylist()]
    if allowed:tasks=[row for row in tasks if row.get('reward') in allowed]
    for i, t in enumerate(tasks):
        if t.get("reward") not in KINDS:
            raise ValueError(f"第 {i} 道题的 reward 是 {t.get('reward')!r}，只能是 {'、'.join(KINDS)}")
        if not t.get("messages"):
            raise ValueError(f"第 {i} 道题没有 messages")
    return tasks


def last_user(messages: list[dict]) -> str:
    return next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")


def _parse_rubrics(raw) -> list[dict] | None:
    if not raw:
        return None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return None
    return raw if isinstance(raw, list) and raw else None


def score(tasks: list[dict], groups: list[list[Episode]], judge=None, meter_weight: float = 0.4,
          code_workers: int = 4, code_partial_reward: bool = True, code_turn_penalty: float = 0.05) -> list[list[float]]:
    """给每个回答打分。code / code_rlef 并发沙箱评测；judge、RaR rubric 与 poetry 并发发给评审模型。"""
    rewards = [[0.0] * len(g) for g in groups]
    pending = []         # (ti, ei, question, answer, domain, reference)
    pending_rubrics = [] # (ti, ei, question, answer, rubrics, domain, reference)
    code_items = []      # (ti, ei, ep, task)
    for ti, (task, group) in enumerate(zip(tasks, groups)):
        kind = task["reward"]
        if kind in ("code", "code_rlef"):
            for ei, ep in enumerate(group):
                code_items.append((ti, ei, ep, task))
            continue
        for ei, ep in enumerate(group):
            if kind in PROGRAM_REWARDS:
                rewards[ti][ei] = PROGRAM_REWARDS[kind](ep, task)
            else:
                domain = task.get("domain") or ("诗词" if kind == "poetry" else "通用")
                question = last_user(task['messages']) if len(task['messages']) == 1 else json.dumps(task['messages'], ensure_ascii=False)
                rubrics = _parse_rubrics(task.get("rubrics")) if kind == "judge" else None
                if rubrics is not None:
                    pending_rubrics.append((ti, ei, question, ep.text, rubrics, domain, task.get("reference")))
                else:
                    pending.append((ti, ei, question, ep.text, domain, task.get("reference")))

    if code_items:
        with ThreadPoolExecutor(max_workers=max(1, code_workers)) as pool:
            code_details = list(pool.map(lambda it: code_reward.evaluate_detailed(it[2], it[3]), code_items))
        by_task: dict[int, list[tuple[int, Episode, dict]]] = {}
        for (ti, ei, ep, _), det in zip(code_items, code_details):
            by_task.setdefault(ti, []).append((ei, ep, det))
        for ti, entries in by_task.items():
            task = tasks[ti]
            entries.sort(key=lambda x: x[0])
            eps = [e[1] for e in entries]
            dets = [e[2] for e in entries]
            task_scores = code_reward.score_group_calibrated(
                eps, task, partial_on_all_zero=code_partial_reward, details=dets
            )
            for (ei, ep, det), s in zip(entries, task_scores):
                if task["reward"] == "code_rlef" and det["passed_all"]:
                    extra_turns = max(0, len(getattr(ep, "turns", [])) - 1)
                    s = max(0.0, s - code_turn_penalty * extra_turns)
                rewards[ti][ei] = s

    if pending or pending_rubrics:
        if judge is None:
            raise ValueError("有 judge 或 poetry 题，但没有给评审模型（--judge-url）")
    if pending:
        scores = judge.score([p[2:] for p in pending])
        if any(s is None for s in scores):
            raise RuntimeError('Judge response missing/invalid; refusing to turn a service failure into a training reward: '
                               + repr(getattr(judge, 'last_errors', [])[-3:]))
        for (ti, ei, *_), s in zip(pending, scores):
            task, ep = tasks[ti], groups[ti][ei]
            if task["reward"] == "judge":
                rewards[ti][ei] = judge_mod.to_reward(s)
            else:  # 诗词：格律分（程序）和评审分加权；格律不过关时评审分最多算一半
                meter = poetry_reward.check(ep.text, task["form"])
                judged = 0.0 if s is None else (s - 1) / 9
                if not meter["shape"]:
                    judged *= 0.5
                rewards[ti][ei] = 2 * (meter_weight * meter["score"] + (1 - meter_weight) * judged) - 1
    if pending_rubrics:
        r_scores = judge.score_rubrics([p[2:] for p in pending_rubrics])
        if any(s is None for s in r_scores):
            raise RuntimeError('Judge rubric response missing/invalid; refusing to turn a service failure into a training reward: '
                               + repr(getattr(judge, 'last_errors', [])[-3:]))
        for (ti, ei, _, _, rubrics, _, _), checks in zip(pending_rubrics, r_scores):
            rewards[ti][ei] = judge_mod.rubric_to_reward(checks, rubrics)
    return rewards


def overlong_penalty(resp_len: int, finished: bool, max_new: int, penalty: float, buffer_frac: float = 0.2) -> float:
    """DAPO 软超长惩罚：未写完或超过 max_new 扣满；进入尾部缓冲区间内按长度线性扣分。"""
    if penalty <= 0.0:
        return 0.0
    if not finished or resp_len >= max_new:
        return penalty
    buf = max(1, int(round(max_new * max(0.0, min(0.95, buffer_frac)))))
    start = max(0, max_new - buf)
    if resp_len <= start:
        return 0.0
    return penalty * (resp_len - start) / max(1, max_new - start)


def advantages(rewards: list[float], normalize: bool = False) -> list[float]:
    """Dr. GRPO：组内减平均，不除以标准差。"""
    if not rewards or max(rewards) - min(rewards) <= 1e-12:
        return [0.0] * len(rewards)
    mean = sum(rewards) / len(rewards)
    scale = (sum((r - mean)**2 for r in rewards) / len(rewards))**.5 if normalize else 1.
    return [(r - mean) / max(scale, 1e-8) for r in rewards]


def policy_loss(model, episodes: list[Episode], advs: list[float], norm: float, micro_batch: int, device,
                reference=None, kl_beta: float = 0., grpo: bool = False, metrics=None,
                loss_type: str = "cispo", clip_low: float = 0.2, clip_high: float = 0.28,
                tis_cap: float = 2.0, sapo_tau_pos: float = 1.0, sapo_tau_neg: float = 1.05,
                luffy_gamma: float = 0.1) -> float:
    """对一批回答做反向传播（梯度累积在模型参数上），返回损失数值。支持 reinforce / cispo / ppo / gspo / sapo 与 LUFFY。"""
    total = kl_total = entropy_total = ratio_total = 0.0
    token_count = clip_count = 0
    for start in range(0, len(episodes), micro_batch):
        chunk, a = episodes[start:start + micro_batch], torch.tensor(advs[start:start + micro_batch], device=device, dtype=torch.float32)
        x, y, learn = collate(chunk, device)
        with autocast(device):
            logp, entropy = token_logprobs_and_entropy(model, x, y)
            if reference is not None:
                with torch.no_grad():
                    ref = token_logprobs(reference, x, y)
        logp_f = logp.float()
        old_lp, has_old = collate_old_logprobs(chunk, logp_f.size(1), device)
        eff_old = torch.where(has_old[:, None], old_lp, logp_f.detach())
        log_ratio = (logp_f - eff_old).clamp(-20.0, 20.0)
        ratio = log_ratio.exp()
        adv_t = a[:, None]
        off_mask = torch.tensor([bool(ep.is_offpolicy) for ep in chunk], device=device, dtype=torch.bool)[:, None]

        if loss_type == "reinforce":
            surr_on = adv_t * logp_f
            clipped_tok = torch.zeros_like(learn)
        elif loss_type == "cispo":
            clipped_r = ratio.detach().clamp(1.0 - clip_low, 1.0 + clip_high).clamp(max=tis_cap)
            surr_on = adv_t * clipped_r * logp_f
            hi = min(1.0 + clip_high, tis_cap)
            clipped_tok = (ratio.detach() < (1.0 - clip_low)) | (ratio.detach() > hi)
        elif loss_type == "ppo":
            r_det = ratio.detach()
            tis_scale = torch.where(r_det > tis_cap, tis_cap / r_det.clamp_min(1e-6), torch.ones_like(r_det))
            unclipped = ratio * adv_t
            clipped = ratio.clamp(1.0 - clip_low, 1.0 + clip_high) * adv_t
            surr_on = tis_scale * torch.minimum(unclipped, clipped)
            clipped_tok = ((adv_t >= 0) & (r_det > 1.0 + clip_high)) | ((adv_t < 0) & (r_det < 1.0 - clip_low))
        elif loss_type == "gspo":
            tok_cnt = learn.sum(1, keepdim=True).clamp_min(1)
            seq_log_ratio = ((log_ratio * learn).sum(1, keepdim=True) / tok_cnt).clamp(-20.0, 20.0)
            seq_r = seq_log_ratio.exp()
            sr_det = seq_r.detach()
            tis_scale = torch.where(sr_det > tis_cap, tis_cap / sr_det.clamp_min(1e-6), torch.ones_like(sr_det))
            surr_on = tis_scale * torch.minimum(seq_r * adv_t, seq_r.clamp(1.0 - clip_low, 1.0 + clip_high) * adv_t)
            clipped_tok = ((sr_det < 1.0 - clip_low) | (sr_det > 1.0 + clip_high)).expand_as(learn)
        elif loss_type == "sapo":
            tau = torch.where(adv_t >= 0, sapo_tau_pos, sapo_tau_neg)
            surr_on = adv_t * (4.0 / tau) * torch.sigmoid(tau * (ratio - 1.0))
            clipped_tok = (ratio.detach() - 1.0).abs() > clip_high
        else:
            raise ValueError(f"未知的 RL 损失类型：{loss_type!r}")

        if off_mask.any():
            p_tok = logp_f.exp()
            surr_off = adv_t * (p_tok / (p_tok + max(1e-6, luffy_gamma)))
            surr = torch.where(off_mask, surr_off, surr_on)
        else:
            surr = surr_on

        values = -surr
        if reference is not None:
            delta = torch.where(learn, (ref.float() - logp_f).clamp(-20.0, 20.0), 0.)
            kl = torch.expm1(delta) - delta
            values = values + kl_beta * kl * (~off_mask).float()
            kl_total += float((kl.detach() * learn * (~off_mask)).sum())

        entropy_total += float((entropy * learn).sum())
        ratio_total += float((ratio.detach() * learn).sum())
        clip_count += int((clipped_tok & learn).sum())
        token_count += int(learn.sum())

        per_sequence = (values * learn).sum(1)
        if grpo:
            per_sequence = per_sequence / learn.sum(1).clamp_min(1)
        loss = per_sequence.sum() / norm
        if not bool(torch.isfinite(loss)):
            raise RuntimeError('Non-finite RL policy loss; optimizer not updated')
        loss.backward()
        total += loss.item()
    if metrics is not None:
        denom = max(1, token_count)
        metrics['sampled_kl'] = kl_total / denom
        metrics['policy_entropy'] = entropy_total / denom
        metrics['mean_is_ratio'] = ratio_total / denom
        metrics['clip_fraction'] = clip_count / denom
    return total


def _rollout_tasks(model, fmt, batch: list[dict], group_size: int, max_new: int, max_turns: int,
                   temperature: float, top_k: int | None, gen, batched: bool, eager: bool,
                   device, micro_batch: int, return_logprobs: bool = True) -> list[list[Episode]]:
    """统一分派常规题（合并批量采样）、agent/math_tir（多轮工具）、code_rlef（2 轮自调试）的采样。"""
    groups: list[list[Episode] | None] = [None] * len(batch)
    std_indices = [i for i, t in enumerate(batch) if t["reward"] not in ("agent", "math_tir", "code_rlef")]
    if std_indices:
        std_msgs = [batch[i]["messages"] for i in std_indices]
        fast_flag = False if eager else None
        with autocast(device):
            if batched and len(std_msgs) > 1:
                std_groups = sample_batch(model, fmt, std_msgs, group_size, max_new, temperature, top_k, gen,
                                          fast=fast_flag, return_logprobs=return_logprobs)
            else:
                std_groups = [sample_group(model, fmt, m, group_size, max_new, temperature, top_k, gen,
                                           fast=fast_flag, return_logprobs=return_logprobs) for m in std_msgs]
        for idx, grp in zip(std_indices, std_groups):
            groups[idx] = grp

    for i, task in enumerate(batch):
        if groups[i] is not None:
            continue
        kind = task["reward"]
        fast_flag = False if eager else None
        with autocast(device):
            if kind in ("agent", "math_tir"):
                env_task = task if kind == "agent" or task.get("tools") else {**task, "tools": ["python", "calculator"]}
                mode = "math_tir" if kind == "math_tir" else "agent"
                env = ToolEnv(env_task, mode=mode)
                messages = [{"role": "system", "content": env.describe()}] + [m for m in task["messages"] if m["role"] != "system"]
                groups[i] = [run_agent(model, fmt, messages, ToolEnv(env_task, mode=mode), max_new, max_turns,
                                       temperature, top_k, gen, fast=fast_flag)
                             for _ in range(group_size)]
            else:
                groups[i] = [run_code_rlef(model, fmt, task, max_new, max_turns=min(2, max_turns),
                                           temperature=temperature, top_k=top_k, generator=gen, fast=fast_flag)
                             for _ in range(group_size)]

    out_groups: list[list[Episode]] = [g for g in groups if g is not None]
    if return_logprobs:
        all_eps = [ep for g in out_groups for ep in g]
        compute_rollout_logprobs(model, all_eps, micro_batch=micro_batch, device=device, temperature=temperature, top_k=top_k)
    return out_groups


def _relift_sft_loss(model, fmt, tasks: list[dict], micro_batch: int, device, weight: float) -> float:
    """ReLIFT：对全 0 困难题的参考解做一小步低权重在线 SFT 补救冷启动。"""
    eps = []
    for t in tasks:
        sol = str(t.get("solution") or "").strip()
        if not sol:
            continue
        prompt = fmt.prompt(t["messages"])
        ans = fmt.tok.encode(sol) + [fmt.end]
        if len(prompt) + len(ans) <= model.cfg.max_seq_len:
            eps.append(Episode(prompt + ans, [0] * len(prompt) + [1] * len(ans), len(prompt), True))
    if not eps:
        return 0.0
    total = 0.0
    n_tok = sum(sum(e.learn) for e in eps)
    for start in range(0, len(eps), micro_batch):
        x, y, learn = collate(eps[start:start + micro_batch], device)
        targets = torch.where(learn, y, -1)
        with autocast(device):
            logits = model(x).logits
        loss = weight * stable_cross_entropy(logits, targets, ignore_index=-1, reduction="sum") / max(1, n_tok)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Non-finite ReLIFT SFT loss")
        loss.backward()
        total += float(loss.item())
    return total


def evaluate_policy(model, fmt, tasks, cfg, out, step, judge=None):
    """Fixed held-out questions and sampling seeds, without updating the actor."""
    device = next(model.parameters()).device
    gen = torch.Generator(device=device).manual_seed(cfg.seed + 1_000_003) if device.type in ('cpu', 'cuda') else None
    rows = []
    selected=balanced_tasks(tasks,cfg.eval_limit)
    groups = _rollout_tasks(model, fmt, selected, cfg.eval_samples, cfg.max_new, cfg.max_turns,
                            cfg.temperature, cfg.top_k or None, gen,
                            batched=False, eager=cfg.eager_rollout, device=device,
                            micro_batch=cfg.micro_batch, return_logprobs=False)
    all_rewards = score(selected, groups, judge, cfg.poetry_meter_weight,
                        code_workers=cfg.code_workers, code_partial_reward=False)
    for task, group, rewards in zip(selected, groups, all_rewards):
        rows.append(dict(prompt=task['messages'][0]['content'], answer=task.get('answer'), category=task.get('category'), kind=task['reward'],
                         rewards=rewards, responses=[e.text for e in group], finished=[e.finished for e in group]))
        if len(rows)%8==0:print('HELDOUT_PROGRESS',step,len(rows),min(len(tasks),cfg.eval_limit),flush=True)
    parsed=[math_reward.strict_answer(text) for row in rows if row['kind'] in ('math','math_strict','math_verified','math_tir') for text in row['responses']]
    counts=Counter(p for p in parsed if p is not None)
    expected=Counter(str(row['answer']) for row in rows)
    report = dict(step=step,questions=len(rows),samples_per_question=cfg.eval_samples,seed=cfg.seed+1_000_003,
                  temperature=cfg.temperature,top_k=cfg.top_k,mean_reward=sum(sum(r['rewards']) for r in rows)/(len(rows)*cfg.eval_samples),
                  any_positive_reward_at_n=sum(max(r['rewards']) > 0 for r in rows)/len(rows),
                  finished_fraction=sum(sum(r['finished']) for r in rows)/(len(rows)*cfg.eval_samples),
                  parsed_fraction=sum(p is not None for p in parsed)/len(parsed) if parsed else None,top_answers=counts.most_common(8),
                  best_constant_answer_reward=max(expected.values())/len(rows),rows=rows)
    report['by_kind'] = {}
    for kind in sorted({r['kind'] for r in rows}):
        selected_rows = [r for r in rows if r['kind'] == kind]
        values = [v for r in selected_rows for v in r['rewards']]
        entry = dict(questions=len(selected_rows), mean_reward=sum(values)/len(values))
        if kind in PROGRAM_REWARDS:
            entry['perfect_reward_fraction'] = sum(v >= 1. - 1e-8 for v in values)/len(values)
            entry['perfect_reward_at_n'] = sum(max(r['rewards']) >= 1. - 1e-8 for r in selected_rows)/len(selected_rows)
        report['by_kind'][kind] = entry
        if kind == 'math_steps':
            from types import SimpleNamespace
            pairs = [(text, task) for task, row in zip(balanced_tasks(tasks, cfg.eval_limit), rows)
                     if task['reward'] == kind for text in row['responses']]
            entry['final_answer_accuracy'] = sum(math_reward.strict_reward(SimpleNamespace(text=t), q) for t, q in pairs) / len(pairs)
            entry['verified_step_fraction'] = sum(math_reward.step_credit(t, q) for t, q in pairs) / len(pairs)
    path = out/('baseline.json' if step == 0 else f'eval-step-{step}.json')
    temporary=path.with_suffix('.json.tmp');temporary.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');temporary.replace(path)
    print('HELDOUT',json.dumps({k:v for k,v in report.items() if k!='rows'}),flush=True)
    return report


def train(cfg, judge=None) -> dict:
    """跑完 RL，返回最后一步的统计。cfg 是 parse_args 的结果；judge 可以直接传一个 Judge（测试时用假的），不传就按 --judge-url 建。"""
    device = pick_device(cfg.device)
    setup_device(device)
    if cfg.gpu_memory_fraction:
        if device.type!='cuda' or not 0<cfg.gpu_memory_fraction<=1:raise ValueError('Invalid CUDA memory fraction')
        torch.cuda.set_per_process_memory_fraction(cfg.gpu_memory_fraction,device.index)
    torch.manual_seed(cfg.seed)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    if not cfg.resume and ((out/'ckpt.pt').exists() or (out/'log.jsonl').exists()):
        raise ValueError('RL output already contains a run; choose another --out to preserve it')
    if cfg.resume and not (out/'ckpt.pt').exists():
        raise FileNotFoundError('--resume requires an RL checkpoint')
    if Path(cfg.init).resolve().is_relative_to(out.resolve()):
        raise ValueError('RL initialization must be outside its training output directory')
    tasks = load_tasks(cfg.tasks,cfg.reward_kinds)
    if judge is None and cfg.judge_url:
        judge = judge_mod.Judge(cfg.judge_url, cfg.judge_model, timeout=cfg.judge_timeout, workers=cfg.judge_workers)
    model = load_model(Path(cfg.init), device)
    model.gradient_checkpointing = device.type == 'cuda'
    model.checkpoint_policy = 'selective'
    model.engram_dropout_enabled = bool(cfg.keep_engram_dropout)
    fmt = (PlainFormat if cfg.prompt_format == 'plain' else ChatFormat)(Tokenizer(cfg.tokenizer))
    if cfg.prompt_format == 'plain' and any(t['reward'] in ('agent', 'math_tir', 'code_rlef') for t in tasks):
        raise ValueError('Agent / TIR / RLEF tasks require the chat template')
    tasks = keep_fitting(model, fmt, tasks, cfg.max_new, "RL 题目")
    base_weights = None
    if cfg.balanced_kinds or cfg.balanced_categories:
        labels=[(t.get('category') or t.get('domain') or t['reward'])
                if cfg.balanced_categories else t['reward'] for t in tasks]
        counts=Counter(labels)
        base_weights=np.array([1/counts[label] for label in labels],dtype=np.float64)
        base_weights/=base_weights.sum()
        print('Sampling strata:', dict(counts), flush=True)
    reference = load_model(Path(cfg.init), device).eval().requires_grad_(False) if cfg.kl_beta else None
    if cfg.attention_backend=='cudnn':
        from lm.layers.attention import prepare_cudnn_attention
        prepare_cudnn_attention()
    for network in [model,reference]:
        if network is not None:
            for block in network.blocks:
                block.attn.backend=cfg.attention_backend
                # Match rollout/eval and gradient log-probability arithmetic.
                block.attn.fuse_qkv=False
    active_opt = ('adamw' if cfg.prompts_per_step <= 16 else 'muon') if cfg.policy_optimizer == 'auto' else cfg.policy_optimizer
    if active_opt == 'adamw':
        from lm.layers.moe import MoE
        if model.memory is not None and cfg.engram_lr_scale <= 0.0:
            model.memory.table.weight.requires_grad_(False)
        engram_params = [model.memory.table.weight] if (model.memory is not None and cfg.engram_lr_scale > 0.0) else []
        engram_ids = {id(p) for p in engram_params}
        other_params = [p for p in model.parameters() if p.requires_grad and id(p) not in engram_ids]
        param_groups = []
        if other_params:
            param_groups.append(dict(params=other_params, lr=cfg.learning_rate, base_lr=cfg.learning_rate, name="actor"))
        if engram_params:
            param_groups.append(dict(params=engram_params, lr=cfg.learning_rate * cfg.engram_lr_scale,
                                     base_lr=cfg.learning_rate * cfg.engram_lr_scale, name="engram"))
        optimizers = [torch.optim.AdamW(param_groups, lr=cfg.learning_rate, weight_decay=0., fused=device.type=='cuda')]
        if any(isinstance(m, MoE) for m in model.modules()):
            optimizers[0].register_step_post_hook(lambda optimizer, args, kwargs: model.update_balance())
    else:
        if cfg.engram_lr_scale <= 0.0:
            cfg.freeze_engram = True
        optimizers = optimizers_from_args(model, cfg)
        if 0.0 < cfg.engram_lr_scale < 1.0:
            for opt in optimizers:
                for group in opt.param_groups:
                    if group.get("name") == "engram":
                        group["lr"] *= cfg.engram_lr_scale
                        group["base_lr"] *= cfg.engram_lr_scale
    start_step = resume(out / 'ckpt.pt', model, optimizers, device) if cfg.resume else 0
    (out / "config.json").write_text(json.dumps({"rl": vars(cfg),"steps":cfg.steps, "resolved_optimizer": active_opt,
                                                 "model": json.loads(model.cfg.to_json())}, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    rng = np.random.default_rng(cfg.seed)
    gen = torch.Generator(device=device).manual_seed(cfg.seed) if device.type in ('cpu','cuda') else None
    best_reward, best_step = -float('inf'), 0
    total_learned_groups = 0
    task_ema = [0.5] * len(tasks)
    hard_pool: list[dict] = []
    if cfg.resume:
        state = load_checkpoint(out / 'ckpt.pt', torch.device('cpu'), mmap=True)
        previous = state.get('rl_config', {})
        for key in ('tasks', 'init', 'seed', 'prompt_format', 'tokenizer', 'policy_optimizer',
                    'prompts_per_step', 'group_size', 'max_new', 'temperature', 'top_k', 'algorithm', 'kl_beta',
                    'reward_kinds', 'balanced_kinds', 'balanced_categories', 'best_trained_only'):
            default = False if key in ('balanced_kinds', 'balanced_categories', 'best_trained_only') else None
            if previous.get(key, default) != getattr(cfg, key):
                raise ValueError(f'RL resume changes the sampling/training contract: {key}')
        progress = state.get('rl_progress', {})
        rng.bit_generator.state = progress['sample_rng']
        if gen is not None:
            gen.set_state(progress['token_rng'])
        best_reward, best_step = progress.get('best_reward', best_reward), progress.get('best_step', 0)
        total_learned_groups = progress.get('total_learned_groups', 0)
        if isinstance(progress.get('task_ema'), list) and len(progress['task_ema']) == len(tasks):
            task_ema = list(progress['task_ema'])
        restore_rng(state.get('rng'))
        del state
    top_k = cfg.top_k or None
    evaluation = keep_fitting(model,fmt,load_tasks(cfg.eval_tasks,cfg.reward_kinds),cfg.max_new,'RL heldout') if cfg.eval_tasks else []
    if evaluation:
        train_prompts={json.dumps(t['messages'],sort_keys=True,ensure_ascii=False) for t in tasks}
        if any(json.dumps(t['messages'],sort_keys=True,ensure_ascii=False) in train_prompts for t in evaluation):
            raise ValueError('Training and evaluation prompts overlap')
        train_calculations={t['calculation'] for t in tasks if t.get('calculation')}
        if any(t.get('calculation') in train_calculations for t in evaluation):
            raise ValueError('Training and evaluation calculations overlap')
        train_components = {t['component'] for t in tasks if t.get('component')}
        if any(t.get('component') in train_components for t in evaluation):
            raise ValueError('Training and evaluation components overlap')
    print(f"设备 {device}；策略模型 {cfg.init}；{len(tasks)} 道题；每步 {cfg.prompts_per_step} 道 × {cfg.group_size} 个回答，共 {cfg.steps} 步", flush=True)
    stats = {}
    baseline=evaluate_policy(model,fmt,evaluation,cfg,out,0,judge) if evaluation and not cfg.resume else None
    if baseline and not cfg.best_trained_only:
        best_reward = baseline['mean_reward']
        save_checkpoint(out / 'best.pt', model, [], 0, rl_config=vars(cfg), heldout_reward=best_reward)
    if cfg.steps == 0:return stats
    writer = None
    if cfg.tensorboard or cfg.tensorboard_dir:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(cfg.tensorboard_dir or str(out/'tensorboard'),flush_secs=2)
        writer.add_text('run/config',json.dumps(vars(cfg),indent=2),0)
        if baseline:writer.add_scalar('rl/heldout_mean_reward',baseline['mean_reward'],0)
    try:
        with open(out / "log.jsonl", "a", encoding="utf-8") as log:
            for step in range(start_step, cfg.steps):
                t0 = time.perf_counter()
                target_prompts = min(cfg.prompts_per_step, len(tasks))
                if cfg.difficulty_curriculum:
                    ema_arr = np.asarray(task_ema, dtype=np.float64)
                    diff_w = 0.15 + 4.0 * ema_arr * (1.0 - ema_arr)
                    weights = (base_weights * diff_w) if base_weights is not None else diff_w
                    weights = weights / weights.sum()
                else:
                    weights = base_weights

                seen_indices: set[int] = set()
                active_rows: list[tuple[int, dict, list[Episode], list[float]]] = []
                fallback_rows: list[tuple[int, dict, list[Episode], list[float]]] = []
                luffy_injected = 0
                rounds = max(1, cfg.dynamic_sampling_rounds)
                for rnd_i in range(rounds):
                    avail = [i for i in range(len(tasks)) if i not in seen_indices]
                    if not avail:
                        break
                    need = min(target_prompts, len(avail))
                    if weights is None:
                        picked_idx = rng.choice(avail, size=need, replace=False).tolist()
                    else:
                        sub_w = np.asarray([weights[i] for i in avail], dtype=np.float64)
                        sub_w = sub_w / sub_w.sum() if sub_w.sum() > 0 else np.full(len(avail), 1.0 / len(avail))
                        picked_idx = rng.choice(avail, size=need, replace=False, p=sub_w).tolist()
                    seen_indices.update(picked_idx)
                    sub_batch = [tasks[i] for i in picked_idx]
                    sub_groups = _rollout_tasks(
                        model, fmt, sub_batch, cfg.group_size, cfg.max_new, cfg.max_turns,
                        cfg.temperature, top_k, gen,
                        batched=cfg.batched_rollout, eager=cfg.eager_rollout,
                        device=device, micro_batch=cfg.micro_batch, return_logprobs=True,
                    )
                    sub_rewards = score(
                        sub_batch, sub_groups, judge, cfg.poetry_meter_weight,
                        code_workers=cfg.code_workers, code_partial_reward=cfg.code_partial_reward,
                    )
                    if cfg.unfinished_penalty:
                        sub_rewards = [
                            [val - overlong_penalty(sum(ep.learn), ep.finished, cfg.max_new, cfg.unfinished_penalty, cfg.overlong_buffer_frac)
                             for val, ep in zip(vals, grp)]
                            for vals, grp in zip(sub_rewards, sub_groups)
                        ]
                    for ti, task, grp, rs in zip(picked_idx, sub_batch, sub_groups, sub_rewards):
                        cur_pass = sum(max(0.0, min(1.0, r)) for r in rs) / max(1, len(rs))
                        task_ema[ti] = 0.7 * task_ema[ti] + 0.3 * cur_pass
                        all_zero = max(rs) <= 1e-8
                        if all_zero and task.get("solution"):
                            if cfg.offpolicy_mode == "luffy":
                                prompt = fmt.prompt(task["messages"])
                                ans = fmt.tok.encode(str(task["solution"]).strip()) + [fmt.end]
                                if len(prompt) + len(ans) <= model.cfg.max_seq_len:
                                    off_ep = Episode(prompt + ans, [0] * len(prompt) + [1] * len(ans), len(prompt), True,
                                                     text=str(task["solution"]).strip(), is_offpolicy=True)
                                    grp = list(grp) + [off_ep]
                                    rs = list(rs) + [1.0]
                                    luffy_injected += 1
                            elif cfg.offpolicy_mode == "relift":
                                hard_pool.append(task)
                                if len(hard_pool) > 512:
                                    hard_pool = hard_pool[-512:]
                        has_var = (max(rs) - min(rs) > 1e-12) if rs else False
                        row = (ti, task, grp, rs)
                        if has_var:
                            active_rows.append(row)
                        else:
                            fallback_rows.append(row)
                    if len(active_rows) >= target_prompts or len(seen_indices) >= len(tasks):
                        break

                chosen = active_rows[:target_prompts]
                if len(chosen) < target_prompts:
                    chosen = chosen + fallback_rows[:target_prompts - len(chosen)]
                batch = [r[1] for r in chosen]
                groups = [r[2] for r in chosen]
                rewards = [r[3] for r in chosen]
                rollout_s = time.perf_counter() - t0
                if cfg.record_rollouts:
                    record = dict(step=step + 1, groups=[dict(prompt=last_user(t['messages']), answer=t.get('answer'),
                                  rewards=rs, responses=[e.text for e in group], finished=[e.finished for e in group])
                                  for t, group, rs in zip(batch, groups, rewards)])
                    with (out / 'rollouts.jsonl').open('a', encoding='utf-8') as traces:
                        traces.write(json.dumps(record, ensure_ascii=False) + '\n')

                lr_scale_base = 1.0 if active_opt == 'adamw' else cfg.lr_mult
                set_lr_scale(optimizers, lr_scale_base * min(1.0, (step + 1) / max(1, cfg.warmup_steps)))
                episodes, advs = [], []
                for group, rs in zip(groups, rewards):
                    for ep, a in zip(group, advantages(rs, normalize=cfg.algorithm == 'grpo')):
                        if a != 0 or reference is not None:
                            episodes.append(ep)
                            advs.append(a)
                n_total = sum(len(g) for g in groups)
                loss = 0.0
                metrics = {}
                relift_sft_loss = 0.0
                do_relift = (cfg.offpolicy_mode == "relift" and hard_pool and ((step + 1) % max(1, cfg.relift_every) == 0))
                if episodes or do_relift:
                    model.train()
                    if episodes:
                        denom_eps = len(episodes) if cfg.active_norm else n_total
                        norm = denom_eps if cfg.algorithm == 'grpo' else denom_eps * cfg.max_new
                        n_epochs = max(1, cfg.rl_epochs)
                        for ep_i in range(n_epochs):
                            ep_metrics: dict = {}
                            epoch_loss = policy_loss(
                                model, episodes, advs, norm=norm,
                                micro_batch=cfg.micro_batch, device=device, reference=reference, kl_beta=cfg.kl_beta,
                                grpo=cfg.algorithm == 'grpo', metrics=ep_metrics, loss_type=cfg.loss_type,
                                clip_low=cfg.clip_low, clip_high=cfg.clip_high, tis_cap=cfg.tis_cap,
                                luffy_gamma=cfg.luffy_gamma,
                            )
                            loss += epoch_loss / n_epochs
                            metrics = ep_metrics
                            if not math.isfinite(epoch_loss):
                                raise RuntimeError(f"第 {step} 步第 {ep_i + 1} 微轮的损失变成了 {epoch_loss}")
                            if ep_i + 1 < n_epochs:
                                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm, error_if_nonfinite=True)
                                step_optimizers(optimizers)
                    if do_relift:
                        pick_n = min(len(hard_pool), max(1, cfg.prompts_per_step // 2))
                        relift_tasks = [hard_pool[int(idx)] for idx in rng.choice(len(hard_pool), size=pick_n, replace=False)]
                        relift_sft_loss = _relift_sft_loss(model, fmt, relift_tasks, cfg.micro_batch, device, cfg.relift_sft_weight)
                    if not math.isfinite(loss + relift_sft_loss):
                        raise RuntimeError(f"第 {step} 步的损失变成了 {loss + relift_sft_loss}")
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm, error_if_nonfinite=True)
                    metrics['grad_norm'] = float(grad_norm)
                    step_optimizers(optimizers)
                if luffy_injected:
                    metrics['luffy_injected'] = luffy_injected
                if relift_sft_loss > 0:
                    metrics['relift_sft_loss'] = round(relift_sft_loss, 5)
                flat = [r for rs in rewards for r in rs]
                by_kind = {}
                for task, rs in zip(batch, rewards):
                    by_kind.setdefault(task["reward"], []).extend(rs)
                stats = dict(step=step + 1, reward=round(sum(flat) / max(1, len(flat)), 4), loss=round(loss, 5),
                             by_kind={k: round(sum(v) / len(v), 4) for k, v in by_kind.items()},
                             learned_groups=sum(any(a != 0 for a in advantages(rs)) for rs in rewards),
                             response_tokens=round(sum(sum(e.learn) for g in groups for e in g) / max(1, n_total), 1),
                             finished=round(sum(e.finished for g in groups for e in g) / max(1, n_total), 3),
                             judge_failures=judge.failures if judge is not None else 0,
                             rollout_s=round(rollout_s, 1), step_s=round(time.perf_counter() - t0, 1), **metrics)
                total_learned_groups += stats['learned_groups']
                if device.type=='cuda':stats['peak_memory_gib']=torch.cuda.max_memory_allocated()/2**30
                log.write(json.dumps(stats, ensure_ascii=False) + "\n")
                log.flush()
                if writer:
                    for key in ['reward','learned_groups','sampled_kl','policy_entropy','mean_is_ratio','clip_fraction',
                                'grad_norm','response_tokens','finished','step_s','peak_memory_gib','luffy_injected','relift_sft_loss']:
                        if key in stats:writer.add_scalar('rl/'+key,stats[key],step+1)
                if (step + 1) % cfg.log_every == 0 or step + 1 == cfg.steps:
                    kinds = "，".join(f"{k} {v:+.3f}" for k, v in stats["by_kind"].items())
                    ent = f"  熵 {stats['policy_entropy']:.3f}" if 'policy_entropy' in stats else ""
                    print(f"第 {step + 1:>5} 步  平均奖励 {stats['reward']:+.4f}（{kinds}）  回答平均 {stats['response_tokens']} 词  "
                          f"写完的 {stats['finished']:.0%}{ent}  采样 {stats['rollout_s']}s / 共 {stats['step_s']}s", flush=True)
                if evaluation and ((step+1)%cfg.eval_every==0 or step+1==cfg.steps):
                    report=evaluate_policy(model,fmt,evaluation,cfg,out,step+1,judge)
                    if writer:writer.add_scalar('rl/heldout_mean_reward',report['mean_reward'],step+1)
                    eligible = not cfg.best_trained_only or total_learned_groups > 0
                    if eligible and report['mean_reward'] > best_reward:
                        best_reward, best_step = report['mean_reward'], step + 1
                        save_checkpoint(out / 'best.pt', model, [], step + 1, rl_config=vars(cfg), heldout_reward=best_reward)
                if (step + 1) % cfg.save_every == 0 or step + 1 == cfg.steps:
                    save_checkpoint(out / 'ckpt.pt', model, optimizers, step + 1, rl_config=vars(cfg), rng=rng_state(),
                                    rl_progress=dict(sample_rng=rng.bit_generator.state, token_rng=gen.get_state() if gen is not None else None,
                                                     best_reward=best_reward, best_step=best_step,
                                                     total_learned_groups=total_learned_groups, task_ema=task_ema))
    finally:
        if writer:writer.close()
    (out/'summary.json').write_text(json.dumps(dict(step=cfg.steps,best_step=best_step,
        best_reward=best_reward if math.isfinite(best_reward) else None,stats=stats,
        total_learned_groups=total_learned_groups,
        judge_failures=judge.failures if judge is not None else 0,
        judge_retries=getattr(judge,'retries',0) if judge is not None else 0),ensure_ascii=False,indent=2),encoding='utf-8')
    return stats


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="GRPO：RLVR、agent RL、RLAIF")
    g = p.add_argument_group("模型、题目和输出")
    g.add_argument("--run", default="out/small", help="运行目录，各个阶段都放在这里")
    g.add_argument("--init", default=None, help="策略模型从这个存档出发；默认 <运行目录>/sft/ckpt.pt。纯基座 RL 加 --prompt-format plain")
    g.add_argument("--tasks", default="data/rl_small.parquet", help="题目数据（parquet），格式见文件开头")
    g.add_argument('--reward-kinds',nargs='+',choices=KINDS,help='Filter task kinds, including validation')
    balance=g.add_mutually_exclusive_group()
    balance.add_argument('--balanced-kinds',action='store_true',help='Give each reward kind equal prompt sampling mass')
    balance.add_argument('--balanced-categories',action='store_true',help='Give each task category equal sampling mass (fallback: domain, then reward)')
    g.add_argument("--out", default=None, help="输出目录；默认 <运行目录>/rl")
    g.add_argument('--prompt-format',choices=['chat','plain'],default='chat')
    g.add_argument('--tokenizer',default=str(DEFAULT_MODEL))
    g.add_argument('--eval-tasks',default='')
    g.add_argument('--eval-every',type=int,default=25)
    g.add_argument('--eval-limit',type=int,default=48)
    g.add_argument('--eval-samples',type=int,default=4)
    g.add_argument('--best-trained-only', action='store_true',
                   help='Log the baseline and rank checkpoints only after receiving a non-uniform reward group.')

    g = p.add_argument_group("采样")
    g.add_argument("--steps", type=int, default=100)
    g.add_argument("--prompts-per-step", type=int, default=8, help="每步抽几道题")
    g.add_argument("--group-size", type=int, default=8, help="每道题采几个回答（组内比较）")
    g.add_argument("--max-new", type=int, default=512, help="每个回答最多多少词；也是 Dr. GRPO 损失的常数分母")
    g.add_argument("--max-turns", type=int, default=4, help="agent 题最多几轮")
    g.add_argument("--temperature", type=float, default=1.0)
    g.add_argument("--top-k", type=int, default=0, help="0 表示不截断")
    g.add_argument("--micro-batch", type=int, default=16, help="一次前向放几个回答")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument('--eager-rollout',action='store_true',help='Skip decoding compilation for short pilot runs')

    g = p.add_argument_group("奖励")
    g.add_argument("--judge-url", default="", help="评审模型的 OpenAI 兼容接口；有 judge、poetry 题时要给")
    g.add_argument("--judge-model", default=judge_mod.DEFAULT_JUDGE_MODEL)
    g.add_argument("--judge-workers", type=int, default=16, help="同时发几个评审请求；vLLM 能并发，mlx_lm.server 一次只算一个，用 1–2")
    g.add_argument("--judge-timeout", type=float, default=120.0)
    g.add_argument("--poetry-meter-weight", type=float, default=0.4, help="诗词奖励里格律分占多少，其余是评审分")
    g.add_argument('--unfinished-penalty', type=float, default=0., help='Optional penalty for responses that reach the token cap')
    g.add_argument('--overlong-buffer-frac', type=float, default=0.2, help='DAPO 软超长惩罚的尾部缓冲长度比例')
    g.add_argument('--code-workers', type=int, default=4, help='代码沙箱判分并发工作线程数')
    g.add_argument('--code-partial-reward', action=argparse.BooleanOptionalAction, default=True,
                   help='仅在整组全 0 时启用 VeRPO 分层校准部分分破冷启动')

    g = p.add_argument_group("训练")
    g.add_argument("--warmup-steps", type=int, default=5)
    g.add_argument('--algorithm',choices=['drgrpo','grpo'],default='drgrpo')
    g.add_argument('--loss-type', choices=['reinforce', 'cispo', 'ppo', 'gspo', 'sapo'], default='cispo',
                   help='RL 代理目标与信任域：cispo（默认）/ ppo / gspo（MoE 必选）/ sapo / reinforce')
    g.add_argument('--clip-low', type=float, default=0.2, help='DAPO 非对称截断下界')
    g.add_argument('--clip-high', type=float, default=0.28, help='DAPO 非对称截断上界（Clip-Higher）')
    g.add_argument('--tis-cap', type=float, default=2.0, help='Truncated Importance Sampling 比率上限')
    g.add_argument('--rl-epochs', type=int, default=1, help='同一批 rollout 复用的微更新轮数（Mu-GRPO）')
    g.add_argument('--batched-rollout', action=argparse.BooleanOptionalAction, default=True,
                   help='跨 prompt 零填充合并批量采样')
    g.add_argument('--dynamic-sampling-rounds', type=int, default=3, help='DAPO 动态采样最大补采轮数（1 关闭）')
    g.add_argument('--active-norm', action=argparse.BooleanOptionalAction, default=True,
                   help='损失分母只统计活跃组（有方差组），不被静默组稀释')
    g.add_argument('--difficulty-curriculum', action='store_true', help='按历史通过率加权优先抽 0.1<p<0.9 甜点题')
    g.add_argument('--offpolicy-mode', choices=['none', 'luffy', 'relift'], default='none',
                   help='全 0 难题混合 Off-Policy 学习：luffy（组内注入 shaped IS）或 relift（困难池轻量 SFT）')
    g.add_argument('--luffy-gamma', type=float, default=0.1, help='LUFFY shaped IS 平滑系数')
    g.add_argument('--relift-sft-weight', type=float, default=0.1, help='ReLIFT 困难池在线 SFT 权重')
    g.add_argument('--relift-every', type=int, default=5, help='ReLIFT 困难池 SFT 间隔步数')
    g.add_argument('--keep-engram-dropout', action='store_true', help='保留 engram_dropout（默认 RL 期间关闭以消除 train-inference 错配）')
    g.add_argument('--engram-lr-scale', type=float, default=0.0, help='RL 期间 memory.table 学习率倍数（0 表示冻结保护知识）')
    g.add_argument('--policy-optimizer',choices=['auto','muon','adamw'],default='auto')
    g.add_argument('--learning-rate',type=float,default=2e-6,help='AdamW actor learning rate')
    g.add_argument('--kl-beta',type=float,default=0.)
    g.add_argument('--max-grad-norm',type=float,default=1.)
    add_optimizer_args(p, lr_mult=0.05)
    p.set_defaults(weight_decay=0.0)  # RL 阶段默认关闭 weight_decay，防止拉偏 SFT 权重

    g = p.add_argument_group("记录、存档和硬件")
    g.add_argument("--log-every", type=int, default=1)
    g.add_argument("--save-every", type=int, default=50)
    g.add_argument("--device", default="auto")
    g.add_argument('--gpu-memory-fraction',type=float,default=0.)
    g.add_argument('--resume', action='store_true')
    g.add_argument('--attention-backend',choices=['sdpa','flex','cudnn'],default='sdpa',help='SDPA supports variable-length RL batches without compilation')
    g.add_argument('--tensorboard',action='store_true')
    g.add_argument('--tensorboard-dir',default='')
    g.add_argument('--record-rollouts',action='store_true',help='Save generated responses and verifier scores for inspection')
    args=p.parse_args(argv)
    args.init = args.init or str(find_stage(args.run, ("sft",)))
    args.out = args.out or str(Path(args.run) / "rl")
    if args.steps<0 or min(args.prompts_per_step,args.group_size,args.max_new,args.micro_batch,args.eval_every,args.eval_limit,args.eval_samples,args.save_every,args.log_every,args.rl_epochs,args.dynamic_sampling_rounds,args.code_workers)<1:
        p.error('Invalid nonpositive RL count')
    if args.kl_beta<0 or args.learning_rate<=0 or args.max_grad_norm<=0 or args.tis_cap<=0:p.error('Invalid KL, learning rate or gradient limit')
    if args.unfinished_penalty < 0:p.error('Unfinished penalty must be nonnegative')
    if args.loss_type == 'reinforce' and args.algorithm=='grpo' and (args.temperature!=1. or args.top_k):
        p.error('Single-update on-policy GRPO requires temperature=1 and top-k=0')
    return args


def main(argv=None):
    return train(parse_args(argv))


if __name__ == "__main__":
    main()
