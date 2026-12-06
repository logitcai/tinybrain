"""离线 pass@k 甜点题自筛工具（C1 / D1）：
用当前模型（本地存档或 OpenAI 兼容 vLLM 接口）对候选 RL 题库做 pass@k 摸底，
按通过率拆分为 stage1_easy / stage2_sweet / stage3_hard，停用 Llama-8B 筛选口径。

    python -m tools.screen_rl --init out/medium/sft/ckpt.pt --tasks data/rl_medium.parquet --out out/screen --samples 8
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from dataset.rl import TASK_SCHEMA
from inference.template import ChatFormat
from inference.tokenizer import DEFAULT_MODEL, Tokenizer
from training.rollout import Episode, keep_fitting
from training.trainer_utils import load_model, pick_device, setup_device
from training import train_rl as rl


def _api_complete(base_url: str, model: str, messages: list[dict], n: int, max_new: int,
                  temperature: float, timeout: float = 120.0) -> list[str]:
    payload = dict(
        model=model,
        messages=messages,
        n=n,
        max_tokens=max_new,
        temperature=temperature,
        reasoning_effort="off",
        chat_template_kwargs={"enable_thinking": False},
    )
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.load(r)
    return [str(c["message"]["content"] or "") for c in data["choices"]]


def screen_tasks(tasks: list[dict], out: Path, init: str | None = None, api_url: str = "", api_model: str = "",
                 samples: int = 8, max_new: int = 512, max_turns: int = 2, temperature: float = 0.8,
                 top_k: int = 50, min_pass: float = 0.125, max_pass: float = 0.875,
                 batch_size: int = 16, code_workers: int = 4, api_workers: int = 16,
                 tokenizer_path: str = str(DEFAULT_MODEL), device_name: str = "auto",
                 seed: int = 0, eager: bool = True) -> dict:
    """跑完 pass@samples 自筛，写出 sweet_spot / hard_zero / easy_solved 三个 parquet 和 summary。"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if not tasks:
        raise ValueError("待筛选题目为空")

    if api_url:
        if not api_model:
            raise ValueError("使用 --api-url 时必须同时提供 --api-model")
        def run_one(t):
            texts = _api_complete(api_url, api_model, t["messages"], samples, max_new, temperature)
            return [Episode([], [], 0, True, text=txt) for txt in texts]
        with ThreadPoolExecutor(max_workers=max(1, api_workers)) as pool:
            all_groups = list(pool.map(run_one, tasks))
    else:
        if not init:
            raise ValueError("必须提供 --init 本地存档或 --api-url 远程接口")
        device = pick_device(device_name)
        setup_device(device)
        torch.manual_seed(seed)
        model = load_model(Path(init), device).eval()
        fmt = ChatFormat(Tokenizer(tokenizer_path))
        tasks = keep_fitting(model, fmt, tasks, max_new, "自筛题目")
        gen = torch.Generator(device=device).manual_seed(seed) if device.type in ("cpu", "cuda") else None
        all_groups = []
        for start in range(0, len(tasks), batch_size):
            chunk = tasks[start:start + batch_size]
            all_groups.extend(
                rl._rollout_tasks(
                    model, fmt, chunk, samples, max_new, max_turns,
                    temperature, top_k or None, gen,
                    batched=(not eager), eager=eager,
                    device=device, micro_batch=max(1, min(16, batch_size)), return_logprobs=False,
                )
            )

    rewards_all = rl.score(tasks, all_groups, code_workers=code_workers, code_partial_reward=False)
    sweet, hard, easy = [], [], []
    by_kind: dict[str, dict[str, int]] = {}
    for task, rs in zip(tasks, rewards_all):
        pass_rate = sum(r >= 1.0 - 1e-6 for r in rs) / max(1, len(rs))
        annotated = dict(task)
        annotated["init_pass_rate"] = float(pass_rate)
        kind = task["reward"]
        bucket = by_kind.setdefault(kind, {"sweet": 0, "hard": 0, "easy": 0})
        if pass_rate < min_pass - 1e-9:
            annotated["stage"] = "stage3_hard"
            hard.append(annotated)
            bucket["hard"] += 1
        elif pass_rate > max_pass + 1e-9:
            annotated["stage"] = "stage1_easy"
            easy.append(annotated)
            bucket["easy"] += 1
        else:
            annotated["stage"] = "stage2_sweet"
            sweet.append(annotated)
            bucket["sweet"] += 1

    for name, rows in (("sweet_spot", sweet), ("hard_zero", hard), ("easy_solved", easy)):
        p = out / f"{name}.parquet"
        tmp = p.with_suffix(".tmp")
        pq.write_table(pa.Table.from_pylist(rows, schema=TASK_SCHEMA), tmp, compression="zstd")
        tmp.rename(p)

    summary = dict(
        total=len(tasks),
        samples=samples,
        min_pass=min_pass,
        max_pass=max_pass,
        sweet_spot=len(sweet),
        hard_zero=len(hard),
        easy_solved=len(easy),
        by_kind=by_kind,
    )
    (out / "screen_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="按当前模型 pass@k 甜点区间自筛 RL 题库")
    p.add_argument("--init", default="", help="本地模型存档")
    p.add_argument("--tasks", required=True, help="候选题目 parquet")
    p.add_argument("--out", required=True, help="筛选输出目录")
    p.add_argument("--reward-kinds", nargs="+", choices=rl.KINDS, default=None)
    p.add_argument("--api-url", default="", help="可选：OpenAI 兼容服务端点（替代本地前向）")
    p.add_argument("--api-model", default="", help="配合 --api-url 使用的模型名")
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--max-new", type=int, default=512)
    p.add_argument("--max-turns", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--min-pass", type=float, default=0.125)
    p.add_argument("--max-pass", type=float, default=0.875)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--code-workers", type=int, default=4)
    p.add_argument("--api-workers", type=int, default=16)
    p.add_argument("--tokenizer", default=str(DEFAULT_MODEL))
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eager", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    tasks = rl.load_tasks(args.tasks, args.reward_kinds)
    summary = screen_tasks(
        tasks, Path(args.out), init=args.init or None, api_url=args.api_url, api_model=args.api_model,
        samples=args.samples, max_new=args.max_new, max_turns=args.max_turns, temperature=args.temperature,
        top_k=args.top_k, min_pass=args.min_pass, max_pass=args.max_pass, batch_size=args.batch_size,
        code_workers=args.code_workers, api_workers=args.api_workers, tokenizer_path=args.tokenizer,
        device_name=args.device, seed=args.seed, eager=args.eager,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    main()
