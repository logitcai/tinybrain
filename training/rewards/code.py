"""编程题的判分：从回答里取出代码，在沙箱里跑测试，全部通过得 1 分。

task["tests"] 两种写法：
  - 用 assert 写的 Python：接在代码后面一起跑，正常结束就算通过；
  - JSON 列表 [{"input": …, "output": …}, …]：把 input 喂给程序的标准输入，标准输出（去掉每行末尾空白）要和 output 一样。最多跑前 max_cases 个。
"""
import json
import re
import ast

from .sandbox import run_python, run_python_cases

_BLOCK = re.compile(r"```([^\n`]*)\n(.*?)```", re.S)
_OPEN_BLOCK = re.compile(r"```(?:python3?|py)?\s*\n(.*)$", re.S | re.I)


def extract_code(text: str) -> str | None:
    """优先取最后一个 Python 代码块，其次最后一个代码块；未闭合围栏也兜底截取；没有代码块就当整段都是代码。"""
    s = text or ""
    blocks = _BLOCK.findall(s)
    if blocks:
        py_blocks = [body for lang, body in blocks if lang.strip().lower() in ("python", "python3", "py")]
        return py_blocks[-1] if py_blocks else blocks[-1][1]
    m = _OPEN_BLOCK.search(s)
    if m and m.group(1).strip():
        return m.group(1)
    return s if s.strip() else None


def check_syntax(code: str) -> tuple[bool, str]:
    """进沙箱前用 AST 极速预检语法错误，避免无效代码冷启动沙箱。"""
    try:
        ast.parse(code)
        return True, ""
    except SyntaxError as e:
        return False, f"SyntaxError: {e.msg} (line {e.lineno})"


_NONUNIQUE=re.compile(r'(multiple (?:valid )?answers|print any|output any|any of (?:them|the)|any valid|any correct (?:answer|solution)|interactive problem|absolute error|relative error|任意一种|任意一个(?:解|答案)|绝对误差|相对误差)',re.I)


def unsupported_reason(task):
    tests=task.get('tests')
    if not isinstance(tests,str) or not tests.strip():return 'missing_tests'
    if tests.lstrip().startswith('['):
        if _NONUNIQUE.search('\n'.join(m.get('content','') for m in task.get('messages',[]))):
            return 'requires_custom_output_checker'
        try:cases=json.loads(tests)
        except ValueError:return 'malformed_tests'
        if not cases:return 'empty_tests'
        if any(not isinstance(c,dict) or not isinstance(c.get('input'),str) or not isinstance(c.get('output'),str) for c in cases):
            return 'unsupported_case_schema'
    else:
        try:tree=ast.parse(tests)
        except SyntaxError:return 'malformed_assert_tests'
        if not any(isinstance(n,ast.Assert) for n in ast.walk(tree)):return 'missing_assertions'
    return None


def _same_output(got: str, want: str, ignore_case=False) -> bool:
    if ignore_case:got,want=got.casefold(),want.casefold()
    return got.split()==want.split()


def _resolve_runner(runner):
    if runner is None:
        return run_python, run_python_cases
    if isinstance(runner, tuple):
        return runner
    return runner, lambda code, stdins, timeout=10.0: [runner(code, timeout=timeout, stdin=s) for s in stdins]


def evaluate_detailed(episode, task: dict, timeout: float = 10.0, max_cases: int = 8, runner=None) -> dict:
    """详细评测代码：先做 AST 语法检查，再在单进程批处理沙箱里运行测试并返回各用例通过状况与精简错误。"""
    text = getattr(episode, "text", "") or ""
    code = extract_code(text)
    if code is None:
        return dict(passed_all=False, syntax_ok=False, passed_cases=[], error="未输出代码")
    reason = unsupported_reason(task)
    if reason:
        raise ValueError('Code task cannot be checked by exact I/O: ' + reason)
    syntax_ok, syntax_err = check_syntax(code)
    if not syntax_ok:
        return dict(passed_all=False, syntax_ok=False, passed_cases=[], error=syntax_err)

    single_run, cases_run = _resolve_runner(runner)
    tests, limit = task["tests"], min(float(task.get("timeout") or timeout), 30.0)
    prompt = '\n'.join(m.get('content', '') for m in task.get('messages', []))
    ignore_case = bool(re.search(r'case.insensitive|any (?:letter )?case|case does not matter|大小写(?:均可|不限)', prompt, re.I))

    if tests.lstrip().startswith("["):
        cases = json.loads(tests)[:max_cases]
        stdins = [str(c.get("input", "")) for c in cases]
        raw_results = cases_run(code, stdins, timeout=limit)
        flags, first_err = [], ""
        for case, (ok, out) in zip(cases, raw_results):
            want = str(case.get("output", ""))
            hit = bool(ok) and _same_output(out, want, ignore_case)
            flags.append(hit)
            if not hit and not first_err:
                if not ok:
                    first_err = out.strip()[-400:]
                else:
                    first_err = f"输出不匹配：预期 {want.strip()[:120]!r}，实际 {out.strip()[:120]!r}"
        return dict(passed_all=bool(flags) and all(flags), syntax_ok=True, passed_cases=flags, error=first_err)

    ok, out = single_run(code, timeout=limit, tests=tests)
    return dict(passed_all=bool(ok), syntax_ok=True, passed_cases=[bool(ok)], error="" if ok else out.strip()[-400:])


def reward(episode, task, timeout: float = 10.0, max_cases: int = 8, runner=None) -> float:
    return float(evaluate_detailed(episode, task, timeout=timeout, max_cases=max_cases, runner=runner)["passed_all"])


def score_group_calibrated(episodes: list, task: dict, timeout: float = 10.0, max_cases: int = 8,
                           partial_on_all_zero: bool = True, syntax_bonus: float = 0.05,
                           max_partial: float = 0.30, details: list[dict] | None = None, runner=None) -> list[float]:
    """VeRPO 分层校准代码奖励：
    - 只要组内存在全通解，严格退回二值 1.0/0.0（完全避免错解互掐或偏置）。
    - 仅当整组全 0 时，才按 AST 语法合法 (+0.05) + 测试稀缺度加权进度给出封顶 0.30 的部分分破冷启动。
    """
    if details is None:
        details = [evaluate_detailed(ep, task, timeout=timeout, max_cases=max_cases, runner=runner) for ep in episodes]
    if not details:
        return []
    if any(d["passed_all"] for d in details) or not partial_on_all_zero:
        return [1.0 if d["passed_all"] else 0.0 for d in details]

    n_cases = max((len(d["passed_cases"]) for d in details), default=0)
    if n_cases > 0:
        counts = [sum(1 for d in details if j < len(d["passed_cases"]) and d["passed_cases"][j]) for j in range(n_cases)]
        weights = [1.0 / (c + 1.0) for c in counts]
        total_w = sum(weights)
    else:
        weights, total_w = [], 1.0

    scores = []
    for d in details:
        s = syntax_bonus if d["syntax_ok"] else 0.0
        if weights and d["passed_cases"]:
            prog = sum(w for w, ok in zip(weights, d["passed_cases"]) if ok) / max(1e-12, total_w)
            s += max(0.0, max_partial - syntax_bonus) * prog
        scores.append(min(max_partial, s))
    return scores


def check_public_feedback(text: str, task: dict, public_cases: int = 2, timeout: float = 5.0, runner=None) -> tuple[bool, str]:
    """RLEF Turn 1 公开样例校验：通过返回 (True, '')；失败返回 (False, 精简报错) 供 Turn 2 自调试。"""
    sub_task = dict(task)
    tests = str(task.get("tests") or "")
    if tests.lstrip().startswith("["):
        cases = json.loads(tests)[:public_cases]
        sub_task["tests"] = json.dumps(cases, ensure_ascii=False)
    else:
        assert_lines = [ln for ln in tests.splitlines() if ln.strip()]
        if len(assert_lines) > public_cases:
            head = "\n".join(assert_lines[:public_cases])
            if unsupported_reason({**sub_task, "tests": head}) is None:
                sub_task["tests"] = head
    class _Stub:
        def __init__(self, t):
            self.text = t
    detail = evaluate_detailed(_Stub(text), sub_task, timeout=timeout, max_cases=public_cases, runner=runner)
    if detail["passed_all"]:
        return True, ""
    return False, detail["error"] or "未通过公开样例"


def rlef_reward(episode, task: dict, timeout: float = 10.0, max_cases: int = 8,
                turn_penalty: float = 0.05, runner=None) -> float:
    """2 轮 RLEF 代码自调试奖励：全通减轮次小惩罚，鼓励一轮做对、两轮兜底。"""
    solved = bool(evaluate_detailed(episode, task, timeout=timeout, max_cases=max_cases, runner=runner)["passed_all"])
    if not solved:
        return 0.0
    extra_turns = max(0, len(getattr(episode, "turns", [])) - 1)
    return max(0.0, 1.0 - turn_penalty * extra_turns)
