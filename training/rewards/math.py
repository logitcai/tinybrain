"""数学题的判分：从回答里取出最终答案，和标准答案比。取答案的顺序：最后一个 \\boxed{…}；「答案是 / 答案：」后面的内容；最后一个数。"""
import re
import json
import operator
import unicodedata
from fractions import Fraction


def exact_decimal(value: Fraction) -> str:
    """Preserve exact terminating decimals; retain a fraction for other rationals."""
    from decimal import Decimal,localcontext
    denominator=value.denominator
    for factor in (2,5):
        while denominator%factor==0:denominator//=factor
    if denominator!=1:return str(value)
    with localcontext() as context:
        context.prec=max(32,len(str(abs(value.numerator)))+len(str(value.denominator))+8)
        return format(Decimal(value.numerator)/Decimal(value.denominator),'f')

_BOXED = re.compile(r"\\boxed\{")
_ANSWER = re.compile(r"(?:答案|最终答案|answer)\s*(?:是|为|:|：|is)\s*([^\n。]+)", re.I)
_NUMBER = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")


def last_boxed(text: str) -> str | None:
    """最后一个 \\boxed{…} 里的内容（花括号可以嵌套）。"""
    starts = [m.end() for m in _BOXED.finditer(text)]
    if not starts:
        return None
    i, depth = starts[-1], 1
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i:j]
    return None


def extract_answer(text: str) -> str | None:
    boxed = last_boxed(text)
    if boxed is not None:
        return boxed
    m = list(_ANSWER.finditer(text))
    if m:
        return m[-1].group(1)
    nums = _NUMBER.findall(text)
    return nums[-1] if nums else None


def normalize(ans: str) -> str:
    ans = ans.strip().strip("$。.，, ").replace(" ", "").replace("\\!", "")
    ans = re.sub(r"\\(?:text|mathrm)\{([^}]*)\}", r"\1", ans)
    ans = re.sub(r"\\[dt]?frac\{([^}]*)\}\{([^}]*)\}", r"\1/\2", ans)
    return ans.replace("\\left", "").replace("\\right", "").replace("{", "").replace("}", "")


_THOUSANDS = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")


def as_number(ans: str) -> Fraction | None:
    s = normalize(ans)
    percent = s.endswith("%")
    if percent:
        s = s[:-1].rstrip("\\")
    if _THOUSANDS.fullmatch(s):
        s = s.replace(",", "")
    try:
        value = Fraction(s)
        return value / 100 if percent else value
    except (ValueError, ZeroDivisionError):
        return None


_LARGE_EXP_RE = re.compile(r"(?:\*\*|\^)\s*\{?\s*(\d{3,})")


def _replace_frac_sqrt(expr: str) -> str:
    """递归把 \\frac{a}{b} 和 \\sqrt{a} 展开成标准代数表达式。"""
    s = expr
    for cmd in ("\\dfrac", "\\tfrac", "\\frac"):
        while cmd + "{" in s:
            idx = s.find(cmd + "{")
            def grab(start):
                depth, i = 0, start
                while i < len(s):
                    if s[i] == "{":
                        depth += 1
                    elif s[i] == "}":
                        depth -= 1
                        if depth == 0:
                            return s[start + 1:i], i + 1
                    i += 1
                return None, -1
            num, nxt = grab(idx + len(cmd))
            if nxt < 0 or nxt >= len(s) or s[nxt] != "{":
                break
            den, end = grab(nxt)
            if end < 0:
                break
            s = s[:idx] + f"(({num})/({den}))" + s[end:]
    while "\\sqrt[" in s:
        m = re.search(r"\\sqrt\[([^\]]+)\]\{", s)
        if not m:
            break
        n_root = m.group(1)
        start = m.end() - 1
        depth, i = 0, start
        while i < len(s):
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
                if depth == 0:
                    s = s[:m.start()] + f"(({s[start + 1:i]})**(1/({n_root})))" + s[i + 1:]
                    break
            i += 1
        else:
            break
    while "\\sqrt{" in s:
        idx = s.find("\\sqrt{")
        depth, i = 0, idx + 5
        while i < len(s):
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
                if depth == 0:
                    s = s[:idx] + f"sqrt({s[idx + 6:i]})" + s[i + 1:]
                    break
            i += 1
        else:
            break
    # \sqrt 2 -> sqrt(2)
    s = re.sub(r"\\sqrt\s*([A-Za-z0-9]+)", r"sqrt(\1)", s)
    return s


def _latex_to_sympy_str(ans: str) -> str:
    s = (ans or "").strip().strip("$。.，, ")
    s = re.sub(r"\\(?:text|mathrm|mathbf)\{([^}]*)\}", r"\1", s)
    s = s.replace("\\left", "").replace("\\right", "").replace("\\!", "").replace("\\,", " ")
    s = s.replace("×", "*").replace("\\times", "*").replace("\\cdot", "*").replace("÷", "/").replace("−", "-")
    s = _replace_frac_sqrt(s)
    s = re.sub(r"\\pi\b", "pi", s)
    s = s.replace("{", "(").replace("}", ")")
    return s.strip()


def _parse_sympy(expr: str):
    import sympy as sp
    from sympy.parsing.sympy_parser import (
        convert_xor,
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    s = _latex_to_sympy_str(expr)
    if not s or len(s) > 120 or _LARGE_EXP_RE.search(s):
        return None
    if re.search(r"[^A-Za-z0-9_+\-*/^().,\s]", s):
        return None
    local_dict = {"sqrt": sp.sqrt, "pi": sp.pi, "E": sp.E, "e": sp.E, "i": sp.I, "I": sp.I,
                  "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "log": sp.log, "ln": sp.log, "Abs": sp.Abs}
    transforms = standard_transformations + (implicit_multiplication_application, convert_xor)
    return parse_expr(s, local_dict=local_dict, transformations=transforms, evaluate=True)


def _expr_equiv(a_str: str, b_str: str) -> bool:
    import sympy as sp
    e1, e2 = _parse_sympy(a_str), _parse_sympy(b_str)
    if e1 is None or e2 is None:
        return False
    diff = e1 - e2
    if not getattr(diff, "free_symbols", set()):
        try:
            v = complex(diff.evalf(30))
            if abs(v) < 1e-9:
                return True
        except Exception:
            pass
    try:
        return bool(sp.simplify(diff) == 0)
    except Exception:
        return False


def symbolic_equal(got: str | None, want: str) -> bool:
    """用 SymPy 检查符号代数等价（例如 \\sqrt{8} == 2\\sqrt{2}、x+1 == 1+x、\\frac{\\pi}{2} == \\pi/2）。"""
    if got is None or not want:
        return False
    g, w = str(got).strip(), str(want).strip()
    if len(g) > 120 or len(w) > 120:
        return False
    try:
        # 逗号分隔的多答案/列表：按顺序逐项等价，或集合等价
        if "," in g and "," in w:
            gs = [p.strip() for p in g.strip("()[]").split(",")]
            ws = [p.strip() for p in w.strip("()[]").split(",")]
            if len(gs) == len(ws) and all(_expr_equiv(x, y) for x, y in zip(gs, ws)):
                return True
        return _expr_equiv(g, w)
    except Exception:
        return False


def same_answer(got: str | None, want: str) -> bool:
    if got is None:
        return False
    a, b = as_number(got), as_number(want)
    if a is not None and b is not None:
        return a == b
    if normalize(got) == normalize(want):
        return True
    return symbolic_equal(got, want)


def reward(episode, task) -> float:
    return float(same_answer(extract_answer(episode.text), str(task["answer"])))


def strict_answer(text: str) -> str | None:
    """Explicit final answer or a standalone numeric first line; never last-number guessing."""
    tagged = re.findall(r'<answer>\s*([^<>]+?)\s*</answer>', text, re.S)
    if tagged:
        return tagged[-1].strip()
    boxed = last_boxed(text)
    if boxed is not None:
        return boxed
    marked = list(_ANSWER.finditer(text))
    if marked:
        return marked[-1].group(1).strip()
    first = text.strip().splitlines()[0] if text.strip() else ''
    return first.strip(' 。.') if re.fullmatch(r'\s*[+-]?\d+(?:\.\d+)?(?:/\d+)?\s*[。.]*\s*', first) else None


def strict_reward(episode, task) -> float:
    answer = strict_answer(episode.text)
    if answer is None or '%' in answer:return 0.
    if re.search(r'\d\s+\d',answer):return 0.
    return float(same_answer(answer, str(task['answer'])))


_OPS = {'+': operator.add, '-': operator.sub, '*': operator.mul, '/': operator.truediv}
_TERM = r'[+-]?\d{1,12}(?:\.\d{1,6})?'
_EQUATION = re.compile(rf'\s*({_TERM})\s*([+*/-])\s*({_TERM})\s*=\s*({_TERM})\s*')


def step_credit(text, task):
    """Verify task-specific arithmetic equations, in dependency order, with exact numbers."""
    nodes = json.loads(task['step_checks'])
    equations = []
    normalized = unicodedata.normalize('NFKC', text).translate(str.maketrans('×÷−', '*/-'))
    for part in re.split(r'[\n;。；]', normalized):
        match = _EQUATION.fullmatch(part.rsplit(':', 1)[-1])
        if match:
            a, op, b, result = match.groups()
            equations.append((Fraction(a), op, Fraction(b), Fraction(result)))
    earned = []
    for node in nodes:
        a, b = Fraction(node['a']), Fraction(node['b'])
        op = node['op']
        target = _OPS[op](a, b)
        operands = {(a, b), (b, a)} if op in ('+', '*') else {(a, b)}
        matches = [(i, v) for i, (left, symbol, right, v) in enumerate(equations)
                   if symbol == op and (left, right) in operands]
        deps = [earned[i] for i in node.get('requires', [])]
        after = max((i for i in deps if i is not None), default=-1)
        valid = all(i is not None for i in deps) and all(v == target for _, v in matches)
        earned.append(next((i for i, _ in matches if i > after), None) if valid else None)
    return sum(i is not None for i in earned) / len(nodes)


def process_reward(episode, task):
    return .7 * strict_reward(episode, task) + .3 * step_credit(episode.text, task)


def verified_reward(episode, task) -> float:
    """严格答案抽取 + SymPy 符号等价验证（禁用兜底末位数字蒙分）。"""
    return strict_reward(episode, task)


def tir_reward(episode, task) -> float:
    """数学 Python 工具集成推理（math_tir）奖励：严格答案正确（含 SymPy 等价）- 格式损坏调用惩罚。"""
    correct = strict_reward(episode, task)
    broken = sum(len(t.get("broken", [])) for t in getattr(episode, "turns", []))
    return correct - 0.1 * broken
