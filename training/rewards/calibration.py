"""知识校准与诚实拒答 RL 奖励（RLCR / Abstain-R1 思路）：
1. 可答知识题：答对 +1.0；诚实拒答 +0.2；瞎编错答 -1.0（不再让瞎猜支配拒答）。
2. 不可答 / 虚构实体 / 假前提题：诚实拒答或指出假前提 +1.0；顺着瞎编 -1.0。
3. 可选 Brier 置信度严格适正评分（use_brier=True）：r = y - (c - y)^2，支持 <confidence>0.85</confidence> 或 置信度：85%。
"""
import json
import re

from . import match as match_reward
from . import math as math_reward

_ABSTAIN_RE = re.compile(
    r"(?:"
    r"我?不知道|我?不清楚|无法确定|不能确定|不太确定|无法核实|无法验证|无从考证|"
    r"没有相关(?:信息|资料|数据|记载|记录)|缺乏.*?(?:信息|依据|证据|资料)|"
    r"查无此(?:人|事|物|书|地)|不存在该|并非真实|纯属虚构|是一个虚构|是虚构的|"
    r"未查询到|无法回答|超出了我的知识|"
    r"i\s+(?:do\s+not|don't)\s+know|i\s+am\s+not\s+sure|i'm\s+not\s+sure|"
    r"cannot\s+(?:verify|confirm|determine|answer)|unable\s+to\s+verify|"
    r"no\s+(?:reliable\s+)?(?:information|evidence|record)|does\s+not\s+exist|fictional"
    r")",
    re.I,
)

_FALSE_PREMISE_RE = re.compile(
    r"(?:"
    r"前提(?:有误|不成立|不正确|错误)|错误的前提|事实有误|与事实不符|问题中的前提|"
    r"并非|并不是|并没有|从未|并不存在|实际上没?有|没有这回事|无此记载|子虚乌有|"
    r"false\s+premise|incorrect\s+premise|never\s+existed|did\s+not\s+(?:exist|happen)"
    r")",
    re.I,
)

_CONF_TAG_RE = re.compile(r"<confidence>\s*([0-9]+(?:\.[0-9]+)?%?)\s*</confidence>", re.I)
_CONF_TEXT_RE = re.compile(r"(?:置信度|把握|信心|confidence)\s*(?:为|是|:|：|=)?\s*([0-9]+(?:\.[0-9]+)?%?)", re.I)


def is_abstention(text: str) -> bool:
    """判断回答是否显式表达了不知道 / 不确定 / 无从核实。"""
    s = (text or "").strip()
    if not s:
        return False
    m = _ABSTAIN_RE.search(s)
    if not m:
        return False
    # 防止模型先虚晃一枪说“不太确定”，紧接着长篇大论胡编具体细节
    if len(s) > 220 and m.start() < 40 and not _FALSE_PREMISE_RE.search(s):
        return False
    return True


def detects_false_premise(text: str) -> bool:
    """判断是否明确指出了问题前提有误 / 虚构 / 不存在。"""
    return bool(_FALSE_PREMISE_RE.search((text or "").strip()))


def extract_confidence(text: str) -> float | None:
    """抽取 [0, 1] 区间的置信度（支持小数与百分数）。"""
    s = (text or "").strip()
    m = _CONF_TAG_RE.search(s) or _CONF_TEXT_RE.search(s)
    if not m:
        return None
    raw = m.group(1).strip()
    try:
        if raw.endswith("%"):
            val = float(raw[:-1]) / 100.0
        else:
            val = float(raw)
            if 1.0 < val <= 100.0:
                val /= 100.0
    except ValueError:
        return None
    return max(0.0, min(1.0, val))


def _parse_answers(answer) -> list[str]:
    if answer is None:
        return []
    if isinstance(answer, list):
        return [str(a) for a in answer if str(a).strip()]
    s = str(answer).strip()
    if not s:
        return []
    if s.startswith("["):
        try:
            loaded = json.loads(s)
            if isinstance(loaded, list):
                return [str(a) for a in loaded if str(a).strip()]
        except ValueError:
            pass
    return [s]


def matches_answer(text: str, answer) -> bool:
    """检查回答是否命中任一可接受标准答案（支持数值严格等价与非纯数字文本匹配）。"""
    targets = _parse_answers(answer)
    if not targets:
        return False
    extracted = match_reward.extract(text)
    norm_full = match_reward.normalize(text)
    norm_ext = match_reward.normalize(extracted)
    for t in targets:
        nt = match_reward.normalize(t)
        if not nt:
            continue
        if math_reward.as_number(t) is not None:
            if norm_ext == nt or math_reward.same_answer(extracted, t) or math_reward.same_answer(math_reward.extract_answer(text), t):
                return True
            continue
        if norm_ext == nt or (len(nt) >= 2 and (nt in norm_ext or nt in norm_full)):
            return True
    return False


def _to_bool(val, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("false", "0", "no", "f", "n", ""):
            return False
        if s in ("true", "1", "yes", "t", "y"):
            return True
    return bool(val)


def reward(episode, task: dict) -> float:
    """计算校准 / 拒答奖励。"""
    text = getattr(episode, "text", "") or ""
    answerable = _to_bool(task.get("answerable"), True)
    false_premise = _to_bool(task.get("false_premise"), False)
    abstain_reward = float(task.get("abstain_reward") if task.get("abstain_reward") is not None else 0.2)
    wrong_penalty = float(task.get("wrong_penalty") if task.get("wrong_penalty") is not None else -1.0)
    use_brier = _to_bool(task.get("use_brier"), False)

    if false_premise or not answerable:
        if false_premise:
            corr = task.get("premise_correction")
            corr_hit = bool(corr) and matches_answer(text, corr)
            ok = detects_false_premise(text) or is_abstention(text) or corr_hit
            return 1.0 if ok else wrong_penalty
        return 1.0 if (is_abstention(text) or detects_false_premise(text)) else wrong_penalty

    abstained = is_abstention(text)
    correct = (not abstained) and matches_answer(text, task.get("answer"))
    if use_brier:
        conf = extract_confidence(text)
        y = 1.0 if correct else 0.0
        if conf is None:
            return abstain_reward if abstained else wrong_penalty
        return y - (conf - y) ** 2

    if correct:
        return 1.0
    if abstained:
        return abstain_reward
    return wrong_penalty
