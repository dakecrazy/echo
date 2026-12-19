"""特征：分词/余弦、问题类型、动作请求、要点分解、手工特征。特征路径里没有 LLM。"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Tuple

_CJK = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]+")
_LATIN = re.compile(r"[A-Za-z][A-Za-z0-9_\-\.\+]{1,}")
_NUM = re.compile(r"\d+(?:\.\d+)?")
_PUNCT = re.compile(r"[\s，。、；：？！,.;:?!\"'“”‘’（）()\[\]【】<>《》\-—_/\\|]+")

STOP = set("""的 了 是 在 和 与 或 有 不 我 你 他 她 它 吗 呢 啊 吧 这 那 什么 怎么 为什么 如何
请问 请 帮我 帮忙 能 不能 可以 一下 一个 用 做 给 把 被 让 对 就 都 也 还 又 很 更 最 会 要
想 需要 关于 一下 一些 这个 那个 以及 或者 及 和 the a an of to in on for and or is are how what why
please can you me my with do does did""".split())

_PREDICT = re.compile(r"(会不会|会(涨|跌|升|降|崩|翻|不会)|能否|能[^，。]{0,6}吗|预测|预计|未来|以后|趋势|前景|"
                      r"prospect|forecast|predict|will )", re.I)
_COMPARE = re.compile(r"(哪个更|哪个好|相比|对比|比较| vs |区别|差异|哪个|优劣|better|compare)", re.I)
_CODE = re.compile(r"(```|def |class |import |function|=>|\$\(|<[a-z]+>|;|\{|\})", re.I)
_TIME = re.compile(r"(现在|最新|今天|目前|当前|最近|此刻|currently|right now|today|latest)", re.I)
_ACTION = re.compile(
    r"(跑|执行|运行|删除|部署|下单|提交|安装|启动|停止|重启|打开|发送|保存|写入|创建|拉取|克隆|编译|"
    r"git |npm |pip |python |rm |cd |curl |sudo |ssh |brew |docker |ls |cat |make )", re.I)
_KP_SPLIT = re.compile(r"[？?！!\n；;]|(并且|以及|另外|还有|同时)")
_POLITE = re.compile(r"^(请|请问|帮我|帮忙|能不能|可以|可否|麻烦|我想|我要|我想知道|我想问|一下)+")
_SENT_SPLIT = re.compile(r"[。！？!?.\n]+")


def tokenize(text: str) -> List[str]:
    """拉丁词 + 数字 + CJK 二元组；去停用词。"""
    out: List[str] = []
    if not text:
        return out
    for m in _LATIN.finditer(text):
        w = m.group(0).lower()
        if w not in STOP:
            out.append(w)
    for m in _NUM.finditer(text):
        out.append(m.group(0))
    cleaned = _PUNCT.sub(" ", text)
    for run in _CJK.findall(cleaned):
        if len(run) == 1:
            out.append(run)
        for i in range(len(run) - 1):
            bg = run[i:i + 2]
            if bg not in STOP:
                out.append(bg)
    return out


def tf(tokens: List[str]) -> Counter:
    c = Counter(tokens)
    total = sum(c.values())
    if total == 0:
        return Counter()
    return Counter({k: v / total for k, v in c.items()})


def cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    small, big = (a, b) if len(a) <= len(b) else (b, a)
    dot = sum(v * big.get(k, 0.0) for k, v in small.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def text_cosine(a: str, b: str) -> float:
    return cosine(tf(tokenize(a)), tf(tokenize(b)))


def question_type(q: str) -> str:
    if _PREDICT.search(q):
        return "predict"
    if _COMPARE.search(q):
        return "compare"
    if re.search(r"(怎么|如何|怎样|how)", q, re.I):
        return "how"
    if re.search(r"(什么|哪个|哪些|what|which)", q, re.I):
        return "what"
    if re.search(r"(为什么|为何|why)", q, re.I):
        return "why"
    return "other"


def novelty(q: str) -> int:
    """预测/比较新方案 = 超出知识库的问题。"""
    return 1 if question_type(q) in ("predict", "compare") else 0


def is_action_request(q: str) -> bool:
    return bool(_ACTION.search(q))


def has_time_word(q: str) -> int:
    return 1 if _TIME.search(q) else 0


def key_points(q: str) -> List[str]:
    """启发式要点分解：按句末标点/并列词切，去礼貌前缀。"""
    parts = []
    for p in _KP_SPLIT.split(q):
        if not p:
            continue
        p = _POLITE.sub("", p.strip())
        p = p.strip(" ，,。.；;")
        if len(p) >= 2 and p not in parts:
            parts.append(p)
    return parts or [q.strip()]


def sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def jaccard(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def hand_features(q: str, hits_n: int = 0, top_sim: float = 0.0,
                  coverage: float = 0.0) -> Dict[str, float]:
    kps = key_points(q)
    return {
        "log_len": math.log1p(len(q)),
        "n_kp": float(len(kps)),
        "is_action": 1.0 if is_action_request(q) else 0.0,
        "is_predict": float(novelty(q)),
        "has_code": 1.0 if _CODE.search(q) else 0.0,
        "has_time": float(has_time_word(q)),
        "top_sim": float(top_sim),
        "coverage": float(coverage),
        "novelty": float(novelty(q)),
        "log_hits": math.log1p(hits_n),
    }


def kp_coverage(kps: List[str], texts: List[str], tau: float = 0.3) -> float:
    """每个要点至少被一个文本片段以 ≥tau 的余弦覆盖。"""
    if not kps:
        return 0.0
    ktfs = [tf(tokenize(k)) for k in kps]
    ttfs = [tf(tokenize(t)) for t in texts if t]
    if not ttfs:
        return 0.0
    ok = 0
    for k in ktfs:
        if any(cosine(k, t) >= tau for t in ttfs):
            ok += 1
    return ok / len(kps)


def term_coverage(kps: List[str], text: str) -> float:
    """答案里出现了多少要点词（二元组重叠）。"""
    if not kps:
        return 1.0
    tt = set(tokenize(text))
    ok = 0
    for k in kps:
        kt = [t for t in tokenize(k) if len(t) >= 2]
        if kt and sum(1 for t in kt if t in tt) / len(kt) >= 0.5:
            ok += 1
    return ok / len(kps)
