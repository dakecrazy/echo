"""结果标签：只收可观测事件，权重与置信度写死；不确定就不造标签。"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from .features import text_cosine

THANKS = re.compile(r"(谢谢|感谢|多谢|thanks|thank you|👍|对的|正确|很好|搞定|明白了|懂了|可以了)", re.I)
CORRECTION = re.compile(
    r"^\s*(不对|不是|错了|搞错|没有啊|不是这个|不是这样|你理解错|no,|no |wrong|actually|不是的|别)", re.I)
EXPLICIT = {
    "ok": ("explicit_ok", 1.0),
    "bad": ("explicit_bad", -1.0),
    "confirm": ("confirm", 1.0),
}
REASK_TAU = 0.9
REASK_WINDOW_S = 24 * 3600.0


def detect_outcome(prev_q: str, new_msg: str, prev_ts: float, now: float) -> List[Dict[str, Any]]:
    """新消息到达时对照上一轮问题，推断上一轮的结果标签。"""
    out: List[Dict[str, Any]] = []
    msg = (new_msg or "").strip()
    if not msg or not prev_q:
        return out
    if CORRECTION.search(msg):
        out.append({"label": "correction", "confidence": 0.6, "rule": "correction_regex"})
        return out
    if len(msg) <= 40 and THANKS.search(msg):
        out.append({"label": "thanks", "confidence": 1.0, "rule": "thanks_regex_short"})
        return out
    if now - prev_ts <= REASK_WINDOW_S and text_cosine(prev_q, msg) >= REASK_TAU:
        out.append({"label": "reask_24h", "confidence": 0.6, "rule": "same_cluster_reask"})
    return out


def explicit(label: str) -> Tuple[str, float]:
    if label not in EXPLICIT:
        raise ValueError("label must be one of ok|bad|confirm")
    return EXPLICIT[label]


def judge(verdict_pos: bool) -> Dict[str, Any]:
    """模型自评，权重 ≤0.3，永不冒充真值。"""
    return {"label": "judge_pos" if verdict_pos else "judge_neg", "confidence": 0.3, "rule": "llm_critic"}
