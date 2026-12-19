"""schema：枚举、常量、canonical JSON、哈希。改动枚举必须升 SCHEMA_VERSION。"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from typing import Any, Dict, List, Tuple

SCHEMA_VERSION = "0.1.0"

ROUTE_RETRIEVE = "RETRIEVE"
ROUTE_REASON = "REASON"
ROUTE_HYBRID = "HYBRID"
ROUTE_BASELINE = "BASELINE"      # 对照组：裸调模型，不检索不推理
ROUTE_PASSTHROUGH = "PASSTHROUGH"  # 预门控透传：带工具/动作请求
ROUTES = [ROUTE_RETRIEVE, ROUTE_REASON, ROUTE_HYBRID]
DEPTHS = [1, 2, 4]
GRADES = ["fact", "inference", "stale"]

EVENT_TYPES = [
    "request_received", "pre_gate", "trial_retrieval", "route_decided",
    "retrieval_step", "reasoning_step", "answer_emitted", "cost_recorded",
    "outcome", "feedback", "reward_computed", "import",
]

# 标签权重（奖励 = Σ 权重·置信度 − λ·成本）
LABEL_WEIGHTS = {
    "thanks": 1.0, "explicit_ok": 1.0, "confirm": 1.0,
    "adoption": 0.8, "task_success": 0.8,
    "reask_24h": -0.6, "correction": -0.6, "explicit_bad": -1.0,
    "judge_pos": 0.3, "judge_neg": -0.3,   # 模型自评，永不冒充真值
}
LABEL_MAX_CONFIDENCE = {
    "explicit_ok": 1.0, "explicit_bad": 1.0, "confirm": 1.0, "thanks": 1.0,
    "adoption": 0.8, "task_success": 0.8,
    "reask_24h": 0.6, "correction": 0.6,
    "judge_pos": 0.3, "judge_neg": 0.3,
}

FEATURE_ORDER = [
    "log_len", "n_kp", "is_action", "is_predict", "has_code", "has_time",
    "top_sim", "coverage", "novelty", "log_hits",
]


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha1_hex(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def new_turn_id() -> str:
    return "t-%s-%s" % (time.strftime("%Y%m%d%H%M%S"), uuid.uuid4().hex[:8])


def new_event_type_check(t: str) -> None:
    if t not in EVENT_TYPES:
        raise ValueError("unknown event type: %s" % t)


def arms() -> List[Tuple[str, int]]:
    return [(r, d) for r in ROUTES for d in DEPTHS]


def arm_name(route: str, depth: int) -> str:
    return "%s:d%d" % (route, depth)


def reward_from_labels(labels: List[Dict[str, Any]], cost_tokens: float, lam: float) -> float:
    """labels: [{label, weight, confidence}] → 奖励。原始标签全存，奖励函数可改。"""
    r = 0.0
    for lb in labels:
        name = lb.get("label", "")
        w = LABEL_WEIGHTS.get(name, 0.0)
        c = float(min(float(lb.get("confidence", 0.0)), LABEL_MAX_CONFIDENCE.get(name, 0.0)))
        r += w * c
    return r - lam * float(cost_tokens) / 1000.0
