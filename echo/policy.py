"""策略：π₀ 预门控、π₁ 路由（规则实跑 / Thompson 影子）、π₂ 参数、对照组。
不对称默认：不确定 → 推理；RETRIEVE-only 需 fact 级命中或近似重复。"""
from __future__ import annotations

import random
from typing import Any, Dict, Optional, Tuple

from . import labels as L
from .features import is_action_request
from .schema import ROUTE_BASELINE, ROUTE_HYBRID, ROUTE_REASON, ROUTE_RETRIEVE, arm_name


def pi0(has_tools: bool, last_user: str) -> Tuple[str, str]:
    """返回 (decision ∈ {passthrough, enter}, reason)。只看 x_q，不检索。
    短致谢/纠正是对上一轮的结果信号，不是新问题 → 透传给模型寒暄，不走检索推理。"""
    if has_tools:
        return "passthrough", "tools_present"
    q = last_user or ""
    if is_action_request(q):
        return "passthrough", "action_request"
    if len(q) <= 40 and (L.THANKS.search(q) or L.CORRECTION.search(q)):
        return "passthrough", "acknowledgment"
    return "enter", "qa_like"


def sufficiency(top_sim: float, coverage: float, novelty: int) -> float:
    return 0.5 * top_sim + 0.3 * coverage + 0.2 * (1 - novelty)


def depth_for(suff: float, novelty: int, max_depth: int) -> int:
    d = 2 + round(2 * (1 - suff)) + novelty
    return int(max(1, min(max_depth, d)))


def rule_route(*, suff: float, novelty: int, top_grade: Optional[str], near_dup: bool,
               cold_start: bool, s_hi: float, s_lo: float, max_depth: int) -> Dict[str, Any]:
    """返回 {route, params, reason, downgrade}。
    不对称默认：RETRIEVE-only 只在命中为 fact 级时允许；近似重复但记录未确认 → HYBRID(d=1) 把它当材料重答一遍。"""
    params = {"k": 4, "tau": 0.5, "n_reform": 1, "d": depth_for(suff, novelty, max_depth)}
    if near_dup and top_grade != "fact":
        p = dict(params)
        p["d"] = 1
        return {"route": ROUTE_HYBRID, "params": p, "reason": "near_dup_unconfirmed", "downgrade": "unconfirmed_record"}
    if suff >= s_hi and novelty == 0 and top_grade == "fact":
        if cold_start and not near_dup:
            # 冷启动：非近似重复的 fact 充分也不单独检索（充分度仪器尚未校准）
            return {"route": ROUTE_HYBRID, "params": params, "reason": "fact_sufficient_cold_start", "downgrade": "cold_start"}
        return {"route": ROUTE_RETRIEVE, "params": params, "reason": "near_dup_fact" if near_dup else "fact_sufficient",
                "downgrade": None}
    if suff < s_lo or novelty == 1:
        return {"route": ROUTE_REASON, "params": params, "reason": "insufficient" if suff < s_lo else "novel",
                "downgrade": None}
    return {"route": ROUTE_HYBRID, "params": params, "reason": "partial", "downgrade": None}


def choose_route(rule: Dict[str, Any], shadow: Optional[Dict[str, Any]], live_thompson: bool,
                 eps: float, rng: random.Random) -> Dict[str, Any]:
    """实跑路由：默认规则；live_thompson 时按后验采样（ε 均匀探索）。propensity 记录用于离线评估。"""
    if not live_thompson or not shadow:
        out = dict(rule)
        out["propensity"] = 1.0
        out["shadow"] = shadow
        return out
    names = list(shadow["propensities"].keys())
    if rng.random() < eps:
        pick = rng.choice(names)
        prop = eps / len(names)
    else:
        pick = shadow["chosen"]
        prop = (1 - eps) * shadow["propensities"][pick]
    route, depth = pick.rsplit(":d", 1)
    depth = int(depth)
    params = dict(rule["params"])
    params["d"] = depth
    return {"route": route, "params": params, "reason": "thompson_live", "downgrade": None,
            "propensity": round(prop, 5), "shadow": shadow}


def baseline_draw(rng: random.Random, eps0: float) -> bool:
    return eps0 > 0.0 and rng.random() < eps0


def arm_of(route: str, params: Dict[str, Any]) -> str:
    if route == ROUTE_BASELINE:
        return "BASELINE"
    d = int(params.get("d", 1))
    if d not in (1, 2, 4):
        d = min((1, 2, 4), key=lambda v: abs(v - d))
    return arm_name(route, d)
