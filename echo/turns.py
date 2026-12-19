"""turn 投影（事件 → 记录）、统计、审计。投影可随时从事件重建。"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Tuple

from .schema import ROUTE_BASELINE, ROUTE_PASSTHROUGH, reward_from_labels


def project(events: List[Dict[str, Any]], lam: float = 0.05) -> List[Dict[str, Any]]:
    turns: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for ev in events:
        tid = ev["turn_id"]
        if ev["type"] == "import":
            continue  # 导入事件不是一轮
        p = ev.get("payload") or {}
        if tid not in turns:
            turns[tid] = {"turn_id": tid, "ts": ev["ts"], "labels": [], "steps": [], "versions": {"schema": ev.get("schema_version")}}
            order.append(tid)
        rec = turns[tid]
        t = ev["type"]
        if t == "request_received":
            rec["question"] = p.get("question")
            rec["session"] = p.get("session")
            rec["has_tools"] = p.get("has_tools")
            rec["redactions"] = p.get("redactions")
        elif t == "pre_gate":
            rec["pre_gate"] = p
        elif t == "trial_retrieval":
            rec["retrieval"] = {k: p.get(k) for k in ("hits", "top_sim", "margin", "coverage", "max_qscore", "key_points")}
        elif t == "route_decided":
            rec["decision"] = {k: p.get(k) for k in ("route", "params", "propensity", "reason", "downgrade",
                                                      "sufficiency", "cold_start", "policy_version", "shadow")}
            rec["x_raw"] = p.get("x_raw")
        elif t == "reasoning_step":
            rec["steps"].append(p)
        elif t == "answer_emitted":
            rec["route"] = p.get("route")
            rec["answer"] = {k: p.get(k) for k in ("answer_sha", "citations", "k_used", "converged", "stop_reason")}
            rec["answer_text"] = p.get("answer")
        elif t == "cost_recorded":
            rec["cost"] = p
        elif t in ("outcome", "feedback"):
            if p.get("label"):
                rec["labels"].append({"label": p["label"], "confidence": p.get("confidence", 0.0), "rule": p.get("rule")})
        elif t == "reward_computed":
            rec["reward"] = p.get("reward")
    for tid in order:
        rec = turns[tid]
        if rec["labels"] and "reward" not in rec:
            cost = ((rec.get("cost") or {}).get("total")) or 0
            rec["reward"] = round(reward_from_labels(rec["labels"], cost, lam), 4)
        rec.setdefault("route", None)
    return [turns[t] for t in order]


def write_turns(events_path: str, turns_path: str, lam: float = 0.05) -> int:
    from .events import EventLog
    turns = project(EventLog(events_path).read_all(), lam)
    tmp = turns_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for t in turns:
            f.write(json.dumps(t, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, turns_path)
    return len(turns)


def load_turns(turns_path: str) -> List[Dict[str, Any]]:
    out = []
    if not os.path.exists(turns_path):
        return out
    with open(turns_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def stats(turns: List[Dict[str, Any]], oracle: bool = False) -> Dict[str, Any]:
    by_route: Dict[str, int] = defaultdict(int)
    cost_by_route: Dict[str, List[int]] = defaultdict(list)
    reward_by_route: Dict[str, List[float]] = defaultdict(list)
    label_counts: Dict[str, int] = defaultdict(int)
    labeled = 0
    for t in turns:
        r = t.get("route") or "ABORTED"
        by_route[r] += 1
        c = (t.get("cost") or {}).get("total") or 0
        if r != ROUTE_PASSTHROUGH:
            cost_by_route[r].append(int(c))
        if t.get("labels"):
            labeled += 1
            for lb in t["labels"]:
                label_counts[lb["label"]] += 1
        if t.get("reward") is not None:
            reward_by_route[r].append(float(t["reward"]))
    out: Dict[str, Any] = {
        "n_turns": len(turns),
        "by_route": dict(by_route),
        "mean_tokens_by_route": {r: round(sum(v) / len(v), 1) for r, v in cost_by_route.items() if v},
        "labeled_turns": labeled,
        "unlabeled_share": round(1 - labeled / len(turns), 3) if turns else None,
        "label_counts": dict(label_counts),
        "mean_reward_by_route": {r: round(sum(v) / len(v), 3) for r, v in reward_by_route.items() if v},
    }
    if oracle and turns:
        groups: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        for t in turns:
            if t.get("reward") is not None and t.get("question"):
                groups[t["question"]][t.get("route") or "?"].append(float(t["reward"]))
        multi = {q: {r: sum(v) / len(v) for r, v in d.items()} for q, d in groups.items() if len(d) >= 2}
        if multi:
            policy = sum(sum(d.values()) / len(d) for d in multi.values()) / len(multi)
            best = sum(max(d.values()) for d in multi.values()) / len(multi)
            out["oracle"] = {"clusters_with_multi_routes": len(multi), "policy_mean": round(policy, 3), "oracle_mean": round(best, 3)}
        else:
            out["oracle"] = {"clusters_with_multi_routes": 0, "note": "需要同一问题的多条路线观测"}
    return out


def audit(events: List[Dict[str, Any]], chain_ok: bool, bad_seq: int) -> Tuple[bool, List[str]]:
    turns = project(events)
    lines = ["events=%d chain=%s" % (len(events), "OK" if chain_ok else "BROKEN at seq %s" % bad_seq)]
    ok = chain_ok
    no_decision = 0
    bad_prop = 0
    no_cost = 0
    aborted = 0
    for t in turns:
        r = t.get("route")
        if r is None:
            if t.get("pre_gate"):
                aborted += 1
            continue
        if r == ROUTE_PASSTHROUGH:
            if (t.get("pre_gate") or {}).get("decision") != "passthrough":
                no_decision += 1
        elif r in ("RETRIEVE", "REASON", "HYBRID", ROUTE_BASELINE):
            d = t.get("decision")
            if not d:
                no_decision += 1
            else:
                p = d.get("propensity")
                if p is None or not (0.0 < float(p) <= 1.0):
                    bad_prop += 1
        if r is not None and not t.get("cost"):
            no_cost += 1
    lines.append("turns=%d  aborted=%d  without_decision=%d  bad_propensity=%d  without_cost=%d"
                 % (len(turns), aborted, no_decision, bad_prop, no_cost))
    if no_decision or bad_prop or no_cost:
        ok = False
        lines.append("INVARIANT VIOLATION")
    else:
        lines.append("invariants: OK")
    return ok, lines
