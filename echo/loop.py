"""外壳主流程：一个循环、两个早退点。
预门控 → 对照组/试检索 → 路由 → (检索够→直接答 | 推理 d 轮→收敛) → 写回 → 会话记忆。
每一步都是事件；turn 由事件投影得到。
M0 流式：handle() 增加 on_raw/on_delta 回调——
  PASSTHROUGH/BASELINE：上游 SSE 原始字节逐行透传（tool_calls 分片保真）；
  REASON/HYBRID：仅最后一轮（t==d）流式文本增量，t<d 的内部迭代不外泄；
  RETRIEVE（0 token）与空终稿：无回调 → 网关合成完整 SSE。
语义与 MoM 非流式严格一致（t==d 是深度上限，流式不损失任何收敛机会）；
事件在流结束后写（旁路记录，不阻塞流）。"""
from __future__ import annotations

import json
import random
import re
import sqlite3
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import features as F
from . import labels as L
from .events import EventLog
from .kb import KB
from .llm import LLMClient, LLMError
from .policy import (arm_of, baseline_draw, choose_route, pi0, rule_route, sufficiency)
from .predictor import Predictor
from .redact import redact
from .schema import (ROUTE_BASELINE, ROUTE_HYBRID, ROUTE_PASSTHROUGH, ROUTE_REASON, ROUTE_RETRIEVE,
                     new_turn_id, reward_from_labels, sha256_hex)

SYSTEM_GEN = "你是一个严谨、简洁的助手。只输出答案本身，不要寒暄。"
GEN_TMPL = """问题：{q}

要点：
{kps}

材料（可能不完整或有噪声，引用时在句末标注对应的 [K编号]）：
{materials}

请回答问题，逐条覆盖要点；来自材料的断言必须带 [K编号] 引用；材料不足以回答的部分明确写出"材料未覆盖"并给出你的推理。"""
REFINE_TMPL = """上一稿：
{prev}

审查结果：
- 未覆盖的要点：{missing}
- 无引用支撑的断言（材料存在时必须标注来源）：{unsupported}
- 结构：{structure}

请修订：保留正确内容，补齐缺失要点，为所有来自材料的断言加 [K编号]，删除无依据的断言。只输出修订后的答案。"""
CRITIC_SYS = "你是严格的评审。只输出 JSON：{\"verdict\": \"pos\" 或 \"neg\", \"missing\": [未覆盖要点], \"unsupported\": [无依据断言]}"
CITE_RE = re.compile(r"\[(K\d{6})\]")


def _tokens(usage: Dict[str, Any]) -> int:
    if not usage:
        return 0
    t = usage.get("total_tokens")
    if t is None:
        t = (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0)
    return int(t)


def _merge_usage(dst: Dict[str, int], usage: Dict[str, Any]) -> None:
    if not usage:
        return
    dst["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
    dst["completion_tokens"] += int(usage.get("completion_tokens") or 0)


def last_user_text(messages: List[Dict[str, Any]]) -> str:
    for m in reversed(messages):
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, list):
            return " ".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
        return str(c or "")
    return ""


def is_tool_followup(messages: List[Dict[str, Any]]) -> bool:
    """最后一条 user 之后出现了 tool 结果消息（harness 执行完工具回传结果）。"""
    for m in reversed(messages):
        r = m.get("role")
        if r == "user":
            break
        if r == "tool":
            return True
    return False


def rule_checks(draft: str, kps: List[str], hits: List[Dict[str, Any]], prev: Optional[str]) -> Dict[str, Any]:
    sents = F.sentences(draft)
    need_cite = bool(hits)
    unsupported = 0
    if need_cite:
        for s in sents:
            if len(s) >= 8 and not CITE_RE.search(s):
                unsupported += 1
    cov = F.term_coverage(kps, draft)
    structure_ok = len(draft) >= 40 and cov >= 0.6
    stability = F.jaccard(sents, F.sentences(prev)) if prev else 0.0
    return {"structure_ok": structure_ok, "term_coverage": round(cov, 3), "citations": len(CITE_RE.findall(draft)),
            "unsupported": unsupported, "need_cite": need_cite, "stability": round(stability, 3),
            "n_sent": len(sents)}


class Shell:
    def __init__(self, cfg, llm: Optional[LLMClient] = None):
        self.cfg = cfg
        self.log = EventLog(cfg.events_path)
        self.kb = KB(cfg.db_path)
        self.predictor = Predictor(cfg.db_path, tau_days=cfg.tau_decay_days, seed=cfg.seed)
        self.rng = random.Random(cfg.seed)
        self.llm = llm or LLMClient(cfg.upstream_base_url, cfg.api_key(), cfg.model)
        self.meta = sqlite3.connect(cfg.db_path, check_same_thread=False)
        self.meta.row_factory = sqlite3.Row
        self.meta.execute("CREATE TABLE IF NOT EXISTS turn_meta (turn_id TEXT PRIMARY KEY, session TEXT, q TEXT, "
                          "ts REAL, arm TEXT, x TEXT, cost INTEGER, route TEXT, kind TEXT DEFAULT 'question')")
        cols = [r[1] for r in self.meta.execute("PRAGMA table_info(turn_meta)")]
        if "kind" not in cols:
            self.meta.execute("ALTER TABLE turn_meta ADD COLUMN kind TEXT DEFAULT 'question'")
        self.meta.commit()

    # ---------- 会话 / 奖励 ----------
    def _save_meta(self, turn_id: str, session: str, q: str, ts: float, arm: str, x_raw: Dict[str, float],
                   cost: int, route: str, kind: str = "question") -> None:
        self.meta.execute("INSERT OR REPLACE INTO turn_meta(turn_id,session,q,ts,arm,x,cost,route,kind) VALUES(?,?,?,?,?,?,?,?,?)",
                          (turn_id, session, redact(q)[0][:4000], ts, arm, json.dumps(x_raw), cost, route, kind))
        self.meta.commit()

    def _prev_turn(self, session: str) -> Optional[sqlite3.Row]:
        """上一轮**用户发起的问题**（工具结果回传不算新一轮）。"""
        return self.meta.execute(
            "SELECT * FROM turn_meta WHERE session=? AND kind='question' ORDER BY ts DESC LIMIT 1", (session,)).fetchone()

    def _turn_meta(self, turn_id: str) -> Optional[sqlite3.Row]:
        return self.meta.execute("SELECT * FROM turn_meta WHERE turn_id=?", (turn_id,)).fetchone()

    def _labels_for(self, turn_id: str) -> List[Dict[str, Any]]:
        out = []
        for ev in self.log.iter():
            if ev["turn_id"] == turn_id and ev["type"] in ("outcome", "feedback"):
                p = ev["payload"]
                out.append({"label": p["label"], "confidence": float(p.get("confidence", 0.0))})
        return out

    def _apply_reward(self, turn_id: str) -> Optional[float]:
        row = self._turn_meta(turn_id)
        if not row:
            return None
        labs = self._labels_for(turn_id)
        if not labs:
            return None
        cost = int(row["cost"] or 0)
        r = reward_from_labels(labs, cost, self.cfg.lambda_cost)
        arm = row["arm"] or ""
        if arm and arm not in ("BASELINE", "PASSTHROUGH"):
            x_raw = json.loads(row["x"] or "{}")
            self.predictor.update(arm, x_raw, r, cost, fail=(r < 0), ts=time.time())
        self.log.append("reward_computed", turn_id, {"reward": round(r, 4), "labels": labs, "arm": arm, "cost_tokens": cost})
        return r

    def _evaluate_prev(self, session: str, new_msg: str) -> None:
        prev = self._prev_turn(session)
        if not prev:
            return
        labs = L.detect_outcome(prev["q"], new_msg, float(prev["ts"]), time.time())
        for lb in labs:
            self.log.append("outcome", prev["turn_id"], {**lb, "from_session": session, "from_turn_ts": time.time()})
        if labs:
            self._apply_reward(prev["turn_id"])

    def feedback(self, turn_id: str, label: str) -> Dict[str, Any]:
        name, _ = L.explicit(label)
        ev = self.log.append("feedback", turn_id, {"label": name, "confidence": 1.0, "ts": time.time()})
        r = self._apply_reward(turn_id)
        if label == "confirm":
            rid = self.kb.latest_for_turn(turn_id)
            if rid:
                self.kb.confirm(rid)
        return {"event_seq": ev["seq"], "label": name, "reward": r}

    # ---------- 上游调用（流式统一入口）----------
    def _call_llm(self, messages: List[Dict[str, Any]], *, tools: Optional[List[Any]] = None,
                  max_tokens: int = 1024, temperature: float = 0.3, extra: Optional[Dict[str, Any]] = None,
                  on_raw: Optional[Callable[[bytes], None]] = None,
                  on_delta: Optional[Callable[[str], None]] = None,
                  stream_text: bool = False) -> Dict[str, Any]:
        """on_raw：raw 模式逐字节透传；on_delta+stream_text：文本增量；否则一次性 chat()。"""
        if on_raw is not None:
            for ev in self.llm.chat_stream(messages, tools=tools, max_tokens=max_tokens,
                                           temperature=temperature, extra=extra, raw=True):
                if ev["kind"] == "raw":
                    on_raw(ev["bytes"])
                elif ev["kind"] == "result":
                    return ev["result"]
            raise LLMError("upstream stream ended without result")
        if stream_text and on_delta is not None:
            for ev in self.llm.chat_stream(messages, tools=tools, max_tokens=max_tokens,
                                           temperature=temperature, extra=extra, raw=False):
                if ev["kind"] == "delta":
                    on_delta(ev["text"])
                elif ev["kind"] == "result":
                    return ev["result"]
            raise LLMError("upstream stream ended without result")
        return self.llm.chat(messages, tools=tools, max_tokens=max_tokens, temperature=temperature, extra=extra)

    # ---------- 主流程 ----------
    def handle(self, messages: List[Dict[str, Any]], has_tools: bool, session: str,
               raw_body: Optional[Dict[str, Any]] = None,
               on_raw: Optional[Callable[[bytes], None]] = None,
               on_delta: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
        cfg = self.cfg
        t0 = time.time()
        q = last_user_text(messages)
        tool_followup = is_tool_followup(messages)
        q_red, redactions = redact(q)
        turn_id = new_turn_id()
        self.log.append("request_received", turn_id, {
            "question": q_red[:4000], "redactions": redactions, "session": session, "has_tools": has_tools,
            "model": cfg.model, "n_messages": len(messages), "tool_followup": tool_followup})

        if not tool_followup:  # 工具结果回传不是新问题：不推断上一轮结果、不写回
            self._evaluate_prev(session, q)

        decision, p_reason = pi0(has_tools or tool_followup, q)
        if tool_followup and decision == "passthrough":
            p_reason = "tool_followup"
        self.log.append("pre_gate", turn_id, {"decision": decision, "reason": p_reason})
        if decision == "passthrough":
            return self._passthrough(turn_id, messages, raw_body, session, q, t0, p_reason,
                                     kind="tool_followup" if tool_followup else "question", on_raw=on_raw)

        kps = F.key_points(q)
        x_raw = F.hand_features(q)
        hits_res: Dict[str, Any] = {"hits": [], "top_sim": 0.0, "margin": 0.0, "max_qscore": 0.0}
        shadow = None
        cold = self.predictor.rewarded_turns_count() < cfg.cold_start_min
        if baseline_draw(self.rng, cfg.baseline_eps):
            route, params, propensity, reason, downgrade = ROUTE_BASELINE, {}, round(cfg.baseline_eps, 4), "control_arm", None
            suff, coverage = None, 0.0
        else:
            hits_res = self.kb.search(q, k=3, tau=0.5)
            coverage = F.kp_coverage(kps, [h["summary"] + " " + h["q_norm"] for h in hits_res["hits"]])
            x_raw = F.hand_features(q, len(hits_res["hits"]), hits_res["top_sim"], coverage)
            nov = F.novelty(q)
            suff = sufficiency(hits_res["top_sim"], coverage, nov)
            top_grade = hits_res["hits"][0]["grade"] if hits_res["hits"] else None
            near = any(h.get("near_dup") for h in hits_res["hits"]) or hits_res["max_qscore"] >= cfg.near_dup_tau
            rule = rule_route(suff=suff, novelty=nov, top_grade=top_grade, near_dup=near, cold_start=cold,
                              s_hi=cfg.s_hi, s_lo=cfg.s_lo, max_depth=cfg.max_depth)
            if self.predictor.rewarded_turns_count() > 0:
                shadow = self.predictor.sample_rewards(self.predictor.x_from_raw(x_raw), lam_cost=cfg.lambda_cost)
            chosen = choose_route(rule, shadow, cfg.live_thompson, cfg.thompson_eps, self.rng)
            route, params, propensity = chosen["route"], chosen["params"], chosen["propensity"]
            reason, downgrade = chosen["reason"], chosen["downgrade"]

        self.log.append("trial_retrieval", turn_id, {
            "hits": [{k: h[k] for k in ("id", "score", "grade", "age_days", "cluster", "near_dup")} for h in hits_res["hits"]],
            "top_sim": hits_res["top_sim"], "margin": hits_res["margin"], "max_qscore": hits_res["max_qscore"],
            "coverage": round(coverage, 3), "key_points": kps})
        self.log.append("route_decided", turn_id, {
            "route": route, "params": params, "propensity": propensity, "reason": reason, "downgrade": downgrade,
            "shadow": shadow, "sufficiency": None if suff is None else round(suff, 4), "cold_start": cold,
            "policy_version": cfg.policy_version, "x_raw": x_raw})

        if route == ROUTE_BASELINE:
            content, usage, steps, k_used, converged, stop = self._plain(q, on_raw=on_raw)
            citations: List[str] = []
        elif route == ROUTE_RETRIEVE:
            content, usage, steps, k_used, converged, stop, citations = self._direct(q, hits_res)
        else:
            content, usage, steps, k_used, converged, stop, citations = self._reason(turn_id, q, kps, hits_res,
                                                                                     params, on_delta=on_delta)

        secs = round(time.time() - t0, 3)
        cost = _tokens(usage)
        ans_red, _ = redact(content)
        self.log.append("answer_emitted", turn_id, {
            "route": route, "answer_sha": sha256_hex(content)[:16], "answer": ans_red[:6000], "citations": citations,
            "k_used": k_used, "converged": converged, "stop_reason": stop})
        self.log.append("cost_recorded", turn_id, {"tokens_in": usage.get("prompt_tokens", 0),
                                                   "tokens_out": usage.get("completion_tokens", 0), "total": cost,
                                                   "seconds": secs})
        if route != ROUTE_BASELINE and content:
            summ = " ".join(F.sentences(content)[:3])[:800]
            self.kb.add_record(q, summary=summ, grade="inference", confidence=0.3, created_at=time.time(),
                               expires_at=time.time() + 90 * 86400, source={"kind": "writeback", "ref": turn_id})
        if cfg.critic and route in (ROUTE_REASON, ROUTE_HYBRID) and content:
            lab = L.judge(self._critic(q, content))
            self.log.append("outcome", turn_id, {**lab, "from_session": session, "from_turn_ts": time.time()})
            self._apply_reward(turn_id)
        self._save_meta(turn_id, session, q, t0, arm_of(route, params), x_raw, cost, route)
        return {"content": content, "usage": usage, "echo": {
            "turn_id": turn_id, "route": route, "params": params, "mode": "live", "propensity": propensity,
            "reason": reason, "downgrade": downgrade, "k_used": k_used, "converged": converged, "stop_reason": stop,
            "citations": citations, "shadow": shadow, "seconds": secs, "steps": steps}}

    # ---------- 分支 ----------
    def _passthrough(self, turn_id: str, messages: List[Dict[str, Any]], raw_body: Optional[Dict[str, Any]],
                     session: str, q: str, t0: float, p_reason: str = "", kind: str = "question",
                     on_raw: Optional[Callable[[bytes], None]] = None) -> Dict[str, Any]:
        tools = (raw_body or {}).get("tools")
        extra = {}
        if raw_body and raw_body.get("tool_choice"):
            extra["tool_choice"] = raw_body["tool_choice"]
        resp = self._call_llm(messages, tools=tools, max_tokens=int((raw_body or {}).get("max_tokens") or 2048),
                              extra=extra or None, on_raw=on_raw)
        content = resp["content"] or ""
        usage = {"prompt_tokens": int((resp["usage"] or {}).get("prompt_tokens") or 0),
                 "completion_tokens": int((resp["usage"] or {}).get("completion_tokens") or 0)}
        cost = _tokens(usage)
        secs = round(time.time() - t0, 3)
        self.log.append("answer_emitted", turn_id, {"route": ROUTE_PASSTHROUGH, "answer_sha": sha256_hex(content)[:16],
                                                    "answer": redact(content)[0][:6000], "citations": [], "k_used": 0,
                                                    "converged": None, "stop_reason": resp.get("finish_reason")})
        self.log.append("cost_recorded", turn_id, {"tokens_in": usage["prompt_tokens"], "tokens_out": usage["completion_tokens"],
                                                   "total": cost, "seconds": secs})
        self._save_meta(turn_id, session, q, t0, "PASSTHROUGH", {}, cost, ROUTE_PASSTHROUGH, kind=kind)
        return {"content": content, "tool_calls": resp.get("tool_calls"), "usage": resp["usage"], "echo": {
            "turn_id": turn_id, "route": ROUTE_PASSTHROUGH, "params": {}, "mode": "passthrough", "propensity": 1.0,
            "reason": "passthrough:" + p_reason, "downgrade": None, "shadow": None, "kind": kind,
            "k_used": 0, "converged": None, "stop_reason": "tool_calls" if resp.get("tool_calls") else resp.get("finish_reason"),
            "citations": [], "seconds": secs, "steps": []}}

    def _plain(self, q: str, on_raw: Optional[Callable[[bytes], None]] = None
               ) -> Tuple[str, Dict[str, int], List[Dict[str, Any]], int, Optional[bool], str]:
        resp = self._call_llm([{"role": "system", "content": SYSTEM_GEN}, {"role": "user", "content": q}],
                              max_tokens=1024, on_raw=on_raw)
        usage = {"prompt_tokens": int((resp["usage"] or {}).get("prompt_tokens") or 0),
                 "completion_tokens": int((resp["usage"] or {}).get("completion_tokens") or 0)}
        return resp["content"], usage, [], 1, None, "baseline_plain"

    def _direct(self, q: str, hits_res: Dict[str, Any]) -> Tuple[str, Dict[str, int], List[Dict[str, Any]], int, bool, str, List[str]]:
        near = self.kb.near_duplicate(q, self.cfg.near_dup_tau)
        if near:
            lines = [near["summary"]]
            for c in near["claims"]:
                if c.get("text"):
                    lines.append("- %s [%s]" % (c["text"], near["id"]))
            content = "\n".join(lines) + "\n\n（来自知识库 [%s]，等级 %s）" % (near["id"], near["grade"])
            cites = [near["id"]]
        else:
            h = hits_res["hits"][0]
            content = "%s\n\n（来自知识库 [%s]，等级 %s，%s 天前）" % (h["summary"], h["id"], h["grade"], h["age_days"])
            cites = [h["id"]]
        return content, {"prompt_tokens": 0, "completion_tokens": 0}, [{"exit": 1, "hit": cites[0]}], 0, True, "exit1_direct", cites

    def _materials(self, hits: List[Dict[str, Any]]) -> str:
        if not hits:
            return "（无）"
        return "\n".join("[%s] %s（等级 %s，%s 天前）" % (h["id"], h["summary"], h["grade"], h["age_days"]) for h in hits)

    def _reason(self, turn_id: str, q: str, kps: List[str], hits_res: Dict[str, Any], params: Dict[str, Any],
                on_delta: Optional[Callable[[str], None]] = None
                ) -> Tuple[str, Dict[str, int], List[Dict[str, Any]], int, bool, str, List[str]]:
        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        gen_user = GEN_TMPL.format(q=q, kps="\n".join("%d. %s" % (i + 1, k) for i, k in enumerate(kps)),
                                   materials=self._materials(hits_res["hits"]))
        prev = None
        steps = []
        converged = False
        draft = ""
        depth_cap = int(params.get("d", 1))
        for t in range(1, depth_cap + 1):
            if t == 1:
                msgs = [{"role": "system", "content": SYSTEM_GEN}, {"role": "user", "content": gen_user}]
            else:
                missing = [k for k, ok in zip(kps, checks["per_kp"]) if not ok]
                uns = checks["unsupported"]
                msgs = [{"role": "system", "content": SYSTEM_GEN}, {"role": "user", "content": gen_user},
                        {"role": "assistant", "content": prev},
                        {"role": "user", "content": REFINE_TMPL.format(
                            prev=prev, missing="、".join(missing) or "无", unsupported="%d 句" % uns,
                            structure="合格" if checks["structure_ok"] else "不合格（太短或要点覆盖不足）")}]
            # 仅最后一轮流式外泄（t==d 是深度上限，流式不损失收敛机会）；内部迭代不外泄
            stream_this = on_delta is not None and t == depth_cap
            resp = self._call_llm(msgs, max_tokens=2048, on_delta=on_delta if stream_this else None,
                                  stream_text=stream_this)  # 推理模型的思考 token 也计入，给足预算
            _merge_usage(usage, resp["usage"])
            draft = resp["content"] or ""
            if not draft.strip():  # 推理模型可能把预算全花在思考上，返回空终稿：不许覆盖上一稿
                self.log.append("reasoning_step", turn_id, {"t": t, "empty_draft": True,
                                                            "finish_reason": resp.get("finish_reason"), "usage": resp["usage"]})
                steps.append({"t": t, "empty_draft": True, "finish_reason": resp.get("finish_reason")})
                stop = "empty_draft_kept_prev" if prev else "empty_draft"
                return prev or "", usage, steps, len(steps), False, stop, CITE_RE.findall(prev or "")
            checks = rule_checks(draft, kps, hits_res["hits"], prev)
            checks["per_kp"] = [F.term_coverage([k], draft) >= 0.5 for k in kps]
            self.log.append("reasoning_step", turn_id, {"t": t, "checks": {k: v for k, v in checks.items() if k != "per_kp"},
                                                        "usage": resp["usage"]})
            steps.append({"t": t, **{k: v for k, v in checks.items() if k != "per_kp"}})
            converged = checks["structure_ok"] and t >= 2 and checks["stability"] >= 0.8
            prev = draft
            if converged:
                break
        stop = "converged" if converged else "depth_cap"
        return prev or "", usage, steps, len(steps), converged, stop, CITE_RE.findall(prev or "")

    def _critic(self, q: str, answer: str) -> bool:
        try:
            resp = self.llm.chat([{"role": "system", "content": CRITIC_SYS},
                                  {"role": "user", "content": "问题：%s\n\n答案：%s" % (q, answer[:4000])}], max_tokens=200,
                                 temperature=0.0)
            txt = (resp["content"] or "").strip()
            m = re.search(r"\{.*\}", txt, re.S)
            return bool(m and '"pos"' in m.group(0))
        except LLMError:
            return True
