"""历史导入：只做 KB 冷启动（grade=inference），不进策略训练（无决策、无 propensity）。"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from typing import Any, Dict, Optional

from .events import EventLog
from .kb import KB
from .redact import redact


def _log_import(log: EventLog, kind: str, n: int, extra: Dict[str, Any], schema_version: str) -> None:
    log.append("import", "import-%s" % kind, {"kind": kind, "n": n, **extra}, schema_version)


def import_jsonl(cfg, path: str, limit: Optional[int] = None) -> Dict[str, Any]:
    kb = KB(cfg.db_path)
    log = EventLog(cfg.events_path)
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            q = str(rec.get("q") or "").strip()
            a = str(rec.get("a") or rec.get("answer") or "").strip()
            if not q or not a:
                continue
            ts = rec.get("ts")
            created = float(ts) if isinstance(ts, (int, float)) else None
            kb.add_record(q, summary=redact(a)[0][:1500], grade="inference", confidence=0.3, created_at=created,
                          expires_at=(created or time.time()) + 180 * 86400,
                          source={"kind": "jsonl", "ref": os.path.basename(path), "orig": rec.get("source")})
            n += 1
            if limit and n >= limit:
                break
    _log_import(log, "jsonl", n, {"path": path}, cfg.schema_version)
    return {"imported": n, "kb_total": kb.count()}


_NOISE = ("[IMPORTANT:", "You've reached", "[SYSTEM", "<system", "[Voice channel", "[OUT-OF-BAND", "Background process",
          "scheduled cron job", "[ASYNC", "Tool ran without output", "[Tool result]", "Exit code:", "Output of the tool")


def _is_noise(text: str) -> bool:
    t = (text or "").lstrip()
    return (not t) or len(t) < 4 or any(t.startswith(p) or t.startswith("\n") and p in t[:200] for p in _NOISE)


def _clean_question(text: str) -> str:
    """去掉 Discord 网关注入的元数据行，保留用户原话。"""
    out = []
    for line in (text or "").splitlines():
        s = line.strip()
        if s.startswith("[Triggering message id:") or s.startswith("[Replying to:") or s.startswith("[Context from") \
                or s.startswith("[The user sent") or s.startswith("Gateway message origin"):
            continue
        out.append(line)
    return "\n".join(out).strip()


def import_hermes(cfg, limit: Optional[int] = None, db_path: Optional[str] = None) -> Dict[str, Any]:
    """从 Hermes state.db 抽相邻 (user → assistant, 无工具调用, 回答 > 80 字) 对；过滤系统注入的伪 user 消息。只读打开。"""
    db_path = db_path or os.path.expanduser("~/.hermes/state.db")
    if not os.path.exists(db_path):
        return {"imported": 0, "error": "not found: %s" % db_path}
    src = sqlite3.connect("file:%s?mode=ro" % db_path, uri=True)
    kb = KB(cfg.db_path)
    log = EventLog(cfg.events_path)
    n = 0
    skipped = 0
    sessions = [r[0] for r in src.execute("SELECT id FROM sessions ORDER BY started_at")]
    for sid in sessions:
        rows = src.execute("SELECT role, content, tool_calls, timestamp FROM messages WHERE session_id=? ORDER BY id", (sid,)).fetchall()
        for i in range(len(rows) - 1):
            role, content, tool_calls, ts = rows[i]
            nrole, ncontent, ntools, _ = rows[i + 1]
            if role != "user" or not content or nrole != "assistant" or not ncontent:
                continue
            if ntools and str(ntools).strip() not in ("", "[]", "null"):
                continue
            if len(content) > 2000 or len(ncontent) <= 80 or _is_noise(content):
                skipped += 1
                continue
            q = _clean_question(content)
            if len(q) > 600 or _is_noise(q):
                skipped += 1  # 粘贴的长文档 / 系统注入，不是问题
                continue
            kb.add_record(q, summary=ncontent.strip()[:1500], grade="inference", confidence=0.3,
                          created_at=float(ts or time.time()), expires_at=float(ts or time.time()) + 180 * 86400,
                          source={"kind": "hermes", "ref": sid})
            n += 1
            if limit and n >= limit:
                break
        if limit and n >= limit:
            break
    src.close()
    _log_import(log, "hermes", n, {"db": db_path, "skipped_noise_or_short": skipped}, cfg.schema_version)
    return {"imported": n, "skipped": skipped, "kb_total": kb.count()}
