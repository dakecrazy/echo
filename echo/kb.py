"""知识库：以"问题"为一等公民的分级记录。Q 向量余弦 + 文本余弦；簇在检索时贪心计算。"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from . import features as F
from .redact import redact

SCHEMA = """
CREATE TABLE IF NOT EXISTS kb_records (
  id TEXT PRIMARY KEY, q_norm TEXT NOT NULL, q_raw TEXT, summary TEXT, claims TEXT,
  grade TEXT NOT NULL, confidence REAL, created_at REAL, expires_at REAL,
  source TEXT, domain TEXT, q_tf TEXT, doc_tf TEXT
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY, turn_id TEXT, q TEXT, ts REAL, arm TEXT, x TEXT, cost INTEGER, route TEXT
);
CREATE TABLE IF NOT EXISTS predictor_state (
  arm TEXT NOT NULL, kind TEXT NOT NULL, a TEXT, b TEXT, n INTEGER, updated_at REAL, extra TEXT,
  PRIMARY KEY (arm, kind)
);
"""


def _dumps(o: Any) -> str:
    return json.dumps(o, ensure_ascii=False, sort_keys=True)


class KB:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.executescript(SCHEMA)
        self.conn.row_factory = sqlite3.Row
        self._idf_cache_key = -1
        self._idf: Dict[str, float] = {}
        self._lock = threading.Lock()

    # ---------- 写 ----------
    def _next_id(self) -> str:
        row = self.conn.execute("SELECT value FROM meta WHERE key='seq'").fetchone()
        n = int(row["value"]) + 1 if row else 1
        self.conn.execute(
            "INSERT INTO meta(key,value) VALUES('seq',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (str(n),))
        return "K%06d" % n

    def add_record(self, q_norm: str, summary: str, claims: Optional[List[Dict[str, Any]]] = None,
                   grade: str = "inference", confidence: float = 0.3, created_at: Optional[float] = None,
                   expires_at: Optional[float] = None, source: Optional[Dict[str, Any]] = None,
                   domain: Optional[str] = None, q_raw: Optional[str] = None) -> str:
        with self._lock:
            q_norm_r, _ = redact(q_norm or "")
            summary_r, _ = redact(summary or "")
            claims = claims or []
            rid = self._next_id()
            now = time.time()
            created_at = created_at or now
            if expires_at is None:
                days = 180 if grade == "inference" else 3650
                expires_at = created_at + days * 86400
            claims_text = " ".join(c.get("text", "") for c in claims if isinstance(c, dict))
            self.conn.execute(
                "INSERT INTO kb_records(id,q_norm,q_raw,summary,claims,grade,confidence,created_at,expires_at,"
                "source,domain,q_tf,doc_tf) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (rid, q_norm_r, redact(q_raw or "")[0], summary_r, _dumps(claims), grade, confidence,
                 created_at, expires_at, _dumps(source or {}), domain,
                 _dumps(dict(F.tf(F.tokenize(q_norm_r)))),
                 _dumps(dict(F.tf(F.tokenize(q_norm_r + " " + summary_r + " " + claims_text))))))
            self.conn.commit()
            self._idf_cache_key = -1
            return rid

    def confirm(self, record_id: str) -> bool:
        with self._lock:
            cur = self.conn.execute(
                "UPDATE kb_records SET grade='fact', confidence=1.0, expires_at=? WHERE id=?",
                (time.time() + 3650 * 86400, record_id))
            self.conn.commit()
            return cur.rowcount > 0

    def latest_for_turn(self, turn_id: str) -> Optional[str]:
        row = self.conn.execute("SELECT id FROM kb_records WHERE source LIKE ? ORDER BY created_at DESC LIMIT 1",
                                ("%" + turn_id + "%",)).fetchone()
        return row["id"] if row else None

    def count(self, grade: Optional[str] = None) -> int:
        if grade:
            row = self.conn.execute("SELECT COUNT(*) c FROM kb_records WHERE grade=?", (grade,)).fetchone()
        else:
            row = self.conn.execute("SELECT COUNT(*) c FROM kb_records").fetchone()
        return int(row["c"])

    # ---------- 读 ----------
    def _all(self) -> List[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM kb_records").fetchall()

    def _idf_map(self, rows: List[sqlite3.Row]) -> Dict[str, float]:
        df: Dict[str, int] = {}
        for r in rows:
            for t in json.loads(r["doc_tf"]).keys():
                df[t] = df.get(t, 0) + 1
        n = max(1, len(rows))
        return {t: math.log((1 + n) / (1 + d)) + 1.0 for t, d in df.items()}

    def _tfidf(self, tf_counter: Dict[str, float], idf: Dict[str, float]) -> Dict[str, float]:
        return {t: v * idf.get(t, 1.0) for t, v in tf_counter.items()}

    @staticmethod
    def _mass_cov(a: Dict[str, float], b: Dict[str, float]) -> float:
        """a 的质量有多少被 b 解释（对文档长度鲁棒）。"""
        tot = sum(a.values())
        if tot <= 0:
            return 0.0
        return sum(v for t, v in a.items() if t in b) / tot

    def _score(self, qv: Dict[str, float], dtf: Dict[str, float]) -> float:
        """文档分 = 0.5·余弦 + 0.5·查询覆盖率（短查询对长文档时余弦会被系统性压低）。"""
        return 0.5 * _cos(qv, dtf) + 0.5 * self._mass_cov(qv, dtf)

    @staticmethod
    def _qsim(qv: Dict[str, float], rv: Dict[str, float]) -> float:
        """问题相似 = 正反两个方向覆盖率的几何平均（近似重复 ≈ 1）。"""
        return (KB._mass_cov(qv, rv) * KB._mass_cov(rv, qv)) ** 0.5

    def search(self, query: str, k: int = 4, tau: float = 0.5, now: Optional[float] = None) -> Dict[str, Any]:
        """返回 {hits:[{id,score,grade,confidence,age_days,cluster,summary,near_dup}], top_sim, margin, clusters_n}。
        margin 在簇之间计算：重复问题不会把 margin 压到 0。"""
        now = now or time.time()
        rows = self._all()
        if not rows:
            return {"hits": [], "top_sim": 0.0, "margin": 0.0, "clusters_n": 0, "max_qscore": 0.0}
        if self._idf_cache_key != len(rows):
            self._idf = self._idf_map(rows)
            self._idf_cache_key = len(rows)
        idf = self._idf
        qv = self._tfidf(dict(F.tf(F.tokenize(query))), idf)
        scored = []
        for r in rows:
            dtf = self._tfidf(json.loads(r["doc_tf"]), idf)
            score = self._score(qv, dtf)
            qscore = self._qsim(qv, self._tfidf(json.loads(r["q_tf"]), idf))
            if score <= 0.0:
                continue
            age = (now - float(r["created_at"])) / 86400.0
            grade = r["grade"]
            if grade != "fact" and r["expires_at"] is not None and float(r["expires_at"]) < now:
                grade = "stale"
            scored.append({"id": r["id"], "score": round(score, 4), "qscore": round(qscore, 4), "grade": grade,
                           "confidence": r["confidence"], "age_days": round(age, 1),
                           "summary": r["summary"], "q_norm": r["q_norm"], "_qtf": json.loads(r["q_tf"])})
        scored.sort(key=lambda h: (-h["score"], h["id"]))
        cands = [h for h in scored if h["score"] >= tau][: max(k * 3, k)]
        # 簇：候选中问题向量余弦 ≥ 0.9 归同簇（只向前辈看，保证簇 id 稳定）
        cid = 0
        for i, h in enumerate(cands):
            placed = False
            for j in range(i):
                c = cands[j]
                if self._qsim(self._tfidf(h["_qtf"], idf), self._tfidf(c["_qtf"], idf)) >= 0.9:
                    h["cluster"] = c["cluster"]
                    placed = True
                    break
            if not placed:
                cid += 1
                h["cluster"] = cid
        hits = cands[:k]
        top_sim = hits[0]["score"] if hits else 0.0
        margin = 0.0
        if hits:
            for h in cands:
                if h["cluster"] != hits[0]["cluster"]:
                    margin = max(0.0, hits[0]["score"] - h["score"])
                    break
        near = max((h["qscore"] for h in hits), default=0.0)
        for h in hits:
            h.pop("_qtf", None)
            h["near_dup"] = h["qscore"] >= 0.95
        return {"hits": hits, "top_sim": round(top_sim, 4), "margin": round(margin, 4), "clusters_n": cid,
                "max_qscore": round(near, 4)}

    def near_duplicate(self, query: str, threshold: float = 0.95) -> Optional[Dict[str, Any]]:
        rows = self._all()
        if not rows:
            return None
        if self._idf_cache_key != len(rows):
            self._idf = self._idf_map(rows)
            self._idf_cache_key = len(rows)
        qv = self._tfidf(dict(F.tf(F.tokenize(query))), self._idf)
        best, bs = None, 0.0
        for r in rows:
            s = self._qsim(qv, self._tfidf(json.loads(r["q_tf"]), self._idf))
            if s > bs:
                best, bs = r, s
        if best is not None and bs >= threshold:
            return {"id": best["id"], "score": round(bs, 4), "summary": best["summary"], "grade": best["grade"],
                    "q_norm": best["q_norm"], "claims": json.loads(best["claims"] or "[]")}
        return None


def _cos(a: Dict[str, float], b: Dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    small, big = (a, b) if len(a) <= len(b) else (b, a)
    dot = sum(v * big.get(k, 0.0) for k, v in small.items())
    na = sum(v * v for v in a.values()) ** 0.5
    nb = sum(v * v for v in b.values()) ** 0.5
    return dot / (na * nb) if na and nb else 0.0
