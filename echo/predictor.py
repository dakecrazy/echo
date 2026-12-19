"""模型的模型：每臂一个贝叶斯线性预测器 f(q,θ) → (奖励, 成本, 失败概率)。
后验 Σ=(XᵀWX+λI)⁻¹ 以运行统计量 A,b 保存，带时间衰减；Thompson 从后验采样。"""
from __future__ import annotations

import json
import math
import random
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple

from .schema import FEATURE_ORDER, arms, arm_name

D = len(FEATURE_ORDER)


# ---------- 小矩阵工具（stdlib） ----------
def mat_inv(a: List[List[float]]) -> List[List[float]]:
    n = len(a)
    m = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[p][c]) < 1e-12:
            raise ValueError("singular matrix")
        m[c], m[p] = m[p], m[c]
        pv = m[c][c]
        m[c] = [v / pv for v in m[c]]
        for r in range(n):
            if r != c and m[r][c] != 0.0:
                f = m[r][c]
                m[r] = [rv - f * cv for rv, cv in zip(m[r], m[c])]
    return [row[n:] for row in m]


def cholesky(a: List[List[float]]) -> List[List[float]]:
    n = len(a)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                L[i][j] = math.sqrt(max(s, 1e-9))
            else:
                L[i][j] = s / L[j][j] if L[j][j] else 0.0
    return L


def matvec(m: List[List[float]], v: List[float]) -> List[float]:
    return [sum(a * b for a, b in zip(row, v)) for row in m]


def dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def outer(x: List[float]) -> List[List[float]]:
    return [[xi * xj for xj in x] for xi in x]


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


class Predictor:
    def __init__(self, db_path: str, lam: float = 1.0, tau_days: float = 60.0, seed: Optional[int] = None):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute("CREATE TABLE IF NOT EXISTS predictor_state (arm TEXT NOT NULL, kind TEXT NOT NULL, "
                          "a TEXT, b TEXT, n INTEGER, updated_at REAL, extra TEXT, PRIMARY KEY (arm, kind))")
        self.lam = lam
        self.tau_days = tau_days
        self.rng = random.Random(seed)

    # ---------- 持久化 ----------
    def _get(self, arm: str, kind: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute("SELECT a,b,n,updated_at,extra FROM predictor_state WHERE arm=? AND kind=?",
                                (arm, kind)).fetchone()
        if not row:
            return None
        return {"a": json.loads(row[0]) if row[0] else None, "b": json.loads(row[1]) if row[1] else None,
                "n": int(row[2] or 0), "updated_at": float(row[3] or 0), "extra": json.loads(row[4]) if row[4] else None}

    def _put(self, arm: str, kind: str, a: Any, b: Any, n: int, ts: float, extra: Any = None) -> None:
        self.conn.execute("INSERT INTO predictor_state(arm,kind,a,b,n,updated_at,extra) VALUES(?,?,?,?,?,?,?) "
                          "ON CONFLICT(arm,kind) DO UPDATE SET a=excluded.a,b=excluded.b,n=excluded.n,"
                          "updated_at=excluded.updated_at,extra=excluded.extra",
                          (arm, kind, json.dumps(a), json.dumps(b), n, ts, json.dumps(extra)))
        self.conn.commit()

    # ---------- 标准化 ----------
    def _scaler_update(self, x_raw: List[float]) -> Tuple[List[float], List[float]]:
        row = self._get("*", "scaler")
        if row is None or not row["extra"]:
            mean = list(x_raw)
            m2 = [0.0] * D
            n = 1
        else:
            e = row["extra"]
            mean, m2, n = list(e["mean"]), list(e["m2"]), int(e["n"]) + 1
            for i in range(D):
                d = x_raw[i] - mean[i]
                mean[i] += d / n
                m2[i] += d * (x_raw[i] - mean[i])
        self._put("*", "scaler", None, None, n, time.time(), {"mean": mean, "m2": m2, "n": n})
        std = [math.sqrt(m2[i] / n) if n > 1 and m2[i] > 0 else 1.0 for i in range(D)]
        return mean, std

    def _scaler(self) -> Tuple[List[float], List[float]]:
        row = self._get("*", "scaler")
        if row is None or not row["extra"]:
            return [0.0] * D, [1.0] * D
        e = row["extra"]
        n = int(e["n"])
        std = [math.sqrt(e["m2"][i] / n) if n > 1 and e["m2"][i] > 0 else 1.0 for i in range(D)]
        return list(e["mean"]), std

    def x_from_raw(self, x_raw: Dict[str, float]) -> List[float]:
        mean, std = self._scaler()
        return [(float(x_raw.get(k, 0.0)) - mean[i]) / std[i] for i, k in enumerate(FEATURE_ORDER)] + [1.0]

    # ---------- 后验 ----------
    def _init_ab(self) -> Tuple[List[List[float]], List[float]]:
        return [[self.lam if i == j else 0.0 for j in range(D + 1)] for i in range(D + 1)], [0.0] * (D + 1)

    def _decayed(self, row: Optional[Dict[str, Any]], now: float) -> Tuple[List[List[float]], List[float], int, float]:
        a, b = self._init_ab()
        n, ts = 0, now
        if row and row["a"] is not None:
            f = math.exp(-max(0.0, now - row["updated_at"]) / 86400.0 / self.tau_days) if row["updated_at"] else 1.0
            a = [[v * f for v in r] for r in row["a"]]
            b = [v * f for v in row["b"]]
            n, ts = row["n"], row["updated_at"]
        return a, b, n, ts

    def update(self, arm: str, x_raw: Dict[str, float], reward: float, cost_tokens: float,
               fail: bool, ts: Optional[float] = None) -> None:
        now = time.time()
        self._scaler_update([float(x_raw.get(k, 0.0)) for k in FEATURE_ORDER])
        x = self.x_from_raw(x_raw)
        for kind, target in (("reward", reward), ("cost", math.log1p(max(0.0, cost_tokens)))):
            a, b, n, _ = self._decayed(self._get(arm, kind), now)
            xx = outer(x)
            for i in range(D + 1):
                for j in range(D + 1):
                    a[i][j] += xx[i][j]
                b[i] += target * x[i]
            self._put(arm, kind, a, b, n + 1, now)
        # 失败：逻辑回归（IRLS），保留最近 500 条
        row = self._get(arm, "fail")
        data = list(row["extra"]["data"]) if row and row["extra"] else []
        data.append([x, 1.0 if fail else 0.0])
        data = data[-500:]
        w = self._irls([d[0] for d in data], [d[1] for d in data])
        self._put(arm, "fail", None, w, len(data), now, {"data": data})

    def _irls(self, X: List[List[float]], y: List[float]) -> List[float]:
        w = [0.0] * (D + 1)
        if not X:
            return w
        for _ in range(8):
            g = [0.0] * (D + 1)
            H = [[self.lam if i == j else 0.0 for j in range(D + 1)] for i in range(D + 1)]
            for xi, yi in zip(X, y):
                p = _sigmoid(dot(w, xi))
                wgt = max(1e-6, p * (1 - p))
                for i in range(D + 1):
                    g[i] += (yi - p) * xi[i]
                    for j in range(D + 1):
                        H[i][j] += wgt * xi[i] * xi[j]
            try:
                step = matvec(mat_inv(H), g)
            except ValueError:
                break
            w = [wi + si for wi, si in zip(w, step)]
        return w

    # ---------- 预测 ----------
    def posterior(self, arm: str) -> Tuple[List[float], List[List[float]], int]:
        row = self._get(arm, "reward")
        a, b, n, _ = self._decayed(row, time.time())
        sigma = mat_inv(a)
        mu = matvec(sigma, b)
        return mu, cholesky(sigma), n

    def predict_cost_tokens(self, arm: str, x: List[float]) -> float:
        row = self._get(arm, "cost")
        a, b, _, _ = self._decayed(row, time.time())
        return math.expm1(dot(matvec(mat_inv(a), b), x))

    def predict_fail(self, arm: str, x: List[float]) -> float:
        row = self._get(arm, "fail")
        if not row or row["b"] is None:
            return 0.0
        return _sigmoid(dot(row["b"], x))

    def rewarded_turns_count(self) -> int:
        total = 0
        for r, d in arms():
            row = self._get(arm_name(r, d), "reward")
            total += int(row["n"]) if row else 0
        return total

    def sample_rewards(self, x: List[float], n_samples: int = 200, lam_cost: float = 0.05
                       ) -> Dict[str, Any]:
        """Thompson：对每个臂采样 w~N(μ,Σ)，返回 {propensities, chosen}。"""
        posts = {}
        for r, d in arms():
            name = arm_name(r, d)
            mu, L, n = self.posterior(name)
            posts[name] = (mu, L, self.predict_cost_tokens(name, x))
        counts: Dict[str, int] = {k: 0 for k in posts}
        z = [self.rng.gauss(0.0, 1.0) for _ in range(n_samples * (D + 1))]
        for s in range(n_samples):
            best, bestv = None, -1e18
            for name, (mu, L, cost) in posts.items():
                zz = z[s * (D + 1):(s + 1) * (D + 1)]
                w = [mu[i] + sum(L[i][k] * zz[k] for k in range(i + 1)) for i in range(D + 1)]
                v = dot(w, x) - lam_cost * cost / 1000.0
                if v > bestv:
                    best, bestv = name, v
            counts[best] += 1
        props = {k: round(c / n_samples, 4) for k, c in counts.items()}
        chosen = max(props.items(), key=lambda kv: kv[1])[0]
        return {"propensities": props, "chosen": chosen}

    def reset(self) -> None:
        self.conn.execute("DELETE FROM predictor_state")
        self.conn.commit()

    def fit(self, samples: List[Dict[str, Any]]) -> int:
        """samples: [{arm, x_raw, reward, cost_tokens, fail, ts}] → 全量重拟合。"""
        self.reset()
        for s in samples:
            self.update(s["arm"], s["x_raw"], float(s["reward"]), float(s["cost_tokens"]),
                        bool(s["fail"]), ts=s.get("ts"))
        return len(samples)
