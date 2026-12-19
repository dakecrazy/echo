"""Echo 配置：环境变量 ECHO_* > data_dir/config.json > 默认值。"""
from __future__ import annotations

import dataclasses
import json
import os
from typing import Optional


@dataclasses.dataclass
class Config:
    data_dir: str
    upstream_base_url: str
    model: str
    lambda_cost: float = 0.05        # 每千 token 的奖励惩罚
    baseline_eps: float = 0.03       # 对照组臂概率 ε₀
    seed: Optional[int] = None       # None = 随机；demo/测试固定
    live_thompson: bool = False      # Thompson 仅影子，除非显式开启
    thompson_eps: float = 0.10
    critic: bool = False             # 可选的 LLM 批判（judge_*，权重 ≤0.3）
    s_hi: float = 0.70               # 充分度：高于它且非新颖 → 候选 RETRIEVE
    s_lo: float = 0.40               # 低于它或新颖 → REASON
    tau_decay_days: float = 60.0     # 预测器样本时间衰减
    cold_start_min: int = 50         # 有奖励的轮次少于此数 → 冷启动（默认 HYBRID）
    near_dup_tau: float = 0.95       # 近似重复阈值（问题向量余弦）
    port: int = 8765
    host: str = "127.0.0.1"          # 给别的机器（OpenClaw/WSL）用要设 0.0.0.0，并同时设 gateway_key
    gateway_key: str = ""            # 网关自身的 Bearer（ECHO_API_KEY）；为空 = 不鉴权（只应在本机回环时）
    max_depth: int = 4
    schema_version: str = "0.1.0"
    policy_version: str = "rules-v0+shadow-thompson"
    prompt_version: str = "p1"

    @property
    def events_path(self) -> str:
        return os.path.join(self.data_dir, "events.jsonl")

    @property
    def turns_path(self) -> str:
        return os.path.join(self.data_dir, "turns.jsonl")

    @property
    def db_path(self) -> str:
        return os.path.join(self.data_dir, "echo.db")

    def api_key(self) -> str:
        k = os.environ.get("ECHO_UPSTREAM_KEY")
        if k:
            return k
        # 云端上游 key 的标准落点：<data_dir>/.env（ECHO_UPSTREAM_KEY=...）；优先级低于环境变量
        env_file = os.path.join(self.data_dir, ".env")
        if os.path.exists(env_file):
            try:
                with open(env_file, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line.startswith("ECHO_UPSTREAM_KEY="):
                            v = line.split("=", 1)[1].strip().strip('"').strip("'")
                            if v:
                                return v
            except Exception:
                pass
        p = os.path.expanduser("~/.omlx/settings.json")
        try:
            with open(p, encoding="utf-8") as f:
                return str(json.load(f)["auth"]["api_key"])
        except Exception:
            return ""


def _to_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def load(overrides: Optional[dict] = None) -> Config:
    dd = os.environ.get("ECHO_DATA_DIR", os.path.expanduser("~/.echo"))
    os.makedirs(dd, exist_ok=True)
    file_cfg = {}
    cfg_path = os.path.join(dd, "config.json")
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, encoding="utf-8") as f:
                file_cfg = json.load(f) or {}
        except Exception:
            file_cfg = {}

    def pick(field: str, env: str, default):
        if env and env in os.environ and os.environ[env] != "":
            raw = os.environ[env]
            if isinstance(default, bool):
                return _to_bool(raw)
            if isinstance(default, int) and not isinstance(default, bool):
                return int(raw)
            if isinstance(default, float):
                return float(raw)
            return raw
        if field in file_cfg:
            v = file_cfg[field]
            if isinstance(default, bool):
                return _to_bool(v)
            return type(default)(v) if default is not None else v
        return default

    base = pick("upstream_base_url", "ECHO_UPSTREAM_BASE_URL", "http://127.0.0.1:8000/v1")
    model = pick("model", "ECHO_MODEL", "")
    seed_env = os.environ.get("ECHO_SEED")
    seed = int(seed_env) if seed_env not in (None, "") else file_cfg.get("seed")
    if seed is not None and not isinstance(seed, int):
        seed = int(seed)
    cfg = Config(
        data_dir=dd,
        upstream_base_url=base.rstrip("/"),
        model=model,
        lambda_cost=float(pick("lambda_cost", "ECHO_LAMBDA", 0.05)),
        baseline_eps=float(pick("baseline_eps", "ECHO_BASELINE_EPS", 0.03)),
        seed=seed,
        live_thompson=bool(pick("live_thompson", "ECHO_LIVE_THOMPSON", False)),
        thompson_eps=float(pick("thompson_eps", "ECHO_THOMPSON_EPS", 0.10)),
        critic=bool(pick("critic", "ECHO_CRITIC", False)),
        s_hi=float(pick("s_hi", "ECHO_S_HI", 0.70)),
        s_lo=float(pick("s_lo", "ECHO_S_LO", 0.40)),
        tau_decay_days=float(pick("tau_decay_days", "ECHO_TAU_DAYS", 60.0)),
        cold_start_min=int(pick("cold_start_min", "ECHO_COLD_START", 50)),
        near_dup_tau=float(pick("near_dup_tau", "ECHO_NEAR_DUP", 0.95)),
        port=int(pick("port", "ECHO_PORT", 8765)),
        host=str(pick("host", "ECHO_HOST", "127.0.0.1")),
        gateway_key=str(pick("gateway_key", "ECHO_API_KEY", "")),
        max_depth=int(pick("max_depth", "ECHO_MAX_DEPTH", 4)),
    )
    if overrides:
        for k, v in overrides.items():
            if hasattr(cfg, k) and v is not None:
                setattr(cfg, k, v)
    return cfg
