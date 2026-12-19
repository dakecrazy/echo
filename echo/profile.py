"""Echo soul profile：问卷=先验注入（设计契约 5）。

- 强制二选一校准对（revealed preference），不做 Likert 自评——陈述偏好与行为常不符。
- 每题必须映射到命名先验；不收自由文本人格描述。
- 声明只当先验，映射为 κ 伪计数：θ̂ = (n·x̄ + κ·θ_decl) / (n + κ)；κ=6 → n=30 时声明权重 1/6。
- 可跳过：跳过 = declared 为空 → u=0 冷启动，严格退化为 v0 规则（契约 6）。
- 单用户（契约 1）：文件系统即身份，profile.json 无 user_id；版本化可 diff。

M0 范围：init 生成并存储 profile、shrunk() 收缩公式；u 特征接入 x_raw 属 M1，风格渲染属 M4。
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

PROFILE_VERSION = 1
KAPPA_DEFAULT = 6  # 声明只管到 n≈30 的量级

# 校准对：A→mean 0.0，B→mean 1.0（revealed：看选什么，不是问"你喜欢多深"）
CALIBRATION_PAIRS = [
    {"id": "depth", "feature": "depth",
     "question": "Q1 「contextual bandit 和 A/B 测试有什么区别？」两种回答，你要哪种？",
     "a": "A. 三句话讲清区别，不展开",
     "b": "B. 定义 + 数学差异 + 何时用哪个，含参数级细节"},
    {"id": "verbosity", "feature": "verbosity",
     "question": "Q2 「CNN 过拟合怎么处理」两种回答，你要哪种？",
     "a": "A. 列表要点式：每行一条，能短则短",
     "b": "B. 成段解释式：讲清因果，篇幅为准确服务"},
    {"id": "technical", "feature": "technical",
     "question": "Q3 「注意力机制的复杂度」两种回答，你要哪种？",
     "a": "A. 每个术语都先解释再使用",
     "b": "B. 直接用术语和公式，不为科普降速"},
    {"id": "formality", "feature": "formality",
     "question": "Q4 语气偏好？",
     "a": "A. 直接，不寒暄不客套",
     "b": "B. 温和一些，有过渡和铺垫"},
]

LANG_QUESTION = {"id": "lang", "question": "Q5 偏好回答语言？[1]中文 [2]English [3]跟随提问语言",
                 "choices": ["zh", "en", "auto"]}

NUMERIC_LABELS = {
    "depth": ("compact", "deep"),
    "verbosity": ("compact", "expanded"),
    "technical": ("accessible", "dense"),
    "formality": ("direct", "warm"),
}


def _num_declared(feature: str, pick: str, source: str) -> Dict[str, Any]:
    lo, hi = NUMERIC_LABELS[feature]
    return {"value": lo if pick == "a" else hi, "mean": 0.0 if pick == "a" else 1.0,
            "kappa": KAPPA_DEFAULT, "source": source}


def build_declared(answers: Dict[str, str], lang: Optional[str] = None,
                   domains: Optional[List[str]] = None) -> Dict[str, Any]:
    """answers: {feature: "a"|"b"}。缺失的题 = 没有先验（缺 ≠ 0.5 中立）。"""
    declared: Dict[str, Any] = {}
    for pair in CALIBRATION_PAIRS:
        pick = answers.get(pair["feature"])
        if pick in ("a", "b"):
            declared[pair["feature"]] = _num_declared(pair["feature"], pick, "calibration:" + pair["id"])
    if lang:
        declared["lang"] = {"value": lang, "kappa": KAPPA_DEFAULT, "source": "category:lang"}
    if domains:
        declared["domains"] = list(domains)
    return declared


def new_profile(declared: Dict[str, Any]) -> Dict[str, Any]:
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    answered = len([k for k in ("depth", "verbosity", "technical", "formality") if k in declared])
    conf = 0.0 if not declared else round(min(0.6, 0.15 + 0.15 * answered + (0.1 if "domains" in declared else 0.0)), 2)
    return {
        "version": PROFILE_VERSION,
        "created_at": now,
        "updated_at": now,
        "declared": declared,
        "observed": {  # 事件统计后验：由 feedback/fit 流程更新（M1 接入）
            "depth_pref": {"mean": None, "n": 0},
            "verbosity": {"mean": None, "n": 0},
            "confirm_rate": {"mean": None, "n": 0},
        },
        "confidence": conf,
    }


def profile_path(data_dir: str) -> str:
    return os.path.join(data_dir, "profile.json")


def load_profile(data_dir: str) -> Optional[Dict[str, Any]]:
    p = profile_path(data_dir)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save_profile(data_dir: str, profile: Dict[str, Any]) -> str:
    os.makedirs(data_dir, exist_ok=True)
    p = profile_path(data_dir)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return p


def prior_mean(profile: Optional[Dict[str, Any]], feature: str) -> Optional[float]:
    if not profile:
        return None
    d = (profile.get("declared") or {}).get(feature) or {}
    m = d.get("mean")
    return None if m is None else float(m)


def shrunk(profile: Optional[Dict[str, Any]], feature: str, obs_mean: Optional[float], n: int) -> Optional[float]:
    """θ̂ = (n·x̄ + κ·θ_decl) / (n + κ)。无声明 → 后验本身；无后验 → 声明；都无 → None。"""
    decl = prior_mean(profile, feature)
    if obs_mean is None:
        return decl
    if decl is None:
        return float(obs_mean)
    kappa = float(((profile or {}).get("declared") or {}).get(feature, {}).get("kappa", KAPPA_DEFAULT))
    return (n * float(obs_mean) + kappa * decl) / (n + kappa)


def interactive() -> Dict[str, Any]:
    """stdin 问卷。空输入=跳过该题；全部回车 = 冷启动 u=0。"""
    print("Echo 用户初始化（单用户模式：文件系统即身份）。一路回车 = 冷启动 u=0。")
    answers: Dict[str, str] = {}
    for pair in CALIBRATION_PAIRS:
        print("\n%s\n  %s\n  %s" % (pair["question"], pair["a"], pair["b"]))
        raw = input("选 A/B（回车跳过）> ").strip().lower()
        if raw in ("a", "b"):
            answers[pair["feature"]] = raw
    lang = None
    print("\n" + LANG_QUESTION["question"])
    raw = input("选 1/2/3（回车跳过）> ").strip()
    if raw in ("1", "2", "3"):
        lang = LANG_QUESTION["choices"][int(raw) - 1]
    domains = None
    raw = input("\n主要领域（逗号分隔，如 ml,trading；回车跳过）> ").strip()
    if raw:
        domains = [x.strip() for x in raw.split(",") if x.strip()]
    return new_profile(build_declared(answers, lang=lang, domains=domains))
