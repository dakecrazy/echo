"""入库脱敏：只记录脱敏类型和次数，永不记录值。"""
from __future__ import annotations

import re
from typing import Dict, Tuple

_KV = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|token|secret|password|passwd)\b\s*[=:]\s*['\"]?[^\s'\",;]{6,}")
_SIMPLE = [
    ("openai_key", re.compile(r"sk-[A-Za-z0-9_\-]{10,}")),
    ("bearer", re.compile(r"Bearer\s+[A-Za-z0-9._\-]{10,}")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("hex_key", re.compile(r"\b[0-9a-fA-F]{32,}\b")),
]


def redact(text: str) -> Tuple[str, Dict[str, int]]:
    """返回 (脱敏后文本, {类型: 次数})。"""
    if not text:
        return "", {}
    counts: Dict[str, int] = {}

    def _kv(m):
        counts["kv_secret"] = counts.get("kv_secret", 0) + 1
        return m.group(1) + "=[REDACTED:kv_secret]"

    out = _KV.sub(_kv, text)
    for name, rx in _SIMPLE:
        def repl(m, _n=name):
            counts[_n] = counts.get(_n, 0) + 1
            return "[REDACTED:%s]" % _n
        out = rx.sub(repl, out)
    return out, counts
