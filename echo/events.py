"""事件流：只追加 JSONL + 哈希链。事件是唯一真源，turn 是投影。"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .schema import SCHEMA_VERSION, canonical, new_event_type_check, sha256_hex


class EventLog:
    def __init__(self, path: str, schema_version: str = SCHEMA_VERSION):
        self.path = path
        self.schema_version = schema_version
        self._lock = threading.Lock()
        self._seq = 0
        self._prev = "GENESIS"
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                self._seq = int(ev.get("seq", self._seq))
                self._prev = str(ev.get("hash", self._prev))

    def append(self, type_: str, turn_id: str, payload: Dict[str, Any],
               schema_version: Optional[str] = None) -> Dict[str, Any]:
        new_event_type_check(type_)
        schema_version = schema_version or self.schema_version
        with self._lock:
            self._seq += 1
            ts = time.time()
            body = canonical({
                "seq": self._seq, "ts": ts, "turn_id": turn_id,
                "type": type_, "payload": payload, "prev_hash": self._prev,
                "schema_version": schema_version,
            })
            h = sha256_hex(body)
            ev = {"seq": self._seq, "ts": ts, "turn_id": turn_id, "type": type_,
                  "payload": payload, "prev_hash": self._prev, "hash": h,
                  "schema_version": schema_version}
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(canonical(ev) + "\n")
                f.flush()
                os.fsync(f.fileno())
            self._prev = h
            return ev

    def iter(self) -> Iterator[Dict[str, Any]]:
        if not os.path.exists(self.path):
            return
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except Exception:
                    continue

    def read_all(self) -> List[Dict[str, Any]]:
        return list(self.iter())

    def verify(self) -> Tuple[bool, Optional[int], int]:
        """返回 (ok, 首个坏事件 seq, 校验数)。"""
        prev = "GENESIS"
        n = 0
        for ev in self.iter():
            n += 1
            body = canonical({
                "seq": ev.get("seq"), "ts": ev.get("ts"), "turn_id": ev.get("turn_id"),
                "type": ev.get("type"), "payload": ev.get("payload"),
                "prev_hash": ev.get("prev_hash"), "schema_version": ev.get("schema_version"),
            })
            if ev.get("prev_hash") != prev or sha256_hex(body) != ev.get("hash"):
                return False, int(ev.get("seq", -1)), n
            prev = ev["hash"]
        return True, None, n
