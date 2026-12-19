"""OpenAI 兼容网关。接入 = 把 base_url 指到这里；响应多一个 `echo` 字段。
stream=true（M0 起为字节级）：
  PASSTHROUGH/BASELINE → 上游 SSE 原始字节逐行透传（保真，tool_calls 分片不破坏；echo 元数据只进事件日志）；
  REASON/HYBRID        → 最后一轮流式文本增量，网关包成 chunk；终块带 usage + echo 元数据；
  RETRIEVE / 无回调    → 合成完整最小 SSE。事件日志在流结束后写，不阻塞流。"""
from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

from .loop import Shell
from .schema import sha1_hex
from .turns import audit as audit_turns
from .turns import stats as stats_turns
from .turns import write_turns


def session_of(headers, body: Dict[str, Any]) -> str:
    sid = headers.get("X-Session-Id")
    if sid:
        return sid.strip()
    if body.get("user"):
        return str(body["user"])
    msgs = body.get("messages") or []
    seed = json.dumps(msgs[:2], ensure_ascii=False, sort_keys=True)
    return "s-" + sha1_hex(seed)[:12]


def _completion_chunks(rid: str, created: int, model: str, msg: Dict[str, Any], finish: str,
                       usage_out: Dict[str, int], echo_meta: Dict[str, Any]) -> List[Dict[str, Any]]:
    """非流式最小 SSE 的合成块（RETRIEVE 直答 / 空终稿时流式也走这套）。"""
    chunks = [
        {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
         "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
        {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
         "choices": [{"index": 0, "delta": {"content": msg.get("content") or ""}, "finish_reason": None}]},
    ]
    if msg.get("tool_calls"):  # 流式下 tool_calls 必须进 delta，否则前端永远不会执行工具
        chunks.append({"id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
                       "choices": [{"index": 0, "delta": {"tool_calls": [
                           {"index": i, "id": tc.get("id"), "type": tc.get("type", "function"),
                            "function": tc.get("function", {})} for i, tc in enumerate(msg["tool_calls"])]},
                           "finish_reason": None}]})
    chunks.append({"id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
                   "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                   "usage": usage_out, "echo": echo_meta})
    return chunks


class _Handler(BaseHTTPRequestHandler):
    shell: Shell = None  # type: ignore[assignment]

    def log_message(self, fmt, *args):  # 静默访问日志
        pass

    def _json(self, code: int, obj: Any) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _sse(self, chunks) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        for c in chunks:
            self.wfile.write(("data: %s\n\n" % json.dumps(c, ensure_ascii=False)).encode("utf-8"))
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _authed(self) -> bool:
        key = self.shell.cfg.gateway_key
        if not key:
            return True
        auth = self.headers.get("Authorization") or ""
        return auth.strip() == "Bearer " + key

    def do_GET(self) -> None:
        cfg = self.shell.cfg
        if self.path.rstrip("/").endswith("/health"):
            self._json(200, {"ok": True, "model": cfg.model, "upstream": cfg.upstream_base_url,
                             "auth": "required" if cfg.gateway_key else "open"})
        elif not self._authed():
            self._json(401, {"error": {"message": "missing or bad Authorization: Bearer <ECHO_API_KEY>",
                                       "type": "echo_unauthorized"}})
        elif self.path.rstrip("/").endswith("/models"):
            # 发现用：上游 /v1/models 原样转发；失败则只报当前模型
            try:
                ids = self.shell.llm.models()
            except Exception:
                ids = [cfg.model] if cfg.model else []
            self._json(200, {"object": "list", "data": [{"id": i, "object": "model", "owned_by": "echo"} for i in ids]})
        elif self.path.rstrip("/").endswith("/stats"):
            write_turns(cfg.events_path, cfg.turns_path, cfg.lambda_cost)
            from .turns import load_turns
            self._json(200, stats_turns(load_turns(cfg.turns_path), oracle=True))
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if not self._authed():
            self._json(401, {"error": {"message": "missing or bad Authorization: Bearer <ECHO_API_KEY>",
                                       "type": "echo_unauthorized"}})
            return
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except Exception:
            self._json(400, {"error": "invalid json"})
            return
        if self.path.rstrip("/").endswith("/feedback"):
            tid, label = body.get("turn_id"), str(body.get("label", "")).lower()
            if not tid or label not in ("ok", "bad", "confirm"):
                self._json(400, {"error": "need turn_id and label∈{ok,bad,confirm}"})
                return
            try:
                self._json(200, self.shell.feedback(tid, label))
            except Exception as e:
                self._json(500, {"error": str(e)})
            return
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._json(404, {"error": "not found"})
            return
        messages = body.get("messages") or []
        has_tools = bool(body.get("tools"))
        session = session_of(self.headers, body)
        t0 = time.time()
        if body.get("stream"):
            self._stream_chat(body, messages, has_tools, session, t0)
            return
        try:
            res = self.shell.handle(messages, has_tools, session, raw_body=body)
        except Exception as e:  # 上游错误等：原样报 502，不让前端拿到假答案
            self._json(502, {"error": {"message": str(e), "type": "echo_upstream_error"}})
            return
        usage_out = self._usage_out(res)
        rid = "chatcmpl-echo-" + res["echo"]["turn_id"]
        msg = {"role": "assistant", "content": res.get("content") or ""}
        finish = "stop"
        if res.get("tool_calls"):
            msg["tool_calls"] = res["tool_calls"]
            finish = "tool_calls"
        self._json(200, {"id": rid, "object": "chat.completion", "created": int(t0), "model": self.shell.cfg.model,
                         "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                         "usage": usage_out, "echo": res["echo"]})

    # ---------- 流式（M0：字节级）----------
    def _stream_chat(self, body: Dict[str, Any], messages, has_tools: bool, session: str, t0: float) -> None:
        cfg = self.shell.cfg
        state = {"headers": False, "raw": False, "delta": False, "closed": False}

        def ensure_headers() -> None:
            if not state["headers"]:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                state["headers"] = True

        def safe_write(b: bytes) -> None:
            if state["closed"]:
                return
            try:
                self.wfile.write(b)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                state["closed"] = True  # 客户端断开：不再写，但让 Shell 跑完并记全事件

        def chunk_bytes(obj) -> bytes:
            return ("data: %s\n\n" % json.dumps(obj, ensure_ascii=False)).encode("utf-8")

        def on_raw(b: bytes) -> None:
            state["raw"] = True
            ensure_headers()
            safe_write(b)

        def on_delta(text: str) -> None:
            if not text:
                return
            ensure_headers()
            if not state["delta"]:
                state["delta"] = True
                safe_write(chunk_bytes({"id": "", "object": "chat.completion.chunk", "created": int(t0),
                                        "model": cfg.model,
                                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}))
            safe_write(chunk_bytes({"id": "", "object": "chat.completion.chunk", "created": int(t0),
                                    "model": cfg.model,
                                    "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}))

        try:
            res = self.shell.handle(messages, has_tools, session, raw_body=body, on_raw=on_raw, on_delta=on_delta)
        except Exception as e:
            if not state["headers"]:
                self._json(502, {"error": {"message": str(e), "type": "echo_upstream_error"}})
            else:
                safe_write(chunk_bytes({"error": {"message": str(e), "type": "echo_upstream_error"}}))
                safe_write(b"data: [DONE]\n\n")
            return
        if state["raw"]:
            # 上游原始字节已透传（含其自带 [DONE]）；echo 元数据只进事件日志，不注改上游流
            return
        usage_out = self._usage_out(res)
        rid = "chatcmpl-echo-" + res["echo"]["turn_id"]
        msg = {"role": "assistant", "content": res.get("content") or ""}
        finish = "stop"
        if res.get("tool_calls"):
            msg["tool_calls"] = res["tool_calls"]
            finish = "tool_calls"
        if state["delta"]:
            safe_write(chunk_bytes({"id": rid, "object": "chat.completion.chunk", "created": int(t0),
                                    "model": cfg.model,
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                                    "usage": usage_out, "echo": res["echo"]}))
        else:
            # 无任何流回调（RETRIEVE 直答 / 空 final draft）→ 合成完整最小 SSE
            ensure_headers()
            for c in _completion_chunks(rid, int(t0), cfg.model, msg, finish, usage_out, res["echo"]):
                safe_write(chunk_bytes(c))
        safe_write(b"data: [DONE]\n\n")

    @staticmethod
    def _usage_out(res: Dict[str, Any]) -> Dict[str, int]:
        usage = res.get("usage") or {}
        return {"prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "total_tokens": int(usage.get("total_tokens") or
                                    ((usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0)))}


class Gateway:
    def __init__(self, shell: Shell):
        self.shell = shell
        host = shell.cfg.host or "127.0.0.1"
        loopback = host in ("127.0.0.1", "localhost", "::1")
        if not loopback and not shell.cfg.gateway_key and os.environ.get("ECHO_ALLOW_INSECURE") != "1":
            raise SystemExit("refusing to bind %s without ECHO_API_KEY (set it, or ECHO_ALLOW_INSECURE=1 on a trusted LAN)" % host)
        handler = type("BoundHandler", (_Handler,), {"shell": shell})
        self.server = ThreadingHTTPServer((host, shell.cfg.port), handler)
        self._t: Optional[threading.Thread] = None

    @property
    def port(self) -> int:
        return self.server.server_address[1]

    @property
    def base_url(self) -> str:
        h = self.server.server_address[0]
        if h == "0.0.0.0" or h == "::":
            h = "127.0.0.1"
        return "http://%s:%d/v1" % (h, self.port)

    def start(self) -> "Gateway":
        self._t = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._t.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
