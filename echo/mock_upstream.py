"""测试/演示用的 mock 上游：OpenAI 兼容、确定性回答、带 usage。
M0 起支持 stream=true：按 SSE 吐 role/content/finish/[DONE]，tool_calls 走 delta 分片。"""
from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

_CITE = re.compile(r"\[(K\d{6})\]")
_KP = re.compile(r"^\s*\d+\.\s+(.+)$", re.M)


def _last_user(messages: List[Dict[str, Any]]) -> str:
    for m in reversed(messages or []):
        if m.get("role") == "user":
            c = m.get("content")
            return c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
    return ""


def _has_tool_result_after_user(messages: List[Dict[str, Any]]) -> bool:
    for m in reversed(messages or []):
        if m.get("role") == "user":
            return False
        if m.get("role") == "tool":
            return True
    return False


def mock_answer(messages: List[Dict[str, Any]], has_tools: bool) -> str:
    q = _last_user(messages)
    if has_tools and _has_tool_result_after_user(messages):
        results = [str(m.get("content"))[:60] for m in messages if m.get("role") == "tool"]
        return "[mock] 工具结果已收到：%s。基于结果给出最终答案。" % " | ".join(results)
    if has_tools:
        return ""  # 真实模型此时返回 tool_calls（见 handler），content 为空
    kps = _KP.findall(q)
    cites = _CITE.findall(q)
    if "上一稿" in q:  # 修订轮：返回稳定稿，让收敛判定可观测
        body = q.split("上一稿：", 1)[1].split("审查结果：", 1)[0].strip()
        return body
    lines = ["[mock] 关于“%s”的回答：" % q.split("\n", 1)[0][:60]]
    for i, k in enumerate(kps[:6]):
        lines.append("%d. %s：%s 的核心结论是……%s" % (i + 1, k, k, ("[%s]" % cites[i % len(cites)]) if cites else ""))
    if not kps:
        lines.append("要点：这是一个需要解释的问题，答案围绕“%s”展开，给出定义、机制与适用边界。" % q[:40])
    return "\n".join(lines)


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # 静默
        pass

    def do_GET(self):
        if self.path.endswith("/models"):
            body = json.dumps({"object": "list", "data": [{"id": "mock-model", "object": "model"}]}).encode()
            self._send(200, body, "application/json")
        else:
            self._send(404, b"{}", "application/json")

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        if not self.path.endswith("/chat/completions"):
            self._send(404, b"{}", "application/json")
            return
        try:
            req = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send(400, b'{"error":"bad json"}', "application/json")
            return
        messages = req.get("messages") or []
        tools = req.get("tools") or []
        content = mock_answer(messages, bool(tools))
        tool_calls = None
        finish = "stop"
        if tools and not _has_tool_result_after_user(messages) and tools:
            fn = (tools[0].get("function") or {})
            tool_calls = [{"id": "call_mock_1", "type": "function",
                           "function": {"name": fn.get("name", "tool"), "arguments": "{}"}}]
            finish = "tool_calls"
        pt = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages) // 3
        ct = len(content) // 2
        usage = {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
        if req.get("stream"):
            self._send_sse(req, content, tool_calls, finish, usage)
            return
        resp = {"id": "chatcmpl-mock", "object": "chat.completion", "created": 0, "model": req.get("model", "mock-model"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content, **({"tool_calls": tool_calls} if tool_calls else {})},
                             "finish_reason": finish}],
                "usage": usage}
        self._send(200, json.dumps(resp, ensure_ascii=False).encode("utf-8"), "application/json")

    def _send_sse(self, req, content: str, tool_calls, finish: str, usage: Dict[str, int]) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def emit(obj: Dict[str, Any]) -> None:
            self.wfile.write(("data: %s\n\n" % json.dumps(obj, ensure_ascii=False)).encode("utf-8"))
            self.wfile.flush()

        base = {"id": "chatcmpl-mock", "object": "chat.completion.chunk", "created": 0,
                "model": req.get("model", "mock-model")}
        emit({**base, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})
        if tool_calls:
            emit({**base, "choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": 0, "id": tool_calls[0]["id"], "type": "function",
                 "function": tool_calls[0]["function"]}]}, "finish_reason": None}]})
        else:
            step = max(1, len(content) // 3)
            for i in range(0, len(content), step):
                emit({**base, "choices": [{"index": 0, "delta": {"content": content[i:i + step]}, "finish_reason": None}]})
        emit({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class MockUpstream:
    def __init__(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self.server.server_address[1]
        self.base_url = "http://127.0.0.1:%d/v1" % self.port
        self._t: Optional[threading.Thread] = None

    def start(self) -> "MockUpstream":
        self._t = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._t.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
