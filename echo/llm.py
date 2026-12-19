"""OpenAI 兼容客户端（urllib，零依赖）。非流式错误重试 3 次；密钥永不打印。
M0 新增：chat_stream() — 上游 SSE 字节级流式。raw=True 逐行透传（tool_calls 分片保真），
raw=False 产出文本增量；两种模式都以 {"kind":"result", ...} 结束并返回与 chat() 同构的结果。
流中重试会重复输出，故流式仅在收到第一个字节前重试。"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Generator, List, Optional


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 180.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or ""
        self.model = model
        self.timeout = timeout

    def _post(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        url = self.base_url + path
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        last_err: Optional[str] = None
        for attempt in range(3):
            req = urllib.request.Request(url, data=data, method="POST")
            req.add_header("Content-Type", "application/json")
            if self.api_key:
                req.add_header("Authorization", "Bearer " + self.api_key)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                txt = e.read().decode("utf-8", "replace")[:300]
                last_err = "HTTP %s: %s" % (e.code, txt)
                if 400 <= e.code < 500 and e.code != 429:
                    raise LLMError(last_err)
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                last_err = str(e)
            time.sleep(1.5 * (attempt + 1))
        raise LLMError("upstream failed after 3 attempts: %s" % last_err)

    def models(self) -> List[str]:
        req = urllib.request.Request(self.base_url + "/models")
        if self.api_key:
            req.add_header("Authorization", "Bearer " + self.api_key)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            d = json.loads(resp.read().decode("utf-8"))
        return [m.get("id", "") for m in d.get("data", [])]

    # ---------- 非流式 ----------
    def chat(self, messages: List[Dict[str, Any]], tools: Optional[List[Any]] = None,
             max_tokens: int = 1024, temperature: float = 0.3, model: Optional[str] = None,
             extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        body = self._chat_body(messages, tools, max_tokens, temperature, model, extra, stream=False)
        d = self._post("/chat/completions", body)
        try:
            choice = d["choices"][0]["message"]
        except Exception:
            raise LLMError("unexpected upstream response: %s" % json.dumps(d, ensure_ascii=False)[:300])
        usage = d.get("usage") or {}
        return {
            "content": choice.get("content") or "",
            "tool_calls": choice.get("tool_calls"),
            "finish_reason": d["choices"][0].get("finish_reason"),
            "usage": usage,
            "model": d.get("model", model or self.model),
        }

    # ---------- 流式（M0）----------
    def _chat_body(self, messages: List[Dict[str, Any]], tools: Optional[List[Any]], max_tokens: int,
                   temperature: float, model: Optional[str], extra: Optional[Dict[str, Any]],
                   stream: bool) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
        }
        if tools:
            body["tools"] = tools
        if extra:
            body.update(extra)
        return body

    def _open_stream(self, body: Dict[str, Any]):
        """打开上游 SSE。仅首个字节前重试一次；之后错误直接抛（流中重试会重复输出）。"""
        url = self.base_url + "/chat/completions"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        last_err: Optional[str] = None
        for attempt in range(2):
            req = urllib.request.Request(url, data=data, method="POST")
            req.add_header("Content-Type", "application/json")
            if self.api_key:
                req.add_header("Authorization", "Bearer " + self.api_key)
            try:
                return urllib.request.urlopen(req, timeout=self.timeout)
            except urllib.error.HTTPError as e:
                txt = e.read().decode("utf-8", "replace")[:300]
                if 400 <= e.code < 500 and e.code != 429:
                    raise LLMError("HTTP %s: %s" % (e.code, txt))
                last_err = "HTTP %s: %s" % (e.code, txt)
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                last_err = str(e)
        raise LLMError("upstream stream failed: %s" % last_err)

    @staticmethod
    def _merge_tool_fragments(frags: Dict[int, Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for i in sorted(frags):
            f = frags[i]
            out.append({"id": f.get("id") or ("call_%d" % i), "type": f.get("type") or "function",
                        "function": {"name": f.get("name", ""), "arguments": f.get("arguments", "")}})
        return out

    def chat_stream(self, messages: List[Dict[str, Any]], tools: Optional[List[Any]] = None,
                    max_tokens: int = 1024, temperature: float = 0.3, model: Optional[str] = None,
                    extra: Optional[Dict[str, Any]] = None, raw: bool = False) -> Generator[Dict[str, Any], None, None]:
        """流式调用上游。产出事件 dict，最后一个事件恒为 {"kind":"result","result":<同 chat()>}：
          raw=True  → {"kind":"raw","bytes":b"..."} 上游 SSE 原始行逐字节透传
          raw=False → {"kind":"delta","text":"..."} 文本增量
        usage：上游流内给了就用；没给如实为 0（不估算）。"""
        body = self._chat_body(messages, tools, max_tokens, temperature, model, extra, stream=True)
        resp = self._open_stream(body)
        pieces: List[str] = []
        frag_tc: Dict[int, Dict[str, Any]] = {}
        finish: Optional[str] = None
        usage: Dict[str, Any] = {}
        try:
            for line in resp:
                if raw:
                    yield {"kind": "raw", "bytes": line}
                s = line.decode("utf-8", "replace").strip()
                if not s.startswith("data:"):
                    continue
                payload = s[5:].strip()
                if payload == "[DONE]":
                    if not raw:  # raw 模式继续读到 EOF，透传 [DONE] 之后的尾随字节
                        break
                    continue
                try:
                    obj = json.loads(payload)
                except Exception:
                    continue
                choices = obj.get("choices") or []
                if choices:
                    d = choices[0].get("delta") or {}
                    c = d.get("content")
                    if c:
                        pieces.append(c)
                        if not raw:
                            yield {"kind": "delta", "text": c}
                    for frag in (d.get("tool_calls") or []):
                        i = int(frag.get("index") or 0)
                        slot = frag_tc.setdefault(i, {"id": None, "type": None, "name": "", "arguments": ""})
                        if frag.get("id"):
                            slot["id"] = frag["id"]
                        if frag.get("type"):
                            slot["type"] = frag["type"]
                        fn = frag.get("function") or {}
                        if fn.get("name"):
                            slot["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["arguments"] += fn["arguments"]
                    fr = choices[0].get("finish_reason")
                    if fr:
                        finish = fr
                if obj.get("usage"):
                    usage = obj["usage"]
        finally:
            resp.close()
        yield {"kind": "result", "result": {
            "content": "".join(pieces),
            "tool_calls": (self._merge_tool_fragments(frag_tc) or None),
            "finish_reason": finish,
            "usage": usage,
            "model": model or self.model,
        }}
