import json
import os
import unittest
import urllib.error
import urllib.request

from echo.gateway import Gateway
from util import Env


def _post(url, body, headers=None):
    req = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"), method="POST")
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:  # 4xx 也返回 body，便于断言
        return e.code, e.read().decode("utf-8")


def _get(url):
    with urllib.request.urlopen(url, timeout=30) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _get_raw(url):
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8")


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.env = Env()
        self.gw = Gateway(self.env.shell).start()
        self.base = "http://127.0.0.1:%d" % self.gw.port
        self.addCleanup(self._close)

    def _close(self):
        self.gw.stop()
        self.env.close()

    def test_health(self):
        code, d = _get(self.base + "/health")
        self.assertEqual(code, 200)
        self.assertTrue(d["ok"])

    def test_plain_question_has_mom_field(self):
        code, txt = _post(self.base + "/v1/chat/completions", {
            "model": "mock-model", "messages": [{"role": "user", "content": "解释一下什么是 dropout"}]},
            {"X-Session-Id": "gw1"})
        d = json.loads(txt)
        self.assertEqual(code, 200)
        self.assertEqual(d["object"], "chat.completion")
        self.assertEqual(d["choices"][0]["message"]["role"], "assistant")
        self.assertTrue(d["choices"][0]["message"]["content"])
        self.assertIn("echo", d)
        self.assertIn(d["echo"]["route"], ("RETRIEVE", "REASON", "HYBRID"))
        self.assertEqual(d["echo"]["mode"], "live")
        self.assertIn("usage", d)

    def test_tools_passthrough(self):
        tools = [{"type": "function", "function": {"name": "ls", "parameters": {}}}]
        _, txt = _post(self.base + "/v1/chat/completions", {
            "model": "mock-model", "messages": [{"role": "user", "content": "列出目录"}], "tools": tools})
        d = json.loads(txt)
        self.assertEqual(d["echo"]["route"], "PASSTHROUGH")
        self.assertEqual(d["echo"]["mode"], "passthrough")
        self.assertEqual(d["choices"][0]["finish_reason"], "tool_calls")
        tc = d["choices"][0]["message"]["tool_calls"]
        self.assertEqual(tc[0]["function"]["name"], "ls")
        # 流式：tool_calls 必须出现在 delta 里，否则前端不会执行工具
        req = urllib.request.Request(self.base + "/v1/chat/completions",
                                     data=json.dumps({"model": "mock-model", "stream": True,
                                                      "messages": [{"role": "user", "content": "列出目录"}],
                                                      "tools": tools}).encode(), method="POST")
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8")
        self.assertIn('"tool_calls"', body)
        self.assertIn('"finish_reason": "tool_calls"', body)
        # 工具结果回传 → 最终答案，kind=tool_followup
        _, txt2 = _post(self.base + "/v1/chat/completions", {
            "model": "mock-model", "tools": tools, "messages": [
                {"role": "user", "content": "列出目录"},
                {"role": "assistant", "content": "", "tool_calls": tc},
                {"role": "tool", "tool_call_id": tc[0]["id"], "content": "a.txt"}]})
        d2 = json.loads(txt2)
        self.assertEqual(d2["echo"]["kind"], "tool_followup")
        self.assertIn("工具结果已收到", d2["choices"][0]["message"]["content"])
        self.assertEqual(d2["choices"][0]["finish_reason"], "stop")

    def test_session_via_user_field_and_feedback(self):
        _, txt = _post(self.base + "/v1/chat/completions", {
            "model": "mock-model", "user": "alice", "messages": [{"role": "user", "content": "解释一下什么是 dropout"}]})
        tid = json.loads(txt)["echo"]["turn_id"]
        _, fb = _post(self.base + "/feedback", {"turn_id": tid, "label": "ok"})
        self.assertEqual(json.loads(fb)["label"], "explicit_ok")
        _, bad = _post(self.base + "/feedback", {"turn_id": tid, "label": "meh"})
        self.assertEqual(json.loads(bad)["error"].startswith("need"), True)
        _, txt2 = _post(self.base + "/v1/chat/completions", {
            "model": "mock-model", "user": "alice", "messages": [{"role": "user", "content": "解释一下什么是 dropout"}]})
        self.assertEqual(json.loads(txt2)["echo"]["turn_id"] != tid, True)

    def test_stream_returns_sse(self):
        req = urllib.request.Request(self.base + "/v1/chat/completions",
                                     data=json.dumps({"model": "mock-model", "stream": True,
                                                      "messages": [{"role": "user", "content": "解释一下什么是 dropout"}]}).encode(),
                                     method="POST")
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8")
        self.assertIn("data: [DONE]", body)
        self.assertIn("chat.completion.chunk", body)
        self.assertIn('"echo"', body)

    def test_stats_endpoint(self):
        _post(self.base + "/v1/chat/completions", {"model": "mock-model",
                                                   "messages": [{"role": "user", "content": "解释一下什么是 dropout"}]})
        code, d = _get(self.base + "/stats")
        self.assertEqual(code, 200)
        self.assertGreaterEqual(d["n_turns"], 1)

    def test_models_endpoint_for_discovery(self):
        code, d = _get(self.base + "/v1/models")
        self.assertEqual(code, 200)
        self.assertEqual(d["object"], "list")
        self.assertEqual(d["data"][0]["id"], "mock-model")


class GatewayAuthTests(unittest.TestCase):
    def setUp(self):
        self.env = Env()
        self.env.cfg.gateway_key = "echo-test-key"
        self.gw = Gateway(self.env.shell).start()
        self.base = "http://127.0.0.1:%d" % self.gw.port
        self.addCleanup(self._close)

    def _close(self):
        self.gw.stop()
        self.env.close()

    def test_health_open_but_v1_requires_key(self):
        code, d = _get(self.base + "/health")
        self.assertEqual(code, 200)
        self.assertEqual(d["auth"], "required")
        code, body = _get_raw(self.base + "/v1/models")
        self.assertEqual(code, 401)
        self.assertIn("echo_unauthorized", body)
        code, body = _post(self.base + "/v1/chat/completions", {"model": "mock-model", "messages": [
            {"role": "user", "content": "解释一下什么是 dropout"}]})
        self.assertEqual(code, 401)
        req = urllib.request.Request(self.base + "/v1/models")
        req.add_header("Authorization", "Bearer echo-test-key")
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.assertEqual(json.loads(resp.read().decode())["data"][0]["id"], "mock-model")

    def test_refuses_lan_bind_without_key(self):
        self.env.cfg.gateway_key = ""
        self.env.cfg.host = "0.0.0.0"
        with self.assertRaises(SystemExit):
            Gateway(self.env.shell)
        os.environ["ECHO_ALLOW_INSECURE"] = "1"
        try:
            gw = Gateway(self.env.shell)
            gw.server.server_close()  # 从未 serve_forever 的 server 不能调 shutdown()
        finally:
            os.environ.pop("ECHO_ALLOW_INSECURE", None)


if __name__ == "__main__":
    unittest.main()
