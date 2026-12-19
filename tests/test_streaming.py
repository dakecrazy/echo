import json
import unittest
import urllib.request

from echo.gateway import Gateway
from util import Env


def _post_stream(url, body):
    req = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"), method="POST")
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=30) as resp:
        ctype = resp.headers.get("Content-Type", "")
        raw = resp.read()
    return ctype, raw.decode("utf-8")


class StreamingTests(unittest.TestCase):
    """M0 契约：SSE 上游字节级透传。三条路：raw 透传 / delta 合成 / 无回调完整合成。"""

    def setUp(self):
        self.env = Env()
        self.gw = Gateway(self.env.shell).start()
        self.base = "http://127.0.0.1:%d/v1/chat/completions" % self.gw.port
        self.addCleanup(self._close)

    def _close(self):
        self.gw.stop()
        self.env.close()

    def _assert_events_complete(self):
        types = [ev["type"] for ev in self.env.shell.log.read_all()]
        self.assertIn("request_received", types)
        self.assertIn("answer_emitted", types)
        self.assertIn("cost_recorded", types)

    def test_passthrough_stream_is_raw_relay(self):
        tools = [{"type": "function", "function": {"name": "ls", "parameters": {}}}]
        ctype, body = _post_stream(self.base, {"model": "mock-model", "stream": True,
                                               "messages": [{"role": "user", "content": "列出目录"}], "tools": tools})
        self.assertIn("text/event-stream", ctype)
        self.assertTrue(body.endswith("data: [DONE]\n\n"))
        # 字节级透传：mock 的原始 chunk 原样出现（未被重排/重包）
        self.assertIn('"chatcmpl-mock"', body)
        self.assertIn('"tool_calls"', body)
        self.assertIn('"finish_reason": "tool_calls"', body)
        self._assert_events_complete()  # 事件旁路：流结束后事件链完整

    def test_routed_stream_emits_deltas_then_final(self):
        ctype, body = _post_stream(self.base, {"model": "mock-model", "stream": True,
                                               "messages": [{"role": "user", "content": "下个月 BTC 会涨吗？为什么？"}]})
        self.assertIn("text/event-stream", ctype)
        self.assertIn("data: [DONE]", body)
        lines = [l for l in body.split("\n") if l.startswith("data: ") and l != "data: [DONE]"]
        objs = [json.loads(l[6:]) for l in lines]
        self.assertEqual(objs[0]["choices"][0]["delta"].get("role"), "assistant")  # role 块最先
        self.assertTrue(any(o["choices"][0]["delta"].get("content") for o in objs))  # 有内容增量
        final = objs[-1]
        self.assertEqual(final["choices"][0]["finish_reason"], "stop")
        self.assertIn("echo", final)  # 终块带 echo 元数据
        self.assertIn(final["echo"]["route"], ("REASON", "HYBRID"))
        self._assert_events_complete()

    def test_retrieve_stream_synthesizes_full_sse(self):
        self.env.shell.kb.add_record("我的 maker 费率是多少", summary="maker 3 bps", grade="fact", confidence=1.0)
        ctype, body = _post_stream(self.base, {"model": "mock-model", "stream": True,
                                               "messages": [{"role": "user", "content": "我的 maker 费率是多少？"}]})
        self.assertIn("data: [DONE]", body)
        self.assertIn("maker 3 bps", body)  # 0 token 直答内容完整进入流
        self.assertIn('"exit1_direct"', body)
        self.assertIn('"echo"', body)
        self._assert_events_complete()


if __name__ == "__main__":
    unittest.main()
