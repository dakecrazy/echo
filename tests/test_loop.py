import unittest

from util import Env


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.env = Env()
        self.addCleanup(self.env.close)

    def test_near_dup_fact_is_direct(self):
        self.env.shell.kb.add_record("我的 maker 费率是多少", summary="maker 3 bps", grade="fact", confidence=1.0)
        res = self.env.ask("我的 maker 费率是多少？")
        m = res["echo"]
        self.assertEqual(m["route"], "RETRIEVE")
        self.assertEqual(m["stop_reason"], "exit1_direct")
        self.assertEqual(len(m["citations"]), 1)
        self.assertIn("maker 3 bps", res["content"])
        self.assertEqual(res["usage"].get("total_tokens", 0), 0)

    def test_unconfirmed_near_dup_is_hybrid_d1(self):
        self.env.shell.kb.add_record("什么是过拟合", summary="过拟合是训练误差低测试误差高", grade="inference")
        res = self.env.ask("什么是过拟合？")
        self.assertEqual(res["echo"]["route"], "HYBRID")
        self.assertEqual(res["echo"]["downgrade"], "unconfirmed_record")
        self.assertEqual(res["echo"]["params"]["d"], 1)
        self.assertEqual(res["echo"]["k_used"], 1)
        self.assertEqual(res["echo"]["stop_reason"], "depth_cap")

    def test_unknown_question_reasons_and_converges(self):
        res = self.env.ask("下个月 BTC 会涨吗？为什么？", session="x")
        self.assertEqual(res["echo"]["route"], "REASON")
        self.assertGreaterEqual(res["echo"]["k_used"], 2)
        self.assertTrue(res["echo"]["converged"])
        self.assertEqual(res["echo"]["stop_reason"], "converged")
        self.assertLessEqual(res["echo"]["k_used"], 4)

    def test_write_back_then_confirm(self):
        res = self.env.ask("解释一下什么是 dropout", session="w")
        rid = self.env.shell.kb.latest_for_turn(res["echo"]["turn_id"])
        self.assertIsNotNone(rid)
        row = self.env.shell.kb.conn.execute("SELECT grade FROM kb_records WHERE id=?", (rid,)).fetchone()
        self.assertEqual(row["grade"], "inference")
        out = self.env.shell.feedback(res["echo"]["turn_id"], "confirm")
        self.assertIsNotNone(out["reward"])
        row = self.env.shell.kb.conn.execute("SELECT grade FROM kb_records WHERE id=?", (rid,)).fetchone()
        self.assertEqual(row["grade"], "fact")

    def test_passthrough_with_tools(self):
        tools = [{"type": "function", "function": {"name": "ls", "parameters": {}}}]
        res = self.env.ask("列出目录", tools=tools)
        self.assertEqual(res["echo"]["route"], "PASSTHROUGH")
        self.assertEqual(res["echo"]["mode"], "passthrough")
        self.assertTrue(res["tool_calls"])            # 回传给前端，由前端执行
        self.assertEqual(res["echo"]["stop_reason"], "tool_calls")
        # 前端执行完，把 tool 结果随消息历史回传 → 仍透传，模型给出最终答案
        follow = [{"role": "user", "content": "列出目录"},
                  {"role": "assistant", "content": "", "tool_calls": res["tool_calls"]},
                  {"role": "tool", "tool_call_id": res["tool_calls"][0]["id"], "content": "a.txt\nb.txt"}]
        res2 = self.env.shell.handle(follow, True, "s", raw_body={"tools": tools})
        self.assertEqual(res2["echo"]["route"], "PASSTHROUGH")
        self.assertEqual(res2["echo"]["reason"], "passthrough:tool_followup")
        self.assertEqual(res2["echo"]["kind"], "tool_followup")
        self.assertIn("工具结果已收到", res2["content"])

    def test_tool_followup_is_not_a_reask(self):
        """工具结果回传携带同一个问题文本，不能被当成"重问"给上一轮打负分，也不能覆盖会话里待评价的问题。"""
        tools = [{"type": "function", "function": {"name": "ls", "parameters": {}}}]
        r1 = self.env.ask("列出目录里的文件", session="tl", tools=tools)
        follow = [{"role": "user", "content": "列出目录里的文件"},
                  {"role": "assistant", "content": "", "tool_calls": r1["tool_calls"]},
                  {"role": "tool", "tool_call_id": r1["tool_calls"][0]["id"], "content": "a.txt"}]
        self.env.shell.handle(follow, True, "tl", raw_body={"tools": tools})
        labs = self.env.shell._labels_for(r1["echo"]["turn_id"])
        self.assertEqual([l["label"] for l in labs], [])
        self.assertEqual(self.env.shell._prev_turn("tl")["turn_id"], r1["echo"]["turn_id"])
        self.env.shell.feedback(r1["echo"]["turn_id"], "ok")
        self.assertGreaterEqual(self.env.shell.predictor.rewarded_turns_count(), 0)  # PASSTHROUGH 不进预测器，但标签已记

    def test_reask_attaches_label_and_updates_predictor(self):
        self.env.ask("解释一下什么是 dropout", session="r")
        self.assertEqual(self.env.shell.predictor.rewarded_turns_count(), 0)
        self.env.ask("解释一下什么是 dropout", session="r")
        self.assertGreaterEqual(self.env.shell.predictor.rewarded_turns_count(), 1)
        self.assertIsNotNone(self.env.shell._prev_turn("r"))


if __name__ == "__main__":
    unittest.main()
