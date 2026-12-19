import os
import tempfile
import time
import unittest

from echo import features as F
from echo.kb import KB


class FeatureTests(unittest.TestCase):
    def test_cosine_identity_and_disjoint(self):
        s = "什么是 contextual bandit 以及它和 A/B 测试的区别"
        self.assertGreater(F.text_cosine(s, s), 0.99)
        self.assertLess(F.text_cosine("今天天气怎么样", s), 0.2)

    def test_question_type_and_novelty(self):
        self.assertEqual(F.question_type("下个月 BTC 会涨吗"), "predict")
        self.assertEqual(F.novelty("哪个方案更好，对比一下"), 1)
        self.assertEqual(F.novelty("什么是过拟合"), 0)

    def test_action_and_ack(self):
        self.assertTrue(F.is_action_request("帮我跑一下测试"))
        self.assertFalse(F.is_action_request("解释一下这个测试为什么失败"))

    def test_key_points_and_features(self):
        kps = F.key_points("请问什么是 contextual bandit？它和 A/B 测试有什么区别？")
        self.assertEqual(len(kps), 2)
        self.assertNotIn("请问", kps[0])
        f = F.hand_features("请问什么是 contextual bandit？它和 A/B 测试有什么区别？", hits_n=2, top_sim=0.6, coverage=0.5)
        for k in ("log_len", "n_kp", "is_action", "is_predict", "has_code", "has_time", "top_sim", "coverage", "novelty", "log_hits"):
            self.assertIn(k, f)
        self.assertEqual(f["coverage"], 0.5)

    def test_kp_coverage(self):
        kps = ["费率是多少", "滑点怎么算的方法"]
        self.assertEqual(F.kp_coverage(kps, ["Hyperliquid 费率是多少呢", "滑点怎么算的方法"]), 1.0)
        self.assertEqual(F.kp_coverage(kps, ["完全无关的内容"]), 0.0)
        # 已知局限：二元组余弦抓不住改写（"怎么算" vs "计算方法"），这是后续换冻结嵌入的理由
        self.assertEqual(F.kp_coverage(["滑点怎么算"], ["滑点的计算方法"]), 0.0)


class KBTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.kb = KB(os.path.join(self.dir, "echo.db"))

    def test_add_search_margin_clusters(self):
        a = self.kb.add_record("我的 Hyperliquid maker 费率是多少", summary="maker 3bps，taker 8bps", grade="fact")
        self.kb.add_record("我的 Hyperliquid maker 费率是多少？", summary="maker 3 bps", grade="inference")
        c = self.kb.add_record("Hyperliquid maker 费率有折扣吗，怎么算", summary="VIP 等级折扣按成交量计算", grade="fact")
        res = self.kb.search("Hyperliquid maker 费率")
        self.assertEqual(len(res["hits"]), 3)
        b = "K000002"
        self.assertIn(res["hits"][0]["id"], (a, b))
        # 两条近似记录同簇，与 c（相关但不同问题）不同簇 → margin > 0
        self.assertGreater(res["margin"], 0.0)
        self.assertEqual(res["hits"][0]["cluster"], res["hits"][1]["cluster"])
        self.assertNotIn(res["hits"][2]["cluster"], (res["hits"][0]["cluster"],))
        self.assertLess(res["max_qscore"], 0.95)   # "Hyperliquid maker 费率" 不是 "…是多少" 的近似重复（反向覆盖不足）
        nd = self.kb.near_duplicate("我的 Hyperliquid maker 费率是多少")
        self.assertIsNotNone(nd)
        self.assertEqual(nd["grade"], "fact")

    def test_expired_inference_is_stale(self):
        self.kb.add_record("旧问题", summary="旧答案", grade="inference", created_at=time.time() - 200 * 86400,
                           expires_at=time.time() - 10)
        res = self.kb.search("旧问题")
        self.assertEqual(res["hits"][0]["grade"], "stale")

    def test_confirm_promotes(self):
        rid = self.kb.add_record("确认问题", summary="答案", grade="inference")
        self.assertTrue(self.kb.confirm(rid))
        self.assertEqual(self.kb.search("确认问题")["hits"][0]["grade"], "fact")

    def test_redaction_on_ingest(self):
        self.kb.add_record("我的 key 是 sk-abcdefghij12345 怎么办", summary="换成 sk-abcdefghij12345 新的")
        row = self.kb.conn.execute("SELECT q_norm, summary FROM kb_records").fetchone()
        self.assertNotIn("sk-abcdefghij12345", row["q_norm"] + row["summary"])


if __name__ == "__main__":
    unittest.main()
