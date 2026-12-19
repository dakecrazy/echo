import os
import unittest

from echo import labels as L
from echo.events import EventLog
from echo.turns import audit, project, stats, write_turns
from util import Env


class LabelTests(unittest.TestCase):
    def test_thanks_short(self):
        out = L.detect_outcome("什么是 bandit", "谢谢，明白了", 0.0, 100.0)
        self.assertEqual([o["label"] for o in out], ["thanks"])

    def test_thanks_long_is_not_a_label(self):
        self.assertEqual(L.detect_outcome("什么是 bandit", "谢谢，另外我还想知道 contextual bandit 在推荐系统里具体怎么部署和评估", 0.0, 100.0), [])

    def test_correction(self):
        out = L.detect_outcome("什么是 bandit", "不对，你说的是 multi-armed bandit", 0.0, 100.0)
        self.assertEqual([o["label"] for o in out], ["correction"])

    def test_reask_same_cluster_within_24h(self):
        out = L.detect_outcome("什么是 contextual bandit", "什么是 contextual bandit？", 0.0, 3600.0)
        self.assertEqual([o["label"] for o in out], ["reask_24h"])
        self.assertEqual(L.detect_outcome("什么是 contextual bandit", "什么是 contextual bandit？", 0.0, 30 * 3600.0), [])

    def test_explicit(self):
        self.assertEqual(L.explicit("bad"), ("explicit_bad", -1.0))
        with self.assertRaises(ValueError):
            L.explicit("meh")


class TurnProjectionTests(unittest.TestCase):
    def setUp(self):
        self.env = Env()
        self.addCleanup(self.env.close)

    def test_projection_labels_reward_and_audit(self):
        self.env.ask("解释一下什么是 dropout", session="a")
        self.env.ask("解释一下什么是 dropout", session="a")   # reask → label on first turn
        self.env.ask("列出目录", tools=[{"type": "function", "function": {"name": "ls", "parameters": {}}}])
        n = write_turns(self.env.cfg.events_path, self.env.cfg.turns_path, 0.05)
        self.assertEqual(n, 3)
        self.assertEqual(write_turns(self.env.cfg.events_path, self.env.cfg.turns_path, 0.05), 3)  # 幂等
        turns = project(EventLog(self.env.cfg.events_path).read_all(), 0.05)
        first = turns[0]
        self.assertEqual(first["route"], "REASON")   # 空 KB：不充分 → 推理（不对称默认）
        self.assertIn("decision", first)
        self.assertIn("propensity", first["decision"])
        self.assertIn("cost", first)
        self.assertEqual([l["label"] for l in first["labels"]], ["reask_24h"])
        self.assertLess(first["reward"], 0)
        self.assertEqual(turns[2]["route"], "PASSTHROUGH")
        st = stats(turns, oracle=False)
        self.assertEqual(st["n_turns"], 3)
        self.assertEqual(st["label_counts"]["reask_24h"], 1)
        evlog = EventLog(self.env.cfg.events_path)
        ok, lines = audit(evlog.read_all(), *evlog.verify()[:2])
        self.assertTrue(ok, "\n".join(lines))

    def test_audit_flags_missing_cost(self):
        self.env.ask("解释一下什么是 dropout", session="a")
        evlog = EventLog(self.env.cfg.events_path)
        events = [e for e in evlog.read_all() if e["type"] != "cost_recorded"]
        ok, lines = audit(events, True, None)
        self.assertFalse(ok)
        self.assertTrue(any("without_cost=1" in ln for ln in lines))


if __name__ == "__main__":
    unittest.main()
