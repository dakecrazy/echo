import os
import random
import tempfile
import unittest

from echo import policy as P
from echo.predictor import Predictor, mat_inv


class PredictorTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.p = Predictor(os.path.join(self.dir, "p.db"), seed=1)

    def _x(self, v):
        return {"log_len": v, "n_kp": 2.0, "is_action": 0.0, "is_predict": 0.0, "has_code": 0.0, "has_time": 0.0,
                "top_sim": 0.5, "coverage": 0.5, "novelty": 0.0, "log_hits": 1.0}

    def test_mat_inv(self):
        m = [[4.0, 2.0], [2.0, 3.0]]
        inv = mat_inv(m)
        prod = [[sum(a * b for a, b in zip(row, col)) for col in zip(*inv)] for row in m]
        self.assertAlmostEqual(prod[0][0], 1.0)
        self.assertAlmostEqual(prod[0][1], 0.0, places=9)

    def test_learns_sign(self):
        rng = random.Random(3)
        for i in range(60):
            v = rng.uniform(0.5, 5.0)
            self.p.update("REASON:d2", self._x(v), reward=v, cost_tokens=100 + 10 * v, fail=False)
        x_hi = self.p.x_from_raw(self._x(4.5))
        x_lo = self.p.x_from_raw(self._x(0.6))
        mu, _, n = self.p.posterior("REASON:d2")
        self.assertEqual(n, 60)
        self.assertGreater(sum(m * x for m, x in zip(mu, x_hi)), sum(m * x for m, x in zip(mu, x_lo)))
        self.assertEqual(self.p.rewarded_turns_count(), 60)
        self.assertGreater(self.p.predict_cost_tokens("REASON:d2", x_hi), 0.0)

    def test_thompson_propensities_sum_to_one(self):
        for i in range(20):
            self.p.update("RETRIEVE:d1", self._x(1.0), reward=1.0, cost_tokens=10, fail=False)
            self.p.update("REASON:d4", self._x(1.0), reward=-1.0, cost_tokens=900, fail=True)
        out = self.p.sample_rewards(self.p.x_from_raw(self._x(1.0)), n_samples=200)
        self.assertAlmostEqual(sum(out["propensities"].values()), 1.0, places=6)
        self.assertEqual(out["chosen"], "RETRIEVE:d1")
        self.assertEqual(len(out["propensities"]), 9)

    def test_fit_resets(self):
        self.p.update("REASON:d1", self._x(1.0), 0.0, 10, False)
        n = self.p.fit([{"arm": "HYBRID:d2", "x_raw": self._x(2.0), "reward": 1.0, "cost_tokens": 5, "fail": False, "ts": None}])
        self.assertEqual(n, 1)
        self.assertEqual(self.p.rewarded_turns_count(), 1)
        self.assertEqual(self.p.posterior("REASON:d1")[2], 0)


class PolicyTests(unittest.TestCase):
    def test_pi0(self):
        self.assertEqual(P.pi0(True, "什么是 x")[0], "passthrough")
        self.assertEqual(P.pi0(False, "帮我跑一下 pytest")[0], "passthrough")
        self.assertEqual(P.pi0(False, "谢谢，明白了")[0], "passthrough")
        self.assertEqual(P.pi0(False, "不对，你理解错了")[0], "passthrough")
        self.assertEqual(P.pi0(False, "什么是 contextual bandit"), ("enter", "qa_like"))

    def test_asymmetric_default(self):
        base = dict(s_hi=0.7, s_lo=0.4, max_depth=4)
        # 近似重复但记录未确认 → HYBRID d=1
        r = P.rule_route(suff=0.9, novelty=0, top_grade="inference", near_dup=True, cold_start=False, **base)
        self.assertEqual((r["route"], r["params"]["d"], r["downgrade"]), ("HYBRID", 1, "unconfirmed_record"))
        # 近似重复 + fact → RETRIEVE，即便冷启动
        r = P.rule_route(suff=0.9, novelty=0, top_grade="fact", near_dup=True, cold_start=True, **base)
        self.assertEqual(r["route"], "RETRIEVE")
        # fact 充分但非近似重复 + 冷启动 → HYBRID（cold_start）
        r = P.rule_route(suff=0.9, novelty=0, top_grade="fact", near_dup=False, cold_start=True, **base)
        self.assertEqual((r["route"], r["downgrade"]), ("HYBRID", "cold_start"))
        r = P.rule_route(suff=0.9, novelty=0, top_grade="fact", near_dup=False, cold_start=False, **base)
        self.assertEqual(r["route"], "RETRIEVE")
        # 新颖/不充分 → REASON；部分 → HYBRID
        self.assertEqual(P.rule_route(suff=0.3, novelty=0, top_grade=None, near_dup=False, cold_start=False, **base)["route"], "REASON")
        self.assertEqual(P.rule_route(suff=0.6, novelty=1, top_grade="fact", near_dup=False, cold_start=False, **base)["route"], "REASON")
        self.assertEqual(P.rule_route(suff=0.6, novelty=0, top_grade="inference", near_dup=False, cold_start=False, **base)["route"], "HYBRID")

    def test_depth_for(self):
        self.assertEqual(P.depth_for(0.0, 0, 4), 4)
        self.assertEqual(P.depth_for(0.95, 0, 4), 2)
        self.assertEqual(P.depth_for(0.2, 1, 4), 4)

    def test_choose_route(self):
        rule = {"route": "HYBRID", "params": {"k": 4, "tau": 0.5, "n_reform": 1, "d": 2}, "reason": "partial", "downgrade": None}
        shadow = {"propensities": {"REASON:d2": 0.9, "RETRIEVE:d1": 0.1}, "chosen": "REASON:d2"}
        rng = random.Random(0)
        out = P.choose_route(rule, shadow, live_thompson=False, eps=0.1, rng=rng)
        self.assertEqual(out["route"], "HYBRID")
        self.assertEqual(out["propensity"], 1.0)
        out = P.choose_route(rule, shadow, live_thompson=True, eps=0.0, rng=rng)
        self.assertEqual(out["route"], "REASON")
        self.assertEqual(out["params"]["d"], 2)
        self.assertLessEqual(out["propensity"], 1.0)
        self.assertGreater(out["propensity"], 0.0)
        self.assertEqual(P.arm_of("REASON", {"d": 2}), "REASON:d2")
        self.assertEqual(P.arm_of("BASELINE", {}), "BASELINE")


if __name__ == "__main__":
    unittest.main()
