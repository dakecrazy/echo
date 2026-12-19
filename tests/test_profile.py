import os
import shutil
import tempfile
import unittest

from echo import profile as P


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="echo-prof-")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_calibration_maps_ab_to_prior(self):
        declared = P.build_declared({"depth": "b", "verbosity": "a", "technical": "b"})
        self.assertEqual(declared["depth"]["mean"], 1.0)
        self.assertEqual(declared["verbosity"]["mean"], 0.0)
        self.assertEqual(declared["technical"]["kappa"], P.KAPPA_DEFAULT)
        self.assertNotIn("formality", declared)  # 缺失 = 没有先验，不是 0.5 中立

    def test_skip_is_cold_start(self):
        prof = P.new_profile({})
        self.assertEqual(prof["declared"], {})
        self.assertEqual(prof["confidence"], 0.0)
        self.assertIsNone(P.prior_mean(prof, "depth"))
        self.assertIsNone(P.shrunk(prof, "depth", None, 0))

    def test_shrinkage_formula(self):
        """θ̂ = (n·x̄ + κ·θ_decl) / (n + κ)；声明只管到 n≈30 量级（契约 5）。"""
        prof = P.new_profile(P.build_declared({"depth": "b"}))
        self.assertAlmostEqual(P.shrunk(prof, "depth", 0.0, 30), 6.0 / 36.0, places=6)  # n=30 声明权重 1/6
        self.assertEqual(P.shrunk(prof, "depth", None, 0), 1.0)   # 无后验 → 纯声明
        self.assertEqual(P.shrunk(P.new_profile({}), "depth", 0.4, 10), 0.4)  # 无声明 → 纯后验

    def test_save_load_roundtrip(self):
        prof = P.new_profile(P.build_declared({"depth": "a", "lang": "zh"}, domains=["ml", "trading"]))
        path = P.save_profile(self.tmp, prof)
        self.assertTrue(os.path.exists(path))
        loaded = P.load_profile(self.tmp)
        self.assertEqual(loaded, prof)
        self.assertEqual(loaded["declared"]["domains"], ["ml", "trading"])

    def test_declared_file_shape(self):
        """CLI --declared-file 的输入形状（非交互初始化）。"""
        d = {"answers": {"depth": "b", "formality": "a"}, "lang": "en", "domains": ["trading"]}
        prof = P.new_profile(P.build_declared(d["answers"], lang=d["lang"], domains=d["domains"]))
        self.assertEqual(prof["declared"]["lang"]["value"], "en")
        self.assertEqual(prof["declared"]["depth"]["mean"], 1.0)
        self.assertEqual(prof["declared"]["formality"]["mean"], 0.0)


if __name__ == "__main__":
    unittest.main()
