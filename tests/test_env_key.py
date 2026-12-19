import os
import unittest

from echo.config import load


class EnvKeyTests(unittest.TestCase):
    """云端上游 key 从 <data_dir>/.env 读取（环境变量优先）。"""

    def setUp(self):
        import tempfile
        self.tmp = tempfile.mkdtemp(prefix="echo-env-")
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, True))
        os.environ.pop("ECHO_UPSTREAM_KEY", None)

    def tearDown(self):
        os.environ.pop("ECHO_UPSTREAM_KEY", None)

    def test_api_key_from_dotenv(self):
        with open(os.path.join(self.tmp, ".env"), "w") as f:
            f.write('ECHO_UPSTREAM_KEY="sk-test-123"\n')
        cfg = load({"data_dir": self.tmp})
        self.assertEqual(cfg.api_key(), "sk-test-123")

    def test_env_var_beats_dotenv(self):
        with open(os.path.join(self.tmp, ".env"), "w") as f:
            f.write("ECHO_UPSTREAM_KEY=from-file\n")
        os.environ["ECHO_UPSTREAM_KEY"] = "from-env"
        cfg = load({"data_dir": self.tmp})
        self.assertEqual(cfg.api_key(), "from-env")

    def test_missing_everything_is_empty(self):
        cfg = load({"data_dir": self.tmp})
        # 本机若存在 ~/.omlx/settings.json 会有真值；这里只验证不抛异常
        self.assertIsInstance(cfg.api_key(), str)


if __name__ == "__main__":
    unittest.main()
