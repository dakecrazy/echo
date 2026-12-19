"""测试共用：临时数据目录 + mock 上游 + Shell。"""
from __future__ import annotations

import tempfile

from echo.config import load
from echo.llm import LLMClient
from echo.loop import Shell
from echo.mock_upstream import MockUpstream


class Env:
    def __init__(self, seed: int = 1, baseline_eps: float = 0.0):
        self.tmp = tempfile.mkdtemp(prefix="echo-test-")
        self.cfg = load({"data_dir": self.tmp, "seed": seed, "baseline_eps": baseline_eps,
                         "gateway_key": "", "host": "127.0.0.1"})  # 隔离外部 ECHO_* 环境
        self.mock = MockUpstream().start()
        self.cfg.upstream_base_url = self.mock.base_url
        self.cfg.model = "mock-model"
        self.cfg.port = 0
        self.shell = Shell(self.cfg, LLMClient(self.mock.base_url, "", "mock-model"))

    def ask(self, q, session="s", tools=None):
        return self.shell.handle([{"role": "user", "content": q}], bool(tools), session,
                                 raw_body={"tools": tools} if tools else None)

    def close(self):
        self.mock.stop()
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)
