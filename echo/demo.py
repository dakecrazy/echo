"""端到端演示：mock 上游 + 6 轮（推理 / 近似重复直答 / 透传 / 对照组 / 重问 / 致谢），然后统计与审计。"""
from __future__ import annotations

import shutil
import tempfile
from typing import Any, Dict

from .config import Config, load
from .events import EventLog
from .gateway import Gateway
from .llm import LLMClient
from .loop import Shell
from .mock_upstream import MockUpstream
from .turns import audit, stats, write_turns


def run(seed: int = 7) -> Dict[str, Any]:
    tmp = tempfile.mkdtemp(prefix="echo-demo-")
    cfg = load({"data_dir": tmp, "seed": seed, "baseline_eps": 0.0, "port": 0})
    mock = MockUpstream().start()
    cfg.upstream_base_url = mock.base_url
    cfg.model = "mock-model"
    try:
        shell = Shell(cfg, LLMClient(mock.base_url, "", "mock-model"))
        gw = Gateway(shell).start()
        rows = []

        def go(session, content, tools=None):
            body = [{"role": "user", "content": content}]
            res = shell.handle(body, bool(tools), session, raw_body={"tools": tools} if tools else None)
            m = res["echo"]
            rows.append((m["turn_id"][-8:], m["route"], (m["params"] or {}).get("d", "-"), m["reason"],
                         m["propensity"], m["k_used"], m["converged"], (res["usage"] or {}).get("total_tokens",
                                                                                                  ((res["usage"] or {}).get("prompt_tokens", 0) + (res["usage"] or {}).get("completion_tokens", 0)))))
            return res

        # 1. 冷启动、无知识 → 默认 HYBRID（不对称默认：不确定 → 推理）
        go("s1", "什么是 contextual bandit，它和 A/B 测试有什么区别？")
        # 2. 同会话重问 → 上一轮得到 reask_24h 标签 → 奖励 → 预测器更新
        go("s1", "什么是 contextual bandit，它和 A/B 测试有什么区别？")
        # 3. 写入一条 fact，再问近似问题 → RETRIEVE-only（exit 1）
        shell.kb.add_record("我的 Hyperliquid maker 费率是多少", summary="Hyperliquid 现货 maker 费率为 3 bps，taker 为 8 bps。",
                            grade="fact", confidence=1.0)
        go("s2", "我的 Hyperliquid maker 费率是多少？")
        # 4. 致谢 → 上一轮 thanks 标签
        go("s2", "谢谢，明白了")
        # 5. 带工具 → PASSTHROUGH
        go("s3", "列出当前目录的文件", tools=[{"type": "function", "function": {"name": "ls", "parameters": {}}}])
        # 6. 对照组：强制一次 BASELINE（ε₀=1），展示裸调模型臂
        cfg.baseline_eps = 1.0
        go("s4", "用一句话解释 Thompson 采样")
        cfg.baseline_eps = 0.0

        write_turns(cfg.events_path, cfg.turns_path, cfg.lambda_cost)
        from .turns import load_turns
        turns = load_turns(cfg.turns_path)
        st = stats(turns, oracle=True)
        evlog = EventLog(cfg.events_path)
        ok_chain, bad_seq, _ = evlog.verify()
        ok, lines = audit(evlog.read_all(), ok_chain, bad_seq)
        labels = {t["turn_id"][-8:]: [l["label"] for l in t["labels"]] for t in turns if t["labels"]}
        rewards = {t["turn_id"][-8:]: t["reward"] for t in turns if t.get("reward") is not None}
        gw.stop()
        return {"rows": rows, "stats": st, "audit_ok": ok, "audit_lines": lines, "labels": labels, "rewards": rewards,
                "port": gw.port}
    finally:
        mock.stop()
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    out = run()
    print("=== Echo demo：6 轮 ===")
    print("%-10s %-11s %3s %-26s %6s %3s %5s %7s" % ("turn", "route", "d", "reason", "prop", "k", "conv", "tokens"))
    for r in out["rows"]:
        print("%-10s %-11s %3s %-26s %6s %3s %5s %7s" % (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]))
    print("\n=== 结果标签（延迟回填） ===")
    for k, v in out["labels"].items():
        print("  %s: %s  reward=%s" % (k, v, out["rewards"].get(k)))
    print("\n=== stats ===")
    import json
    print(json.dumps(out["stats"], ensure_ascii=False, indent=2))
    print("\n=== audit ===")
    for ln in out["audit_lines"]:
        print("  " + ln)
    return 0 if out["audit_ok"] else 1
