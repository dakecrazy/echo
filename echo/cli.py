"""CLI: python -m echo <init|serve|ask|feedback|stats|audit|replay|import|fit|demo>"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional

from .config import load
from .events import EventLog
from .loop import Shell
from .schema import arm_name
from .turns import audit as audit_turns
from .turns import load_turns, stats as stats_turns, write_turns


def _shell(cfg) -> Shell:
    from .llm import LLMClient
    return Shell(cfg, LLMClient(cfg.upstream_base_url, cfg.api_key(), cfg.model))


def _refresh(cfg) -> List[Dict[str, Any]]:
    write_turns(cfg.events_path, cfg.turns_path, cfg.lambda_cost)
    return load_turns(cfg.turns_path)


def cmd_init(cfg, args) -> int:
    from . import profile as P
    if args.reset:
        p = P.profile_path(cfg.data_dir)
        if os.path.exists(p):
            os.remove(p)
            print("profile removed:", p)
        else:
            print("no profile at", p)
        return 0
    if args.show:
        prof = P.load_profile(cfg.data_dir)
        print(json.dumps(prof, ensure_ascii=False, indent=2) if prof else "no profile; run: python3 -m echo init")
        return 0
    if args.declared_file:
        with open(args.declared_file, encoding="utf-8") as f:
            d = json.load(f)
        declared = P.build_declared(d.get("answers") or {}, lang=d.get("lang"), domains=d.get("domains"))
        prof = P.new_profile(declared)
    elif args.defaults:
        prof = P.new_profile({})  # 显式跳过 = 冷启动 u=0（契约 6）
    else:
        prof = P.interactive()
    path = P.save_profile(cfg.data_dir, prof)
    print("profile written:", path)
    print(json.dumps(prof, ensure_ascii=False, indent=2))
    print("\n下一步: python3 -m echo serve   # 数据目录 %s，单用户" % cfg.data_dir)
    return 0


def cmd_serve(cfg, args) -> int:
    from .gateway import Gateway
    shell = _shell(cfg)
    gw = Gateway(shell)
    print("Echo gateway listening on %s  (host=%s, auth=%s)" % (gw.base_url, cfg.host, "required" if cfg.gateway_key else "open"))
    if cfg.host == "0.0.0.0":
        try:
            lan = subprocess.run(["ipconfig", "getifaddr", "en0"], capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            lan = ""
        if lan:
            print("LAN clients (OpenClaw on WSL etc.): base_url http://%s:%d/v1  apiKey=<ECHO_API_KEY>" % (lan, gw.port))
    print("upstream %s, model %s" % (cfg.upstream_base_url, cfg.model or "(unset)"))
    print("data dir %s  profile %s" % (cfg.data_dir, "found" if os.path.exists(os.path.join(cfg.data_dir, "profile.json")) else "missing (run: python3 -m echo init)"))
    print("endpoints: POST /v1/chat/completions  GET /v1/models  POST /feedback  GET /stats  GET /health")
    try:
        gw.server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        gw.stop()
    return 0


def cmd_ask(cfg, args) -> int:
    if not cfg.model:
        print("error: set ECHO_MODEL or config.json model", file=sys.stderr)
        return 2
    shell = _shell(cfg)
    res = shell.handle([{"role": "user", "content": args.question}], False, args.session or "cli")
    meta = res["echo"]
    print("[route=%s mode=%s d=%s reason=%s prop=%s k_used=%s converged=%s citations=%s %.2fs]" % (
        meta["route"], meta["mode"], (meta["params"] or {}).get("d", "-"), meta["reason"], meta["propensity"],
        meta["k_used"], meta["converged"], ",".join(meta["citations"]), meta["seconds"]))
    print(res["content"])
    print("\nfeedback: python3 -m echo feedback %s ok|bad|confirm" % meta["turn_id"])
    if args.show_record:
        _refresh(cfg)
        rec = [t for t in load_turns(cfg.turns_path) if t["turn_id"] == meta["turn_id"]]
        print(json.dumps(rec[0] if rec else meta, ensure_ascii=False, indent=2))
    return 0


def cmd_feedback(cfg, args) -> int:
    shell = _shell(cfg)
    out = shell.feedback(args.turn_id, args.label)
    print(json.dumps(out, ensure_ascii=False))
    return 0


def cmd_stats(cfg, args) -> int:
    turns = _refresh(cfg)
    st = stats_turns(turns, oracle=args.oracle)
    print(json.dumps(st, ensure_ascii=False, indent=2))
    return 0


def cmd_audit(cfg, args) -> int:
    _refresh(cfg)
    evlog = EventLog(cfg.events_path)
    ok_chain, bad_seq, n = evlog.verify()
    ok, lines = audit_turns(evlog.read_all(), ok_chain, bad_seq)
    for ln in lines:
        print(ln)
    return 0 if ok else 1


def cmd_replay(cfg, args) -> int:
    n = write_turns(cfg.events_path, cfg.turns_path, cfg.lambda_cost)
    print("projected %d turns → %s" % (n, cfg.turns_path))
    return 0


def cmd_import(cfg, args) -> int:
    from .importers import import_hermes, import_jsonl
    if args.kind == "jsonl":
        out = import_jsonl(cfg, args.path, args.limit)
    else:
        out = import_hermes(cfg, args.limit, db_path=args.db)
    print(json.dumps(out, ensure_ascii=False))
    return 0


def cmd_fit(cfg, args) -> int:
    from .predictor import Predictor
    turns = _refresh(cfg)
    samples = []
    for t in turns:
        if t.get("reward") is None or not t.get("x_raw") or not t.get("decision"):
            continue
        r = t["decision"]["route"]
        d = int((t["decision"].get("params") or {}).get("d", 1))
        if r not in ("RETRIEVE", "REASON", "HYBRID"):
            continue
        samples.append({"arm": arm_name(r, d), "x_raw": t["x_raw"], "reward": t["reward"],
                        "cost_tokens": (t.get("cost") or {}).get("total", 0), "fail": t["reward"] < 0, "ts": t["ts"]})
    pred = Predictor(cfg.db_path, tau_days=cfg.tau_decay_days, seed=cfg.seed)
    n = pred.fit(samples)
    print("refit %d samples across %d arms; rewarded_turns=%d" % (n, 9, pred.rewarded_turns_count()))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="echo", description="echo: 单用户模型控制器（MoM 骨架 × AuraDraft 素材 × 用户态）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init", help="用户初始化：问卷 → profile.json（声明=先验，κ 伪计数）")
    p.add_argument("--defaults", action="store_true", help="跳过问卷，冷启动 u=0")
    p.add_argument("--declared-file", help="非交互：从 JSON 读声明 {answers:{feature:A|B}, lang, domains}")
    p.add_argument("--show", action="store_true", help="查看当前 profile")
    p.add_argument("--reset", action="store_true", help="删除 profile.json")
    p = sub.add_parser("serve"); p.add_argument("--port", type=int); p.add_argument("--host", help="0.0.0.0 给别的机器用（需同时设 ECHO_API_KEY）"); p.add_argument("--live-thompson", action="store_true"); p.add_argument("--critic", action="store_true")
    p = sub.add_parser("ask"); p.add_argument("question"); p.add_argument("--session"); p.add_argument("--model"); p.add_argument("--show-record", action="store_true")
    p = sub.add_parser("feedback"); p.add_argument("turn_id"); p.add_argument("label", choices=["ok", "bad", "confirm"])
    p = sub.add_parser("stats"); p.add_argument("--oracle", action="store_true")
    sub.add_parser("audit")
    sub.add_parser("replay")
    p = sub.add_parser("import"); p.add_argument("kind", choices=["jsonl", "hermes"]); p.add_argument("path", nargs="?"); p.add_argument("--limit", type=int); p.add_argument("--db")
    sub.add_parser("fit")
    sub.add_parser("demo")
    args = ap.parse_args(argv)
    if args.cmd == "demo":
        from .demo import main as demo_main
        return demo_main()
    ov = {}
    if args.cmd == "serve":
        if args.port:
            ov["port"] = args.port
        if args.host:
            ov["host"] = args.host
        ov["live_thompson"] = bool(args.live_thompson)
        ov["critic"] = bool(args.critic)
    if args.cmd == "ask" and args.model:
        ov["model"] = args.model
    cfg = load(ov or None)
    return {"init": cmd_init, "serve": cmd_serve, "ask": cmd_ask, "feedback": cmd_feedback, "stats": cmd_stats,
            "audit": cmd_audit, "replay": cmd_replay, "import": cmd_import, "fit": cmd_fit}[args.cmd](cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
