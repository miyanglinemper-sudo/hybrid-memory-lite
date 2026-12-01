# -*- coding: utf-8 -*-
"""
Hybrid Memory Lite CLI
======================
Usage:
  python -m hybrid_memory.cli [--data-dir ./data] status
  python -m hybrid_memory.cli [--data-dir ./data] search "<query>" [--history]
  python -m hybrid_memory.cli [--data-dir ./data] add "<episode summary>"
  python -m hybrid_memory.cli [--data-dir ./data] fact <category> <topic_key> "<content>" [--importance 4] [--tags "a,b"] [--supersedes F001]
  python -m hybrid_memory.cli [--data-dir ./data] supersede <old_id> <new_id>
  python -m hybrid_memory.cli [--data-dir ./data] revive <fact_id>
  python -m hybrid_memory.cli [--data-dir ./data] lineage <fact_id>
  python -m hybrid_memory.cli [--data-dir ./data] lint
  python -m hybrid_memory.cli [--data-dir ./data] forget <fact_id_or_topic_key>
  python -m hybrid_memory.cli [--data-dir ./data] bus status
  python -m hybrid_memory.cli [--data-dir ./data] bus send <sender> <recipient> "<title>" "<content>"
  python -m hybrid_memory.cli [--data-dir ./data] bus inbox <recipient>
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from .agent_bus import AsyncAgentBus
from .engine import HybridMemoryEngine

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


def default_data_dir() -> Path:
    return Path(os.environ.get("HYBRID_MEMORY_DIR", "./data")).resolve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hybrid Memory v2 & AsyncAgentBus CLI")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir(), help="Memory storage directory")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("status", help="Print memory audit & health status")

    p_search = sub.add_parser("search", help="Hybrid FTS5 + BM25 + recency search")
    p_search.add_argument("query")
    p_search.add_argument("--top-k", type=int, default=8)
    p_search.add_argument("--history", action="store_true", help="Include superseded/archived facts")

    p_add = sub.add_parser("add", help="Append an L2 episodic memory")
    p_add.add_argument("summary")
    p_add.add_argument("--category", default="diary")
    p_add.add_argument("--importance", type=int, default=3)
    p_add.add_argument("--tags", default="")

    p_fact = sub.add_parser("fact", help="Upsert an L1 structured fact slot")
    p_fact.add_argument("category", help="core_facts|user_profile|agent_persona|interaction_rules|project_state")
    p_fact.add_argument("topic_key")
    p_fact.add_argument("content")
    p_fact.add_argument("--importance", type=int, default=4)
    p_fact.add_argument("--tags", default="")
    p_fact.add_argument("--supersedes", default="", help="Comma-separated old fact IDs to supersede")

    p_sup = sub.add_parser("supersede", help="Explicitly supersede old_id with new_id")
    p_sup.add_argument("old_id")
    p_sup.add_argument("new_id")

    p_rev = sub.add_parser("revive", help="Revive an archived/superseded fact")
    p_rev.add_argument("fact_id")

    p_lin = sub.add_parser("lineage", help="Inspect fact evolution chain")
    p_lin.add_argument("fact_id")

    p_lint = sub.add_parser("lint", help="Run invariant self-audit (I1-I6)")
    p_lint.add_argument("--drift", default="", help="Comma-separated deprecated terms to scan for")

    p_fgt = sub.add_parser("forget", help="Archive a fact by ID or topic_key")
    p_fgt.add_argument("target")

    p_bus = sub.add_parser("bus", help="Cross-terminal AsyncAgentBus operations")
    bus_sub = p_bus.add_subparsers(dest="bus_cmd")
    bus_sub.add_parser("status")
    p_bsend = bus_sub.add_parser("send")
    p_bsend.add_argument("sender")
    p_bsend.add_argument("recipient")
    p_bsend.add_argument("title")
    p_bsend.add_argument("content")
    p_binbox = bus_sub.add_parser("inbox")
    p_binbox.add_argument("recipient")

    args = parser.parse_args(argv)
    engine = HybridMemoryEngine(args.data_dir)

    if args.cmd in (None, "status"):
        print(engine.get_audit_report())
        return 0

    if args.cmd == "search":
        hits = engine.search_hybrid(args.query, top_k=args.top_k, update_hit_ts=True)
        print(json.dumps(hits, ensure_ascii=False, indent=2))
        if args.history:
            hist = engine.search_history(args.query, limit=args.top_k)
            print("\n--- Historical (Superseded/Archived) ---")
            print(json.dumps(hist, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "add":
        res = engine.add_episode(args.summary, category=args.category, importance=args.importance, search_tags=args.tags)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "fact":
        sup_ids = [x.strip() for x in args.supersedes.split(",") if x.strip()] if args.supersedes else None
        res = engine.upsert_fact(
            category=args.category,
            topic_key=args.topic_key,
            content=args.content,
            importance=args.importance,
            search_tags=args.tags,
            supersedes=sup_ids,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "supersede":
        print(json.dumps(engine.supersede_fact(args.old_id, args.new_id), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "revive":
        print(json.dumps(engine.revive_fact(args.fact_id), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "lineage":
        print(json.dumps(engine.get_lineage(args.fact_id), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "lint":
        drift = [x.strip() for x in args.drift.split(",") if x.strip()] if args.drift else None
        print(json.dumps(engine.lint(drift_terms=drift), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "forget":
        print(json.dumps(engine.forget_fact(args.target), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "bus":
        bus = AsyncAgentBus(args.data_dir)
        if args.bus_cmd in (None, "status"):
            print(json.dumps(bus.get_status_summary(), ensure_ascii=False, indent=2))
        elif args.bus_cmd == "send":
            res = bus.send(args.sender, args.recipient, args.title, args.content)
            print(json.dumps(res, ensure_ascii=False, indent=2))
        elif args.bus_cmd == "inbox":
            unread = bus.get_unread(args.recipient)
            print(json.dumps(unread, ensure_ascii=False, indent=2))
            if unread:
                bus.mark_read([m["id"] for m in unread])
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
