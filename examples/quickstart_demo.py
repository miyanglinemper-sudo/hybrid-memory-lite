# -*- coding: utf-8 -*-
"""End-to-end demo of HybridMemoryEngine, ContextPurifier, and AsyncAgentBus."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hybrid_memory import AsyncAgentBus, ContextPurifier, HybridMemoryEngine

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="hybrid_memory_demo_") as tmp:
        data_dir = Path(tmp)
        print(f"=== 1. Initialize HybridMemoryEngine at {data_dir} ===")
        engine = HybridMemoryEngine(data_dir)

        f1 = engine.upsert_fact(
            category="core_facts",
            topic_key="core.engineering.principle",
            content="能用确定性代码兜底的逻辑绝不依赖提示词概率输出",
            importance=5,
            search_tags="确定性,工程原则,兜底",
        )
        f2 = engine.upsert_fact(
            category="user_profile",
            topic_key="user.hardware.gpu",
            content="本地开发终端配备 6GB 显存 GPU，需避免重型本地向量数据库",
            importance=5,
            search_tags="GPU,显存,端侧部署,硬件",
        )
        f3 = engine.upsert_fact(
            category="project_state",
            topic_key="project.memory.v2",
            content="采用 SQLite FTS5 + BM25 归一化 + 30天时间衰减替代重型向量库",
            importance=4,
            search_tags="SQLite,FTS5,BM25,检索",
        )
        engine.add_episode(
            summary="排查历史对话库中 Base64 截图导致的 257 万字符上下文膨胀，落地轮次折叠压缩",
            category="diary",
            importance=5,
            search_tags="Base64,上下文膨胀,Token成本",
        )
        print(f"Inserted facts: {f1['id']}, {f2['id']}, {f3['id']}")

        # Demonstrate explicit supersede & lineage
        f4 = engine.upsert_fact(
            category="project_state",
            topic_key="project.memory.v2_1",
            content="Hybrid Memory v2.1 新增跨端异步总线 AsyncAgentBus 与 ContextPurifier 护盾",
            importance=5,
            search_tags="异步总线,上下文脱水,HybridMemory",
            supersedes=[f3["id"]],
        )
        print(f"Superseded {f3['id']} -> {f4['id']}, lineage:", engine.get_lineage(f4["id"])["chain"])

        # Benchmark sub-millisecond / low-latency hybrid recall
        t0 = time.perf_counter()
        hits = engine.search_hybrid("Base64 上下文膨胀和显存限制怎么处理？", top_k=5)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        print(f"\n=== 2. Hybrid Recall ({elapsed_ms:.2f} ms) ===")
        for h in hits:
            print(f"  - [{h['id']} | {h['layer']} | score={h['final_score']}] {h['content']}")

        print("\n=== 3. Prompt Memory Injection Block ===")
        print(engine.build_memory_injection(current_query="Base64 Token 膨胀"))

        print("\n=== 4. ContextPurifier Demo ===")
        fake_b64 = "data:image/png;base64," + ("A" * 50000)
        raw_msgs = [
            {"role": "system", "content": "You are a helpful AI engineering assistant."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "帮我看看这张历史报错截图"},
                    {"type": "image_url", "image_url": {"url": fake_b64}},
                ],
            },
            {
                "role": "assistant",
                "reasoning_content": "这是一段 1200 字的历史深度思考过程..." * 40,
                "content": "<think>内部推理步骤</think>我已经定位到问题，正在调用工具检查日志。",
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read_log", "arguments": "{}"}}],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "INFO line\n" * 400,
            },
            {"role": "user", "content": "总结一下修复结果"},
        ]
        purifier = ContextPurifier(max_tool_chars=200, max_turns=10)
        _, stats = purifier.purify(raw_msgs)
        print(
            f"Original: {stats.original_chars} chars -> Purified: {stats.purified_chars} chars "
            f"(saved {stats.saved_chars} chars, {stats.compression_ratio:.1%}) | "
            f"think={stats.think_blocks_stripped}, tool={stats.tool_outputs_truncated}, img={stats.base64_images_compressed}"
        )

        print("\n=== 5. AsyncAgentBus Demo ===")
        bus = AsyncAgentBus(data_dir)
        sent = bus.send(
            sender="desktop_agent",
            recipient="mobile_agent",
            title="离线索引构建完成",
            content="已完成 500 条知识槽位校验，lint 零错误。",
        )
        pending = bus.poll_unnotified("mobile_agent")
        bus.mark_notified(sent["id"], notify_summary="已推送桌面端索引完成通知")
        print(f"Sent: {sent['id']} | Pending polled: {len(pending)} | Injection preview:")
        print(bus.build_context_injection("mobile_agent"))


if __name__ == "__main__":
    main()
