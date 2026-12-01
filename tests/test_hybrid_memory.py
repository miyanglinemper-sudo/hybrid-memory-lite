# -*- coding: utf-8 -*-
"""Unit tests for HybridMemoryEngine, ContextPurifier, and AsyncAgentBus."""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
import unittest

from hybrid_memory import AsyncAgentBus, ContextPurifier, HybridMemoryEngine


class TestHybridMemoryLite(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hml_test_")
        self.root = Path(self._tmp.name)
        self.engine = HybridMemoryEngine(self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_fact_upsert_hybrid_search_and_lint(self) -> None:
        f1 = self.engine.upsert_fact(
            "core_facts",
            "core.deploy.hardware",
            "端侧机器配备 6GB 显存，采用 SQLite FTS5 实现毫秒级检索",
            importance=5,
            search_tags="显存,SQLite,FTS5,端侧",
        )
        self.engine.add_episode(
            "完成 BM25 分数归一化与 30 天指数时间衰减重排联调",
            category="diary",
            importance=4,
            search_tags="BM25,时间衰减,重排",
        )
        hits = self.engine.search_hybrid("SQLite FTS5 BM25 重排", top_k=5)
        self.assertGreaterEqual(len(hits), 2)
        hit_ids = {h["id"] for h in hits}
        self.assertIn(f1["id"], hit_ids)

        audit = self.engine.lint()
        self.assertEqual(audit["total_issues"], 0)
        self.assertEqual(audit["status"], "clean")

    def test_supersede_lineage_and_revive(self) -> None:
        old = self.engine.upsert_fact("project_state", "project.db.engine", "早期使用重型向量库", importance=4)
        new = self.engine.upsert_fact(
            "project_state",
            "project.db.engine_v2",
            "已切换为 SQLite FTS5 混合重排引擎",
            importance=5,
            supersedes=[old["id"]],
        )
        lineage = self.engine.get_lineage(old["id"])
        self.assertEqual(lineage["head"], new["id"])
        self.assertIn(old["id"], lineage["chain"])
        self.assertIn(new["id"], lineage["chain"])

        # Old fact must not appear in active search
        active_hits = self.engine.search_hybrid("重型向量库", top_k=5)
        self.assertNotIn(old["id"], {h["id"] for h in active_hits})

        # Revive restores fact cleanly
        rev = self.engine.revive_fact(old["id"])
        self.assertEqual(rev["action"], "revived")

    def test_markdown_bidirectional_sync(self) -> None:
        self.engine.upsert_fact("user_profile", "user.editor.pref", "日常使用 VS Code 与终端 CLI", importance=4)
        md_path = self.root / "facts.md"
        self.assertTrue(md_path.exists())

        # Simulate external human edit appending a bare-text line
        time.sleep(0.02)
        content = md_path.read_text(encoding="utf-8")
        content = content.replace(
            "## 2. 用户画像与偏好 (user_profile)",
            "## 2. 用户画像与偏好 (user_profile)\n- 偏好使用 Python 3.12 进行异步工程开发",
        )
        md_path.write_text(content, encoding="utf-8")

        changed = self.engine.sync_from_markdown_if_needed()
        self.assertTrue(changed)
        hits = self.engine.search_hybrid("Python 异步工程开发", top_k=5)
        self.assertTrue(any("Python 3.12" in h["content"] for h in hits))

    def test_lru_pinned_cap(self) -> None:
        for i in range(25):
            self.engine.upsert_fact(
                "user_profile",
                f"user.pref.item_{i:02d}",
                f"用户长期偏好条目编号 {i:02d}",
                importance=4,
            )
        pinned, _ = self.engine.get_pinned_facts()
        lru_items = [p for p in pinned if p["category"] in ("user_profile", "agent_persona")]
        self.assertLessEqual(len(lru_items), 20)

    def test_context_purifier(self) -> None:
        b64 = "data:image/jpeg;base64," + ("B" * 20000)
        msgs = [
            {"role": "system", "content": "sys"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "旧图"},
                    {"type": "image_url", "image_url": {"url": b64}},
                ],
            },
            {
                "role": "assistant",
                "reasoning_content": "deep reasoning " * 100,
                "content": "<think>internal</think>Final answer.",
                "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "fn", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "t1", "content": "X" * 2000},
            {"role": "user", "content": "最新提问"},
        ]
        purifier = ContextPurifier(max_tool_chars=250, max_turns=5)
        cleaned, stats = purifier.purify(msgs)
        self.assertGreater(stats.compression_ratio, 0.9)
        self.assertGreaterEqual(stats.think_blocks_stripped, 2)
        self.assertEqual(stats.tool_outputs_truncated, 1)
        self.assertEqual(stats.base64_images_compressed, 1)
        self.assertEqual(cleaned[2]["content"], "Final answer.")
        self.assertEqual(cleaned[3]["tool_call_id"], "t1")
        self.assertIn("Tool output dehydrated", cleaned[3]["content"])

    def test_async_agent_bus(self) -> None:
        bus = AsyncAgentBus(self.root)
        m1 = bus.send("desktop_agent", "mobile_agent", "Sync Check", "All tests passed.")
        self.assertEqual(m1["id"], "M001")
        self.assertEqual(len(bus.poll_unnotified("mobile_agent")), 1)
        bus.mark_notified(m1["id"], "Woke mobile agent")
        self.assertEqual(len(bus.poll_unnotified("mobile_agent")), 0)

        injected = bus.build_context_injection("mobile_agent", mark_as_read=True)
        self.assertIn("All tests passed.", injected)
        self.assertEqual(len(bus.get_unread("mobile_agent")), 0)

        m2 = bus.send("mobile_agent", "desktop_agent", "Ack", "Received!")
        self.assertEqual(m2["reply_to_id"], m1["id"])
        self.assertTrue((self.root / "agent_bus_log.md").exists())


if __name__ == "__main__":
    unittest.main()
