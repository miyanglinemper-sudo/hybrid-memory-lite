# -*- coding: utf-8 -*-
"""
AsyncAgentBus (Cross-Terminal Asynchronous Agent Event Bus)
===========================================================
Lightweight SQLite-backed asynchronous mailbox for multi-terminal AI Agents
(e.g., Desktop IDE Agent <-> Mobile/IM Agent):
1. Structured persistence in `memory_v2.db` (`agent_messages` table) with WAL mode.
2. Message lifecycle state machine: `unread` -> `read` -> `replied`, plus reply threading (`reply_to_id`).
3. Proactive wakeup queue (`notified = 0`) for background event loop polling (<5s wakeup latency).
4. Zero-latency prompt context auto-injection and human-readable Markdown archive mirroring.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import sqlite3
from typing import Any, Iterator


class AsyncAgentBus:
    """SQLite-backed cross-terminal asynchronous message bus for collaborating AI Agents."""

    def __init__(self, root_dir: str | Path, archive_relpath: str = "agent_bus_log.md") -> None:
        self.root = Path(root_dir)
        self.db_path = self.root / "memory_v2.db"
        self.archive_md_path = self.root / archive_relpath
        self._ensure_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.root.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS agent_messages (
                    id TEXT PRIMARY KEY,
                    sender TEXT NOT NULL,
                    recipient TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'unread',
                    notified INTEGER NOT NULL DEFAULT 0,
                    notify_summary TEXT DEFAULT '',
                    notified_at TEXT DEFAULT NULL,
                    read_at TEXT DEFAULT NULL,
                    reply_to_id TEXT DEFAULT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_agent_messages_recipient_status
                    ON agent_messages(recipient, status);
                CREATE INDEX IF NOT EXISTS idx_agent_messages_notify
                    ON agent_messages(recipient, notified);
                """
            )
            conn.commit()

    def _next_message_id(self, conn: sqlite3.Connection) -> str:
        row = conn.execute(
            "SELECT id FROM agent_messages ORDER BY CAST(SUBSTR(id, 2) AS INTEGER) DESC LIMIT 1"
        ).fetchone()
        if not row:
            return "M001"
        try:
            num = int(str(row["id"])[1:])
        except ValueError:
            num = 0
        return f"M{num + 1:03d}"

    def send(
        self,
        sender: str,
        recipient: str,
        title: str,
        content: str,
        created_at: str = "",
        status: str = "unread",
        notified: int = 0,
        reply_to_id: str | None = None,
        render_md: bool = True,
    ) -> dict[str, Any]:
        """Publish an async message and mark prior unread/read incoming messages to `sender` as `replied`."""
        sender = sender.strip().lower()
        recipient = recipient.strip().lower()
        title = (title or "Agent Sync Event").strip()
        content = (content or "").strip()
        now_str = created_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with self._connect() as conn:
            if not reply_to_id:
                last_incoming = conn.execute(
                    "SELECT id FROM agent_messages WHERE recipient = ? "
                    "ORDER BY CAST(SUBSTR(id, 2) AS INTEGER) DESC LIMIT 1",
                    (sender,),
                ).fetchone()
                if last_incoming:
                    reply_to_id = str(last_incoming["id"])

            conn.execute(
                """
                UPDATE agent_messages
                SET status = 'replied', read_at = COALESCE(read_at, ?)
                WHERE recipient = ? AND status IN ('unread', 'read')
                """,
                (now_str, sender),
            )

            mid = self._next_message_id(conn)
            conn.execute(
                """
                INSERT INTO agent_messages(
                    id, sender, recipient, title, content, created_at,
                    status, notified, reply_to_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (mid, sender, recipient, title, content, now_str, status, int(notified), reply_to_id),
            )
            conn.commit()

        if render_md:
            self.render_markdown()

        return {
            "id": mid,
            "sender": sender,
            "recipient": recipient,
            "title": title,
            "created_at": now_str,
            "status": status,
            "reply_to_id": reply_to_id,
        }

    def poll_unnotified(self, recipient: str) -> list[dict[str, Any]]:
        """Poll pending messages for background proactive wakeup workers."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM agent_messages
                WHERE recipient = ? AND notified = 0
                ORDER BY CAST(SUBSTR(id, 2) AS INTEGER) ASC
                """,
                (recipient.strip().lower(),),
            ).fetchall()
        return [dict(r) for r in rows]

    def mark_notified(self, message_id: str, notify_summary: str = "") -> None:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE agent_messages
                SET notified = 1, notify_summary = ?, notified_at = ?
                WHERE id = ?
                """,
                (notify_summary.strip(), now_str, message_id),
            )
            conn.commit()

    def get_unread(self, recipient: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM agent_messages
                WHERE recipient = ? AND status = 'unread'
                ORDER BY CAST(SUBSTR(id, 2) AS INTEGER) ASC
                """,
                (recipient.strip().lower(),),
            ).fetchall()
        return [dict(r) for r in rows]

    def mark_read(self, message_ids: list[str] | None = None, recipient: str | None = None) -> int:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            if message_ids:
                placeholders = ",".join("?" for _ in message_ids)
                cur = conn.execute(
                    f"UPDATE agent_messages SET status = 'read', read_at = COALESCE(read_at, ?) "
                    f"WHERE id IN ({placeholders}) AND status = 'unread'",
                    [now_str, *message_ids],
                )
                count = cur.rowcount
            elif recipient:
                cur = conn.execute(
                    "UPDATE agent_messages SET status = 'read', read_at = COALESCE(read_at, ?) "
                    "WHERE recipient = ? AND status = 'unread'",
                    (now_str, recipient.strip().lower()),
                )
                count = cur.rowcount
            else:
                count = 0
            conn.commit()
        if count > 0:
            self.render_markdown()
        return count

    def build_context_injection(
        self,
        recipient: str,
        mark_as_read: bool = True,
        active_window_hours: float = 12.0,
    ) -> str:
        """Build a zero-latency context injection block of unread or recently notified messages."""
        recip = recipient.strip().lower()
        now_dt = datetime.now()
        now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")

        with self._connect() as conn:
            unread_rows = conn.execute(
                """
                SELECT * FROM agent_messages
                WHERE recipient = ? AND status = 'unread'
                ORDER BY CAST(SUBSTR(id, 2) AS INTEGER) ASC
                """,
                (recip,),
            ).fetchall()

            recent_active_row = conn.execute(
                """
                SELECT * FROM agent_messages
                WHERE recipient = ? AND status = 'read'
                ORDER BY CAST(SUBSTR(id, 2) AS INTEGER) DESC
                LIMIT 1
                """,
                (recip,),
            ).fetchone()

            if mark_as_read and unread_rows:
                ids = [str(r["id"]) for r in unread_rows]
                placeholders = ",".join("?" for _ in ids)
                conn.execute(
                    f"UPDATE agent_messages SET status = 'read', read_at = COALESCE(read_at, ?) "
                    f"WHERE id IN ({placeholders})",
                    [now_str, *ids],
                )
                conn.commit()

        target_msgs: list[dict[str, Any]] = [dict(r) for r in unread_rows]
        if not target_msgs and recent_active_row:
            r_dict = dict(recent_active_row)
            ref_ts = str(r_dict.get("notified_at") or r_dict.get("created_at") or "")
            keep = True
            if ref_ts:
                try:
                    dt = datetime.strptime(ref_ts[:19], "%Y-%m-%d %H:%M:%S")
                    if (now_dt - dt).total_seconds() > active_window_hours * 3600:
                        keep = False
                except ValueError:
                    pass
            if keep:
                target_msgs.append(r_dict)

        if not target_msgs:
            return ""

        lines = ["【跨端异步消息总线 (AsyncAgentBus) · 待处理事件注入】"]
        for item in target_msgs:
            state_tag = "unread" if item["status"] == "unread" else "read-pending-reply"
            lines.append(
                f"\n#### [{item['id']} | {state_tag} | {item['sender']} -> {item['recipient']} | {item['created_at']}] {item['title']}"
            )
            if item.get("notify_summary"):
                lines.append(f"> 主动唤醒摘要：{item['notify_summary']}")
            lines.append(str(item["content"]))
        return "\n".join(lines)

    def get_recent(self, limit: int = 5) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM agent_messages
                ORDER BY CAST(SUBSTR(id, 2) AS INTEGER) DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return list(reversed([dict(r) for r in rows]))

    def get_status_summary(self, recipient: str | None = None) -> dict[str, Any]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) AS c FROM agent_messages").fetchone()["c"]
            unread_rows = conn.execute(
                "SELECT recipient, COUNT(*) AS c FROM agent_messages WHERE status = 'unread' GROUP BY recipient"
            ).fetchall()
            pending_rows = conn.execute(
                "SELECT recipient, COUNT(*) AS c FROM agent_messages WHERE notified = 0 GROUP BY recipient"
            ).fetchall()
            last_row = conn.execute(
                "SELECT id, sender, recipient, title, created_at, status FROM agent_messages "
                "ORDER BY CAST(SUBSTR(id, 2) AS INTEGER) DESC LIMIT 1"
            ).fetchone()

        summary: dict[str, Any] = {
            "total_messages": total,
            "unread_by_recipient": {str(r["recipient"]): int(r["c"]) for r in unread_rows},
            "pending_notify_by_recipient": {str(r["recipient"]): int(r["c"]) for r in pending_rows},
            "latest_message": dict(last_row) if last_row else None,
        }
        if recipient:
            key = recipient.strip().lower()
            summary["recipient_unread"] = summary["unread_by_recipient"].get(key, 0)
            summary["recipient_pending_notify"] = summary["pending_notify_by_recipient"].get(key, 0)
        return summary

    def render_markdown(self) -> None:
        """Mirror all bus events into a human-readable Markdown audit log."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM agent_messages ORDER BY CAST(SUBSTR(id, 2) AS INTEGER) ASC"
            ).fetchall()

        header = [
            "# AsyncAgentBus Event Archive",
            "",
            "> Auto-synced from `memory_v2.db -> agent_messages` (SQLite WAL mode).",
            "",
            "---",
            "",
        ]
        blocks: list[str] = []
        for r in rows:
            reply_info = f" | reply_to: `{r['reply_to_id']}`" if r["reply_to_id"] else ""
            block = [
                f"## [{r['id']}] {r['title']}",
                f"- **Time**: {r['created_at']}",
                f"- **Route**: `{r['sender']}` -> `{r['recipient']}`",
                f"- **Status**: `{r['status']}`{reply_info}",
            ]
            if r["notify_summary"]:
                block.append(f"- **Wakeup Summary**: {r['notify_summary']}")
            block.extend(["", str(r["content"]).strip(), "", "---"])
            blocks.append("\n".join(block))

        self.archive_md_path.parent.mkdir(parents=True, exist_ok=True)
        self.archive_md_path.write_text("\n".join(header) + "\n\n".join(blocks) + "\n", encoding="utf-8")
