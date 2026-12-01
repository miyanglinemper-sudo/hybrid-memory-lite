"""Hybrid Memory v2 Engine (L1 Structured Slot Facts + L2 SQLite FTS5 Episodes + Bidirectional Markdown Sync)

Core engineering design:
1. Synonym/hypernym `search_tags` on both `facts` and `episodes`, indexed in SQLite FTS5 with CJK bi-gram + word tokenization.
2. Normalized `bm25()` scoring: `raw = -bm25`, `norm_match = raw / (raw + 5.0)`, combined with importance, 30-day exponential recency decay, and entity/tag hit bonus.
3. `topic_key` anti-drift guardrail: 2/3-segment dot notation normalization, active catalog prompt injection, and suffix/similarity slot reuse.
4. Pinned L1 slot cap & LRU rotation (`last_hit_at`): `core_facts` + `interaction_rules` (>=4★) 100% pinned; `user_profile` + `agent_persona` (>=4★) capped at Top 20 by `(importance DESC, last_hit_at DESC)`, with overflow entering dynamic recall and rotating back upon hit.
5. `facts.md` Read-Before-Write mtime lock & fault-tolerant bare-text parser.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Iterator

VALID_CATEGORIES = (
    "core_facts",
    "user_profile",
    "agent_persona",
    "interaction_rules",
    "project_state",
)

# ---------------------------------------------------------------------- Anti-Entropy RSI (P0): Supersede DSL
# Line grammar (backward compatible; legacy `<!-- tags: a, b -->` is the single-kv special case):
#   - [F075 | core.agent.naming | ★5] 内容 <!-- tags: a, b; supersedes: F047, F051; revive: F010; since: 2026-11-03 -->
FACT_LINE_RE = re.compile(
    r"^[-*]\s*\[\s*(F\d+)\s*\|\s*([^|\]]+?)\s*\|\s*★?(\d)\s*\]\s*(.+?)"
    r"(?:\s*<!--\s*((?:tags|supersedes|revive|since)\s*:.*?)\s*-->)?\s*$"
)
_META_KV_RE = re.compile(r"\s*(tags|supersedes|revive|since)\s*:\s*(.*?)\s*", re.S)
_FACT_ID_RE = re.compile(r"F\d+")


def parse_fact_meta(raw: str | None) -> dict[str, Any]:
    """Parse the `;`-separated meta comment of a facts.md line."""
    out: dict[str, Any] = {"tags": "", "supersedes": [], "revive": [], "since": "", "unknown": []}
    for seg in (raw or "").split(";"):
        if not seg.strip():
            continue
        m = _META_KV_RE.fullmatch(seg)
        if not m:
            out["unknown"].append(seg.strip())
            continue
        key, val = m.group(1), m.group(2)
        if key in ("supersedes", "revive"):
            out[key] = list(dict.fromkeys(_FACT_ID_RE.findall(val.upper())))
        else:
            out[key] = val.strip()
    return out


def sanitize_tags(tags: str) -> str:
    """`;` is the meta separator, so it is forbidden inside tags."""
    return (tags or "").replace(";", "，").replace("；", "，").strip()


# ---------------------------------------------------------------------- Anti-Entropy RSI (P0): md lock
_LOCK_GUARD = threading.Lock()
_LOCK_STATE: dict[str, dict[str, Any]] = {}


def _acquire_file_lock(lock_path: Path, timeout: float) -> Any:
    try:
        fh = open(lock_path, "a+b")
    except OSError:
        return None
    try:
        fh.seek(0, os.SEEK_END)
        if fh.tell() == 0:
            fh.write(b"\0")
            fh.flush()
        fh.seek(0)
    except OSError:
        pass
    deadline = time.monotonic() + timeout
    while True:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fh
        except OSError:
            if time.monotonic() >= deadline:
                # Fail-open: never deadlock the host process because of a stale lock holder.
                return fh
            time.sleep(0.05)


def _release_file_lock(fh: Any) -> None:
    if fh is None:
        return
    try:
        fh.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    finally:
        try:
            fh.close()
        except OSError:
            pass


@contextmanager
def md_lock(root: Path, timeout: float = 5.0) -> Iterator[None]:
    """Reentrant (per thread) + inter-process (lock file) mutex guarding facts.md / L1 writes."""
    key = str(Path(root).resolve()).lower()
    with _LOCK_GUARD:
        st = _LOCK_STATE.setdefault(key, {"rlock": threading.RLock(), "depth": 0, "fh": None})
    st["rlock"].acquire()
    try:
        if st["depth"] == 0:
            st["fh"] = _acquire_file_lock(Path(root) / ".memory.lock", timeout)
        st["depth"] += 1
        try:
            yield
        finally:
            st["depth"] -= 1
            if st["depth"] == 0:
                _release_file_lock(st["fh"])
                st["fh"] = None
    finally:
        st["rlock"].release()

CATEGORY_PREFIX_MAP = {
    "core_facts": "core",
    "user_profile": "user",
    "agent_persona": "agent",
    "interaction_rules": "rule",
    "project_state": "project",
}

prefix_to_category = {v: k for k, v in CATEGORY_PREFIX_MAP.items()}

CATEGORY_HEADERS = {
    "core_facts": "## 1. 核心长期事实 (core_facts)",
    "user_profile": "## 2. 用户画像与偏好 (user_profile)",
    "agent_persona": "## 3. Agent 身份与长期设定 (agent_persona)",
    "interaction_rules": "## 4. 交互协议与边界约束 (interaction_rules)",
    "project_state": "## 5. 阶段性推进事项 (project_state)",
}

STOPWORDS = {
    "的", "了", "在", "是", "我", "你", "他", "她", "它", "们", "和", "与", "或",
    "及", "等", "把", "被", "让", "给", "对", "从", "向", "到", "于", "也", "都",
    "就", "还", "又", "再", "才", "只", "要", "会", "能", "可以", "需要", "希望",
    "觉得", "认为", "表示", "已经", "目前", "现在", "今天", "昨天", "明天", "时候",
    "一个", "一些", "这种", "那个", "这个", "什么", "怎么", "如何", "因为", "所以",
    "如果", "但是", "不过", "而且", "并且", "或者", "还是", "进行", "使用", "通过",
    "user", "agent", "assistant",
}


def cjk_tokenize(text: str) -> str:
    """Convert mixed Chinese/English text into space-separated tokens (CJK 2-grams + CJK chars + ASCII words) for SQLite FTS5."""
    if not text:
        return ""
    text_lower = text.lower()
    tokens: list[str] = []

    # 1. Extract ASCII words/numbers
    for m in re.finditer(r"[a-z0-9_.\-]+", text_lower):
        w = m.group(0).strip("._-")
        if w and len(w) >= 2:
            tokens.append(w)
            if "." in w:
                tokens.extend(p for p in w.split(".") if len(p) >= 2)

    # 2. Extract contiguous CJK runs -> generate 2-grams (and 1-grams for 2-char edge coverage)
    for m in re.finditer(r"[\u4e00-\u9fff]+", text_lower):
        chunk = m.group(0)
        n = len(chunk)
        if n == 1:
            if chunk not in STOPWORDS:
                tokens.append(chunk)
        else:
            for i in range(n - 1):
                bg = chunk[i : i + 2]
                if bg not in STOPWORDS:
                    tokens.append(bg)
            for i in range(n - 2):
                tg = chunk[i : i + 3]
                tokens.append(tg)

    return " ".join(tokens)


def extract_query_terms(query: str) -> list[str]:
    """Extract clean FTS5 search terms from a natural language query."""
    if not query:
        return []
    q_lower = query.lower()
    terms: list[str] = []

    for m in re.finditer(r"[a-z0-9_]+", q_lower):
        w = m.group(0)
        if len(w) >= 2 and w not in STOPWORDS:
            terms.append(w)

    for m in re.finditer(r"[\u4e00-\u9fff]+", q_lower):
        chunk = m.group(0)
        # Strip common filler characters inside chunk
        sub_chunks = re.split(r"[的了在是我你他她它们和与或把被让给对从向到也都很就还又再才只吗呢吧啊呀哦]+", chunk)
        for sc in sub_chunks:
            if len(sc) == 2 and sc not in STOPWORDS:
                terms.append(sc)
            elif len(sc) >= 3:
                for i in range(len(sc) - 1):
                    bg = sc[i : i + 2]
                    if bg not in STOPWORDS:
                        terms.append(bg)

    # Deduplicate preserving order
    seen = set()
    out = []
    for t in terms:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out[:24]


def auto_generate_tags(content: str, topic_key: str = "") -> str:
    """Generate fallback search tags when none are explicitly provided."""
    tags: list[str] = []
    if topic_key:
        parts = [p for p in topic_key.lower().split(".") if p not in ("core", "user", "agent", "rule", "project", "manual", "custom")]
        tags.extend(parts)

    keyword_synonyms = [
        (r"gpu|显存|显卡|cuda|vram|硬件", ["GPU", "显存", "硬件配置", "算力", "端侧部署"]),
        (r"token|上下文|context|压缩|膨胀|成本", ["Token成本", "上下文治理", "压缩", "防膨胀"]),
        (r"sqlite|fts5|bm25|向量|检索|记忆|rag", ["混合检索", "SQLite", "FTS5", "BM25", "RAG", "长期记忆"]),
        (r"tts|语音|音频|asr|whisper", ["语音", "TTS", "ASR", "音频处理"]),
        (r"api|路由|模型|llm|gemini|deepseek|openai", ["大模型", "API路由", "LLM", "多模型"]),
        (r"bus|消息|跨端|异步|同步|事件", ["跨端通信", "异步总线", "事件同步", "协同"]),
        (r"tool|插件|skill|沙盒|cli", ["ToolUse", "Skill插件", "沙盒调度", "CLI"]),
        (r"linux|docker|部署|端口|网络|socket", ["部署", "Linux", "网络服务", "运维"]),
    ]
    c_lower = content.lower()
    for pat, syns in keyword_synonyms:
        if re.search(pat, c_lower):
            for s in syns:
                if s not in tags:
                    tags.append(s)

    if not tags:
        terms = extract_query_terms(content)
        tags.extend(terms[:5])

    return ", ".join(tags[:8])


class HybridMemoryEngine:
    """SQLite FTS5 + Structured Slot L1 + Bidirectional Markdown Mirror Engine."""

    def __init__(self, memory_root: str | Path) -> None:
        self.root = Path(memory_root)
        self.db_path = self.root / "memory_v2.db"
        self.facts_md_path = self.root / "facts.md"
        self.diary_dir = self.root / "diary"
        self.root.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    topic_key TEXT NOT NULL,
                    content TEXT NOT NULL,
                    search_tags TEXT NOT NULL DEFAULT '',
                    importance INTEGER NOT NULL DEFAULT 4,
                    status TEXT NOT NULL DEFAULT 'active',
                    valid_from TEXT NOT NULL,
                    valid_to TEXT,
                    superseded_by TEXT,
                    last_hit_at TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'chat'
                );

                CREATE INDEX IF NOT EXISTS idx_facts_status_cat ON facts(status, category);
                CREATE INDEX IF NOT EXISTS idx_facts_topic ON facts(topic_key, status);

                CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
                    id UNINDEXED,
                    topic_tokens,
                    content_tokens,
                    tag_tokens
                );

                CREATE TABLE IF NOT EXISTS episodes (
                    id TEXT PRIMARY KEY,
                    date_str TEXT NOT NULL,
                    time_str TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'diary',
                    summary TEXT NOT NULL,
                    search_tags TEXT NOT NULL DEFAULT '',
                    importance INTEGER NOT NULL DEFAULT 3,
                    source TEXT NOT NULL DEFAULT 'diary'
                );

                CREATE INDEX IF NOT EXISTS idx_episodes_date ON episodes(date_str DESC, time_str DESC);

                CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
                    id UNINDEXED,
                    summary_tokens,
                    tag_tokens
                );

                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            self._migrate_anti_entropy(conn)

    def _migrate_anti_entropy(self, conn: sqlite3.Connection) -> None:
        """Idempotent P0 migration: lineage edges, episode masking, single-active-slot constraint."""
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS fact_lineage (
                old_id TEXT NOT NULL,
                new_id TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT 'explicit',
                created_at TEXT NOT NULL,
                PRIMARY KEY (old_id, new_id)
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_lineage_new ON fact_lineage(new_id)")
        conn.execute(
            """
            INSERT OR IGNORE INTO fact_lineage(old_id, new_id, reason, created_at)
            SELECT id, superseded_by, 'upsert', COALESCE(valid_to, last_hit_at)
            FROM facts WHERE status = 'superseded' AND superseded_by IS NOT NULL AND superseded_by != ''
            """
        )

        ep_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(episodes)").fetchall()}
        if "status" not in ep_cols:
            conn.execute("ALTER TABLE episodes ADD COLUMN status TEXT NOT NULL DEFAULT 'active'")
        if "stale_by" not in ep_cols:
            conn.execute("ALTER TABLE episodes ADD COLUMN stale_by TEXT")

        dups = conn.execute(
            "SELECT topic_key FROM facts WHERE status = 'active' GROUP BY topic_key HAVING COUNT(*) > 1"
        ).fetchall()
        if dups:
            # Never break engine init on legacy data; `lint` reports this until resolved.
            self._set_meta(conn, "ux_active_topic_pending", ",".join(str(r["topic_key"]) for r in dups))
        else:
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS ux_active_topic ON facts(topic_key) WHERE status = 'active'"
            )
            conn.execute("DELETE FROM meta WHERE key = 'ux_active_topic_pending'")
        conn.commit()

    # ------------------------------------------------------------------ Meta helpers
    def _get_meta(self, conn: sqlite3.Connection, key: str, default: str = "") -> str:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else default

    def _set_meta(self, conn: sqlite3.Connection, key: str, value: str) -> None:
        conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, str(value)),
        )

    def _next_fact_id(self, conn: sqlite3.Connection) -> str:
        rows = conn.execute("SELECT id FROM facts WHERE id GLOB 'F[0-9]*'").fetchall()
        max_n = 0
        for r in rows:
            m = re.match(r"^F(\d+)$", str(r["id"]))
            if m:
                max_n = max(max_n, int(m.group(1)))
        return f"F{max_n + 1:03d}"

    def _next_episode_id(self, conn: sqlite3.Connection) -> str:
        rows = conn.execute("SELECT id FROM episodes WHERE id GLOB 'E[0-9]*'").fetchall()
        max_n = 0
        for r in rows:
            m = re.match(r"^E(\d+)$", str(r["id"]))
            if m:
                max_n = max(max_n, int(m.group(1)))
        return f"E{max_n + 1:03d}"

    # ------------------------------------------------------------------ Topic Key Guardrail (Patch 3)
    @staticmethod
    def normalize_category(category: str, topic_key: str = "") -> str:
        cat = (category or "").strip().lower()
        if cat in VALID_CATEGORIES:
            return cat
        # Infer from topic_key prefix if possible
        if topic_key and "." in topic_key:
            pref = topic_key.strip().lower().split(".")[0]
            if pref in prefix_to_category:
                return prefix_to_category[pref]
        alias_map = {
            "core": "core_facts",
            "fact": "core_facts",
            "user": "user_profile",
            "profile": "user_profile",
            "preference": "user_profile",
            "persona": "agent_persona",
            "self": "agent_persona",
            "agent": "agent_persona",
            "rule": "interaction_rules",
            "rules": "interaction_rules",
            "boundary": "interaction_rules",
            "project": "project_state",
            "task": "project_state",
        }
        return alias_map.get(cat, "user_profile")

    @classmethod
    def normalize_topic_key(cls, category: str, raw_key: str, fallback_seq: str = "item") -> str:
        cat = cls.normalize_category(category, raw_key)
        expected_prefix = CATEGORY_PREFIX_MAP[cat]

        cleaned = re.sub(r"[^a-z0-9_.]", "_", (raw_key or "").strip().lower())
        cleaned = re.sub(r"_+", "_", cleaned).strip("._")
        parts = [p.strip("_") for p in cleaned.split(".") if p.strip("_")]

        if not parts:
            return f"{expected_prefix}.general.{fallback_seq.lower()}"

        # Fix first segment to match category prefix
        if parts[0] in prefix_to_category:
            parts[0] = expected_prefix
        else:
            parts.insert(0, expected_prefix)

        if len(parts) == 1:
            parts.extend(["general", fallback_seq.lower()])
        elif len(parts) == 2:
            parts.append(parts[1])
            parts[1] = "general"
        elif len(parts) > 3:
            parts = [parts[0], parts[1], "_".join(parts[2:])]

        return ".".join(parts)

    def _find_matching_active_slot(
        self,
        conn: sqlite3.Connection,
        category: str,
        topic_key: str,
        content: str,
        search_tags: str,
    ) -> sqlite3.Row | None:
        """Check if an active fact in the same category should be superseded (Patch 3 anti-drift)."""
        # 1. Exact topic_key match (across all categories just in case)
        exact = conn.execute(
            "SELECT * FROM facts WHERE topic_key = ? AND status = 'active' ORDER BY id DESC LIMIT 1",
            (topic_key,),
        ).fetchone()
        if exact:
            return exact

        # 2. Check within the same category for identical 3rd-segment suffix or high token overlap
        candidates = conn.execute(
            "SELECT * FROM facts WHERE category = ? AND status = 'active'",
            (category,),
        ).fetchall()
        if not candidates:
            return None

        target_parts = topic_key.split(".")
        target_leaf = target_parts[-1] if target_parts else ""
        generic_leaves = {"item", "general", "default", "fact", "note", "rule", "pref"}

        new_tokens = set(cjk_tokenize(f"{content} {search_tags}").split())

        best_row = None
        best_sim = 0.0
        for row in candidates:
            row_key = str(row["topic_key"])
            row_parts = row_key.split(".")
            row_leaf = row_parts[-1] if row_parts else ""

            # If leaf segment is specific (not generic) and matches exactly within the same sub_domain
            if (
                target_leaf not in generic_leaves
                and len(target_leaf) >= 3
                and not target_leaf.startswith("f0")
                and row_leaf == target_leaf
                and len(row_parts) >= 2
                and len(target_parts) >= 2
                and row_parts[1] == target_parts[1]
            ):
                return row

            # Compute content+tags token similarity
            old_tokens = set(cjk_tokenize(f"{row['content']} {row['search_tags']}").split())
            if new_tokens and old_tokens:
                inter = len(new_tokens & old_tokens)
                union = len(new_tokens | old_tokens)
                sim = inter / union if union else 0.0
                if sim > best_sim:
                    best_sim = sim
                    best_row = row

        if best_sim >= 0.68 and best_row is not None:
            return best_row
        return None

    # ------------------------------------------------------------------ FTS Index Maintenance
    def _rebuild_fts_conn(self, conn: sqlite3.Connection) -> None:
        conn.execute("DELETE FROM facts_fts")
        active_facts = conn.execute(
            "SELECT id, topic_key, content, search_tags FROM facts WHERE status = 'active'"
        ).fetchall()
        for r in active_facts:
            conn.execute(
                "INSERT INTO facts_fts(id, topic_tokens, content_tokens, tag_tokens) VALUES (?, ?, ?, ?)",
                (
                    r["id"],
                    cjk_tokenize(str(r["topic_key"]).replace(".", " ")),
                    cjk_tokenize(str(r["content"])),
                    cjk_tokenize(str(r["search_tags"])),
                ),
            )

        conn.execute("DELETE FROM episodes_fts")
        all_eps = conn.execute(
            "SELECT id, summary, search_tags FROM episodes WHERE status = 'active'"
        ).fetchall()
        for r in all_eps:
            conn.execute(
                "INSERT INTO episodes_fts(id, summary_tokens, tag_tokens) VALUES (?, ?, ?)",
                (
                    r["id"],
                    cjk_tokenize(str(r["summary"])),
                    cjk_tokenize(str(r["search_tags"])),
                ),
            )

    # ------------------------------------------------------------------ Markdown Bidirectional Sync (Patch 5 + Anti-Entropy P0)
    def sync_from_markdown_if_needed(self) -> bool:
        """Read-Before-Write check: if facts.md was edited externally by a human or IDE, parse changes into SQLite first.

        Anti-Entropy P0 state machine (single transaction, fixed order):
          Pass 1  parse every line (no writes);
          Pass 2  validate `supersedes` edges (exists / no self-loop / no cycle / not already applied),
                  block silent resurrection of superseded rows, auto-resolve topic collisions;
          Pass 3  apply supersede -> archive removed -> activate/insert (order avoids ux_active_topic clashes).
        """
        if not self.facts_md_path.exists():
            return False
        with md_lock(self.root):
            return self._sync_from_markdown_locked()

    def _sync_from_markdown_locked(self) -> bool:
        try:
            current_mtime_ns = str(self.facts_md_path.stat().st_mtime_ns)
        except OSError:
            return False

        report: list[str] = []
        needs_rerender = False

        with self._connect() as conn:
            last_mtime_ns = self._get_meta(conn, "facts_md_mtime_ns", "")
            if not last_mtime_ns:
                return False
            if current_mtime_ns == last_mtime_ns:
                return False

            # File was modified externally! Parse it fault-tolerantly
            raw_md = self.facts_md_path.read_text(encoding="utf-8-sig")
            now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            now_date = now_iso[:10]

            # ---------------- Pass 1: parse (no DB writes)
            current_cat = "user_profile"
            entries: list[dict[str, Any]] = []
            bare_lines: list[tuple[str, str]] = []
            for raw_line in raw_md.splitlines():
                line = raw_line.strip()
                if not line or line.startswith("# ") or line.startswith(">"):
                    continue

                if line.startswith("##"):
                    low_h = line.lower()
                    if "core" in low_h or "核心" in low_h:
                        current_cat = "core_facts"
                    elif "persona" in low_h or "agent" in low_h or "身份" in low_h:
                        current_cat = "agent_persona"
                    elif "rule" in low_h or "协议" in low_h or "边界" in low_h or "约束" in low_h:
                        current_cat = "interaction_rules"
                    elif "project" in low_h or "阶段" in low_h or "推进" in low_h:
                        current_cat = "project_state"
                    else:
                        current_cat = "user_profile"
                    continue

                if not (line.startswith("-") or line.startswith("*")):
                    continue

                m = FACT_LINE_RE.match(line)
                if m:
                    fid = m.group(1).strip().upper()
                    tkey = m.group(2).strip()
                    meta = parse_fact_meta(m.group(5))
                    if meta["unknown"]:
                        report.append(f"{fid}: 忽略未知 meta 段 {meta['unknown']}")
                    norm_cat = self.normalize_category(current_cat, tkey)
                    entries.append({
                        "fid": fid,
                        "cat": norm_cat,
                        "key": self.normalize_topic_key(norm_cat, tkey, fid),
                        "imp": max(1, min(5, int(m.group(3)))),
                        "content": m.group(4).strip(),
                        "tags": sanitize_tags(meta["tags"]),
                        "meta": meta,
                    })
                else:
                    # Bare-text fault-tolerant line added manually! e.g. "- User prefers concise technical answers"
                    bare_text = re.sub(r"^[-*]\s*(?:\*\*\[?[\d\-:]+\]?\*\*\s*)?", "", line).strip()
                    bare_text = re.sub(r"\s*<!--.*?-->\s*$", "", bare_text).strip()
                    if bare_text:
                        bare_lines.append((current_cat, bare_text))

            md_ids = {e["fid"] for e in entries}
            db_rows = {str(r["id"]): r for r in conn.execute("SELECT * FROM facts").fetchall()}
            applied_edges = {
                (str(r["old_id"]), str(r["new_id"]))
                for r in conn.execute("SELECT old_id, new_id FROM fact_lineage").fetchall()
            }

            # ---------------- Pass 2: validate edges
            revive_ids: set[str] = set()
            for e in entries:
                revive_ids.update(e["meta"]["revive"])

            edges: list[tuple[str, str, str, str]] = []  # (old, new, reason, valid_to)
            for e in entries:
                new_id = e["fid"]
                for old_id in e["meta"]["supersedes"]:
                    if (old_id, new_id) in applied_edges:
                        continue  # already applied in an earlier sync; persistent kv must not re-fire
                    if old_id in revive_ids:
                        report.append(f"{new_id}->{old_id}: 同一次同步中 revive 优先，忽略该废止边")
                        continue
                    if old_id == new_id:
                        report.append(f"{new_id}: 拒绝自废止")
                        continue
                    if old_id not in db_rows and old_id not in md_ids:
                        report.append(f"{new_id}->{old_id}: 目标不存在，忽略")
                        continue
                    if self._creates_cycle(conn, old_id, new_id):
                        report.append(f"{new_id}->{old_id}: 会形成废止环，拒绝")
                        continue
                    edges.append((old_id, new_id, "explicit", e["meta"]["since"] or now_date))

            targets = {o for o, _, _, _ in edges}
            blocked: set[str] = set()
            for e in entries:
                row = db_rows.get(e["fid"])
                if (
                    row is not None
                    and str(row["status"]) == "superseded"
                    and e["fid"] not in revive_ids
                    and e["fid"] not in targets
                ):
                    blocked.add(e["fid"])
                    report.append(
                        f"{e['fid']}: 已被 {row['superseded_by'] or '?'} 取代，拦截隐式复活（如需恢复请写 `revive: {e['fid']}`）"
                    )

            # Topic collisions inside the md (two live lines on one slot): larger numeric id wins.
            by_key: dict[str, list[str]] = {}
            for e in entries:
                if e["fid"] in targets or e["fid"] in blocked:
                    continue
                by_key.setdefault(e["key"], []).append(e["fid"])
            for key, fids in by_key.items():
                if len(fids) < 2:
                    continue
                fids_sorted = sorted(fids, key=lambda x: int(x[1:]))
                winner = fids_sorted[-1]
                for loser in fids_sorted[:-1]:
                    if self._creates_cycle(conn, loser, winner):
                        continue
                    edges.append((loser, winner, "topic_collision", now_date))
                    targets.add(loser)
                    report.append(f"{loser}->{winner}: 槽位 `{key}` 冲突，按新编号胜出自动废止")

            # ---------------- Pass 3a: apply supersede edges first
            for old_id, new_id, reason, v_to in edges:
                conn.execute(
                    "UPDATE facts SET status = 'superseded', valid_to = ?, superseded_by = ? WHERE id = ?",
                    (v_to, new_id, old_id),
                )
                conn.execute(
                    "INSERT OR IGNORE INTO fact_lineage(old_id, new_id, reason, created_at) VALUES (?, ?, ?, ?)",
                    (old_id, new_id, reason, now_iso),
                )
                needs_rerender = True

            # ---------------- Pass 3b: archive active rows manually deleted from facts.md
            if entries or bare_lines:
                for r in conn.execute("SELECT id FROM facts WHERE status = 'active'").fetchall():
                    rid = str(r["id"])
                    if rid not in md_ids and rid not in targets:
                        conn.execute(
                            "UPDATE facts SET status = 'archived', valid_to = ? WHERE id = ?",
                            (now_date, rid),
                        )

            # ---------------- Pass 3c: activate / insert surviving lines
            for e in entries:
                fid = e["fid"]
                if fid in targets:
                    continue
                if fid in blocked:
                    needs_rerender = True
                    continue
                existing = conn.execute("SELECT * FROM facts WHERE id = ?", (fid,)).fetchone()
                tags = e["tags"]
                if not tags:
                    tags = existing["search_tags"] if existing and existing["search_tags"] else auto_generate_tags(e["content"], e["key"])
                try:
                    if existing is None:
                        conn.execute(
                            """
                            INSERT INTO facts(id, category, topic_key, content, search_tags, importance, status, valid_from, last_hit_at, source)
                            VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?, 'markdown_manual')
                            """,
                            (fid, e["cat"], e["key"], e["content"], tags, e["imp"], e["meta"]["since"] or now_date, now_iso),
                        )
                        needs_rerender = True
                    else:
                        reviving = str(existing["status"]) == "superseded" and fid in revive_ids
                        if (
                            existing["content"] != e["content"]
                            or existing["topic_key"] != e["key"]
                            or int(existing["importance"]) != e["imp"]
                            or existing["category"] != e["cat"]
                            or existing["status"] != "active"
                            or (tags and existing["search_tags"] != tags)
                        ):
                            conn.execute(
                                """
                                UPDATE facts
                                SET category = ?, topic_key = ?, content = ?, search_tags = ?, importance = ?,
                                    status = 'active', valid_to = NULL, superseded_by = NULL, last_hit_at = ?
                                WHERE id = ?
                                """,
                                (e["cat"], e["key"], e["content"], tags, e["imp"], now_iso, fid),
                            )
                        if reviving:
                            conn.execute("DELETE FROM fact_lineage WHERE old_id = ?", (fid,))
                            report.append(f"{fid}: 已按 revive 显式恢复")
                            needs_rerender = True
                except sqlite3.IntegrityError:
                    report.append(f"{fid}: 槽位 `{e['key']}` 已有其他活跃事实，未激活（请用 supersedes 声明替代关系）")
                    needs_rerender = True

            for cat, bare_text in bare_lines:
                new_id = self._next_fact_id(conn)
                norm_key = self.normalize_topic_key(cat, f"{CATEGORY_PREFIX_MAP[cat]}.manual.{new_id.lower()}", new_id)
                conn.execute(
                    """
                    INSERT INTO facts(id, category, topic_key, content, search_tags, importance, status, valid_from, last_hit_at, source)
                    VALUES (?, ?, ?, ?, ?, 4, 'active', ?, ?, 'markdown_manual')
                    """,
                    (new_id, cat, norm_key, bare_text, auto_generate_tags(bare_text, norm_key), now_date, now_iso),
                )
                needs_rerender = True

            self._set_meta(
                conn,
                "last_sync_report_json",
                json.dumps({"timestamp": now_iso, "items": report}, ensure_ascii=False),
            )
            self._rebuild_fts_conn(conn)
            conn.commit()

        # Re-render facts.md if bare lines were upgraded / edges applied / resurrection blocked, else normalize mtime
        if needs_rerender:
            self.render_markdown()
        else:
            with self._connect() as conn:
                try:
                    self._set_meta(conn, "facts_md_mtime_ns", str(self.facts_md_path.stat().st_mtime_ns))
                    conn.commit()
                except OSError:
                    pass
        return True

    def render_markdown(self) -> None:
        """Render all active L1 facts cleanly into facts.md grouped by the 5 categories (atomic write, I4)."""
        with md_lock(self.root), self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM facts WHERE status = 'active' ORDER BY importance DESC, id ASC"
            ).fetchall()
            # Explicit lineage stays visible on the successor line (cheap, and tells the reader a setting evolved).
            sup_map: dict[str, list[str]] = {}
            for r in conn.execute(
                """
                SELECT l.new_id, l.old_id FROM fact_lineage l
                JOIN facts o ON o.id = l.old_id
                WHERE l.reason = 'explicit' AND o.status = 'superseded'
                ORDER BY l.old_id
                """
            ).fetchall():
                sup_map.setdefault(str(r["new_id"]), []).append(str(r["old_id"]))

            grouped: dict[str, list[sqlite3.Row]] = {c: [] for c in VALID_CATEGORIES}
            for r in rows:
                cat = r["category"] if r["category"] in grouped else "user_profile"
                grouped[cat].append(r)

            lines = [
                "# Structured Long-Term Memory Fact Store (Hybrid Memory v2)",
                "",
                "> 本文件与 `memory_v2.db` 实时双向同步，可直接用记事本/IDE编辑或删减。",
                "> 容错支持：在任意分类标题下直接手写 `- 任意新事实`（无需写编号与标签），系统下次读取时会自动分配 ID、Topic 与同义词标签并补齐标准格式。",
                "> 设定替代：在新条目注释里写 `<!-- tags: ...; supersedes: F047 -->`，旧条目会被标记为已取代并移出本文件（历史可用 CLI `lineage` / `search --history` 查询）。",
                "",
            ]

            for cat in VALID_CATEGORIES:
                lines.append(CATEGORY_HEADERS[cat])
                items = grouped.get(cat) or []
                if not items:
                    lines.append("<!-- 暂无条目 -->")
                else:
                    for item in items:
                        fid = str(item["id"])
                        tkey = item["topic_key"]
                        imp = int(item["importance"])
                        content = str(item["content"]).strip()
                        meta_parts: list[str] = []
                        tags = sanitize_tags(str(item["search_tags"] or ""))
                        if tags:
                            meta_parts.append(f"tags: {tags}")
                        if fid in sup_map:
                            meta_parts.append(f"supersedes: {', '.join(sup_map[fid])}")
                        meta_suffix = f" <!-- {'; '.join(meta_parts)} -->" if meta_parts else ""
                        lines.append(f"- [{fid} | {tkey} | ★{imp}] {content}{meta_suffix}")
                lines.append("")

            md_text = "\n".join(lines).rstrip() + "\n"
            tmp_path = self.facts_md_path.with_name(self.facts_md_path.name + ".tmp")
            try:
                tmp_path.write_text(md_text, encoding="utf-8")
                os.replace(tmp_path, self.facts_md_path)
            except OSError:
                # e.g. file held open by an editor on Windows: fall back to in-place write
                self.facts_md_path.write_text(md_text, encoding="utf-8")
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            try:
                mtime_ns = str(self.facts_md_path.stat().st_mtime_ns)
                self._set_meta(conn, "facts_md_mtime_ns", mtime_ns)
                conn.commit()
            except OSError:
                pass

    # ------------------------------------------------------------------ Lineage helpers (Anti-Entropy P0/P1)
    @staticmethod
    def _creates_cycle(conn: sqlite3.Connection, old_id: str, new_id: str) -> bool:
        """Adding edge old->new closes a cycle iff old is already reachable from new."""
        if old_id == new_id:
            return True
        row = conn.execute(
            """
            WITH RECURSIVE reach(x) AS (
                SELECT ?
                UNION
                SELECT l.new_id FROM fact_lineage l JOIN reach ON l.old_id = reach.x
            )
            SELECT 1 FROM reach WHERE x = ? LIMIT 1
            """,
            (new_id, old_id),
        ).fetchone()
        return row is not None

    def resolve_head(self, fact_id: str) -> list[str]:
        """Follow successor edges from `fact_id`; returns the chain ending at the current head."""
        chain = [fact_id.upper()]
        with self._connect() as conn:
            seen = set(chain)
            while True:
                nxt = conn.execute(
                    """
                    SELECT l.new_id FROM fact_lineage l JOIN facts f ON f.id = l.new_id
                    WHERE l.old_id = ? ORDER BY CASE f.status WHEN 'active' THEN 0 ELSE 1 END, l.new_id DESC LIMIT 1
                    """,
                    (chain[-1],),
                ).fetchone()
                if not nxt or str(nxt["new_id"]) in seen:
                    return chain
                chain.append(str(nxt["new_id"]))
                seen.add(chain[-1])

    def supersede(self, old_id: str, new_id: str, reason: str = "explicit", mask_episodes: str = "") -> dict[str, Any]:
        """Manually link an old fact to a new fact as superseded, and optionally mask historical episodes."""
        old_id = old_id.strip().upper()
        new_id = new_id.strip().upper()
        if old_id == new_id:
            return {"action": "error", "reason": "self_supersede"}
        now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        today = now_iso[:10]
        with md_lock(self.root), self._connect() as conn:
            old_row = conn.execute("SELECT * FROM facts WHERE id = ?", (old_id,)).fetchone()
            new_row = conn.execute("SELECT * FROM facts WHERE id = ?", (new_id,)).fetchone()
            if not old_row:
                return {"action": "error", "reason": f"old fact {old_id} not found"}
            if not new_row:
                return {"action": "error", "reason": f"new fact {new_id} not found"}
            if self._creates_cycle(conn, old_id, new_id):
                return {"action": "error", "reason": "cycle_detected"}
            conn.execute(
                "UPDATE facts SET status = 'superseded', valid_to = ?, superseded_by = ? WHERE id = ?",
                (today, new_id, old_id),
            )
            conn.execute(
                "INSERT OR IGNORE INTO fact_lineage(old_id, new_id, reason, created_at) VALUES (?, ?, ?, ?)",
                (old_id, new_id, reason, now_iso),
            )
            masked_count = 0
            if mask_episodes:
                res = conn.execute(
                    "UPDATE episodes SET status = 'stale', stale_by = ? WHERE status = 'active' AND summary LIKE ? AND date_str <= ?",
                    (new_id, f"%{mask_episodes}%", today),
                )
                masked_count = res.rowcount
            self._rebuild_fts_conn(conn)
            conn.commit()
        self.render_markdown()
        return {"action": "superseded", "old_id": old_id, "new_id": new_id, "masked_episodes": masked_count}

    def revive_fact(self, fact_id: str) -> dict[str, Any]:
        """Revive a superseded fact back to active if its topic slot is not occupied."""
        fid = fact_id.strip().upper()
        now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with md_lock(self.root), self._connect() as conn:
            row = conn.execute("SELECT * FROM facts WHERE id = ?", (fid,)).fetchone()
            if not row:
                return {"action": "error", "reason": "not_found"}
            if row["status"] == "active":
                return {"action": "unchanged", "status": "already_active"}
            slot_occupied = conn.execute(
                "SELECT id FROM facts WHERE topic_key = ? AND status = 'active' AND id != ?",
                (row["topic_key"], fid),
            ).fetchone()
            if slot_occupied:
                return {"action": "error", "reason": f"slot {row['topic_key']} occupied by active fact {slot_occupied['id']}"}
            conn.execute(
                "UPDATE facts SET status = 'active', valid_to = NULL, superseded_by = NULL, last_hit_at = ? WHERE id = ?",
                (now_iso, fid),
            )
            conn.execute("DELETE FROM fact_lineage WHERE old_id = ?", (fid,))
            self._rebuild_fts_conn(conn)
            conn.commit()
        self.render_markdown()
        return {"action": "revived", "id": fid}

    def get_lineage(self, fact_id: str) -> dict[str, Any]:
        """Return the complete predecessor/successor chain for a fact."""
        fid = fact_id.strip().upper()
        with self._connect() as conn:
            fact = conn.execute("SELECT * FROM facts WHERE id = ?", (fid,)).fetchone()
            if not fact:
                return {"action": "not_found", "id": fid}
            chain = self.resolve_head(fid)
            predecessors = [
                str(r["old_id"]) for r in conn.execute(
                    "SELECT old_id FROM fact_lineage WHERE new_id = ? ORDER BY old_id", (fid,)
                ).fetchall()
            ]
            return {
                "id": fid,
                "status": fact["status"],
                "topic_key": fact["topic_key"],
                "content": fact["content"],
                "head": chain[-1],
                "chain": chain,
                "predecessors": predecessors,
            }

    def lint(self, drift_terms: list[str] | None = None) -> dict[str, Any]:
        """Run self-audit on invariants I1-I6, syntax, and setting drift terms."""
        self.sync_from_markdown_if_needed()
        issues: list[dict[str, str]] = []
        drift_terms = drift_terms or []
        with self._connect() as conn:
            active_ids = {str(r["id"]) for r in conn.execute("SELECT id FROM facts WHERE status = 'active'").fetchall()}
            fts_ids = {str(r["id"]) for r in conn.execute("SELECT id FROM facts_fts").fetchall()}
            if active_ids != fts_ids:
                issues.append({"level": "error", "code": "I1_FTS_MISMATCH", "msg": f"facts_fts mismatch: +{fts_ids - active_ids}, -{active_ids - fts_ids}"})

            dups = conn.execute("SELECT topic_key, COUNT(*) as c FROM facts WHERE status = 'active' GROUP BY topic_key HAVING c > 1").fetchall()
            for d in dups:
                issues.append({"level": "error", "code": "I2_SLOT_COLLISION", "msg": f"Topic {d['topic_key']} has {d['c']} active entries"})

            cycles = conn.execute("""
                WITH RECURSIVE reach(x, y) AS (
                    SELECT old_id, new_id FROM fact_lineage
                    UNION
                    SELECT reach.x, l.new_id FROM fact_lineage l JOIN reach ON l.old_id = reach.y
                )
                SELECT x, y FROM reach WHERE x = y
            """).fetchall()
            if cycles:
                issues.append({"level": "error", "code": "I3_CYCLE_DETECTED", "msg": f"Lineage cycles detected: {[dict(c) for c in cycles]}"})

            tag_issues = conn.execute("SELECT id, search_tags FROM facts WHERE search_tags LIKE '%;%'").fetchall()
            for t in tag_issues:
                issues.append({"level": "warning", "code": "SEMICOLON_IN_TAGS", "msg": f"{t['id']} has ';' in search_tags: {t['search_tags']}"})

            for term in drift_terms:
                drift_facts = conn.execute(
                    "SELECT id, content FROM facts WHERE status = 'active' AND content LIKE ?",
                    (f"%{term}%",),
                ).fetchall()
                for df in drift_facts:
                    issues.append({"level": "warning", "code": "SETTING_DRIFT_FACT", "msg": f"Active {df['id']} contains drift term '{term}': {df['content'][:50]}..."})

                drift_eps = conn.execute(
                    "SELECT id, date_str, summary FROM episodes WHERE status = 'active' AND summary LIKE ?",
                    (f"%{term}%",),
                ).fetchall()
                for de in drift_eps:
                    issues.append({"level": "warning", "code": "SETTING_DRIFT_EPISODE", "msg": f"Active episode {de['id']} ({de['date_str']}) contains drift term '{term}': {de['summary'][:50]}..."})

        return {"status": "clean" if not issues else "issues_found", "total_issues": len(issues), "issues": issues}

    # ------------------------------------------------------------------ Write Operations (L1 & L2)
    def upsert_fact(
        self,
        category: str,
        topic_key: str,
        content: str,
        importance: int = 4,
        search_tags: str = "",
        source: str = "chat",
        valid_from: str = "",
        supersedes: list[str] | str = "",
    ) -> dict[str, Any]:
        """Insert a new L1 fact or supersede an existing active slot with the same/matching topic_key."""
        self.sync_from_markdown_if_needed()

        content = (content or "").strip()
        if not content:
            return {"action": "skipped", "reason": "empty_content"}

        imp = max(1, min(5, int(importance or 4)))
        now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        v_from = valid_from or now_iso[:10]

        supersedes_list = [supersedes] if isinstance(supersedes, str) else list(supersedes)
        supersedes_list = [s.strip().upper() for s in supersedes_list if s.strip()]

        with md_lock(self.root), self._connect() as conn:
            # Handle explicit supersedes parameter
            for old_id in supersedes_list:
                conn.execute(
                    "UPDATE facts SET status = 'superseded', valid_to = ? WHERE id = ? AND status != 'superseded'",
                    (v_from, old_id),
                )
            next_id = self._next_fact_id(conn)
            norm_cat = self.normalize_category(category, topic_key)
            norm_key = self.normalize_topic_key(norm_cat, topic_key, next_id)

            if not search_tags:
                search_tags = auto_generate_tags(content, norm_key)

            existing = self._find_matching_active_slot(conn, norm_cat, norm_key, content, search_tags)
            superseded_id = None

            if existing is not None:
                # If content is virtually identical, just refresh last_hit_at and merge tags
                if str(existing["content"]).strip() == content:
                    conn.execute(
                        "UPDATE facts SET last_hit_at = ?, importance = MAX(importance, ?) WHERE id = ?",
                        (now_iso, imp, existing["id"]),
                    )
                    conn.commit()
                    return {
                        "action": "unchanged",
                        "id": existing["id"],
                        "topic_key": existing["topic_key"],
                        "content": content,
                    }

                # Supersede old version! Reuse its canonical topic_key to prevent drift
                superseded_id = str(existing["id"])
                norm_key = str(existing["topic_key"])
                norm_cat = str(existing["category"])
                conn.execute(
                    "UPDATE facts SET status = 'superseded', valid_to = ?, superseded_by = ? WHERE id = ?",
                    (v_from, next_id, superseded_id),
                )
                conn.execute(
                    "INSERT OR IGNORE INTO fact_lineage(old_id, new_id, reason, created_at) VALUES (?, ?, 'upsert', ?)",
                    (superseded_id, next_id, now_iso),
                )

            conn.execute(
                """
                INSERT INTO facts(id, category, topic_key, content, search_tags, importance, status, valid_from, last_hit_at, source)
                VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?, ?)
                """,
                (next_id, norm_cat, norm_key, content, search_tags, imp, v_from, now_iso, source),
            )
            for old_id in supersedes_list:
                conn.execute("UPDATE facts SET superseded_by = ? WHERE id = ?", (next_id, old_id))
                conn.execute(
                    "INSERT OR IGNORE INTO fact_lineage(old_id, new_id, reason, created_at) VALUES (?, ?, 'explicit', ?)",
                    (old_id, next_id, now_iso),
                )
            self._rebuild_fts_conn(conn)
            conn.commit()

        self.render_markdown()
        return {
            "action": "superseded" if superseded_id else "inserted",
            "id": next_id,
            "superseded_id": superseded_id,
            "category": norm_cat,
            "topic_key": norm_key,
            "importance": imp,
            "content": content,
            "search_tags": search_tags,
        }

    def forget_fact(self, target_id_or_key: str) -> dict[str, Any]:
        """Archive/forget an active fact by ID (F0xx) or topic_key."""
        self.sync_from_markdown_if_needed()
        target = (target_id_or_key or "").strip()
        if not target:
            return {"action": "error", "reason": "empty_target"}

        now_date = datetime.now().strftime("%Y-%m-%d")
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM facts WHERE status = 'active' AND (UPPER(id) = UPPER(?) OR LOWER(topic_key) = LOWER(?))",
                (target, target),
            ).fetchall()
            if not rows:
                return {"action": "not_found", "target": target}

            forgotten = []
            for r in rows:
                conn.execute(
                    "UPDATE facts SET status = 'archived', valid_to = ? WHERE id = ?",
                    (now_date, r["id"]),
                )
                forgotten.append({"id": r["id"], "topic_key": r["topic_key"], "content": r["content"]})

            self._rebuild_fts_conn(conn)
            conn.commit()

        self.render_markdown()
        return {"action": "forgotten", "items": forgotten}

    def add_episode(
        self,
        summary: str,
        search_tags: str = "",
        category: str = "diary",
        importance: int = 3,
        date_str: str = "",
        time_str: str = "",
        source: str = "diary",
        append_diary_md: bool = True,
    ) -> dict[str, Any]:
        """Add an episodic memory to L2 (`episodes` + `episodes_fts`) and optionally append to `diary/YYYY-MM-DD.md`."""
        summary = (summary or "").strip()
        if not summary:
            return {"action": "skipped"}

        now = datetime.now()
        d_str = date_str or now.strftime("%Y-%m-%d")
        t_str = time_str or now.strftime("%H:%M")
        created_at = f"{d_str} {t_str}:00" if len(t_str) == 5 else now.strftime("%Y-%m-%d %H:%M:%S")
        imp = max(1, min(5, int(importance or 3)))
        if not search_tags:
            search_tags = auto_generate_tags(summary)

        with self._connect() as conn:
            # Deduplicate identical summary on the same day
            dup = conn.execute(
                "SELECT id FROM episodes WHERE date_str = ? AND summary = ? LIMIT 1",
                (d_str, summary),
            ).fetchone()
            if dup:
                return {"action": "duplicate", "id": dup["id"]}

            eid = self._next_episode_id(conn)
            conn.execute(
                """
                INSERT INTO episodes(id, date_str, time_str, created_at, category, summary, search_tags, importance, source)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (eid, d_str, t_str, created_at, category, summary, search_tags, imp, source),
            )
            conn.execute(
                "INSERT INTO episodes_fts(id, summary_tokens, tag_tokens) VALUES (?, ?, ?)",
                (eid, cjk_tokenize(summary), cjk_tokenize(search_tags)),
            )
            conn.commit()

        if append_diary_md and category == "diary":
            try:
                self.diary_dir.mkdir(parents=True, exist_ok=True)
                day_file = self.diary_dir / f"{d_str}.md"
                if not day_file.exists():
                    day_file.write_text(f"# {d_str} Episode Digest\n\n", encoding="utf-8")
                existing_md = day_file.read_text(encoding="utf-8")
                if summary[:25] not in existing_md:
                    with day_file.open("a", encoding="utf-8") as f:
                        f.write(f"- **{t_str}** {summary}\n")
            except Exception:
                pass

        return {"action": "inserted", "id": eid, "date_str": d_str, "time_str": t_str}

    # ------------------------------------------------------------------ Retrieval & Reranking (Patches 2 & 4)
    def get_pinned_facts(self) -> tuple[list[dict[str, Any]], set[str]]:
        """Return Pinned L1 facts respecting Patch 4 slot cap:
        - `core_facts` + `interaction_rules` (active, >=4★): 100% pinned
        - `user_profile` + `agent_persona` (active, >=4★): Top 20 ordered by (importance DESC, last_hit_at DESC)
        """
        self.sync_from_markdown_if_needed()
        pinned: list[dict[str, Any]] = []
        pinned_ids: set[str] = set()

        with self._connect() as conn:
            # 1. Core facts & interaction rules (>=4★)
            core_rows = conn.execute(
                """
                SELECT * FROM facts
                WHERE status = 'active' AND category IN ('core_facts', 'interaction_rules') AND importance >= 4
                ORDER BY CASE category WHEN 'core_facts' THEN 0 ELSE 1 END, importance DESC, id ASC
                """
            ).fetchall()
            for r in core_rows:
                d = dict(r)
                pinned.append(d)
                pinned_ids.add(str(r["id"]))

            # 2. User profile & Agent persona (>=4★) capped at Top 20 with LRU rotation
            lru_rows = conn.execute(
                """
                SELECT * FROM facts
                WHERE status = 'active' AND category IN ('user_profile', 'agent_persona') AND importance >= 4
                ORDER BY importance DESC, last_hit_at DESC, id ASC
                LIMIT 20
                """
            ).fetchall()
            for r in lru_rows:
                d = dict(r)
                pinned.append(d)
                pinned_ids.add(str(r["id"]))

        return pinned, pinned_ids

    @staticmethod
    def _days_since(date_or_iso: str, now_dt: datetime) -> float:
        if not date_or_iso:
            return 7.0
        s = str(date_or_iso).strip()
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                dt = datetime.strptime(s[: len(fmt) + 2].strip(), fmt)
                return max(0.0, (now_dt - dt).total_seconds() / 86400.0)
            except ValueError:
                continue
        return 7.0

    @staticmethod
    def _compute_entity_hit(query_lower: str, search_tags: str, topic_key: str = "") -> tuple[float, list[str]]:
        hit_terms: list[str] = []
        if search_tags:
            for raw_tag in re.split(r"[,，;；\s]+", search_tags.lower()):
                t = raw_tag.strip()
                if len(t) >= 2 and t in query_lower:
                    hit_terms.append(t)
        if topic_key:
            for part in topic_key.lower().split("."):
                if len(part) >= 3 and part not in ("core", "user", "agent", "rule", "project", "general") and part in query_lower:
                    hit_terms.append(part)
        if hit_terms:
            return 1.0, hit_terms
        return 0.0, []

    def search_hybrid(
        self,
        query: str,
        exclude_fact_ids: set[str] | None = None,
        top_k: int = 5,
        update_hit_ts: bool = True,
    ) -> list[dict[str, Any]]:
        """Search unpinned active L1 facts + L2 episodes using SQLite FTS5 bm25() normalization & reranking (Patch 2)."""
        self.sync_from_markdown_if_needed()
        exclude_fact_ids = exclude_fact_ids or set()
        terms = extract_query_terms(query)
        if not terms:
            return []

        fts_expr = " OR ".join(f'"{t}"' for t in terms)
        query_lower = query.lower()
        now_dt = datetime.now()
        now_iso = now_dt.strftime("%Y-%m-%d %H:%M:%S")

        candidates: list[dict[str, Any]] = []

        with self._connect() as conn:
            # 1. Query unpinned active facts in facts_fts
            try:
                fact_matches = conn.execute(
                    """
                    SELECT f.*, bm25(facts_fts, 0.0, 1.5, 1.0, 2.0) AS bm25_val
                    FROM facts_fts
                    JOIN facts f ON f.id = facts_fts.id
                    WHERE facts_fts MATCH ? AND f.status = 'active'
                    """,
                    (fts_expr,),
                ).fetchall()
            except sqlite3.OperationalError:
                fact_matches = []

            for r in fact_matches:
                fid = str(r["id"])
                if fid in exclude_fact_ids:
                    continue
                raw_bm25 = max(0.0, -float(r["bm25_val"] or 0.0))
                norm_match = raw_bm25 / (raw_bm25 + 5.0)
                imp = int(r["importance"] or 3)
                imp_norm = imp / 5.0
                delta_days = self._days_since(str(r["valid_from"]), now_dt)
                recency = math.exp(-delta_days / 30.0)
                ent_hit, hit_words = self._compute_entity_hit(
                    query_lower, str(r["search_tags"]), str(r["topic_key"])
                )
                final_score = 1.0 * norm_match + 0.4 * imp_norm + 0.3 * recency + 0.5 * ent_hit

                candidates.append({
                    "layer": "L1_fact",
                    "id": fid,
                    "category": r["category"],
                    "topic_key": r["topic_key"],
                    "date_str": r["valid_from"],
                    "content": r["content"],
                    "search_tags": r["search_tags"],
                    "importance": imp,
                    "raw_bm25": round(raw_bm25, 3),
                    "norm_match": round(norm_match, 3),
                    "recency": round(recency, 3),
                    "entity_hit": ent_hit,
                    "hit_words": hit_words,
                    "final_score": round(final_score, 4),
                })

            # 2. Query L2 episodes in episodes_fts
            try:
                ep_matches = conn.execute(
                    """
                    SELECT e.*, bm25(episodes_fts, 0.0, 1.0, 2.0) AS bm25_val
                    FROM episodes_fts
                    JOIN episodes e ON e.id = episodes_fts.id
                    WHERE episodes_fts MATCH ?
                    """,
                    (fts_expr,),
                ).fetchall()
            except sqlite3.OperationalError:
                ep_matches = []

            for r in ep_matches:
                eid = str(r["id"])
                raw_bm25 = max(0.0, -float(r["bm25_val"] or 0.0))
                norm_match = raw_bm25 / (raw_bm25 + 5.0)
                imp = int(r["importance"] or 3)
                imp_norm = imp / 5.0
                delta_days = self._days_since(str(r["created_at"] or r["date_str"]), now_dt)
                recency = math.exp(-delta_days / 30.0)
                ent_hit, hit_words = self._compute_entity_hit(query_lower, str(r["search_tags"]), "")
                final_score = 1.0 * norm_match + 0.4 * imp_norm + 0.3 * recency + 0.5 * ent_hit

                candidates.append({
                    "layer": "L2_episode",
                    "id": eid,
                    "category": r["category"],
                    "topic_key": f"episode.{r['category']}",
                    "date_str": f"{r['date_str']} {r['time_str']}".strip(),
                    "content": r["summary"],
                    "search_tags": r["search_tags"],
                    "importance": imp,
                    "raw_bm25": round(raw_bm25, 3),
                    "norm_match": round(norm_match, 3),
                    "recency": round(recency, 3),
                    "entity_hit": ent_hit,
                    "hit_words": hit_words,
                    "final_score": round(final_score, 4),
                })

            # Sort by final_score DESC
            candidates.sort(key=lambda x: x["final_score"], reverse=True)
            selected = candidates[:top_k]

            # Update last_hit_at for any selected L1 facts (Patch 4 LRU rotation)
            if update_hit_ts and selected:
                hit_fids = [c["id"] for c in selected if c["layer"] == "L1_fact"]
                for fid in hit_fids:
                    conn.execute("UPDATE facts SET last_hit_at = ? WHERE id = ?", (now_iso, fid))

            # Record audit trace in meta
            trace = {
                "timestamp": now_iso,
                "query": query[:120],
                "extracted_terms": terms,
                "selected": selected,
            }
            self._set_meta(conn, "last_recall_trace_json", json.dumps(trace, ensure_ascii=False))
            conn.commit()

        return selected

    def build_memory_injection(self, current_query: str = "", recent_continuity_count: int = 3) -> str:
        """Assemble a token-efficient memory injection block for an LLM system/context prompt."""
        pinned, pinned_ids = self.get_pinned_facts()

        grouped: dict[str, list[dict[str, Any]]] = {c: [] for c in VALID_CATEGORIES}
        for item in pinned:
            grouped.setdefault(item["category"], []).append(item)

        sections: list[str] = ["【Hybrid Memory v2 上下文注入】"]

        cat_labels = {
            "core_facts": "一、核心长期事实 (Pinned)",
            "user_profile": "二、用户画像与偏好 (LRU 常驻)",
            "agent_persona": "三、Agent 身份与长期设定 (LRU 常驻)",
            "interaction_rules": "四、交互协议与边界约束 (Pinned)",
        }
        for cat in ("core_facts", "user_profile", "agent_persona", "interaction_rules"):
            items = grouped.get(cat) or []
            if not items:
                continue
            lines = [f"### {cat_labels[cat]}"]
            for it in items:
                lines.append(f"- [{it['id']}] {it['content']}")
            sections.append("\n".join(lines))

        # Recent continuity: last N diary episodes so cross-session conversation flows naturally
        recent_ep_ids: set[str] = set()
        with self._connect() as conn:
            recent_eps = conn.execute(
                "SELECT * FROM episodes WHERE category = 'diary' ORDER BY date_str DESC, time_str DESC, id DESC LIMIT ?",
                (recent_continuity_count,),
            ).fetchall()
        if recent_eps:
            ep_lines = ["### 五、近期情景连续性 (Recent Episodes)"]
            for r in reversed(recent_eps):
                recent_ep_ids.add(str(r["id"]))
                ep_lines.append(f"- [{r['date_str']} {r['time_str']}] {r['summary']}")
            sections.append("\n".join(ep_lines))

        # Dynamic recall based on the current user query
        if current_query and len(current_query.strip()) >= 2:
            recalled = self.search_hybrid(current_query, exclude_fact_ids=pinned_ids, top_k=5, update_hit_ts=True)
            recalled = [c for c in recalled if not (c["layer"] == "L2_episode" and c["id"] in recent_ep_ids)]
            if recalled:
                rec_lines = ["### 六、按需唤醒的相关记忆 (FTS5 BM25 + 时间衰减重排)"]
                for c in recalled:
                    reason = f"标签命中:{','.join(c['hit_words'])}" if c["hit_words"] else f"BM25:{c['norm_match']}"
                    rec_lines.append(
                        f"- [{c['id']} | {c['date_str']} | 得分:{c['final_score']:.2f} ({reason})] {c['content']}"
                    )
                sections.append("\n".join(rec_lines))

        return "\n\n".join(sections)

    def get_active_topics_catalog(self) -> str:
        """Build the compact `[topic_key: 简短摘要]` catalog grouped by category for SUMMARY_PROMPT (Patch 3)."""
        self.sync_from_markdown_if_needed()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, category, topic_key, content FROM facts WHERE status = 'active' ORDER BY category, id ASC"
            ).fetchall()
        if not rows:
            return "（当前暂无已登记槽位）"

        grouped: dict[str, list[str]] = {c: [] for c in VALID_CATEGORIES}
        for r in rows:
            short = str(r["content"])
            if len(short) > 36:
                short = short[:36] + "..."
            grouped.setdefault(r["category"], []).append(f"  - `{r['topic_key']}` ({r['id']}): {short}")

        out: list[str] = []
        for cat in VALID_CATEGORIES:
            items = grouped.get(cat) or []
            if items:
                out.append(f"[{cat}]\n" + "\n".join(items))
        return "\n".join(out)

    def get_audit_report(self) -> str:
        """Return a comprehensive status and recall audit report for CLI/runtime diagnostics."""
        self.sync_from_markdown_if_needed()
        pinned, pinned_ids = self.get_pinned_facts()
        with self._connect() as conn:
            total_active = conn.execute("SELECT COUNT(*) AS c FROM facts WHERE status = 'active'").fetchone()["c"]
            total_sup = conn.execute("SELECT COUNT(*) AS c FROM facts WHERE status = 'superseded'").fetchone()["c"]
            total_arch = conn.execute("SELECT COUNT(*) AS c FROM facts WHERE status = 'archived'").fetchone()["c"]
            total_eps = conn.execute("SELECT COUNT(*) AS c FROM episodes").fetchone()["c"]
            cat_counts = conn.execute(
                "SELECT category, COUNT(*) AS c FROM facts WHERE status = 'active' GROUP BY category"
            ).fetchall()
            trace_raw = self._get_meta(conn, "last_recall_trace_json", "{}")

        cat_str = ", ".join(f"{r['category']}={r['c']}" for r in cat_counts)
        lines = [
            "【Hybrid Memory v2 状态与审计报告】",
            f"- 数据库路径: `{self.db_path}`",
            f"- 双向镜像文件: `{self.facts_md_path}`",
            f"- L1 事实总览: 活跃(active)={total_active} 条 (其中常驻注入={len(pinned_ids)} 条, 动态池={total_active - len(pinned_ids)} 条) | 已演进替换(superseded)={total_sup} 条 | 已归档(archived)={total_arch} 条",
            f"- L1 活跃分类分布: {cat_str}",
            f"- L2 情景与历史索引 (episodes): 共 {total_eps} 条",
        ]

        try:
            trace = json.loads(trace_raw) if trace_raw else {}
        except Exception:
            trace = {}

        if trace and trace.get("query"):
            lines.append(f"\n【最近一次动态召回审计 ({trace.get('timestamp', '')})】")
            lines.append(f"- 触发查询: 「{trace.get('query')}」")
            lines.append(f"- 提取检索词: {trace.get('extracted_terms')}")
            sel = trace.get("selected") or []
            if not sel:
                lines.append("- 命中结果: 无额外动态命中")
            else:
                for idx, s in enumerate(sel, 1):
                    lines.append(
                        f"  {idx}. [{s['id']} | {s['layer']} | 总分={s['final_score']}] "
                        f"(norm_match={s['norm_match']}, recency={s['recency']}, entity_hit={s['entity_hit']}) -> {s['content'][:60]}"
                    )
        return "\n".join(lines)
