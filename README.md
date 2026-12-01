# Hybrid Memory Lite (`hybrid-memory-lite`)

> **Zero-GPU, Zero-Vector-DB, Sub-Millisecond Long-Term Memory & Context Governance Engine for Multi-Terminal AI Agents.**
>
> 面向端侧受限环境（如 6GB 显存个人设备）与长周期对话 AI Agent 的轻量化混合记忆系统：以纯 Python 标准库 + SQLite FTS5 实现 **L0–L3 四层分层记忆**、**BM25 + 时间衰减 + 同义词标签混合重排**、**`memory_v2.db` ↔ `facts.md` 实时双向同步**、**多轮上下文脱水防膨胀护盾** 及 **跨端异步事件总线 (`AsyncAgentBus`)**。

---

## 为什么做这个项目？（解决的 4 个真实生产痛点）

1. **端侧硬件受限**：传统 `Embedding + 向量数据库 (Qdrant/Milvus/Chroma)` 在 6GB 显存个人终端上内存占用高、冷启动慢，且对中文专有名词与精确槽位检索容易产生语义漂移。
2. **多轮事实冲突与记忆腐化**：同一实体的最新事实与旧事实共存于记忆库，导致 Agent 前后矛盾；缺乏血缘追踪与冲突消解机制。
3. **长对话上下文 Token 爆炸**：历史 `assistant` 思维链 (`<think>` / `reasoning_content`)、超长 `tool` 执行日志、历史内联 `Base64` 截图不断堆积（实测曾触发 **257 万字符级** 异常膨胀），导致 Prompt Cache 失效与账单飙升。
4. **多端 Agent 状态割裂**：桌面 IDE Agent 与移动端/IM Agent 之间缺少轻量化、低延迟的异步状态共享与主动唤醒机制。

---

## 系统架构

```mermaid
flowchart TB
    User["User / Multi-Terminal Input"] --> Purifier["ContextPurifier\n(剥离历史思考链 / 截断长Tool输出 / 压缩Base64图)"]
    Purifier --> Prompt["LLM Context Assembler\n(Pinned L1 + Recent L2 + Dynamic Recall)"]

    subgraph Memory["Hybrid Memory v2 (SQLite WAL + FTS5)"]
        L1["L1 Structured Slot Facts\n(core_facts / user_profile / agent_persona / interaction_rules / project_state)"]
        L2["L2 Episodic Memory\n(episodes + episodes_fts)"]
        Lineage["Fact Lineage DAG\n(supersedes / revive / cycle-check / lint)"]
        MD["facts.md\n(人类可读双向镜像 + Read-Before-Write 文件锁)"]
        L1 <-->|"mtime 锁 & 容错解析"| MD
        L1 --- Lineage
    end

    subgraph Retrieval["Hybrid Retrieval & Reranking"]
        Tok["CJK 2/3-gram + ASCII 分词"] --> FTS["SQLite FTS5 词法召回"]
        FTS --> Rerank["混合重排评分\nBM25归一化 + 重要性 + 30天指数衰减 + search_tags加权"]
        Rerank --> LRU["L1 LRU Top-20 槽位保护\n(last_hit_at 自动轮换)"]
    end

    subgraph Bus["AsyncAgentBus (Cross-Terminal)"]
        Desktop["Desktop IDE Agent"] <-->|"SQLite WAL Queue\n(<5s 异步唤醒)"| Mobile["Mobile / IM Agent"]
    end

    Memory --> Retrieval --> Prompt
    Bus --> Prompt
```

---

## 核心算法与工程特性

### 1. 混合检索与重排公式 (`search_hybrid`)

基于 SQLite FTS5 原生 `bm25()` 结合 CJK 2-gram / 3-gram 分词与同义词标签 (`search_tags`)，避免重型 Embedding 推理：

$$\text{norm\_match} = \frac{\max(0, -\text{bm25})}{\max(0, -\text{bm25}) + 5.0}$$

$$\text{recency} = \exp\left(-\frac{\Delta t_{\text{days}}}{30.0}\right)$$

$$\text{score} = 1.0 \cdot \text{norm\_match} + 0.4 \cdot \frac{\text{importance}}{5.0} + 0.3 \cdot \text{recency} + 0.5 \cdot \mathbb{I}(\text{entity/tag hit})$$

### 2. L1 分层常驻与 LRU 淘汰保护 (`get_pinned_facts`)
- `core_facts` + `interaction_rules`（≥ 4★）：**100% 常驻注入**，保障核心约束绝不丢失；
- `user_profile` + `agent_persona`（≥ 4★）：按 `(importance DESC, last_hit_at DESC)` 严格限制 **Top-20 LRU 常驻上限**，超出部分自动进入动态召回池，一旦命中即刷新 `last_hit_at` 轮换回常驻区；
- `project_state`：按查询动态召回，不挤占常驻 Token 预算。

### 3. `memory_v2.db` ↔ `facts.md` 双向实时同步与抗熵增状态机
- 跨进程可重入文件锁（Windows `msvcrt` / Linux `fcntl` 双平台兼容 + Fail-Open 防死锁）；
- **Read-Before-Write 检测**：每次查询/写入前校验 `facts.md` 的 `mtime_ns`，支持人类直接用编辑器手写 `- 任意新事实` 并自动补齐标准 ID、Topic Key 与同义词标签；
- **血缘与冲突消解 DSL**：支持 `<!-- tags: ...; supersedes: F001; revive: F002 -->`，配合 SQL `WITH RECURSIVE` 环检测与 `lint()` 六项不变量巡检（I1–I6）。

### 4. 多轮上下文脱水护盾 (`ContextPurifier`)
- 确定性剥离历史 `assistant` 消息中的 `<think>` / `reasoning_content`；
- 对超长 `role="tool"` 输出实施按阈值截断，同时完整保留 `tool_calls` ↔ `tool_call_id` 协议闭合；
- 自动压缩历史 `image_url` / 内联 Base64 图像为轻量占位符（保留最新用户轮次图像），配合滑动窗口轮次截断保护 Prompt Cache。

### 5. 跨端异步事件总线 (`AsyncAgentBus`)
- 基于共享 SQLite WAL 表实现 `desktop_agent` ↔ `mobile_agent` 异步通信；
- 内置 `unread` → `read` → `replied` 状态机、回复链追踪 (`reply_to_id`)、主动唤醒轮询 (`poll_unnotified`) 与 Markdown 审计归档。

---

## 快速开始 (Quick Start)

**零外部依赖**：仅需 Python 3.10+ 标准库即可直接运行。

```bash
# 1. 运行端到端演示（记忆写入 / 冲突替换 / 混合重排 / 上下文脱水 / 跨端总线）
python examples/quickstart_demo.py

# 2. 运行完整自动化测试套件
python -m unittest discover -s tests -v
```

### Python API 示例

```python
from hybrid_memory import HybridMemoryEngine, ContextPurifier, AsyncAgentBus

# 1. 初始化分层记忆引擎（SQLite FTS5 + facts.md 双向镜像）
engine = HybridMemoryEngine("./data")
r1 = engine.upsert_fact("user_profile", "user.hardware.gpu", "本地开发机为 RTX 3060 6GB 显存", importance=5, search_tags="GPU, 显存, 端侧")
r2 = engine.upsert_fact("user_profile", "user.hardware.gpu_new", "已升级至 16GB 显存工作站", importance=5, supersedes=[r1["id"]])

# 2. 混合检索（BM25归一化 + 30天时间衰减 + 同义词标签加权）
hits = engine.search_hybrid("显卡和显存配置是多少？", top_k=5)
print(engine.build_memory_injection(current_query="显存限制怎么优化？"))

# 3. 多轮上下文脱水防膨胀
purifier = ContextPurifier(max_tool_chars=300, max_turns=20)
clean_messages, stats = purifier.purify(raw_messages)
print(f"节省 {stats.saved_chars} 字符 (压缩率 {stats.compression_ratio:.1%})")

# 4. 跨端异步事件总线
bus = AsyncAgentBus("./data")
bus.send(sender="desktop_agent", recipient="mobile_agent", title="任务完成同步", content="已完成今日离线索引重建。")
```

### CLI 用法

```bash
python -m hybrid_memory.cli --data-dir ./data status
python -m hybrid_memory.cli --data-dir ./data fact user_profile user.lang.pref "偏好 Python 工程化与确定性代码兜底" --importance 5 --tags "Python,工程"
python -m hybrid_memory.cli --data-dir ./data add "完成历史 Base64 上下文膨胀治理，节省 257 万字符" --tags "Token,Base64,上下文"
python -m hybrid_memory.cli --data-dir ./data search "上下文膨胀"
python -m hybrid_memory.cli --data-dir ./data lint
```

---

## 目录结构

```text
hybrid-memory-lite/
├── hybrid_memory/
│   ├── __init__.py          # 公共导出接口
│   ├── engine.py            # 核心分层记忆引擎 (SQLite FTS5 / BM25重排 / 双向同步 / 冲突消解 / Lint)
│   ├── context_purifier.py  # 多轮上下文脱水护盾 (Think/Tool/Base64/Sliding Window)
│   ├── agent_bus.py         # 跨端异步事件通信总线 (SQLite WAL 状态机 + Markdown 镜像)
│   └── cli.py               # 命令行管理与检索工具
├── examples/
│   └── quickstart_demo.py   # 完整端到端运行示例
├── tests/
│   └── test_hybrid_memory.py # 单元测试套件
├── pyproject.toml
└── LICENSE
```

## License

MIT License
