多步 AI Agent 服务

一个带规划、工具调用和记忆管理的 Agent，目前能跑通基本链路，但还有一些不足。

FastAPI 暴露 `/api/chat`，内部用 LangGraph 搭状态机：

```
用户提问 → Planner 拆任务 → Executor 调工具 → 拿 Observation → Reflection 评估
→ 要么重规划，要么给最终答案
```

为了排查问题，每一步会记 Thought / Action / Observation，API 的 `steps` 字段直接吐出来，方便看 Agent 在哪一步卡住或选错工具。

## 组件

- **Planner**：把用户问题拆成任务清单
- **Tool Calling**：`BaseTool` 接口，目前 4 个工具
  - `CalculatorTool`：基于 AST 的安全数学计算，没用 exec，防止 LLM 乱算
  - `SearchTool` / `WebReaderTool`：外部搜索和网页读取。**注意：这俩是 Mock，返回假数据**。接口留好了，换真后端不用改调用方
  - `RetrievalTool`：ChromaDB 向量检索
- **Memory**
  - `ShortTermMemory`：PostgreSQL，存近期对话
  - `LongTermMemory`：ChromaDB，存长期语义知识
- **Executor & Reflection**：按步骤调工具，失败时触发重规划

## 环境

- Python 3.12+
- Docker & Docker Compose（推荐，不然本地配 PostgreSQL 容易踩坑）
- OpenAI 兼容的 LLM API

## 环境变量

```bash
cp .env.example .env
```

| 变量                   | 说明                | 默认值                                          |
| ---------------------- | ------------------- | ----------------------------------------------- |
| `OPENAI_API_KEY`       | API 密钥            | 空，必填                                        |
| `OPENAI_BASE_URL`      | Base URL            | `https://api.openai.com/v1`                     |
| `MODEL_NAME`           | 模型                | `gpt-5.4-mini`                                   |
| `DATABASE_URL`         | PostgreSQL 连接串   | `postgresql://agent:agent@localhost:5432/agent` |
| `CHROMA_PERSIST_DIR`   | ChromaDB 持久化目录 | `./chroma_data`                                 |
| `LANGCHAIN_TRACING_V2` | LangSmith 追踪      | `false`                                         |
| `LANGCHAIN_API_KEY`    | LangSmith Key       | 空                                              |

> 没开 `LANGCHAIN_TRACING_V2` 时只打本地日志，不会上报 LangSmith。`SearchTool` 返回 `[mock=True]` 是正常的，不是 bug。

## 启动

### Docker（推荐）

```bash
cp .env.example .env  # 填 OPENAI_API_KEY
docker compose up --build
```

起两个容器：PostgreSQL（短期记忆）和 FastAPI 服务（`http://localhost:8000`）。ChromaDB 本地持久化，数据存在挂载的 `chroma_data` 卷，不用单独起容器。

### 本地开发

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 数据库还是得 docker 起
docker compose up -d postgres

cp .env.example .env
uvicorn app.main:app --reload
```

## 测试

```bash
pip install -r requirements.txt
docker compose up -d postgres  # 部分测试需要真实 PG
pytest -v
```

## API

### `POST /api/chat`

```bash
curl -X POST http://localhost:8000/api/chat   -H "Content-Type: application/json"   -d '{"message": "帮我分析AI创业方向"}'
```

响应：

```json
{
  "answer": "...",
  "steps": [
    "Thought: ... | Action: ... | Observation: ...",
    "Thought: ... | Action: ... | Observation: ..."
  ]
}
```

`steps` 序列化成可读日志行，不是裸 JSON。路由层只做翻译，Agent 决策逻辑收在 `app/workflows/*` 和 `app/agents/graph.py` 里。

## 设计的一些想法

### 为什么用 FastAPI？

Agent 链路全是 I/O 密集型操作——等 LLM 响应、查数据库、调外部 API。FastAPI 原生 async，等 LLM 的时候不会阻塞其他请求。Pydantic v2 直接做请求校验和类型契约，省了一堆样板代码。`httpx.ASGITransport` 支持无端口端到端测试，`app.state` 做依赖注入，测试时塞个 Fake 替身就行。

### 短期记忆表的设计

```sql
CREATE TABLE conversation_turns (
    id SERIAL PRIMARY KEY,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
```

一开始纠结过要不要上 NoSQL，最后还是 Postgres 单表追加写入。短期记忆就是时序对话，`session_id` 隔离会话，`role` 区分 user/assistant，取历史直接拼 Prompt，不用二次解析。只追加不修改，写入快，后期审计也方便。长期语义检索坚决不进 Postgres，时序对话和向量检索职责分开。

### Agent 决策怎么做的

最头疼的是怎么把"理解问题 → 拆步骤 → 选工具 → 执行 → 评估 → 重试 → 给答案"这个会循环、会失败的流程，做成可测试的代码，而不是一个 Prompt 黑盒。

最后没用单体 Agent 类，直接用 LangGraph 显式状态机。`AgentState` 装全部上下文，每个节点（Planner、Executor 等）都是纯函数转换，不碰全局变量。测试时用 `FakeLLMClient`，不依赖真实 LLM 和网络就能跑通核心模块。

控制流用图的边表达：`planner → executor → tool_caller → reflection`，条件路由决定下一步。`MAX_REPLANS` 设重规划上限，防死循环。每一步落地为 `StepRecord`，不只是 API 格式需要，也是调试依据——Agent 选错工具或触发重规划，读 `steps` 就能还原链路。

## 现在的坑和以后想改的

**当前问题**

- 单会话：还没传 `session_id`，短期记忆用硬编码常量，只能自己玩
- 同步阻塞：每次请求等完整图跑完，复杂问题延迟高，没流式输出
- 工具半 Mock：`SearchTool`、`WebReaderTool` 返回假数据，接口留好了，随时换真的
- 缺容错：LLM/工具/存储调用无超时、重试、熔断
- 没鉴权：谁都能调 `/api/chat`

**如果要撑大流量**

1. **拆服务**：网关、编排、工具执行、记忆存储独立扩缩容。编排层无状态，加机器就行；耗时工具调用扔独立工作池，走消息队列解耦
2. **异步 + 流式**：收请求秒回任务 ID，执行过程 WebSocket/SSE 实时推状态。长任务可持久化、断点续跑
3. **存储升级**：Postgres 单表扛不住海量会话，分库分表或迁 Cassandra/ScyllaDB；单机 ChromaDB 换 Milvus/Pinecone 集群
4. **控成本**：请求限流、模型路由（简单任务走小模型）、语义缓存、并发限流
5. **补韧性**：加超时、指数退避重试、熔断器；接分布式追踪，结构化记录上报集中日志
6. **多租户**：OAuth2/JWT 用户体系、按组织限流配额、数据隔离

当初坚持用显式状态机 + 清晰接口（`BaseTool`/`BaseMemory`/`AgentState`）是对的。现在虽然简陋，但以后想扩展，只调存储和部署架构，核心决策逻辑不用重写。
