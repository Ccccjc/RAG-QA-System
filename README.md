# 基于 RAG 的企业知识库智能问答系统

支持多轮对话与溯源的知识库问答系统。提供两条问答链路：

- **RAG 管道**（`/chat`）：检索 → 拼接 Prompt → 生成，快而稳，答案带引用来源
- **ReAct Agent**（`/agent`）：意图路由 → 工具调用 → 观察 → 作答，SSE 流式推送推理过程

## 功能特性

- 📄 **文档管理**：PDF / TXT / DOCX / Markdown 上传、解析、切分、向量化
- 🔍 **语义检索**：向量召回 +（可选）MMR 去冗余 + 内容去重 + 余弦阈值过滤
  - 可选**重排层**（`RERANK_STRATEGY=llm`）：检索 → 阈值 → LLM 重排 → 截断；
    重排只改顺序不改分，阈值语义不漂移
- 💬 **多轮对话**：会话历史 + 情节记忆摘要压缩 + 上下文字符预算
- 📚 **来源溯源**：回答附带引用片段、文档名/页码与相似度
- 🤖 **智能体**：意图分类（知识查询/闲聊/超范围/需澄清）+ 工具注册表 + ReAct 推理循环
  - **原生 Function Calling**：工具以 JSON Schema 下发，模型返回结构化 `tool_calls`，
    参数不再靠正则解析；不支持工具协议的模型（如 Mock 模式）自动回退到文本 ReAct 协议
  - 非流式与流式**共用协议选择与工具执行逻辑**：`_execute_tool_call` /
    `_build_native_messages` / `_build_prompt` / `_force_final_answer` 等 helper
    为两条路径共用，差别只在本轮结果是「返回」还是「yield 成事件」；
    循环体本身是 `_run_*` / `_stream_*` 四个方法（原生 / 文本 × 非流式 / 流式），
    细节见 [docs/AGENT_DESIGN.md](docs/AGENT_DESIGN.md) §3.4
  - 显式 `AgentState`：持有步骤记录、原生消息序列与成本计量（步数 / 工具调用数 / prompt 字符数）
- ⚡ **流式输出**：`/chat/stream` 与 `/agent/stream`（SSE，结构化 JSON 事件）
- 🔐 **鉴权与隔离**：JWT 鉴权可开关；开启后会话与文档按用户隔离（**含向量检索层过滤**）
- 🛡️ **工程化**：Embedding 缓存（Redis，fail-open + 熔断自愈）、LLM/Embedding 统一指数退避重试、
  统一异常层、结构化日志、路径锚定、上下文预算、向量写入失败的补偿删除
- 📊 **可观测性**：请求级 trace id（日志可串联）、HTTP/LLM/Embedding/Agent 指标聚合

## 技术栈

| 层级 | 技术 |
|------|------|
| 后端框架 | FastAPI + SQLAlchemy 2.0（async ORM） |
| 数据库 | SQLite（默认，零依赖） / MySQL 8.0 |
| 向量数据库 | Chroma 1.x |
| LLM / Embedding | OpenAI 兼容协议（智谱 GLM / 阿里云百炼·通义千问，可切换） |
| 缓存 | Redis（Embedding 向量缓存；不可用时自动降级） |
| Agent 编排 | 自研 ReAct（不依赖 LangGraph） |
| LangChain | langchain-core / langchain-text-splitters / langchain-chroma（模块化，不装单体包） |
| 前端 | Streamlit |

## 项目结构

```
.
├── backend/
│   ├── app/
│   │   ├── api/                 # 路由层
│   │   │   ├── deps.py          # 依赖注入（Repository / Service / 当前用户）
│   │   │   ├── middleware.py    # 请求日志中间件
│   │   │   └── v1/              # auth / documents / chat / agent / health
│   │   ├── services/            # 业务逻辑（chat / agent / document / auth）
│   │   ├── repositories/        # 数据访问（含按用户隔离的过滤）
│   │   ├── models/              # SQLAlchemy 模型（单一 Base + Mixin）
│   │   ├── schemas/             # Pydantic 2.x 模式
│   │   ├── db/session.py        # 引擎 / 会话工厂 / 建表 / 轻量补列迁移
│   │   ├── core/                # config / security / cache / logging / exceptions
│   │   ├── utils/retry.py       # LLM / Embedding 统一重试
│   │   └── ai/
│   │       ├── providers.py     # 供应商注册表
│   │       ├── llm_factory.py   # LLM / Embedding 装配
│   │       ├── llm/             # BaseLLM 协议 + OpenAI 兼容实现
│   │       ├── embeddings/      # OpenAI 兼容 Embedding + 归一化/缓存装饰器
│   │       ├── vectorstore/     # Chroma 单例
│   │       ├── loaders/         # pdf / txt / docx / markdown / web
│   │       ├── splitters/       # 递归切分（稳定 chunk_id）
│   │       ├── retrievers/      # 向量检索（余弦换算 / MMR / 去重）
│   │       ├── chains/          # RAG 链（含上下文预算）
│   │       ├── agents/          # ReAct / 意图分类 / 三层记忆
│   │       ├── tools/           # 工具注册表 + 内置工具
│   │       └── context.py       # 上下文预算工具
│   ├── evals/                   # 检索效果评估框架（语料 / 题集 / 指标 / 报告）
│   ├── scripts/                 # 运维脚本（Chroma 旧库迁移：--status / --rebuild）
│   ├── tests/                   # pytest（241 个用例 / 12 个文件）
│   ├── requirements.txt
│   └── .env.example
├── frontend/                    # Streamlit 前端
├── docs/                        # 深度文档（含索引，见 docs/README.md）
└── docker-compose.yml
```

## 项目文档

根目录只留这份 README 作为入口，深度文档都在 [`docs/`](docs/README.md)：

| 想了解 | 看这份 |
|---|---|
| 项目全貌与面试要点 | [docs/项目深度梳理-面试版.md](docs/项目深度梳理-面试版.md) |
| 整体架构与数据流 | [docs/系统架构设计.md](docs/系统架构设计.md) |
| 智能体设计（两条工具调用协议） | [docs/AGENT_DESIGN.md](docs/AGENT_DESIGN.md) |
| 从 0 到运行的步骤与排查表 | [docs/前后端联调指南.md](docs/前后端联调指南.md) |
| 选型为什么这么做 | [docs/重构说明.md](docs/重构说明.md) |
| 发现缺陷 → 修复 → 回归 | [docs/系统性代码审查报告.md](docs/系统性代码审查报告.md) |

> 接口清单请直接看本文档的 [API 接口](#api-接口) 章节 ——
> `前后端联调指南.md` 里的接口清单写于前端升级（SSE + Agent）之前，已经过期，
> 该文档文首已逐节标注哪些还能用。
>
> `docs/` 里还留有**重构前的审计快照**（`代码审查报告.md`、`修改建议.md`）。
> 它们描述的是当时的状态、引用的部分文件已不存在，`docs/README.md` 顶部已逐份标注，
> 请勿当作项目现状引用。

## 快速开始

### 1. 环境准备

```bash
cp backend/.env.example backend/.env
# 编辑 backend/.env，填入 API Key（不填则 LLM/Embedding 走 Mock 模式，可跑通全链路）
```

### 2. 本地开发

```bash
cd backend
pip install -r requirements.txt

# 启动服务（启动时自动建表）
uvicorn app.main:app --reload
```

### 3. Docker 启动

```bash
# 可选：export ZHIPU_API_KEY=... / DASHSCOPE_API_KEY=...
docker-compose up -d
docker-compose logs -f backend
```

### 4. 前端（可选）

```bash
cd frontend
pip install -r requirements.txt
# 如后端开启了鉴权，需先在 .env 配置 AUTH_TOKEN（由 /auth/login 获取）
streamlit run app.py
```

前端提供两种问答模式（侧边栏切换）：

- **RAG 问答** —— 调 `/chat/stream`，逐字流式返回，附引用来源
- **Agent 问答** —— 调 `/agent/stream`，实时展示推理过程（意图/思考/行动/观察）

> 未配置 API Key 时后端进入 **Mock 模式**：
> - Embedding 用**词法重叠**的占位实现（token 带符号哈希），检索能真正命中相关片段，
>   因此无 Key 也能完整演示「上传文档 → 提问 → 溯源」链路；
> - LLM 返回带说明的占位回复（不具备真实生成能力）；
> - 该模式下相似度阈值自动切换为 `MIN_SIMILARITY_THRESHOLD_MOCK`（默认 0.1），
>   因为词法向量的余弦量纲远低于真实 Embedding。

### 5. 访问

- API 文档：http://localhost:8000/docs
- ReDoc：http://localhost:8000/redoc

## API 接口

### 认证

| 方法 | 路径 | 描述 |
|------|------|------|
| POST | `/api/v1/auth/register` | 注册 |
| POST | `/api/v1/auth/login` | 登录，返回 JWT |

> `AUTH_ENABLED=False`（默认）时接口免登录；置为 `True` 后，会话与文档按用户隔离。

### 文档管理

| 方法 | 路径 | 描述 |
|------|------|------|
| POST | `/api/v1/documents/upload` | 上传文档（pdf/txt/docx/md） |
| GET | `/api/v1/documents` | 文档列表 |
| GET | `/api/v1/documents/{id}` | 文档详情 |
| DELETE | `/api/v1/documents/{id}` | 删除文档（同时清理向量与文件） |

### 对话管理（RAG 管道）

| 方法 | 路径 | 描述 |
|------|------|------|
| POST | `/api/v1/chat/query` | 发起问答 |
| POST | `/api/v1/chat/stream` | 流式问答（SSE） |
| POST | `/api/v1/chat/sessions` | 创建会话 |
| GET | `/api/v1/chat/sessions` | 会话列表 |
| GET | `/api/v1/chat/sessions/{id}` | 对话历史 |
| DELETE | `/api/v1/chat/sessions/{id}` | 删除会话 |

### 智能体

| 方法 | 路径 | 描述 |
|------|------|------|
| POST | `/api/v1/agent/query` | Agent 问答（返回推理步骤） |
| POST | `/api/v1/agent/stream` | Agent 流式问答（SSE 事件） |

### 健康检查

| 方法 | 路径 | 描述 |
|------|------|------|
| GET | `/api/v1/health` | 存活检查 |
| GET | `/api/v1/health/ping` | Ping |
| GET | `/api/v1/health/cache-stats` | Embedding 缓存指标（命中率 / 熔断状态） |
| GET | `/api/v1/health/metrics` | 指标快照（HTTP / LLM / Agent / 缓存） |

### 可观测性

- **请求 ID**：每个请求分配一个 `X-Request-ID`（若调用方传入则沿用），
  注入日志上下文与响应头 —— 同一请求的所有日志行可用该 ID 串起来。
  日志格式：`时间 | 级别 | request_id | 模块:行号 | 消息`
- **指标**：`/health/metrics` 暴露计数器与耗时分布
  - `http_requests_total{status=2xx|4xx|5xx}`、`http_request_seconds{path=...}`
  - `llm_calls_total` / `llm_calls_failed_total` / `llm_latency_seconds`
  - `embedding_calls_total` / `embedding_documents_total` / `embedding_latency_seconds`
  - `agent_runs_total{intent=...}` / `agent_steps_total` / `agent_tool_calls_total`
  - 路径中的 ID/UUID 会被折叠为 `{id}`，避免指标基数随数据量增长
  - 指标是**进程内**的，多 worker 部署时每个进程各持一份，聚合交给采集端

### SSE 事件格式

`/chat/stream` 与 `/agent/stream` 均返回 `data: <JSON>` 帧，以 `data: [DONE]` 结束。

```
# /chat/stream
data: {"type": "delta", "data": "回答片段"}

data: {"type": "sources", "data": {"session_id": "...", "sources": [...]}}

# /agent/stream（首帧为 session，客户端据此续接多轮对话）
data: {"type": "session", "data": {"session_id": "..."}}

data: {"type": "intent", "data": "knowledge_query"}

data: [DONE]
```

正文以 JSON 编码（而非裸文本），使换行被转义为 `\n`，避免被 SSE 当作帧边界
而导致流式回答丢失换行。

Agent 流的事件粒度是**「一步」而非「一个 token」**：每轮模型输出须先完整拿到，
才能判断该轮是工具调用还是最终回答；`thought` / `action` / `observation`
随每一步实时推送。`/chat/stream` 则是逐 token 的正文增量。

## 配置说明

完整配置项见 `backend/.env.example`，关键几项：

```bash
# 数据库：sqlite（默认）或 mysql
DATABASE_TYPE=sqlite

# 模型供应商：zhipu 或 qwen
LLM_PROVIDER=zhipu
ZHIPU_API_KEY=your_api_key
# Mock 占位向量维度；留空则取该 provider 的默认值（qwen 1536 / zhipu 1024）
# ⚠️ 维度由「模型」决定而非「provider」：同一 provider 换 embedding 模型维度
#    就可能变（qwen 下 text-embedding-v2 = 1536，text-embedding-v4 = 1024）。
#    换模型时要把这里改成实际维度，否则「无 Key 建的索引」与「有 Key 查的索引」
#    维度不匹配。`--preflight` 会替你比对并告警。
EMBEDDING_DIMENSION=

# RAG
CHUNK_SIZE=500            # 文本切分大小
CHUNK_OVERLAP=50          # 切分重叠
RETRIEVE_TOP_K=5          # 检索数量
MIN_SIMILARITY_THRESHOLD=0.5   # 余弦相似度下限
MIN_SIMILARITY_THRESHOLD_MOCK=0.1  # Mock 词法向量量纲不同，该模式下自动切到这一项
RETRIEVAL_STRATEGY=similarity # similarity 或 mmr
RERANK_STRATEGY=none      # none（默认）或 llm
                          # 重排只改顺序、不改分数 —— 否则阈值语义会随开关漂移

# 鉴权（生产务必替换 SECRET_KEY）
AUTH_ENABLED=False
SECRET_KEY=change-this-secret-key-in-production
```

## 运行测试

```bash
cd backend
pytest
```

测试覆盖：API 集成、文档上传回归（文件名一致 / 孤儿向量补偿 / 归属元数据）、
Embedding 缓存（fail-open / 熔断自愈）、检索数值链路（归一化 / 余弦换算）、
重排层（顺序 / 降级 / 阈值不漂移）、Agent 原生工具调用与文本协议回退、
Mock 向量（确定性 / 可比较 / 占位维度解析）、以及 P0/P1/P2 修复回归
（SSE 帧 / MMR / 文档范围 / 记忆压缩 / 计算器安全 /
启动安全自检 / 上下文预算 / 用户隔离 / 向量层过滤 / 补列迁移）。

## 效果评估（evals）

`backend/evals/` 是一套可复现的检索效果评估框架，把「检索效果好不好」从主观判断
变成可复现的曲线与数字：

```bash
cd backend
python -m evals.run_eval --validate-only   # 只校验题集与语料是否自洽
python -m evals.run_eval --preflight       # 只做凭据预检，不建索引
python -m evals.run_eval                   # 建索引 → 多配置检索 → 阈值扫描 → 出报告
python -m evals.run_eval --rerank          # 追加 LLM 重排对照（逐题调用模型）
python -m evals.run_eval --corpus-dir DIR  # 换成自己的语料
```

先跑 `--preflight` 是个省时的习惯：它只发一次极小的 Embedding 调用
（`--rerank` 时再探一次 LLM），几秒内就能确认 Key 与账户额度可用。否则
欠费 / 鉴权 / 网络这类问题会在语料切完、索引建到一半时才从 SDK 内部抛出来，
报错埋在 Chroma 的写入栈里，很难一眼区分是「凭据问题」还是「代码问题」。

- **复用线上实现**：切分器 / 检索器 / 重排器都是同一套，评估的是会上线的代码路径；
  评估索引写入独立 collection，不与线上 `vector_db` 混用。
- **指标**：文档级 Recall@K、chunk 级 Precision@K、MRR、nDCG，以及两个业务口径指标——
  **事实命中率**（回答所需事实是否进入上下文）与**越界问题拒答准确率**（防幻觉）。
- **阈值作为自变量**：一次检索即可扫描全部阈值，产出「阈值 → 召回 / 拒答」曲线，
  用数据回答「`MIN_SIMILARITY_THRESHOLD` 该定在多少」。
- **对照实验**：similarity vs MMR、开/关内容去重、开/关 LLM 重排。

产物在 `backend/evals/reports/`（JSON / Markdown / 内联 SVG 图表的 HTML）。
报告是**派生文件**：语料或题集一变就必须重跑，否则报告里的向量数 / 题数会与
`corpus/`、`datasets/` 对不上 —— 以报告 JSON 里的 `environment` 段为准自查。

当前评估规模：语料 **45 篇**合成制度文档（约 3.4 万字，切分后 **104 个 chunk**），
题集 **209 题**（可答 193 / 越界 16），题集与语料的一致性由
`--validate-only` 把关（事实片段必须逐字存在于声明的文档中，否则报 error）。

> **⚠️ 关于仓库里当前检入的那份报告**：它产生于**扩容前**的语料（14 篇 → 16 个 chunk、
> 59 题），与上面的规模已经不一致，**其中的指标不能引用**（当时的"语料偏小"告警也
> 印证了这点：top_k=10 就占了索引的 62%，召回类指标必然虚高）。语料扩容后需要用
> 真实的 Embedding / LLM 重跑，而作者账号当时处于欠费状态，因此尚未覆盖。
>
> 重跑命令：`python -m evals.run_eval` 与 `python -m evals.run_eval --rerank`，
> 产物直接覆盖 `backend/evals/reports/`。
> 自查是否过期：比对报告 `environment` 段的 `corpus_doc_count` / `vector_count`
> 与 `evals/corpus/`、`evals/datasets/` 的当前规模。

评估语料 `backend/evals/corpus/` 为**合成的演示数据**（虚构公司「星海科技」的制度文档），
仅用于跑通评估与演示链路，不代表任何真实企业文档；报告里的指标只能说明
**这套检索链路在这个合成语料上的相对表现**，不能当作真实企业知识库的绝对水平。

## 已知边界

- 默认 `AUTH_ENABLED=False` 且使用 SQLite，面向本地开发与演示；
  生产部署请开启鉴权、替换 `SECRET_KEY` 并切换 MySQL。
- 未配置 API Key 时 LLM/Embedding 运行在 **Mock 模式**，
  便于无密钥跑通全链路；LLM 侧返回占位文本，不具备真实生成能力。
- 向量库与 Embedding 实现绑定：切换 `LLM_PROVIDER` / Embedding 模型，
  或更换 Mock Embedding 实现后，向量空间不同，需重建索引
  （删除 `vector_db/` 或重新上传文档）。
- **Mock 与真实模式共用一套索引，因此维度必须对齐**：Mock 不调外部接口、
  拿不到真实维度，只能用 `EMBEDDING_DIMENSION`（缺省取 provider 默认值）占位。
  它与所配模型不一致时，切掉 Key 跑 Mock 会报
  `Collection expecting embedding with dimension of X, got Y`。
  `python -m evals.run_eval --preflight` 会把两者比一遍，不一致就直接告警。
- **换 Embedding 模型后阈值需要重新标定**：`MIN_SIMILARITY_THRESHOLD` 是
  作用在余弦相似度上的，而不同模型的分数分布不同（旧值不迁移）。用
  `python -m evals.run_eval` 的阈值扫描曲线重新选，别沿用换模型前的数字。

## License

MIT
