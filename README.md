# 基于 RAG 的企业知识库智能问答系统

支持多轮对话与溯源的知识库问答系统。提供两条问答链路：

- **RAG 管道**（`/chat`）：检索 → 拼接 Prompt → 生成，快而稳，答案带引用来源
- **ReAct Agent**（`/agent`）：意图路由 → 工具调用 → 观察 → 作答，SSE 流式推送推理过程

## 界面预览

> 截图取自本地真实运行（FastAPI + Streamlit + 阿里云百炼 qwen 真实模型），
> 库内文档是 `backend/evals/corpus/` 里的**合成企业制度文档**，不是任何真实企业的数据。

**RAG 问答**——逐字流式返回，答案里标出每句依据的制度条款，下方「引用来源」按相似度排序可展开：

![RAG 问答](docs/images/rag-qa.png)

**Agent 问答**——先给结论，下方「推理过程」可展开查看 意图 → 行动 → 观察（本例 2 步工具调用）：

![Agent 问答](docs/images/agent-qa.png)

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
│   ├── tests/                   # pytest（246 个用例 / 12 个文件）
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

compose 只编排 **MySQL + Redis + 后端**（**不含前端** —— `frontend/` 没有 Dockerfile，
按第 4 节本地起，指向 `http://localhost:8000`）。

```bash
# 可选：填了 Key 才走真实模型。provider 默认是 zhipu，
# 要用通义千问得**同时**改 LLM_PROVIDER —— 只导出 DASHSCOPE_API_KEY 的话，
# LLM_PROVIDER 仍是 zhipu 而 zhipu Key 为空，会静默退成 Mock 模式。
export LLM_PROVIDER=qwen DASHSCOPE_API_KEY=sk-xxx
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
- **指标**：文档级 Recall@K、chunk 级 Precision@K、文档级 nDCG@K（按文档去重后再算，
  与 Recall 同口径，保证 ≤ 1）、MRR，以及两个业务口径指标——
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

> **报告状态：已用真实模型重跑（2026-09-14），含 LLM 重排对照**，与上面的规模一致，可直接引用。
> 环境：`qwen` / `qwen3.7-text-embedding-flash`（1024 维），索引 104 向量。
> **生成模型是 `qwen-plus`（直答模型），而且是整份报告 4 组配置 + 阈值扫描共用的**
> —— 报告里 `environment.llm_model` 是运行级单值，`comparisons` 各组不单独记模型，
> 所以基线数字同样出自 `qwen-plus`，不是只有重排那一组。原因见下方延迟实测。
> （`.env` 里日常问答的默认模型是 `qwen3.7-flash`，换模型重跑数字会变。）
>
> 主配置（similarity + 内容去重，K=5）：**文档召回 98.5%、事实命中 97.4%、
> MRR 0.910、nDCG 0.926**。对照：MMR 召回 95.1%（更差）、关闭内容去重 98.5%（与开启持平）。
> 完整数字见 `backend/evals/reports/eval_report.md`。
>
> **开/关 LLM 重排（K=5）——不是「重排更好」，而是有得有失**：
>
> | 指标 | 关闭 | 开启 | 变化 |
> |---|---|---|---|
> | MRR | 0.910 | **0.929** | **+0.019** |
> | nDCG | 0.926 | **0.943** | **+0.017** |
> | chunk 精确率 | 34.7% | **37.5%** | **+2.8pp** |
> | 文档召回 | 98.5% | 97.7% | −0.8pp |
> | 事实命中 | 97.4% | 96.9% | −0.5pp |
>
> 结论：重排**改善排序质量**，但在固定 top-k 下会**挤掉原本排在边缘的相关片段**。
> **k 越小收益越大**：K=1 时召回 82.4%→86.8%、事实命中 77.7%→83.4%、MRR 0.850→0.891；
> K=10 时两者已完全持平。所以「上下文预算越紧，重排越值得开」。
> 另：**阈值扫描曲线在开关重排后完全不变**，印证了「只改顺序、不改分数」的契约。
>
> **⚠️ 引用数字时请带上"稳定性"这一句**：供应商的 Embedding 接口**不是逐位确定的**
> （同一文本多次调用，向量逐位差最大 ~5e-3、余弦 0.9989~1.0；已用裸 provider 复现，
> 与本项目代码无关）。所以**同一份语料连跑两次，指标会漂移 1~2 个百分点**
> （实测最大 2.6pp、平均 0.6~1.2pp）。含义是：
> 数字说到**整数或 1 位小数**即可，别写三位小数的精确值；越界题只有 16 道，
> **每道占 6.25%**，拒答准确率天然只有这个粒度。定性结论不受影响 ——
> 不同运行之间「t≤0.35 拒答恒为 0%」「t=0.65 拒答 100% / 召回 22.8%」
> 「MMR 稳定更差」都一致。
>
> **⚠️ 一个必须说清的负面结论**：**单一余弦阈值无法区分「可答」与「越界」**。
> 越界题的 top-1 分数落在 0.375~0.602，可答题是 0.425~0.829，两者在
> **0.43~0.60 区间重叠**，其中 95 题（49.2% 的可答题）低于越界题的最高分。
> （这组区间与题数直接取自报告的 `details` 字段 —— `top1_score` / `category`，可复算。）
> 因此阈值扫描呈现硬取舍：t=0.35 时召回 98.5% 但**拒答 0%**；要拒答 100%
> 得把阈值提到 0.65，那时召回只剩 22.8%。阈值扫描给出的推荐值 0.50
> （召回 87.6% / 拒答 37.5%）也只是折中，不是答案。
> 结论：**防幻觉不能靠阈值兜底**，得靠 Prompt 约束与 `NO_CONTEXT_ANSWER`
> 这类「让模型判断」的机制；阈值只负责挡掉明显不相关的片段。
>
> 重跑命令与实测耗时：`python -m evals.run_eval`（基线，6m41s）；
> `python -m evals.run_eval --rerank`（追加 LLM 重排对照，13m03s ——
> 多出来的 6m22s 就是 209 题逐题调用重排模型，约 1.8s/题）。
> 换成思考型模型按样本延迟外推会到 1 小时以上，见下方「已知边界」的延迟实测。
> 产物直接覆盖 `backend/evals/reports/`。
> 自查是否过期：比对报告 `environment` 段的 `corpus_doc_count` / `vector_count`
> 与 `evals/corpus/`、`evals/datasets/` 的当前规模；
> `embedding` 字段还能看出报告是用哪个模型跑的 —— 换模型后必须重跑。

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
  本仓库实测过一次：从 `text-embedding-v2`（1536 维）换到
  `qwen3.7-text-embedding-flash`（1024 维）后，越界题也能拿到 0.37~0.61 的
  相似度，与可答题区间重叠 —— 阈值只能折中，无法兼得召回与拒答。
- **阈值不是防幻觉的主力**：它挡的是「明显不相关」，撑不起「判准该不该答」。
  拒答要靠 Prompt 约束 + `NO_CONTEXT_ANSWER`（空上下文不调模型）这条路径。
- **重排用直答模型，别用思考模型**：重排是「长 prompt 进、短结构化结果出」，
  思考型模型会为排序额外输出上千 token 的推理过程。同一份 **20 候选**的排序任务
  （`RERANK_CANDIDATES` 上限，同 prompt、同 `max_tokens`）实测单次延迟：
  `qwen-flash` 1.0s / `qwen-turbo` 1.1s / **`qwen-plus` 2.8s** /
  `qwen3.7-plus` 6.9s / **`qwen3.7-flash` 18.3s** —— 思考型模型慢**一个数量级以上**。
  本仓库的重排对照因此用 `qwen-plus` 跑。
  ⚠️ **别把「单次延迟 × 题数」当成整轮耗时**：重排发生在阈值过滤**之后**，
  本仓库 t=0.35 时平均只保留 4.9 个候选，喂进 Prompt 的 pool 远小于 20，
  所以 209 题实测只多花约 6.4 分钟（`--rerank` 13m03s − 基线 6m41s ≈ 1.8s/题）。
  而 `qwen3.7-flash` 作为日常问答的 `LLM_PROVIDER` 仍然合适 ——
  那是另一类负载，需要的是推理质量而非吞吐。

## License

MIT
