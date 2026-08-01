# 基于RAG的企业知识库智能问答系统

一个支持多轮对话与溯源的企业级知识库问答系统。

## 功能特性

- 📄 **文档管理**：支持 PDF、TXT 文档上传与解析
- 🔍 **智能检索**：基于向量相似度的语义检索
- 💬 **多轮对话**：支持上下文理解的连续问答
- 📚 **来源溯源**：每个答案附带引用来源
- 🎯 **高精度回答**：基于 RAG 技术的精准问答

## 技术栈

| 层级 | 技术 |
|------|------|
| 后端框架 | FastAPI |
| 数据库 | MySQL 8.0 |
| 向量数据库 | Chroma |
| 缓存 | Redis |
| LLM | 智谱 GLM-5 |
| RAG 框架 | LangChain |

## 项目结构

```
rag-system/
├── backend/                    # 后端项目
│   ├── app/
│   │   ├── api/               # API 层
│   │   │   └── v1/
│   │   │       ├── documents.py
│   │   │       ├── chat.py
│   │   │       └── health.py
│   │   ├── services/          # 业务逻辑层
│   │   ├── ai/                # AI 模块
│   │   │   ├── loaders/       # 文档加载器
│   │   │   ├── splitters/     # 文本切分器
│   │   │   ├── embeddings/    # 向量化
│   │   │   ├── retrievers/    # 检索器
│   │   │   ├── chains/        # RAG 链
│   │   │   └── llm/           # LLM 调用
│   │   ├── models/            # 数据模型
│   │   ├── schemas/           # Pydantic 模式
│   │   ├── repositories/      # 数据访问层
│   │   ├── core/              # 核心配置
│   │   └── main.py            # 应用入口
│   ├── tests/                 # 测试
│   ├── requirements.txt
│   └── Dockerfile
│
├── frontend/                   # 前端项目
├── docker-compose.yml
└── README.md
```

## 快速开始

### 1. 环境准备

```bash
# 克隆项目
cd rag-system

# 复制环境配置
cp backend/.env.example backend/.env

# 编辑 .env 文件，填入你的 API Key
```

### 2. 使用 Docker 启动

```bash
# 启动所有服务
docker-compose up -d

# 查看日志
docker-compose logs -f backend
```

### 3. 本地开发

```bash
# 安装依赖
cd backend
pip install -r requirements.txt

# 初始化数据库
python init_db.py

# 启动服务
uvicorn app.main:app --reload
```

### 4. 访问服务

- API 文档：http://localhost:8000/docs
- ReDoc：http://localhost:8000/redoc

## API 接口

### 文档管理

| 方法 | 路径 | 描述 |
|------|------|------|
| POST | `/api/v1/documents/upload` | 上传文档 |
| GET | `/api/v1/documents` | 文档列表 |
| GET | `/api/v1/documents/{id}` | 文档详情 |
| DELETE | `/api/v1/documents/{id}` | 删除文档 |

### 对话管理

| 方法 | 路径 | 描述 |
|------|------|------|
| POST | `/api/v1/chat/query` | 发起问答 |
| POST | `/api/v1/chat/sessions` | 创建会话 |
| GET | `/api/v1/chat/sessions` | 会话列表 |
| GET | `/api/v1/chat/sessions/{id}` | 对话历史 |
| DELETE | `/api/v1/chat/sessions/{id}` | 删除会话 |

## 配置说明

主要配置项（`.env` 文件）：

```bash
# 智谱 AI API Key
ZHIPU_API_KEY=your_api_key

# 数据库配置
MYSQL_HOST=localhost
MYSQL_PASSWORD=your_password

# RAG 配置
CHUNK_SIZE=500          # 文本切分大小
CHUNK_OVERLAP=50        # 切分重叠
RETRIEVE_TOP_K=5        # 检索数量
```

## 开发指南

### 运行测试

```bash
cd backend
pytest tests/
```

### 代码规范

- 使用 Python 3.11+
- 遵循 PEP 8 编码规范
- 使用 type hints

## License

MIT
