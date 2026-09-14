"""
RAG 企业知识库智能问答系统 · 后端应用
=====================================

分层结构：
    app/
    ├── api/          API 层（路由、依赖注入、中间件）
    ├── services/     服务层（业务编排）
    ├── ai/           AI 引擎层（加载/切分/向量化/检索/生成/推理）
    ├── models/       数据模型（SQLAlchemy 2.0）
    ├── repositories/ 数据访问层
    ├── schemas/      Pydantic Schema
    ├── db/           数据库会话层
    ├── core/         配置/日志/异常/安全/缓存
    └── utils/        通用工具（重试等）
"""

__version__ = "2.0.0"
