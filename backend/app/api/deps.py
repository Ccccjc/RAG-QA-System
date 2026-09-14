"""
依赖注入（Dependency Injection Layer）
=====================================

组装 Repository / Service / 单例资源。

相比旧版的改进
--------------
1. **数据库会话统一走 app.db.session.get_db**
   旧版在这里自建 engine，与 init_db.py 的引擎分离；
   现在二者共用同一来源，避免「建表库 ≠ 运行库」。

2. **向量库单例走 app.ai.vectorstore.get_vector_store**
   带锁的单例 + 明确的 reset 接口，替代旧版裸全局变量。

3. **Service 工厂用 FastAPI 依赖**，而非在路由里手动 new，
   便于后续替换实现与测试注入。
"""
from __future__ import annotations

from typing import Annotated, Optional

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.llm.base import BaseLLM
from app.ai.llm_factory import get_embedding, get_llm
from app.ai.rerank import build_reranker
from app.ai.vectorstore.chroma_store import get_vector_store
from app.core.security import get_current_user_id
from app.db.session import get_db
from app.repositories.chat_repo import ChatRepository
from app.repositories.document_repo import DocumentRepository
from app.repositories.user_repo import UserRepository
from app.services.agent_service import AgentService
from app.services.auth_service import AuthService
from app.services.chat_service import ChatService
from app.services.document_service import DocumentService

# 常用依赖别名
DbSession = Annotated[AsyncSession, Depends(get_db)]
# 当前用户主键：鉴权关闭时为 None（单租户），开启时为具体用户 ID（多租户）
CurrentUserId = Annotated[Optional[int], Depends(get_current_user_id)]


# --------------------------------------------------------------------------- #
# Repository 工厂
# --------------------------------------------------------------------------- #
def get_document_repo(db: DbSession) -> DocumentRepository:
    return DocumentRepository(db)


def get_chat_repo(db: DbSession) -> ChatRepository:
    return ChatRepository(db)


def get_user_repo(db: DbSession) -> UserRepository:
    return UserRepository(db)


# --------------------------------------------------------------------------- #
# Service 工厂
# --------------------------------------------------------------------------- #
def create_document_service(
    db: DbSession,
) -> DocumentService:
    """文档服务（上传/列表/删除）"""
    return DocumentService(
        document_repo=get_document_repo(db),
        vector_store=get_vector_store(get_embedding()),
        embedding=get_embedding(),
    )


def create_chat_service(db: DbSession) -> ChatService:
    """RAG 问答服务"""
    llm = get_llm()
    embedding = get_embedding()
    return ChatService(
        chat_repo=get_chat_repo(db),
        vector_store=get_vector_store(embedding),
        llm=llm,
        reranker=build_reranker(llm),
        is_mock_embedding=embedding.is_mock,
    )


def create_agent_service(db: DbSession) -> AgentService:
    """Agent 服务（每次请求独立实例，内部持有独立 MemoryManager）"""
    llm = get_llm()
    return AgentService(
        chat_repo=get_chat_repo(db),
        document_repo=get_document_repo(db),
        vector_store=get_vector_store(get_embedding()),
        llm=llm,
        reranker=build_reranker(llm),
    )


def create_auth_service(db: DbSession) -> AuthService:
    """认证服务"""
    return AuthService(get_user_repo(db))


# --------------------------------------------------------------------------- #
# 供路由使用的类型别名
# --------------------------------------------------------------------------- #
ChatServiceDep = Annotated[ChatService, Depends(create_chat_service)]
DocumentServiceDep = Annotated[DocumentService, Depends(create_document_service)]
AgentServiceDep = Annotated[AgentService, Depends(create_agent_service)]
AuthServiceDep = Annotated[AuthService, Depends(create_auth_service)]
