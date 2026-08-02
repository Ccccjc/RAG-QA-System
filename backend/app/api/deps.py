"""
依赖注入
"""
from functools import lru_cache
from typing import AsyncGenerator
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from langchain_community.vectorstores import Chroma

from app.core.config import settings
from app.repositories.document_repo import DocumentRepository
from app.repositories.chat_repo import ChatRepository
from app.ai.llm_factory import LLMFactory, get_llm, get_embedding
from app.services.document_service import DocumentService
from app.services.chat_service import ChatService
from app.services.agent_service import AgentService


# 数据库引擎
engine = create_async_engine(
    settings.DATABASE_URL,
    echo=settings.DEBUG,
)

# 会话工厂
async_session = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False
)


# 向量存储（单例）
_vector_store = None

def get_vector_store() -> Chroma:
    """获取向量存储（使用工厂类创建 Embedding）"""
    global _vector_store
    if _vector_store is None:
        embedding = get_embedding()
        _vector_store = Chroma(
            persist_directory=settings.CHROMA_PERSIST_DIR,
            embedding_function=embedding
        )
    return _vector_store


# 数据库会话
async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """获取数据库会话"""
    async with async_session() as session:
        yield session


# Repository 工厂
def get_document_repo(db: AsyncSession) -> DocumentRepository:
    return DocumentRepository(db)


def get_chat_repo(db: AsyncSession) -> ChatRepository:
    return ChatRepository(db)


# Service 工厂
def create_document_service(db: AsyncSession) -> DocumentService:
    return DocumentService(
        document_repo=get_document_repo(db),
        vector_store=get_vector_store(),
        embedding=get_embedding()
    )


def create_chat_service(db: AsyncSession) -> ChatService:
    return ChatService(
        chat_repo=get_chat_repo(db),
        vector_store=get_vector_store(),
        llm=get_llm()
    )


def create_agent_service(db: AsyncSession) -> AgentService:
    """创建 Agent 服务（每次请求独立实例，内部持有独立 MemoryManager）"""
    return AgentService(
        chat_repo=get_chat_repo(db),
        document_repo=get_document_repo(db),
        vector_store=get_vector_store(),
        llm=get_llm()
    )
