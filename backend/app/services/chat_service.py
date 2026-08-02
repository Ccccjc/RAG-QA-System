"""
对话管理服务
"""
import asyncio
import json
import logging
from typing import AsyncGenerator, List, Optional
from langchain_community.vectorstores import Chroma

from app.core.config import settings
from app.core.exceptions import SessionNotFoundException
from app.repositories.chat_repo import ChatRepository
from app.ai.retrievers import VectorRetriever
from app.ai.chains import RAGChain
from app.ai.llm_factory import BaseLLM
from app.schemas.chat import ChatResponse, Source, SessionResponse, MessageResponse, ChatHistoryResponse

logger = logging.getLogger(__name__)


class ChatService:
    """对话管理服务"""

    def __init__(
        self,
        chat_repo: ChatRepository,
        vector_store: Chroma,
        llm: BaseLLM
    ):
        self.chat_repo = chat_repo
        self.vector_store = vector_store
        self.llm = llm
        self.retriever = VectorRetriever(vector_store)
        self.rag_chain = RAGChain(llm)

    async def query(
        self,
        question: str,
        session_id: Optional[str] = None,
        document_ids: Optional[List[int]] = None,
        top_k: int = 5
    ) -> ChatResponse:
        """
        执行问答

        Args:
            question: 用户问题
            session_id: 会话 ID
            document_ids: 限定文档 ID 列表
            top_k: 检索数量

        Returns:
            问答响应
        """
        # 1. 获取或创建会话
        if session_id:
            session = await self.chat_repo.get_session_by_id(session_id)
            if not session:
                raise SessionNotFoundException(session_id)
        else:
            session = await self.chat_repo.create_session()

        # 2. 保存用户消息
        await self.chat_repo.save_message(
            session_id=session.id,
            role="user",
            content=question
        )

        # 3. 获取对话历史
        history_messages = await self.chat_repo.get_recent_messages(
            session.id,
            limit=settings.MAX_HISTORY_LENGTH
        )
        history = [
            {"role": msg.role, "content": msg.content}
            for msg in history_messages[:-1]  # 排除刚保存的用户消息
        ]

        # 4. 检索相关文档
        contexts = self.retriever.retrieve(question, top_k=top_k)

        # 5. 过滤低相关度结果（阈值过滤）
        contexts = [
            c for c in contexts
            if getattr(c, 'score', 0.0) >= settings.MIN_SIMILARITY_THRESHOLD
        ]

        # 6. 如果指定了文档 ID，过滤结果
        if document_ids:
            contexts = [c for c in contexts if c.document_id in document_ids]

        # 7. RAG 生成答案
        answer = await self.rag_chain.arun(
            question=question,
            contexts=contexts,
            history=history
        )

        # 8. 构建来源列表
        sources = [
            Source(
                content=ctx.content[:500],
                document_name=ctx.document_name,
                document_id=ctx.document_id,
                page=ctx.page,
                score=getattr(ctx, 'score', 0.0)
            )
            for ctx in contexts
        ]

        # 9. 保存助手消息
        await self.chat_repo.save_message(
            session_id=session.id,
            role="assistant",
            content=answer,
            sources=json.dumps([s.model_dump() for s in sources], ensure_ascii=False)
        )

        return ChatResponse(
            answer=answer,
            sources=sources,
            session_id=session.session_id
        )

    async def stream_query(
        self,
        question: str,
        session_id: Optional[str] = None,
        document_ids: Optional[List[int]] = None,
        top_k: int = 5
    ) -> AsyncGenerator[str, None]:
        """
        流式问答，逐 token yield 文本片段，最后 yield sources JSON

        Yields:
            文本片段；最后一条格式为 "[SOURCES]{...json...}"
        """
        # 1. 获取或创建会话
        if session_id:
            session = await self.chat_repo.get_session_by_id(session_id)
            if not session:
                raise SessionNotFoundException(session_id)
        else:
            session = await self.chat_repo.create_session()

        # 2. 保存用户消息
        await self.chat_repo.save_message(
            session_id=session.id,
            role="user",
            content=question
        )

        # 3. 获取对话历史
        history_messages = await self.chat_repo.get_recent_messages(
            session.id,
            limit=settings.MAX_HISTORY_LENGTH
        )
        history = [
            {"role": msg.role, "content": msg.content}
            for msg in history_messages[:-1]
        ]

        # 4. 检索 + 过滤
        contexts = self.retriever.retrieve(question, top_k=top_k)
        contexts = [
            c for c in contexts
            if getattr(c, 'score', 0.0) >= settings.MIN_SIMILARITY_THRESHOLD
        ]
        if document_ids:
            contexts = [c for c in contexts if c.document_id in document_ids]

        # 5. 构建来源列表
        sources = [
            Source(
                content=ctx.content[:500],
                document_name=ctx.document_name,
                document_id=ctx.document_id,
                page=ctx.page,
                score=getattr(ctx, 'score', 0.0)
            )
            for ctx in contexts
        ]

        # 6. 用队列将同步生成器桥接为异步，避免阻塞事件循环
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        loop = asyncio.get_event_loop()

        def _produce():
            try:
                for chunk in self.rag_chain.stream(
                    question=question, contexts=contexts, history=history
                ):
                    loop.call_soon_threadsafe(queue.put_nowait, chunk)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)  # 哨兵值

        loop.run_in_executor(None, _produce)

        full_answer_parts: List[str] = []
        while True:
            chunk = await queue.get()
            if chunk is None:
                break
            full_answer_parts.append(chunk)
            yield chunk

        full_answer = "".join(full_answer_parts)

        # 7. 保存助手消息
        await self.chat_repo.save_message(
            session_id=session.id,
            role="assistant",
            content=full_answer,
            sources=json.dumps([s.model_dump() for s in sources], ensure_ascii=False)
        )

        # 8. 推送来源信息作为最后一帧
        sources_payload = json.dumps(
            {"session_id": session.session_id, "sources": [s.model_dump() for s in sources]},
            ensure_ascii=False
        )
        yield f"[SOURCES]{sources_payload}"

    async def create_session(
        self,
        title: Optional[str] = None,
        document_ids: Optional[List[int]] = None
    ) -> SessionResponse:
        """创建新会话"""
        session = await self.chat_repo.create_session(title, document_ids)
        return SessionResponse(
            id=session.id,
            session_id=session.session_id,
            title=session.title,
            message_count=session.message_count,
            created_at=session.created_at,
            updated_at=session.updated_at
        )

    async def get_history(self, session_id: str) -> ChatHistoryResponse:
        """获取对话历史"""
        session = await self.chat_repo.get_session_by_id(session_id)
        if not session:
            raise SessionNotFoundException(session_id)

        messages = await self.chat_repo.get_messages(session.id)

        message_responses = []
        for msg in messages:
            sources = None
            if msg.sources:
                try:
                    sources_data = json.loads(msg.sources)
                    sources = [Source(**s) for s in sources_data]
                except (json.JSONDecodeError, KeyError, TypeError):
                    logger.warning("Failed to parse sources for message %s", msg.id)

            message_responses.append(MessageResponse(
                id=msg.id,
                role=msg.role,
                content=msg.content,
                sources=sources,
                created_at=msg.created_at
            ))

        return ChatHistoryResponse(
            session=SessionResponse(
                id=session.id,
                session_id=session.session_id,
                title=session.title,
                message_count=session.message_count,
                created_at=session.created_at,
                updated_at=session.updated_at
            ),
            messages=message_responses
        )

    async def get_sessions(self, skip: int = 0, limit: int = 50) -> List[SessionResponse]:
        """获取会话列表"""
        sessions = await self.chat_repo.get_all_sessions(skip, limit)
        return [
            SessionResponse(
                id=s.id,
                session_id=s.session_id,
                title=s.title,
                message_count=s.message_count,
                created_at=s.created_at,
                updated_at=s.updated_at
            )
            for s in sessions
        ]

    async def delete_session(self, session_id: str) -> bool:
        """删除会话"""
        return await self.chat_repo.delete_session(session_id)
