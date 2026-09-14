"""
对话管理服务
============

简单 RAG 问答（非流式/流式）与会话管理。

相比旧版的改进
--------------
1. **检索走异步 aretrieve**：不再在线程池里阻塞检索
2. **流式走 RAGChain.astream**：直接用 LLM 原生异步流式，
   去掉旧版手写的 asyncio.Queue 桥接（生产者线程 + 哨兵值）
3. **保留阈值过滤与 NO_CONTEXT_ANSWER 逻辑**
   「检索结果全低于阈值时不调用 LLM、返回明确提示」是旧版的关键正确性
   设计（防止 LLM 用参数知识编一个没有出处的答案），原样保留。
"""
from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Optional

from app.ai.chains.rag_chain import RAGChain
from app.ai.llm.base import BaseLLM
from app.ai.rerank import NoOpReranker, Reranker
from app.ai.retrievers.vector_retriever import VectorRetriever
from app.core.config import settings
from app.core.exceptions import SessionNotFoundException
from app.core.logging import get_logger
from app.repositories.chat_repo import ChatRepository
from app.schemas.chat import (
    ChatHistoryResponse,
    ChatResponse,
    MessageResponse,
    SessionResponse,
    Source,
)

logger = get_logger(__name__)

if TYPE_CHECKING:
    from langchain_chroma import Chroma

# 检索结果全部低于阈值时的统一回复。
# 这种情况下绝不能把空上下文丢给 LLM：模型会用参数知识编一个答案，
# 而 sources 又为空，用户看到的是「没有出处但很像回事」的回答，
# 恰好摧毁 RAG 的立身之本。
NO_CONTEXT_ANSWER = (
    "未在知识库中检索到与问题相关的内容，无法基于现有文档作答。"
    "请尝试换个说法，或先上传相关文档。"
)


class ChatService:
    """对话管理服务"""

    def __init__(
        self,
        chat_repo: ChatRepository,
        vector_store: Chroma,
        llm: BaseLLM,
        reranker: Optional[Reranker] = None,
        is_mock_embedding: bool = False,
    ) -> None:
        self.chat_repo = chat_repo
        self.vector_store = vector_store
        self.llm = llm
        self.retriever = VectorRetriever(vector_store)
        self.rag_chain = RAGChain(llm)
        # 默认空重排器：不配置就不改变任何行为
        self.reranker: Reranker = reranker or NoOpReranker()
        self.is_mock_embedding = is_mock_embedding
        if is_mock_embedding:
            logger.info(
                "Mock Embedding 生效：相似度阈值切换为 %.2f"
                "（Mock 为词法重叠向量，余弦量纲低于真实 Embedding）",
                settings.MIN_SIMILARITY_THRESHOLD_MOCK,
            )

    @property
    def similarity_threshold(self) -> float:
        """
        当前生效的相似度阈值

        Mock 向量与真实 Embedding 的量纲不同，必须用各自标定的阈值——
        否则无 Key 的演示里相关片段会被真实阈值全部过滤掉。
        """
        return (
            settings.MIN_SIMILARITY_THRESHOLD_MOCK
            if self.is_mock_embedding
            else settings.MIN_SIMILARITY_THRESHOLD
        )

    # ------------------------------------------------------------------ #
    # 检索管线
    # ------------------------------------------------------------------ #
    async def _retrieve_contexts(
        self,
        question: str,
        top_k: int,
        document_ids: Optional[list[int]],
        user_id: Optional[int],
    ) -> list:
        """
        检索 → 阈值筛选 →（可选）重排 → 截断到 top_k

        顺序说明：阈值作用在**向量相似度**上，重排只改顺序不改分，
        因此开启重排不会改变 ``MIN_SIMILARITY_THRESHOLD`` 的语义
        （不会把 LLM 打分的量纲和余弦混用同一个阈值）。

        重排开启时先取更大的候选池，否则重排没有选择空间。
        """
        fetch_k = (
            max(top_k, settings.RERANK_CANDIDATES)
            if self.reranker.is_active
            else top_k
        )
        candidates = await self.retriever.aretrieve(
            question, top_k=fetch_k, user_id=user_id
        )
        kept = self._select_contexts(candidates, document_ids)

        if self.reranker.is_active and kept:
            kept = await self.reranker.rerank(question, kept)

        return kept[:top_k]

    # ------------------------------------------------------------------ #
    # 上下文筛选
    # ------------------------------------------------------------------ #
    def _select_contexts(self, contexts: list, document_ids: Optional[list[int]] = None) -> list:
        """
        按文档范围 + 相似度阈值筛选上下文。

        先按 document_ids 收窄范围，再对范围内结果应用阈值，
        这样阈值只作用在用户真正限定的文档上。
        """
        if document_ids:
            contexts = [c for c in contexts if c.document_id in document_ids]

        threshold = self.similarity_threshold
        if contexts:
            scores = [round(getattr(c, "score", 0.0), 4) for c in contexts]
            logger.info("检索得分 scores=%s threshold=%.2f", scores, threshold)

        kept = [
            c for c in contexts if getattr(c, "score", 0.0) >= threshold
        ]
        if not kept and contexts:
            logger.warning(
                "检索结果全部低于阈值 %.2f（最高分 %.4f），已放弃生成",
                threshold,
                max(getattr(c, "score", 0.0) for c in contexts),
            )
        return kept

    # ------------------------------------------------------------------ #
    # 非流式问答
    # ------------------------------------------------------------------ #
    async def query(
        self,
        question: str,
        session_id: Optional[str] = None,
        document_ids: Optional[list[int]] = None,
        top_k: int = 5,
        user_id: Optional[int] = None,
    ) -> ChatResponse:
        """执行问答（user_id 非空时按用户隔离会话）"""
        # 1. 获取或创建会话
        session = await self._get_or_create_session(session_id, user_id)

        # 2. 保存用户消息
        await self.chat_repo.save_message(
            session_id=session.id, role="user", content=question
        )

        # 3. 获取对话历史（排除刚保存的用户消息）
        history = await self._load_history(session.id)

        # 4. 检索 + 筛选 +（可选）重排
        contexts = await self._retrieve_contexts(
            question, top_k, document_ids, user_id
        )

        # 5. 无可用上下文时不调用 LLM
        if not contexts:
            await self.chat_repo.save_message(
                session_id=session.id, role="assistant", content=NO_CONTEXT_ANSWER
            )
            return ChatResponse(
                answer=NO_CONTEXT_ANSWER,
                sources=[],
                session_id=session.session_id,
            )

        # 6. RAG 生成
        answer = await self.rag_chain.arun(
            question=question, contexts=contexts, history=history
        )

        # 7. 构建来源
        sources = self._build_sources(contexts)

        # 8. 保存助手消息
        await self._save_assistant(session.id, answer, sources)

        return ChatResponse(
            answer=answer, sources=sources, session_id=session.session_id
        )

    # ------------------------------------------------------------------ #
    # 流式问答
    # ------------------------------------------------------------------ #
    async def stream_query(
        self,
        question: str,
        session_id: Optional[str] = None,
        document_ids: Optional[list[int]] = None,
        top_k: int = 5,
        user_id: Optional[int] = None,
    ) -> AsyncGenerator[dict, None]:
        """
        流式问答，逐段 yield **结构化事件**（与 /agent/stream 保持一致）。

        事件类型：
            {"type": "delta",   "data": "<文本片段>"}          —— 正文增量
            {"type": "sources", "data": {"session_id": ..., "sources": [...]}}

        为什么返回结构化事件而不是裸文本：
            SSE 规范中 `data:` 之后遇换行即为帧边界。若把 LLM 原始 token
            直接拼进 `data: {chunk}`，只要 chunk 含换行（模型输出段落时分隔
            符极高频），就会产生 `data: \n\n\n` —— 第二个换行之后的内容没有
            `data:` 前缀，被客户端按未知字段丢弃，表现为「流式回答里所有
            换行消失」。改为 JSON 编码后换行被转义为 `\\n`，不再破坏帧结构。
        """
        session = await self._get_or_create_session(session_id, user_id)
        await self.chat_repo.save_message(
            session_id=session.id, role="user", content=question
        )
        history = await self._load_history(session.id)

        contexts = await self._retrieve_contexts(
            question, top_k, document_ids, user_id
        )

        if not contexts:
            await self.chat_repo.save_message(
                session_id=session.id, role="assistant", content=NO_CONTEXT_ANSWER
            )
            yield {"type": "delta", "data": NO_CONTEXT_ANSWER}
            yield {
                "type": "sources",
                "data": {"session_id": session.session_id, "sources": []},
            }
            return

        sources = self._build_sources(contexts)

        # 原生异步流式，逐段 yield（不再用队列桥接）
        answer_parts: list[str] = []
        async for chunk in self.rag_chain.astream(
            question=question, contexts=contexts, history=history
        ):
            answer_parts.append(chunk)
            yield {"type": "delta", "data": chunk}

        full_answer = "".join(answer_parts)
        await self._save_assistant(session.id, full_answer, sources)

        yield {
            "type": "sources",
            "data": {
                "session_id": session.session_id,
                "sources": [s.model_dump() for s in sources],
            },
        }

    # ------------------------------------------------------------------ #
    # 会话管理
    # ------------------------------------------------------------------ #
    async def create_session(
        self,
        title: Optional[str] = None,
        document_ids: Optional[list[int]] = None,
        user_id: Optional[int] = None,
    ) -> SessionResponse:
        """创建新会话"""
        session = await self.chat_repo.create_session(title, document_ids, user_id)
        return self._to_session_response(session)

    async def get_sessions(
        self, skip: int = 0, limit: int = 50, user_id: Optional[int] = None
    ) -> list[SessionResponse]:
        """获取会话列表（按用户收窄）"""
        sessions = await self.chat_repo.get_all_sessions(skip, limit, user_id)
        return [self._to_session_response(s) for s in sessions]

    async def get_history(
        self, session_id: str, user_id: Optional[int] = None
    ) -> ChatHistoryResponse:
        """获取对话历史（按用户收窄）"""
        session = await self.chat_repo.get_session_by_id(session_id, user_id)
        if not session:
            raise SessionNotFoundException(session_id)

        messages = await self.chat_repo.get_messages(session.id)
        message_responses = []
        for msg in messages:
            sources = None
            if msg.sources:
                try:
                    sources = [Source(**s) for s in json.loads(msg.sources)]
                except (json.JSONDecodeError, TypeError, KeyError):
                    logger.warning("解析消息 %s 的来源失败", msg.id)
            message_responses.append(
                MessageResponse(
                    id=msg.id,
                    role=msg.role,
                    content=msg.content,
                    sources=sources,
                    created_at=msg.created_at,
                )
            )

        return ChatHistoryResponse(
            session=self._to_session_response(session),
            messages=message_responses,
        )

    async def delete_session(self, session_id: str, user_id: Optional[int] = None) -> bool:
        """删除会话（按用户收窄，避免越权删除）"""
        return await self.chat_repo.delete_session(session_id, user_id)

    # ------------------------------------------------------------------ #
    # 内部
    # ------------------------------------------------------------------ #
    async def _get_or_create_session(
        self, session_id: Optional[str], user_id: Optional[int] = None
    ):
        if session_id:
            session = await self.chat_repo.get_session_by_id(session_id, user_id)
            if not session:
                raise SessionNotFoundException(session_id)
            return session
        return await self.chat_repo.create_session(user_id=user_id)

    async def _load_history(self, session_db_id: int) -> list[dict]:
        """加载最近历史（排除当前这条用户消息）"""
        history_messages = await self.chat_repo.get_recent_messages(
            session_db_id, limit=settings.MAX_HISTORY_LENGTH
        )
        return [
            {"role": msg.role, "content": msg.content}
            for msg in history_messages[:-1]
        ]

    async def _save_assistant(
        self, session_db_id: int, answer: str, sources: list[Source]
    ) -> None:
        await self.chat_repo.save_message(
            session_id=session_db_id,
            role="assistant",
            content=answer,
            sources=json.dumps(
                [s.model_dump() for s in sources], ensure_ascii=False
            ),
        )

    @staticmethod
    def _build_sources(contexts: list) -> list[Source]:
        return [
            Source(
                content=ctx.content[:500],
                document_name=ctx.document_name,
                document_id=ctx.document_id,
                page=ctx.page,
                score=getattr(ctx, "score", 0.0),
            )
            for ctx in contexts
        ]

    @staticmethod
    def _to_session_response(session) -> SessionResponse:
        return SessionResponse(
            id=session.id,
            session_id=session.session_id,
            title=session.title,
            message_count=session.message_count,
            created_at=session.created_at,
            updated_at=session.updated_at,
        )
