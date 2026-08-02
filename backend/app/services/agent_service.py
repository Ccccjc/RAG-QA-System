"""
Agent 服务层

将 ReActAgent、MemoryManager、ToolRegistry 组合为对外接口，
管理会话生命周期（从数据库加载历史、推理完毕后持久化）。
"""
from __future__ import annotations

import json
import logging
from typing import AsyncGenerator, List, Optional

from langchain_community.vectorstores import Chroma
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.agents.intent_classifier import IntentClassifier
from app.ai.agents.memory_manager import MemoryManager
from app.ai.agents.react_agent import AgentResult, ReActAgent
from app.ai.llm_factory import BaseLLM
from app.ai.retrievers.vector_retriever import VectorRetriever
from app.ai.tools.builtin_tools import build_builtin_tools
from app.core.config import settings
from app.core.exceptions import SessionNotFoundException
from app.repositories.chat_repo import ChatRepository
from app.repositories.document_repo import DocumentRepository
from app.schemas.agent import AgentQueryResponse, AgentStepSchema

logger = logging.getLogger(__name__)


class AgentService:
    """
    Agent 服务

    每次请求创建独立的 MemoryManager 和 ReActAgent，
    从数据库加载历史后执行推理，推理完毕后将结果持久化。
    """

    def __init__(
        self,
        chat_repo: ChatRepository,
        document_repo: DocumentRepository,
        vector_store: Chroma,
        llm: BaseLLM,
    ):
        self.chat_repo = chat_repo
        self.document_repo = document_repo
        self.vector_store = vector_store
        self.llm = llm
        self.retriever = VectorRetriever(vector_store)

    def _build_agent(self) -> tuple[ReActAgent, MemoryManager]:
        """构建单次请求使用的 Agent 实例"""
        memory = MemoryManager(
            llm=self.llm,
            max_history=settings.MAX_HISTORY_LENGTH,
            compress_threshold=settings.AGENT_COMPRESS_THRESHOLD,
        )

        def get_doc_sync(doc_id: int):
            """同步获取文档（在线程池中调用，不在事件循环内）"""
            import asyncio
            loop = asyncio.new_event_loop()
            try:
                return loop.run_until_complete(self.document_repo.get_by_id(doc_id))
            finally:
                loop.close()

        tool_registry = build_builtin_tools(
            retriever=self.retriever,
            document_repo_sync_getter=get_doc_sync,
        )
        intent_classifier = IntentClassifier(self.llm)
        agent = ReActAgent(
            llm=self.llm,
            tool_registry=tool_registry,
            intent_classifier=intent_classifier,
            memory_manager=memory,
        )
        return agent, memory

    async def _load_history_into_memory(
        self, session_db_id: int, memory: MemoryManager
    ) -> None:
        """从数据库加载对话历史到 MemoryManager"""
        messages = await self.chat_repo.get_recent_messages(
            session_db_id, limit=settings.MAX_HISTORY_LENGTH
        )
        memory.load_from_db([
            {"role": m.role, "content": m.content} for m in messages
        ])

    # ── 非流式问答 ────────────────────────────────────────────────

    async def query(
        self,
        question: str,
        session_id: Optional[str] = None,
        document_ids: Optional[List[int]] = None,
    ) -> AgentQueryResponse:
        """执行 Agent 推理，返回完整结果"""
        session = await self._get_or_create_session(session_id)

        agent, memory = self._build_agent()
        await self._load_history_into_memory(session.id, memory)

        # 保存用户消息
        await self.chat_repo.save_message(
            session_id=session.id,
            role="user",
            content=question,
        )

        result: AgentResult = await agent.run(question)

        # 持久化助手消息（含推理过程）
        await self.chat_repo.save_message(
            session_id=session.id,
            role="assistant",
            content=result.answer,
            agent_scratchpad=result.scratchpad,
            intent=result.intent,
            total_steps=result.total_steps,
        )

        return AgentQueryResponse(
            answer=result.answer,
            session_id=session.session_id,
            intent=result.intent,
            total_steps=result.total_steps,
            steps=[
                AgentStepSchema(
                    thought=s.thought,
                    action=s.action,
                    action_input=s.action_input,
                    observation=s.observation,
                    is_final=s.is_final,
                )
                for s in result.steps
            ],
        )

    # ── 流式问答 ────────────────────────────────────────────────

    async def stream_query(
        self,
        question: str,
        session_id: Optional[str] = None,
        document_ids: Optional[List[int]] = None,
    ) -> AsyncGenerator[dict, None]:
        """流式 Agent 推理，yield 事件字典"""
        session = await self._get_or_create_session(session_id)

        agent, memory = self._build_agent()
        await self._load_history_into_memory(session.id, memory)

        await self.chat_repo.save_message(
            session_id=session.id,
            role="user",
            content=question,
        )

        answer_parts: list[str] = []
        intent_val = "knowledge_query"
        total_steps_val = 0

        async for event in agent.stream(question):
            if event["type"] == "intent":
                intent_val = event["data"]
            elif event["type"] == "answer":
                answer_parts.append(event["data"])
            elif event["type"] == "done":
                total_steps_val = event["data"].get("total_steps", 0)
            yield event

        full_answer = "".join(answer_parts)
        await self.chat_repo.save_message(
            session_id=session.id,
            role="assistant",
            content=full_answer,
            agent_scratchpad=memory.get_scratchpad(),
            intent=intent_val,
            total_steps=total_steps_val,
        )

    # ── 内部 ────────────────────────────────────────────────────

    async def _get_or_create_session(self, session_id: Optional[str]):
        if session_id:
            session = await self.chat_repo.get_session_by_id(session_id)
            if not session:
                raise SessionNotFoundException(session_id)
            return session
        return await self.chat_repo.create_session()
