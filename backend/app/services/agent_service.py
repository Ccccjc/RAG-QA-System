"""
Agent 服务层
============

将 ReActAgent、MemoryManager、ToolRegistry 组合为对外接口，
管理会话生命周期（从数据库加载历史、推理完毕后持久化）。

相比旧版的改进：类型注解现代化（tuple[...] / list[...] / dict[...]）。
业务逻辑（构建 Agent、加载历史、非流式/流式问答、持久化）保持不变。
"""
from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Optional

from app.ai.agents.intent_classifier import IntentClassifier
from app.ai.agents.memory_manager import MemoryManager
from app.ai.agents.react_agent import AgentResult, ReActAgent
from app.ai.llm.base import BaseLLM
from app.ai.rerank import NoOpReranker, Reranker
from app.ai.retrievers.vector_retriever import VectorRetriever
from app.ai.tools.builtin_tools import build_builtin_tools
from app.core.config import settings
from app.core.exceptions import SessionNotFoundException
from app.core.logging import get_logger
from app.core.metrics import get_metrics
from app.repositories.chat_repo import ChatRepository
from app.repositories.document_repo import DocumentRepository
from app.schemas.agent import AgentQueryResponse, AgentStepSchema

logger = get_logger(__name__)

if TYPE_CHECKING:
    from langchain_chroma import Chroma


class AgentService:
    """
    Agent 服务

    每次请求创建独立的 MemoryManager 和 ReActAgent，
    从数据库加载历史后执行推理，推理完毕后持久化。
    """

    def __init__(
        self,
        chat_repo: ChatRepository,
        document_repo: DocumentRepository,
        vector_store: Chroma,
        llm: BaseLLM,
        reranker: Optional[Reranker] = None,
    ) -> None:
        self.chat_repo = chat_repo
        self.document_repo = document_repo
        self.vector_store = vector_store
        self.llm = llm
        self.retriever = VectorRetriever(vector_store)
        # 默认空重排器：不配置就不改变任何行为
        self.reranker: Reranker = reranker or NoOpReranker()

    # ------------------------------------------------------------------ #
    # 构建
    # ------------------------------------------------------------------ #
    def _build_agent(
        self,
        document_ids: Optional[list[int]] = None,
        user_id: Optional[int] = None,
    ) -> tuple[ReActAgent, MemoryManager]:
        """构建单次请求使用的 Agent 实例

        Args:
            document_ids: 限定检索的文档 ID 列表，透传给检索工具，
                          让 Agent 遵守请求里的文档范围约束。
            user_id: 当前用户主键，用于让「查文档详情」工具也遵守数据隔离。
        """
        memory = MemoryManager(
            llm=self.llm,
            max_history=settings.MAX_HISTORY_LENGTH,
            compress_threshold=settings.AGENT_COMPRESS_THRESHOLD,
        )

        # 复用请求级异步 DocumentRepository，避免跨事件循环使用 DB 会话
        tool_registry = build_builtin_tools(
            retriever=self.retriever,
            document_repo=self.document_repo,
            document_ids=document_ids,
            user_id=user_id,
            reranker=self.reranker,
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
        """从数据库加载对话历史到 MemoryManager

        装载上限必须大于 AGENT_COMPRESS_THRESHOLD，否则内存里的消息数永远
        达不到压缩阈值，「情节记忆压缩」这条分支不可达，三层记忆会退化成
        两层——这正是旧版的问题所在。
        """
        messages = await self.chat_repo.get_recent_messages(
            session_db_id, limit=settings.AGENT_HISTORY_LOAD_LIMIT
        )
        memory.load_from_db(
            [{"role": m.role, "content": m.content} for m in messages]
        )

    # ------------------------------------------------------------------ #
    # 非流式
    # ------------------------------------------------------------------ #
    async def query(
        self,
        question: str,
        session_id: Optional[str] = None,
        document_ids: Optional[list[int]] = None,
        user_id: Optional[int] = None,
    ) -> AgentQueryResponse:
        """执行 Agent 推理，返回完整结果"""
        session = await self._get_or_create_session(session_id, user_id)

        agent, memory = self._build_agent(document_ids, user_id)
        await self._load_history_into_memory(session.id, memory)

        await self.chat_repo.save_message(
            session_id=session.id, role="user", content=question
        )

        result: AgentResult = await agent.run(question)
        self._record_agent_metrics(result.intent, result.total_steps, result.tool_calls)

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
            tool_calls=result.tool_calls,
            prompt_chars=result.prompt_chars,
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

    # ------------------------------------------------------------------ #
    # 流式
    # ------------------------------------------------------------------ #
    async def stream_query(
        self,
        question: str,
        session_id: Optional[str] = None,
        document_ids: Optional[list[int]] = None,
        user_id: Optional[int] = None,
    ) -> AsyncGenerator[dict, None]:
        """流式 Agent 推理，yield 事件字典"""
        session = await self._get_or_create_session(session_id, user_id)

        agent, memory = self._build_agent(document_ids, user_id)
        await self._load_history_into_memory(session.id, memory)

        await self.chat_repo.save_message(
            session_id=session.id, role="user", content=question
        )

        # 先下发会话 ID：流式响应没有统一响应体，客户端必须拿到它
        # 才能在下一轮续上同一个会话（否则每轮都会新建会话，多轮对话断裂）
        yield {"type": "session", "data": {"session_id": session.session_id}}

        answer_parts: list[str] = []
        intent_val = "knowledge_query"
        total_steps_val = 0
        tool_calls_val = 0

        async for event in agent.stream(question):
            if event["type"] == "intent":
                intent_val = event["data"]
            elif event["type"] == "answer":
                answer_parts.append(event["data"])
            elif event["type"] == "action":
                tool_calls_val += 1
            elif event["type"] == "done":
                total_steps_val = event["data"].get("total_steps", 0)
            yield event

        full_answer = "".join(answer_parts)
        self._record_agent_metrics(intent_val, total_steps_val, tool_calls_val)
        await self.chat_repo.save_message(
            session_id=session.id,
            role="assistant",
            content=full_answer,
            agent_scratchpad=memory.get_scratchpad(),
            intent=intent_val,
            total_steps=total_steps_val,
        )

    # ------------------------------------------------------------------ #
    # 内部
    # ------------------------------------------------------------------ #
    @staticmethod
    def _record_agent_metrics(intent: str, total_steps: int, tool_calls: int) -> None:
        """记录一次 Agent 运行的成本指标（非流式与流式共用）"""
        metrics = get_metrics()
        metrics.incr("agent_runs_total")
        metrics.incr(f"agent_runs_total{{intent={intent}}}")
        metrics.incr("agent_steps_total", total_steps)
        metrics.incr("agent_tool_calls_total", tool_calls)

    async def _get_or_create_session(
        self, session_id: Optional[str], user_id: Optional[int] = None
    ):
        if session_id:
            session = await self.chat_repo.get_session_by_id(session_id, user_id)
            if not session:
                raise SessionNotFoundException(session_id)
            return session
        return await self.chat_repo.create_session(user_id=user_id)
