"""
Agent 相关 API 服务
===================

对接 /agent 的两个端点。Agent 一次问答可能要跑多轮推理（意图分类 + 若干步
工具调用 + 最终生成），因此超时比普通问答宽松得多。
"""
import json
from typing import Any, Dict, Iterator, Optional

from services.api_client import api_client
from utils.config import config


class AgentService:
    """Agent 服务"""

    def query(
        self,
        question: str,
        session_id: Optional[str] = None,
        document_ids: Optional[list] = None,
    ) -> Dict[str, Any]:
        """
        非流式 Agent 问答

        Returns:
            含 answer / intent / total_steps / steps / tool_calls / prompt_chars 的结果
        """
        payload: Dict[str, Any] = {"question": question}
        if session_id:
            payload["session_id"] = session_id
        if document_ids:
            payload["document_ids"] = document_ids

        response = api_client.post(
            "/agent/query", json=payload, timeout=config.AGENT_TIMEOUT
        )
        return response.get("data", {})

    def stream_query(
        self,
        question: str,
        session_id: Optional[str] = None,
        document_ids: Optional[list] = None,
    ) -> Iterator[Dict[str, Any]]:
        """
        流式 Agent 推理，逐条产出事件

        Yields:
            {"type": "session",     "data": {"session_id": ...}}
            {"type": "intent",      "data": "<意图>"}
            {"type": "thought",     "data": "<推理文本>"}
            {"type": "action",      "data": {"name": ..., "input": ...}}
            {"type": "observation", "data": "<工具返回>"}
            {"type": "answer",      "data": "<最终回答>"}
            {"type": "done",        "data": {"total_steps": n}}
        """
        payload: Dict[str, Any] = {"question": question}
        if session_id:
            payload["session_id"] = session_id
        if document_ids:
            payload["document_ids"] = document_ids

        for raw in api_client.stream_post(
            "/agent/stream", json=payload, timeout=config.AGENT_TIMEOUT
        ):
            try:
                yield json.loads(raw)
            except json.JSONDecodeError:
                continue


# 全局服务实例
agent_service = AgentService()
