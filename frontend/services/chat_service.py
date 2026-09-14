"""
对话相关 API 服务
"""
import json
from typing import List, Dict, Any, Optional, Iterator
import streamlit as st

from services.api_client import api_client, APIError
from utils.config import config


class ChatService:
    """对话服务"""

    def query(self, question: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        """
        发起问答

        Args:
            question: 用户问题
            session_id: 会话 ID（可选）

        Returns:
            问答结果，包含答案和来源
        """
        try:
            payload = {"question": question}
            if session_id:
                payload["session_id"] = session_id

            response = api_client.post(
                "/chat/query",
                json=payload,
                timeout=config.QUERY_TIMEOUT
            )
            return response.get("data", {})
        except APIError as e:
            raise e

    def stream_query(
        self,
        question: str,
        session_id: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> Iterator[Dict[str, Any]]:
        """
        流式问答，逐条产出结构化事件

        Yields:
            {"type": "delta",   "data": "<文本片段>"}
            {"type": "sources", "data": {"session_id": ..., "sources": [...]}}
        """
        payload: Dict[str, Any] = {"question": question}
        if session_id:
            payload["session_id"] = session_id
        if top_k:
            payload["top_k"] = top_k

        for raw in api_client.stream_post(
            "/chat/stream", json=payload, timeout=config.QUERY_TIMEOUT
        ):
            try:
                yield json.loads(raw)
            except json.JSONDecodeError:
                # 非法帧直接跳过，不因一条坏帧中断整个回答
                continue

    def create_session(self, title: Optional[str] = None) -> Dict[str, Any]:
        """
        创建新会话

        Args:
            title: 会话标题（可选）

        Returns:
            会话信息
        """
        try:
            payload = {}
            if title:
                payload["title"] = title

            response = api_client.post("/chat/sessions", json=payload)
            return response.get("data", {})
        except APIError as e:
            st.error(f"创建会话失败: {e.message}")
            return {}

    def get_sessions(self) -> List[Dict[str, Any]]:
        """
        获取会话列表

        Returns:
            会话列表
        """
        try:
            response = api_client.get("/chat/sessions")
            return response.get("data", [])
        except APIError as e:
            st.error(f"获取会话列表失败: {e.message}")
            return []

    def get_history(self, session_id: str) -> Dict[str, Any]:
        """
        获取对话历史

        Args:
            session_id: 会话 ID

        Returns:
            对话历史
        """
        try:
            response = api_client.get(f"/chat/sessions/{session_id}")
            return response.get("data", {})
        except APIError as e:
            st.error(f"获取对话历史失败: {e.message}")
            return {}

    def delete_session(self, session_id: str) -> bool:
        """
        删除会话

        Args:
            session_id: 会话 ID

        Returns:
            是否成功
        """
        try:
            api_client.delete(f"/chat/sessions/{session_id}")
            return True
        except APIError as e:
            st.error(f"删除会话失败: {e.message}")
            return False


# 全局服务实例
chat_service = ChatService()
