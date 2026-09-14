"""
对话数据访问层
==============

封装 chat_sessions / chat_messages 两张表的 CRUD。
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.chat import ChatMessage, ChatSession


def _session_title() -> str:
    """生成默认会话标题"""
    return f"对话 {datetime.now(timezone.utc).replace(tzinfo=None).strftime('%Y-%m-%d %H:%M')}"


class ChatRepository:
    """对话数据访问层

    所有查询都接受 ``user_id``：传具体值即按用户隔离（鉴权开启时），
    传 None 表示不过滤（鉴权关闭/单租户开发模式）。
    """

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def create_session(
        self,
        title: Optional[str] = None,
        document_ids: Optional[list[int]] = None,
        user_id: Optional[int] = None,
    ) -> ChatSession:
        """创建会话"""
        session = ChatSession(
            session_id=str(uuid.uuid4()),
            title=title or _session_title(),
            document_ids=",".join(map(str, document_ids)) if document_ids else None,
            user_id=user_id,
        )
        self.db.add(session)
        await self.db.commit()
        await self.db.refresh(session)
        return session

    async def get_session_by_id(
        self, session_id: str, user_id: Optional[int] = None
    ) -> Optional[ChatSession]:
        """根据对外 session_id 获取会话（可按用户收窄）"""
        conditions = [
            ChatSession.session_id == session_id,
            ChatSession.is_deleted.is_(False),
        ]
        if user_id is not None:
            conditions.append(ChatSession.user_id == user_id)
        result = await self.db.execute(select(ChatSession).where(*conditions))
        return result.scalar_one_or_none()

    async def get_all_sessions(
        self, skip: int = 0, limit: int = 50, user_id: Optional[int] = None
    ) -> list[ChatSession]:
        """获取会话列表（按更新时间倒序，可按用户收窄）"""
        conditions = [ChatSession.is_deleted.is_(False)]
        if user_id is not None:
            conditions.append(ChatSession.user_id == user_id)
        result = await self.db.execute(
            select(ChatSession)
            .where(*conditions)
            .order_by(ChatSession.updated_at.desc())
            .offset(skip)
            .limit(limit)
        )
        return list(result.scalars().all())

    async def save_message(
        self,
        session_id: int,
        role: str,
        content: str,
        sources: Optional[str] = None,
        agent_scratchpad: Optional[str] = None,
        intent: Optional[str] = None,
        total_steps: Optional[int] = None,
    ) -> ChatMessage:
        """保存消息，并同步递增会话的消息计数"""
        message = ChatMessage(
            session_id=session_id,
            role=role,
            content=content,
            sources=sources,
            agent_scratchpad=agent_scratchpad,
            intent=intent,
            total_steps=total_steps,
        )
        self.db.add(message)
        await self.db.commit()
        await self.db.refresh(message)

        await self.db.execute(
            update(ChatSession)
            .where(ChatSession.id == session_id)
            .values(message_count=ChatSession.message_count + 1)
        )
        await self.db.commit()

        return message

    async def get_messages(
        self, session_id: int, limit: int = 50
    ) -> list[ChatMessage]:
        """获取会话消息（按创建时间正序）"""
        result = await self.db.execute(
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.created_at.asc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def get_recent_messages(
        self, session_id: int, limit: int = 10
    ) -> list[ChatMessage]:
        """获取最近的消息（用于构建对话历史），按时间正序返回"""
        result = await self.db.execute(
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.created_at.desc())
            .limit(limit)
        )
        messages = list(result.scalars().all())
        return list(reversed(messages))

    async def delete_session(self, session_id: str, user_id: Optional[int] = None) -> bool:
        """软删除会话（可按用户收窄，避免越权删除他人会话）"""
        conditions = [ChatSession.session_id == session_id]
        if user_id is not None:
            conditions.append(ChatSession.user_id == user_id)
        result = await self.db.execute(
            update(ChatSession).where(*conditions).values(is_deleted=True)
        )
        await self.db.commit()
        return result.rowcount > 0
