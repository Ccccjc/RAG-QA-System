"""
对话数据访问层
"""
from typing import List, Optional
from datetime import datetime
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
import uuid

from app.models.chat import ChatSession, ChatMessage


class ChatRepository:
    """对话数据访问层"""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create_session(self, title: str = None, document_ids: List[int] = None) -> ChatSession:
        """创建会话"""
        session = ChatSession(
            session_id=str(uuid.uuid4()),
            title=title or f"对话 {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            document_ids=",".join(map(str, document_ids)) if document_ids else None
        )
        self.db.add(session)
        await self.db.commit()
        await self.db.refresh(session)
        return session

    async def get_session_by_id(self, session_id: str) -> Optional[ChatSession]:
        """根据 session_id 获取会话"""
        result = await self.db.execute(
            select(ChatSession).where(
                ChatSession.session_id == session_id,
                ChatSession.is_deleted == False
            )
        )
        return result.scalar_one_or_none()

    async def get_all_sessions(self, skip: int = 0, limit: int = 50) -> List[ChatSession]:
        """获取所有会话"""
        result = await self.db.execute(
            select(ChatSession)
            .where(ChatSession.is_deleted == False)
            .order_by(ChatSession.updated_at.desc())
            .offset(skip)
            .limit(limit)
        )
        return result.scalars().all()

    async def save_message(
        self,
        session_id: int,
        role: str,
        content: str,
        sources: str = None,
        agent_scratchpad: str = None,
        intent: str = None,
        total_steps: int = None,
    ) -> ChatMessage:
        """保存消息"""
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

        # 更新会话消息数量
        await self.db.execute(
            update(ChatSession)
            .where(ChatSession.id == session_id)
            .values(message_count=ChatSession.message_count + 1)
        )
        await self.db.commit()

        return message

    async def get_messages(self, session_id: int, limit: int = 50) -> List[ChatMessage]:
        """获取会话消息"""
        result = await self.db.execute(
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.created_at.asc())
            .limit(limit)
        )
        return result.scalars().all()

    async def delete_session(self, session_id: str) -> bool:
        """删除会话"""
        result = await self.db.execute(
            update(ChatSession)
            .where(ChatSession.session_id == session_id)
            .values(is_deleted=True)
        )
        await self.db.commit()
        return result.rowcount > 0

    async def get_recent_messages(self, session_id: int, limit: int = 10) -> List[ChatMessage]:
        """获取最近的消息（用于构建对话历史）"""
        result = await self.db.execute(
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.created_at.desc())
            .limit(limit)
        )
        messages = result.scalars().all()
        return list(reversed(messages))  # 按时间正序返回
