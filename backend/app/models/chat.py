"""
对话数据模型
============

对应 `chat_sessions` 与 `chat_messages` 两张表。

- `chat_sessions`：一次多轮会话，`session_id` 是对外暴露的 UUID 字符串，
  `id` 是内部自增主键（消息表外键引用的是 `id`）。
- `chat_messages`：单条消息。除 `content` 外还保存溯源与 Agent 推理过程：
    - `sources`          RAG 路径的引用来源（JSON 字符串）
    - `agent_scratchpad` Agent 路径的完整 Thought/Action/Observation 序列
    - `intent`           意图分类结果
    - `total_steps`      Agent 实际推理步数

`MessageRole` 保留为 Python 枚举，仅用于语义表达；
数据库列仍存字符串，与旧数据兼容（不再使用 SQLAlchemy 的 Enum 类型，
避免 MySQL/SQLite 对枚举实现的差异）。
"""
from __future__ import annotations

import enum
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, SoftDeleteMixin, TimestampMixin, utc_now


class MessageRole(str, enum.Enum):
    """消息角色"""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class ChatSession(Base, TimestampMixin, SoftDeleteMixin):
    """对话会话模型"""

    __tablename__ = "chat_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False, index=True, comment="会话ID(UUID)"
    )
    title: Mapped[str | None] = mapped_column(String(255), nullable=True, comment="会话标题")
    document_ids: Mapped[str | None] = mapped_column(
        String(512), nullable=True, comment="关联文档ID列表(逗号分隔)"
    )
    message_count: Mapped[int] = mapped_column(Integer, default=0, comment="消息数量")

    # 归属用户；鉴权关闭时为 NULL（单租户/开发模式），开启后用于数据隔离
    user_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
        comment="所属用户ID",
    )

    # 关联消息：仅作 ORM 级联声明。
    #   lazy="raise"          —— 会话列表等场景绝不应隐式加载全部消息。
    #       旧版用 selectin，会把每个会话的全部消息正文（含大字段
    #       agent_scratchpad）一起拉出来，会话越多、历史越长越慢。
    #       需要消息时一律走 ChatRepository.get_messages 显式查询。
    #   passive_deletes=True  —— 硬删除交给数据库的 ON DELETE CASCADE，
    #       不让 ORM 先把子集合加载进内存。
    messages: Mapped[list["ChatMessage"]] = relationship(
        "ChatMessage",
        back_populates="session",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )

    def __repr__(self) -> str:
        return f"<ChatSession(id={self.id}, session_id={self.session_id!r})>"


class ChatMessage(Base):
    """对话消息模型"""

    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("chat_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="会话ID",
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False, comment="角色: user/assistant")
    content: Mapped[str] = mapped_column(Text, nullable=False, comment="消息内容")

    sources: Mapped[str | None] = mapped_column(Text, nullable=True, comment="引用来源(JSON)")
    agent_scratchpad: Mapped[str | None] = mapped_column(
        Text, nullable=True, comment="Agent推理过程(Thought/Action/Observation序列)"
    )
    intent: Mapped[str | None] = mapped_column(String(30), nullable=True, comment="意图分类结果")
    total_steps: Mapped[int | None] = mapped_column(Integer, nullable=True, comment="Agent推理步数")

    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=utc_now, comment="创建时间"
    )

    session: Mapped["ChatSession"] = relationship(
        "ChatSession", back_populates="messages", lazy="raise"
    )

    def __repr__(self) -> str:
        return f"<ChatMessage(id={self.id}, role={self.role!r})>"
