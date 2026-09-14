"""
对话相关 Schema
===============

Pydantic 2.x：model_config 替代 class Config。
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


def _utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Source(BaseModel):
    """引用来源"""

    content: str = Field(..., description="引用内容")
    document_name: str = Field(..., description="来源文档名")
    document_id: int = Field(..., description="文档ID")
    page: Optional[int] = Field(None, description="页码")
    score: float = Field(..., description="相似度分数")


class ChatRequest(BaseModel):
    """问答请求"""

    question: str = Field(..., min_length=1, max_length=2000, description="用户问题")
    session_id: Optional[str] = Field(None, description="会话ID，不传则创建新会话")
    document_ids: Optional[list[int]] = Field(None, description="限定检索的文档ID列表")
    top_k: Optional[int] = Field(5, ge=1, le=20, description="检索文档数量")


class ChatResponse(BaseModel):
    """问答响应"""

    model_config = ConfigDict(from_attributes=True)

    answer: str = Field(..., description="生成的答案")
    sources: list[Source] = Field(default_factory=list, description="引用来源")
    session_id: str = Field(..., description="会话ID")
    created_at: datetime = Field(default_factory=_utc_now, description="创建时间")


class SessionCreate(BaseModel):
    """创建会话请求"""

    title: Optional[str] = Field(None, description="会话标题")
    document_ids: Optional[list[int]] = Field(None, description="关联文档ID列表")


class SessionResponse(BaseModel):
    """会话响应"""

    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: str
    title: Optional[str]
    message_count: int
    created_at: datetime
    updated_at: datetime


class MessageResponse(BaseModel):
    """消息响应"""

    model_config = ConfigDict(from_attributes=True)

    id: int
    role: str
    content: str
    sources: Optional[list[Source]] = None
    created_at: datetime


class ChatHistoryResponse(BaseModel):
    """对话历史响应"""

    session: SessionResponse
    messages: list[MessageResponse]
