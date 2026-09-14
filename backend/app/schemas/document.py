"""
文档相关 Schema
===============

Pydantic 2.x：model_config 替代 class Config。
时间字段统一用 datetime.utcnow 生成的 naive UTC（与 DB 一致），
在 Python 3.12 起 utcnow 已废弃，这里用 timezone 安全版本。
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


def _utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class DocumentCreate(BaseModel):
    """文档创建请求"""

    filename: str = Field(..., description="文件名")
    file_type: str = Field(..., description="文件类型")


class DocumentResponse(BaseModel):
    """文档响应"""

    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    file_type: str
    file_size: int
    chunk_count: int
    status: str
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class DocumentListResponse(BaseModel):
    """文档列表响应"""

    documents: list[DocumentResponse]
    total: int


class DocumentChunk(BaseModel):
    """文档块（检索结果）"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str
    content: str
    document_id: int
    document_name: str
    page: Optional[int] = None
    score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
