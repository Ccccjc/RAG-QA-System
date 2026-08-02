"""
文档相关 Schema
"""
from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


class DocumentCreate(BaseModel):
    """文档创建请求"""
    filename: str = Field(..., description="文件名")
    file_type: str = Field(..., description="文件类型")


class DocumentResponse(BaseModel):
    """文档响应"""
    id: int
    filename: str
    file_type: str
    file_size: int
    chunk_count: int
    status: str
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class DocumentListResponse(BaseModel):
    """文档列表响应"""
    documents: List[DocumentResponse]
    total: int


class DocumentChunk(BaseModel):
    """文档块"""
    id: str
    content: str
    document_id: int
    document_name: str
    page: Optional[int] = None
    score: float = 0.0
    metadata: Dict[str, Any] = Field(default_factory=dict)
