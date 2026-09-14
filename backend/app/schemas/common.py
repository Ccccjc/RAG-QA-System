"""
通用响应 Schema
================

统一 API 响应包裹结构。使用 Pydantic 2.x 的 model_config（旧版
class Config 已废弃）。

响应约定：
    { "code": 200, "message": "success", "data": {...} }
错误时由全局异常处理器返回：
    { "detail": {"code": ..., "message": ..., "detail": ...} }
"""
from __future__ import annotations

from typing import Generic, Optional, TypeVar

from pydantic import BaseModel, ConfigDict

T = TypeVar("T")


class BaseResponse(BaseModel):
    """基础响应"""

    model_config = ConfigDict(from_attributes=True)

    code: int = 200
    message: str = "success"


class DataResponse(BaseResponse, Generic[T]):
    """数据响应"""

    data: Optional[T] = None


class PaginatedResponse(BaseResponse, Generic[T]):
    """分页响应"""

    model_config = ConfigDict(from_attributes=True)

    data: list[T]
    total: int
    page: int
    page_size: int
    total_pages: int


class ErrorResponse(BaseModel):
    """错误响应（供文档展示，实际错误由异常处理器产出）"""

    code: int
    message: str
    detail: Optional[str] = None
