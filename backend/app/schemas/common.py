"""
通用响应 Schema
"""
from typing import Generic, TypeVar, List, Optional
from pydantic import BaseModel

T = TypeVar("T")


class BaseResponse(BaseModel):
    """基础响应"""
    code: int = 200
    message: str = "success"

    class Config:
        from_attributes = True


class DataResponse(BaseResponse, Generic[T]):
    """数据响应"""
    data: Optional[T] = None


class PaginatedResponse(BaseResponse, Generic[T]):
    """分页响应"""
    data: List[T]
    total: int
    page: int
    page_size: int
    total_pages: int

    class Config:
        from_attributes = True


class ErrorResponse(BaseModel):
    """错误响应"""
    code: int
    message: str
    detail: Optional[str] = None
