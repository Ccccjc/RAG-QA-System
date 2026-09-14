"""
用户与认证相关 Schema
=====================

Pydantic 2.x：model_config 替代 class Config。
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class UserRegister(BaseModel):
    """用户注册请求"""

    username: str = Field(..., min_length=2, max_length=50, description="用户名")
    email: str = Field(..., min_length=3, max_length=100, description="邮箱")
    password: str = Field(..., min_length=6, max_length=128, description="密码")


class UserLogin(BaseModel):
    """用户登录请求"""

    username: str = Field(..., min_length=1, max_length=50, description="用户名")
    password: str = Field(..., min_length=1, max_length=128, description="密码")


class UserOut(BaseModel):
    """用户信息响应"""

    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    email: str
    nickname: Optional[str] = None
    is_active: bool = True
    is_admin: bool = False


class TokenResponse(BaseModel):
    """登录响应"""

    access_token: str
    token_type: str = "bearer"
    user: UserOut
