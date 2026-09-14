"""
认证服务
========

用户注册 / 登录 / 令牌签发。
"""
from __future__ import annotations

from fastapi import HTTPException, status

from app.core.security import (
    create_access_token,
    get_password_hash,
    verify_password,
)
from app.models.user import User
from app.repositories.user_repo import UserRepository


class AuthService:
    """认证服务"""

    def __init__(self, user_repo: UserRepository) -> None:
        self.user_repo = user_repo

    async def register(self, username: str, email: str, password: str) -> User:
        """注册新用户"""
        if await self.user_repo.get_by_username(username):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail="用户名已存在"
            )
        if await self.user_repo.get_by_email(email):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail="邮箱已被注册"
            )

        user = User(
            username=username,
            email=email,
            password_hash=get_password_hash(password),
        )
        return await self.user_repo.create(user)

    async def login(self, username: str, password: str) -> tuple[str, User]:
        """校验凭据并签发访问令牌"""
        user = await self.user_repo.get_by_username(username)
        if not user or not verify_password(password, user.password_hash):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="用户名或密码错误",
                headers={"WWW-Authenticate": "Bearer"},
            )
        token = create_access_token(
            {"sub": str(user.id), "username": user.username}
        )
        return token, user
