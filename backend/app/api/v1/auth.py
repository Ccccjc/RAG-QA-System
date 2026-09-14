"""
认证 API
========
"""
from __future__ import annotations

from fastapi import APIRouter

from app.api.deps import AuthServiceDep
from app.schemas.common import DataResponse
from app.schemas.user import TokenResponse, UserLogin, UserOut, UserRegister

router = APIRouter()


@router.post("/register", response_model=DataResponse[UserOut])
async def register(
    request: UserRegister,
    service: AuthServiceDep,
):
    """注册新用户"""
    user = await service.register(request.username, request.email, request.password)
    return DataResponse(data=UserOut.model_validate(user), message="注册成功")


@router.post("/login", response_model=DataResponse[TokenResponse])
async def login(
    request: UserLogin,
    service: AuthServiceDep,
):
    """登录，返回访问令牌"""
    token, user = await service.login(request.username, request.password)
    return DataResponse(
        data=TokenResponse(access_token=token, user=UserOut.model_validate(user)),
        message="登录成功",
    )
