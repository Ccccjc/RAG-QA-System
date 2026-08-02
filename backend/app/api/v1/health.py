"""
健康检查 API
"""
from fastapi import APIRouter
from app.schemas.common import BaseResponse

router = APIRouter()


@router.get("", response_model=BaseResponse)
async def health_check():
    """
    健康检查
    """
    return BaseResponse(message="服务运行正常")


@router.get("/ping")
async def ping():
    """
    Ping 接口
    """
    return {"pong": True}
