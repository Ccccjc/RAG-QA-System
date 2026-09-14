"""
API 模块
========

路由注册入口。
"""
from fastapi import APIRouter

from app.api.v1 import agent, auth, chat, documents, health

api_router = APIRouter()

api_router.include_router(documents.router, prefix="/documents", tags=["文档管理"])
api_router.include_router(chat.router, prefix="/chat", tags=["对话管理"])
api_router.include_router(agent.router, prefix="/agent", tags=["智能体"])
api_router.include_router(auth.router, prefix="/auth", tags=["认证"])
api_router.include_router(health.router, prefix="/health", tags=["健康检查"])
