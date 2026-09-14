"""
对话管理 API
============

路由函数用 FastAPI 依赖注入 Service 与数据库会话。
"""
from __future__ import annotations

import json

from fastapi import APIRouter, Query
from fastapi.responses import StreamingResponse

from app.api.deps import ChatServiceDep, CurrentUserId
from app.schemas.chat import (
    ChatHistoryResponse,
    ChatRequest,
    ChatResponse,
    SessionCreate,
    SessionResponse,
)
from app.schemas.common import BaseResponse, DataResponse

router = APIRouter()


def _sse_json(event: dict) -> str:
    """把事件字典编码为一条 SSE 帧

    JSON 化是关键：它会把正文里的换行转义成 ``\\n``，避免裸换行被 SSE
    当作帧边界，导致流式回答丢失所有换行（旧实现直接拼接原始文本）。
    """
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


@router.post("/query", response_model=DataResponse[ChatResponse])
async def query(
    request: ChatRequest,
    chat_service: ChatServiceDep,
    user_id: CurrentUserId,
):
    """
    发起问答

    - 不传 session_id 时自动创建新会话
    - 返回答案和引用来源
    """
    response = await chat_service.query(
        question=request.question,
        session_id=request.session_id,
        document_ids=request.document_ids,
        top_k=request.top_k,
        user_id=user_id,
    )
    return DataResponse(data=response)


@router.post("/stream")
async def stream_query(
    request: ChatRequest,
    chat_service: ChatServiceDep,
    user_id: CurrentUserId,
):
    """
    流式问答（Server-Sent Events）

    每个事件都是一条 JSON（`data: {...}`），含 `type` 字段：
    - `{"type": "delta",   "data": "<文本片段>"}`              逐段正文
    - `{"type": "sources", "data": {"session_id": ..., "sources": [...]}}`  引用来源
    流结束发送 `data: [DONE]`。

    正文以 JSON 编码而非裸文本，是为了让换行被转义成 `\\n`，
    避免 `data:` 之后的换行被 SSE 当作帧边界、导致回答丢失所有换行。
    """
    async def event_generator():
        async for event in chat_service.stream_query(
            question=request.question,
            session_id=request.session_id,
            document_ids=request.document_ids,
            top_k=request.top_k,
            user_id=user_id,
        ):
            yield _sse_json(event)
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.post("/sessions", response_model=DataResponse[SessionResponse])
async def create_session(
    request: SessionCreate,
    chat_service: ChatServiceDep,
    user_id: CurrentUserId,
):
    """创建新会话"""
    session = await chat_service.create_session(
        title=request.title, document_ids=request.document_ids, user_id=user_id
    )
    return DataResponse(data=session, message="会话创建成功")


@router.get("/sessions", response_model=DataResponse[list[SessionResponse]])
async def get_sessions(
    chat_service: ChatServiceDep,
    user_id: CurrentUserId,
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
):
    """获取会话列表"""
    sessions = await chat_service.get_sessions(skip, limit, user_id)
    return DataResponse(data=sessions)


@router.get("/sessions/{session_id}", response_model=DataResponse[ChatHistoryResponse])
async def get_history(
    session_id: str,
    chat_service: ChatServiceDep,
    user_id: CurrentUserId,
):
    """获取对话历史"""
    history = await chat_service.get_history(session_id, user_id)
    return DataResponse(data=history)


@router.delete("/sessions/{session_id}", response_model=BaseResponse)
async def delete_session(
    session_id: str,
    chat_service: ChatServiceDep,
    user_id: CurrentUserId,
):
    """删除会话"""
    await chat_service.delete_session(session_id, user_id)
    return BaseResponse(message="会话删除成功")
