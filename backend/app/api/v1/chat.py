"""
对话管理 API
"""
from typing import List
from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db, create_chat_service
from app.core.security import get_current_user
from app.schemas.chat import (
    ChatRequest, ChatResponse,
    SessionCreate, SessionResponse, ChatHistoryResponse
)
from app.schemas.common import BaseResponse, DataResponse

router = APIRouter()


@router.post("/query", response_model=DataResponse[ChatResponse])
async def query(
    request: ChatRequest,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user)
):
    """
    发起问答

    - 如果不传 session_id，会自动创建新会话
    - 返回答案和引用来源
    """
    chat_service = create_chat_service(db)
    response = await chat_service.query(
        question=request.question,
        session_id=request.session_id,
        document_ids=request.document_ids,
        top_k=request.top_k
    )
    return DataResponse(data=response)


@router.post("/stream")
async def stream_query(
    request: ChatRequest,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user)
):
    """
    流式问答（Server-Sent Events）

    - 逐 token 返回文本片段
    - 最后一条消息格式为 `data: [SOURCES]{...}` 含引用来源
    """
    chat_service = create_chat_service(db)

    async def event_generator():
        async for chunk in chat_service.stream_query(
            question=request.question,
            session_id=request.session_id,
            document_ids=request.document_ids,
            top_k=request.top_k
        ):
            yield f"data: {chunk}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.post("/sessions", response_model=DataResponse[SessionResponse])
async def create_session(
    request: SessionCreate,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user)
):
    """创建新会话"""
    chat_service = create_chat_service(db)
    session = await chat_service.create_session(
        title=request.title,
        document_ids=request.document_ids
    )
    return DataResponse(data=session, message="会话创建成功")


@router.get("/sessions", response_model=DataResponse[List[SessionResponse]])
async def get_sessions(
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user)
):
    """获取会话列表"""
    chat_service = create_chat_service(db)
    sessions = await chat_service.get_sessions(skip, limit)
    return DataResponse(data=sessions)


@router.get("/sessions/{session_id}", response_model=DataResponse[ChatHistoryResponse])
async def get_history(
    session_id: str,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user)
):
    """获取对话历史"""
    chat_service = create_chat_service(db)
    history = await chat_service.get_history(session_id)
    return DataResponse(data=history)


@router.delete("/sessions/{session_id}", response_model=BaseResponse)
async def delete_session(
    session_id: str,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user)
):
    """删除会话"""
    chat_service = create_chat_service(db)
    await chat_service.delete_session(session_id)
    return BaseResponse(message="会话删除成功")
