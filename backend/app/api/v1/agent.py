"""
Agent API 路由

提供基于 ReAct 框架的智能体问答接口，与 /chat 的简单 RAG 管道并存。
"""
import json
from typing import Optional
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db, create_agent_service
from app.core.security import get_current_user
from app.schemas.agent import AgentQueryRequest, AgentQueryResponse
from app.schemas.common import DataResponse

router = APIRouter()


@router.post("/query", response_model=DataResponse[AgentQueryResponse])
async def agent_query(
    request: AgentQueryRequest,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    """
    Agent 问答（非流式）

    执行完整的 ReAct 推理循环后返回：
    - 最终回答
    - 意图分类结果
    - 每步 Thought / Action / Observation 详情
    - 总推理步数
    """
    service = create_agent_service(db)
    response = await service.query(
        question=request.question,
        session_id=request.session_id,
        document_ids=request.document_ids,
    )
    return DataResponse(data=response)


@router.post("/stream")
async def agent_stream(
    request: AgentQueryRequest,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    """
    Agent 流式问答（Server-Sent Events）

    逐步推送推理事件，客户端可实时展示思考过程：

    事件类型：
    - `intent`      : 意图分类结果
    - `thought`     : LLM 推理文本
    - `action`      : 工具调用（含工具名和输入）
    - `observation` : 工具返回结果
    - `answer`      : 最终回答文本
    - `done`        : 推理结束（含总步数）
    """
    service = create_agent_service(db)

    async def event_generator():
        async for event in service.stream_query(
            question=request.question,
            session_id=request.session_id,
            document_ids=request.document_ids,
        ):
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
