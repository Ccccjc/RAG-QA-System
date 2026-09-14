"""
Agent API 路由
==============

提供基于 ReAct 框架的智能体问答接口，与 /chat 的简单 RAG 管道并存。
"""
from __future__ import annotations

import json

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.api.deps import AgentServiceDep, CurrentUserId
from app.schemas.agent import AgentQueryRequest, AgentQueryResponse
from app.schemas.common import DataResponse

router = APIRouter()


@router.post("/query", response_model=DataResponse[AgentQueryResponse])
async def agent_query(
    request: AgentQueryRequest,
    service: AgentServiceDep,
    user_id: CurrentUserId,
):
    """
    Agent 问答（非流式）

    执行完整 ReAct 推理循环后返回：
    - 最终回答、意图分类结果
    - 每步 Thought / Action / Observation 详情、总推理步数
    """
    response = await service.query(
        question=request.question,
        session_id=request.session_id,
        document_ids=request.document_ids,
        user_id=user_id,
    )
    return DataResponse(data=response)


@router.post("/stream")
async def agent_stream(
    request: AgentQueryRequest,
    service: AgentServiceDep,
    user_id: CurrentUserId,
):
    """
    Agent 流式问答（Server-Sent Events）

    每个事件都是一条 JSON（`data: {...}`），含 `type` 字段：

    - `session`     : 会话 ID（首帧，客户端据此续接多轮对话）
    - `intent`      : 意图分类结果
    - `thought`     : LLM 推理文本
    - `action`      : 工具调用（含工具名与输入）
    - `observation` : 工具返回结果
    - `answer`      : 最终回答
    - `done`        : 推理结束（含总步数）

    流结束发送 `data: [DONE]`。

    事件粒度是「一步」：每轮模型输出先完整拿到，才能判断该轮是工具调用
    还是最终回答，因此流式化的是推理过程而非逐 token 的正文。
    `thought` / `action` / `observation` 会随每一步实时推送。
    """
    async def event_generator():
        async for event in service.stream_query(
            question=request.question,
            session_id=request.session_id,
            document_ids=request.document_ids,
            user_id=user_id,
        ):
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
