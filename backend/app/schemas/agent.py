"""
Agent 相关 Pydantic Schema
"""
from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, Field


class AgentQueryRequest(BaseModel):
    """Agent 问答请求"""
    question: str = Field(..., min_length=1, max_length=2000, description="用户问题")
    session_id: Optional[str] = Field(None, description="会话ID，不传则自动创建")
    document_ids: Optional[List[int]] = Field(None, description="限定检索的文档ID列表")


class AgentStepSchema(BaseModel):
    """单步推理记录"""
    thought: str = Field(..., description="LLM 推理文本（含 Thought/Action/Action Input）")
    action: Optional[str] = Field(None, description="调用的工具名称")
    action_input: Optional[str] = Field(None, description="工具输入参数")
    observation: Optional[str] = Field(None, description="工具返回的观察结果")
    is_final: bool = Field(False, description="是否为最终回答步骤")


class AgentQueryResponse(BaseModel):
    """Agent 问答响应"""
    answer: str = Field(..., description="最终回答")
    session_id: str = Field(..., description="会话ID")
    intent: str = Field(..., description="意图分类结果")
    total_steps: int = Field(..., description="实际推理步数")
    steps: List[AgentStepSchema] = Field(default_factory=list, description="推理步骤详情")
    created_at: datetime = Field(default_factory=datetime.utcnow)
