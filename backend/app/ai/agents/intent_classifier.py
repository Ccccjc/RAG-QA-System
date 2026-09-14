"""
意图分类器（Intent Classifier）
==============================

在 Agent 开始推理前先判断用户意图，把请求路由到不同处理路径：
  - knowledge_query : 需要查知识库
  - chitchat        : 闲聊，直接回答无需检索
  - out_of_scope    : 超出系统范围，礼貌拒绝
  - need_clarify    : 问题模糊，需要追问

分类结果决定 ReActAgent 是否进入推理循环。

解析策略
--------
- 用 LLM 做零样本分类，Prompt 要求「只返回 JSON」
- 解析时宽松提取第一个 `{...}` 块（模型偶尔会在 JSON 前后附带解释文字）
- 任意调用/解析失败都回退到 knowledge_query（保守：宁肯多检索一次，
  也不因分类失败而中断服务）

说明：当前**未**使用 OpenAI 的 `response_format={"type": "json_object"}`，
因为 `BaseLLM` 协议的 `ainvoke(prompt)` 没有暴露该参数。若要做严格 JSON
输出，需先扩展协议与各厂商实现，而不是只改注释。
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from app.ai.llm.base import BaseLLM
from app.core.logging import get_logger

logger = get_logger(__name__)


class IntentType(str, Enum):
    KNOWLEDGE_QUERY = "knowledge_query"
    CHITCHAT = "chitchat"
    OUT_OF_SCOPE = "out_of_scope"
    NEED_CLARIFY = "need_clarify"


@dataclass
class IntentResult:
    intent: IntentType
    confidence: float                        # 0.0 ~ 1.0
    reason: str
    suggested_reply: Optional[str] = None    # 非 knowledge_query 时给出回复建议


_INTENT_PROMPT = """\
你是一个意图分类器。分析用户问题，返回 JSON（不要有其他内容）。

意图类型说明：
- knowledge_query : 需要查阅企业知识库才能回答
- chitchat        : 日常闲聊、问候，无需查询知识库
- out_of_scope    : 与企业知识库完全无关，或涉及违规内容
- need_clarify    : 问题过于模糊，需要追问用户

返回格式：
{{"intent": "<类型>", "confidence": <0.0-1.0>, "reason": "<原因>", "suggested_reply": "<非知识查询时给出建议回复，否则 null>"}}

对话历史（最近几轮）：
{history}

用户问题：{question}
"""


class IntentClassifier:
    """
    意图分类器

    使用 LLM 零样本分类；解析失败时回退到 knowledge_query（保守策略），
    保证「宁肯多检索一次，也不因分类失败而中断服务」。
    """

    def __init__(self, llm: BaseLLM) -> None:
        self.llm = llm

    async def classify(
        self, question: str, history: Optional[list[dict]] = None
    ) -> IntentResult:
        """
        分类用户意图

        Args:
            question: 用户输入
            history: 最近对话历史（role/content 字典列表）

        Returns:
            IntentResult
        """
        history_text = self._format_history(history or [])
        prompt = _INTENT_PROMPT.format(question=question, history=history_text)

        try:
            raw = await self.llm.ainvoke(prompt)
            return self._parse(raw)
        except Exception as exc:  # noqa: BLE001 - 分类失败不影响主流程
            logger.warning(
                "意图分类失败，回退到 knowledge_query: %s", exc
            )
            return IntentResult(
                intent=IntentType.KNOWLEDGE_QUERY,
                confidence=0.5,
                reason="分类失败，默认使用知识库查询",
            )

    # ------------------------------------------------------------------ #
    # 内部
    # ------------------------------------------------------------------ #
    @staticmethod
    def _format_history(history: list[dict]) -> str:
        if not history:
            return "（无历史对话）"
        lines = []
        for msg in history[-4:]:   # 最近 4 条即可，避免 prompt 过长
            role = "用户" if msg.get("role") == "user" else "助手"
            lines.append(f"{role}: {msg.get('content', '')}")
        return "\n".join(lines)

    @staticmethod
    def _parse(raw: str) -> IntentResult:
        """从 LLM 输出解析 JSON（宽松提取第一个 {...} 块）"""
        match = re.search(r"\{.*?\}", raw, re.DOTALL)
        if not match:
            raise ValueError(f"No JSON found in: {raw[:200]}")

        data = json.loads(match.group())
        intent_str = data.get("intent", "knowledge_query")
        try:
            intent = IntentType(intent_str)
        except ValueError:
            intent = IntentType.KNOWLEDGE_QUERY

        return IntentResult(
            intent=intent,
            confidence=float(data.get("confidence", 0.8)),
            reason=data.get("reason", ""),
            suggested_reply=data.get("suggested_reply"),
        )
