"""
意图分类器

在 Agent 开始推理之前，先判断用户意图，将请求路由到不同处理路径：
  - knowledge_query : 需要查知识库
  - chitchat        : 闲聊，直接回答无需检索
  - out_of_scope    : 超出系统范围，礼貌拒绝
  - need_clarify    : 问题模糊，需要追问

分类结果会影响 ReActAgent 的初始 Prompt 和后续行为。
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from app.ai.llm_factory import BaseLLM

logger = logging.getLogger(__name__)


class IntentType(str, Enum):
    KNOWLEDGE_QUERY = "knowledge_query"
    CHITCHAT = "chitchat"
    OUT_OF_SCOPE = "out_of_scope"
    NEED_CLARIFY = "need_clarify"


@dataclass
class IntentResult:
    intent: IntentType
    confidence: float        # 0.0 ~ 1.0
    reason: str
    suggested_reply: Optional[str] = None   # 非 knowledge_query 时直接给出回复建议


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

    使用 LLM 进行零样本（zero-shot）意图分类。
    当 LLM 解析失败时，回退到 knowledge_query（保守策略）。
    """

    def __init__(self, llm: BaseLLM):
        self.llm = llm

    async def classify(self, question: str, history: list[dict] | None = None) -> IntentResult:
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
        except Exception as exc:
            logger.warning("Intent classification failed, defaulting to knowledge_query: %s", exc)
            return IntentResult(
                intent=IntentType.KNOWLEDGE_QUERY,
                confidence=0.5,
                reason="分类失败，默认使用知识库查询",
            )

    # ── 内部方法 ─────────────────────────────────────────────────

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
        """从 LLM 输出中解析 JSON"""
        # 尝试提取第一个 {...} 块（LLM 有时会在 JSON 前后加说明文字）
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
