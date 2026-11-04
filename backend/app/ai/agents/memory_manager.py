"""
三层记忆管理器（Memory Manager）
================================

Layer 1 – 工作记忆（Working Memory）
    当前推理步骤的 agent_scratchpad（Thought/Action/Observation 序列）。
    生命周期：单次问答请求。

Layer 2 – 情节记忆（Episodic Memory）
    多轮对话历史。超出 token 窗口时，对早期消息做 LLM 摘要压缩，
    压缩后的摘要替代原始消息保留在上下文中。

Layer 3 – 语义记忆（Semantic Memory）
    向量数据库（Chroma），由 VectorRetriever 管理，此模块不直接操作。
    在 get_memory_summary() 中声明其存在，便于统一描述。

情节记忆的压缩结果只存在于当前请求的内存里，不回写数据库：
下一轮请求会重新从数据库装载原始消息，必要时再次压缩。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from app.ai.llm.base import BaseLLM
from app.core.logging import get_logger

logger = get_logger(__name__)

_SUMMARY_PROMPT = """\
请将以下对话历史压缩成一段简洁的摘要（100-150字）。
保留关键信息：用户问过的主要问题、助手给出的重要结论。

对话历史：
{history}

摘要："""


@dataclass
class WorkingMemory:
    """工作记忆：单次推理步骤序列"""

    steps: list[str] = field(default_factory=list)

    def append(self, step_text: str) -> None:
        self.steps.append(step_text)

    def get_scratchpad(self) -> str:
        return "\n".join(self.steps)

    def clear(self) -> None:
        self.steps.clear()


class MemoryManager:
    """
    三层记忆管理器

    使用方式：
        mgr = MemoryManager(llm, max_history=10, compress_threshold=8)
        mgr.add_message("user", "问题...")
        mgr.add_message("assistant", "回答...")
        history = await mgr.get_history()   # 自动触发压缩
    """

    def __init__(
        self,
        llm: BaseLLM,
        max_history: int = 10,
        compress_threshold: int = 8,
    ) -> None:
        """
        Args:
            llm: 用于生成摘要的 LLM
            max_history: 保留的最大原始消息条数
            compress_threshold: 超过此条数时对早期消息压缩
        """
        self.llm = llm
        self.max_history = max_history
        self.compress_threshold = compress_threshold

        self._messages: list[dict] = []        # 情节记忆（原始消息）
        self._summary: Optional[str] = None    # 被压缩的早期对话摘要
        self.working: WorkingMemory = WorkingMemory()

    # ------------------------------------------------------------------ #
    # 情节记忆
    # ------------------------------------------------------------------ #
    def add_message(self, role: str, content: str) -> None:
        self._messages.append({"role": role, "content": content})

    def load_from_db(self, messages: list[dict]) -> None:
        """从数据库历史消息初始化情节记忆"""
        self._messages = list(messages)

    async def get_history(self) -> list[dict]:
        """获取用于注入 Prompt 的对话历史；超阈值时触发压缩"""
        if len(self._messages) > self.compress_threshold:
            await self._compress_old_messages()
        return list(self._messages[-self.max_history :])

    async def _compress_old_messages(self) -> None:
        """把较早的消息压缩成摘要，并保证摘要留在后续注入窗口内

        关键点：压缩后保留的原始消息数取 ``max_history - 1``，
        使 ``_messages`` 总长度恰好等于 ``max_history``，且摘要消息位于最前。
        这样 ``get_history()`` 的 ``[-max_history:]`` 窗口**一定包含摘要**。

        若保留 compress_threshold 条最近消息，摘要会被挤到窗口之外，
        等于「算完就丢」——压缩白做，还多付一次 LLM 调用。
        """
        keep = max(1, self.max_history - 1)
        if len(self._messages) <= keep:
            return

        old_messages = self._messages[:-keep]
        recent_messages = self._messages[-keep:]

        history_text = "\n".join(
            f"{'用户' if m['role'] == 'user' else '助手'}: {m['content']}"
            for m in old_messages
        )
        prompt = _SUMMARY_PROMPT.format(history=history_text)

        try:
            summary = await self.llm.ainvoke(prompt)
            self._summary = (
                f"{self._summary}\n（后续摘要）{summary}"
                if self._summary
                else summary
            )
            summary_msg = {
                "role": "system",
                "content": f"[早期对话摘要] {self._summary}",
            }
            # 摘要置顶 + 最近 keep 条原文，总长度为 max_history
            self._messages = [summary_msg] + recent_messages
            logger.info(
                "已压缩 %d 条消息为摘要（%d 字符，保留最近 %d 条）",
                len(old_messages),
                len(self._summary),
                keep,
            )
        except Exception as exc:  # noqa: BLE001 - 压缩失败保留原文
            logger.warning("历史压缩失败，保留原文: %s", exc)

    # ------------------------------------------------------------------ #
    # 工作记忆
    # ------------------------------------------------------------------ #
    def reset_working_memory(self) -> None:
        self.working.clear()

    def append_step(self, step_text: str) -> None:
        self.working.append(step_text)

    def get_scratchpad(self) -> str:
        return self.working.get_scratchpad()

    # ------------------------------------------------------------------ #
    # 观测
    # ------------------------------------------------------------------ #
    def get_memory_summary(self) -> dict:
        return {
            "episodic_messages": len(self._messages),
            "has_compressed_summary": self._summary is not None,
            "working_steps": len(self.working.steps),
            "semantic_memory": "Chroma VectorDB (managed by VectorRetriever)",
        }
