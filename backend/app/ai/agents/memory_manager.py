"""
三层记忆管理器

Layer 1 – 工作记忆（Working Memory）
    当前推理步骤的 agent_scratchpad，即 Thought/Action/Observation 序列。
    生命周期：单次问答请求。

Layer 2 – 情节记忆（Episodic Memory）
    多轮对话历史。超出 token 窗口时，对早期消息做 LLM 摘要压缩，
    压缩后的摘要替代原始消息保留在上下文中。

Layer 3 – 语义记忆（Semantic Memory）
    向量数据库（Chroma），由 VectorRetriever 管理，此模块不直接操作。
    此处仅在 get_memory_summary() 中声明其存在，便于统一描述。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

from app.ai.llm_factory import BaseLLM

logger = logging.getLogger(__name__)

_SUMMARY_PROMPT = """\
请将以下对话历史压缩成一段简洁的摘要（100-150字）。
保留关键信息：用户问过的主要问题、助手给出的重要结论。

对话历史：
{history}

摘要："""


@dataclass
class WorkingMemory:
    """工作记忆：单次推理步骤序列"""
    steps: List[str] = field(default_factory=list)   # 每步 Thought/Action/Observation 原文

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
    ):
        """
        Args:
            llm: 用于生成摘要的 LLM
            max_history: 保留的最大原始消息条数
            compress_threshold: 超过此条数时对早期消息压缩
        """
        self.llm = llm
        self.max_history = max_history
        self.compress_threshold = compress_threshold

        self._messages: List[dict] = []     # 情节记忆（原始消息）
        self._summary: Optional[str] = None # 被压缩的早期对话摘要
        self.working: WorkingMemory = WorkingMemory()

    # ── 情节记忆操作 ──────────────────────────────────────────────

    def add_message(self, role: str, content: str) -> None:
        self._messages.append({"role": role, "content": content})

    def load_from_db(self, messages: list[dict]) -> None:
        """从数据库历史消息初始化情节记忆"""
        self._messages = list(messages)

    async def get_history(self) -> List[dict]:
        """
        获取用于注入 Prompt 的对话历史。
        若消息数超过压缩阈值，对最早的一批消息进行摘要压缩。
        """
        if len(self._messages) > self.compress_threshold:
            await self._compress_old_messages()
        return list(self._messages[-self.max_history:])

    async def _compress_old_messages(self) -> None:
        """将早于 compress_threshold 的消息压缩为摘要"""
        cutoff = len(self._messages) - self.compress_threshold
        old_messages = self._messages[:cutoff]
        recent_messages = self._messages[cutoff:]

        history_text = "\n".join(
            f"{'用户' if m['role'] == 'user' else '助手'}: {m['content']}"
            for m in old_messages
        )
        prompt = _SUMMARY_PROMPT.format(history=history_text)

        try:
            summary = await self.llm.ainvoke(prompt)
            # 已有摘要则拼接，否则直接使用
            if self._summary:
                self._summary = f"{self._summary}\n（后续摘要）{summary}"
            else:
                self._summary = summary

            # 用摘要消息替代早期原始消息
            summary_msg = {"role": "system", "content": f"[早期对话摘要] {self._summary}"}
            self._messages = [summary_msg] + recent_messages
            logger.info(
                "Compressed %d messages into summary (%d chars)",
                len(old_messages), len(self._summary)
            )
        except Exception as exc:
            logger.warning("History compression failed, keeping original: %s", exc)

    # ── 工作记忆操作 ──────────────────────────────────────────────

    def reset_working_memory(self) -> None:
        self.working.clear()

    def append_step(self, step_text: str) -> None:
        self.working.append(step_text)

    def get_scratchpad(self) -> str:
        return self.working.get_scratchpad()

    # ── 统一摘要（用于调试/日志）────────────────────────────────

    def get_memory_summary(self) -> dict:
        return {
            "episodic_messages": len(self._messages),
            "has_compressed_summary": self._summary is not None,
            "working_steps": len(self.working.steps),
            "semantic_memory": "Chroma VectorDB (managed by VectorRetriever)",
        }
