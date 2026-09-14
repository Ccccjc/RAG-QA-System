"""
RAG 链（RAG Chain Layer）
========================

固定「检索 → 拼接 Prompt → LLM 生成」管道。

相比旧版的改进
--------------
1. **上下文预算（防溢出）**
   旧版把 top_k 条 chunk 无脑拼进 Prompt。当 chunk_size 较大或 top_k
   较大时，`top_k × chunk_size` 可能轻松超过模型窗口，导致：
     - 直接触发模型的 token 上限，答案被截断或报错
     - 注入大量无关片段，稀释真正有用的信息，回答质量反而下降
   这里在拼接前按分数顺序累计字符数，超出 MAX_CONTEXT_CHARS 的低分
   片段被丢弃，保证注入的内容在预算内且都是最相关的。

2. **真异步流式**
   旧版 stream 是同步生成器，由上层用 asyncio.Queue 桥接；
   这里 astream 直接用 LLM 的原生异步流式，无线程池搬运。

3. **Prompt 模板沿用旧版文案**
   RAG 提示词本身（角色设定、规则）保持不变，仅技术实现升级。
"""
from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Optional

from langchain_core.prompts import PromptTemplate

from app.ai.context import format_history
from app.ai.llm.base import BaseLLM
from app.core.config import settings
from app.core.logging import get_logger
from app.schemas.document import DocumentChunk

logger = get_logger(__name__)

# RAG Prompt 模板（与旧版一致）
RAG_PROMPT_TEMPLATE = """你是一个企业知识库智能助手。请基于以下参考内容回答用户问题。

要求：
1. 仅使用参考内容中的信息回答，不要编造
2. 如果参考内容中没有相关信息，请明确告知用户
3. 回答要准确、简洁、有条理
4. 适当引用原文内容

参考内容：
{context}

{history}

用户问题：{question}

请回答："""


class RAGChain:
    """RAG 链"""

    def __init__(
        self,
        llm: BaseLLM,
        prompt_template: Optional[str] = None,
    ) -> None:
        self.llm = llm
        self.prompt_template = prompt_template or RAG_PROMPT_TEMPLATE
        self.prompt = PromptTemplate.from_template(self.prompt_template)

    # ------------------------------------------------------------------ #
    # 格式化
    # ------------------------------------------------------------------ #
    def _format_context(self, contexts: list[DocumentChunk]) -> str:
        """格式化上下文，并施加字符预算（防溢出）"""
        formatted: list[str] = []
        used = 0
        for i, ctx in enumerate(contexts, 1):
            source_info = f"[来源{i}: {ctx.document_name}"
            if ctx.page:
                source_info += f", 第{ctx.page}页"
            source_info += "]"
            block = f"{source_info}\n{ctx.content}"

            # 上下文预算：超出上限的低分片段直接丢弃
            if used + len(block) > settings.MAX_CONTEXT_CHARS and formatted:
                logger.info(
                    "上下文达到预算上限 %d 字符，截断剩余 %d 条片段",
                    settings.MAX_CONTEXT_CHARS,
                    len(contexts) - len(formatted),
                )
                break
            formatted.append(block)
            used += len(block)

        return "\n\n".join(formatted)

    @staticmethod
    def _format_history(history: Optional[list[dict]]) -> str:
        """格式化对话历史（受 MAX_HISTORY_CHARS 字符预算约束）

        历史是逐条原文注入的，条数上限约束不了长度：单条问题上限 2000 字符、
        答案可能数千字符，10 条就足以把窗口挤满。这里按字符预算从最近往前保留。
        """
        text = format_history(history or [], settings.MAX_HISTORY_CHARS)
        return f"历史对话：\n{text}" if text else ""

    def _build_prompt(
        self,
        question: str,
        contexts: list[DocumentChunk],
        history: Optional[list[dict]],
    ) -> str:
        context_text = self._format_context(contexts)
        history_text = self._format_history(history or [])
        return self.prompt.format(
            context=context_text,
            history=history_text,
            question=question,
        )

    # ------------------------------------------------------------------ #
    # 同步 / 异步 / 流式
    # ------------------------------------------------------------------ #
    def run(
        self,
        question: str,
        contexts: list[DocumentChunk],
        history: Optional[list[dict]] = None,
    ) -> str:
        """同步执行 RAG 生成"""
        prompt = self._build_prompt(question, contexts, history)
        return self.llm.invoke(prompt)

    async def arun(
        self,
        question: str,
        contexts: list[DocumentChunk],
        history: Optional[list[dict]] = None,
    ) -> str:
        """异步执行 RAG 生成"""
        prompt = self._build_prompt(question, contexts, history)
        return await self.llm.ainvoke(prompt)

    def stream(
        self,
        question: str,
        contexts: list[DocumentChunk],
        history: Optional[list[dict]] = None,
    ) -> Iterator[str]:
        """同步流式生成"""
        prompt = self._build_prompt(question, contexts, history)
        yield from self.llm.stream(prompt)

    async def astream(
        self,
        question: str,
        contexts: list[DocumentChunk],
        history: Optional[list[dict]] = None,
    ) -> AsyncIterator[str]:
        """异步流式生成"""
        prompt = self._build_prompt(question, contexts, history)
        async for chunk in self.llm.astream(prompt):
            yield chunk
