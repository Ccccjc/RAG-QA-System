"""
RAG 链实现
"""
from typing import List, Optional
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document

from app.ai.llm_factory import BaseLLM
from app.schemas.document import DocumentChunk


# RAG Prompt 模板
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
        prompt_template: str = None
    ):
        self.llm = llm
        self.prompt_template = prompt_template or RAG_PROMPT_TEMPLATE
        self.prompt = PromptTemplate.from_template(self.prompt_template)

    def _format_context(self, contexts: List[DocumentChunk]) -> str:
        """格式化上下文"""
        formatted = []
        for i, ctx in enumerate(contexts, 1):
            source_info = f"[来源{i}: {ctx.document_name}"
            if ctx.page:
                source_info += f", 第{ctx.page}页"
            source_info += "]"
            formatted.append(f"{source_info}\n{ctx.content}")

        return "\n\n".join(formatted)

    def _format_history(self, history: List[dict]) -> str:
        """格式化对话历史"""
        if not history:
            return ""

        formatted = ["历史对话："]
        for msg in history:
            role = "用户" if msg.get("role") == "user" else "助手"
            formatted.append(f"{role}: {msg.get('content', '')}")

        return "\n".join(formatted)

    def run(
        self,
        question: str,
        contexts: List[DocumentChunk],
        history: List[dict] = None
    ) -> str:
        """
        执行 RAG 生成

        Args:
            question: 用户问题
            contexts: 检索到的上下文
            history: 对话历史

        Returns:
            生成的答案
        """
        context_text = self._format_context(contexts)
        history_text = self._format_history(history or [])

        prompt = self.prompt.format(
            context=context_text,
            history=history_text,
            question=question
        )

        answer = self.llm.invoke(prompt)
        return answer

    async def arun(
        self,
        question: str,
        contexts: List[DocumentChunk],
        history: List[dict] = None
    ) -> str:
        """异步执行 RAG 生成"""
        context_text = self._format_context(contexts)
        history_text = self._format_history(history or [])

        prompt = self.prompt.format(
            context=context_text,
            history=history_text,
            question=question
        )

        answer = await self.llm.ainvoke(prompt)
        return answer

    def stream(
        self,
        question: str,
        contexts: List[DocumentChunk],
        history: List[dict] = None
    ):
        """
        流式生成答案

        Yields:
            生成的文本片段
        """
        context_text = self._format_context(contexts)
        history_text = self._format_history(history or [])

        prompt = self.prompt.format(
            context=context_text,
            history=history_text,
            question=question
        )

        for chunk in self.llm.stream(prompt):
            yield chunk
