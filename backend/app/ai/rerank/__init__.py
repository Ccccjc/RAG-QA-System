"""
重排层（Rerank Layer）
======================

对外暴露重排器协议与工厂。

    from app.ai.rerank import build_reranker
    reranker = build_reranker(llm)      # 按 settings.RERANK_STRATEGY 装配

默认返回空重排器（``NoOpReranker``），不改变任何行为；
配置 ``RERANK_STRATEGY=llm`` 后才启用 LLM 重排。
"""
from __future__ import annotations

from typing import Optional

from app.ai.llm.base import BaseLLM
from app.ai.rerank.base import NoOpReranker, Reranker
from app.ai.rerank.llm_reranker import LLMReranker
from app.core.config import settings

__all__ = ["Reranker", "NoOpReranker", "LLMReranker", "build_reranker"]


def build_reranker(llm: Optional[BaseLLM] = None) -> Reranker:
    """
    按配置装配重排器

    Args:
        llm: LLM 实例；``RERANK_STRATEGY=llm`` 时必填

    Raises:
        ValueError: 选了 llm 策略却没提供 llm
    """
    if settings.RERANK_STRATEGY == "llm":
        if llm is None:
            raise ValueError("RERANK_STRATEGY=llm 时必须提供 LLM 实例")
        return LLMReranker(llm)
    return NoOpReranker()
