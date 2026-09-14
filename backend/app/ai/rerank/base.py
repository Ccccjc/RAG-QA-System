"""
重排器协议（Reranker Protocol）
==============================

检索管线：向量召回 → 阈值过滤 → **重排** → 截断 top_k → 上下文预算

重排解决的是向量检索的固有短板：双塔模型把 query 与文档各自独立编码，
只做一次点积，无法建模两者之间的细粒度交互，因此「向量分数高但实际答非所问」
的片段很常见。重排用一个更强的相关性判断把这些片段压下去。

契约约定（很重要）
----------------
重排器**只改顺序、不改分数**：

- ``chunk.score`` 始终是向量余弦相似度，``MIN_SIMILARITY_THRESHOLD``
  依然作用在它上面，语义不因开启重排而变化；
- 重排只决定「谁排在前面、谁在截断时被丢掉」。

这样做是为了避免把 LLM 打分的量纲（0~1 的主观相关性）和余弦相似度
混用同一个阈值——那会让阈值变成一个没有物理含义的魔数，
正是本项目早期 ``1/(1+d)`` 那类问题的翻版。

调用方约定
----------
``rerank`` 不负责截断，返回重排后的完整列表，由调用方按 top_k 截断。
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.schemas.document import DocumentChunk


@runtime_checkable
class Reranker(Protocol):
    """检索结果重排器"""

    @property
    def is_active(self) -> bool:
        """
        是否真正会改变结果顺序

        False 表示空实现。调用方据此跳过「扩大候选池」等为重排准备的额外开销。
        """
        ...

    async def rerank(
        self, query: str, chunks: list[DocumentChunk]
    ) -> list[DocumentChunk]:
        """按与 query 的相关性重排，返回重排后的完整列表（不截断）"""
        ...


class NoOpReranker:
    """空重排器：保持向量检索的原始顺序（默认策略，零额外成本）"""

    @property
    def is_active(self) -> bool:
        return False

    async def rerank(
        self, query: str, chunks: list[DocumentChunk]
    ) -> list[DocumentChunk]:
        return chunks
