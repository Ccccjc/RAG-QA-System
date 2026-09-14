"""
Embedding 装饰器：L2 归一化 + Redis 缓存
========================================

两件事都放在这一层，是因为它们都必须在「入库」和「查询」两条路径上同时生效，
任何一处遗漏都会让相似度阈值失去意义。

1) L2 归一化
   Chroma 默认 hnsw:space = "l2"，返回平方欧氏距离。只有向量归一化后，
   才成立恒等式 ||a-b||² = 2 - 2cos，进而 cos = 1 - score/2。
   若不归一化，score 的量纲随向量模长漂移，阈值就变成一个无物理含义的魔数。
   智谱 / 通义官方返回的向量是否归一化并未写进文档，因此这里强制自己归一化，
   不依赖上游行为。

2) Redis 缓存
   Embedding 调用是同步阻塞的 HTTP 请求，单次约 100~300ms。
   文档入库时同一批 chunk 重复、用户反复问相似问题、每次查询都要把 query
   再向量化一遍——这些都是可缓存的。缓存未命中时行为完全不变，
   命中时直接省掉一次网络往返。

装饰器不改变 delegate 的语义，Redis 不可用时自动退化为「只归一化」。

实现方式采用组合（composition）而非继承：
旧版继承 langchain_core.embeddings.Embeddings 后手动转发，
这里直接持有一个 delegate 并实现同名接口，语义等价但依赖更少。
"""
from __future__ import annotations

import logging
from typing import Optional

from langchain_core.embeddings import Embeddings

from app.core.cache import EmbeddingCache, get_embedding_cache
from app.core.logging import get_logger

logger = get_logger(__name__)


def l2_normalize(vector: list[float]) -> list[float]:
    """
    L2 归一化，零向量 / NaN 原样返回（避免除零或 NaN 污染索引）

    返回新列表，不修改入参。
    """
    norm = sum(x * x for x in vector) ** 0.5
    if norm == 0.0 or norm != norm:  # 零向量 / NaN
        return list(vector)
    return [x / norm for x in vector]


class CachedNormalizedEmbeddings:
    """
    Embedding 装饰器：归一化 + 缓存

    Args:
        delegate: 真实的 Embedding 实现（OpenAICompatibleEmbedding）
        namespace: 缓存命名空间，需包含 provider 和 model。
                   不同模型的向量空间不同，绝不能共用命名空间，
                   否则切换模型后会读到旧模型产出的向量，且不会有任何报错。
        cache: 缓存实例，None 表示使用全局单例
    """

    def __init__(
        self,
        delegate: Embeddings,
        namespace: str,
        cache: Optional[EmbeddingCache] = None,
    ) -> None:
        self.delegate = delegate
        self.namespace = namespace
        self.cache = cache if cache is not None else get_embedding_cache()

    # ------------------------------------------------------------------ #
    # 带缓存的单条向量化
    # ------------------------------------------------------------------ #
    def _embed_one(self, text: str) -> list[float]:
        cached = self.cache.get(self.namespace, text)
        if cached is not None:
            return cached

        vector = self.delegate.embed_query(text)
        if not vector:
            raise ValueError("Embedding 返回空向量")
        vector = l2_normalize(vector)
        self.cache.set(self.namespace, text, vector)
        return vector

    async def _aembed_one(self, text: str) -> list[float]:
        cached = self.cache.get(self.namespace, text)
        if cached is not None:
            return cached

        vector = await self.delegate.aembed_query(text)
        if not vector:
            raise ValueError("Embedding 返回空向量")
        vector = l2_normalize(vector)
        self.cache.set(self.namespace, text, vector)
        return vector

    # ------------------------------------------------------------------ #
    # Embeddings 接口
    # ------------------------------------------------------------------ #
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """
        批量文本向量化，逐条查缓存，未命中的一次性批量回源。

        注意 delegate.embed_documents 的输入顺序必须与 texts 一致，
        这里按下标回填，不依赖任何顺序假设。
        """
        if not texts:
            return []

        results: list[Optional[list[float]]] = [None] * len(texts)
        miss_indices: list[int] = []

        for i, text in enumerate(texts):
            cached = self.cache.get(self.namespace, text)
            if cached is not None:
                results[i] = cached
            else:
                miss_indices.append(i)

        if miss_indices:
            miss_texts = [texts[i] for i in miss_indices]
            fresh = self.delegate.embed_documents(miss_texts)
            if len(fresh) != len(miss_texts):
                raise ValueError(
                    f"Embedding 返回数量不匹配：期望 {len(miss_texts)}，实际 {len(fresh)}"
                )
            for idx, raw in zip(miss_indices, fresh):
                vector = l2_normalize(raw)
                results[idx] = vector
                self.cache.set(self.namespace, texts[idx], vector)

        # 到这里 results 中每一项都已填充
        return [v for v in results if v is not None]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """异步批量向量化（逐条查缓存，未命中批量回源）"""
        if not texts:
            return []

        results: list[Optional[list[float]]] = [None] * len(texts)
        miss_indices: list[int] = []

        for i, text in enumerate(texts):
            cached = self.cache.get(self.namespace, text)
            if cached is not None:
                results[i] = cached
            else:
                miss_indices.append(i)

        if miss_indices:
            miss_texts = [texts[i] for i in miss_indices]
            fresh = await self.delegate.aembed_documents(miss_texts)
            if len(fresh) != len(miss_texts):
                raise ValueError(
                    f"Embedding 返回数量不匹配：期望 {len(miss_texts)}，实际 {len(fresh)}"
                )
            for idx, raw in zip(miss_indices, fresh):
                vector = l2_normalize(raw)
                results[idx] = vector
                self.cache.set(self.namespace, texts[idx], vector)

        return [v for v in results if v is not None]

    async def aembed_query(self, text: str) -> list[float]:
        return await self._aembed_one(text)

    # ------------------------------------------------------------------ #
    # 观测
    # ------------------------------------------------------------------ #
    @property
    def is_mock(self) -> bool:
        """
        当前是否运行在 Mock 模式（无有效 API Key）

        调用方据此切换相似度阈值：Mock 是词法重叠向量，余弦量纲与真实
        Embedding 不同，沿用同一个阈值会把检索结果全部过滤掉。
        """
        return bool(getattr(self.delegate, "use_mock", False))

    @property
    def cache_stats(self) -> dict:
        return self.cache.stats()
