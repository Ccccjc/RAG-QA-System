"""
向量检索器（Retriever Layer）
============================

在 Chroma 之上封装检索逻辑，解决旧版检索的几个实际问题。

相似度换算（保留旧版的正确实现）
------------------------------
Chroma 默认 hnsw:space="l2"，返回**平方欧氏距离**。当入库与查询向量
均已 L2 归一化（由 CachedNormalizedEmbeddings 保证）时：
    ||a-b||² = ||a||² + ||b||² - 2·a·b = 2 - 2·cos
    =>  cos = 1 - score/2
旧旧实现（更早的一版）用 1/(1+d)，值域恒在 [0.2,1.0]，阈值形同虚设；
现在改用余弦语义，MIN_SIMILARITY_THRESHOLD 才真正生效。

新增优化
--------
1. **MMR 重排**：相似度检索会因「某段原文被反复切出相似片段」而返回
   大量近重复结果，占用宝贵的上下文预算。MMR（最大边际相关性）在
   相关性与多样性之间权衡，可显著缓解召回冗余。

2. **内容去重**：同一文档重复上传会产生完全相同内容的 chunk，
   检索时这些重复片段会挤掉真正不同的信息。默认开启按内容去重。

3. **上下文预算**：由上层 ChatService 在注入 Prompt 前截断，
   本层只负责返回按分数排序的干净结果。
"""
from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Optional

from langchain_core.documents import Document

from app.core.config import settings
from app.core.logging import get_logger
from app.schemas.document import DocumentChunk

# Chroma 只用于类型标注。放在 TYPE_CHECKING 下，避免「没装向量库依赖就连
# 模块都导入不了」——那会让整个 app.ai 包在缺依赖时直接崩，而不是在真正
# 需要建向量库时才报错。
if TYPE_CHECKING:
    from langchain_chroma import Chroma

logger = get_logger(__name__)


class VectorRetriever:
    """向量检索器"""

    def __init__(self, vector_store: Chroma, top_k: Optional[int] = None) -> None:
        self.vector_store = vector_store
        self.top_k = top_k if top_k is not None else settings.RETRIEVE_TOP_K

    # ------------------------------------------------------------------ #
    # 相似度换算
    # ------------------------------------------------------------------ #
    @staticmethod
    def _distance_to_similarity(distance: float) -> float:
        """
        将 Chroma 返回的平方欧氏距离换算为余弦相似度，值域 [0, 1]。

        前置条件：入库与查询向量均已 L2 归一化。
        """
        similarity = 1.0 - distance / 2.0
        # 负相关（distance > 2）统一截断为 0，浮点误差一并夹紧
        return max(0.0, min(1.0, similarity))

    # ------------------------------------------------------------------ #
    # Document → chunk
    # ------------------------------------------------------------------ #
    @staticmethod
    def _to_chunk(doc: Document) -> DocumentChunk:
        """把 LangChain Document 转成带溯源信息的 DocumentChunk"""
        return DocumentChunk(
            id=doc.metadata.get("chunk_id", ""),
            content=doc.page_content,
            document_id=doc.metadata.get("document_id", 0),
            document_name=doc.metadata.get("source_file", ""),
            page=doc.metadata.get("page"),
            metadata=dict(doc.metadata),
        )

    # ------------------------------------------------------------------ #
    # 归属过滤
    # ------------------------------------------------------------------ #
    @staticmethod
    def _owner_filter(user_id: Optional[int]) -> Optional[dict]:
        """
        构造 Chroma 元数据过滤条件

        user_id 为 None（鉴权关闭/单租户）时返回 None，表示不过滤。
        非 None 时按元数据 user_id 过滤，确保检索不会跨用户串数据——
        只给数据库行加 user_id 而不在向量层过滤，隔离是表面的。

        注：老数据（本次变更前入库的 chunk）元数据里没有 user_id，
        在多租户模式下不会被检索到，属于预期行为。
        """
        return {"user_id": user_id} if user_id is not None else None

    # ------------------------------------------------------------------ #
    # 检索
    # ------------------------------------------------------------------ #
    def retrieve_with_scores(
        self,
        query: str,
        top_k: Optional[int] = None,
        user_id: Optional[int] = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """
        检索并返回 (chunk, 相似度) 列表，按分数降序。

        Args:
            query: 查询文本
            top_k: 返回数量（None 时取默认值）
            user_id: 归属用户；非 None 时只检索该用户的文档（多租户隔离）

        Returns:
            (DocumentChunk, score) 元组列表
        """
        k = top_k if top_k is not None else self.top_k
        where = self._owner_filter(user_id)

        if settings.RETRIEVAL_STRATEGY == "mmr":
            results = self._retrieve_mmr(query, k, where)
        else:
            results = self.vector_store.similarity_search_with_score(
                query, k=k, filter=where
            )

        # 统一换算为余弦相似度
        scored = [
            (self._to_chunk(doc), self._distance_to_similarity(distance))
            for doc, distance in results
        ]

        # 内容去重：保留首次出现（分数更高）的那条
        if settings.ENABLE_CONTEXT_DEDUP:
            scored = self._dedupe(scored)

        # 按分数降序排列（MMR 返回的顺序不保证按分数）
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        user_id: Optional[int] = None,
    ) -> list[DocumentChunk]:
        """
        检索相关文档块，分数已写入每个 chunk 的 score 属性。

        Args:
            query: 查询文本
            top_k: 返回数量
            user_id: 归属用户；非 None 时只检索该用户的文档

        Returns:
            按分数降序的 DocumentChunk 列表
        """
        chunks: list[DocumentChunk] = []
        for chunk, score in self.retrieve_with_scores(query, top_k, user_id):
            # 分数必须在回填后才有意义：_to_chunk 构造时拿不到分数，
            # 默认 0.0 会把「阈值过滤」全部误杀（历史 bug，特此修复）
            chunk.score = score
            chunks.append(chunk)
        return chunks

    async def aretrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        user_id: Optional[int] = None,
    ) -> list[DocumentChunk]:
        """
        异步检索。

        Chroma 的 similarity_search 是同步阻塞调用，
        这里用 asyncio.to_thread 派发到线程池，避免阻塞事件循环。
        （asyncio.to_thread 是 3.9+ 的官方推荐，替代手写 run_in_executor）
        """
        return await asyncio.to_thread(self.retrieve, query, top_k, user_id)

    # ------------------------------------------------------------------ #
    # MMR
    # ------------------------------------------------------------------ #
    def _retrieve_mmr(
        self, query: str, k: int, where: Optional[dict] = None
    ) -> list[tuple[Document, float]]:
        """
        MMR 检索：先从候选池 fetch_k 里按相似度取，再用 MMR 挑出 k 条
        兼顾相关性与多样性的结果。

        返回 `(Document, 平方欧氏距离)` 列表，与相似度检索分支语义一致，
        统一交由调用方换算成余弦相似度。

        为什么要多做一次候选池检索：
            langchain-chroma 的 `max_marginal_relevance_search` 只返回
            `list[Document]`（**不含分数**），而阈值过滤需要每条结果的分数。
            这里先用 `similarity_search_with_score` 取回带距离的候选池，
            按内容建立「内容 → 距离」映射，再为 MMR 选中的文档回填分数。
            （旧实现把 Document 当 (doc, distance) 解包，必然抛 TypeError。）
        """
        fetch_k = max(k + 1, settings.RETRIEVAL_MMR_FETCH_K)
        try:
            pool = self.vector_store.similarity_search_with_score(
                query, k=fetch_k, filter=where
            )
            selected = self.vector_store.max_marginal_relevance_search(
                query,
                k=k,
                fetch_k=fetch_k,
                lambda_mult=settings.RETRIEVAL_MMR_LAMBDA,
                filter=where,
            )
        except Exception as exc:  # noqa: BLE001 - MMR 失败回退到普通检索
            logger.warning("MMR 检索失败，回退到普通相似度检索: %s", exc)
            return self.vector_store.similarity_search_with_score(
                query, k=k, filter=where
            )

        # MMR 选中的文档一定来自上面的候选池，按内容即可回填其距离
        distance_by_content = {doc.page_content: dist for doc, dist in pool}
        results: list[tuple[Document, float]] = []
        for doc in selected:
            distance = distance_by_content.get(doc.page_content)
            if distance is None:
                # 极端情况下（内容被改写/去重）回退为最不相似，交由阈值过滤
                logger.debug("MMR 选中片段不在候选池中，跳过: %s", doc.metadata)
                continue
            results.append((doc, distance))
        return results

    @staticmethod
    def _dedupe(
        scored: list[tuple[DocumentChunk, float]],
    ) -> list[tuple[DocumentChunk, float]]:
        """按内容去重，保留分数更高的一条"""
        seen: set[str] = set()
        out: list[tuple[DocumentChunk, float]] = []
        for chunk, score in scored:
            key = chunk.content.strip()
            if key in seen:
                continue
            seen.add(key)
            out.append((chunk, score))
        return out
