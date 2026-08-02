"""
向量检索器
"""
import asyncio
from typing import List, Optional
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from app.core.config import settings
from app.schemas.document import DocumentChunk


class VectorRetriever:
    """向量检索器"""

    def __init__(
        self,
        vector_store: Chroma,
        top_k: int = None
    ):
        self.vector_store = vector_store
        self.top_k = top_k or settings.RETRIEVE_TOP_K

    @staticmethod
    def _distance_to_similarity(distance: float) -> float:
        """将 L2 欧氏距离转换为 [0,1] 相似度分数（兼容余弦距离）"""
        return 1.0 / (1.0 + distance)

    def retrieve(self, query: str, top_k: int = None) -> List[DocumentChunk]:
        """
        检索相关文档

        Args:
            query: 查询文本
            top_k: 返回数量

        Returns:
            相关文档块列表
        """
        k = top_k or self.top_k
        results = self.vector_store.similarity_search_with_score(query, k=k)

        chunks = []
        for doc, distance in results:
            chunk = DocumentChunk(
                id=doc.metadata.get("chunk_id", ""),
                content=doc.page_content,
                document_id=doc.metadata.get("document_id", 0),
                document_name=doc.metadata.get("source_file", ""),
                page=doc.metadata.get("page"),
                metadata=doc.metadata
            )
            chunk.score = self._distance_to_similarity(distance)
            chunks.append(chunk)

        return chunks

    async def aretrieve(self, query: str, top_k: int = None) -> List[DocumentChunk]:
        """异步检索（在线程池中运行，避免阻塞事件循环）"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.retrieve, query, top_k)

    def retrieve_with_scores(self, query: str, top_k: int = None) -> List[tuple]:
        """
        检索并返回相似度分数

        Args:
            query: 查询文本
            top_k: 返回数量

        Returns:
            (DocumentChunk, score) 元组列表
        """
        k = top_k or self.top_k
        results = self.vector_store.similarity_search_with_score(query, k=k)

        chunks_with_scores = []
        for doc, distance in results:
            chunk = DocumentChunk(
                id=doc.metadata.get("chunk_id", ""),
                content=doc.page_content,
                document_id=doc.metadata.get("document_id", 0),
                document_name=doc.metadata.get("source_file", ""),
                page=doc.metadata.get("page"),
                metadata=doc.metadata
            )
            chunks_with_scores.append((chunk, self._distance_to_similarity(distance)))

        return chunks_with_scores
