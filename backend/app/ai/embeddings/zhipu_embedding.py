"""
智谱 AI Embedding 实现
支持 Mock 模式（无 API Key 时使用假向量）
"""
from typing import List
import numpy as np
from langchain_core.embeddings import Embeddings

from app.core.config import settings


class ZhipuEmbedding(Embeddings):
    """智谱 AI Embedding 实现"""

    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or settings.ZHIPU_API_KEY
        self.model = model or settings.ZHIPU_EMBEDDING_MODEL
        self.dimension = 1024  # 向量维度

        # 检查是否有有效的 API Key
        self.use_mock = not self.api_key or self.api_key == "your_zhipu_api_key_here"

        if not self.use_mock:
            try:
                from zhipuai import ZhipuAI
                self.client = ZhipuAI(api_key=self.api_key)
            except Exception:
                self.use_mock = True
        else:
            self.client = None

    def _mock_embedding(self, text: str) -> List[float]:
        """生成 Mock 向量（基于文本哈希）"""
        # 使用文本哈希生成确定性向量
        np.random.seed(hash(text) % (2**32))
        vector = np.random.randn(self.dimension)
        vector = vector / np.linalg.norm(vector)  # 归一化
        return vector.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        批量文本向量化

        Args:
            texts: 文本列表

        Returns:
            向量列表
        """
        if self.use_mock:
            return [self._mock_embedding(text) for text in texts]

        response = self.client.embeddings.create(
            model=self.model,
            input=texts
        )
        return [item.embedding for item in response.data]

    def embed_query(self, text: str) -> List[float]:
        """
        单个查询向量化

        Args:
            text: 查询文本

        Returns:
            向量
        """
        if self.use_mock:
            return self._mock_embedding(text)

        response = self.client.embeddings.create(
            model=self.model,
            input=[text]
        )
        return response.data[0].embedding

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        """异步批量向量化"""
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> List[float]:
        """异步单个向量化"""
        return self.embed_query(text)
