"""
通义千问 Embedding 实现
支持 Mock 模式（无 API Key 时使用假向量）
"""
from typing import List
import numpy as np
from langchain_core.embeddings import Embeddings

from app.core.config import settings


class QwenEmbedding(Embeddings):
    """通义千问 Embedding 实现"""

    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or settings.DASHSCOPE_API_KEY
        self.model = model or "text-embedding-v2"  # 通义千问 Embedding 模型
        self.dimension = 1536  # 向量维度

        # 检查是否有有效的 API Key
        self.use_mock = not self.api_key or self.api_key == "your_dashscope_api_key"

        if not self.use_mock:
            try:
                import dashscope
                dashscope.api_key = self.api_key
                self.dashscope = dashscope
            except Exception:
                self.use_mock = True
        else:
            self.dashscope = None

    def _mock_embedding(self, text: str) -> List[float]:
        """生成 Mock 向量（基于文本哈希）"""
        np.random.seed(hash(text) % (2**32))
        vector = np.random.randn(self.dimension)
        vector = vector / np.linalg.norm(vector)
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

        from dashscope import TextEmbedding

        response = TextEmbedding.call(
            model=self.model,
            input=texts
        )

        if response.status_code == 200:
            return [item['embedding'] for item in response.output['embeddings']]
        else:
            raise Exception(f"通义千问 Embedding 调用失败: {response.code} - {response.message}")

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

        from dashscope import TextEmbedding

        response = TextEmbedding.call(
            model=self.model,
            input=[text]
        )

        if response.status_code == 200:
            return response.output['embeddings'][0]['embedding']
        else:
            raise Exception(f"通义千问 Embedding 调用失败: {response.code} - {response.message}")

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        """异步批量向量化"""
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> List[float]:
        """异步单个向量化"""
        return self.embed_query(text)
