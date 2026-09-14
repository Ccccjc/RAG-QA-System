"""
Embedding 层（Embedding Layer）

对外暴露 OpenAI 兼容实现与归一化缓存装饰器。
"""
from app.ai.embeddings.cached_embedding import (
    CachedNormalizedEmbeddings,
    l2_normalize,
)
from app.ai.embeddings.openai_compatible import OpenAICompatibleEmbedding

__all__ = [
    "OpenAICompatibleEmbedding",
    "CachedNormalizedEmbeddings",
    "l2_normalize",
]
