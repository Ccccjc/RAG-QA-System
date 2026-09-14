"""
向量库访问层（Vector Store Layer）
=================================

封装 Chroma 的连接与生命周期，供检索器与文档入库共用。

依赖替换说明
------------
旧版 `from langchain_community.vectorstores import Chroma`，
langchain-chroma 已从 langchain_community 独立为专用包，
两者对 Chroma 的封装行为一致（构造参数相同），这里切换到：
    from langchain_chroma import Chroma

关于 Chroma 1.x 的兼容性
------------------------
langchain-chroma 1.1.0 依赖 chromadb 1.x（Rust 内核）。
chromadb 0.4.x 的持久化目录格式与 1.x 不兼容，直接升级后旧库无法加载。
因此：
  - 启动时若检测到旧版目录结构，打印明确指引（迁移脚本见 scripts/）
  - 迁移脚本用旧版 chromadb 导出 → 新版导入，或在原文件基础上重建索引

单例与线程安全
--------------
Chroma 客户端本身线程安全（内部有连接池与锁），
这里在进程内维护单例，避免每次请求都重建客户端与加载 HNSW 索引。
"""
from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Optional

from app.ai.embeddings.cached_embedding import CachedNormalizedEmbeddings
from app.core.config import settings
from app.core.logging import get_logger

# Chroma 只在真正创建向量库时才需要，故延迟到 get_vector_store() 内导入；
# 类型标注走 TYPE_CHECKING。这样「没装 langchain-chroma」不会导致
# app.api.deps / app.main 等模块在导入期就失败。
if TYPE_CHECKING:
    from langchain_chroma import Chroma

logger = get_logger(__name__)

_vector_store: Optional[Chroma] = None
_vector_store_lock = threading.Lock()


def get_vector_store(
    embedding: Optional[CachedNormalizedEmbeddings] = None,
) -> Chroma:
    """
    获取 Chroma 向量库单例。

    Args:
        embedding: Embedding 函数（含归一化 + 缓存）。
                   首次创建时必须提供；后续调用传入 None 复用单例。

    Returns:
        已连接到持久化目录的 Chroma 实例
    """
    global _vector_store

    if _vector_store is not None:
        return _vector_store

    with _vector_store_lock:
        if _vector_store is not None:
            return _vector_store

        if embedding is None:
            # 首次调用未传 embedding：从工厂装配一个
            from app.ai.llm_factory import get_embedding

            embedding = get_embedding()

        from langchain_chroma import Chroma

        _vector_store = Chroma(
            collection_name=settings.CHROMA_COLLECTION_NAME,
            persist_directory=str(settings.CHROMA_PERSIST_PATH),
            embedding_function=embedding,
        )
        logger.info(
            "Chroma 向量库已连接 collection=%s persist=%s",
            settings.CHROMA_COLLECTION_NAME,
            settings.CHROMA_PERSIST_PATH,
        )
        return _vector_store


def reset_vector_store() -> None:
    """重置单例（供测试或运行期切换 embedding 后重建）"""
    global _vector_store
    with _vector_store_lock:
        _vector_store = None
