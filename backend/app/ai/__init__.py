"""
AI 引擎层（AI Layer）
====================

RAG 与 Agent 的核心能力：加载、切分、向量化、检索、生成、推理。
"""
from app.ai.chains.rag_chain import RAGChain
from app.ai.llm.base import BaseLLM
from app.ai.retrievers.vector_retriever import VectorRetriever
from app.ai.splitters.recursive_splitter import RecursiveTextSplitter

__all__ = [
    "BaseLLM",
    "RAGChain",
    "VectorRetriever",
    "RecursiveTextSplitter",
]
