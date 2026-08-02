"""
内置工具：提供给 ReActAgent 使用的默认工具集

包含：
  - search_knowledge_base  向量语义检索
  - get_document_detail    按文档 ID 查元数据
  - calculator             基础四则运算（展示工具扩展能力）
"""
from __future__ import annotations

import logging
import math
from typing import List, Optional

from app.ai.tools.tool_registry import Tool, ToolRegistry

logger = logging.getLogger(__name__)


def build_builtin_tools(retriever, document_repo_sync_getter) -> ToolRegistry:
    """
    构建内置工具注册表。

    Args:
        retriever: VectorRetriever 实例（已初始化）
        document_repo_sync_getter: 同步获取文档元数据的可调用对象
            签名: (doc_id: int) -> Optional[Document]
    """
    registry = ToolRegistry()

    # ── 工具 1: 知识库语义检索 ────────────────────────────────────

    def search_knowledge_base(query: str, top_k: int = 5) -> str:
        """从向量数据库中检索最相关的知识片段"""
        chunks = retriever.retrieve(query, top_k=int(top_k))
        if not chunks:
            return "知识库中未找到相关内容。"
        parts = []
        for i, chunk in enumerate(chunks, 1):
            score_pct = f"{chunk.score * 100:.1f}%"
            header = f"[片段{i} | 来源: {chunk.document_name}"
            if chunk.page:
                header += f" 第{chunk.page}页"
            header += f" | 相关度: {score_pct}]"
            parts.append(f"{header}\n{chunk.content}")
        return "\n\n".join(parts)

    registry.add(Tool(
        name="search_knowledge_base",
        description="在企业知识库中进行语义检索，返回与查询最相关的文档片段",
        func=search_knowledge_base,
        parameters_desc="query=查询文本, top_k=返回数量(默认5)",
    ))

    # ── 工具 2: 文档详情查询 ─────────────────────────────────────

    def get_document_detail(doc_id: int) -> str:
        """根据文档 ID 获取文档元数据"""
        doc = document_repo_sync_getter(int(doc_id))
        if doc is None:
            return f"未找到 ID={doc_id} 的文档。"
        return (
            f"文档ID: {doc.id}\n"
            f"文件名: {doc.filename}\n"
            f"类型: {doc.file_type}\n"
            f"大小: {doc.file_size} 字节\n"
            f"切分块数: {doc.chunk_count}\n"
            f"状态: {doc.status}\n"
            f"创建时间: {doc.created_at}"
        )

    registry.add(Tool(
        name="get_document_detail",
        description="根据文档ID查询文档的元数据信息（文件名、类型、切分块数等）",
        func=get_document_detail,
        parameters_desc="doc_id=文档ID（整数）",
    ))

    # ── 工具 3: 计算器（演示工具扩展性）────────────────────────────

    def calculator(expression: str) -> str:
        """安全地计算数学表达式"""
        allowed_names = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
        allowed_names.update({"abs": abs, "round": round})
        try:
            result = eval(expression, {"__builtins__": {}}, allowed_names)  # noqa: S307
            return str(result)
        except Exception as exc:
            return f"计算失败: {exc}"

    registry.add(Tool(
        name="calculator",
        description="计算数学表达式，支持基本四则运算及 math 库函数",
        func=calculator,
        parameters_desc="expression=数学表达式字符串，如 '2+3*4' 或 'math.sqrt(16)'",
    ))

    return registry
