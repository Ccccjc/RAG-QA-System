"""
内置工具（Builtin Tools）
========================

提供给 ReActAgent 使用的默认工具集：
  - search_knowledge_base  向量语义检索（可按 document_ids 限定检索范围）
  - get_document_detail    按文档 ID 查元数据
  - calculator             基础四则运算（演示工具扩展能力）

calculator 的安全说明
---------------------
旧实现用 `eval(expression, {"__builtins__": {}}, math_names)`，清空
builtins 看似安全，实则 `().__class__.__base__.__subclasses__()` 这类
链式属性访问仍可触达 `os` / `subprocess`，是可沙箱逃逸的。而工具入参
直接来自 LLM 输出，一旦 prompt 被注入即可执行任意代码。

这里改为 **AST 白名单求值**：只放行数字常量、四则运算/幂/取模、一元
正负、以及 math 的纯数值函数；属性访问仅允许 `math.xxx` 常量与函数。
不再使用 eval，越界节点直接抛错。
"""
from __future__ import annotations

import ast
import asyncio
import math
import operator
from typing import Any, Optional

from app.ai.tools.tool_registry import Tool, ToolRegistry
from app.core.config import settings


# --------------------------------------------------------------------------- #
# 安全表达式求值（calculator 专用）
# --------------------------------------------------------------------------- #
_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
# 内建函数白名单
_ALLOWED_FUNCS = {"abs": abs, "round": round, "min": min, "max": max}
# math 模块中的纯数值函数（全部是纯函数，无法用于逃逸）
_MATH_FUNCS = {
    name: getattr(math, name)
    for name in dir(math)
    if not name.startswith("_") and callable(getattr(math, name))
}
# math 常量白名单（不含 inf / nan，避免污染后续计算）
_MATH_CONSTS = {name: getattr(math, name) for name in ("pi", "e", "tau")}

_MAX_EXPRESSION_LENGTH = 200
# 限制指数，避免 `9**9**9` 这类表达式造成 CPU / 内存爆炸
_MAX_POW_EXPONENT = 100


def _resolve_callable(node: ast.AST):
    """解析被调函数节点；仅放行白名单内的函数，其余返回 None"""
    if isinstance(node, ast.Name):
        return _ALLOWED_FUNCS.get(node.id)
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "math"
    ):
        return _MATH_FUNCS.get(node.attr)
    return None


def _eval_node(node: ast.AST) -> float:
    """递归求值白名单内的 AST 节点，遇到越界节点直接抛 ValueError"""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        # bool 是 int 的子类，单独排除，避免 True/False 混入数值计算
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("仅支持数字常量")
        return node.value

    if isinstance(node, ast.BinOp):
        op = _ALLOWED_BINOPS.get(type(node.op))
        if op is None:
            raise ValueError(f"不支持的运算符: {type(node.op).__name__}")
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_POW_EXPONENT:
            raise ValueError("指数过大")
        return op(left, right)

    if isinstance(node, ast.UnaryOp):
        op = _ALLOWED_UNARYOPS.get(type(node.op))
        if op is None:
            raise ValueError(f"不支持的一元运算符: {type(node.op).__name__}")
        return op(_eval_node(node.operand))

    if isinstance(node, ast.Attribute):
        if (
            isinstance(node.value, ast.Name)
            and node.value.id == "math"
            and node.attr in _MATH_CONSTS
        ):
            return _MATH_CONSTS[node.attr]
        raise ValueError("不支持的属性访问")

    if isinstance(node, ast.Call):
        func = _resolve_callable(node.func)
        if func is None:
            raise ValueError("不支持的函数调用")
        if node.keywords:
            raise ValueError("不支持关键字参数")
        return func(*(_eval_node(arg) for arg in node.args))

    raise ValueError(f"不支持的表达式: {type(node).__name__}")


def safe_calculate(expression: str) -> float:
    """按 AST 白名单安全求值数学表达式（不使用 eval）"""
    if len(expression) > _MAX_EXPRESSION_LENGTH:
        raise ValueError("表达式过长")
    return _eval_node(ast.parse(expression, mode="eval"))


# --------------------------------------------------------------------------- #
# 工具集
# --------------------------------------------------------------------------- #
def build_builtin_tools(
    retriever: Any,
    document_repo: Any = None,
    document_ids: Optional[list[int]] = None,
    user_id: Optional[int] = None,
    reranker: Any = None,
) -> ToolRegistry:
    """
    构建内置工具注册表。

    Args:
        retriever: VectorRetriever 实例（已初始化）
        document_repo: 异步 DocumentRepository 实例（用于按 ID 查询文档元数据）
        document_ids: 限定检索的文档 ID 列表；为 None 表示全库检索。
                      来自请求参数，用于让 Agent 遵守「只在这几篇文档里找」的约束。
        user_id: 当前用户主键；非空时文档详情查询同样按用户隔离。
        reranker: 检索结果重排器；None 或空实现时保持向量检索原顺序。
    """
    registry = ToolRegistry()
    allowed_doc_ids = set(document_ids) if document_ids else None

    # ------------------------------------------------------------------ #
    # 工具 1: 知识库语义检索
    # ------------------------------------------------------------------ #
    async def search_knowledge_base(query: str, top_k: int = 5) -> str:
        """从向量数据库中检索最相关的知识片段（可限定文档范围与归属用户）"""
        limit = int(top_k)
        # 重排开启时先取更大的候选池，否则重排没有选择空间
        fetch_k = (
            max(limit, settings.RERANK_CANDIDATES)
            if reranker is not None and reranker.is_active
            else limit
        )
        # Chroma 检索是同步阻塞调用，放线程池避免卡住事件循环
        chunks = await asyncio.to_thread(retriever.retrieve, query, fetch_k, user_id)

        # 请求限定了文档范围时，只保留范围内的片段
        if allowed_doc_ids is not None:
            chunks = [c for c in chunks if c.document_id in allowed_doc_ids]

        if reranker is not None and reranker.is_active and chunks:
            chunks = await reranker.rerank(query, chunks)

        chunks = chunks[:limit]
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

    registry.add(
        Tool(
            name="search_knowledge_base",
            description="在企业知识库中进行语义检索，返回与查询最相关的文档片段",
            async_func=search_knowledge_base,
            parameters_desc="query=查询文本, top_k=返回数量(默认5)",
            parameters_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索用的查询文本"},
                    "top_k": {"type": "integer", "description": "返回片段数量，默认 5"},
                },
                "required": ["query"],
            },
        )
    )

    # ------------------------------------------------------------------ #
    # 工具 2: 文档详情查询
    # ------------------------------------------------------------------ #
    async def get_document_detail(doc_id: str) -> str:
        """根据文档 ID 获取文档元数据（异步，复用请求级 DB 会话）"""
        if document_repo is None:
            return "文档查询工具未初始化。"
        try:
            doc = await document_repo.get_by_id(int(doc_id), user_id)
        except (TypeError, ValueError):
            return f"文档 ID 无效：{doc_id}"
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

    registry.add(
        Tool(
            name="get_document_detail",
            description="根据文档ID查询文档的元数据信息（文件名、类型、切分块数等）",
            async_func=get_document_detail,
            parameters_desc="doc_id=文档ID（整数）",
            parameters_schema={
                "type": "object",
                "properties": {
                    "doc_id": {"type": "integer", "description": "文档 ID"},
                },
                "required": ["doc_id"],
            },
        )
    )

    # ------------------------------------------------------------------ #
    # 工具 3: 计算器（演示工具扩展性）
    # ------------------------------------------------------------------ #
    def calculator(expression: str) -> str:
        """安全地计算数学表达式（AST 白名单，不使用 eval）"""
        try:
            return str(safe_calculate(expression))
        except Exception as exc:  # noqa: BLE001 - 计算失败返回错误文本
            return f"计算失败: {exc}"

    registry.add(
        Tool(
            name="calculator",
            description="计算数学表达式，支持基本四则运算及 math 库函数",
            func=calculator,
            parameters_desc="expression=数学表达式字符串，如 '2+3*4' 或 'math.sqrt(16)'",
            parameters_schema={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式，如 '2+3*4' 或 'math.sqrt(16)'",
                    },
                },
                "required": ["expression"],
            },
        )
    )

    return registry
