"""
工具注册表（Tool Registry）
==========================

Agent 通过此模块发现、注册、调用工具。
每个工具有名称和描述；描述直接注入 Prompt，LLM 根据描述决定调用哪个工具。

改进点
------
- 用 `typing.Protocol` 声明工具可调用对象的形状，替代散落的 Callable
- 同步函数统一用 asyncio.to_thread 派发（替代 run_in_executor 手写）
- 保留旧版的「异步优先、同步降级线程池」语义
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Optional

from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ToolResult:
    """工具调用结果"""

    tool_name: str
    success: bool
    output: str
    error: Optional[str] = None

    def __str__(self) -> str:
        return self.output if self.success else f"[错误] {self.error}"


@dataclass
class Tool:
    """工具描述符"""

    name: str
    description: str                                  # 注入 Prompt 供 LLM 阅读
    func: Optional[Callable[..., Any]] = None         # 同步函数
    async_func: Optional[Callable[..., Any]] = None   # 可选的异步版本
    parameters_desc: str = ""                          # 参数说明（文本协议注入 Prompt）
    # JSON Schema（原生 function calling 用）。文本协议靠 parameters_desc
    # 让模型「看着写」，原生协议靠 schema 让模型「按结构填」，后者稳定得多。
    parameters_schema: Optional[dict[str, Any]] = None

    def to_openai_schema(self) -> dict[str, Any]:
        """转成 OpenAI tools 协议里的 function schema"""
        description = self.description
        if self.parameters_desc:
            description = f"{description}（参数: {self.parameters_desc}）"
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": description,
                "parameters": self.parameters_schema
                or {"type": "object", "properties": {}},
            },
        }


class ToolRegistry:
    """
    工具注册表

    职责：
    1. 维护工具名称 → Tool 的映射
    2. 生成工具列表描述文本供 Prompt 注入
    3. 提供同步/异步调用入口，统一捕获异常
    """

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    # ------------------------------------------------------------------ #
    # 注册
    # ------------------------------------------------------------------ #
    def register(
        self,
        name: str,
        description: str,
        parameters_desc: str = "",
        async_func: Optional[Callable[..., Any]] = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """装饰器：将同步函数注册为工具"""

        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            self._tools[name] = Tool(
                name=name,
                description=description,
                func=func,
                async_func=async_func,
                parameters_desc=parameters_desc,
            )
            logger.debug("Tool registered: %s", name)
            return func

        return decorator

    def add(self, tool: Tool) -> None:
        """直接注册 Tool 对象"""
        self._tools[tool.name] = tool
        logger.debug("Tool registered: %s", tool.name)

    # ------------------------------------------------------------------ #
    # 查询
    # ------------------------------------------------------------------ #
    @property
    def tool_names(self) -> list[str]:
        return list(self._tools.keys())

    def get_tools_prompt(self) -> str:
        """生成注入 Prompt 的工具列表描述（供文本 ReAct 协议使用）"""
        lines = []
        for t in self._tools.values():
            line = f"- {t.name}: {t.description}"
            if t.parameters_desc:
                line += f"（参数: {t.parameters_desc}）"
            lines.append(line)
        return "\n".join(lines)

    def to_openai_schemas(self) -> list[dict[str, Any]]:
        """生成 OpenAI tools 协议的工具 schema 列表（供原生 function calling 使用）"""
        return [t.to_openai_schema() for t in self._tools.values()]

    # ------------------------------------------------------------------ #
    # 调用
    # ------------------------------------------------------------------ #
    def call(self, name: str, *args: Any, **kwargs: Any) -> ToolResult:
        """同步调用工具"""
        if name not in self._tools:
            return ToolResult(tool_name=name, success=False, output="", error=f"未知工具: {name}")
        tool = self._tools[name]
        try:
            if tool.func is None:
                return ToolResult(
                    tool_name=name, success=False, output="",
                    error=f"工具 {name} 仅支持异步调用",
                )
            output = tool.func(*args, **kwargs)
            return ToolResult(tool_name=name, success=True, output=str(output))
        except Exception as exc:  # noqa: BLE001 - 工具错误降级为错误文本
            logger.warning("工具 %s 调用失败: %s", name, exc)
            return ToolResult(tool_name=name, success=False, output="", error=str(exc))

    async def acall(self, name: str, *args: Any, **kwargs: Any) -> ToolResult:
        """异步调用工具（优先 async_func，否则线程池运行同步函数）"""
        if name not in self._tools:
            return ToolResult(tool_name=name, success=False, output="", error=f"未知工具: {name}")
        tool = self._tools[name]
        try:
            if tool.async_func is not None:
                output = await tool.async_func(*args, **kwargs)
            elif tool.func is not None:
                output = await asyncio.to_thread(partial(tool.func, *args, **kwargs))
            else:
                return ToolResult(
                    tool_name=name, success=False, output="",
                    error=f"工具 {name} 未实现",
                )
            return ToolResult(tool_name=name, success=True, output=str(output))
        except Exception as exc:  # noqa: BLE001
            logger.warning("工具 %s 异步调用失败: %s", name, exc)
            return ToolResult(tool_name=name, success=False, output="", error=str(exc))
