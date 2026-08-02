"""
工具注册表

Agent 通过此模块发现、注册、调用工具。
每个工具有名称和描述；描述会直接注入 Prompt，LLM 根据描述决定调用哪个工具。
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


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
    description: str               # 注入 Prompt 中供 LLM 阅读
    func: Callable                 # 同步函数
    async_func: Optional[Callable] = None   # 可选的异步版本
    parameters_desc: str = ""      # 参数说明，注入 Prompt


class ToolRegistry:
    """
    工具注册表

    职责：
    1. 维护工具名称 → Tool 的映射
    2. 生成工具列表描述文本供 Prompt 注入
    3. 提供同步/异步调用入口，统一捕获异常
    """

    def __init__(self):
        self._tools: Dict[str, Tool] = {}

    # ── 注册 ──────────────────────────────────────────────────────

    def register(
        self,
        name: str,
        description: str,
        parameters_desc: str = "",
        async_func: Optional[Callable] = None,
    ):
        """装饰器：将同步函数注册为工具"""
        def decorator(func: Callable) -> Callable:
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

    # ── 查询 ──────────────────────────────────────────────────────

    @property
    def tool_names(self) -> List[str]:
        return list(self._tools.keys())

    def get_tools_prompt(self) -> str:
        """生成注入 Prompt 的工具列表描述"""
        lines = []
        for t in self._tools.values():
            line = f"- {t.name}: {t.description}"
            if t.parameters_desc:
                line += f"（参数: {t.parameters_desc}）"
            lines.append(line)
        return "\n".join(lines)

    # ── 调用 ──────────────────────────────────────────────────────

    def call(self, name: str, **kwargs) -> ToolResult:
        """同步调用工具"""
        if name not in self._tools:
            return ToolResult(tool_name=name, success=False, output="", error=f"未知工具: {name}")
        tool = self._tools[name]
        try:
            output = tool.func(**kwargs)
            return ToolResult(tool_name=name, success=True, output=str(output))
        except Exception as exc:
            logger.warning("Tool %s call failed: %s", name, exc)
            return ToolResult(tool_name=name, success=False, output="", error=str(exc))

    async def acall(self, name: str, **kwargs) -> ToolResult:
        """异步调用工具（优先使用 async_func，否则线程池运行同步函数）"""
        if name not in self._tools:
            return ToolResult(tool_name=name, success=False, output="", error=f"未知工具: {name}")
        tool = self._tools[name]
        try:
            if tool.async_func is not None:
                output = await tool.async_func(**kwargs)
            else:
                loop = asyncio.get_event_loop()
                output = await loop.run_in_executor(None, lambda: tool.func(**kwargs))
            return ToolResult(tool_name=name, success=True, output=str(output))
        except Exception as exc:
            logger.warning("Tool %s async call failed: %s", name, exc)
            return ToolResult(tool_name=name, success=False, output="", error=str(exc))
