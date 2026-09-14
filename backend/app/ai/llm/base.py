"""
LLM 统一协议（Protocol）
========================

定义所有 LLM 提供商必须实现的接口，隔离上层业务与具体厂商 SDK。

上层（RAGChain / ReActAgent / IntentClassifier / MemoryManager）
只依赖这个协议，不 import 任何厂商 SDK。新增厂商只需实现该协议，
业务代码零改动——这是整个 AI 层解耦的关键。

接口设计说明
------------
一个最小可用的 LLM 需要四条能力：
    invoke     同步生成（返回完整文本）
    ainvoke    异步生成
    stream     同步流式（迭代器，逐段返回）
    astream    异步流式（异步迭代器）

其中 `ainvoke` 与 `astream` 是 FastAPI 异步框架真正使用的路径；
`invoke` / `stream` 保留给同步调用方（脚本、测试、线程池降级）。

默认实现
--------
本协议用 Protocol 类只做「能力声明」，不含默认实现。
`chat(messages)` 这类多轮对话的便捷方法由具体实现自行提供，
不强行纳入协议，避免用不到的抽象污染所有实现。
"""
from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class BaseLLM(Protocol):
    """LLM 提供商的统一协议接口"""

    def invoke(self, prompt: str) -> str:
        """同步生成，返回完整文本"""
        ...

    async def ainvoke(self, prompt: str) -> str:
        """异步生成，返回完整文本"""
        ...

    def stream(self, prompt: str) -> Iterator[str]:
        """同步流式生成，逐段产出文本"""
        ...

    def astream(self, prompt: str) -> AsyncIterator[str]:
        """异步流式生成，逐段产出文本"""
        ...


# --------------------------------------------------------------------------- #
# 原生 Function Calling 协议
#
# 文本协议（让模型输出「行动: xxx」再由正则解析）对格式漂移很脆弱：
# 少写一个换行、用英文冒号、多输出一句解释，解析就失败。OpenAI 的 tools
# 协议把参数变成结构化 JSON，由 SDK 保证格式，鲁棒性高一个量级。
#
# 这里用一个**可选协议**表达该能力：实现了 achat 的 LLM 才走原生工具调用，
# 其余（如 Mock 模式、不支持 tools 的兼容端点）自动回退到文本协议。
# --------------------------------------------------------------------------- #

@dataclass
class ToolCall:
    """模型发起的一次工具调用"""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def as_openai(self) -> dict[str, Any]:
        """还原为 OpenAI 消息格式，供后续轮次回传给模型"""
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, ensure_ascii=False),
            },
        }


@dataclass
class ChatTurn:
    """一轮模型输出：要么是文本回答，要么是若干工具调用"""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)

    def as_assistant_message(self) -> dict[str, Any]:
        """转成 assistant 消息，写回消息序列"""
        message: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            message["tool_calls"] = [tc.as_openai() for tc in self.tool_calls]
        return message


@runtime_checkable
class ToolCallingLLM(Protocol):
    """支持原生工具调用的 LLM（OpenAI tools 协议）"""

    @property
    def supports_tool_calling(self) -> bool:
        """是否具备可用的原生工具调用能力（Mock 模式应为 False）"""
        ...

    async def achat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> ChatTurn:
        """基于多轮消息生成一轮输出；tools 为 OpenAI 工具 schema 列表"""
        ...
