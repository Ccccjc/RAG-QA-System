"""
基于官方 OpenAI SDK 的统一 LLM 实现
==================================

智谱 GLM 与阿里云百炼（通义千问）都已提供 OpenAI 兼容端点，
因此可以用同一个 `openai` SDK 驱动两者，彻底移除已进入维护末期的
`zhipuai` / `dashscope` 私有 SDK。

相比旧实现的改进
----------------
1. **一个实现覆盖多家厂商**
   旧代码为智谱、通义各写了一份几乎相同的 `ZhipuLLM` / `QwenLLM`，
   同步/异步/流式/多轮 4 个方法 × 2 家 = 8 处重复逻辑。
   这里收敛为一份，通过 base_url 区分厂商。

2. **真正的异步，而非线程池伪装**
   旧代码的 `ainvoke` 是 `await loop.run_in_executor(None, self.invoke)`，
   本质仍是同步阻塞，只是把阻塞丢到线程池，依然占用一个线程。
   这里直接调用 openai SDK 的原生 `AsyncOpenAI` 客户端，
   全程复用 HTTP 连接池，无额外线程开销。

3. **真流式异步**
   旧代码的流式是同步生成器 + `asyncio.Queue` 桥接，层层手动搬运。
   这里用 `AsyncOpenAI` 的原生异步流式迭代器，代码量减半，
   且不再有「生产者线程未正确结束导致队列悬挂」的隐患。

4. **超时 + 重试**
   通过 `app.utils.retry` 的指数退避策略，网络抖动自动重试，
   确定性错误（401/400）立即失败，重试日志可观测。

Mock 模式
---------
未配置有效 API Key 时进入 Mock 模式，返回带说明的占位回复，
保证项目在无密钥时也能跑通全链路（便于开发与演示）。
生产环境未配密钥会打印明确告警。
"""
from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any, Optional

from openai import AsyncOpenAI, OpenAI

from app.ai.llm.base import BaseLLM, ChatTurn, ToolCall
from app.core.config import settings
from app.core.logging import get_logger
from app.core.metrics import get_metrics
from app.utils.retry import build_async_retryer, build_sync_retryer

logger = get_logger(__name__)


def _record_llm_call(duration: float, ok: bool) -> None:
    """记录一次真实 LLM 调用（Mock 模式不计入——那没有上游成本）"""
    metrics = get_metrics()
    metrics.incr("llm_calls_total")
    if not ok:
        metrics.incr("llm_calls_failed_total")
    metrics.observe("llm_latency_seconds", duration)


def _parse_arguments(raw: Optional[str]) -> dict[str, Any]:
    """
    解析工具调用参数

    模型偶尔会产出非法 JSON（多余逗号、截断）。这里兜底为空参数并告警，
    让工具按「缺参数」自然失败，而不是把异常抛穿整个推理循环。
    """
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        logger.warning("工具调用参数不是合法 JSON（%s），按空参数处理: %r", exc, raw)
        return {}
    return parsed if isinstance(parsed, dict) else {}


class OpenAICompatibleLLM(BaseLLM):
    """
    基于 OpenAI 兼容协议的 LLM 实现

    Args:
        api_key: 提供商 API Key
        base_url: OpenAI 兼容端点
        model: 模型名
        temperature: 采样温度
        max_tokens: 单次生成的最大 token 数
        mock: 是否强制 Mock 模式（默认由 API Key 是否有效自动判定）
    """

    def __init__(
        self,
        *,
        api_key: Optional[str],
        base_url: str,
        model: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        mock: Optional[bool] = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.temperature = temperature if temperature is not None else settings.LLM_TEMPERATURE
        self.max_tokens = max_tokens if max_tokens is not None else settings.LLM_MAX_TOKENS

        # 未显式指定 mock 时，按「是否有有效 Key」自动判定
        self.use_mock = (
            mock
            if mock is not None
            else not self._is_valid_key(api_key)
        )

        # SDK 自带的 max_retries 置 0，重试统一交给 app.utils.retry 管理，
        # 避免两层重试叠加导致退避时间失控
        self._client: Optional[OpenAI] = None
        self._async_client: Optional[AsyncOpenAI] = None

        if self.use_mock:
            logger.warning(
                "LLM 未配置有效 API Key，进入 Mock 模式（model=%s, base_url=%s）",
                model,
                base_url,
            )
        else:
            # 同步客户端延迟到首次 invoke 时创建，避免 import 期建连
            pass

    # ------------------------------------------------------------------ #
    # 客户端
    # ------------------------------------------------------------------ #
    @staticmethod
    def _is_valid_key(api_key: Optional[str]) -> bool:
        """判断 API Key 是否有效（非空且不是占位符）"""
        if not api_key:
            return False
        lowered = api_key.strip().lower()
        placeholders = {
            "your_api_key",
            "your_api_key_here",
            "your_zhipu_api_key_here",
            "your_dashscope_api_key",
            "your_dashscope_api_key_here",
            "change_me",
            "sk-xxx",
        }
        return lowered not in placeholders

    def _get_client(self) -> OpenAI:
        """获取同步客户端（惰性创建，线程安全由 SDK 连接池保证）"""
        if self._client is None:
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=settings.LLM_TIMEOUT_SECONDS,
                max_retries=0,
            )
        return self._client

    def _get_async_client(self) -> AsyncOpenAI:
        """获取异步客户端（惰性创建）"""
        if self._async_client is None:
            self._async_client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=settings.LLM_TIMEOUT_SECONDS,
                max_retries=0,
            )
        return self._async_client

    # ------------------------------------------------------------------ #
    # Mock
    # ------------------------------------------------------------------ #
    def _mock_response(self, prompt: str) -> str:
        """生成 Mock 回复"""
        return (
            "[Mock 模式] 这是一个模拟回复。\n\n"
            f"由于未配置有效的 API Key，LLM 运行在 Mock 模式下。\n\n"
            f"您的问题是：{prompt[:100]}{'...' if len(prompt) > 100 else ''}\n\n"
            "要启用完整功能，请在 backend/.env 中配置对应厂商的 API Key。"
        )

    # ------------------------------------------------------------------ #
    # 原生 Function Calling
    # ------------------------------------------------------------------ #
    @property
    def supports_tool_calling(self) -> bool:
        """Mock 模式无法真正发起工具调用，返回 False 让上层回退文本协议"""
        return not self.use_mock

    async def achat(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
    ) -> ChatTurn:
        """
        基于多轮消息生成一轮输出（OpenAI tools 协议）

        tools 为空或处于 Mock 模式时退化为普通多轮对话（不带工具）。
        """
        if not messages:
            return ChatTurn(content="")

        if self.use_mock or not tools:
            return ChatTurn(content=await self._ainvoke_messages(messages))

        async def _call() -> ChatTurn:
            response = await self._get_async_client().chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            message = response.choices[0].message
            return ChatTurn(
                content=message.content or "",
                tool_calls=[
                    ToolCall(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=_parse_arguments(tc.function.arguments),
                    )
                    for tc in (getattr(message, "tool_calls", None) or [])
                ],
            )

        retryer = build_async_retryer(
            logger,
            max_attempts=settings.LLM_MAX_RETRIES,
            min_seconds=settings.LLM_RETRY_MIN_SECONDS,
            max_seconds=settings.LLM_RETRY_MAX_SECONDS,
        )
        started = time.perf_counter()
        ok = False
        try:
            result = await retryer(_call)
            ok = True
            return result
        finally:
            _record_llm_call(time.perf_counter() - started, ok)

    async def _ainvoke_messages(self, messages: list[dict[str, Any]]) -> str:
        """无工具的多轮对话（Mock 模式返回占位回复）"""
        if self.use_mock:
            last_user = next(
                (m.get("content", "") for m in reversed(messages) if m.get("role") == "user"),
                "",
            )
            return self._mock_response(str(last_user))

        async def _call() -> str:
            response = await self._get_async_client().chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return response.choices[0].message.content or ""

        retryer = build_async_retryer(
            logger,
            max_attempts=settings.LLM_MAX_RETRIES,
            min_seconds=settings.LLM_RETRY_MIN_SECONDS,
            max_seconds=settings.LLM_RETRY_MAX_SECONDS,
        )
        return await retryer(_call)

    # ------------------------------------------------------------------ #
    # 同步
    # ------------------------------------------------------------------ #
    def invoke(self, prompt: str) -> str:
        """同步生成完整文本"""
        if self.use_mock:
            return self._mock_response(prompt)

        def _call() -> str:
            response = self._get_client().chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            content = response.choices[0].message.content
            return content or ""

        retryer = build_sync_retryer(
            logger,
            max_attempts=settings.LLM_MAX_RETRIES,
            min_seconds=settings.LLM_RETRY_MIN_SECONDS,
            max_seconds=settings.LLM_RETRY_MAX_SECONDS,
        )
        started = time.perf_counter()
        ok = False
        try:
            result = retryer(_call)  # type: ignore[no-any-return]
            ok = True
            return result
        finally:
            _record_llm_call(time.perf_counter() - started, ok)

    async def ainvoke(self, prompt: str) -> str:
        """异步生成完整文本"""
        if self.use_mock:
            return self._mock_response(prompt)

        async def _call() -> str:
            response = await self._get_async_client().chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            content = response.choices[0].message.content
            return content or ""

        retryer = build_async_retryer(
            logger,
            max_attempts=settings.LLM_MAX_RETRIES,
            min_seconds=settings.LLM_RETRY_MIN_SECONDS,
            max_seconds=settings.LLM_RETRY_MAX_SECONDS,
        )
        started = time.perf_counter()
        ok = False
        try:
            result = await retryer(_call)  # type: ignore[no-any-return]
            ok = True
            return result
        finally:
            _record_llm_call(time.perf_counter() - started, ok)

    # ------------------------------------------------------------------ #
    # 流式
    # ------------------------------------------------------------------ #
    def stream(self, prompt: str) -> Iterator[str]:
        """同步流式生成"""
        if self.use_mock:
            text = self._mock_response(prompt)
            yield from text
            return

        # 流式暂不做重试（重试会导致已产出的片段重复），
        # 失败由上层捕获并整体降级
        stream = self._get_client().chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    async def astream(self, prompt: str) -> AsyncIterator[str]:
        """异步流式生成"""
        if self.use_mock:
            for chunk in self.stream(prompt):
                yield chunk
            return

        stream = await self._get_async_client().chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
        )
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
