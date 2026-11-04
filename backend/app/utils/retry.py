"""
统一重试策略（Retry Layer）
==========================

LLM / Embedding 调用是跨网络的 I/O，偶发失败是常态而非异常：
连接被重置、服务端 429 限流、上游 5xx、TLS 握手抖动。
这些情况都需要重试兜底，否则一次抖动就会把 500 抛给用户。

设计取舍
--------
1. **只重试「值得重试」的错误**
   - 连接错误 / 超时 / 429 / 5xx → 重试
   - 400 参数错误 / 401 鉴权失败 / 404 模型不存在 → 立即失败。
     这类错误重试一万次也是同样的结果，只会拖慢响应、放大故障。

2. **指数退避 + 抖动**
   固定间隔重试会让多个请求在同一时刻同时发起第二次尝试，
   形成重试风暴把上游彻底打垮。指数退避把重试在时间上打散。

3. **重试次数与退避区间可配置**
   来自 settings，不同环境（开发/生产）可以走不同策略。

4. **重试日志可观测**
   tenacity 的 before_sleep_log 会在每次退避前打一条 WARNING，
   带上失败原因与等待时长，便于定位「到底是抖动还是持续故障」。

为什么不用 SDK 自带的重试
--------------------------
openai SDK 确实内置了 max_retries，但：
  - 它不区分错误类型，对 400 这类确定性错误也会白重试
  - 重试日志藏在 SDK 内部，无法接入我们的日志体系
  - 同步/异步/流式三条路径的重试行为不完全一致
这里统一交给 tenacity 管理，并把 SDK 的 max_retries 设为 0，
避免两层重试叠加（3 × 3 = 9 次，退避时间也会失控）。
"""
from __future__ import annotations

import logging

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)
from tenacity import (
    AsyncRetrying,
    Retrying,
    before_sleep_log,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

# 值得重试的异常：网络层问题 + 服务端限流/故障
RETRYABLE_EXCEPTIONS: tuple[type[BaseException], ...] = (
    APIConnectionError,     # 连接失败、被重置
    APITimeoutError,        # 请求超时
    RateLimitError,         # 429 限流
    InternalServerError,    # 上游 5xx
)


def _retryable(exc: BaseException) -> bool:
    """
    判断是否值得重试

    除已知异常类型外，状态码 >= 500 的 APIStatusError 也重试，
    覆盖 SDK 未单独建模的 502/503/504 网关错误。
    """
    if isinstance(exc, RETRYABLE_EXCEPTIONS):
        return True
    return isinstance(exc, APIStatusError) and exc.status_code >= 500


def build_sync_retryer(
    logger: logging.Logger,
    *,
    max_attempts: int,
    min_seconds: float,
    max_seconds: float,
) -> Retrying:
    """
    构建同步重试器

    Args:
        logger: 用于输出退避日志的 logger
        max_attempts: 最大尝试次数（含首次），即最多重试 max_attempts-1 次
        min_seconds: 退避下限（秒）
        max_seconds: 退避上限（秒）
    """
    return Retrying(
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=1.0, min=min_seconds, max=max_seconds),
        retry=retry_if_exception(_retryable),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,   # 重试耗尽后抛出原始异常，交由上层转成业务异常
    )


def build_async_retryer(
    logger: logging.Logger,
    *,
    max_attempts: int,
    min_seconds: float,
    max_seconds: float,
) -> AsyncRetrying:
    """构建异步重试器（参数同 build_sync_retryer）"""
    return AsyncRetrying(
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=1.0, min=min_seconds, max=max_seconds),
        retry=retry_if_exception(_retryable),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
