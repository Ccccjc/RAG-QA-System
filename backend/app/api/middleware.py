"""
中间件（Middleware Layer）
=========================

请求可观测中间件，做三件事：

1. **请求 ID**：为每个请求分配（或沿用上游传入的）request id，注入日志上下文
   与响应头，使同一请求产生的所有日志行可被串起来。
2. **指标采集**：HTTP 请求计数与耗时；**路径先归一化**，否则每个文档 ID、
   每个会话 UUID 都会裂出新的时间序列，指标自身成为内存泄漏源。
3. **访问日志**：方法、路径、状态码、耗时。
"""
from __future__ import annotations

import time

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

from app.core.logging import (
    get_logger,
    new_request_id,
    reset_request_id,
    set_request_id,
)
from app.core.metrics import get_metrics, normalize_path

logger = get_logger(__name__)


def _record_http_metrics(path: str, status_code: int, duration: float) -> None:
    """记录一次 HTTP 请求的计数与耗时"""
    metrics = get_metrics()
    metrics.incr("http_requests_total")
    metrics.incr(f"http_requests_total{{status={status_code // 100}xx}}")
    metrics.observe(f"http_request_seconds{{path={path}}}", duration)


class LoggingMiddleware(BaseHTTPMiddleware):
    """请求可观测中间件：请求 ID + 指标 + 访问日志"""

    REQUEST_ID_HEADER = "X-Request-ID"

    async def dispatch(self, request: Request, call_next):
        # 上游（网关/调用方）传了就沿用，便于跨服务串联；否则自己生成
        request_id = request.headers.get(self.REQUEST_ID_HEADER) or new_request_id()
        token = set_request_id(request_id)

        start_time = time.perf_counter()
        path = normalize_path(request.url.path)
        status_code = 500  # 未捕获异常时保持 5xx，指标才不会漏记失败请求

        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers[self.REQUEST_ID_HEADER] = request_id
            response.headers["X-Process-Time"] = f"{time.perf_counter() - start_time:.3f}"
            return response
        except Exception:
            # 异常路径也要记录（由全局异常处理器兜底转 500）
            logger.exception("%s %s 处理异常", request.method, request.url.path)
            raise
        finally:
            duration = time.perf_counter() - start_time
            _record_http_metrics(path, status_code, duration)
            logger.info(
                "%s %s -> %d (%.3fs)",
                request.method,
                request.url.path,
                status_code,
                duration,
            )
            # 还原上下文，避免请求 ID 泄漏到后续任务
            reset_request_id(token)
