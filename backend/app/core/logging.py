"""
日志层（Logging Layer）
======================

统一日志配置，替代散落在 main.py / middleware.py 里的 print()。

为什么必须替换 print
--------------------
print 的输出不带时间、级别、模块名，且全部写入 stdout：
  - 无法按级别过滤，DEBUG 和 ERROR 混在一起
  - 容器化部署时无法被日志采集器结构化解析
  - 无法输出到文件，进程重启即丢失
  - print 是同步 I/O，高频调用会拖慢请求

本模块提供
----------
- `setup_logging()`：按 settings.DEBUG 决定级别与格式，幂等可重复调用
- `get_logger(__name__)`：模块级 logger 快捷入口

外部库降噪：chromadb 与 httpx 默认会打印大量 INFO 级请求日志，
会淹没业务日志，这里统一提到 WARNING。
"""
from __future__ import annotations

import logging
import sys
import uuid
from contextvars import ContextVar, Token
from typing import Optional

from app.core.config import settings

# 默认日志格式：
#   时间 | 级别 | 请求ID | 模块名:行号 | 消息
# request_id 让同一个请求产生的所有日志行可以被串起来（见下方 ContextVar）
DEFAULT_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(request_id)s | %(name)s:%(lineno)d | %(message)s"
)
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# 需要降噪的第三方库
_NOISY_LOGGERS = (
    "chromadb",
    "chromadb.telemetry",
    "httpx",
    "httpcore",
    "urllib3",
    "openai._base_client",
    "asyncio",
)

_configured = False


# --------------------------------------------------------------------------- #
# 请求上下文（Request Context）
#
# 用 ContextVar 而非全局变量：asyncio 下多个请求并发处理，全局变量会互相覆盖。
# ContextVar 按执行上下文隔离，天然跟随请求走，也不需要在每个函数里传 request_id。
# --------------------------------------------------------------------------- #
_request_id_var: ContextVar[str] = ContextVar("request_id", default="-")


def new_request_id() -> str:
    """生成一个短请求 ID（够用即可，不必是完整 UUID）"""
    return uuid.uuid4().hex[:12]


def set_request_id(request_id: str) -> Token:
    """设置当前上下文的请求 ID，返回可用于还原的 token"""
    return _request_id_var.set(request_id)


def reset_request_id(token: Optional[Token] = None) -> None:
    """还原请求 ID（请求结束时应调用，避免上下文泄漏到后续任务）"""
    if token is not None:
        _request_id_var.reset(token)
    else:
        _request_id_var.set("-")


def get_request_id() -> str:
    """读取当前上下文的请求 ID；无上下文时返回 '-'"""
    return _request_id_var.get()


class _RequestIdFilter(logging.Filter):
    """给每条日志记录注入 request_id，供格式串引用"""

    def filter(self, record: logging.LogRecord) -> bool:
        # 允许调用方显式指定（如后台任务），否则取当前上下文
        if not hasattr(record, "request_id"):
            record.request_id = get_request_id()
        return True


def setup_logging(level: Optional[str] = None) -> None:
    """
    初始化全局日志配置（幂等）。

    Args:
        level: 日志级别字符串（DEBUG/INFO/WARNING/ERROR）。
               为 None 时按 settings.DEBUG 自动决定。
    """
    global _configured

    if level is None:
        level = "DEBUG" if settings.DEBUG else "INFO"

    root = logging.getLogger()
    # 幂等：重复调用时只更新级别，不重复添加 handler
    # （重复添加会导致同一条日志打印两次）
    if not _configured:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(DEFAULT_FORMAT, datefmt=DATE_FORMAT))
        # 过滤器挂在 handler 上：所有经此 handler 输出的记录都会带上 request_id
        handler.addFilter(_RequestIdFilter())
        root.addHandler(handler)
        _configured = True

    root.setLevel(level)

    # 第三方库降噪
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """获取模块级 logger。推荐用法：logger = get_logger(__name__)"""
    return logging.getLogger(name)
