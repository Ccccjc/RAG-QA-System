"""
指标注册表（Metrics Layer）
==========================

进程内轻量指标：计数器 + 耗时统计（count / sum / avg / min / max）。
导出为 JSON 由 `/health/metrics` 暴露，便于接入任意采集端。

设计取舍
--------
1. **不引入 prometheus_client**
   上重依赖之前先把「可观测」这件事做出来。当前实现只有几十行，
   接入 Prometheus 时把 `snapshot()` 换成 Collector 即可。

2. **进程内、非持久**
   多 worker 部署时每个进程各持一份，聚合交给采集端。这是刻意的最小实现，
   不做跨进程共享（那需要 Redis/StatsD 之类的额外组件）。

3. **有界基数（很重要）**
   路径必须先归一化：`/documents/123` 与 `/documents/456` 要折叠成同一个
   `/documents/{id}`。否则每个文档 ID、每个会话 UUID 都会裂出一个新的时间
   序列——**指标本身会变成内存泄漏源**，这是可观测性最常见的自伤方式。

线程安全
--------
指标会被事件循环线程与 `asyncio.to_thread` 派发的工作线程同时写入
（检索、Embedding 都在线程池里跑），因此用 threading.Lock 而非 asyncio.Lock。
"""
from __future__ import annotations

import math
import re
import threading
import time
from contextlib import contextmanager
from typing import Iterator


# 需要折叠成 {id} 的路径片段：
#   - 纯数字（自增主键）
#   - 长十六进制 / UUID（会话 ID 等）
_ID_SEGMENT_RE = re.compile(r"^\d+$|^[0-9a-fA-F][0-9a-fA-F-]{7,}$")


def normalize_path(path: str) -> str:
    """
    把路径中的标识符折叠为 `{id}`，避免指标基数随数据量无限增长

    例：``/api/v1/chat/sessions/5994a2a6-7ba0-4d4b-afc0-1c7a3887a327``
        → ``/api/v1/chat/sessions/{id}``
    """
    return "/".join(
        "{id}" if _ID_SEGMENT_RE.match(segment) else segment
        for segment in path.split("/")
    )


class Metrics:
    """计数器 + 耗时统计（线程安全）"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, float] = {}
        self._timers: dict[str, dict[str, float]] = {}
        self._started_at = time.time()

    # ------------------------------------------------------------------ #
    # 写入
    # ------------------------------------------------------------------ #
    def incr(self, name: str, value: float = 1.0) -> None:
        """计数器 +value（默认 +1）"""
        with self._lock:
            self._counters[name] = self._counters.get(name, 0.0) + value

    def observe(self, name: str, seconds: float) -> None:
        """记录一次耗时观测"""
        with self._lock:
            timer = self._timers.get(name)
            if timer is None:
                timer = {"count": 0.0, "sum": 0.0, "min": seconds, "max": seconds}
                self._timers[name] = timer
            timer["count"] += 1
            timer["sum"] += seconds
            timer["min"] = min(timer["min"], seconds)
            timer["max"] = max(timer["max"], seconds)

    @contextmanager
    def timeit(self, name: str) -> Iterator[None]:
        """上下文管理器：退出时记录耗时（异常也记，便于观察失败路径的耗时）"""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.observe(name, time.perf_counter() - start)

    def reset(self) -> None:
        """清空所有指标（供测试使用）"""
        with self._lock:
            self._counters.clear()
            self._timers.clear()

    # ------------------------------------------------------------------ #
    # 读取
    # ------------------------------------------------------------------ #
    def snapshot(self) -> dict:
        """导出当前指标快照"""
        with self._lock:
            counters = {k: round(v, 3) for k, v in self._counters.items()}
            timers = {
                name: {
                    "count": int(t["count"]),
                    "sum_seconds": round(t["sum"], 4),
                    "avg_seconds": round(t["sum"] / t["count"], 4) if t["count"] else 0.0,
                    "min_seconds": round(t["min"], 4),
                    "max_seconds": round(t["max"], 4),
                }
                for name, t in self._timers.items()
            }
        return {
            "uptime_seconds": round(time.time() - self._started_at, 1),
            "counters": counters,
            "timers": timers,
        }


_metrics = Metrics()


def get_metrics() -> Metrics:
    """获取全局指标注册表"""
    return _metrics
