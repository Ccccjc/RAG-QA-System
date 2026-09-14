"""
健康检查 API
============

除基础存活探测外，附带可观测性端点：

- ``/health/cache-stats`` —— Embedding 缓存明细（命中率 / 熔断状态）
- ``/health/metrics``     —— 进程内指标快照（HTTP / LLM / Agent / 缓存）
"""
from __future__ import annotations

from fastapi import APIRouter

from app.core.cache import get_embedding_cache
from app.core.metrics import get_metrics
from app.schemas.common import BaseResponse

router = APIRouter()


@router.get("", response_model=BaseResponse)
async def health_check():
    """健康检查"""
    return BaseResponse(message="服务运行正常")


@router.get("/ping")
async def ping():
    """Ping 接口"""
    return {"pong": True}


@router.get("/cache-stats")
async def cache_stats():
    """Embedding 缓存统计（可观测性）"""
    return get_embedding_cache().stats()


@router.get("/metrics")
async def metrics():
    """
    进程内指标快照

    - ``counters``：HTTP 请求数、LLM 调用数/失败数、Agent 运行与工具调用数
    - ``timers``：各类操作的耗时分布（count / sum / avg / min / max）
    - ``embedding_cache``：缓存命中率与熔断状态

    注意：指标是**进程内**的，多 worker 部署时每个进程各持一份，聚合交给采集端。
    """
    snapshot = get_metrics().snapshot()
    snapshot["embedding_cache"] = get_embedding_cache().stats()
    return snapshot
