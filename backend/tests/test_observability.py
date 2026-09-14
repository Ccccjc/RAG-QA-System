"""
可观测性（Observability）测试
=============================

覆盖 D-5：

- 指标注册表：计数、耗时分布（count/sum/avg/min/max）、异常也计入
- 路径归一化：ID/UUID 折叠为 `{id}`，控制指标基数
- 请求 ID：中间件生成/沿用、注入日志上下文、**传播到下游端点**、请求间不串
- `/health/metrics` 端点：汇总 HTTP / LLM / Agent / 缓存
"""
from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.middleware import LoggingMiddleware
from app.core.logging import get_request_id
from app.core.metrics import Metrics, get_metrics, normalize_path


# --------------------------------------------------------------------------- #
# 指标注册表
# --------------------------------------------------------------------------- #
class TestMetrics:
    def test_counters_accumulate(self):
        metrics = Metrics()

        metrics.incr("a")
        metrics.incr("a", 2)

        assert metrics.snapshot()["counters"] == {"a": 3.0}

    def test_timers_report_distribution(self):
        metrics = Metrics()

        metrics.observe("t", 1.0)
        metrics.observe("t", 3.0)

        timer = metrics.snapshot()["timers"]["t"]
        assert timer["count"] == 2
        assert timer["sum_seconds"] == pytest.approx(4.0)
        assert timer["avg_seconds"] == pytest.approx(2.0)
        assert timer["min_seconds"] == pytest.approx(1.0)
        assert timer["max_seconds"] == pytest.approx(3.0)

    def test_timeit_records_even_when_exception_raised(self):
        """失败路径的耗时同样要看得到，否则只能观测到成功请求"""
        metrics = Metrics()

        with pytest.raises(RuntimeError):
            with metrics.timeit("t"):
                raise RuntimeError("boom")

        assert metrics.snapshot()["timers"]["t"]["count"] == 1

    def test_empty_metrics_snapshot_is_well_formed(self):
        snapshot = Metrics().snapshot()

        assert snapshot["counters"] == {}
        assert snapshot["timers"] == {}
        assert snapshot["uptime_seconds"] >= 0

    def test_reset_clears_everything(self):
        metrics = Metrics()
        metrics.incr("a")
        metrics.observe("t", 1.0)

        metrics.reset()

        assert metrics.snapshot()["counters"] == {}
        assert metrics.snapshot()["timers"] == {}


# --------------------------------------------------------------------------- #
# 路径归一化（指标基数的关键防线）
# --------------------------------------------------------------------------- #
class TestPathNormalization:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("/api/v1/documents/123", "/api/v1/documents/{id}"),
            (
                "/api/v1/chat/sessions/5994a2a6-7ba0-4d4b-afc0-1c7a3887a327",
                "/api/v1/chat/sessions/{id}",
            ),
            ("/api/v1/health/metrics", "/api/v1/health/metrics"),
            ("/api/v1/documents", "/api/v1/documents"),
        ],
    )
    def test_collapses_identifiers_only(self, raw, expected):
        assert normalize_path(raw) == expected

    def test_static_segments_are_preserved(self):
        """版本号、资源名等静态段不能被误折叠"""
        assert normalize_path("/api/v1/chat/query") == "/api/v1/chat/query"


# --------------------------------------------------------------------------- #
# 请求 ID
# --------------------------------------------------------------------------- #
def _app_with_observability() -> FastAPI:
    """最小应用：端点把当前上下文的 request id 原样返回，用于验证传播"""
    app = FastAPI()
    app.add_middleware(LoggingMiddleware)

    @app.get("/ping")
    async def ping():
        return {"rid": get_request_id()}

    return app


class TestRequestId:
    def test_response_carries_a_generated_request_id(self):
        with TestClient(_app_with_observability()) as client:
            resp = client.get("/ping")

        assert len(resp.headers["X-Request-ID"]) == 12

    def test_request_id_propagates_into_the_endpoint(self):
        """
        ContextVar 必须在中间件里 set、在端点里能读到。

        （Starlette 的 BaseHTTPMiddleware 会为下游新建任务，
         这里显式验证上下文确实被继承——这是「日志能按请求串起来」的前提。）
        """
        with TestClient(_app_with_observability()) as client:
            resp = client.get("/ping")

        assert resp.json()["rid"] == resp.headers["X-Request-ID"]

    def test_upstream_request_id_is_reused(self):
        """调用方传了 X-Request-ID 就沿用，便于跨服务串联"""
        with TestClient(_app_with_observability()) as client:
            resp = client.get("/ping", headers={"X-Request-ID": "trace-abc-123"})

        assert resp.headers["X-Request-ID"] == "trace-abc-123"
        assert resp.json()["rid"] == "trace-abc-123"

    def test_each_request_gets_its_own_id(self):
        """请求之间不能串——验证中间件事后会还原上下文"""
        with TestClient(_app_with_observability()) as client:
            first = client.get("/ping").headers["X-Request-ID"]
            second = client.get("/ping").headers["X-Request-ID"]

        assert first != second

    def test_context_is_reset_after_request(self):
        """请求结束后不应残留上下文（否则后台任务会挂上别人的 request id）"""
        with TestClient(_app_with_observability()) as client:
            client.get("/ping")

        assert get_request_id() == "-"


# --------------------------------------------------------------------------- #
# 指标端点
# --------------------------------------------------------------------------- #
@pytest.fixture(autouse=True)
def _reset_metrics():
    """每个用例从干净的指标开始，断言才能精确"""
    get_metrics().reset()
    yield


@pytest.fixture
def client():
    from app.main import app

    with TestClient(app) as c:
        yield c


class TestMetricsEndpoint:
    def test_returns_counters_timers_and_cache_section(self, client):
        resp = client.get("/api/v1/health/metrics")

        assert resp.status_code == 200
        body = resp.json()
        assert "counters" in body
        assert "timers" in body
        assert "embedding_cache" in body, "应一并暴露 Embedding 缓存状态"

    def test_records_http_requests(self, client):
        client.get("/api/v1/health/ping")

        body = client.get("/api/v1/health/metrics").json()

        assert body["counters"]["http_requests_total"] >= 1
        assert body["counters"]["http_requests_total{status=2xx}"] >= 1

    def test_records_request_duration_by_normalized_path(self, client):
        client.get("/api/v1/health/ping")

        body = client.get("/api/v1/health/metrics").json()

        key = "http_request_seconds{path=/api/v1/health/ping}"
        assert key in body["timers"]
        assert body["timers"][key]["count"] >= 1

    def test_identifier_paths_do_not_explode_metric_cardinality(self, client):
        """每个文档 ID 都裂出一个时间序列的话，指标本身就是内存泄漏源"""
        client.get("/api/v1/documents/999")

        body = client.get("/api/v1/health/metrics").json()
        keys = list(body["timers"])

        assert any("{id}" in k for k in keys), "路径中的 ID 应被折叠"
        assert not any("/999" in k for k in keys), "不应出现带具体 ID 的时间序列"

    def test_failed_requests_are_recorded(self, client):
        client.get("/api/v1/health/metrics")   # 先制造一次成功请求
        client.get("/api/v1/nonexistent")      # 404

        body = client.get("/api/v1/health/metrics").json()

        assert body["counters"].get("http_requests_total{status=4xx}", 0) >= 1
