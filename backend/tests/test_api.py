"""
API 测试
"""
import pytest
from fastapi.testclient import TestClient
from httpx import AsyncClient
import asyncio

from app.main import app


@pytest.fixture
def client():
    """同步测试客户端"""
    return TestClient(app)


@pytest.fixture
async def async_client():
    """异步测试客户端"""
    async with AsyncClient(app=app, base_url="http://test") as client:
        yield client


class TestHealthAPI:
    """健康检查 API 测试"""

    def test_health_check(self, client):
        """测试健康检查"""
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        assert response.json()["code"] == 200

    def test_ping(self, client):
        """测试 ping"""
        response = client.get("/api/v1/health/ping")
        assert response.status_code == 200
        assert response.json()["pong"] is True


class TestDocumentAPI:
    """文档 API 测试"""

    def test_get_documents(self, client):
        """测试获取文档列表"""
        response = client.get("/api/v1/documents")
        assert response.status_code == 200


class TestChatAPI:
    """对话 API 测试"""

    def test_create_session(self, client):
        """测试创建会话"""
        response = client.post(
            "/api/v1/chat/sessions",
            json={"title": "测试会话"}
        )
        assert response.status_code == 200

    def test_get_sessions(self, client):
        """测试获取会话列表"""
        response = client.get("/api/v1/chat/sessions")
        assert response.status_code == 200
