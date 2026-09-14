"""
API 测试

集成测试，需要真实依赖就位才能运行：
  - 可访问的数据库（SQLite 默认零依赖）
  - 认证模块（PyJWT + bcrypt，已随新版 requirements 安装）

测试覆盖健康检查、文档列表、会话管理、认证注册登录。
"""
from __future__ import annotations

import json
import uuid

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    """同步测试客户端

    必须用 `with` 触发 lifespan：FastAPI 的启动期逻辑（建表 + 「补列」迁移）
    只在 lifespan 里执行，直接 `return TestClient(app)` 不会跑，在全新库或
    旧结构的库上会以 `no such column` 报错。
    """
    with TestClient(app) as c:
        yield c


@pytest.fixture
def seeded_client(tmp_path, monkeypatch):
    """
    带**独立向量库**的测试客户端（用于会真的做检索的用例）

    为什么不能直接用 `client`
    ------------------------
    `/chat/stream` 会真做一次向量检索。若沿用默认配置，这个测试就隐式依赖两样
    本地状态：开发机上的 `backend/vector_db`（未入库）与 `.env` 里的 provider。
    后果是「只在作者机器上能过」：

      - 换到 CI（没有 `vector_db`）→ 集合是空的 → 检索不到 → sources 断言失败；
      - 没有 `.env` 时 `LLM_PROVIDER` 回落到默认值，Mock 向量维度随之变化
        （qwen 1536 / 默认 1024），与已有集合的维度不匹配，报
        `InvalidArgumentError: Collection expecting embedding with dimension of 1536, got 1024`。

    所以这里：换临时持久化目录 + 唯一集合名 + 预置一条与问题相关的片段，
    并把阈值降到 0 保证该片段一定进入上下文。
    本用例验证的是 **SSE 帧契约**（是否产出 delta / sources 事件），不是阈值行为
    —— 阈值行为由 test_mock_embedding.py 单独覆盖。
    """
    from langchain_core.documents import Document

    from app.ai.vectorstore import chroma_store
    from app.core.config import settings

    monkeypatch.setattr(
        settings, "CHROMA_PERSIST_DIR", str(tmp_path / "chroma"), raising=False
    )
    monkeypatch.setattr(
        settings,
        "CHROMA_COLLECTION_NAME",
        f"test_sse_{uuid.uuid4().hex[:8]}",
        raising=False,
    )
    # 阈值置 0：确保预置片段不被过滤，让断言只关注「帧是否产出」
    monkeypatch.setattr(settings, "MIN_SIMILARITY_THRESHOLD", 0.0, raising=False)
    monkeypatch.setattr(settings, "MIN_SIMILARITY_THRESHOLD_MOCK", 0.0, raising=False)

    chroma_store.reset_vector_store()
    try:
        store = chroma_store.get_vector_store()
        store.add_documents(
            [
                Document(
                    page_content=(
                        "RAG（检索增强生成）：先从知识库检索相关片段，"
                        "再让模型仅基于这些片段作答，因此答案可溯源。"
                    ),
                    metadata={
                        "chunk_id": "test-sse-1",
                        "document_id": 1,
                        "document_name": "test.txt",
                        "page": 1,
                    },
                )
            ]
        )
        with TestClient(app) as c:
            yield c
    finally:
        # 复位单例，避免影响后续用例
        chroma_store.reset_vector_store()


class TestHealthAPI:
    """健康检查 API 测试"""

    def test_health_check(self, client):
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        assert response.json()["code"] == 200

    def test_ping(self, client):
        response = client.get("/api/v1/health/ping")
        assert response.status_code == 200
        assert response.json()["pong"] is True


class TestDocumentAPI:
    """文档 API 测试"""

    def test_get_documents(self, client):
        response = client.get("/api/v1/documents")
        assert response.status_code == 200


class TestChatAPI:
    """对话 API 测试"""

    def test_create_session(self, client):
        response = client.post(
            "/api/v1/chat/sessions", json={"title": "测试会话"}
        )
        assert response.status_code == 200

    def test_get_sessions(self, client):
        response = client.get("/api/v1/chat/sessions")
        assert response.status_code == 200


class TestAuthAPI:
    """认证 API 测试"""

    def test_register_and_login(self, client):
        suffix = uuid.uuid4().hex[:8]
        username = f"user_{suffix}"

        resp = client.post(
            "/api/v1/auth/register",
            json={
                "username": username,
                "email": f"{username}@example.com",
                "password": "secret123",
            },
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["data"]["username"] == username

        resp = client.post(
            "/api/v1/auth/login",
            json={"username": username, "password": "secret123"},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()["data"]
        assert data["access_token"]
        assert data["user"]["username"] == username

    def test_login_invalid(self, client):
        resp = client.post(
            "/api/v1/auth/login",
            json={"username": "nonexistent_user", "password": "wrong"},
        )
        assert resp.status_code == 401


class TestAgentAPI:
    """Agent API 测试（Mock 模式下走文本协议回退）"""

    def test_agent_query_returns_reasoning_metadata(self, client):
        resp = client.post("/api/v1/agent/query", json={"question": "测试问题"})

        assert resp.status_code == 200, resp.text
        data = resp.json()["data"]
        # 推理过程与成本指标都应出现在响应里（可观测性）
        for field in ("answer", "session_id", "intent", "total_steps", "steps",
                      "tool_calls", "prompt_chars"):
            assert field in data, f"响应缺少字段 {field}"


class TestSseStreams:
    """
    SSE 契约测试

    Mock 回复本身**含换行**，是换行丢失（B-1）最坏情况的天然用例：
    若正文未做 JSON 编码，裸换行会把一帧拆成多行，`data:` 前缀断裂。
    """

    @staticmethod
    def _parse_sse(text: str):
        """把 SSE 响应体解析为事件列表，同时校验帧结构完整"""
        lines = [ln for ln in text.splitlines() if ln.strip()]
        # 关键断言：SSE 里每一行都必须以 `data: ` 开头——
        # 正文换行若未转义，就会出现没有前缀的裸行，导致帧结构被破坏
        assert all(ln.startswith("data: ") for ln in lines), "SSE 帧结构被破坏"
        assert lines[-1] == "data: [DONE]"

        events = [json.loads(ln[len("data: "):]) for ln in lines[:-1]]
        return events

    def test_chat_stream_emits_delta_and_sources(self, seeded_client):
        resp = seeded_client.post("/api/v1/chat/stream", json={"question": "什么是 RAG"})

        assert resp.status_code == 200
        events = self._parse_sse(resp.text)
        types = {e["type"] for e in events}

        assert "delta" in types, "RAG 流式必须产出正文增量"
        assert "sources" in types, "RAG 流式必须产出引用来源"

        sources_event = next(e for e in events if e["type"] == "sources")
        assert sources_event["data"]["session_id"], "sources 事件需带会话 ID"

    def test_agent_stream_starts_with_session_event(self, client):
        resp = client.post("/api/v1/agent/stream", json={"question": "你好"})

        assert resp.status_code == 200
        events = self._parse_sse(resp.text)

        # 首帧必须是会话 ID，否则客户端无法续接多轮对话
        assert events[0]["type"] == "session"
        assert events[0]["data"]["session_id"]

        types = {e["type"] for e in events}
        assert "answer" in types
        assert "done" in types

    def test_sse_round_trip_preserves_newlines(self):
        """
        正文含换行时，编码 → 前端解码必须原样还原

        用真实的 `_sse_json`（端点实际使用的编码函数）+ 模拟前端的按行解析，
        确定性验证 B-1：把「LLM 输出含换行的段落」这一常态走一遍。
        """
        from app.api.v1.chat import _sse_json

        original = "第一行\n第二行\n\n第四行"
        frame = _sse_json({"type": "delta", "data": original})

        lines = [ln for ln in frame.splitlines() if ln.strip()]
        assert len(lines) == 1, "一帧必须只有一行，否则换行破坏了帧边界"
        assert lines[0].startswith("data: ")

        decoded = json.loads(lines[0][len("data: "):])
        assert decoded["type"] == "delta"
        assert decoded["data"] == original, "换行必须在往返后原样保留"

    def test_agent_stream_emits_native_tool_events(self, client, monkeypatch):
        """
        注入一个「支持工具协议」的 LLM，端到端验证原生 Function Calling 的流式链路

        Mock 模式默认 `supports_tool_calling=False`，会走文本协议回退；
        这里显式覆写能力声明与 achat，以验证 AgentService / 路由对
        thought / action / observation 事件的处理。
        """
        from app.ai.agents.intent_classifier import IntentClassifier, IntentResult, IntentType
        from app.ai.llm.base import ChatTurn, ToolCall
        from app.ai.llm.openai_compatible import OpenAICompatibleLLM

        scripted = [
            ChatTurn(
                content="我先检索知识库",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="search_knowledge_base",
                        arguments={"query": "RAG"},
                    )
                ],
            ),
            ChatTurn(content="RAG 是检索增强生成。"),
        ]

        async def fake_achat(self, messages, tools=None):
            return scripted.pop(0) if scripted else ChatTurn(content="(脚本耗尽)")

        async def fake_classify(self, question, history=None):
            return IntentResult(
                intent=IntentType.KNOWLEDGE_QUERY, confidence=0.9, reason="test"
            )

        monkeypatch.setattr(
            OpenAICompatibleLLM, "supports_tool_calling", property(lambda self: True)
        )
        monkeypatch.setattr(OpenAICompatibleLLM, "achat", fake_achat)
        monkeypatch.setattr(IntentClassifier, "classify", fake_classify)

        resp = client.post("/api/v1/agent/stream", json={"question": "什么是 RAG"})

        assert resp.status_code == 200
        events = self._parse_sse(resp.text)
        types = [e["type"] for e in events]

        assert types[0] == "session"
        assert "thought" in types, "工具调用轮的同轮文本应作为思考推送"
        assert "action" in types
        assert "observation" in types

        action = next(e for e in events if e["type"] == "action")
        assert action["data"]["name"] == "search_knowledge_base"

        answer = next(e for e in events if e["type"] == "answer")
        assert answer["data"] == "RAG 是检索增强生成。"
