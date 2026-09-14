"""
Mock Embedding 与阈值切换测试
==============================

无 API Key 时链路仍需「可跑通、可演示」：检索要能真正命中相关片段。
这要求占位向量满足两个条件，本文件逐一锁定：

1. **确定性** —— 同一文本跨进程得到同一向量（否则入库的向量下次查询对不上）
2. **可比较** —— 语义相近的文本余弦更高（否则检索恒为空，链路看起来是坏的）

同时验证：Mock 向量的余弦量纲低于真实 Embedding，因此阈值必须分开标定。
"""
from __future__ import annotations

import math

import pytest

from app.ai.embeddings.cached_embedding import CachedNormalizedEmbeddings
from app.ai.embeddings.openai_compatible import (
    OpenAICompatibleEmbedding,
    _tokenize,
)
from app.core.config import settings
from app.services.chat_service import ChatService


class _FakeDelegate(OpenAICompatibleEmbedding):
    """不走 SDK 的轻量替身：只保留 Mock 路径需要的字段"""

    def __init__(self, dimension: int = 1024, use_mock: bool = True):
        self.dimension = dimension
        self.use_mock = use_mock
        self.model = "fake"
        self.api_key = None
        self.base_url = ""
        self._client = None
        self._async_client = None


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@pytest.fixture
def embedder() -> _FakeDelegate:
    return _FakeDelegate()


# --------------------------------------------------------------------------- #
# 分词
# --------------------------------------------------------------------------- #
class TestTokenizer:
    def test_extracts_latin_words_and_cjk(self):
        tokens = _tokenize("RAG 检索增强")

        assert "rag" in tokens                      # 拉丁词，已小写
        assert "检" in tokens and "索" in tokens     # CJK 单字
        assert "检索" in tokens and "索增" in tokens  # CJK 二元组

    def test_latin_is_case_insensitive(self):
        assert _tokenize("RAG") == _tokenize("rag")

    def test_punctuation_only_yields_no_token(self):
        assert _tokenize("！？、。 ") == []


# --------------------------------------------------------------------------- #
# 确定性与数值健全性
# --------------------------------------------------------------------------- #
class TestMockVectorBasics:
    def test_same_text_is_deterministic(self, embedder):
        assert embedder.embed_query("检索增强生成") == embedder.embed_query("检索增强生成")

    def test_vector_is_unit_length(self, embedder):
        vector = embedder.embed_query("一段用来检查归一化的文本")

        assert math.sqrt(sum(v * v for v in vector)) == pytest.approx(1.0)

    def test_empty_text_still_yields_a_usable_vector(self, embedder):
        """空文本不能产生零向量——那会让余弦相似度失去定义"""
        vector = embedder.embed_query("")

        assert any(v != 0.0 for v in vector)
        assert math.sqrt(sum(v * v for v in vector)) == pytest.approx(1.0)

    def test_dimension_matches_configuration(self):
        assert len(_FakeDelegate(dimension=1536).embed_query("x")) == 1536


# --------------------------------------------------------------------------- #
# 可比较性（这是旧实现最致命的缺陷）
# --------------------------------------------------------------------------- #
_DOC = (
    "RAG（Retrieval-Augmented Generation，检索增强生成）是一种把外部知识库检索"
    "与大模型生成结合的技术。系统先从知识库中检索相关文档片段，再把这些片段"
    "作为上下文交给大模型，让模型基于真实资料作答，从而减少幻觉。"
)


class TestMockSemanticOrdering:
    def test_self_similarity_is_maximal(self, embedder):
        assert cosine(embedder.embed_query(_DOC), embedder.embed_query(_DOC)) == pytest.approx(1.0)

    def test_related_query_scores_higher_than_unrelated(self, embedder):
        doc = embedder.embed_query(_DOC)

        related = cosine(doc, embedder.embed_query("请解释检索增强生成的原理"))
        unrelated = cosine(doc, embedder.embed_query("今天北京天气怎么样"))

        assert related > unrelated, "相关提问的相似度必须高于无关提问"
        assert related > 0.1, "相关提问应能达到 Mock 阈值（0.1）"
        assert unrelated < 0.1, "无关提问应低于 Mock 阈值"

    def test_shared_vocabulary_increases_similarity(self, embedder):
        """共享词越多越相似——这正是词法重叠语义的来源"""
        base = "向量数据库通过计算余弦相似度来检索最相近的向量"
        near = "余弦相似度是怎么计算的"
        far = "差旅报销需要提交发票"

        assert cosine(embedder.embed_query(base), embedder.embed_query(near)) > cosine(
            embedder.embed_query(base), embedder.embed_query(far)
        )


# --------------------------------------------------------------------------- #
# Mock 判定与阈值切换
# --------------------------------------------------------------------------- #
class TestMockDetection:
    def test_delegate_reports_mock_without_valid_key(self):
        assert OpenAICompatibleEmbedding(
            api_key=None, base_url="http://x", model="m"
        ).use_mock is True

    def test_delegate_reports_real_with_valid_key(self):
        """只构造、不调用：客户端是惰性创建的，不会产生网络请求"""
        assert OpenAICompatibleEmbedding(
            api_key="sk-a-real-looking-key", base_url="http://x", model="m"
        ).use_mock is False

    def test_decorator_exposes_delegate_mock_state(self):
        # 用一个不连 Redis 的缓存实例，避免测试依赖外部服务
        from app.core.cache import EmbeddingCache

        cache = EmbeddingCache(enabled=False)
        mock_emb = CachedNormalizedEmbeddings(_FakeDelegate(use_mock=True), "ns", cache)
        real_emb = CachedNormalizedEmbeddings(_FakeDelegate(use_mock=False), "ns", cache)

        assert mock_emb.is_mock is True
        assert real_emb.is_mock is False


class TestThresholdSwitching:
    """
    Mock 向量是词法重叠、量纲低；沿用真实阈值（0.5）会把结果全过滤掉，
    使无 Key 的演示看起来是坏的。因此必须按模式切换。
    """

    @staticmethod
    def _service(is_mock: bool) -> ChatService:
        return ChatService(
            chat_repo=None,
            vector_store=object(),   # 本用例只检查阈值，不触发检索
            llm=None,
            is_mock_embedding=is_mock,
        )

    def test_mock_mode_uses_mock_threshold(self):
        assert self._service(True).similarity_threshold == settings.MIN_SIMILARITY_THRESHOLD_MOCK

    def test_real_mode_uses_real_threshold(self):
        assert self._service(False).similarity_threshold == settings.MIN_SIMILARITY_THRESHOLD

    def test_mock_threshold_is_lower_than_real(self):
        assert settings.MIN_SIMILARITY_THRESHOLD_MOCK < settings.MIN_SIMILARITY_THRESHOLD

    async def test_mock_threshold_lets_related_chunk_through(self):
        """端到端语义：Mock 模式下相关片段不被阈值误杀"""
        from app.schemas.document import DocumentChunk

        service = self._service(True)
        chunk = DocumentChunk(
            id="c1", content="检索增强生成", document_id=1,
            document_name="d.txt", score=0.25,   # 词法重叠向量的典型相关分数
        )

        assert service._select_contexts([chunk], None) == [chunk]
