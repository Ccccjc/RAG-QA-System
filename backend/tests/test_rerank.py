"""
重排层（Rerank）测试
=====================

覆盖 C-9：

- 默认空重排器不改变任何行为（零成本、可安全上线）
- LLM 重排按模型给出的顺序重排，且**只改顺序、不改分数**
- 模型输出不可信（缺编号 / 越界 / 重复 / 非 JSON）时保持「不劣于原顺序」
- ChatService 管线：开启重排时扩大候选池，最终仍截断到 top_k
"""
from __future__ import annotations

import pytest
from langchain_core.documents import Document

from app.ai.rerank import LLMReranker, NoOpReranker, build_reranker
from app.ai.retrievers.vector_retriever import VectorRetriever
from app.core.config import settings
from app.schemas.document import DocumentChunk
from app.services.chat_service import ChatService


# --------------------------------------------------------------------------- #
# 测试替身
# --------------------------------------------------------------------------- #
class FakeLLM:
    """记录 Prompt，返回脚本化输出"""

    def __init__(self, response: str = '{"ranking": [1]}', raises: bool = False):
        self._response = response
        self._raises = raises
        self.prompts: list[str] = []

    async def ainvoke(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self._raises:
            raise RuntimeError("llm down")
        return self._response


class RecordingStore:
    """记录每次检索请求的 k，并按 k 返回片段（距离 0.4 → 余弦 0.8，高于阈值）"""

    def __init__(self, total: int = 30):
        self.total = total
        self.requested_k: list = []

    def similarity_search_with_score(self, query, k=None, filter=None):
        self.requested_k.append(k)
        n = min(k or 0, self.total)
        return [
            (
                Document(
                    page_content=f"内容{i}",
                    metadata={"chunk_id": f"c{i}", "document_id": 1, "source_file": "d.txt"},
                ),
                0.4,
            )
            for i in range(n)
        ]

    def max_marginal_relevance_search(self, query, k=None, fetch_k=None, lambda_mult=None, filter=None):
        return []


def make_chunks(n: int) -> list[DocumentChunk]:
    return [
        DocumentChunk(
            id=f"c{i}",
            content=f"内容{i}",
            document_id=1,
            document_name="d.txt",
            score=0.8,
        )
        for i in range(n)
    ]


# --------------------------------------------------------------------------- #
# 空重排器与工厂
# --------------------------------------------------------------------------- #
class TestNoOpReranker:
    async def test_is_inactive_and_preserves_order(self):
        reranker = NoOpReranker()
        chunks = make_chunks(3)

        assert reranker.is_active is False
        assert await reranker.rerank("q", chunks) is chunks

    def test_factory_defaults_to_noop(self, monkeypatch):
        monkeypatch.setattr(settings, "RERANK_STRATEGY", "none")

        assert isinstance(build_reranker(), NoOpReranker)

    def test_factory_builds_llm_reranker(self, monkeypatch):
        monkeypatch.setattr(settings, "RERANK_STRATEGY", "llm")

        reranker = build_reranker(FakeLLM())

        assert isinstance(reranker, LLMReranker)
        assert reranker.is_active is True

    def test_factory_requires_llm_for_llm_strategy(self, monkeypatch):
        monkeypatch.setattr(settings, "RERANK_STRATEGY", "llm")

        with pytest.raises(ValueError):
            build_reranker(None)


# --------------------------------------------------------------------------- #
# LLM 重排
# --------------------------------------------------------------------------- #
class TestLLMReranker:
    async def test_reorders_according_to_model_ranking(self):
        reranker = LLMReranker(FakeLLM('{"ranking": [3, 1, 2]}'))

        result = await reranker.rerank("q", make_chunks(3))

        assert [c.id for c in result] == ["c2", "c0", "c1"]

    async def test_scores_are_untouched(self):
        """只改顺序、不改分数：阈值语义不能因开启重排而漂移"""
        chunks = make_chunks(3)
        reranker = LLMReranker(FakeLLM('{"ranking": [3, 2, 1]}'))

        result = await reranker.rerank("q", chunks)

        assert all(c.score == 0.8 for c in result)

    async def test_single_chunk_skips_model_call(self):
        llm = FakeLLM()
        result = await LLMReranker(llm).rerank("q", make_chunks(1))

        assert len(result) == 1
        assert llm.prompts == [], "单条结果不应白花一次模型调用"

    async def test_llm_failure_keeps_original_order(self):
        chunks = make_chunks(4)
        result = await LLMReranker(FakeLLM(raises=True)).rerank("q", chunks)

        assert [c.id for c in result] == [c.id for c in chunks]

    async def test_unparseable_output_keeps_original_order(self):
        chunks = make_chunks(4)
        result = await LLMReranker(FakeLLM("模型今天不想输出 JSON")).rerank("q", chunks)

        assert [c.id for c in result] == [c.id for c in chunks]

    @pytest.mark.parametrize(
        "raw,n,expected",
        [
            ('{"ranking": [3, 1, 2]}', 3, [2, 0, 1]),          # 正常
            ('{"ranking": [2]}', 3, [1, 0, 2]),                 # 漏编号 → 补末尾
            ('{"ranking": [9, 1]}', 3, [0, 1, 2]),              # 越界 → 跳过
            ('{"ranking": [1, 1, 2]}', 3, [0, 1, 2]),           # 重复 → 去重
            ("[2, 1, 3]", 3, [1, 0, 2]),                        # 直接给数组
            ("先解释一句\n```json\n{\"ranking\": [2, 3, 1]}\n```", 3, [1, 2, 0]),  # 带包裹
        ],
    )
    def test_parse_ranking_always_returns_a_permutation(self, raw, n, expected):
        assert LLMReranker._parse_ranking(raw, n) == expected

    def test_parse_ranking_rejects_output_without_json(self):
        with pytest.raises(ValueError):
            LLMReranker._parse_ranking("没有 JSON", 3)

    async def test_chunks_beyond_candidate_pool_keep_original_order(self):
        """超出候选池的片段（未进 Prompt）按原序接在重排结果之后"""
        reranker = LLMReranker(FakeLLM('{"ranking": [2, 1]}'), candidates=2)

        result = await reranker.rerank("q", make_chunks(4))

        assert [c.id for c in result] == ["c1", "c0", "c2", "c3"]

    async def test_prompt_includes_query_and_numbered_candidates(self):
        llm = FakeLLM('{"ranking": [1, 2]}')
        await LLMReranker(llm).rerank("什么是 RAG", make_chunks(2))

        prompt = llm.prompts[0]
        assert "什么是 RAG" in prompt
        assert "[1]" in prompt and "[2]" in prompt
        assert "内容0" in prompt


# --------------------------------------------------------------------------- #
# 与检索管线的集成
# --------------------------------------------------------------------------- #
class TestChatServicePipeline:
    @staticmethod
    def _service(store, reranker) -> ChatService:
        return ChatService(
            chat_repo=None,          # _retrieve_contexts 不碰仓储
            vector_store=store,
            llm=None,                # 同上
            reranker=reranker,
        )

    async def test_noop_reranker_keeps_original_fetch_size(self):
        store = RecordingStore()
        service = self._service(store, NoOpReranker())

        contexts = await service._retrieve_contexts("q", top_k=5, document_ids=None, user_id=None)

        assert store.requested_k[-1] == 5, "未开启重排时不应扩大候选池"
        assert len(contexts) == 5

    async def test_active_reranker_expands_pool_then_truncates(self):
        store = RecordingStore()
        service = self._service(store, LLMReranker(FakeLLM('{"ranking": [20]}')))

        contexts = await service._retrieve_contexts("q", top_k=5, document_ids=None, user_id=None)

        assert store.requested_k[-1] == settings.RERANK_CANDIDATES, "重排需要更大的候选池"
        assert len(contexts) == 5, "最终仍应截断到 top_k"

    async def test_rerank_can_promote_a_low_vector_ranked_chunk(self):
        store = RecordingStore()
        # 让模型把第 10 条排到第一
        service = self._service(store, LLMReranker(FakeLLM('{"ranking": [10]}')))

        contexts = await service._retrieve_contexts("q", top_k=3, document_ids=None, user_id=None)

        assert contexts[0].id == "c9", "重排应能把向量排名靠后的片段提到前面"

    async def test_threshold_still_prunes_before_rerank(self, monkeypatch):
        """阈值依然作用在向量分上：全被过滤时不调用重排"""
        monkeypatch.setattr(settings, "MIN_SIMILARITY_THRESHOLD", 0.95)
        llm = FakeLLM('{"ranking": [1]}')
        service = self._service(RecordingStore(), LLMReranker(llm))

        contexts = await service._retrieve_contexts("q", top_k=5, document_ids=None, user_id=None)

        assert contexts == []
        assert llm.prompts == [], "没有候选片段时不应调用重排模型"
