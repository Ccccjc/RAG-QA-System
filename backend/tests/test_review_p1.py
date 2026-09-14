"""
优先级一（P0）修复的回归测试
==============================

本文件锁定系统性代码审查中「第一优先」修复的行为，防止回归：

1. B-1  SSE 帧必须 JSON 编码，正文里的换行不能破坏帧边界
2. B-2  MMR 检索必须返回 (Document, 距离)，而不是把 Document 当二元组解包
3. B-3  Agent 检索工具必须遵守请求里的 document_ids 限定
4. B-4  情节记忆压缩必须可达，且压缩后的摘要必须留在注入窗口内
5. B-5  calculator 必须是 AST 白名单求值，不可沙箱逃逸
6. B-8  启用鉴权却用默认 SECRET_KEY 时，生产模式必须拒绝启动

全部用替身对象，不依赖 Redis / Chroma / 真实数据库。
"""
from __future__ import annotations

import math

import pytest
from langchain_core.documents import Document

from app.ai.agents.memory_manager import MemoryManager
from app.ai.retrievers.vector_retriever import VectorRetriever
from app.ai.tools.builtin_tools import build_builtin_tools, safe_calculate
from app.api.v1.chat import _sse_json
from app.core.config import Settings
from app.schemas.document import DocumentChunk


# --------------------------------------------------------------------------- #
# B-1 SSE 帧编码
# --------------------------------------------------------------------------- #
class TestSseFraming:
    def test_newlines_in_delta_do_not_break_frame(self):
        """正文含换行时，帧里只能有帧尾那两个换行（裸换行会被 SSE 当帧边界）"""
        frame = _sse_json({"type": "delta", "data": "第一行\n第二行"})

        assert frame.endswith("\n\n")
        assert frame.count("\n") == 2, "换行必须被 JSON 转义，不能出现在帧结构中"
        assert "第一行\\n第二行" in frame

    def test_frame_is_single_data_line(self):
        frame = _sse_json({"type": "delta", "data": "a\n\nb"})
        assert frame.startswith("data: ")
        assert frame[:-2].count("\n") == 0


# --------------------------------------------------------------------------- #
# B-2 MMR 检索
# --------------------------------------------------------------------------- #
def _doc(text: str, doc_id: int = 1) -> Document:
    return Document(
        page_content=text,
        metadata={"chunk_id": text, "document_id": doc_id, "source_file": "d.txt"},
    )


class _FakeVectorStore:
    """最小替身：只实现 MMR 分支真正用到的两个方法

    签名需与真实 Chroma 对齐，包含 P2 新增的 `filter`（归属过滤）参数，
    否则会掩盖「检索未把归属条件下推」这类回归。
    """

    def __init__(self, pool, selected):
        self._pool = pool          # list[(Document, distance)]
        self._selected = selected  # list[Document]
        self.mmr_raises = False

    def similarity_search_with_score(self, query, k=None, filter=None):
        return list(self._pool)[:k] if k else list(self._pool)

    def max_marginal_relevance_search(
        self, query, k=None, fetch_k=None, lambda_mult=None, filter=None
    ):
        if self.mmr_raises:
            raise RuntimeError("mmr boom")
        return list(self._selected)


class TestMMRRetrieval:
    def test_returns_document_distance_pairs(self):
        """MMR 结果必须回填候选池里的距离，返回 (Document, 距离) 二元组"""
        doc_a, doc_b = _doc("A"), _doc("B")
        store = _FakeVectorStore(pool=[(doc_a, 0.4), (doc_b, 1.6)], selected=[doc_b, doc_a])
        retriever = VectorRetriever(store)

        scored = retriever._retrieve_mmr("q", k=2)

        assert scored == [(doc_b, 1.6), (doc_a, 0.4)]

    def test_mmr_distances_convert_to_cosine(self):
        doc_a, doc_b = _doc("A"), _doc("B")
        store = _FakeVectorStore(pool=[(doc_a, 0.4), (doc_b, 1.6)], selected=[doc_a, doc_b])
        retriever = VectorRetriever(store)

        scored = retriever._retrieve_mmr("q", k=2)

        # cos = 1 - d/2：d=0.4 -> 0.8，d=1.6 -> 0.2
        assert retriever._distance_to_similarity(scored[0][1]) == pytest.approx(0.8)
        assert retriever._distance_to_similarity(scored[1][1]) == pytest.approx(0.2)

    def test_falls_back_to_similarity_when_mmr_fails(self):
        doc_a = _doc("A")
        store = _FakeVectorStore(pool=[(doc_a, 0.4)], selected=[])
        store.mmr_raises = True
        retriever = VectorRetriever(store)

        scored = retriever._retrieve_mmr("q", k=2)

        assert scored == [(doc_a, 0.4)]

    def test_selected_doc_absent_from_pool_is_skipped(self):
        doc_a, doc_orphan = _doc("A"), _doc("孤儿")
        store = _FakeVectorStore(pool=[(doc_a, 0.4)], selected=[doc_orphan, doc_a])
        retriever = VectorRetriever(store)

        scored = retriever._retrieve_mmr("q", k=2)

        assert scored == [(doc_a, 0.4)]


# --------------------------------------------------------------------------- #
# B-3 工具遵守 document_ids 限定
# --------------------------------------------------------------------------- #
class _FakeRetriever:
    """签名需与 VectorRetriever.retrieve 对齐（含 P2 新增的 user_id）"""

    def __init__(self, chunks):
        self._chunks = chunks

    def retrieve(self, query, top_k=None, user_id=None):
        return list(self._chunks)


def _chunk(doc_id: int, score: float = 0.9) -> DocumentChunk:
    return DocumentChunk(
        id=f"c{doc_id}",
        content=f"内容{doc_id}",
        document_id=doc_id,
        document_name=f"d{doc_id}.txt",
        score=score,
    )


class TestToolDocumentScope:
    """search_knowledge_base 是异步工具（检索走线程池），故用 acall"""

    async def test_restricts_to_requested_documents(self):
        retriever = _FakeRetriever([_chunk(1), _chunk(2), _chunk(3)])
        registry = build_builtin_tools(retriever=retriever, document_ids=[1, 3])

        result = await registry.acall("search_knowledge_base", "问题")

        assert "d1.txt" in result.output and "d3.txt" in result.output
        assert "d2.txt" not in result.output

    async def test_none_means_whole_knowledge_base(self):
        retriever = _FakeRetriever([_chunk(1), _chunk(2)])
        registry = build_builtin_tools(retriever=retriever, document_ids=None)

        result = await registry.acall("search_knowledge_base", "问题")

        assert "d1.txt" in result.output and "d2.txt" in result.output

    async def test_out_of_scope_documents_yield_no_result_message(self):
        retriever = _FakeRetriever([_chunk(1)])
        registry = build_builtin_tools(retriever=retriever, document_ids=[99])

        result = await registry.acall("search_knowledge_base", "问题")

        assert "未找到相关内容" in result.output


# --------------------------------------------------------------------------- #
# B-4 情节记忆压缩
# --------------------------------------------------------------------------- #
class _FakeLLM:
    """只实现记忆压缩用到的 ainvoke"""

    def __init__(self):
        self.calls = 0

    async def ainvoke(self, prompt: str) -> str:
        self.calls += 1
        return "早期对话摘要内容"


class TestMemoryCompression:
    async def test_compression_triggers_above_threshold(self):
        llm = _FakeLLM()
        memory = MemoryManager(llm=llm, max_history=10, compress_threshold=20)
        memory.load_from_db(
            [{"role": "user", "content": f"消息{i}"} for i in range(25)]
        )

        await memory.get_history()

        assert llm.calls == 1, "超过阈值必须触发一次摘要压缩"

    async def test_summary_stays_inside_injection_window(self):
        """回归核心：压缩后的摘要必须留在注入窗口内，否则等于算完就丢"""
        llm = _FakeLLM()
        memory = MemoryManager(llm=llm, max_history=10, compress_threshold=20)
        memory.load_from_db(
            [{"role": "user", "content": f"消息{i}"} for i in range(25)]
        )

        history = await memory.get_history()

        assert len(history) <= 10
        assert any(
            m["role"] == "system" and "早期对话摘要" in m["content"] for m in history
        ), "摘要必须出现在注入给 LLM 的历史里"

    async def test_no_compression_below_threshold(self):
        llm = _FakeLLM()
        memory = MemoryManager(llm=llm, max_history=10, compress_threshold=20)
        memory.load_from_db([{"role": "user", "content": "x"} for _ in range(5)])

        await memory.get_history()

        assert llm.calls == 0


# --------------------------------------------------------------------------- #
# B-5 calculator 安全求值
# --------------------------------------------------------------------------- #
class TestCalculatorSafety:
    def test_basic_arithmetic(self):
        assert safe_calculate("2+3*4") == 14

    def test_math_function_call(self):
        assert safe_calculate("math.sqrt(16)") == pytest.approx(4.0)

    def test_math_constant(self):
        assert safe_calculate("math.pi") == pytest.approx(math.pi)

    def test_unary_and_precedence(self):
        assert safe_calculate("-(2+3)*2") == -10

    @pytest.mark.parametrize(
        "expression",
        [
            "().__class__.__base__.__subclasses__()",   # 经典沙箱逃逸链
            "__import__('os').system('echo hi')",
            "open('/etc/passwd').read()",
            "(lambda: 1)()",
            "x + 1",                                     # 未定义名字
            "'abc'",                                     # 字符串常量
            "[1, 2, 3][0]",                              # 下标访问
            "a.b",                                       # 非 math 属性访问
        ],
    )
    def test_dangerous_or_unsupported_expressions_rejected(self, expression):
        with pytest.raises(ValueError):
            safe_calculate(expression)

    def test_huge_exponent_rejected(self):
        with pytest.raises(ValueError):
            safe_calculate("9**9**9")

    def test_oversized_expression_rejected(self):
        with pytest.raises(ValueError):
            safe_calculate("1+" * 200 + "1")

    def test_tool_degrades_to_error_text_instead_of_raising(self):
        registry = build_builtin_tools(retriever=_FakeRetriever([]))

        # 危险表达式与除零都只返回错误文本，绝不抛异常
        assert "计算失败" in registry.call("calculator", "__import__('os')").output
        assert "计算失败" in registry.call("calculator", "1/0").output


# --------------------------------------------------------------------------- #
# B-8 启动期安全自检
# --------------------------------------------------------------------------- #
class TestSecuritySelfCheck:
    @staticmethod
    def _settings(**overrides) -> Settings:
        base = {
            "AUTH_ENABLED": False,
            "DEBUG": False,
            "SECRET_KEY": "change-this-secret-key-in-production",
        }
        base.update(overrides)
        return Settings(**base)

    def test_auth_disabled_never_raises(self):
        self._settings(AUTH_ENABLED=False, DEBUG=False).assert_secure()

    def test_production_with_default_key_refuses_to_start(self):
        with pytest.raises(RuntimeError):
            self._settings(AUTH_ENABLED=True, DEBUG=False).assert_secure()

    def test_production_with_short_key_refuses_to_start(self):
        with pytest.raises(RuntimeError):
            self._settings(AUTH_ENABLED=True, DEBUG=False, SECRET_KEY="short").assert_secure()

    def test_production_with_strong_key_passes(self):
        self._settings(
            AUTH_ENABLED=True, DEBUG=False, SECRET_KEY="x" * 48
        ).assert_secure()

    def test_development_only_warns(self):
        # DEBUG=True 时只告警不阻断，保留本地调试便利
        self._settings(AUTH_ENABLED=True, DEBUG=True).assert_secure()
