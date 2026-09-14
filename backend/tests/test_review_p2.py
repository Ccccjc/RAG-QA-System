"""
优先级二修复的回归测试
========================

锁定系统性代码审查中「第二优先」修复的行为：

- B-6  会话的消息关系不得再 eager load（lazy="raise" + passive_deletes）
- B-7  会话与文档按 user_id 隔离（含越权读写拦截）
- B-7  老库自动补 user_id 列（create_all 不补列，需显式迁移）
- C-1/C-2  上下文预算：历史按字符裁剪、推理过程保留尾部
- B-7  从鉴权主体解析用户主键（匿名 → None = 不隔离）

依赖：sqlalchemy / aiosqlite / PyJWT / bcrypt（均在后端 requirements 中）。
"""
from __future__ import annotations

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.ai.context import format_history, truncate_keep_tail
from app.ai.retrievers.vector_retriever import VectorRetriever
from app.core.security import get_current_user_id
from app.db.session import _sync_additive_columns
from app.models.base import Base
from app.models.chat import ChatSession
from app.repositories.chat_repo import ChatRepository
from app.repositories.document_repo import DocumentRepository


# --------------------------------------------------------------------------- #
# C-1 / C-2 上下文预算
# --------------------------------------------------------------------------- #
class TestContextBudget:
    def test_keeps_all_when_within_budget(self):
        history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
        assert format_history(history, 10_000).count("\n") == 1

    def test_drops_oldest_when_over_budget(self):
        history = [
            {"role": "user", "content": "OLD" * 50},
            {"role": "assistant", "content": "mid" * 50},
            {"role": "user", "content": "NEW" * 50},
        ]
        text_out = format_history(history, 200)

        assert "NEW" in text_out
        assert "OLD" not in text_out, "超预算时必须从最旧的消息开始丢弃"

    def test_empty_history_returns_empty_string(self):
        assert format_history([], 1000) == ""

    def test_truncate_keeps_tail_not_head(self):
        text_out = truncate_keep_tail("HEAD" + "x" * 500 + "TAIL", 20)

        assert text_out.endswith("TAIL"), "推理过程应保留最近的步骤"
        assert "HEAD" not in text_out

    def test_truncate_is_noop_when_short(self):
        assert truncate_keep_tail("short", 1000) == "short"


# --------------------------------------------------------------------------- #
# B-6 关系加载策略
# --------------------------------------------------------------------------- #
class TestRelationshipStrategy:
    def test_session_messages_not_eager_loaded(self):
        rel = inspect(ChatSession).relationships["messages"]

        assert str(rel.lazy) == "raise", "会话列表不应隐式加载全部消息"
        assert rel.passive_deletes is True, "硬删除应交给数据库 ON DELETE CASCADE"


# --------------------------------------------------------------------------- #
# B-7 老库补列迁移
# --------------------------------------------------------------------------- #
class TestAdditiveMigration:
    def test_adds_missing_user_id_column(self, tmp_path):
        engine = create_engine(f"sqlite:///{(tmp_path / 'legacy.db').as_posix()}")
        with engine.begin() as conn:
            conn.execute(text("CREATE TABLE chat_sessions (id INTEGER PRIMARY KEY, session_id TEXT)"))
            conn.execute(text("CREATE TABLE documents (id INTEGER PRIMARY KEY, filename TEXT)"))

        with engine.begin() as conn:
            _sync_additive_columns(conn)

        for table in ("chat_sessions", "documents"):
            cols = {c["name"] for c in inspect(engine).get_columns(table)}
            assert "user_id" in cols, f"{table} 应被补上 user_id 列"

    def test_is_idempotent(self, tmp_path):
        engine = create_engine(f"sqlite:///{(tmp_path / 'twice.db').as_posix()}")
        with engine.begin() as conn:
            conn.execute(text("CREATE TABLE chat_sessions (id INTEGER PRIMARY KEY)"))
        # 连续执行两次不应因「列已存在」而报错
        with engine.begin() as conn:
            _sync_additive_columns(conn)
        with engine.begin() as conn:
            _sync_additive_columns(conn)


# --------------------------------------------------------------------------- #
# B-7 数据隔离
# --------------------------------------------------------------------------- #
@pytest.fixture
async def session(tmp_path):
    """独立文件 SQLite（避免 :memory: 多连接各自成库）"""
    db_file = (tmp_path / "isolation.db").as_posix()
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as sess:
        yield sess
    await engine.dispose()


def _doc(user_id: int | None, name: str):
    from app.models.document import Document

    return Document(
        filename=name,
        file_path=f"/uploads/{name}",
        file_type="txt",
        user_id=user_id,
    )


class TestDocumentIsolation:
    async def test_list_is_scoped_by_user(self, session):
        repo = DocumentRepository(session)
        await repo.save(_doc(1, "a.txt"))
        await repo.save(_doc(2, "b.txt"))

        assert [d.filename for d in await repo.get_all(user_id=1)] == ["a.txt"]
        assert await repo.count(user_id=1) == 1

    async def test_get_by_id_rejects_other_users(self, session):
        repo = DocumentRepository(session)
        mine = await repo.save(_doc(1, "mine.txt"))
        theirs = await repo.save(_doc(2, "theirs.txt"))

        assert (await repo.get_by_id(mine.id, user_id=1)).filename == "mine.txt"
        assert await repo.get_by_id(theirs.id, user_id=1) is None

    async def test_delete_rejects_other_users(self, session):
        repo = DocumentRepository(session)
        target = await repo.save(_doc(1, "mine.txt"))

        assert await repo.delete(target.id, user_id=999) is False, "不应能删除他人文档"
        assert await repo.delete(target.id, user_id=1) is True

    async def test_none_user_means_no_filter(self, session):
        """鉴权关闭时 user_id=None → 单租户语义，不做归属过滤"""
        repo = DocumentRepository(session)
        await repo.save(_doc(1, "a.txt"))
        await repo.save(_doc(2, "b.txt"))

        assert len(await repo.get_all(user_id=None)) == 2


class TestSessionIsolation:
    async def test_sessions_are_scoped_by_user(self, session):
        repo = ChatRepository(session)
        mine = await repo.create_session(user_id=1)
        theirs = await repo.create_session(user_id=2)

        listed = await repo.get_all_sessions(user_id=1)
        assert [s.session_id for s in listed] == [mine.session_id]
        assert await repo.get_session_by_id(theirs.session_id, user_id=1) is None

    async def test_delete_session_rejects_other_users(self, session):
        repo = ChatRepository(session)
        target = await repo.create_session(user_id=1)

        assert await repo.delete_session(target.session_id, user_id=999) is False
        assert await repo.delete_session(target.session_id, user_id=1) is True


# --------------------------------------------------------------------------- #
# B-7 向量层隔离
# --------------------------------------------------------------------------- #
class _FilterCapturingStore:
    """记录下发给 Chroma 的元数据过滤条件"""

    def __init__(self):
        self.filters: list = []

    def similarity_search_with_score(self, query, k=None, filter=None):
        self.filters.append(filter)
        return []

    def max_marginal_relevance_search(
        self, query, k=None, fetch_k=None, lambda_mult=None, filter=None
    ):
        self.filters.append(filter)
        return []


class TestVectorIsolation:
    """
    只在数据库行上加 user_id 是不够的：向量库是共享的，
    检索必须把归属条件下推给 Chroma，否则用户仍可能检索到他人文档。
    """

    def test_user_filter_is_pushed_down_to_vector_store(self):
        store = _FilterCapturingStore()
        VectorRetriever(store).retrieve("问题", user_id=5)

        assert store.filters[-1] == {"user_id": 5}

    def test_no_filter_when_user_id_absent(self):
        """鉴权关闭（user_id=None）时为单租户，不应下发过滤条件"""
        store = _FilterCapturingStore()
        VectorRetriever(store).retrieve("问题", user_id=None)

        assert store.filters[-1] is None

    def test_mmr_path_also_carries_filter(self):
        store = _FilterCapturingStore()
        retriever = VectorRetriever(store)

        retriever._retrieve_mmr("问题", k=2, where={"user_id": 9})

        assert store.filters and all(f == {"user_id": 9} for f in store.filters)


# --------------------------------------------------------------------------- #
# B-7 鉴权主体 → 用户主键
# --------------------------------------------------------------------------- #
class TestCurrentUserId:
    async def test_numeric_sub_becomes_int(self):
        assert await get_current_user_id({"sub": "7", "username": "u"}) == 7

    async def test_anonymous_sub_is_none(self):
        """鉴权关闭时的匿名主体 → None，表示不隔离"""
        assert await get_current_user_id({"sub": "anonymous"}) is None

    async def test_missing_or_invalid_sub_is_none(self):
        assert await get_current_user_id({}) is None
        assert await get_current_user_id({"sub": "not-a-number"}) is None
